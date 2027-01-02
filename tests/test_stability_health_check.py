from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import plistlib
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

import brainlayer.health_check as health_check

# Repair (c): health SQL uses archived_at + lineage only.
from brainlayer.health_check import HealthCheckConfig, run_health_check
from brainlayer.vector_store import VectorStore
from tests.verdict_evidence import write_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
ENRICHMENT_EVENT = '{"kind":"enrichment_update"}\n'


@pytest.mark.parametrize("heal", [False, True])
def test_health_check_recovers_watchdog_hold_only_when_healing(tmp_path, monkeypatch, heal):
    from brainlayer import maintenance

    calls = []
    probe = ["launchctl", "print", "gui/123/test.watchdog"]
    observed = []

    def recovered(**kwargs):
        kwargs.pop("on_removed")("removed com.brainlayer.drain")
        kwargs.pop("command_runner")(probe)
        calls.append(kwargs)

    monkeypatch.setattr(maintenance, "recover_fleet_watchdog_hold", recovered)
    db_path = tmp_path / "fixture.db"
    _make_db(db_path, total=1, vector_rows=1)

    def runner(args):
        if args == probe:
            observed.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    pause = tmp_path / "pause.sentinel"
    alerts = tmp_path / "alerts.json"
    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=tmp_path / "health.json",
            heal=heal,
            pause_sentinel_path=pause,
            job_alert_path=alerts,
            source_jsonl_globs=[],
        ),
        ps_output_fn=lambda: "",
        socket_request_fn=_ok_canary,
        command_runner=runner,
    )
    removed = [issue.message for issue in result.issues if issue.code == "maintenance_job_removed"]
    assert removed == (["removed com.brainlayer.drain"] if heal else [])
    assert observed == ([probe] if heal else [])
    assert calls == ([{"path": pause.with_name("fleet-watchdog-hold.json"), "alert_path": alerts}] if heal else [])


def test_live_watchdog_hold_keeps_health_monitoring_without_healing(tmp_path, monkeypatch):
    from brainlayer import maintenance

    def active_hold(**kwargs):
        raise maintenance.MaintenanceAbort("owner alive", detail="hold-active:com.etanhey.brainlayer-fleet-watchdog")

    monkeypatch.setattr(maintenance, "recover_fleet_watchdog_hold", active_hold)
    commands = []
    _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(hours=1),
        pending_store_count=2,
        heal=True,
        command_runner=lambda args: commands.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    assert commands  # State probes still monitor the fleet.
    assert not any(args[1] in {"bootstrap", "bootout", "kickstart", "enable", "disable"} for args in commands)


@pytest.fixture(autouse=True)
def _isolate_default_live_paths(tmp_path_factory, monkeypatch):
    """Isolate HealthCheckConfig defaults that point at live developer state.

    Tests that build HealthCheckConfig without overriding every path otherwise
    read the developer's real ~/.brainlayer/queue and
    ~/.local/share/brainlayer/pause.sentinel. A populated live queue can make
    them spuriously report `queue_backed_up`, and a live pause sentinel suppresses
    `watcher_stalled`. We redirect the default readers to isolated paths, while
    tests that pass explicit paths are honored unchanged.
    """
    empty_queue = tmp_path_factory.mktemp("hc-queue")
    live_queue_default = Path("~/.brainlayer/queue").expanduser()
    real_queue_stats = health_check._queue_stats

    def _isolated_queue_stats(queue_dir, now):
        if queue_dir.expanduser() == live_queue_default:
            queue_dir = empty_queue
        return real_queue_stats(queue_dir, now)

    monkeypatch.setattr(health_check, "_queue_stats", _isolated_queue_stats)

    absent_pending_stores = tmp_path_factory.mktemp("hc-pending-stores") / "pending-stores.jsonl"
    live_pending_stores_default = Path("~/.local/share/brainlayer/pending-stores.jsonl").expanduser()
    real_pending_stores_count = health_check._pending_stores_count

    def _isolated_pending_stores_count(path):
        if path.expanduser() == live_pending_stores_default:
            path = absent_pending_stores
        return real_pending_stores_count(path)

    monkeypatch.setattr(health_check, "_pending_stores_count", _isolated_pending_stores_count)

    absent_sentinel = tmp_path_factory.mktemp("hc-sentinel") / "pause.sentinel"
    monkeypatch.setattr(health_check, "DEFAULT_PAUSE_SENTINEL_PATH", absent_sentinel)
    live_sentinel_default = Path("~/.local/share/brainlayer/pause.sentinel").expanduser()
    real_pause_state = health_check._pause_sentinel_state

    def _isolated_pause_state(config, now):
        if config.pause_sentinel_path.expanduser() == live_sentinel_default:
            config = replace(config, pause_sentinel_path=absent_sentinel)
        return real_pause_state(config, now)

    monkeypatch.setattr(health_check, "_pause_sentinel_state", _isolated_pause_state)

    live_backup_log_default = Path("~/.local/share/brainlayer/logs/jsonl-backup.log").expanduser()
    real_backup_health = health_check.inspect_jsonl_backup_health

    def _isolated_backup_health(
        log_path,
        *,
        now,
        max_age_seconds,
        absence_alert_nights=health_check.DEFAULT_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS,
    ):
        if log_path.expanduser() == live_backup_log_default:
            return (
                health_check.JsonlBackupHealth(
                    state="no_op",
                    status="no-op",
                    attempted_at=now.isoformat(),
                    age_seconds=0.0,
                    verified=True,
                    detail="isolated test no-op",
                ),
                None,
            )
        return real_backup_health(
            log_path,
            now=now,
            max_age_seconds=max_age_seconds,
            absence_alert_nights=absence_alert_nights,
        )

    monkeypatch.setattr(health_check, "inspect_jsonl_backup_health", _isolated_backup_health)
    yield


def _make_db(path: Path, *, total: int, vector_rows: int) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                content TEXT,
                archived_at TEXT,
                superseded_by TEXT,
                aggregated_into TEXT,
                archived INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active',
                enriched_at TEXT,
                enrich_status TEXT,
                char_count INTEGER,
                created_at TEXT
            );
            CREATE TABLE chunk_vectors_rowids (id TEXT PRIMARY KEY, chunk_id INTEGER);
            """
        )
        for index in range(total):
            conn.execute(
                "INSERT INTO chunks (id, content) VALUES (?, ?)",
                (f"chunk-{index}", f"content {index}"),
            )
        for index in range(vector_rows):
            conn.execute("INSERT INTO chunk_vectors_rowids (id) VALUES (?)", (f"chunk-{index}",))
        conn.commit()
    finally:
        conn.close()


def _expected_writer_pidfile(pidfile_dir: Path, db_path: Path) -> Path:
    resolved_path = db_path.resolve()
    path_hash = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()[:16]
    return pidfile_dir / f"brainlayer-writer-{path_hash}-{resolved_path.name}.pid"


# What the real watcher writes while idle (#1783: measured over 48 h of real JSONLWatcher polls with
# and without provider roots): no alert, a healthy DB probe, no missing root.
IDLE_WATCHER_STALL_FIELDS = {
    "alerting": False,
    "alert_reasons": [],
    "db_probe_failed": False,
    "db_probe_failed_for_s": 0.0,
    "roots_missing": [],
}


def _idle_machine(tmp_path, now, failure):
    old = (now - timedelta(hours=49)).timestamp()
    db = tmp_path / "brainlayer.db"
    _make_db(db, total=3, vector_rows=3)
    source = tmp_path / "session.jsonl"
    offsets = tmp_path / "offsets.json"
    for path in (source, offsets):
        path.write_text("{}\n")
        os.utime(path, (old, old))
    watcher = tmp_path / "watcher-health.json"
    drain = tmp_path / "drain-health.json"
    backup = tmp_path / "jsonl-backup.log"
    alerts = tmp_path / "job-alerts.json"
    alerts.write_text(json.dumps({"maintenance-full": "quiet window missed"} if failure == "job" else {}))
    evidence = write_evidence(tmp_path, now)
    evidence.pop("jsonl_backup_log_path"), evidence.pop("watcher_health_path")
    config = HealthCheckConfig(
        **evidence,
        db_path=db,
        state_path=tmp_path / "health-state.json",
        job_opt_path=None,
        job_alert_path=alerts,
        badge_state_path=tmp_path / "badge-state.json",
        watcher_health_path=watcher,
        drain_health_path=drain,
        offsets_path=offsets,
        jsonl_backup_log_path=backup,
        source_jsonl_globs=[str(source)],
        queue_dir=tmp_path / "queue",
        pending_stores_path=tmp_path / "pending-stores.jsonl",
        pause_sentinel_path=tmp_path / "pause.sentinel",
    )
    return config, watcher, drain, backup


def _idle_tick(config, sample, failure):
    return run_health_check(
        config,
        now_fn=lambda: sample,
        ps_output_fn=lambda: "123 python scripts/hotlane_brainbar_daemon.py --backlog-batch 4\n",
        socket_request_fn=_empty_canary,
        command_runner=lambda args: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )


@pytest.mark.parametrize("failure", [None, "backup", "job"])
def test_48_hour_idle_machine_uses_liveness_and_preserves_real_failures(tmp_path, failure):
    """Old sources/offsets and flat write counters are normal on the idle M1."""
    now = datetime(2026, 10, 18, 18, tzinfo=UTC)
    config, watcher, drain, backup = _idle_machine(tmp_path, now, failure)
    for tick in range(3):
        sample = now + timedelta(minutes=5 * tick)
        watcher.write_text(
            json.dumps({"updated_at": sample.isoformat(), "poll_count": 100 + tick, **IDLE_WATCHER_STALL_FIELDS})
        )
        drain.write_text(json.dumps({"updated_at": sample.isoformat(), "drain_cycles": 100 + tick, "drained_total": 0}))
        backup.write_text(
            json.dumps(
                {
                    "attempted_at": sample.isoformat(),
                    "status": "failed" if failure == "backup" else "no-op",
                    "verified": failure != "backup",
                    "message": "no new transcripts; already covered",
                }
            )
            + "\n"
        )
        result = _idle_tick(config, sample, failure)
        expected = {"backup": "jsonl_backup_attempt_failed", "job": "job_alert_maintenance-full"}.get(failure)
        assert [issue.code for issue in result.issues] == ([expected] if expected else [])
        assert result.ok is (failure is None)
        assert result.canary_status == "empty"
        badge = json.loads(config.badge_state_path.read_text())["alerts"]
        # A failed transcript archive with no verified copy on record is an outcome (red); a job
        # alert beside a fresh verified backup is history: a warning note, never the dot.
        assert badge["badge_on"] is (failure == "backup")
        active = {issue["code"]: issue["severity"] for issue in badge["active"]}
        assert (
            active
            == {
                None: {},
                "backup": {"outcome_transcripts": "critical"},
                "job": {"job_alert_maintenance-full": "warning"},
            }[failure]
        )


def test_health_tick_clears_a_backup_deferral_alarm_whose_occurrence_ended(tmp_path):
    """#1987 R1-2: the gate process that escalated exited, and no later gate run will ever clear
    its alarm (the day ended, the schedule was disabled). The next health tick must."""
    from brainlayer import backup_deferral_alarm

    now = datetime(2026, 12, 10, 9, tzinfo=UTC)
    config, watcher, drain, backup = _idle_machine(tmp_path, now, None)
    key = "backup-snapshot-deferral-alarm"
    config.job_alert_path.write_text(json.dumps({key: "Backup alarm: the database snapshot has deferred 144 times"}))
    backup_deferral_alarm.state_path().write_text(
        json.dumps(
            {
                "backup-snapshot": {
                    "occurrence": "backup-snapshot:all:2026-12-08",
                    "first_deferred_at": now.timestamp() - 86_400,
                    "count": 144,
                    "escalated_at": now.timestamp() - 3_600,
                }
            }
        )
    )
    watcher.write_text(json.dumps({"updated_at": now.isoformat(), "poll_count": 100, **IDLE_WATCHER_STALL_FIELDS}))
    drain.write_text(json.dumps({"updated_at": now.isoformat(), "drain_cycles": 100, "drained_total": 0}))
    backup.write_text(
        json.dumps({"attempted_at": now.isoformat(), "status": "no-op", "verified": True, "message": "covered"}) + "\n"
    )
    result = _idle_tick(config, now, None)
    assert key not in json.loads(config.job_alert_path.read_text())
    assert f"job_alert_{key}" not in [issue.code for issue in result.issues]
    assert json.loads(backup_deferral_alarm.state_path().read_text()) == {}


def test_health_tick_keeps_alarms_and_warns_when_deferral_state_is_unreadable(tmp_path):
    """#1987 R2-2: malformed state is unknown, never "no rows": nothing is cleared, and it is said."""
    from brainlayer import backup_deferral_alarm

    now = datetime(2026, 12, 10, 9, tzinfo=UTC)
    config, watcher, drain, backup = _idle_machine(tmp_path, now, None)
    key = "backup-snapshot-deferral-alarm"
    config.job_alert_path.write_text(json.dumps({key: "Backup alarm: the database snapshot has deferred 144 times"}))
    backup_deferral_alarm.state_path().write_text("{not json")
    watcher.write_text(json.dumps({"updated_at": now.isoformat(), "poll_count": 100, **IDLE_WATCHER_STALL_FIELDS}))
    drain.write_text(json.dumps({"updated_at": now.isoformat(), "drain_cycles": 100, "drained_total": 0}))
    backup.write_text(
        json.dumps({"attempted_at": now.isoformat(), "status": "no-op", "verified": True, "message": "covered"}) + "\n"
    )
    result = _idle_tick(config, now, None)
    assert key in json.loads(config.job_alert_path.read_text())
    codes = {issue.code: issue.severity for issue in result.issues}
    assert codes["backup_deferral_alarm_sweep_failed"] == "warning"
    assert f"job_alert_{key}" in codes


def _write_writer_pidfile(pidfile_dir: Path, db_path: Path, *, pid: int, start_time: str | None = None) -> Path:
    pidfile_dir.mkdir(parents=True, exist_ok=True)
    lines = [str(pid)]
    if start_time is not None:
        lines.append(f"start_time={start_time}")
    lines.append(f"db_path={db_path.resolve()}")
    pidfile = _expected_writer_pidfile(pidfile_dir, db_path)
    pidfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pidfile


def _ok_canary(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": '## Search results for "agentopology" - 1 of 1 shown\n\n### 1. relevant result',
                }
            ]
        },
    }


def test_canary_answered_after_5_5_seconds_succeeds_and_reports_latency(tmp_path, monkeypatch):
    import socket

    from brainlayer.health_facts import classify_issues, search_canary_fact
    from brainlayer.health_verdict import GREEN, Facts, evaluate

    clock = [0.0]

    class DelayedSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, _path):
            pass

        def sendall(self, _payload):
            pass

        def recv(self, _size):
            clock[0] += min(5.5, self.timeout)
            if self.timeout < 5.5:
                raise socket.timeout("timed out")
            return json.dumps(_ok_canary(None, "", 0)).encode() + b"\n"

    monkeypatch.setattr("brainlayer.socket_hygiene.peer_uid", lambda _sock: os.getuid())
    monkeypatch.setattr(health_check.socket, "socket", lambda *_args: DelayedSocket())
    db = tmp_path / "brainlayer.db"
    _make_db(db, total=1, vector_rows=1)
    result = run_health_check(
        HealthCheckConfig(db_path=db, state_path=tmp_path / "state.json", socket_path=tmp_path / "brainbar.sock"),
        ps_output_fn=lambda: "",
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        monotonic_fn=lambda: clock[0],
    )
    assert result.canary_ok is True
    assert not any(issue.code == "brain_search_canary_failed" for issue in result.issues)
    context = classify_issues(result)[2]
    verdict = evaluate(
        Facts(
            now=datetime.now(UTC), search_canary_ok=search_canary_fact(result, datetime.now(UTC)), check_notes=context
        )
    )
    assert verdict.check("search").state == GREEN
    assert "5.5" in verdict.check("search").note


def test_canary_timeout_covers_swift_hybrid_budget_and_fallback():
    import re

    source = (REPO_ROOT / "brain-bar/Sources/BrainBar/MCPRouter.swift").read_text()
    match = re.search(r"defaultHybridSearchBudget:\s*TimeInterval\s*=\s*([\d.]+)", source)
    assert match is not None
    assert health_check.HYBRID_SEARCH_BUDGET_SECONDS == float(match.group(1))
    assert HealthCheckConfig().socket_timeout_seconds >= float(match.group(1)) + 4.0


def test_health_check_consumes_alerting_t3_health_snapshot(tmp_path):
    health_path = tmp_path / "t3-health.json"
    payload = {
        "alerting": True,
        "alert_reasons": ["schema_drift"],
        "failures": [{"code": "t3_schema_drift", "error": "missing text"}],
    }
    health_path.write_text(json.dumps(payload), encoding="utf-8")
    db_path = tmp_path / "brainlayer.db"
    _make_db(db_path, total=1, vector_rows=1)

    result = health_check.run_health_check(
        health_check.HealthCheckConfig(
            db_path=db_path,
            state_path=tmp_path / "state.json",
            t3_health_path=health_path,
            watcher_health_path=tmp_path / "watcher-health.json",
            drain_health_path=tmp_path / "drain-health.json",
            source_jsonl_globs=[],
            queue_dir=tmp_path / "queue",
            pending_stores_path=tmp_path / "pending-stores.jsonl",
        ),
        ps_output_fn=lambda: "",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    assert result.t3_health == payload
    assert result.canary_status == "results"
    issue = next(issue for issue in result.issues if issue.code == "t3_ingest_unhealthy")
    assert issue.severity == "critical"
    assert "schema_drift" in issue.message


@pytest.mark.parametrize(
    ("payload", "expected_state", "expected_issue"),
    [
        (
            {
                "attempted_at": "2026-09-09T02:00:00+00:00",
                "status": "uploaded",
                "uploaded": True,
                "verified": True,
                "archive": "claude-jsonl-2026-09-09.tar.gz",
            },
            "verified_bundle",
            None,
        ),
        (
            {
                "status": "uploaded",
                "uploaded": True,
                "verified": True,
                "archive": "claude-jsonl-2026-09-09.tar.gz",
            },
            "verified_bundle",
            None,
        ),
        (
            {
                "attempted_at": "2026-09-09T02:00:00+00:00",
                "status": "no-op",
                "uploaded": False,
                "verified": True,
                "message": "no-op, 10 files already covered",
            },
            "no_op",
            None,
        ),
        (
            {
                "attempted_at": "2026-09-09T02:00:00+00:00",
                "status": "failed",
                "uploaded": False,
                "verified": False,
                "error": "upload exploded",
            },
            "failed",
            "jsonl_backup_attempt_failed",
        ),
    ],
)
def test_jsonl_backup_detector_distinguishes_verified_noop_and_failure(
    tmp_path, payload, expected_state, expected_issue
):
    log_path = tmp_path / "jsonl-backup.log"
    log_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    status, issue = health_check.inspect_jsonl_backup_health(
        log_path,
        now=datetime(2026, 9, 9, 12, 0, tzinfo=UTC),
        max_age_seconds=36 * 60 * 60,
    )

    assert status.state == expected_state
    assert status.status == payload["status"]
    assert (issue.code if issue else None) == expected_issue


def test_jsonl_backup_detector_reports_absent_malformed_and_stale_attempts(tmp_path):
    log_path = tmp_path / "jsonl-backup.log"
    now = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)

    missing, missing_issue = health_check.inspect_jsonl_backup_health(
        log_path,
        now=now,
        max_age_seconds=36 * 60 * 60,
    )
    assert missing.state == "missing"
    assert missing_issue.code == "jsonl_backup_attempt_missing"

    log_path.write_text("not-json\n", encoding="utf-8")
    malformed, malformed_issue = health_check.inspect_jsonl_backup_health(
        log_path,
        now=now,
        max_age_seconds=36 * 60 * 60,
    )
    assert malformed.state == "invalid"
    assert malformed_issue.code == "jsonl_backup_attempt_invalid"

    log_path.write_text(
        json.dumps(
            {
                "attempted_at": "2026-09-07T02:00:00+00:00",
                "status": "uploaded",
                "uploaded": True,
                "verified": True,
                "archive": "claude-jsonl-2026-09-07.tar.gz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stale, stale_issue = health_check.inspect_jsonl_backup_health(
        log_path,
        now=now,
        max_age_seconds=36 * 60 * 60,
        absence_alert_nights=3,
    )
    assert stale.state == "stale"
    assert stale_issue.code == "jsonl_backup_attempt_stale"


def test_jsonl_backup_detector_escalates_after_multiple_nights_without_attempt(tmp_path):
    log_path = tmp_path / "jsonl-backup.log"
    log_path.write_text(
        json.dumps(
            {
                "attempted_at": "2026-09-06T02:00:00+00:00",
                "status": "uploaded",
                "uploaded": True,
                "verified": True,
                "archive": "claude-jsonl-2026-09-06.tar.gz",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    status, issue = health_check.inspect_jsonl_backup_health(
        log_path,
        now=datetime(2026, 9, 9, 12, 0, tzinfo=UTC),
        max_age_seconds=36 * 60 * 60,
        absence_alert_nights=2,
    )

    assert status.state == "stale"
    assert status.consecutive_nights_without_attempt == 3
    assert issue.code == "jsonl_backup_attempt_absent_multiple_nights"
    assert "threshold_nights=2" in issue.message


def test_run_health_check_surfaces_jsonl_backup_failure(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    log_path = tmp_path / "jsonl-backup.log"
    _make_db(db_path, total=1, vector_rows=1)
    log_path.write_text(
        json.dumps(
            {
                "attempted_at": "2026-09-09T02:00:00+00:00",
                "status": "failed",
                "uploaded": False,
                "verified": False,
                "error": "upload exploded",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=tmp_path / "health-state.json",
            jsonl_backup_log_path=log_path,
            source_jsonl_globs=[],
            queue_dir=tmp_path / "queue",
            pending_stores_path=tmp_path / "pending-stores.jsonl",
            watcher_health_path=tmp_path / "watcher-health.json",
            drain_health_path=tmp_path / "drain-health.json",
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 9, 9, 12, 0, tzinfo=UTC),
    )

    assert result.jsonl_backup is not None
    assert result.jsonl_backup.state == "failed"
    assert "jsonl_backup_attempt_failed" in [issue.code for issue in result.issues]


def test_backlog_batch_zero_alarms_but_waits_until_repeated_failure_to_kickstart_hotlane(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="brainlayer.health_check")
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=4, vector_rows=3)
    commands: list[list[str]] = []

    config = HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True)
    first_result = run_health_check(
        config,
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0 --enrich-limit 25\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda args: commands.append(args),
        now_fn=lambda: datetime(2026, 6, 19, 4, 25, tzinfo=UTC),
    )

    assert first_result.ok is False
    assert "hotlane_backlog_disabled" in [issue.code for issue in first_result.issues]
    assert first_result.backlog_batch == 0
    assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
    assert not any("kickstart" in message for message in caplog.messages)
    caplog.clear()

    second_result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0 --enrich-limit 25\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda args: commands.append(args),
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    assert second_result.ok is False
    assert "hotlane_backlog_disabled" in [issue.code for issue in second_result.issues]
    assert second_result.backlog_batch == 0
    kickstarts = [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
    assert len(kickstarts) == 1
    assert "com.brainlayer.hotlane-brainbar" in " ".join(kickstarts[0])
    log_text = "\n".join(caplog.messages)
    assert "heal action" in log_text
    assert "label=com.brainlayer.hotlane-brainbar" in log_text
    assert "issue=hotlane_backlog_disabled" in log_text
    assert "consecutive_failures=2" in log_text


def test_any_zero_backlog_batch_alarms_when_multiple_hotlanes_are_running(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=4, vector_rows=3)
    commands: list[list[str]] = []

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True, heal_min_consecutive_failures=1),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 128\n"
            "456 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda args: commands.append(args),
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    assert result.ok is False
    assert "hotlane_backlog_disabled" in [issue.code for issue in result.issues]
    assert result.backlog_batch == 0
    kickstarts = [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
    assert len(kickstarts) == 1
    assert "com.brainlayer.hotlane-brainbar" in " ".join(kickstarts[0])


def test_uninterruptible_launchd_process_backs_off_instead_of_kickstarting(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    commands: list[list[str]] = []
    events: list[dict] = []
    monkeypatch.setattr(health_check, "_emit_heal_event", events.append)

    def command_runner(args: list[str]):
        commands.append(args)
        if args[:2] == ["launchctl", "print"] and "hotlane-brainbar" in args[-1]:
            return SimpleNamespace(returncode=0, stdout="pid = 123\n", stderr="")
        if args[:3] == ["ps", "-o", "state="]:
            return SimpleNamespace(returncode=0, stdout="UN\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            heal=True,
            heal_min_consecutive_failures=1,
            heal_circuit_breaker_limit=3,
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0\n",
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 7, 13, 9, 5, tzinfo=UTC),
    )

    assert not [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
    assert "heal_backoff:com.brainlayer.hotlane-brainbar:hotlane_backlog_disabled:pid=123:state=UN" in result.actions
    assert any(
        event.get("_type") == "heal_backoff" and event.get("pid") == 123 and event.get("process_state") == "UN"
        for event in events
    )


def test_missing_embeddings_not_draining_after_two_ticks(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=5, vector_rows=3)
    state_path.write_text(
        json.dumps(
            {
                "missing_vectors": 2,
                "stalled_ticks": 1,
                "ts": "2026-06-19T04:25:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path, max_stalled_ticks=2),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py "
            "--interval 1 --backlog-batch 128 --enrich-limit 25\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: None,
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    assert result.ok is False
    assert "missing_embeddings_not_draining" in [issue.code for issue in result.issues]
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["missing_vectors"] == 2
    assert saved["stalled_ticks"] == 2


def test_missing_embedding_scan_yields_bounded_lower_bound_and_runs_canary(tmp_path):
    db = tmp_path / "bounded.db"
    _make_db(db, total=40, vector_rows=8)
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    config = replace(
        config,
        db_path=db,
        missing_embedding_page_size=8,
        missing_embedding_max_pages=1,
        missing_embedding_instruction_limit=10_000,
    )
    heal_key = "com.brainlayer.hotlane-brainbar:missing_embeddings_not_draining"
    history = {
        "missing_vectors": 1,
        "stalled_ticks": 8,
        "hotlane_missing_vectors": 1,
        "hotlane_stalled_ticks": 8,
        "hotlane_sample_at": "2026-09-08T11:00:00+00:00",
        "heal_failures": {heal_key: 1},
        "heal_tripped": [heal_key],
    }
    state_path.write_text(json.dumps(history))
    # Page one has no missing rows; the next page proves a real backlog.
    for tick, expected_missing in enumerate((0, 8, 8)):
        commands = []
        result = _run_queue_backlog_health(
            config,
            _loaded_launchd_runner(commands),
            now=datetime(2026, 9, 8, 11, 30, tzinfo=UTC) + timedelta(minutes=5 * tick),
        )
        scan = result.missing_embedding_scan
        assert scan.completeness == "partial"
        assert scan.missing == expected_missing
        assert scan.scanned == 8
        assert scan.cursor == 8 * (tick + 1)
        assert scan.age_seconds >= 0
        assert result.missing_vectors is None  # Never an exact zero from an unfinished window.
        assert result.canary_ok and not result.slow_check
        codes = {issue.code for issue in result.issues}
        assert "missing_embeddings_scan_incomplete" not in codes
        assert ("missing_embeddings_backlog" in codes) == bool(expected_missing)
        assert not codes & {"missing_embeddings_climbing", "missing_embeddings_not_draining"}
        assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
        saved = json.loads(state_path.read_text())
        for key, value in history.items():
            assert saved[key] == value
        assert saved["missing_embedding_scan"]["completeness"] == "partial"
    assert health_check.count_missing_embeddings(db) == 32  # Doctor remains exact.


@pytest.mark.parametrize("instruction_limit", [1, 100_000])
def test_missing_embedding_scan_instruction_cap_and_complete_truth(tmp_path, instruction_limit):
    db = tmp_path / "scan.db"
    _make_db(db, total=400, vector_rows=8)
    scan = health_check.sample_missing_embeddings(
        db,
        page_size=8,
        max_pages=100,
        instruction_limit=instruction_limit,
        now=datetime(2026, 10, 22, tzinfo=UTC),
    )
    if instruction_limit == 1:
        assert scan.completeness in {"unknown", "partial"}
        assert scan.reason == "instruction_limit"
        assert scan.scanned < 16
    else:
        assert scan.completeness == "complete"
        assert scan.missing == 392
        assert scan.scanned == 400
        assert scan.cursor is None


def test_missing_embedding_scan_wraps_without_accumulating_stale_counts(tmp_path):
    db = tmp_path / "wrap.db"
    _make_db(db, total=3, vector_rows=0)
    now = datetime(2026, 10, 22, tzinfo=UTC)
    first = health_check.sample_missing_embeddings(db, max_pages=1, page_size=2, now=now)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO chunk_vectors_rowids (id) SELECT id FROM chunks")
    tail = health_check.sample_missing_embeddings(db, cursor=first.cursor, now=now)
    assert tail.completeness == "partial" and tail.missing == 0 and tail.cursor is None
    fresh = health_check.sample_missing_embeddings(db, cursor=tail.cursor, now=now)
    assert fresh.completeness == "complete" and fresh.missing == 0


def test_missing_embedding_scan_instruction_cap_keeps_canary_reachable(tmp_path):
    config, _state, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    db = tmp_path / "instruction-cap.db"
    _make_db(db, total=400, vector_rows=0)
    result = _run_queue_backlog_health(
        replace(config, db_path=db, missing_embedding_instruction_limit=1), _loaded_launchd_runner([])
    )
    assert result.missing_embedding_scan.completeness in {"unknown", "partial"}
    assert result.missing_embedding_scan.reason == "instruction_limit"
    assert result.missing_vectors is None
    assert result.canary_ok and not result.slow_check


def test_missing_embedding_scan_time_limit_and_lifecycle_truth(tmp_path):
    db = tmp_path / "lifecycle.db"
    _make_db(db, total=8, vector_rows=0)
    with sqlite3.connect(db) as conn:
        for index, (column, value) in enumerate(
            [
                ("content", None),
                ("content", ""),
                ("archived_at", "now"),
                ("superseded_by", "other"),
                ("aggregated_into", "other"),
            ]
        ):
            conn.execute(f"UPDATE chunks SET {column} = ? WHERE rowid = ?", (value, index + 1))
    now = datetime(2026, 10, 22, tzinfo=UTC)
    scan = health_check.sample_missing_embeddings(db, now=now)
    assert scan.completeness == "complete"
    assert scan.missing == health_check.count_missing_embeddings(db) == 3
    expired = health_check.sample_missing_embeddings(db, now=now, deadline_at=1, monotonic_fn=lambda: 2)
    assert expired.completeness == "unknown" and expired.missing is None
    assert expired.reason == "time_limit" and expired.age_seconds is None


def test_missing_embedding_query_scans_covering_id_indexes_before_chunk_payloads(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    _make_db(db_path, total=5, vector_rows=3)

    with sqlite3.connect(db_path) as conn:
        plan = conn.execute("EXPLAIN QUERY PLAN " + health_check.MISSING_EMBEDDINGS_SQL).fetchall()

    details = [str(row[-1]) for row in plan]
    assert any("chunks USING COVERING INDEX" in detail for detail in details)
    assert any("chunk_vectors_rowids USING COVERING INDEX" in detail for detail in details)
    assert "SCAN c" not in details
    with sqlite3.connect(db_path) as conn:
        page_plan = conn.execute(
            "EXPLAIN QUERY PLAN " + health_check.MISSING_EMBEDDINGS_PAGE_SQL, (-(2**63), 8)
        ).fetchall()
    page_details = [str(row[-1]) for row in page_plan]
    assert any("SEARCH c USING INTEGER PRIMARY KEY" in detail for detail in page_details)
    assert any("SEARCH v USING COVERING INDEX" in detail for detail in page_details)
    assert not any("SCAN" in detail or "TEMP B-TREE" in detail for detail in page_details)


def test_interrupted_missing_embedding_scan_preserves_job_alert_and_runs_canary(tmp_path, monkeypatch):
    from brainlayer.job_lifecycle_health import JobTick

    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    state_path.write_text(
        json.dumps(
            {
                "job_lifecycle": {
                    "com.brainlayer.maintenance": {
                        "failed_heals": True,
                        "interval": True,
                        "last_exit_code": 1,
                        "reason": "failed maintenance",
                    }
                }
            }
        )
    )
    canary_called = False

    def interrupted_count(_db_path, **_kwargs):
        raise sqlite3.OperationalError("interrupted")

    def canary(*_args):
        nonlocal canary_called
        canary_called = True
        return _ok_canary(*_args)

    monkeypatch.setattr(health_check, "sample_missing_embeddings", interrupted_count)
    monkeypatch.setattr(
        health_check,
        "scan_job_lifecycle",
        lambda _plists, _opt, previous, **_kwargs: JobTick(previous, [], health_check.job_escalations(previous)),
    )

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path, job_opt_path=tmp_path, max_duration_seconds=45),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 7, 13, 9, 0, tzinfo=UTC),
    )

    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert result.slow_check is False
    assert result.missing_embedding_scan.completeness == "unknown"
    assert result.missing_vectors is None
    assert any(issue.code == "job_failure" and "3 failed runs" in issue.message for issue in result.issues)
    assert saved["slow_check"] is False
    assert saved["missing_embedding_scan"]["completeness"] == "unknown"
    assert saved["ts"] == "2026-07-13T09:00:00+00:00"
    assert canary_called is True


def test_missing_embedding_count_interrupts_at_internal_deadline(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    _make_db(db_path, total=1, vector_rows=0)
    callbacks = []

    class DeadlineConnection:
        def execute(self, sql):
            if sql == "PRAGMA query_only = ON":
                return self
            raise sqlite3.OperationalError("interrupted")

        def set_progress_handler(self, callback, _instructions):
            callbacks.append(callback)

        def close(self):
            return None

    monkeypatch.setattr(health_check.sqlite3, "connect", lambda *_args, **_kwargs: DeadlineConnection())

    with pytest.raises(RuntimeError, match="deadline"):
        health_check.count_missing_embeddings(
            db_path,
            deadline_at=1.0,
            monotonic_fn=lambda: 2.0,
        )

    assert len(callbacks) == 1
    assert callbacks[0]() == 1


def test_source_recent_returns_at_deadline_when_glob_iteration_stalls(tmp_path, monkeypatch):
    import glob
    import threading
    import time

    release_glob = threading.Event()

    def stalled_glob(*_args, **_kwargs):
        release_glob.wait()
        yield str(tmp_path / "event.jsonl")

    monkeypatch.setattr(glob, "iglob", stalled_glob)
    outcome: dict[str, object] = {}

    def call_source_recent() -> None:
        try:
            health_check._source_recent(
                HealthCheckConfig(source_jsonl_globs=(str(tmp_path / "**" / "*.jsonl"),)),
                datetime(2026, 7, 13, 9, 0, tzinfo=UTC),
                60,
                deadline_at=time.monotonic() + 0.05,
            )
        except Exception as exc:
            outcome["error"] = exc

    caller = threading.Thread(target=call_source_recent)
    caller.start()
    caller.join(timeout=0.25)
    returned_before_release = not caller.is_alive()
    release_glob.set()
    caller.join(timeout=1)

    assert returned_before_release is True
    assert isinstance(outcome.get("error"), health_check.HealthCheckDeadlineExceeded)


def test_ps_snapshot_failure_does_not_heal_a_running_daemon_as_dead(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    commands: list[list[str]] = []

    def command_runner(args):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: None,
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 7, 13, 9, 0, tzinfo=UTC),
    )

    issue_codes = {issue.code for issue in result.issues}
    assert "process_snapshot_failed" in issue_codes
    assert "hotlane_dead" not in issue_codes
    assert not any(
        args[:3] == ["launchctl", "kickstart", "-k"] and args[-1].endswith("/com.brainlayer.hotlane")
        for args in commands
    )


def test_default_ps_output_marks_timeout_as_unavailable(monkeypatch):
    def timeout(*_args, **_kwargs):
        raise health_check.subprocess.TimeoutExpired(cmd=["ps"], timeout=5)

    monkeypatch.setattr(health_check.subprocess, "run", timeout)

    assert health_check._default_ps_output() is None


def test_lock_holder_wedge_flags_live_holder_when_drain_is_starved(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    pidfile_dir = tmp_path / "pidfiles"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    drain_health_path.write_text(json.dumps({"drained_total": 10}), encoding="utf-8")
    (queue_dir / "blocked.jsonl").write_text("{}\n", encoding="utf-8")
    holder_pid = os.getpid()
    _write_writer_pidfile(pidfile_dir, db_path, pid=holder_pid, start_time="holder-start")
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(pidfile_dir))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda _pid: "holder-start"))
    state_path.write_text(
        json.dumps(
            {
                "drain_drained_total": 10,
                "lock_holder_pid": holder_pid,
                "lock_holder_held_ticks": 1,
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            max_stalled_ticks=2,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
            f"{holder_pid} /opt/homebrew/bin/brainlayer index\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 7, 6, 9, 0, tzinfo=UTC),
    )

    payload = result.to_dict()
    assert payload["lock_holder"] == {
        "pid": holder_pid,
        "command": "/opt/homebrew/bin/brainlayer index",
        "db_path": str(db_path.resolve()),
        "held_ticks": 2,
    }
    issue_codes = [issue.code for issue in result.issues]
    assert "drain_no_progress" in issue_codes
    assert "lock_holder_wedge" in issue_codes
    assert any(str(holder_pid) in issue.message and "brainlayer index" in issue.message for issue in result.issues)


def _run_frozen_drain_liveness_scenario(
    tmp_path,
    monkeypatch,
    *,
    heartbeat_age: timedelta,
    pending_store_count: int,
    quota_blocked_enrichment: bool = False,
    heal: bool = False,
    command_runner=None,
    reported_progress_stall: bool = False,
):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    pending_stores_path = tmp_path / "pending-stores.jsonl"
    pidfile_dir = tmp_path / "pidfiles"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    if quota_blocked_enrichment:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE chunks SET content = ?, char_count = ?",
                ("x" * 60, 60),
            )
        (db_path.parent / "enrich-daily-cost.json").write_text(
            json.dumps({"date": "2026-07-10", "spent_usd": 5.0}),
            encoding="utf-8",
        )
        monkeypatch.setenv("BRAINLAYER_ENRICH_DAILY_USD_CAP", "5.0")
    now = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)
    drain_health_path.write_text(
        json.dumps(
            {
                "drained_total": 10,
                "drain_cycles": 4,
                "updated_at": (now - heartbeat_age).isoformat(),
                "state": "drain_progress_stalled" if reported_progress_stall else "ok",
                "reason": "queue_count=2 oldest_age_seconds=600" if reported_progress_stall else "",
            }
        ),
        encoding="utf-8",
    )
    pending_stores_path.write_text('{"content":"pending"}\n' * pending_store_count, encoding="utf-8")
    holder_pid = os.getpid()
    _write_writer_pidfile(pidfile_dir, db_path, pid=holder_pid, start_time="holder-start")
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(pidfile_dir))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda _pid: "holder-start"))
    state_path.write_text(
        json.dumps(
            {
                "drain_drained_total": 10,
                "lock_holder_pid": holder_pid,
                "lock_holder_held_ticks": 1,
            }
        ),
        encoding="utf-8",
    )

    if command_runner is None:

        def command_runner(_args):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            pending_stores_path=pending_stores_path,
            heal=heal,
            heal_min_consecutive_failures=1,
            max_stalled_ticks=2,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
            f"{holder_pid} /opt/homebrew/bin/brainlayer index\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: now,
    )
    return result, holder_pid


def test_health_check_surfaces_reported_progress_stall_despite_fresh_heartbeat(tmp_path, monkeypatch):
    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(seconds=10),
        pending_store_count=2,
        reported_progress_stall=True,
    )

    issue = next(issue for issue in result.issues if issue.code == "drain_progress_stalled")
    assert issue.severity == "critical"
    assert "queue_count=2" in issue.message


def test_frozen_drain_with_pending_stores_heals_live_index_lock_holder(tmp_path, monkeypatch):
    commands: list[list[str]] = []

    def command_runner(args: list[str]):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(minutes=10),
        pending_store_count=2,
        heal=True,
        command_runner=command_runner,
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "drain_liveness_stalled" in issue_codes
    assert "lock_holder_wedge" in issue_codes
    assert "kickstart:com.brainlayer.index" in result.actions
    kickstarts = [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
    assert len(kickstarts) == 1
    assert "com.brainlayer.index" in " ".join(kickstarts[0])
    assert "com.brainlayer.drain" not in " ".join(kickstarts[0])


def test_frozen_drain_without_backlog_does_not_wedge_lock_holder(tmp_path, monkeypatch):
    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(minutes=10),
        pending_store_count=0,
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "drain_liveness_stalled" not in issue_codes
    assert "lock_holder_wedge" not in issue_codes


def test_frozen_drain_quota_blocker_does_not_wedge_lock_holder(tmp_path, monkeypatch):
    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(minutes=10),
        pending_store_count=0,
        quota_blocked_enrichment=True,
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "drain_liveness_quota_blocked" not in issue_codes
    assert "drain_liveness_stalled" not in issue_codes
    assert "lock_holder_wedge" not in issue_codes


def test_fresh_drain_heartbeat_does_not_wedge_lock_holder(tmp_path, monkeypatch):
    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(seconds=30),
        pending_store_count=2,
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "drain_liveness_stalled" not in issue_codes
    assert "lock_holder_wedge" not in issue_codes


def test_pending_store_backlog_read_failure_is_reported(tmp_path, monkeypatch):
    def fail_pending_store_read(_path):
        raise PermissionError("pending stores unreadable")

    monkeypatch.setattr(health_check, "_pending_stores_count", fail_pending_store_read)

    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(seconds=30),
        pending_store_count=1,
    )

    assert "pending_stores_count_failed" in [issue.code for issue in result.issues]


def test_health_does_not_count_retired_producer_backlog(tmp_path, monkeypatch):
    def fail_enrichment_backlog(_path):
        raise sqlite3.OperationalError("enrichment backlog unavailable")

    monkeypatch.setattr(health_check, "_enrichment_backlog", fail_enrichment_backlog, raising=False)

    result, _holder_pid = _run_frozen_drain_liveness_scenario(
        tmp_path,
        monkeypatch,
        heartbeat_age=timedelta(seconds=30),
        pending_store_count=0,
    )

    compat = json.loads((Path(__file__).parent / "fixtures/service-json-retirement-v1.json").read_text())
    payload = json.loads(json.dumps(result.to_dict()))
    assert set(payload) == set(compat["health_keys"])
    codes = {issue["code"] for issue in payload["issues"]}
    assert codes.isdisjoint(compat["removed_codes"])
    assert codes.isdisjoint(compat["renamed_codes"])


@pytest.mark.parametrize(
    ("pid", "recorded_start_time", "current_start_time"),
    [
        (999999, "old-process", "old-process"),
        (os.getpid(), "old-process", "current-process"),
    ],
    ids=["holder-is-gone", "pid-was-reused"],
)
def test_lock_holder_stale_pidfile_is_ignored_without_false_wedge(
    tmp_path, monkeypatch, pid, recorded_start_time, current_start_time
):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    pidfile_dir = tmp_path / "pidfiles"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    drain_health_path.write_text(json.dumps({"drained_total": 10}), encoding="utf-8")
    (queue_dir / "blocked.jsonl").write_text("{}\n", encoding="utf-8")
    _write_writer_pidfile(pidfile_dir, db_path, pid=pid, start_time=recorded_start_time)
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(pidfile_dir))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda _pid: current_start_time))
    state_path.write_text(
        json.dumps(
            {
                "drain_drained_total": 10,
                "lock_holder_pid": pid,
                "lock_holder_held_ticks": 10,
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            max_stalled_ticks=2,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
            f"{pid} /opt/homebrew/bin/brainlayer index\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 7, 6, 9, 5, tzinfo=UTC),
    )

    assert result.to_dict()["lock_holder"] is None
    assert "lock_holder_wedge" not in [issue.code for issue in result.issues]
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["lock_holder_held_ticks"] == 0


def test_heal_action_log_includes_the_health_check_timestamp(tmp_path):
    result = health_check.HealthCheckResult(
        checked_at="2026-09-15T07:15:00+00:00",
        ok=False,
        issues=[health_check.HealthIssue("watcher_stalled", "critical", "stalled")],
    )
    stream = StringIO()

    with health_check.health_event_logging(stream):
        health_check._apply_heals(
            result=result,
            issue_labels={"watcher_stalled": ("com.example.watch", tmp_path / "watch.plist")},
            previous_failures={},
            previous_tripped=set(),
            config=health_check.HealthCheckConfig(heal=True, heal_min_consecutive_failures=1),
            command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )

    output = stream.getvalue()
    assert "condition=heal:watcher_stalled" in output
    assert "timestamp=2026-09-15T07:15:00+00:00" in output
    assert "heal action label=com.example.watch issue=watcher_stalled" in output
    assert "consecutive_failures=1 action=kickstart:com.example.watch" in output


def test_health_event_logging_keeps_logger_state_and_nested_context_after_exception(caplog):
    caplog.set_level(logging.INFO, logger="brainlayer.health_check")
    module_logger = health_check.logger
    original_state = (tuple(module_logger.handlers), module_logger.level, module_logger.propagate)
    outer_stream = StringIO()
    inner_stream = StringIO()

    with health_check.health_event_logging(outer_stream):
        assert (tuple(module_logger.handlers), module_logger.level, module_logger.propagate) == original_state
        health_check._log_health_event("outer_before", "outer", timestamp="2026-10-09T00:00:00+00:00")
        with pytest.raises(RuntimeError, match="fixture failure"):
            with health_check.health_event_logging(inner_stream):
                health_check._log_health_event("inner", "inner", timestamp="2026-10-09T00:00:00+00:00")
                raise RuntimeError("fixture failure")
        assert (tuple(module_logger.handlers), module_logger.level, module_logger.propagate) == original_state
        health_check._log_health_event("outer_after", "outer", timestamp="2026-10-09T00:00:00+00:00")

    assert (tuple(module_logger.handlers), module_logger.level, module_logger.propagate) == original_state
    assert "condition=outer_before" in outer_stream.getvalue()
    assert "condition=outer_after" in outer_stream.getvalue()
    assert "condition=inner" in inner_stream.getvalue()
    health_check._log_health_event("restored", "caller logger", timestamp="2026-10-09T00:00:00+00:00")
    assert any("condition=restored" in record.getMessage() for record in caplog.records)


def test_health_event_logging_routes_concurrent_calls_to_their_own_streams():
    first_stream = StringIO()
    second_stream = StringIO()
    first_entered = Event()
    second_entered = Event()
    first_logged_while_second_active = Event()

    def first_call():
        with health_check.health_event_logging(first_stream):
            health_check._log_health_event("first_before", "first", timestamp="2026-10-09T00:00:00+00:00")
            first_entered.set()
            assert second_entered.wait(timeout=5)
            health_check._log_health_event("first_during", "first", timestamp="2026-10-09T00:00:00+00:00")
            first_logged_while_second_active.set()

    def second_call():
        assert first_entered.wait(timeout=5)
        with health_check.health_event_logging(second_stream):
            health_check._log_health_event("second_before", "second", timestamp="2026-10-09T00:00:00+00:00")
            second_entered.set()
            assert first_logged_while_second_active.wait(timeout=5)
            health_check._log_health_event("second_after", "second", timestamp="2026-10-09T00:00:00+00:00")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_call)
        second = pool.submit(second_call)
        first.result(timeout=10)
        second.result(timeout=10)

    first_output = first_stream.getvalue()
    second_output = second_stream.getvalue()
    assert "condition=first_before" in first_output
    assert "condition=first_during" in first_output
    assert "condition=second_before" not in first_output
    assert "condition=second_after" not in first_output
    assert "condition=second_before" in second_output
    assert "condition=second_after" in second_output
    assert "condition=first_before" not in second_output
    assert "condition=first_during" not in second_output


def test_heal_escalation_site_emits_incident_log(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="brainlayer.health_check")
    result = health_check.HealthCheckResult(
        checked_at="2026-09-15T07:15:00+00:00",
        ok=False,
        issues=[health_check.HealthIssue("watcher_stalled", "critical", "stalled")],
    )

    health_check._apply_heals(
        result=result,
        issue_labels={"watcher_stalled": ("com.example.watch", tmp_path / "watch.plist")},
        previous_failures={"com.example.watch:watcher_stalled": 2},
        previous_tripped=set(),
        config=health_check.HealthCheckConfig(
            heal=True,
            heal_min_consecutive_failures=1,
            heal_circuit_breaker_limit=3,
        ),
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    assert "heal_escalation:com.example.watch:watcher_stalled" in result.actions
    assert any(
        "condition=heal:watcher_stalled" in message and "failed repeatedly" in message for message in caplog.messages
    )


@pytest.mark.parametrize("renew", [False, True])
def test_expired_pause_sentinel_site_emits_incident_log(tmp_path, caplog, monkeypatch, renew):
    from brainlayer import maintenance

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(maintenance, "recover_fleet_watchdog_hold", lambda **kwargs: None)
    db_path = tmp_path / "brainlayer.db"
    pause_path = tmp_path / "pause.sentinel"
    read = health_check._pause_sentinel_state

    def read_then_renew(config, now):
        snapshot = read(config, now)
        if renew:
            pause_path.write_text(json.dumps({"labels": ["com.test.new"]}))
        return snapshot

    monkeypatch.setattr(health_check, "_pause_sentinel_state", read_then_renew)
    _make_db(db_path, total=1, vector_rows=1)
    pause_path.write_text(
        json.dumps(
            {
                "labels": ["com.brainlayer.enrichment"],
                "expires_at": "2026-09-15T06:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    caplog.set_level(logging.INFO, logger="brainlayer.health_check")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=tmp_path / "health-state.json",
            pause_sentinel_path=pause_path,
            heal=True,
            queue_dir=tmp_path / "queue",
            source_jsonl_globs=[],
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 9, 15, 7, 15, tzinfo=UTC),
    )

    assert "pause_sentinel_stale" in [issue.code for issue in result.issues]
    assert pause_path.exists() is renew
    assert any("condition=pause_expired" in message for message in caplog.messages)


def test_lock_holder_wedge_heal_targets_known_holder_label_and_respects_circuit_breaker(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    pidfile_dir = tmp_path / "pidfiles"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    drain_health_path.write_text(json.dumps({"drained_total": 10}), encoding="utf-8")
    (queue_dir / "blocked.jsonl").write_text("{}\n", encoding="utf-8")
    holder_pid = os.getpid()
    _write_writer_pidfile(pidfile_dir, db_path, pid=holder_pid, start_time="holder-start")
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(pidfile_dir))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda _pid: "holder-start"))
    health_events: list[tuple[str, str]] = []
    events: list[dict] = []
    monkeypatch.setattr(
        health_check,
        "_log_health_event",
        lambda condition, message, **_kwargs: health_events.append((condition, message)),
    )
    monkeypatch.setattr(health_check, "_emit_heal_event", events.append)

    def ps_output() -> str:
        return (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
            f"{holder_pid} /opt/homebrew/bin/brainlayer index\n"
        )

    commands: list[list[str]] = []

    def command_runner(args: list[str]):
        commands.append(args)
        if args[:2] == ["launchctl", "print"] and "com.brainlayer.index" in args[2]:
            return SimpleNamespace(returncode=0, stdout=f"pid = {holder_pid}\n", stderr="")
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    state_path.write_text(
        json.dumps(
            {
                "drain_drained_total": 10,
                "lock_holder_pid": holder_pid,
                "lock_holder_held_ticks": 1,
                "heal_failures": {"com.brainlayer.index:lock_holder_wedge": 1},
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            heal=True,
            max_stalled_ticks=2,
            heal_min_consecutive_failures=2,
            heal_circuit_breaker_limit=3,
        ),
        ps_output_fn=ps_output,
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 7, 6, 9, 10, tzinfo=UTC),
    )

    kickstarts = [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
    assert len(kickstarts) == 1
    assert "com.brainlayer.index" in " ".join(kickstarts[0])
    assert "com.brainlayer.drain" not in " ".join(kickstarts[0])
    assert "kickstart:com.brainlayer.index" in result.actions
    assert any(
        condition == "heal:lock_holder_wedge" and str(holder_pid) in message and "brainlayer index" in message
        for condition, message in health_events
    )
    assert any(
        event.get("_type") == "heal" and event.get("lock_holder", {}).get("pid") == holder_pid for event in events
    )

    commands.clear()
    state_path.write_text(
        json.dumps(
            {
                "drain_drained_total": 10,
                "lock_holder_pid": holder_pid,
                "lock_holder_held_ticks": 1,
                "heal_failures": {"com.brainlayer.index:lock_holder_wedge": 3},
                "heal_tripped": ["com.brainlayer.index:lock_holder_wedge"],
            }
        ),
        encoding="utf-8",
    )

    run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            heal=True,
            max_stalled_ticks=2,
            heal_min_consecutive_failures=2,
            heal_circuit_breaker_limit=3,
        ),
        ps_output_fn=ps_output,
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 7, 6, 9, 15, tzinfo=UTC),
    )

    assert not [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]


def test_lock_holder_without_starved_drain_reports_holder_but_no_wedge(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    pidfile_dir = tmp_path / "pidfiles"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    drain_health_path.write_text(json.dumps({"drained_total": 11}), encoding="utf-8")
    holder_pid = os.getpid()
    _write_writer_pidfile(pidfile_dir, db_path, pid=holder_pid, start_time="holder-start")
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(pidfile_dir))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda _pid: "holder-start"))
    state_path.write_text(json.dumps({"drain_drained_total": 10}), encoding="utf-8")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            max_stalled_ticks=2,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
            f"{holder_pid} /opt/homebrew/bin/brainlayer index\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 7, 6, 9, 20, tzinfo=UTC),
    )

    assert result.ok is True
    payload = result.to_dict()
    assert payload["lock_holder"]["pid"] == holder_pid
    assert payload["lock_holder"]["held_ticks"] == 0
    assert "lock_holder_wedge" not in [issue.code for issue in result.issues]


def test_missing_embeddings_climb_resets_stall_counter(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=5, vector_rows=2)
    state_path.write_text(
        json.dumps(
            {
                "missing_vectors": 2,
                "stalled_ticks": 1,
                "ts": "2026-06-19T04:25:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path, max_stalled_ticks=2),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py "
            "--interval 1 --backlog-batch 128 --enrich-limit 25\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: None,
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "missing_embeddings_climbing" in issue_codes
    assert "missing_embeddings_not_draining" not in issue_codes
    assert result.stalled_ticks == 0
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["missing_vectors"] == 3
    assert saved["stalled_ticks"] == 0


def test_heal_state_write_preserves_missing_vector_history_when_count_fails(tmp_path):
    state_path = tmp_path / "health-state.json"
    state_path.write_text(
        json.dumps(
            {
                "missing_vectors": 7,
                "stalled_ticks": 1,
                "ts": "2026-06-19T04:25:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=tmp_path / "missing" / "brainlayer.db",
            state_path=state_path,
            heal=True,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0 --enrich-limit 25\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: None,
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    assert result.ok is False
    assert "missing_embeddings_count_failed" in [issue.code for issue in result.issues]
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["missing_vectors"] == 7
    assert saved["stalled_ticks"] == 1
    assert saved["heal_failures"]["com.brainlayer.hotlane-brainbar:hotlane_backlog_disabled"] == 1


def test_brainbar_canary_error_waits_until_repeated_failure_to_kickstart_brainbar(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=3, vector_rows=3)
    commands: list[list[str]] = []

    def failed_canary(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": "Error: Database not available"}],
                "isError": True,
            },
        }

    config = HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True)
    first_result = run_health_check(
        config,
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py "
            "--interval 1 --backlog-batch 128 --enrich-limit 25\n"
        ),
        socket_request_fn=failed_canary,
        command_runner=lambda args: commands.append(args),
        now_fn=lambda: datetime(2026, 6, 19, 4, 25, tzinfo=UTC),
    )

    assert first_result.ok is False
    assert "brain_search_canary_failed" in [issue.code for issue in first_result.issues]
    assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)

    second_result = run_health_check(
        config,
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py "
            "--interval 1 --backlog-batch 128 --enrich-limit 25\n"
        ),
        socket_request_fn=failed_canary,
        command_runner=lambda args: commands.append(args),
        now_fn=lambda: datetime(2026, 6, 19, 4, 30, tzinfo=UTC),
    )

    assert second_result.ok is False
    assert "brain_search_canary_failed" in [issue.code for issue in second_result.issues]
    assert any(
        command[:3] == ["launchctl", "kickstart", "-k"] and "com.brainlayer.brainbar-daemon" in " ".join(command)
        for command in commands
    )


def test_heal_min_consecutive_failures_can_be_overridden_by_env(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_HEAL_MIN_CONSECUTIVE_FAILURES", "3")

    assert HealthCheckConfig().heal_min_consecutive_failures == 3


def test_jsonl_backup_absence_alert_requires_multiple_nights_and_is_configurable(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS", "4")
    assert HealthCheckConfig().jsonl_backup_absence_alert_nights == 4

    monkeypatch.setenv("BRAINLAYER_JSONL_BACKUP_ABSENCE_ALERT_NIGHTS", "1")
    assert HealthCheckConfig().jsonl_backup_absence_alert_nights == 2


def test_health_check_launchagent_runs_every_five_minutes_and_heals():
    plist_path = REPO_ROOT / "scripts/launchd/com.brainlayer.health-check.plist"
    plist = plistlib.loads(plist_path.read_bytes())

    assert plist["Label"] == "com.brainlayer.health-check"
    assert plist["StartInterval"] == 300
    assert plist["RunAtLoad"] is True
    assert plist["ProgramArguments"][:3] == [
        "__BRAINLAYER_ENV_RUN__",
        "__BRAINLAYER_BIN__",
        "health-check",
    ]
    assert "--heal" in plist["ProgramArguments"]
    assert "KeepAlive" not in plist


def test_health_check_bootstraps_absent_default_launchd_labels_instead_of_kickstart_only(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    commands: list[list[str]] = []

    def command_runner(args: list[str]):
        commands.append(args)
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4 --enrich-limit 5\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 6, 20, 10, 0, tzinfo=UTC),
    )

    issue_codes = [issue.code for issue in result.issues]
    assert {"watch_unloaded", "drain_unloaded", "health_check_unloaded", "observability_unloaded"} <= set(issue_codes)
    assert not [command for command in commands if command[:2] == ["launchctl", "enable"]]
    assert [
        "launchctl",
        "bootstrap",
        f"gui/{__import__('os').getuid()}",
        str(Path("~/Library/LaunchAgents/com.brainlayer.watch.plist").expanduser()),
    ] in commands
    assert [
        "launchctl",
        "bootstrap",
        f"gui/{os.getuid()}",
        str(Path("~/Library/LaunchAgents/com.brainlayer.observability.plist").expanduser()),
    ] in commands
    assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)


def test_health_check_never_bootstraps_absent_enrichment(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    state_path.write_text(
        json.dumps(
            {
                "heal_failures": {"com.brainlayer.enrichment:enrichment_unloaded": 3},
                "heal_tripped": ["com.brainlayer.enrichment:enrichment_unloaded"],
            }
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []
    enrichment_bootstrapped = False

    def command_runner(args: list[str]):
        nonlocal enrichment_bootstrapped
        commands.append(args)
        if args[:2] == ["launchctl", "print"] and "com.brainlayer.enrichment" in args[2]:
            return (
                SimpleNamespace(returncode=0, stdout="", stderr="")
                if enrichment_bootstrapped
                else SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
            )
        if args[:2] == ["launchctl", "bootstrap"] and str(args[-1]).endswith("com.brainlayer.enrichment.plist"):
            enrichment_bootstrapped = True
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if args[:2] == ["launchctl", "print"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4 --enrich-limit 5\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 6, 21, 10, 0, tzinfo=UTC),
    )

    assert "enrichment_unloaded" not in [issue.code for issue in result.issues]
    assert not any("com.brainlayer.enrichment" in " ".join(command) for command in commands)
    assert not any(
        "com.brainlayer.enrichment" in " ".join(command) and command[:2] == ["launchctl", "bootstrap"]
        for command in commands
    )
    assert "bootstrap:com.brainlayer.enrichment" not in result.actions


def test_health_check_classifies_unloaded_label_recorded_in_active_pause_as_healthy(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    pause_path = tmp_path / "pause.sentinel"
    _make_db(db_path, total=1, vector_rows=1)
    pause_payload = {
        "labels": ["com.brainlayer.enrichment"],
        "created_at": "2026-08-02T09:00:00+00:00",
        "expires_at": "2026-08-02T11:00:00+00:00",
        "reason": "provenance safety",
    }
    pause_path.write_text(json.dumps(pause_payload), encoding="utf-8")
    commands: list[list[str]] = []

    def command_runner(args: list[str]):
        commands.append(args)
        if args[:2] == ["launchctl", "print"] and "com.brainlayer.enrichment" in args[2]:
            return SimpleNamespace(returncode=113, stdout="", stderr="Could not find service")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            pause_sentinel_path=pause_path,
            queue_dir=tmp_path / "queue",
            source_jsonl_globs=[],
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 8, 2, 10, 0, tzinfo=UTC),
    )

    enrichment_commands = [command for command in commands if "com.brainlayer.enrichment" in " ".join(command)]
    assert "enrichment_unloaded" not in [issue.code for issue in result.issues]
    assert result.ok is True
    assert not [command for command in enrichment_commands if command[:2] == ["launchctl", "bootstrap"]]
    assert not [command for command in enrichment_commands if command[:2] == ["launchctl", "enable"]]
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["pause_sentinel"] == pause_payload


def test_health_check_bootstraps_non_paused_labels_during_active_pause(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    queue_dir = tmp_path / "queue"
    pause_path = tmp_path / "pause.sentinel"
    _make_db(db_path, total=1, vector_rows=1)
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    pause_path.write_text(
        json.dumps(
            {
                "labels": ["com.brainlayer.enrichment"],
                "expires_at": "2026-08-02T11:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    loaded: set[str] = set()
    bootstrapped: list[str] = []

    def command_runner(args: list[str]):
        if args[:2] == ["launchctl", "print"]:
            label = args[2].rsplit("/", 1)[-1]
            return SimpleNamespace(returncode=0 if label in loaded else 113, stdout="", stderr="")
        if args[:2] == ["launchctl", "bootstrap"]:
            label = Path(args[-1]).stem
            loaded.add(label)
            bootstrapped.append(label)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            pause_sentinel_path=pause_path,
            queue_dir=queue_dir,
            source_jsonl_globs=[],
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: datetime(2026, 8, 2, 10, 0, tzinfo=UTC),
    )

    assert set(bootstrapped) == {
        "com.brainlayer.watch",
        "com.brainlayer.drain",
        "com.brainlayer.health-check",
        "com.brainlayer.observability",
    }


def test_health_check_surfaces_disabled_launchd_action(tmp_path, monkeypatch):
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    _make_db(db_path, total=1, vector_rows=1)
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    monkeypatch.setattr(
        health_check,
        "_bootstrap_if_absent",
        lambda label, _plist_path, _command_runner: f"disabled:{label}",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=tmp_path / "health-state.json",
            queue_dir=queue_dir,
            source_jsonl_globs=[],
            heal=True,
            heal_min_consecutive_failures=1,
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 8, 2, 10, 0, tzinfo=UTC),
    )

    assert "disabled:com.brainlayer.watch" in result.actions
    assert "disabled:com.brainlayer.enrichment" not in result.actions


def test_run_health_check_references_mode_d_detector_helpers():
    source = inspect.getsource(health_check._run_health_check_locked)

    for helper_name in ("_pause_sentinel_state", "_source_recent", "_queue_stats", "_path_age_seconds"):
        assert helper_name in source


def test_health_check_reports_watcher_stalled_drain_no_progress_and_queue_backed_up(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    offsets_path = tmp_path / "offsets.json"
    watcher_health_path = tmp_path / "watcher-health.json"
    drain_health_path = tmp_path / "drain-health.json"
    queue_dir = tmp_path / "queue"
    source_dir = tmp_path / "source"
    queue_dir.mkdir()
    source_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)

    now = datetime(2026, 6, 20, 10, 0, tzinfo=UTC)
    offsets_path.write_text("{}", encoding="utf-8")
    watcher_health_path.write_text(json.dumps({"poll_count": 5}), encoding="utf-8")
    drain_health_path.write_text(json.dumps({"drained_total": 10}), encoding="utf-8")
    queue_file = queue_dir / "watcher-test.jsonl"
    queue_file.write_text("{}\n", encoding="utf-8")
    source_file = source_dir / "session.jsonl"
    source_file.write_text("{}\n", encoding="utf-8")
    old_mtime = (now - timedelta(seconds=1000)).timestamp()
    recent_mtime = (now - timedelta(seconds=30)).timestamp()
    os.utime(offsets_path, (old_mtime, old_mtime))
    os.utime(watcher_health_path, (old_mtime, old_mtime))
    os.utime(drain_health_path, (old_mtime, old_mtime))
    os.utime(queue_file, (old_mtime, old_mtime))
    os.utime(source_file, (recent_mtime, recent_mtime))
    state_path.write_text(
        json.dumps({"watcher_poll_count": 5, "drain_drained_total": 10}),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(
            db_path=db_path,
            state_path=state_path,
            offsets_path=offsets_path,
            watcher_health_path=watcher_health_path,
            drain_health_path=drain_health_path,
            queue_dir=queue_dir,
            source_jsonl_globs=[str(source_dir / "*.jsonl")],
            max_offsets_age_seconds=300,
            queue_auto_heal_count=1,
            queue_page_count=1,
        ),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: now,
    )

    issue_codes = [issue.code for issue in result.issues]
    assert "watcher_stalled" in issue_codes
    assert "drain_no_progress" in issue_codes
    assert "queue_backed_up" in issue_codes


def _queue_backlog_config(tmp_path, *, heal: bool) -> tuple[HealthCheckConfig, Path, Path, Path]:
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    queue_dir = tmp_path / "queue"
    pause_path = tmp_path / "pause.sentinel"
    queue_dir.mkdir()
    _make_db(db_path, total=1, vector_rows=1)
    config = HealthCheckConfig(
        db_path=db_path,
        state_path=state_path,
        queue_dir=queue_dir,
        pause_sentinel_path=pause_path,
        offsets_path=tmp_path / "offsets.json",
        watcher_health_path=tmp_path / "watcher-health.json",
        drain_health_path=tmp_path / "drain-health.json",
        pending_stores_path=tmp_path / "pending-stores.jsonl",
        source_jsonl_globs=[],
        queue_auto_heal_count=1,
        queue_page_count=1,
        heal_min_consecutive_failures=1,
        heal=heal,
    )
    return config, state_path, queue_dir, pause_path


@pytest.mark.parametrize(
    ("missing", "vectors", "restart_ticks"),
    [
        ([3, 11, 6, 14, 1, 12], [100, 101, 102, 103, 104, 105], []),
        ([3, 11, 14, 18], [100, 101, 102, 103], [2, 3]),
        ([3, 3, 3], [100, 101, 102], [2]),
        ([3, 3, 3], [100, 100, 100], [2]),
        ([3, 11, 14], [100, 100, 100], [2]),
        ([3, 11, 14, 18], [100, 99, 99, 99], [2, 3]),
    ],
)
def test_hotlane_restart_uses_missing_progress_not_drain_vectors(tmp_path, missing, vectors, restart_ticks):
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    config.job_alert_path = tmp_path / "job-alerts.json"
    config.job_alert_path.write_text(json.dumps({"wal-checkpoint": "checkpoint busy"}))
    for tick, (missing_count, vector_count) in enumerate(zip(missing, vectors, strict=True)):
        db_path = tmp_path / f"sample-{tick}.db"
        _make_db(db_path, total=vector_count + missing_count, vector_rows=vector_count)
        commands = []
        result = _run_queue_backlog_health(
            replace(config, db_path=db_path),
            _loaded_launchd_runner(commands),
            now=datetime(2026, 9, 8, 11, 30, tzinfo=UTC) + timedelta(minutes=5 * tick),
        )
        kicks = [command for command in commands if command[:3] == ["launchctl", "kickstart", "-k"]]
        assert kicks == (
            [["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brainlayer.hotlane-brainbar"]]
            if tick in restart_ticks
            else []
        )
        assert "job_alert_wal-checkpoint" in [issue.code for issue in result.issues]
        assert json.loads(config.job_alert_path.read_text()) == {"wal-checkpoint": "checkpoint busy"}
        assert json.loads(state_path.read_text())["missing_vectors"] == missing_count


@pytest.mark.parametrize("intermittent_busy", [False, True])
def test_alternating_rise_flat_stall_heals_even_with_transient_query_failures(tmp_path, monkeypatch, intermittent_busy):
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    config.heal_min_consecutive_failures = 2
    real_scan = health_check.sample_missing_embeddings
    outcomes = []
    for tick, missing in enumerate([3, 5, 5, 7, 7, 9, 9, 11, 11, 13]):
        db = tmp_path / f"alternating-{tick}.db"
        _make_db(db, total=100 + missing, vector_rows=100)
        now = datetime(2026, 9, 8, 11, 30, tzinfo=UTC) + timedelta(minutes=10 * tick)
        if intermittent_busy and tick:
            before = json.loads(state_path.read_text())
            with monkeypatch.context() as patch:

                def busy_count(*_args, **_kwargs):
                    raise sqlite3.OperationalError("database is locked")

                patch.setattr(health_check, "sample_missing_embeddings", busy_count)
                result = _run_queue_backlog_health(config, _loaded_launchd_runner([]), now=now - timedelta(minutes=5))
            issue = next(issue for issue in result.issues if issue.code == "missing_embeddings_count_failed")
            assert issue.severity == "warning"
            after = json.loads(state_path.read_text())
            for key in (
                "missing_vectors",
                "hotlane_stalled_ticks",
                "hotlane_missing_vectors",
                "hotlane_sample_at",
                "heal_failures",
            ):
                assert after[key] == before[key]
        assert health_check.sample_missing_embeddings is real_scan
        commands = []
        _run_queue_backlog_health(replace(config, db_path=db), _loaded_launchd_runner(commands), now=now)
        if any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands):
            outcomes.append(tick)
    assert outcomes == [3]


@pytest.mark.parametrize("old_stalls", [True, "2", -1, 1.5])
def test_rapid_heal_checks_do_not_count_stalls_and_reject_invalid_old_counter(tmp_path, old_stalls):
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    _make_db(tmp_path / "missing.db", total=4, vector_rows=1)
    config.db_path = tmp_path / "missing.db"
    state_path.write_text(json.dumps({"missing_vectors": 3, "stalled_ticks": old_stalls}))
    for tick in range(5):
        commands = []
        result = _run_queue_backlog_health(
            config,
            _loaded_launchd_runner(commands),
            now=datetime(2026, 9, 8, 11, 30, tzinfo=UTC) + timedelta(seconds=tick),
        )
        assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
        assert result.stalled_ticks == 0
        assert json.loads(state_path.read_text())["hotlane_stalled_ticks"] == 0


@pytest.mark.parametrize("drain_state", ["fresh", "stale", "unknown", "stalled", "flat"])
def test_draining_queue_resets_breaker_only_with_healthy_progress(tmp_path, monkeypatch, drain_state):
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    key = "com.brainlayer.drain:queue_backed_up"
    state_path.write_text(
        json.dumps({"drain_drained_total": 10, "queue_count": 7000, "heal_failures": {key: 11}, "heal_tripped": [key]})
    )
    backlog = iter([6147, 5101, 4034, 2954, 1820, 759])
    monkeypatch.setattr(health_check, "_queue_stats", lambda *_args: (next(backlog), 10000, 1))
    for tick in range(6):
        payload = {"drained_total": 11 + tick, "updated_at": "2026-09-08T11:30:00Z", "state": "ok"}
        if drain_state == "stale":
            payload["updated_at"] = "2026-09-08T11:00:00Z"
        elif drain_state == "unknown":
            payload.pop("updated_at")
        elif drain_state == "stalled":
            payload["state"] = "drain_progress_stalled"
        elif drain_state == "flat":
            payload["drained_total"] = 10
        config.drain_health_path.write_text(json.dumps(payload))
        commands = []
        result = _run_queue_backlog_health(config, _loaded_launchd_runner(commands))
        assert "queue_backed_up" in [issue.code for issue in result.issues]
        saved = json.loads(state_path.read_text())
        if drain_state == "fresh":
            assert key not in saved["heal_tripped"]
            assert key not in saved["heal_failures"]
            assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
            assert "queue draining" in next(issue.message for issue in result.issues if issue.code == "queue_backed_up")
        else:
            assert key in saved["heal_tripped"]


def test_queue_recovery_does_not_disable_healing_for_a_later_stall(tmp_path):
    config, state_path, queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    (queue / "store.jsonl").write_text('{"kind":"store_memory"}\n')
    key = "com.brainlayer.drain:queue_backed_up"
    state_path.write_text(
        json.dumps({"drain_drained_total": 10, "queue_count": 1, "heal_failures": {key: 11}, "heal_tripped": [key]})
    )
    config.drain_health_path.write_text(
        json.dumps({"drained_total": 11, "updated_at": "2026-09-08T11:30:00Z", "state": "ok"})
    )
    _run_queue_backlog_health(config, _loaded_launchd_runner([]))
    commands = []
    result = _run_queue_backlog_health(config, _loaded_launchd_runner(commands))
    assert ["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/com.brainlayer.drain"] in commands
    assert "heal=failing" not in next(issue.message for issue in result.issues if issue.code == "queue_backed_up")


def test_growing_queue_with_trickle_drain_retains_breaker(tmp_path, monkeypatch):
    config, state_path, _queue, _pause = _queue_backlog_config(tmp_path, heal=True)
    key = "com.brainlayer.drain:queue_backed_up"
    state_path.write_text(
        json.dumps({"queue_count": 1000, "drain_drained_total": 10, "heal_failures": {key: 11}, "heal_tripped": [key]})
    )
    counts = iter([1500, 2000, 2500])
    monkeypatch.setattr(health_check, "_queue_stats", lambda *_args: (next(counts), 10000, 1))
    for tick in range(3):
        config.drain_health_path.write_text(
            json.dumps({"drained_total": 11 + tick, "updated_at": "2026-09-08T11:30:00Z", "state": "ok"})
        )
        _run_queue_backlog_health(config, _loaded_launchd_runner([]))
        assert key in json.loads(state_path.read_text())["heal_tripped"]


def _loaded_launchd_runner(commands: list[list[str]]) -> Callable[[list[str]], SimpleNamespace]:
    def run(command: list[str]) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def _run_queue_backlog_health(config, command_runner, *, now=None):
    return run_health_check(
        config,
        ps_output_fn=_ps_output_stub(
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=command_runner,
        now_fn=lambda: now or datetime(2026, 9, 8, 11, 30, tzinfo=UTC),
    )


def _capture_queue_notifications(monkeypatch) -> list[tuple[str, str]]:
    monkeypatch.delenv("BRAINLAYER_LAUNCHD_ENRICHMENT_ENABLED", raising=False)
    monkeypatch.delenv("BRAINLAYER_ENRICH_ENABLED", raising=False)
    notifications: list[tuple[str, str]] = []
    monkeypatch.setattr(
        health_check,
        "_log_health_event",
        lambda condition, message, **_kwargs: notifications.append(
            ("BrainLayer queue backlog" if condition == "queue_backlog" else condition, message)
        ),
    )
    return notifications


def test_pause_aware_heal_decision_blocks_only_an_entirely_paused_enrichment_queue(tmp_path):
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    queue_file = queue_dir / "enrichment-one.jsonl"
    queue_file.write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_payload = {
        "paused_at": "2026-08-04T13:50:36Z",
        "labels": ["com.brainlayer.enrichment"],
    }

    def explanation():
        return health_check._legacy_queue_hold_explanation(queue_dir, 1, pause_payload=pause_payload, pause_active=True)

    reason = explanation()
    assert (
        reason
        == "historical metadata updates held by maintenance sentinel since 2026-08-04; drain restart would be a no-op"
    )

    queue_file.write_text('{"kind":"store_memory"}\n', encoding="utf-8")
    assert explanation() is None

    queue_file.write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_payload["labels"] = ["custom.enrichment"]
    assert explanation() is None

    summary = health_check._queue_heal_summary(
        config=HealthCheckConfig(),
        result=health_check.HealthCheckResult(checked_at="now", ok=False),
        blocking_reason="superseded by lock_holder_wedge",
        previous_failures={"com.brainlayer.drain:queue_backed_up": 85},
        heal_failures={},
        heal_tripped=set(),
        backlog_issue_active=True,
    )
    assert summary == "heal=skipped heal_failures=85 reason=superseded by lock_holder_wedge"


def test_paused_enrichment_backlog_reports_skipped_heal_and_prior_failure_count(tmp_path, monkeypatch):
    config, state_path, queue_dir, pause_path = _queue_backlog_config(tmp_path, heal=True)
    (queue_dir / "enrichment-paused.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_path.write_text(
        json.dumps({"paused_at": "2026-08-04T13:50:36Z", "labels": ["com.brainlayer.enrichment"]}),
        encoding="utf-8",
    )
    state_path.write_text(
        json.dumps({"drain_drained_total": 10, "heal_failures": {"com.brainlayer.drain:queue_backed_up": 85}}),
        encoding="utf-8",
    )
    snapshot = {"drained_total": 10, "updated_at": "2026-09-08T11:30:00Z", "state": "drain_progress_stalled"}
    config.drain_health_path.write_text(json.dumps(snapshot), encoding="utf-8")
    commands: list[list[str]] = []
    notifications = _capture_queue_notifications(monkeypatch)

    result = _run_queue_backlog_health(config, _loaded_launchd_runner(commands))

    queue_issue = next(issue for issue in result.issues if issue.code == "queue_backed_up")
    assert "heal=skipped" in queue_issue.message and "heal_failures=85" in queue_issue.message
    assert "historical metadata updates held by maintenance sentinel since 2026-08-04" in queue_issue.message
    assert "drain restart would be a no-op" in queue_issue.message
    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 1
    assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
    assert "drain_no_progress" not in [issue.code for issue in result.issues]
    assert "drain_progress_stalled" not in [issue.code for issue in result.issues]
    snapshot["updated_at"] = "2026-09-08T11:20:00Z"
    config.drain_health_path.write_text(json.dumps(snapshot), encoding="utf-8")
    stale_result = _run_queue_backlog_health(config, _loaded_launchd_runner([]))
    assert "drain_liveness_stalled" in [issue.code for issue in stale_result.issues]
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert "com.brainlayer.drain:queue_backed_up" not in saved["heal_failures"]


def test_paused_enrichment_backlog_below_page_threshold_never_heals_or_toasts(tmp_path, monkeypatch):
    config, _state_path, queue_dir, pause_path = _queue_backlog_config(tmp_path, heal=True)
    config = replace(
        config,
        queue_auto_heal_count=25,
        queue_page_count=200,
        heal_min_consecutive_failures=2,
    )
    for index in range(30):
        (queue_dir / f"enrichment-{index}.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_path.write_text(
        json.dumps(
            {
                "paused_at": "2026-09-08T11:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z",
                "labels": ["com.brainlayer.enrichment"],
            }
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []
    notifications = _capture_queue_notifications(monkeypatch)

    results = [_run_queue_backlog_health(config, _loaded_launchd_runner(commands)) for _ in range(4)]

    for result in results:
        queue_issue = next(issue for issue in result.issues if issue.code == "queue_backed_up")
        assert "heal=skipped" in queue_issue.message
        assert "drain restart would be a no-op" in queue_issue.message
    assert not any(command[:3] == ["launchctl", "kickstart", "-k"] for command in commands)
    assert notifications == []


def test_unpaused_enrichment_backlog_below_page_threshold_still_heals(tmp_path, monkeypatch):
    config, _state_path, queue_dir, _pause_path = _queue_backlog_config(tmp_path, heal=True)
    config = replace(
        config,
        queue_auto_heal_count=25,
        queue_page_count=200,
        heal_min_consecutive_failures=2,
    )
    for index in range(30):
        (queue_dir / f"enrichment-{index}.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    commands: list[list[str]] = []
    _capture_queue_notifications(monkeypatch)

    for _ in range(4):
        _run_queue_backlog_health(config, _loaded_launchd_runner(commands))

    assert [
        "launchctl",
        "kickstart",
        "-k",
        f"gui/{os.getuid()}/com.brainlayer.drain",
    ] in commands


def test_unpaused_backlog_still_attempts_drain_heal_and_reports_outcome(tmp_path, monkeypatch):
    config, _state_path, queue_dir, _pause_path = _queue_backlog_config(tmp_path, heal=True)
    (queue_dir / "watcher-live.jsonl").write_text("{}\n", encoding="utf-8")
    commands: list[list[str]] = []
    notifications = _capture_queue_notifications(monkeypatch)

    result = _run_queue_backlog_health(config, _loaded_launchd_runner(commands))

    assert [
        "launchctl",
        "kickstart",
        "-k",
        f"gui/{os.getuid()}/com.brainlayer.drain",
    ] in commands
    queue_issue = next(issue for issue in result.issues if issue.code == "queue_backed_up")
    assert "heal=attempted" in queue_issue.message
    assert "action=kickstart:com.brainlayer.drain" in queue_issue.message
    assert "heal_failures=1" in queue_issue.message
    queue_page = next(message for title, message in notifications if title == "BrainLayer queue backlog")
    assert "heal=attempted" in queue_page
    assert "action=kickstart:com.brainlayer.drain" in queue_page


def test_pause_explained_backlog_logs_once_per_signature_until_pause_lifts(tmp_path, monkeypatch):
    config, _state_path, queue_dir, pause_path = _queue_backlog_config(tmp_path, heal=False)
    (queue_dir / "enrichment-one.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_path.write_text(
        json.dumps({"paused_at": "2026-08-04T13:50:36Z", "labels": ["com.brainlayer.enrichment"]}),
        encoding="utf-8",
    )
    notifications = _capture_queue_notifications(monkeypatch)

    def run():
        return _run_queue_backlog_health(config, lambda _command: SimpleNamespace(returncode=0, stdout="", stderr=""))

    run()
    run()
    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 1

    (queue_dir / "enrichment-two.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    run()
    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 2

    pause_path.unlink()
    run()
    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 3


@pytest.mark.parametrize(
    "queue_kinds",
    [
        ["watcher_chunk", "watcher_chunk", "watcher_chunk"],
        ["enrichment_update", "watcher_chunk", "enrichment_update"],
    ],
    ids=["watcher-only", "mixed"],
)
def test_enrichment_pause_does_not_silence_unexplained_backlog(
    tmp_path,
    monkeypatch,
    queue_kinds,
):
    config, _state_path, queue_dir, pause_path = _queue_backlog_config(tmp_path, heal=False)
    for index, kind in enumerate(queue_kinds):
        (queue_dir / f"queued-{index}.jsonl").write_text(
            json.dumps({"kind": kind}) + "\n",
            encoding="utf-8",
        )
    pause_path.write_text(
        json.dumps({"paused_at": "2026-08-04T13:50:36Z", "labels": ["com.brainlayer.enrichment"]}),
        encoding="utf-8",
    )
    notifications = _capture_queue_notifications(monkeypatch)

    _run_queue_backlog_health(
        config,
        lambda _command: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 1


def test_unchanged_unexplained_backlog_pages_every_check(tmp_path, monkeypatch):
    config, _state_path, queue_dir, _pause_path = _queue_backlog_config(tmp_path, heal=False)
    (queue_dir / "watcher-stuck.jsonl").write_text("{}\n", encoding="utf-8")
    notifications = _capture_queue_notifications(monkeypatch)

    for _ in range(2):
        _run_queue_backlog_health(config, lambda _command: SimpleNamespace(returncode=0, stdout="", stderr=""))

    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 2


def test_disabled_enrichment_backlog_pages_immediately_after_reenable(tmp_path, monkeypatch):
    config, state_path, queue_dir, _pause_path = _queue_backlog_config(tmp_path, heal=False)
    (queue_dir / "enrichment-one.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    notifications = _capture_queue_notifications(monkeypatch)

    def runner(_command):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setenv("BRAINLAYER_LAUNCHD_ENRICHMENT_ENABLED", "0")

    _run_queue_backlog_health(config, runner)

    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 1
    assert "queue_backlog_notice" in json.loads(state_path.read_text(encoding="utf-8"))

    monkeypatch.delenv("BRAINLAYER_LAUNCHD_ENRICHMENT_ENABLED")
    _run_queue_backlog_health(config, runner)

    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 2


def test_old_paused_queue_below_auto_heal_count_does_not_page(tmp_path, monkeypatch):
    config, _state_path, queue_dir, pause_path = _queue_backlog_config(tmp_path, heal=True)
    config = replace(config, queue_auto_heal_count=25, queue_page_oldest_seconds=0)
    (queue_dir / "enrichment-old.jsonl").write_text(ENRICHMENT_EVENT, encoding="utf-8")
    pause_path.write_text('{"labels":["com.brainlayer.enrichment"]}', encoding="utf-8")
    notifications = _capture_queue_notifications(monkeypatch)

    _run_queue_backlog_health(config, lambda _command: SimpleNamespace(returncode=0, stdout="", stderr=""))

    assert [title for title, _message in notifications].count("BrainLayer queue backlog") == 1


def test_success_tick_clears_heal_breaker_state(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=1, vector_rows=1)
    state_path.write_text(
        json.dumps(
            {
                "heal_failures": {"com.brainlayer.watch:watch_unloaded": 3},
                "heal_tripped": ["com.brainlayer.watch:watch_unloaded"],
                "missing_vectors": 0,
            }
        ),
        encoding="utf-8",
    )

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=state_path),
        ps_output_fn=lambda: "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 4\n",
        socket_request_fn=_ok_canary,
        command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: datetime(2026, 6, 20, 10, 0, tzinfo=UTC),
    )

    assert result.ok is True
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["heal_failures"] == {}
    assert saved["heal_tripped"] == []


def test_drain_launchagent_is_long_lived_keepalive_daemon():
    plist_path = REPO_ROOT / "scripts/launchd/com.brainlayer.drain.plist"
    plist = plistlib.loads(plist_path.read_bytes())

    assert plist["Label"] == "com.brainlayer.drain"
    assert plist["KeepAlive"] is True
    assert plist["RunAtLoad"] is True
    assert plist["ThrottleInterval"] == 10
    assert "--once" not in plist["ProgramArguments"]
    assert "WatchPaths" not in plist
    assert "QueueDirectories" not in plist


def _ps_output_stub(output: str) -> Callable[[], str]:
    """A named factory instead of a lambda: no trivial closure, and each call binds its own
    value, so a loop variable can never leak into it."""

    def _ps_output() -> str:
        return output

    return _ps_output


def _clock_at(minute: int) -> Callable[[], datetime]:
    def _now() -> datetime:
        return datetime(2026, 6, 19, 4, minute, tzinfo=UTC)

    return _now


def _empty_canary(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
    """The socket answered -- proof the daemon is alive -- with zero rows."""
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": "Found 0 results for 'agentopology'"}],
            "isError": False,
        },
    }


def test_empty_canary_is_healthy_and_never_kickstarts_a_live_brainbar_daemon(tmp_path):
    """Measured on the M1, 2026-09-06: heal_failures reached 97 for this exact key.

    Restarting a daemon that is answering cannot put content into an index, so the
    remedy provably never fixed the symptom -- it only churned the daemon.
    """
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=3, vector_rows=3)
    commands: list[list[str]] = []

    config = HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True)
    ps_output = (
        "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 128 --enrich-limit 25\n"
    )

    # Far more cycles than the consecutive-failure threshold the failed-canary path needs.
    for minute in range(25, 55, 5):
        result = run_health_check(
            config,
            ps_output_fn=_ps_output_stub(ps_output),
            socket_request_fn=_empty_canary,
            command_runner=commands.append,
            now_fn=_clock_at(minute),
        )
        assert result.ok is True
        assert result.canary_ok is True
        assert result.canary_status == "empty"
        assert result.canary_result_count == 0
        assert not [issue for issue in result.issues if issue.code.startswith("brain_search_canary_")]

    assert not any(
        "com.brainlayer.brainbar-daemon" in " ".join(command)
        for command in commands
        if command[:3] == ["launchctl", "kickstart", "-k"]
    ), commands
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["canary_status"] == "empty"
    assert saved["canary_result_count"] == 0
    assert not [key for key in saved["heal_failures"] if "brain_search_canary" in key]


def test_failed_retrieval_still_kickstarts_the_daemon(tmp_path):
    """A returned isError is a failed retrieval, not an empty corpus."""
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=3, vector_rows=3)
    commands: list[list[str]] = []

    def failed_canary(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": "Error: Database not available"}],
                "isError": True,
            },
        }

    config = HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True)
    ps_output = (
        "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 128 --enrich-limit 25\n"
    )
    for minute in (25, 30):
        result = run_health_check(
            config,
            ps_output_fn=_ps_output_stub(ps_output),
            socket_request_fn=failed_canary,
            command_runner=commands.append,
            now_fn=_clock_at(minute),
        )
        assert result.canary_status == "retrieval_failed"
        assert "brain_search_canary_failed" in [issue.code for issue in result.issues]

    assert any(
        command[:3] == ["launchctl", "kickstart", "-k"] and "com.brainlayer.brainbar-daemon" in " ".join(command)
        for command in commands
    )
    assert json.loads(state_path.read_text(encoding="utf-8"))["canary_status"] == "retrieval_failed"


def test_transport_error_is_distinct_and_still_kickstarts_the_daemon(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    state_path = tmp_path / "health-state.json"
    _make_db(db_path, total=3, vector_rows=3)
    commands: list[list[str]] = []

    def timed_out_canary(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
        raise TimeoutError("socket read timed out")

    config = HealthCheckConfig(db_path=db_path, state_path=state_path, heal=True)
    ps_output = (
        "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 128 --enrich-limit 25\n"
    )
    for minute in (25, 30):
        result = run_health_check(
            config,
            ps_output_fn=_ps_output_stub(ps_output),
            socket_request_fn=timed_out_canary,
            command_runner=commands.append,
            now_fn=_clock_at(minute),
        )
        assert result.canary_status == "transport_failed"
        assert "brain_search_canary_failed" in [issue.code for issue in result.issues]

    assert any(
        command[:3] == ["launchctl", "kickstart", "-k"] and "com.brainlayer.brainbar-daemon" in " ".join(command)
        for command in commands
    )
    assert json.loads(state_path.read_text(encoding="utf-8"))["canary_status"] == "transport_failed"


@pytest.mark.parametrize(
    "response",
    [
        [],
        "not-an-object",
        {},
        {"jsonrpc": "2.0", "id": 1, "result": {}},
        {"jsonrpc": "2.0", "id": 1, "result": {"content": "not-an-array"}},
        {"jsonrpc": "2.0", "id": 1, "result": {"content": []}},
        {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text"}]}},
    ],
    ids=[
        "top-level-list",
        "top-level-scalar",
        "missing-result",
        "missing-content",
        "non-array-content",
        "empty-content",
        "missing-text",
    ],
)
def test_malformed_canary_content_fails_closed_as_retrieval_failure(tmp_path, response):
    db_path = tmp_path / "brainlayer.db"
    _make_db(db_path, total=3, vector_rows=3)

    def missing_content(_socket_path: Path, _query: str, _timeout_seconds: float) -> dict:
        return response

    result = run_health_check(
        HealthCheckConfig(db_path=db_path, state_path=tmp_path / "health-state.json"),
        ps_output_fn=lambda: (
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py "
            "--interval 1 --backlog-batch 128 --enrich-limit 25\n"
        ),
        socket_request_fn=missing_content,
        command_runner=lambda _args: None,
        now_fn=_clock_at(25),
    )

    assert result.ok is False
    assert result.canary_ok is False
    assert result.canary_status == "retrieval_failed"
    assert "brain_search_canary_failed" in [issue.code for issue in result.issues]


@pytest.mark.parametrize("label", ["com.brainlayer.enrich", "com.brainlayer.enrichment"])
def test_health_helpers_refuse_retired_labels_even_with_stale_configuration(label, tmp_path):
    commands = []

    def runner(args):
        commands.append(args)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert health_check._kickstart(label, runner) == f"retired:{label}"
    assert health_check._bootstrap_if_absent(label, tmp_path / "stale.plist", runner) == f"retired:{label}"
    assert health_check._launchd_label_loaded(label, runner) is None
    assert health_check._launchd_process_state(label, runner) is None
    assert commands == []


@pytest.mark.parametrize(
    "completeness,scanned,missing,reason",
    [
        ("partial", 1864, n, r)
        for n in (0, 1, 7)
        for r in ("instruction_limit", "time_limit", "page_limit", "window_end")
    ]
    + [
        ("complete", 1864, 7, ""),
        ("partial", 0, 0, "instruction_limit"),
        ("unknown", 1864, 0, "unexpected"),
        ("partial", 1864, 0, "unexpected"),
        ("unknown", 0, 0, "SQL failure"),
        ("unknown", 0, 0, "Unexpected failure"),
    ],
)
def test_vector_scan_notice_contract(tmp_path, monkeypatch, completeness, scanned, missing, reason):
    config, state_path, *_ = _queue_backlog_config(tmp_path, heal=False)
    scan = health_check.MissingEmbeddingScan(completeness=completeness, scanned=scanned, missing=missing, reason=reason)

    def sample(*args, **kwargs):
        if reason == "SQL failure":
            raise sqlite3.OperationalError("broken query")
        if reason == "Unexpected failure":
            raise RuntimeError("broken scan")
        return scan

    monkeypatch.setattr(health_check, "sample_missing_embeddings", sample)
    result = _run_queue_backlog_health(config, _loaded_launchd_runner([]))
    issues = {i.code: i.message for i in result.issues if i.code.startswith("missing_embeddings_")}
    routine = (
        completeness == "partial"
        and scanned > 0
        and reason in {"instruction_limit", "time_limit", "page_limit", "window_end"}
    )
    assert ("missing_embeddings_scan_incomplete" in issues) == (completeness != "complete" and not routine)
    if "missing_embeddings_scan_incomplete" in issues:
        assert issues["missing_embeddings_scan_incomplete"] == (
            "The vector check could not finish. The current backlog is not verified by this check."
        )
    if missing and completeness != "complete":
        assert issues["missing_embeddings_backlog"] == (
            f"At least {missing:,} checked {'chunk is' if missing == 1 else 'chunks are'} waiting for vectors. "
            "See Vector backlog for the latest full count."
        )
    assert result.missing_vectors == (missing if completeness == "complete" else None)
    failed = reason in {"SQL failure", "Unexpected failure"}
    saved = json.loads(state_path.read_text())["missing_embedding_scan"]
    assert saved["scanned"] == (0 if failed else scanned)
    # BrainBar maps these stable codes to plain text; the exception text stays in the issue message.
    stable = {"SQL failure": "sql_error", "Unexpected failure": "unexpected"}
    assert saved["reason"] == stable.get(reason, reason)
    assert ("missing_embeddings_count_failed" in issues) == failed
    if failed:
        assert ("broken query" if reason == "SQL failure" else "broken scan") in issues[
            "missing_embeddings_count_failed"
        ]
    assert all(
        r not in " ".join(issues.values())
        for r in ("instruction_limit", "time_limit", "page_limit", "window_end", "scanned 1864 rows")
    )


def test_an_old_shape_watcher_payload_turns_ingest_amber_on_the_third_check(tmp_path):
    """Fail-closed (#1783): a heartbeat without its stall fields is not a no-stall reading."""
    now = datetime(2026, 10, 18, 18, tzinfo=UTC)
    config, watcher, drain, backup = _idle_machine(tmp_path, now, None)
    seen = []
    for tick in range(4):
        sample = now + timedelta(minutes=5 * tick)
        watcher.write_text(json.dumps({"updated_at": sample.isoformat(), "poll_count": 100 + tick}))
        drain.write_text(json.dumps({"updated_at": sample.isoformat(), "drain_cycles": 100 + tick, "drained_total": 0}))
        backup.write_text(
            json.dumps({"attempted_at": sample.isoformat(), "status": "no-op", "verified": True, "message": "x"}) + "\n"
        )
        _idle_tick(config, sample, None)
        active = json.loads(config.badge_state_path.read_text())["alerts"]["active"]
        seen.append({issue["code"]: issue["severity"] for issue in active}.get("outcome_ingest"))
    assert seen == [None, None, "warning", "warning"]


@pytest.mark.parametrize("age,color", [(86400, "amber"), (86401, "red")])
def test_held_notes_report(tmp_path, monkeypatch, age, color):
    from brainlayer import doctor

    monkeypatch.setenv("HOME", str(tmp_path))
    config, state, queue, _ = _queue_backlog_config(tmp_path, heal=False)
    now = datetime(2026, 9, 8, 11, 30, tzinfo=UTC)
    side = queue / "a.jsonl.held"
    first = '{"content":"private fixture","fallback_source_path":"missing"}\n'
    side.write_text(first * 2 + first.replace("missing", "another"))
    (queue / "cut.jsonl.held").write_text('{"content":"private fixture')
    os.utime(side, (now.timestamp() - age,) * 2)
    (queue / "b.jsonl.held").touch()
    result = _run_queue_backlog_health(config, _loaded_launchd_runner([]), now=now)
    report = doctor.DoctorResult(now.isoformat(), True, 0)
    doctor._check_queue_drain(
        doctor.DoctorConfig(db_path=config.db_path, queue_dir=queue, drain_health_path=config.drain_health_path),
        report,
        True,
        now,
        lambda: now,
    )
    (issue,) = [i for i in result.issues if i.code.startswith("held_queue")]
    (check,) = [i for i in report.issues if i.code == issue.code]
    assert issue.message == check.message
    assert "2 held" in issue.message and "2026-09-07" in issue.message and "restore" in issue.message
    assert "1 unreadable" in issue.message and "move" in issue.message and "scopes.yaml" in issue.message
    assert "private fixture" not in issue.message
    assert issue.severity == ("critical" if age > 86400 else "warning")
    assert check.severity == ("fatal" if age > 86400 else "warning")
    assert json.loads(state.read_text())["verdict"]["checks"]["stores"]["state"] == color


def test_held_storage_evidence_and_strict_doctor(tmp_path, monkeypatch):
    import apsw

    from brainlayer import doctor
    from brainlayer.held_queue import held_queue_issue

    now = datetime.now(UTC) + timedelta(days=2)
    side = tmp_path / "a.jsonl.held"
    db = tmp_path / "copy.db"
    event = {"fallback_source_path": "missing", "chunk_id": "fallback-1234567890abcdef"}
    side.write_text(json.dumps(event) + "\n")
    code, message = held_queue_issue(tmp_path, db, now)
    assert code == "held_queue" and "unverified" in message and not db.exists()
    _make_db(db, total=1, vector_rows=1)
    side.write_text(json.dumps({**event, "chunk_id": "chunk-0"}) + "\n")
    assert held_queue_issue(tmp_path, db, now)[0] == "held_queue_overdue"
    side.write_text(json.dumps(event) + "\n")
    assert held_queue_issue(tmp_path, db, now)[0] == "held_queue_overdue"

    def unavailable(_db):
        raise apsw.CantOpenError("strict snapshot unavailable")

    monkeypatch.setattr(doctor, "_doctor_db_snapshot", unavailable)
    config = doctor.DoctorConfig(db_path=db, queue_dir=tmp_path, drain_health_path=tmp_path / "health", read_only=True)
    report = doctor.DoctorResult(now.isoformat(), True, 0)
    doctor._check_queue_drain(config, report, True, now, lambda: now)
    (issue,) = [item for item in report.issues if item.code.startswith("held_queue")]
    assert issue.severity == "warning" and "unverified" in issue.message


def test_damaged_hold_alone_is_visible(tmp_path):
    from brainlayer.held_queue import held_queue_issue

    side = tmp_path / "damaged.jsonl.held"
    side.write_text('{"fallback_source_path":"missing"}\n{"content":"private fixture')
    code, message = held_queue_issue(tmp_path, tmp_path / "absent.db", datetime.now(UTC))
    assert code == "held_queue" and "1 unreadable" in message and "move" in message
    assert "private fixture" not in message and "1 held" not in message
