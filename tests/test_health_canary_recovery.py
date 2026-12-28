"""Stateful canary healing with synthetic inputs and no service access."""

import json
import subprocess
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

KEY = "test.daemon:brain_search_canary_failed"
KICK = ["launchctl", "kickstart", "-k", "gui/123/test.daemon"]


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, monkeypatch, tmp_path):
    from brainlayer import chunk_origin_wipe

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: tmp_path)
    monkeypatch.setattr(chunk_origin_wipe, "live_canonical_db_path", lambda: tmp_path / "unused")


@pytest.fixture
def tick(synthetic_account, tmp_path, monkeypatch):
    from brainlayer import health_check as hc

    assert Path(hc.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/health_check.py"
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected process"))
    config = hc.HealthCheckConfig(
        db_path=tmp_path / "unused",
        state_path=tmp_path / "state.json",
        socket_path=tmp_path / "unused.sock",
        agent_home=tmp_path,
        job_opt_path=None,
        job_plist_dir=tmp_path,
        job_alert_path=tmp_path / "alerts",
        source_jsonl_globs=[],
        pause_sentinel_path=tmp_path / "pause",
        backup_staging_dir=tmp_path,
        backup_log_path=tmp_path / "unused-log",
        jsonl_backup_log_path=tmp_path / "unused-jsonl",
        session_coverage_path=tmp_path / "coverage",
        t3_health_path=tmp_path / "t3",
        heal=True,
        heal_min_consecutive_failures=2,
        brainbar_daemon_label="test.daemon",
    )
    for target, value in {
        "maintenance.recover_fleet_watchdog_hold": None,
        "backup_deferral_alarm.sweep": None,
        "backup_overdue.clear_if_verified": None,
        "job_alerts.active_alerts": {"test": "unrelated warning"},
        "health_facts.collect_facts": ({}, {}),
        "health_verdict.evaluate": SimpleNamespace(state={}),
        "held_queue.held_queue_issue": None,
        "session_coverage.read_nightly": ({}, False),
        "session_coverage.judge": ([], []),
    }.items():
        monkeypatch.setattr("brainlayer." + target, Mock(return_value=value))
    monkeypatch.setattr("brainlayer.supervisor_adapters.adapt_commands", lambda runner, *a, **kw: runner)
    for name, value in {
        "_store_hold": None,
        "_brainbar_heal_custody": nullcontext(True),
        "_emit_heal_event": None,
        "_log_health_event": None,
        "inspect_jsonl_backup_health": ({}, None),
        "_pause_sentinel_state": ({}, False, False),
        "default_watch_roots": [],
        "ps_process_starts": {},
        "unindexed_agents": SimpleNamespace(found=[], incomplete=[]),
        "_read_writer_lock_holder": None,
        "parse_hotlane_processes": [hc.HotlaneProcess(123, "fake", 1)],
        "sample_missing_embeddings": hc.MissingEmbeddingScan(completeness="complete", missing=0),
        "_fast_search_note": None,
        "_bootstrap_if_absent": "loaded",
        "_launchd_label_loaded": True,
        "_source_recent": False,
        "check_drain_liveness": None,
        "_launchd_process_state": None,
        "_recycle_hybrid_helper": "recycle_helper:123",
    }.items():
        monkeypatch.setattr(hc, name, Mock(return_value=value))

    monkeypatch.setattr(hc, "_launchd_target", lambda label: f"gui/123/{label}")
    now = datetime(2026, 1, 1, tzinfo=UTC)

    def run(sample="error", *, backup=False, pressure=1, ping=True, heal=True):
        nonlocal now
        now += timedelta(minutes=1)
        config.heal = heal
        calls = []
        pause = ({"labels": [config.brainbar_daemon_label]}, True, False) if sample == "paused" else ({}, False, False)
        monkeypatch.setattr(hc, "_pause_sentinel_state", Mock(return_value=pause))
        monkeypatch.setattr(hc, "_brainbar_answers_ping", Mock(return_value=ping))
        monkeypatch.setattr(hc, "_memory_pressure_level", Mock(return_value=(pressure, None)))
        monkeypatch.setattr(hc, "_backup_in_progress", Mock(return_value=backup))

        def request(*args):
            if sample == "timeout":
                raise TimeoutError
            if sample in ("error", "paused"):
                return {"error": {"message": "retrieval failed"}}
            if sample == "cut":
                return {
                    "result": {
                        "content": [{"type": "text", "text": "time limit"}],
                        "_meta": {"s": "l", "cut": "time_limit"},
                    }
                }
            return {"result": {"content": [{"type": "text", "text": sample}]}}

        result = hc.run_health_check(
            config,
            ps_output_fn=lambda: "",
            socket_request_fn=request,
            command_runner=lambda argv: calls.append(argv),
            now_fn=lambda: now,
            monotonic_fn=lambda: 0,
        )
        state = json.loads(config.state_path.read_text())
        assert any(issue.code == "job_alert_test" for issue in result.issues)
        return (state["heal_failures"].get(KEY), KEY in state["heal_tripped"], result.actions, calls)

    run.tripped = lambda: json.loads(config.state_path.read_text())["heal_tripped"]
    run.hotlane = config.hotlane_label
    run.watch = config.watch_label
    return run


@pytest.mark.parametrize(
    "sample", ["Found 1 result", "cut", "Search mode: FTS fallback (embed_error:ValueError)", "paused"]
)
def test_recovered_canary_respects_backup(tick, sample):
    assert tick() == (1, False, [], [])
    assert tick() == (2, False, ["kickstart:test.daemon"], [KICK])
    assert tick() == (3, True, ["heal_escalation:" + KEY], [])
    recovered = tick(sample)
    first = tick(backup=True)
    second = tick(backup=True)
    assert second == (1, False, ["heal_backoff:" + KEY + ":backup_in_progress"], []), (recovered, first, second)
    assert recovered == (None, True, [], [])
    assert first == (1, False, [], [])


def test_recovery_preserves_other_breakers(tick, monkeypatch):
    monkeypatch.setattr("brainlayer.health_check.parse_hotlane_processes", lambda _: [])
    tick()
    tick()
    tick()
    other = tick.hotlane + ":hotlane_dead"
    assert set(tick.tripped()) == {KEY, other}
    tick("Found 1 result")
    assert set(tick.tripped()) == {KEY, other}
    tick()
    assert tick.tripped() == [other]


def test_failed_embedding_is_not_recovery(tick):
    tick()
    tick()
    tick()
    assert tick("Search mode: FTS fallback (embed_error:ValueError)") == (None, True, [], [])


def test_update_hold_preserves_trip_until_count_restarts(tick, monkeypatch):
    tick()
    tick()
    assert tick() == (3, True, ["heal_escalation:" + KEY], [])
    assert tick() == (4, True, [], [])
    tick("Found 1 result")
    with monkeypatch.context() as held:
        held.setattr("brainlayer.health_check._brainbar_heal_custody", lambda _: nullcontext(False))
        assert tick() == (None, True, [], [])
    assert tick() == (1, False, [], [])
    assert tick(pressure=2) == (1, False, ["heal_backoff:" + KEY + ":pressure=2"], [])
    assert tick() == (2, False, ["kickstart:test.daemon"], [KICK])
    assert tick() == (3, True, ["heal_escalation:" + KEY], [])


def test_new_hotlane_episode_checks_process_state(tick, monkeypatch):
    from brainlayer import health_check as hc

    with monkeypatch.context() as dead:
        dead.setattr(hc, "parse_hotlane_processes", lambda _: [])
        for _ in range(3):
            tick("ok")
    key = tick.hotlane + ":hotlane_dead"
    assert tick.tripped() == [key]
    tick("ok")
    monkeypatch.setattr(hc, "parse_hotlane_processes", lambda _: [])
    monkeypatch.setattr(hc, "_launchd_process_state", lambda *_: (123, "U"))
    tick("ok")
    assert tick("ok") == (None, False, [f"heal_backoff:{key}:pid=123:state=U"], [])
    assert tick.tripped() == []


def test_unloaded_job_keeps_bootstrap_trip_across_gap(tick, monkeypatch):
    loaded = False
    monkeypatch.setattr("brainlayer.health_check._launchd_label_loaded", lambda label, _: label != tick.watch or loaded)
    key = tick.watch + ":watch_unloaded"
    tick("ok")
    tick("ok")
    assert tick("ok")[2] == ["heal_escalation:" + key]
    loaded = True
    tick("ok")
    loaded = False
    tick("ok")
    assert tick.tripped() == [key]
    tick("ok")
    assert tick("ok")[2] == []


def test_disabled_healing_never_dispatches(tick):
    assert tick(heal=False) == (1, False, [], [])
    assert tick(heal=False) == (2, False, [], [])
    assert tick(heal=False) == (3, False, [], [])


def test_incomplete_tick_preserves_last_committed_episode(tick, monkeypatch):
    from brainlayer import health_check as hc

    tick()
    tick()
    tick()
    monkeypatch.setattr(hc, "_source_recent", Mock(side_effect=hc.HealthCheckDeadlineExceeded("slow")))
    assert tick("Found 1 result") == (3, True, [], [])


def test_pressure_and_timeout_policy(tick):
    tick()
    assert tick(pressure=2) == (1, False, ["heal_backoff:" + KEY + ":pressure=2"], [])
    assert tick("timeout", backup=True) == (2, False, ["recycle_helper:123"], [])


def test_unresponsive_daemon_can_restart_during_backup(tick):
    tick()
    assert tick(backup=True, ping=False) == (2, False, ["kickstart:test.daemon"], [KICK])
