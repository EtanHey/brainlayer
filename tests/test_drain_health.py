from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import brainlayer.drain as drain
from brainlayer.drain import _configure_daemon_logging, run_daemon
from brainlayer.drain_liveness import check_drain_liveness

# Repair (c): rewind archive writes archived_at only. See also test_rewind_batch_archival.py.


def test_run_daemon_writes_progress_heartbeat(tmp_path):
    health_path = tmp_path / "drain-health.json"
    drained_values = iter([2, 0])

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=health_path,
        drain_once_fn=lambda **_kwargs: next(drained_values),
        sleep_fn=lambda _seconds: None,
        max_cycles=2,
        # Explicit no-op, not inherited hermeticity. The default seam runs the real filesystem sweep,
        # and `BRAINLAYER_FALLBACK_GITS_ROOT` is an ABSOLUTE path that bypasses conftest's HOME
        # remapping -- with it set, this heartbeat test could write production fallback markers.
        replay_fallbacks_fn=lambda: None,
    )

    payload = json.loads(health_path.read_text(encoding="utf-8"))
    assert payload["drain_cycles"] == 2
    assert payload["drained_total"] == 2
    assert payload["updated_at"]


def _run_old_queue(tmp_path, monkeypatch, kinds, *, drained=0, pause=False):
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    pause_path = tmp_path / "pause.sentinel"
    monkeypatch.setattr(drain, "DEFAULT_PAUSE_SENTINEL_PATH", pause_path)
    if pause:
        pause_path.write_text(json.dumps({"labels": ["com.brainlayer.enrichment"]}), encoding="utf-8")
    old = datetime.now(UTC) - timedelta(minutes=10)
    for index, kind in enumerate(kinds):
        queued = queue_dir / f"queue-{index}.jsonl"
        if kind == "invalid_utf8":
            queued.write_bytes(b"\xff")
        else:
            queued.write_text(json.dumps({"kind": kind}) + "\n", encoding="utf-8")
        os.utime(queued, (old.timestamp(), old.timestamp()))
    health_path = tmp_path / "drain-health.json"
    health_path.write_text(json.dumps({"last_progress_at": old.isoformat()}), encoding="utf-8")
    run_daemon(
        interval=0,
        batch_size=10,
        health_path=health_path,
        drain_once_fn=lambda **_kwargs: drained,
        sleep_fn=lambda _seconds: None,
        max_cycles=1,
        replay_fallbacks_fn=lambda: None,
    )
    return json.loads(health_path.read_text(encoding="utf-8")), old


def test_daemon_fails_health_for_old_queue_without_processed_progress(tmp_path, monkeypatch):
    payload, _old = _run_old_queue(tmp_path, monkeypatch, ["watcher_chunk"])
    assert payload["state"] == "drain_progress_stalled"
    assert "queue_count=1" in payload["reason"]


def test_daemon_clears_stall_on_processed_progress(tmp_path, monkeypatch):
    payload, old = _run_old_queue(tmp_path, monkeypatch, ["watcher_chunk"], drained=1)
    assert payload["state"] == "ok"
    assert datetime.fromisoformat(payload["last_progress_at"]) > old


def test_empty_queue_resets_stagnation_window_before_new_backlog(tmp_path, monkeypatch):
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
    old = datetime.now(UTC) - timedelta(minutes=10)
    health_path = tmp_path / "drain-health.json"
    health_path.write_text(json.dumps({"last_progress_at": old.isoformat()}), encoding="utf-8")
    snapshots = []

    def after_cycle(_seconds):
        snapshots.append(json.loads(health_path.read_text(encoding="utf-8")))
        if len(snapshots) == 1:
            queued = queue_dir / "watcher-new.jsonl"
            queued.write_text('{"kind":"watcher_chunk"}\n', encoding="utf-8")
            os.utime(queued, (old.timestamp(), old.timestamp()))

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=health_path,
        drain_once_fn=lambda **_kwargs: 0,
        sleep_fn=after_cycle,
        max_cycles=2,
        replay_fallbacks_fn=lambda: None,
    )

    assert snapshots[0]["state"] == "ok"
    assert snapshots[1]["state"] == "ok"
    assert datetime.fromisoformat(snapshots[0]["last_progress_at"]) > old


@pytest.mark.parametrize(
    ("state", "queue_count", "reason"),
    [
        ("drain_progress_stalled", 1, "queue_count=1 last_progress_age_seconds=600"),
        ("drain_progress_unknown", 0, "queue scan failed: PermissionError"),
        ("drain_error", 1, "transaction failed"),
        ("drain_blocked", 1, "writer lock unavailable"),
    ],
)
def test_fresh_heartbeat_does_not_hide_reported_progress_failure(state, queue_count, reason):
    now = datetime.now(UTC)
    issue = check_drain_liveness(
        drain_label="com.brainlayer.drain",
        drain_loaded=True,
        queue_count=queue_count,
        drain_health={
            "updated_at": now.isoformat(),
            "state": state,
            "reason": reason,
            "drained_total": 0,
        },
        now=now,
    )

    assert issue is not None
    assert issue.code == state
    assert issue.severity == "fatal"
    assert reason in issue.message
    event = json.loads(json.dumps(issue.to_event()))
    compat = json.loads((Path(__file__).parent / "fixtures/service-json-retirement-v1.json").read_text())
    for key, value in compat["retained_for_one_release"]["drain_liveness_details"].items():
        assert event["context"][key] is value


@pytest.mark.parametrize(
    ("queue_kinds", "expected_state"),
    [
        (["enrichment_update"], "drain_legacy_queue_held"),
        (["enrichment_update", "watcher_chunk"], "drain_progress_stalled"),
        (["watcher_chunk"], "drain_progress_stalled"),
        (["invalid_utf8"], "drain_progress_stalled"),
    ],
)
def test_paused_enrichment_only_is_not_mistaken_for_stalled_watcher_queue(
    tmp_path, monkeypatch, queue_kinds, expected_state
):
    payload, _old = _run_old_queue(tmp_path, monkeypatch, queue_kinds, pause=True)
    assert payload["state"] == expected_state
    assert payload["reason"]
    compat = json.loads((Path(__file__).parent / "fixtures/service-json-retirement-v1.json").read_text())
    assert set(payload) == set(compat["drain_health_keys"])
    assert payload["fallback_replay"] in {"running", "finished"}
    assert payload["state"] not in compat["removed_codes"]
    assert payload["state"] not in compat["renamed_codes"]
    if queue_kinds == ["enrichment_update"]:
        assert payload["state"] == compat["renamed_codes"]["drain_paused"]


def test_drain_daemon_rotates_oversized_error_log_at_start(tmp_path):
    log_path = tmp_path / "drain.err.log"
    log_path.write_text("x" * 256, encoding="utf-8")

    handler = _configure_daemon_logging(
        log_path=log_path,
        max_bytes=128,
        backup_count=2,
        configure_root=False,
    )
    try:
        handler.emit(logging.LogRecord("brainlayer.drain", logging.WARNING, __file__, 1, "after rotation", (), None))
    finally:
        handler.close()

    assert log_path.read_text(encoding="utf-8").strip() == "after rotation"
    assert log_path.with_name("drain.err.log.1").stat().st_size == 256


def _run_test_daemon(tmp_path, drain_once_fn, **kwargs):
    run_daemon(
        batch_size=10,
        health_path=tmp_path / "drain-health.json",
        drain_once_fn=drain_once_fn,
        replay_fallbacks_fn=lambda: None,
        **kwargs,
    )


def test_run_daemon_survives_failed_cycle_and_rate_limits_errors(tmp_path, caplog):
    outcomes = iter([RuntimeError("one bad cycle"), 2, RuntimeError("still failing")])

    def flaky_drain(**_kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with caplog.at_level(logging.ERROR, logger="brainlayer.drain"):
        _run_test_daemon(
            tmp_path,
            flaky_drain,
            interval=0.25,
            sleep_fn=lambda _seconds: None,
            max_cycles=3,
        )

    payload = json.loads((tmp_path / "drain-health.json").read_text(encoding="utf-8"))
    assert (payload["drain_cycles"], payload["drained_total"]) == (3, 2)
    error_records = [record for record in caplog.records if "drain cycle failed" in record.message]
    assert len(error_records) == 1
    assert error_records[0].exc_info is not None


def test_run_daemon_reports_cycle_error_then_recovers_health(tmp_path):
    health_path = tmp_path / "drain-health.json"
    outcomes = iter([RuntimeError("one bad cycle"), 2])
    health_snapshots = []

    def flaky_drain(**_kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def capture_health(_seconds):
        health_snapshots.append(json.loads(health_path.read_text(encoding="utf-8")))

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=health_path,
        drain_once_fn=flaky_drain,
        sleep_fn=capture_health,
        max_cycles=2,
        replay_fallbacks_fn=lambda: None,
    )

    assert health_snapshots[0]["state"] == "drain_error"
    assert health_snapshots[0]["reason"] == "RuntimeError: one bad cycle"
    assert health_snapshots[1]["state"] == "ok"
    assert health_snapshots[1]["reason"] == ""


@pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit])
def test_run_daemon_does_not_swallow_process_control(signal, tmp_path):
    def stop_drain(**_kwargs):
        raise signal()

    with pytest.raises(signal):
        _run_test_daemon(
            tmp_path,
            stop_drain,
            interval=0,
            sleep_fn=lambda _seconds: None,
            max_cycles=1,
        )


@pytest.fixture
def drain_clock(tmp_path, monkeypatch):
    from types import SimpleNamespace

    queue = tmp_path / "queue"
    queue.mkdir()
    clock = SimpleNamespace(seconds=0.0, queue=queue, health=tmp_path / "health.json")
    start = datetime.now(UTC)

    class ClockDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return (start + timedelta(seconds=clock.seconds)).astimezone(tz)

    monkeypatch.setattr(drain, "datetime", ClockDateTime)
    monkeypatch.setattr(
        drain, "time", SimpleNamespace(monotonic=lambda: clock.seconds, time=lambda: start.timestamp() + clock.seconds)
    )
    monkeypatch.setattr(drain, "_default_queue_dir", lambda: queue)
    monkeypatch.setattr(drain, "_default_db_path", lambda: tmp_path / "test.db")
    monkeypatch.setattr(drain, "_default_log_path", lambda: tmp_path / "log")
    monkeypatch.setattr(drain, "DEFAULT_PAUSE_SENTINEL_PATH", tmp_path / "pause")
    return clock


@pytest.mark.parametrize("held", [False, True])
def test_hour_of_drain_snapshots(drain_clock, monkeypatch, held):
    clock = drain_clock
    if held:
        drain.DEFAULT_PAUSE_SENTINEL_PATH.write_text(json.dumps({"labels": ["com.brainlayer.enrichment"]}))
        (clock.queue / "enrichment-held.jsonl").write_text('{"kind":"enrichment_update"}\n')
    writes = []
    polls = 0
    select = drain._select_priority_queue_files

    def count_poll(files, batch_size):
        nonlocal polls
        polls += 1
        assert bool(files) == held
        return select(files, batch_size)

    def tick(seconds):
        clock.seconds += seconds

    monkeypatch.setattr(drain, "_select_priority_queue_files", count_poll)
    monkeypatch.setattr(drain, "_write_drain_health", lambda path, **payload: writes.append(payload["drain_cycles"]))
    run_daemon(0.5, 50, health_path=clock.health, sleep_fn=tick, max_cycles=7200, replay_fallbacks_fn=lambda: None)
    assert polls == 7200
    assert writes == list(range(1, 7201, 1 if held else 10))


def test_empty_snapshot_retry_and_arrival(drain_clock, monkeypatch):
    clock = drain_clock
    write = drain._write_drain_health
    attempts = []
    queued = clock.queue / "new.jsonl"

    def flaky_write(path, **payload):
        cycle = payload["drain_cycles"]
        attempts.append(cycle)
        if cycle == 11:
            raise OSError("snapshot failed")
        write(path, **payload)

    def tick(seconds):
        clock.seconds += seconds
        if clock.seconds == 6.5:
            queued.touch()
        if clock.seconds == 7:
            assert not queued.exists()
            assert json.loads(clock.health.read_text())["drain_cycles"] == 14

    monkeypatch.setattr(drain, "_write_drain_health", flaky_write)
    run_daemon(0.5, 50, health_path=clock.health, sleep_fn=tick, max_cycles=16, replay_fallbacks_fn=lambda: None)
    assert attempts == [1, 11, 12, 14, 15]


def test_empty_scan_failure_and_recovery_publish_immediately(drain_clock, monkeypatch):
    clock = drain_clock
    listing = os.listdir
    states = []

    def fail_scan(path):
        if path == clock.queue and clock.seconds == 1:
            raise PermissionError("cannot list queue")
        return listing(path)

    def tick(seconds):
        snapshot = json.loads(clock.health.read_text())
        states.append((snapshot["drain_cycles"], snapshot["state"]))
        clock.seconds += seconds

    monkeypatch.setattr(drain.os, "listdir", fail_scan)
    run_daemon(0.5, 50, health_path=clock.health, sleep_fn=tick, max_cycles=5, replay_fallbacks_fn=lambda: None)
    assert states == [(1, "ok"), (1, "ok"), (3, "drain_error"), (4, "ok"), (4, "ok")]
