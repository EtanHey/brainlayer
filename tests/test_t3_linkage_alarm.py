"""Pending provenance must stay fatal without emitting once per retained entry."""

import json
import subprocess
import sys

import pytest

from brainlayer import alarm, t3_provenance
from brainlayer.alarm import BrainLayerAlarm
from tests._clock import patch_clock


@pytest.fixture
def pending(tmp_path, monkeypatch):
    source = tmp_path / "rollout.jsonl"
    session = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    source.write_text(json.dumps({"type": "session_meta", "payload": {"id": session, "originator": "T3 Code"}}) + "\n")
    monkeypatch.setattr(t3_provenance, "resolve_t3_sources", lambda *_: [(tmp_path / "state.sqlite", 2)])
    events = []
    monkeypatch.setattr(alarm, "emit_alarm", lambda event: events.append(event))
    clock = [10000.0]
    from brainlayer import t3_linkage_alarm

    patch_clock(monkeypatch, t3_linkage_alarm, time=lambda: clock[0])
    patch_clock(monkeypatch, t3_provenance, time=lambda: clock[0])

    def check(linked=False):
        return t3_provenance.is_t3_app_initiated_codex_session(
            source, linked_session_ids={session} if linked else set(), projection_version=2
        )

    return source, events, clock, check


def test_pending_retries_raise_but_emit_once_and_persist_status(pending, monkeypatch):
    source, events, clock, check = pending
    for _ in range(20):
        with pytest.raises(BrainLayerAlarm, match="t3_runtime_linkage_pending"):
            check()
    assert len(events) == 1
    from brainlayer import t3_linkage_alarm

    records = list(t3_linkage_alarm.status_directory().glob("*.json"))
    assert len(records) == 1
    status = json.loads(records[0].read_text())
    assert status["state"] == "pending"
    assert status["path"] == str(source)
    assert status["code"] == "t3_runtime_linkage_pending"
    # A fresh interpreter, as after a supervisor restart, must honor the durable receipt.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import SimpleNamespace
from pathlib import Path
from brainlayer import alarm, t3_linkage_alarm
t3_linkage_alarm.time = SimpleNamespace(time=lambda: 10000.0)
alarm.emit_alarm = lambda event: print('EMITTED')
try:
    t3_linkage_alarm.observe(Path(sys.argv[1]), 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
                            [(Path(sys.argv[1]).parent / 'state.sqlite', 2)], pending=True)
except alarm.BrainLayerAlarm:
    print('PENDING')
""",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert child.stdout.strip() == "PENDING"
    t3_linkage_alarm._CACHE.clear()
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 1
    clock[0] += 3600
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2


def test_linkage_resolution_and_recurrence_realert(pending):
    _, events, _, check = pending
    with pytest.raises(BrainLayerAlarm):
        check()
    assert check(linked=True)
    from brainlayer import t3_linkage_alarm

    # Resolution garbage-collects the status receipt and its lock (#1402).
    assert list(t3_linkage_alarm.status_directory().iterdir()) == []
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2


def test_changed_identity_realerts_without_realerting_for_append(pending):
    source, events, _, check = pending
    with pytest.raises(BrainLayerAlarm):
        check()
    with source.open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 1
    source.write_text(
        source.read_text().replace("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
    )
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2


def test_status_write_failure_stays_loud_and_pending(pending, monkeypatch, tmp_path, caplog):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("block status writes")
    monkeypatch.setattr(t3_linkage_alarm, "status_directory", lambda: blocked)
    for _ in range(2):
        with pytest.raises(BrainLayerAlarm):
            check()
    assert len(events) == 2
    assert "Could not persist T3 linkage alarm status" in caplog.text


def test_corrupt_status_realerts_and_repairs(pending):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending
    with pytest.raises(BrainLayerAlarm):
        check()
    record = next(t3_linkage_alarm.status_directory().glob("*.json"))
    record.write_text("{broken")
    t3_linkage_alarm._CACHE.clear()
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2
    assert json.loads(record.read_text())["state"] == "pending"


def test_projection_selection_change_realerts(pending, monkeypatch, tmp_path):
    _, events, _, check = pending
    with pytest.raises(BrainLayerAlarm):
        check()
    monkeypatch.setattr(t3_provenance, "resolve_t3_sources", lambda *_: [(tmp_path / "other-state.sqlite", 2)])
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2


def test_busy_status_lock_does_not_block_or_swallow_pending(pending, monkeypatch):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending

    def busy(*_):
        raise BlockingIOError("status lock busy")

    monkeypatch.setattr(t3_linkage_alarm.fcntl, "flock", busy)
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 1


def test_other_process_resolution_invalidates_cached_pending(pending):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending
    with pytest.raises(BrainLayerAlarm):
        check()
    record = next(t3_linkage_alarm.status_directory().glob("*.json"))
    status = json.loads(record.read_text())
    status["state"] = "resolved"
    record.write_text(json.dumps(status))
    with pytest.raises(BrainLayerAlarm):
        check()
    assert len(events) == 2


def test_hourly_counters_count_unchanged_suppression(pending):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending
    for _ in range(2):
        with pytest.raises(BrainLayerAlarm):
            check()
    rows = t3_linkage_alarm.alarm_counts()
    assert rows[0]["observed"] == 2
    assert rows[0]["emitted"] == 1
    assert rows[0]["suppressed_unchanged"] == 1
    assert len(events) == 1
    assert events[0].context["emission_reason"] == "changed"
    assert len(events[0].context["source_fingerprint"]) == 64


def test_thousand_observations_use_one_hourly_file(pending, monkeypatch):
    from brainlayer import t3_linkage_alarm

    _, events, _, check = pending
    syncs = []
    monkeypatch.setattr(t3_linkage_alarm.os, "fsync", lambda fd: syncs.append(fd))
    for _ in range(1000):
        with pytest.raises(BrainLayerAlarm):
            check()
    assert len(list(t3_linkage_alarm._counter_directory().glob("*.json"))) == 1
    assert t3_linkage_alarm.alarm_counts() == [
        {
            "hour": 2,
            "observed": 1000,
            "emitted": 1,
            "suppressed_unchanged": 999,
            "emitted_because_lock_or_persist_failed": 0,
        }
    ]
    assert len(events) == 1
    assert len(syncs) == 2  # status receipt and first counter bucket only


def test_counter_prunes_hours_older_than_seven_days(tmp_path, monkeypatch):
    from brainlayer import t3_linkage_alarm

    monkeypatch.setattr(t3_linkage_alarm, "_counter_directory", lambda: tmp_path)
    for hour in (0, 1, 167, 168):
        t3_linkage_alarm._count(hour * 3600, "changed")
    assert {p.name for p in tmp_path.glob("*.json")} == {"1.json", "167.json", "168.json"}


def test_busy_counter_lock_does_not_log_traceback(pending, monkeypatch, caplog):
    from brainlayer import t3_linkage_alarm

    def busy(*_):
        raise BlockingIOError("counter lock busy")

    monkeypatch.setattr(t3_linkage_alarm.fcntl, "flock", busy)
    with caplog.at_level("DEBUG"):
        t3_linkage_alarm._count(10000, "changed")
    assert "diagnostic increment skipped" in caplog.text
    assert not [record for record in caplog.records if record.exc_info]


def test_real_held_counter_lock_returns_promptly(tmp_path, monkeypatch, caplog):
    import fcntl

    from brainlayer import t3_linkage_alarm

    monkeypatch.setattr(t3_linkage_alarm, "_counter_directory", lambda: tmp_path)
    flock = fcntl.flock
    attempts = 0

    def nonblocking(lock, flags):
        nonlocal attempts
        attempts += 1
        assert attempts == 1, "counter retried a busy lock"
        # Check before entering the kernel so a blocking regression cannot hang.
        assert flags == fcntl.LOCK_EX | fcntl.LOCK_NB
        return flock(lock, flags)

    with (tmp_path / "counts.lock").open("a") as held:
        flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr(t3_linkage_alarm.fcntl, "flock", nonblocking)
        with caplog.at_level("DEBUG"):
            t3_linkage_alarm._count(10000, "changed")
        assert attempts == 1
        assert "diagnostic increment skipped" in caplog.text
        assert not list(tmp_path.glob("*.json"))
        assert not any(record.exc_info for record in caplog.records)


@pytest.mark.parametrize("contents", ["", "{torn", "[]", '{"hour": 2}'])
def test_unreadable_counter_bucket_reads_zero_and_repairs(tmp_path, monkeypatch, caplog, contents):
    from brainlayer import t3_linkage_alarm

    monkeypatch.setattr(t3_linkage_alarm, "_counter_directory", lambda: tmp_path)
    patch_clock(monkeypatch, t3_linkage_alarm, time=lambda: 10000)
    bucket = tmp_path / "2.json"
    bucket.write_text(contents)
    rows = t3_linkage_alarm.alarm_counts()
    assert rows[0]["observed"] == 0
    assert len(caplog.records) == 1
    assert not caplog.records[0].exc_info
    t3_linkage_alarm._count(10000, "changed")
    t3_linkage_alarm._count(10000, "suppressed_unchanged")
    assert json.loads(bucket.read_text())["observed"] == 2
    assert not any(record.exc_info for record in caplog.records)


def test_counter_reader_excludes_expired_buckets_without_writes(tmp_path, monkeypatch):
    from brainlayer import t3_linkage_alarm

    monkeypatch.setattr(t3_linkage_alarm, "_counter_directory", lambda: tmp_path)
    for hour in (0, 1, 167):
        t3_linkage_alarm._count(hour * 3600, "changed")
    patch_clock(monkeypatch, t3_linkage_alarm, time=lambda: 168 * 3600)
    assert [row["hour"] for row in t3_linkage_alarm.alarm_counts()] == [1, 167]
    assert (tmp_path / "0.json").exists()


def test_torn_counter_bucket_does_not_poison_later_writes(tmp_path, monkeypatch, caplog):
    from brainlayer import t3_linkage_alarm

    monkeypatch.setattr(t3_linkage_alarm, "_counter_directory", lambda: tmp_path)
    bucket = tmp_path / "2.json"
    bucket.write_text("{torn")
    t3_linkage_alarm._count(10000, "changed")
    t3_linkage_alarm._count(10000, "changed")
    assert not any(record.exc_info for record in caplog.records)
    assert json.loads(bucket.read_text())["observed"] == 2
