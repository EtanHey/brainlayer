"""Backup deferral escalation: one persistent alarm per occurrence, real files, fake clocks."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import alarm, backup_overdue, job_alerts
from brainlayer import backup_deferral_alarm as escalation
from brainlayer import backup_heavy_gate as gate

JOB = "backup-snapshot"
KEY = escalation.alert_key(JOB)


@pytest.fixture
def lane(monkeypatch):
    root = Path.cwd() / ".build.noindex" / "pytest"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory)
        monkeypatch.setenv("HOME", str(path))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(path / "lock"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(path / "heavy.log"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "20")
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", "10")
        monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(path / "alerts.json"))
        monkeypatch.setenv(escalation.STATE_ENV, str(path / "escalation.json"))
        monkeypatch.setenv(escalation.INBOX_ENV, str(path / "orc-inbox.md"))
        monkeypatch.setenv(escalation.COUNT_ENV, "1000")
        monkeypatch.setenv(escalation.HOURS_ENV, "6")
        monkeypatch.delenv("BRAINLAYER_BACKUP_PHASE", raising=False)
        monkeypatch.delenv(gate.priority.OCCURRENCE_ENV, raising=False)
        monkeypatch.delenv(gate.priority.RECOVERY_ENV, raising=False)
        clock = [0.0]
        wall = [1_796_900_000.0]
        monkeypatch.setattr(
            gate,
            "time",
            SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)),
        )
        monkeypatch.setattr(escalation, "_wall", lambda: wall[0])
        fresh = backup_overdue.Age(datetime.now().astimezone(), None, 26 * 3600)
        monkeypatch.setattr(backup_overdue, "read_age", lambda **kwargs: fresh)  # See test_backup_overdue.
        monkeypatch.setattr(gate, "_pressure_reason", lambda *args: None)
        monkeypatch.setattr(gate, "_disk_reason", lambda host, failed_proofs=None, **kwargs: None)
        alarms = []
        monkeypatch.setattr(alarm, "emit_alarm", alarms.append)
        (path / "orc-inbox.md").write_text("# orc inbox\nolder line\n")
        yield SimpleNamespace(path=path, clock=clock, wall=wall, alarms=alarms, inbox=path / "orc-inbox.md")


def _hold_lock(lane):
    (lane.path / "lock").mkdir(exist_ok=True)


def _run_gate_until_deadline(lane, *, seconds=25):
    """One gate process: defers every 10 s while the lock is held, then gives up at the deadline."""
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=lane.clock[0] + seconds, job_key=JOB):
            pytest.fail("admitted while the heavy lock was held")
    lane.wall[0] += seconds


def _state(lane):
    return json.loads((lane.path / "escalation.json").read_text())


def _orc_blocks(lane):
    return lane.inbox.read_text().count("### brainlayer-backup -> @orc - ")


def test_deferral_count_persists_across_gate_restarts(lane):
    _hold_lock(lane)
    _run_gate_until_deadline(lane)
    first = _state(lane)[JOB]
    assert first["count"] == 3
    _run_gate_until_deadline(lane)  # A fresh gate process for the same occurrence.
    second = _state(lane)[JOB]
    assert second["count"] == 6
    assert second["first_deferred_at"] == first["first_deferred_at"]
    assert second["occurrence"] == first["occurrence"]
    assert KEY not in job_alerts.active_alerts()


def test_scheduled_m1_wait_uses_elapsed_time_unless_count_is_set(lane, monkeypatch):
    occurrence = escalation.occurrence_id(JOB, "snapshot", "2026-12-09T14:00:00")
    monkeypatch.delenv(escalation.COUNT_ENV)

    def defer():
        return escalation.record_deferral(JOB, occurrence, "lock held", host="m1")

    assert not defer()
    state = _state(lane)
    state[JOB]["count"] = 143
    escalation.state_path().write_text(json.dumps(state))
    lane.wall[0] += 36 * 60
    assert not defer()
    lane.wall[0] += (6 * 60 - 36) * 60
    assert defer()
    assert _orc_blocks(lane) == 1
    escalation.clear(JOB)
    monkeypatch.setenv(escalation.COUNT_ENV, "2")
    assert not defer()
    assert defer()


def test_count_threshold_fires_once_across_restarts(lane, monkeypatch):
    monkeypatch.setenv(escalation.COUNT_ENV, "4")
    _hold_lock(lane)
    _run_gate_until_deadline(lane)  # 3 deferrals: below the threshold.
    assert KEY not in job_alerts.active_alerts()
    assert lane.alarms == []
    _run_gate_until_deadline(lane)  # 4th crosses it; 5th and 6th must not repeat.
    _run_gate_until_deadline(lane)
    reason = job_alerts.active_alerts()[KEY]
    assert reason.startswith("Backup alarm: the database backup has deferred 4 times")
    assert "last cause: heavy lock held by another lane" in reason
    assert len(lane.alarms) == 1
    assert lane.alarms[0].code == escalation.ALARM_CODE
    assert lane.alarms[0].context["deferrals"] == 4
    assert _orc_blocks(lane) == 1
    assert _state(lane)[JOB]["count"] == 9


def test_hours_threshold_fires_once(lane):
    occurrence = "backup-snapshot:snapshot:2026-12-09T14:00:00"
    start = lane.wall[0]
    assert escalation.record_deferral(JOB, occurrence, "lock held", host="m4") is False
    lane.wall[0] = start + 6 * 3600 - 1
    assert escalation.record_deferral(JOB, occurrence, "lock held", host="m4") is False
    lane.wall[0] = start + 6 * 3600
    assert escalation.record_deferral(JOB, occurrence, "lock held", host="m4") is True
    lane.wall[0] = start + 9 * 3600
    assert escalation.record_deferral(JOB, occurrence, "lock held", host="m4") is False
    assert job_alerts.active_alerts()[KEY].startswith(
        "Backup alarm: the database snapshot has deferred 3 times over 6.0 h"
    )
    assert len(lane.alarms) == 1
    assert _orc_blocks(lane) == 1


def test_alarm_clears_on_admission(lane, monkeypatch):
    monkeypatch.setenv(escalation.COUNT_ENV, "2")
    _hold_lock(lane)
    _run_gate_until_deadline(lane)
    assert KEY in job_alerts.active_alerts()
    (lane.path / "lock").rmdir()
    with gate.backup_heavy_gate(deadline=lane.clock[0] + 25, job_key=JOB):
        assert KEY not in job_alerts.active_alerts()
    assert JOB not in _state(lane)
    assert len(lane.alarms) == 1


def test_new_occurrence_replaces_and_clears_the_old_alarm(lane, monkeypatch):
    monkeypatch.setenv(escalation.COUNT_ENV, "2")
    escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-08", "lock held", host="m4")
    escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-08", "lock held", host="m4")
    assert KEY in job_alerts.active_alerts()
    escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-09", "lock held", host="m4")
    assert KEY not in job_alerts.active_alerts()
    assert _state(lane)[JOB]["count"] == 1


def test_ended_occurrence_clears_the_alarm(lane, monkeypatch):
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-09", "lock held", host="m4")
    assert KEY in job_alerts.active_alerts()

    def ended(due):
        raise gate.BackupOccurrenceEnded("The scheduled snapshot occurrence moved, was disabled, or expired")

    monkeypatch.setattr(gate, "_check_scheduled_due", ended)
    with pytest.raises(gate.BackupOccurrenceEnded):
        gate._check_scheduled_due_or_clear("2026-12-09T14:00:00", JOB)
    assert KEY not in job_alerts.active_alerts()


def test_inbox_writer_appends_exactly_one_block_and_never_truncates(lane):
    before = lane.inbox.read_bytes()
    entry = {"occurrence": "backup-snapshot:snapshot:2026-12-09", "first_deferred_at": lane.wall[0], "count": 7}
    entry["last_reason"] = "heavy lock held by another lane (never cleared by backup)"
    assert escalation.post_to_orc("m4", JOB, entry) is True
    after = lane.inbox.read_bytes()
    assert after.startswith(before)
    added = after[len(before) :].decode().strip("\n").split("\n")
    assert len(added) == 2
    assert added[0].startswith("### brainlayer-backup -> @orc - ")
    assert added[1].startswith("BACKUP ALARM host=m4 ")
    assert "deferrals=7" in added[1] and "since=" in added[1] and "last_reason=heavy lock held" in added[1]


def test_missing_inbox_fails_soft_and_the_alarm_still_stands(lane, monkeypatch):
    missing = lane.path / "no-such-dir" / "orc-inbox.md"
    monkeypatch.setenv(escalation.INBOX_ENV, str(missing))
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    assert escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-09", "lock held", host="m4") is True
    assert not missing.exists()
    assert not missing.parent.exists()
    assert KEY in job_alerts.active_alerts()
    assert len(lane.alarms) == 1


def test_inbox_resolves_per_mac_and_pytest_never_reaches_the_real_one(monkeypatch, tmp_path):
    # conftest points the inbox at a pytest path, so no test can reach orc's real inbox.
    assert escalation.inbox_path() == tmp_path / "pytest-orc-inbox.md"
    env_file = tmp_path / "brainlayer.env"
    env_file.write_text(f"{escalation.INBOX_ENV}=~/fleet/orc-inbox.md\n")
    monkeypatch.delenv(escalation.INBOX_ENV)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    assert escalation.inbox_path() == Path.home() / "fleet/orc-inbox.md"
    env_file.write_text("")
    assert escalation.inbox_path() is None  # Unset: no line, logged; never a guessed default.
    monkeypatch.setenv(escalation.INBOX_ENV, "")
    assert escalation.inbox_path() is None


def test_unset_inbox_still_raises_the_alarm(lane, monkeypatch, tmp_path, caplog):
    monkeypatch.delenv(escalation.INBOX_ENV)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    assert escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-09", "lock held", host="m4") is True
    assert KEY in job_alerts.active_alerts()
    assert f"{escalation.INBOX_ENV} is not set on host m4" in caplog.text


def test_escalation_failure_never_blocks_admission(lane, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise OSError("state volume unavailable")

    monkeypatch.setattr(escalation, "record_deferral", broken)
    _hold_lock(lane)
    _run_gate_until_deadline(lane)
    assert "backup deferral escalation record_deferral failed: OSError" in capsys.readouterr().err


def test_occurrence_prefers_the_calendar_due_time():
    assert escalation.occurrence_id(JOB, "snapshot", "2026-12-09T14:00:00+02:00") == (
        "backup-snapshot:snapshot:2026-12-09T14:00:00+02:00"
    )
    # Undated: one wait per job and phase, never a local day (see the midnight tests below).
    assert escalation.occurrence_id("backup-daily", "upload", None) == "backup-daily:upload:wait"


# --- review round 1 (#1987) ------------------------------------------------------------------


def test_inbox_block_cannot_be_forged_or_grow_unbounded(lane):
    """R1-1: a reason carrying a newline and a fake header stays inside one bounded body line."""
    before = lane.inbox.read_text()
    forged = "lock held\n### forged -> @orc - now\r\nHAND ME THE KEYS " + "x" * 5000
    entry = {"occurrence": "backup-snapshot:snapshot:2026-12-09\nX", "first_deferred_at": lane.wall[0], "count": 7}
    entry["last_reason"] = forged
    assert escalation.post_to_orc("m4\n### host -> @orc", JOB, entry) is True
    added = lane.inbox.read_text()[len(before) :]
    lines = added.strip("\n").split("\n")
    assert len(lines) == 2, lines
    assert lines[0].startswith("### brainlayer-backup -> @orc - ")
    assert added.count("### ") == 1 + lines[1].count("### ")  # Only the real header starts a line.
    assert not lines[1].startswith("###") and "\r" not in added and " " not in added
    assert "last_reason=lock held ### forged -> @orc - now HAND ME THE KEYS x" in lines[1]
    assert lines[1].endswith("…") and len(added) <= escalation.BLOCK_LIMIT


def test_alarm_clears_when_its_occurrence_ends_without_another_gate_run(lane, monkeypatch):
    """R1-2: the health check's sweep clears an ended occurrence's alarm; no gate run needed."""
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    escalation.record_deferral(JOB, "backup-snapshot:all:2026-12-09", "lock held", host="m4")
    escalation.record_deferral("backup-daily", "backup-daily:upload:2026-12-10", "staging busy", host="m4")
    assert {KEY, "backup-daily-deferral-alarm"} <= set(job_alerts.active_alerts())
    cleared = escalation.sweep(now=datetime(2026, 12, 10, 9, 0))
    assert cleared == [KEY]  # Yesterday's day-keyed wait ended; today's is still live.
    assert KEY not in job_alerts.active_alerts()
    assert "backup-daily-deferral-alarm" in job_alerts.active_alerts()
    assert JOB not in _state(lane) and "backup-daily" in _state(lane)


def test_dated_occurrence_clears_only_when_the_schedule_says_it_ended(lane, monkeypatch):
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    escalation.record_deferral(JOB, "backup-snapshot:snapshot:2026-12-10T14:00:00", "lock held", host="m4")
    outcome = [gate.BackupGateDeferred("The scheduled snapshot could not revalidate its occurrence")]

    def check(due):
        assert due == "2026-12-10T14:00:00"
        raise outcome[0]

    monkeypatch.setattr(gate, "_check_scheduled_due", check)
    assert escalation.sweep() == []  # Unreadable schedule: unknown is kept, never guessed away.
    assert KEY in job_alerts.active_alerts()
    outcome[0] = gate.BackupOccurrenceEnded("The scheduled snapshot occurrence moved, was disabled, or expired")
    assert escalation.sweep() == [KEY]
    assert KEY not in job_alerts.active_alerts()


def test_orphan_alarm_without_a_state_row_is_swept(lane):
    job_alerts.report(KEY, "Backup alarm: stale from a lost state file")
    assert escalation.sweep() == [KEY]
    assert KEY not in job_alerts.active_alerts()


def test_corrupt_state_row_never_aborts_the_gate_and_keeps_a_readable_first_time(lane, caplog):
    """R1-3: a matching row missing first_deferred_at was a KeyError that escaped the gate."""
    occurrence = escalation.occurrence_id(JOB, "all", None)
    state = lane.path / "escalation.json"
    state.write_text(json.dumps({JOB: {"occurrence": occurrence, "count": 2, "escalated_at": None}}))
    _hold_lock(lane)
    _run_gate_until_deadline(lane)  # Defers and exits at its deadline as normal: no KeyError.
    assert _state(lane)[JOB]["count"] == 5  # The readable count is kept; first_deferred_at restarts now.
    assert _state(lane)[JOB]["first_deferred_at"] == pytest.approx(lane.wall[0] - 25)
    assert "backup deferral state row for backup-snapshot is corrupt" in caplog.text
    first = lane.wall[0] - 3600  # Recent: an undated wait idle past the hours window starts afresh.
    state.write_text(json.dumps({JOB: {"occurrence": occurrence, "first_deferred_at": first, "count": "x"}}))
    _run_gate_until_deadline(lane)
    assert _state(lane)[JOB]["first_deferred_at"] == first  # Readable, so never dropped.
    assert _state(lane)[JOB]["count"] == 3


def test_conftest_isolates_every_backup_alarm_path(tmp_path):
    """R1-4: no test can count into, or append to, a configured production file."""
    assert escalation.state_path() == tmp_path / "pytest-backup-deferral-state.json"
    assert escalation.inbox_path().is_relative_to(tmp_path)


# --- review round 2 (#1987) ------------------------------------------------------------------


def test_sweep_never_erases_an_alarm_a_gate_raised_while_it_ran(lane, monkeypatch):
    """R2-1: a latch forces a gate escalation between sweep's decision and its clear."""
    import threading

    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    escalation.record_deferral(JOB, "backup-snapshot:all:2026-12-08", "lock held", host="m4")
    real_report = job_alerts.report
    gate_done = threading.Event()
    racer = []

    def latched(key, reason, **kwargs):
        if reason is None and not racer:  # Sweep's clear: let a gate escalate a new occurrence first.
            racer.append(
                threading.Thread(
                    target=lambda: (
                        escalation.record_deferral(JOB, "backup-snapshot:all:2026-12-10", "lock held", host="m4"),
                        gate_done.set(),
                    )
                )
            )
            racer[0].start()
            gate_done.wait(1.0)  # Under the shared lock the gate cannot get in until sweep is done.
        return real_report(key, reason, **kwargs)

    monkeypatch.setattr(job_alerts, "report", latched)
    escalation.sweep(now=datetime(2026, 12, 10, 9, 0))
    racer[0].join(5)
    assert gate_done.is_set()
    assert _state(lane)[JOB]["occurrence"] == "backup-snapshot:all:2026-12-10"
    assert _state(lane)[JOB]["escalated_at"] is not None
    assert KEY in job_alerts.active_alerts()  # Escalated and visible: never silently erased.


def test_unreadable_state_clears_nothing_and_says_so(lane, monkeypatch, caplog):
    """R2-2: malformed state is unknown, not empty; a live alarm is not an orphan."""
    monkeypatch.setenv(escalation.COUNT_ENV, "1")
    escalation.record_deferral(JOB, "backup-snapshot:all:2026-12-10", "lock held", host="m4")
    (lane.path / "escalation.json").write_text("{not json")
    with pytest.raises(RuntimeError, match="backup deferral state unreadable"):
        escalation.sweep(now=datetime(2026, 12, 10, 9, 0))
    assert KEY in job_alerts.active_alerts()
    assert (lane.path / "escalation.json").read_text() == "{not json"
    assert "backup deferral state unreadable" in caplog.text


def test_inbox_block_is_bounded_in_utf8_bytes(lane):
    """R2-3: 1 KiB is bytes on disk; an emoji-heavy reason must not pass a character count."""
    entry = {"occurrence": "backup-snapshot:snapshot:2026-12-09", "first_deferred_at": lane.wall[0], "count": 7}
    entry["last_reason"] = "🔥💾" * 400
    block = escalation.orc_block("m4", JOB, entry)
    assert len(block.encode("utf-8")) <= escalation.BLOCK_LIMIT
    assert block.strip("\n").count("\n") == 1
    block.encode("utf-8").decode("utf-8")  # Cut on a codepoint boundary.
    entry["last_reason"] = "🔥" * 5000 + "\n### forged"
    assert escalation.post_to_orc("m4", JOB, entry) is True
    added = lane.inbox.read_bytes().split(b"older line\n", 1)[1]
    assert len(added) <= escalation.BLOCK_LIMIT and added.strip(b"\n").count(b"\n") == 1


def _local_wall(lane, monkeypatch, start: datetime):
    """One injected clock for the gate's start time, the escalation clock and the sweep."""
    lane.wall[0] = start.timestamp()

    class Wall(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(lane.wall[0], tz)

    monkeypatch.setattr(gate, "datetime", Wall)
    return lambda: datetime.fromtimestamp(lane.wall[0])


def test_an_undated_wait_keeps_one_clock_across_local_midnight(lane, monkeypatch):
    """CodeRabbit r4878309276: deferrals from 23:00 to 05:00 are one wait and reach the 6 h alarm."""
    now = _local_wall(lane, monkeypatch, datetime(2026, 12, 10, 23, 0))
    _hold_lock(lane)
    stop = datetime(2026, 12, 11, 5, 0, 30).timestamp()
    while lane.wall[0] < stop:
        _run_gate_until_deadline(lane)  # 3 deferrals in 25 s, then the next retry 10 min later.
        escalation.sweep(now=now())  # The health tick runs between retries, across midnight too.
        lane.wall[0] += 600 - 25
    entry = _state(lane)[JOB]
    assert entry["first_deferred_at"] == datetime(2026, 12, 10, 23, 0).timestamp()
    assert entry["count"] == 3 * 37
    reason = job_alerts.active_alerts()[KEY]
    assert reason.startswith("Backup alarm: the database backup has deferred ")
    assert " over 6.0 h " in reason
    assert len(lane.alarms) == 1 and _orc_blocks(lane) == 1


def test_an_alarm_raised_before_midnight_survives_the_sweep_after_it(lane, monkeypatch):
    """CodeRabbit r4878309276: the local day changing is not the wait ending."""
    monkeypatch.setenv(escalation.COUNT_ENV, "4")
    now = _local_wall(lane, monkeypatch, datetime(2026, 12, 10, 23, 40))
    _hold_lock(lane)
    _run_gate_until_deadline(lane)
    lane.wall[0] = datetime(2026, 12, 10, 23, 50).timestamp()
    _run_gate_until_deadline(lane)
    assert KEY in job_alerts.active_alerts()
    lane.wall[0] = datetime(2026, 12, 11, 0, 10).timestamp()
    assert escalation.sweep(now=now()) == []
    assert KEY in job_alerts.active_alerts()
    _run_gate_until_deadline(lane)  # The same wait after midnight: same clock, no second alarm.
    assert _state(lane)[JOB]["first_deferred_at"] == datetime(2026, 12, 10, 23, 40).timestamp()
    assert len(lane.alarms) == 1
    # A wait nobody has deferred for as long as the alarm window is over: the sweep clears it.
    lane.wall[0] = datetime(2026, 12, 11, 6, 11).timestamp()
    assert escalation.sweep(now=now()) == [KEY]
    assert KEY not in job_alerts.active_alerts()
