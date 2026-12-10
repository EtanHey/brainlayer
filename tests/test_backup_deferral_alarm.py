"""Backup deferral escalation: one persistent alarm per occurrence, real files, fake clocks."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import alarm, job_alerts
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
    started = datetime(2026, 12, 9, 23, 59)
    assert escalation.occurrence_id(JOB, "snapshot", "2026-12-09T14:00:00+02:00", started) == (
        "backup-snapshot:snapshot:2026-12-09T14:00:00+02:00"
    )
    assert escalation.occurrence_id("backup-daily", "upload", None, started) == "backup-daily:upload:2026-12-09"
