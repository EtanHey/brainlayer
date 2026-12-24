"""A backup never waits a day behind the load limit unseen: the real gate, made-up homes and clocks.

Only the measurements are faked (load, memory level, disk, lane time, wall time). The receipts, the
lock, the alert file and the inbox are real files in a scratch home. The file also runs against the
code from before the overdue rule, where the tests of the new behaviour must fail.
"""

import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import alarm, health_check, job_alerts
from brainlayer import backup_daily as backup
from brainlayer import backup_deferral_alarm as deferral
from brainlayer import backup_heavy_gate as gate

ALERT = "backup-overdue-deferral-alarm"
START = datetime(2026, 12, 25, 1, 0, tzinfo=UTC)
LOCK_BUSY = "heavy lock held by another lane (never cleared by backup)"
HAS_OVERDUE = importlib.util.find_spec("brainlayer.backup_overdue") is not None
overdue = importlib.import_module("brainlayer.backup_overdue") if HAS_OVERDUE else None


@pytest.fixture
def mac(monkeypatch):
    """A 10-core Mac with its own home, clocks and measurements; the gate itself is the real one."""
    root = Path.cwd() / ".build.noindex" / "pytest"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        home = Path(directory)
        for name, value in {
            "HOME": home,
            "BRAINLAYER_DB": home / "brainlayer.db",
            "BRAINLAYER_BACKUP_HEAVY_HOST": "m1",
            "BRAINLAYER_BACKUP_HEAVY_LOCK_PATH": home / "lock",
            "BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH": home / "upload.lock",
            "BRAINLAYER_BACKUP_HEAVY_LOG_PATH": home / "heavy.log",
            "BRAINLAYER_BACKUP_STAGING_DIR": home,
            "BRAINLAYER_BACKUP_LOG_PATH": home / "backup-daily.log",
            "BRAINLAYER_JOB_ALERT_PATH": home / "alerts.json",
            "BRAINLAYER_BACKUP_ALARM_INBOX": home / "inbox.md",
            "BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH": home / "deferrals.json",
        }.items():
            monkeypatch.setenv(name, str(value))
        for name in (
            "BRAINLAYER_BACKUP_HEAVY_LOAD",
            "BRAINLAYER_BACKUP_HEAVY_PRESSURE_LEVEL",
            "BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS",
            "BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS",
            "BRAINLAYER_BACKUP_OVERDUE_HOURS",
            "BRAINLAYER_BACKUP_PHASE",
            "BRAINLAYER_BACKUP_CALENDAR_DEADLINE_MONOTONIC",
            backup.BACKUP_SUPERVISED_CHILD_ENV,
            gate.priority.OCCURRENCE_ENV,
            gate.priority.RECOVERY_ENV,
        ):
            monkeypatch.delenv(name, raising=False)
        (home / "inbox.md").write_text("# inbox\n")
        state = SimpleNamespace(home=home, seconds=0.0, load=(1.0, 1.0, 1.0), level="1", disk=None, alarms=[])

        def sleep(seconds):
            assert seconds > 0, "the gate would spin"
            state.seconds += seconds

        clock = SimpleNamespace(monotonic=lambda: state.seconds, sleep=sleep)
        monkeypatch.setattr(gate, "time", clock)
        monkeypatch.setattr(backup, "time", clock)
        monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr))
        monkeypatch.setattr(gate, "_sysctl", lambda key: state.level)
        monkeypatch.setattr(gate.os, "cpu_count", lambda: 10)
        monkeypatch.setattr(gate.os, "getloadavg", lambda: state.load)
        monkeypatch.setattr(gate, "_disk_reason", lambda *args, **kwargs: state.disk() if state.disk else None)
        monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 48 * 3600)
        monkeypatch.setattr(alarm, "emit_alarm", state.alarms.append)
        if HAS_OVERDUE:
            monkeypatch.setattr(overdue, "_now", lambda: START + timedelta(seconds=state.seconds))
        yield state


def receipt(mac, *, hours_old, **fields):
    created = START + timedelta(seconds=mac.seconds) - timedelta(hours=hours_old)
    return {
        "backup_log_provenance": "real",
        "db": str(mac.home / "brainlayer.db"),
        "snapshot": str(mac.home / f"{created:%Y-%m-%d}.db.zst"),
        "attempted_at": created.isoformat(),
        "snapshot_created_at": created.isoformat(),
        "local_verified": True,
        "local_integrity": "ok",
        **fields,
    }


def write_log(mac, *rows):
    with (mac.home / "backup-daily.log").open("a") as log:
        log.writelines(json.dumps(row) + "\n" for row in rows)


def verified(mac, *, hours_old, **fields):
    write_log(mac, receipt(mac, hours_old=hours_old, **fields))


def wait_for_admission(mac, *, give_up_after=None):
    """Seconds one gate process waited, or None when it gave up."""
    started = mac.seconds
    try:
        with gate.backup_heavy_gate(deadline=None if give_up_after is None else started + give_up_after):
            return mac.seconds - started
    except gate.BackupGateDeferred:
        return None


def showing():
    return job_alerts.active_alerts().get(ALERT)


def inbox_blocks(mac):
    return (mac.home / "inbox.md").read_text().count("BACKUP OVERDUE")


# The load limit


def test_ten_cores_at_load_15_do_not_hold_a_backup_back(mac):
    verified(mac, hours_old=1)
    mac.load = (15.0, 15.0, 15.0)
    assert wait_for_admission(mac) == 0
    assert showing() is None


@pytest.mark.parametrize(("cores", "limit"), [(8, 16), (10, 20), (14, 28)])
def test_default_limit_follows_the_core_count(mac, monkeypatch, cores, limit):
    verified(mac, hours_old=1)
    monkeypatch.setattr(gate.os, "cpu_count", lambda: cores)
    mac.load = (limit - 0.1,) * 3
    assert wait_for_admission(mac, give_up_after=60) == 0
    mac.load = (float(limit),) * 3
    assert wait_for_admission(mac, give_up_after=60) is None
    assert f"load {limit:.2f} (under {limit})" in job_alerts.active_alerts()["backup-daily"]


def test_the_setting_still_overrides_the_core_count(mac, monkeypatch):
    verified(mac, hours_old=1)
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOAD", "9")
    mac.load = (10.0, 10.0, 10.0)
    assert wait_for_admission(mac, give_up_after=60) is None


def test_one_spike_does_not_block_and_one_quiet_minute_does_not_admit(mac):
    verified(mac, hours_old=1)
    mac.load = (60.0, 14.0, 6.0)
    assert wait_for_admission(mac, give_up_after=60) == 0
    mac.load = (3.0, 35.0, 30.0)
    assert wait_for_admission(mac, give_up_after=60) is None


# The age of the last verified backup


@pytest.mark.parametrize(("load", "level"), [(40.0, "1"), (1.0, "4"), (40.0, "4")])
def test_past_26_hours_load_and_memory_pressure_are_waived_at_once_with_an_alarm(mac, load, level):
    verified(mac, hours_old=26.1)
    mac.load, mac.level = (load,) * 3, level
    assert wait_for_admission(mac, give_up_after=3600) == 0
    assert "more than 26 h ago" in showing()
    assert "waiting" not in showing()
    assert [item.code for item in mac.alarms] == ["BACKUP_OVERDUE"]
    assert inbox_blocks(mac) == 1
    assert "running overdue" in (mac.home / "heavy.log").read_text()


def test_under_26_hours_a_loaded_mac_still_waits_and_nothing_is_raised(mac):
    verified(mac, hours_old=20)
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=3600) is None
    assert showing() is None


def test_a_waiting_run_goes_ahead_the_moment_the_backup_turns_26_hours_old(mac):
    verified(mac, hours_old=25.9)
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac) == pytest.approx(360)  # Not the next 10-minute retry.
    assert showing()


def test_the_age_survives_a_restart_of_the_job(mac):
    """Main began a new 6-hour window with every process; the proof does not."""
    verified(mac, hours_old=20)
    mac.load = (40.0, 40.0, 40.0)
    for _ in range(5):  # Hours 20 to 25, one process each.
        assert wait_for_admission(mac, give_up_after=3600) is None
        assert showing() is None
    assert wait_for_admission(mac, give_up_after=3 * 3600) == pytest.approx(3600)


def test_the_setting_moves_the_limit_and_a_bad_value_keeps_the_default(mac, monkeypatch):
    mac.load = (40.0, 40.0, 40.0)
    verified(mac, hours_old=27)
    monkeypatch.setenv("BRAINLAYER_BACKUP_OVERDUE_HOURS", "30")
    assert wait_for_admission(mac, give_up_after=60) is None
    for bad in ("", "0", "-1", "nan", "inf", "soon"):
        monkeypatch.setenv("BRAINLAYER_BACKUP_OVERDUE_HOURS", bad)
        assert wait_for_admission(mac, give_up_after=60) == 0


def _no_log(mac):
    pass


def _empty_log(mac):
    (mac.home / "backup-daily.log").touch()


def _garbage(mac):
    (mac.home / "backup-daily.log").write_bytes(b"\x00\xffnot a receipt\n")


def _directory(mac):
    (mac.home / "backup-daily.log").mkdir()


def _failed_only(mac):
    verified(mac, hours_old=1, local_verified=False, local_integrity=None)


def _revoked(mac):
    row = receipt(mac, hours_old=1)
    write_log(mac, row, row | {"drive_md5_match": False})


def _other_database(mac):
    verified(mac, hours_old=1, db="/elsewhere/brainlayer.db")


def _from_the_future(mac):
    verified(mac, hours_old=-500)


def _snapshot_from_the_future(mac):
    verified(mac, hours_old=-500, attempted_at=(START - timedelta(hours=1)).isoformat())


def _odd_types(mac):
    verified(mac, hours_old=1, snapshot_created_at=7, attempted_at=["x"])


@pytest.mark.parametrize(
    "log",
    [
        _no_log,
        _empty_log,
        _garbage,
        _directory,
        _failed_only,
        _revoked,
        _other_database,
        _from_the_future,
        _snapshot_from_the_future,
        _odd_types,
    ],
)
def test_an_age_that_cannot_be_proven_counts_as_overdue(mac, log):
    log(mac)
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=3600) == 0
    assert "no verified backup is on record" in showing()


def test_a_damaged_line_does_not_hide_the_proof_around_it(mac):
    verified(mac, hours_old=1)
    with (mac.home / "backup-daily.log").open("ab") as log:
        log.write(b"\x00garbage\n")
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=60) is None
    assert showing() is None


# What is never waived


def test_a_full_disk_still_stops_an_overdue_run_and_the_alarm_says_so_once(mac):
    verified(mac, hours_old=27)
    mac.load = (40.0, 40.0, 40.0)
    mac.disk = lambda: f"disk space needs 50.000 GiB, has {9 + mac.seconds / 1e6:.3f} GiB available"
    assert wait_for_admission(mac, give_up_after=3 * 3600) is None
    assert wait_for_admission(mac, give_up_after=3 * 3600) is None
    assert "still waiting: disk space needs 50.000 GiB, has 9.000 GiB" in showing()  # One text, not one per try.
    assert len(mac.alarms) == inbox_blocks(mac) == 1
    assert not (mac.home / "lock").exists()


def test_another_lanes_lock_is_never_cleared_and_the_alarm_says_so(mac):
    verified(mac, hours_old=25)
    (mac.home / "lock").mkdir()
    (mac.home / "lock" / "owner").write_text("another lane")
    assert wait_for_admission(mac, give_up_after=1800) is None
    assert showing() is None
    assert wait_for_admission(mac, give_up_after=3600) is None
    assert f"still waiting: {LOCK_BUSY}" in showing()
    assert (mac.home / "lock" / "owner").read_text() == "another lane"


def test_a_scheduled_run_behind_both_heavy_slots_says_so_too(mac, monkeypatch):
    due = datetime(2026, 12, 25, 1)
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setenv(gate.priority.OCCURRENCE_ENV, due.isoformat())
    monkeypatch.setattr(gate, "_check_scheduled_due", lambda value: datetime.now())
    for name in (".m4-heavy.lock", ".m4-heavy-2.lock"):
        (mac.home / name).mkdir()
    verified(mac, hours_old=26.5)
    for _ in range(3):  # The calendar's retries: one short process each.
        with pytest.raises(gate.BackupGateDeferred):
            with gate.backup_heavy_gate(deadline=mac.seconds + 15, job_key="backup-snapshot"):
                pytest.fail("ran without a heavy slot")
        mac.seconds += 300
    assert f"still waiting: {LOCK_BUSY}" in showing()
    assert len(mac.alarms) == 1
    assert (mac.home / ".m4-heavy.lock").is_dir() and (mac.home / ".m4-heavy-2.lock").is_dir()


def test_the_alarm_follows_a_new_cause_without_being_raised_again(mac):
    verified(mac, hours_old=27)
    (mac.home / "lock").mkdir()
    assert wait_for_admission(mac, give_up_after=60) is None
    (mac.home / "lock").rmdir()
    mac.disk = lambda: "disk space needs 50.000 GiB, has 9.000 GiB available"
    assert wait_for_admission(mac, give_up_after=60) is None
    assert "still waiting: disk space" in showing()
    mac.disk = None
    assert wait_for_admission(mac, give_up_after=60) == 0
    assert "waiting" not in showing()
    assert len(mac.alarms) == inbox_blocks(mac) == 1


def test_an_upload_neither_needs_the_rule_nor_raises_the_alarm(mac, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    verified(mac, hours_old=50)
    assert wait_for_admission(mac) == 0
    assert showing() is None


# The whole run, and how the alarm ends


@pytest.fixture
def run(mac, monkeypatch):
    """`backup_daily.main()` with only the child replaced; the child's receipt is what ends the alarm."""

    def start(child):
        monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds, **kwargs: child())
        return backup.main()

    return start


def test_the_next_verified_backup_clears_the_alarm_and_a_new_episode_raises_it_again(mac, run):
    verified(mac, hours_old=27)
    mac.load = (40.0, 40.0, 40.0)

    def child():
        assert showing()  # Visible while the late backup runs.
        mac.seconds += 600
        verified(mac, hours_old=0)
        return 0

    assert run(child) == 0
    assert showing() is None
    mac.seconds += 27 * 3600
    assert run(child) == 0
    assert showing() is None
    assert len(mac.alarms) == inbox_blocks(mac) == 2


@pytest.mark.parametrize("code", [0, 1, 75])
def test_a_run_without_a_verified_backup_keeps_the_alarm(mac, run, code):
    verified(mac, hours_old=27)
    assert run(lambda: code) == code
    assert run(lambda: code) == code
    assert showing()
    assert len(mac.alarms) == 1


def test_a_verified_backup_clears_the_alarm_even_when_the_run_then_fails(mac, run):
    verified(mac, hours_old=27)
    assert run(lambda: verified(mac, hours_old=0) or 1) == 1
    assert showing() is None


def test_a_run_refused_before_the_gates_first_try_still_raises_the_alarm(mac, run, monkeypatch):
    verified(mac, hours_old=27)
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 30)
    assert run(lambda: pytest.fail("started without time to finish")) == 75
    assert "still waiting: backup phase all deferred" in showing()


def _health_tick(mac):
    return health_check.run_health_check(
        health_check.HealthCheckConfig(
            db_path=mac.home / "brainlayer.db",
            state_path=mac.home / "health-state.json",
            job_alert_path=mac.home / "alerts.json",
            backup_log_path=mac.home / "backup-daily.log",
            backup_staging_dir=mac.home,
            jsonl_backup_log_path=mac.home / "jsonl-backup.log",
            source_jsonl_globs=[],
            queue_dir=mac.home / "queue",
            pending_stores_path=mac.home / "pending-stores.jsonl",
            watcher_health_path=mac.home / "watcher-health.json",
            drain_health_path=mac.home / "drain-health.json",
            pause_sentinel_path=mac.home / "pause.sentinel",
        ),
        ps_output_fn=lambda: "",
        socket_request_fn=lambda *args, **kwargs: {},
        command_runner=lambda args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        now_fn=lambda: START + timedelta(seconds=mac.seconds),
    )


def test_the_health_check_shows_the_alarm_and_clears_it_when_no_run_is_left_to(mac):
    verified(mac, hours_old=27)
    (mac.home / "lock").mkdir()
    assert wait_for_admission(mac, give_up_after=60) is None
    shown = {issue.code: issue.message for issue in _health_tick(mac).issues}
    assert LOCK_BUSY in shown[f"job_alert_{ALERT}"]
    verified(mac, hours_old=0)  # Another process made the backup, then died before clearing.
    assert f"job_alert_{ALERT}" not in {issue.code for issue in _health_tick(mac).issues}
    assert showing() is None


def test_the_deferral_sweep_and_a_looser_setting_leave_the_alarm_alone(mac, monkeypatch):
    verified(mac, hours_old=27)
    assert wait_for_admission(mac) == 0
    deferral.sweep()
    assert showing()
    monkeypatch.setenv("BRAINLAYER_BACKUP_OVERDUE_HOURS", "48")
    assert not overdue.clear_if_verified()
    assert showing()


def test_a_backup_verified_between_the_gates_reading_and_the_alarm_wins(mac):
    verified(mac, hours_old=27)
    assert overdue.read_age().overdue
    verified(mac, hours_old=0)
    assert not overdue.raise_alarm("backup-daily")
    assert showing() is None


@pytest.mark.parametrize(("hours_old", "code"), [(27, 0), (1, 75)])
def test_a_real_process_under_a_real_load_reading(tmp_path, hours_old, code):
    """No fakes in the gate: this machine's own load against a limit it always exceeds."""
    script = tmp_path / "run.py"
    script.write_text(
        "from brainlayer import backup_daily as backup\n"
        "backup._supervise_backup_process = lambda *args, **kwargs: 0\n"
        "raise SystemExit(backup.main())\n"
    )
    db = tmp_path / "brainlayer.db"
    db.write_bytes(b"x" * 4096)
    created = (datetime.now(UTC) - timedelta(hours=hours_old)).isoformat()
    row = {
        "backup_log_provenance": "real",
        "db": str(db),
        "snapshot": str(tmp_path / "old.db.zst"),
        "attempted_at": created,
        "snapshot_created_at": created,
        "local_verified": True,
        "local_integrity": "ok",
    }
    (tmp_path / "backup-daily.log").write_text(json.dumps(row) + "\n")
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        PYTHONPATH=str(Path(gate.__file__).parents[1]),
        BRAINLAYER_DB=str(db),
        BRAINLAYER_BACKUP_HEAVY_HOST="m1",
        BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB="0",
        BRAINLAYER_BACKUP_HEAVY_LOAD="0.000001",
        BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS="1",
        BRAINLAYER_BACKUP_HEAVY_EXPECTED_ALL_SECONDS="1",
        BRAINLAYER_BACKUP_TIMEOUT_SECONDS="3",
        BRAINLAYER_BACKUP_STAGING_DIR=str(tmp_path / "staging"),
        BRAINLAYER_BACKUP_LOG_PATH=str(tmp_path / "backup-daily.log"),
        BRAINLAYER_JOB_ALERT_PATH=str(tmp_path / "alerts.json"),
        BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH=str(tmp_path / "deferrals.json"),
        BRAINLAYER_BACKUP_ALARM_INBOX="",
    )
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == code, done.stderr[-2000:]
    alerts = job_alerts.active_alerts(tmp_path / "alerts.json")
    assert (ALERT in alerts) is (code == 0)
