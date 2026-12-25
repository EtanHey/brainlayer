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
REAL_TIMEOUT = backup._configured_backup_timeout_seconds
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
            "BRAINLAYER_MACHINE_ID": "this-mac",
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

        dozed = set()

        def sleep(seconds):
            # Zero is fine once: the gate then sees that its deadline is over.
            assert seconds > 0 or state.seconds not in dozed, "the gate would spin"
            dozed.add(state.seconds)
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
            getattr(overdue, "new_run", lambda: None)()
        yield state


@pytest.fixture
def run(mac, monkeypatch):
    """`backup_daily.main()` with only the child replaced; the child's receipt is what ends the alarm."""

    def start(child):
        monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds, **kwargs: child())
        return backup.main()

    return start


def receipt(mac, *, hours_old, **fields):
    created = START + timedelta(seconds=mac.seconds) - timedelta(hours=hours_old)
    return {
        "backup_log_provenance": "real",
        "machine_id": "this-mac",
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
    assert showing().endswith("Load and memory pressure no longer hold a run back.")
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


def _another_mac(mac):
    """The database path is the same on every Mac of one owner; a copied home brings its log along."""
    verified(mac, hours_old=1, machine_id="other-mac")


def _no_mac(mac):
    row = receipt(mac, hours_old=1)
    del row["machine_id"]
    write_log(mac, row)


def _revoked_by_a_receipt(mac, **fields):
    row = receipt(mac, hours_old=1)
    write_log(mac, row, row | fields)


def _tomorrow():
    return (START + timedelta(hours=24)).isoformat()


def _revoked_by_an_error_from_the_future(mac):
    _revoked_by_a_receipt(mac, verification_error="bad", snapshot_created_at=_tomorrow())


def _revoked_by_a_checksum_from_the_future(mac):
    _revoked_by_a_receipt(mac, drive_md5_match=False, snapshot_created_at=_tomorrow(), attempted_at=_tomorrow())


def _revoked_by_a_receipt_without_a_mac(mac):
    _revoked_by_a_receipt(mac, verification_error="bad", machine_id=None)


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
        _another_mac,
        _no_mac,
        _revoked_by_an_error_from_the_future,
        _revoked_by_a_checksum_from_the_future,
        _revoked_by_a_receipt_without_a_mac,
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
    verified(mac, hours_old=3, machine_id=["this-mac"])
    with (mac.home / "backup-daily.log").open("ab") as log:
        log.write(b"\x00garbage\n")
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=60) is None
    assert showing() is None


def test_another_macs_receipts_change_nothing_here(mac):
    """Same database path, same snapshot name: its revocation is not ours, and its backup clears nothing."""
    row = receipt(mac, hours_old=1)
    write_log(mac, row, row | {"machine_id": "other-mac", "verification_error": "bad"})
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=60) is None
    assert showing() is None
    mac.seconds += 26 * 3600
    assert wait_for_admission(mac, give_up_after=60) == 0
    assert showing()
    verified(mac, hours_old=0, machine_id="other-mac")
    assert not overdue.clear_if_verified()
    assert showing()
    verified(mac, hours_old=0)
    assert overdue.clear_if_verified()


def test_this_macs_own_former_name_still_counts(mac, monkeypatch):
    monkeypatch.setitem(backup.PRIOR_MACHINE_IDS, "this-mac", ("old-name",))
    verified(mac, hours_old=1, machine_id="old-name")
    assert not overdue.read_age().overdue


def test_a_mac_without_a_name_cannot_prove_an_age(mac, monkeypatch):
    verified(mac, hours_old=1)
    monkeypatch.setenv("BRAINLAYER_MACHINE_ID", "not a name")
    assert wait_for_admission(mac) == 0
    assert showing().startswith("Backup overdue: this Mac's name could not be read (InvalidMachineIdError)")
    assert "no verified backup is on record" not in showing()


def _lookups(monkeypatch, *names):
    """This Mac's name as each lookup answers it; an error is raised, and the last answer repeats."""
    left, asked = list(names), []

    def look_up(env=None):
        asked.append(1)
        name = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(name, Exception):
            raise name
        return name

    monkeypatch.delenv("BRAINLAYER_MACHINE_ID")
    monkeypatch.setattr(backup, "resolve_machine_id", look_up)
    return asked


def test_the_name_is_looked_up_once_per_run_so_a_later_failure_changes_nothing(mac, run, monkeypatch):
    asked = _lookups(monkeypatch, "this-mac", backup.InvalidMachineIdError("no scutil"))
    verified(mac, hours_old=1)
    assert run(lambda: 1) == 1
    assert len(asked) == 1
    assert showing() is None and mac.alarms == []


def test_a_name_that_could_not_be_read_before_the_lock_is_tried_again_under_it(mac, monkeypatch):
    _lookups(monkeypatch, backup.InvalidMachineIdError("no scutil"), "this-mac")
    verified(mac, hours_old=1)
    mac.load = (40.0, 40.0, 40.0)
    assert wait_for_admission(mac, give_up_after=60) is None
    assert showing() is None


def test_the_next_run_looks_the_name_up_again(mac, monkeypatch):
    asked = _lookups(monkeypatch, "old-name", "this-mac")
    verified(mac, hours_old=1)
    assert wait_for_admission(mac) == 0
    assert showing()
    assert wait_for_admission(mac) == 0
    assert len(asked) == 2
    assert overdue.clear_if_verified()


# The reading under the lock decides


def _lock_held(mac):
    return (mac.home / "lock").exists()


def test_a_backup_verified_before_the_lock_was_taken_brings_the_load_limit_back(mac):
    verified(mac, hours_old=30)
    mac.load = (40.0, 40.0, 40.0)

    def disk():  # Another run finishes while this one looks at the disk.
        if not overdue_seen:
            overdue_seen.append(True)
            verified(mac, hours_old=0)

    overdue_seen = []
    mac.disk = disk
    assert wait_for_admission(mac, give_up_after=60) is None
    assert "load 40.00" in job_alerts.active_alerts()["backup-daily"]
    assert showing() is None
    assert not _lock_held(mac)


def test_a_backup_that_turns_26_hours_old_during_the_probes_raises_the_alarm(mac):
    verified(mac, hours_old=25.999)

    def disk():
        mac.seconds += 3

    mac.disk = disk
    assert wait_for_admission(mac) == 6
    assert showing()


@pytest.mark.parametrize("hours_old", [30, 1])
def test_a_slow_log_read_under_the_lock_cannot_outlast_the_hard_deadline(mac, monkeypatch, hours_old):
    """A recovery retry has 15 seconds; the log is read in full under the lock."""
    verified(mac, hours_old=hours_old)
    read = backup._read_backup_receipts

    def slow(*args, **kwargs):
        if _lock_held(mac):
            mac.seconds += 16
        return read(*args, **kwargs)

    monkeypatch.setattr(backup, "_read_backup_receipts", slow)
    assert wait_for_admission(mac, give_up_after=15) is None
    assert not _lock_held(mac)
    assert "deadline elapsed" in job_alerts.active_alerts()["backup-daily"]
    assert bool(showing()) is (hours_old == 30)
    assert "running" not in (mac.home / "heavy.log").read_text()  # The log never says that a refused run ran.


@pytest.mark.parametrize("hours_old", [30, 1])
@pytest.mark.parametrize("held", ["deferral", "alert"])
def test_a_wait_for_the_alarm_locks_cannot_outlast_the_hard_deadline(mac, run, monkeypatch, hours_old, held):
    """Another process holds a state lock while the gate clears its wait; the child never starts late."""
    verified(mac, hours_old=hours_old)
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_EXPECTED_ALL_SECONDS", "1")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", "5")
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 16)
    module, clear = (deferral, "clear") if held == "deferral" else (job_alerts, "report")
    take, real, clearing = module._locked, getattr(module, clear), []

    def waits(path):
        if clearing:
            mac.seconds += 16
        return take(path)

    def clears(*args, **kwargs):
        gone = (held == "deferral" or args[1] is None) and _lock_held(mac)
        clearing.extend([1] * gone)
        try:
            return real(*args, **kwargs)
        finally:
            clearing.clear()

    refusals = ["disk space needs 50.000 GiB"]
    mac.disk = lambda: refusals.pop() if refusals else None  # One wait, so there is an alert and a count to clear.
    monkeypatch.setattr(module, "_locked", waits)
    monkeypatch.setattr(module, clear, clears)
    assert run(lambda: pytest.fail("the child started after the deadline")) == 75
    assert not _lock_held(mac)
    assert "deadline elapsed" in job_alerts.active_alerts()["backup-daily"]
    log = (mac.home / "heavy.log").read_text()
    assert log.count("backup_daily took") == log.count("backup_daily released") == 1
    if held == "deferral":  # Not let in, so the wait goes on and its count is kept.
        assert json.loads((mac.home / "deferrals.json").read_text())["backup-daily"]["count"] == 2


# What is never waived


def test_a_full_disk_still_stops_an_overdue_run_and_the_alarm_says_so_once(mac):
    verified(mac, hours_old=27)
    mac.load = (40.0, 40.0, 40.0)
    mac.disk = lambda: f"disk space needs 50.000 GiB, has {9 + mac.seconds / 1e6:.3f} GiB available"
    assert wait_for_admission(mac, give_up_after=3 * 3600) is None
    assert wait_for_admission(mac, give_up_after=3 * 3600) is None
    assert (
        "last try was held back: disk space needs 50.000 GiB, has 9.000 GiB" in showing()
    )  # One text, not one per try.
    assert len(mac.alarms) == inbox_blocks(mac) == 1
    assert not (mac.home / "lock").exists()


def test_another_lanes_lock_is_never_cleared_and_the_alarm_says_so(mac):
    verified(mac, hours_old=25)
    (mac.home / "lock").mkdir()
    (mac.home / "lock" / "owner").write_text("another lane")
    assert wait_for_admission(mac, give_up_after=1800) is None
    assert showing() is None
    assert wait_for_admission(mac, give_up_after=3600) is None
    assert f"held back: {LOCK_BUSY}" in showing()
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
    assert f"held back: {LOCK_BUSY}" in showing()
    assert len(mac.alarms) == 1
    assert (mac.home / ".m4-heavy.lock").is_dir() and (mac.home / ".m4-heavy-2.lock").is_dir()


def test_the_alarm_follows_a_new_cause_without_being_raised_again(mac):
    verified(mac, hours_old=27)
    (mac.home / "lock").mkdir()
    assert wait_for_admission(mac, give_up_after=60) is None
    (mac.home / "lock").rmdir()
    mac.disk = lambda: "disk space needs 50.000 GiB, has 9.000 GiB available"
    assert wait_for_admission(mac, give_up_after=60) is None
    assert "held back: disk space" in showing()
    mac.disk = None
    assert wait_for_admission(mac, give_up_after=60) == 0
    assert "held back" not in showing()
    assert len(mac.alarms) == inbox_blocks(mac) == 1


def test_an_upload_neither_needs_the_rule_nor_raises_the_alarm(mac, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    verified(mac, hours_old=50)
    assert wait_for_admission(mac) == 0
    assert showing() is None


# The whole run, and how the alarm ends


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
    assert "held back: backup phase all deferred" in showing()


@pytest.mark.parametrize(
    "ending",
    [
        lambda: 1,
        lambda: 124,
        lambda: 0,  # Says it is fine, and left no verified backup.
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        lambda: (_ for _ in ()).throw(SystemExit(143)),
    ],
)
def test_a_run_let_in_before_26_hours_that_ends_after_them_without_a_backup_alarms(mac, run, ending):
    verified(mac, hours_old=25.9)

    def child():
        mac.seconds += 10 * 3600
        return ending()

    try:
        run(child)
    except (RuntimeError, SystemExit):
        pass
    assert "The last run failed: " in showing()
    assert len(mac.alarms) == 1


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", "", "IsADirectoryError"),
        ("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", "gone/lock", "FileNotFoundError"),
        ("BRAINLAYER_BACKUP_PHASE", "sideways", "ValueError: backup phase must be"),
    ],
)
def test_a_run_that_errors_before_it_gets_in_alarms_once_and_says_why(mac, run, monkeypatch, name, value, error):
    monkeypatch.setenv(name, value if name.endswith("PHASE") else str(mac.home / value))
    verified(mac, hours_old=2)
    for day in range(1, 4):
        mac.seconds += 24 * 3600
        with pytest.raises((OSError, ValueError)):
            run(lambda: pytest.fail("the gate let it in"))
        assert "Database backup failed" in job_alerts.active_alerts()["backup-daily"]
    assert f"The last run failed: {error}" in showing()
    assert len(mac.alarms) == inbox_blocks(mac) == 1


def test_a_bad_timeout_setting_still_stops_the_run_but_not_the_alarm(mac, run, monkeypatch):
    verified(mac, hours_old=27)
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", REAL_TIMEOUT)
    monkeypatch.setenv("BRAINLAYER_BACKUP_TIMEOUT_SECONDS", "soon")
    with pytest.raises(ValueError, match="must be an integer"):
        run(lambda: 0)
    assert "BRAINLAYER_BACKUP_TIMEOUT_SECONDS must be an integer" in showing()


def test_a_snapshot_refused_by_the_staging_lock_after_admission_is_named(mac, run):
    """The shape `_serialized_backup_run` writes: no snapshot, no Mac, and the child exits 1."""
    verified(mac, hours_old=27)
    busy = "backup already running in staging"

    def child():
        mac.seconds += 3
        now = (START + timedelta(seconds=mac.seconds)).isoformat()
        row = {"attempted_at": now, "db": str(mac.home / "brainlayer.db"), "backup_log_provenance": "real"}
        error = f"backup already running in {mac.home}/Private Folder/staging"
        log = mac.home / "backup-daily.log"
        backup._append_json_log(log, row | {"error_type": "BackupAlreadyRunningError", "error": error})
        return 1

    assert run(child) == 1
    assert f"The last run failed: {busy}" in showing()
    mac.seconds += 60
    seen = []
    assert run(lambda: seen.append(showing()) or 1) == 1
    assert busy in seen[0]  # Still true, and still said, while the next run works.
    assert "exit code 1" in showing()  # That run left no reason of its own.
    assert len(mac.alarms) == 1


def test_the_alarm_follows_every_new_failure(mac, run):
    verified(mac, hours_old=27)

    def fails(error):
        raise RuntimeError(error)

    for error in ("disk 1 is gone: a", "disk 1 is gone: b", "disk 2 is gone: b"):
        with pytest.raises(RuntimeError):
            run(lambda: fails(error))
        assert showing().endswith(f"The last run failed: RuntimeError: {error}")
    for code in (1, 124):
        assert run(lambda: code) == code
        assert f"exit code {code} " in showing()
    assert len(mac.alarms) == inbox_blocks(mac) == 1


@pytest.mark.parametrize(
    "theirs", [{}, {"run_id": "f" * 32}, {"run_id": None}, {"machine_id": "other-mac"}, {"phase": "upload"}]
)
def test_an_error_another_run_logged_meanwhile_is_never_named(mac, run, theirs):
    verified(mac, hours_old=27)

    def child():
        mac.seconds += 3
        now = (START + timedelta(seconds=mac.seconds)).isoformat()
        row = {"attempted_at": now, "db": str(mac.home / "brainlayer.db"), "backup_log_provenance": "real"}
        write_log(mac, row | {"error_type": "HttpError", "error": "drive quota exceeded"} | theirs)
        return 1

    assert run(child) == 1
    assert "drive quota" not in showing()
    assert "The last run failed: it ended with exit code 1 and no verified backup" in showing()


def test_every_receipt_of_one_run_carries_its_id_and_no_id_outlives_it(mac, run, monkeypatch):
    log, ids = mac.home / "backup-daily.log", []
    monkeypatch.setenv("BRAINLAYER_BACKUP_RUN_ID", "inherited")

    def child():
        ids.append(os.environ["BRAINLAYER_BACKUP_RUN_ID"])  # `_supervise_backup_process` copies the environment.
        backup._append_json_log(log, receipt(mac, hours_old=0))
        backup._append_json_log(log, receipt(mac, hours_old=0))
        return 0

    assert run(child) == run(child) == 0
    backup._append_json_log(log, receipt(mac, hours_old=0))
    logged = [json.loads(line).get("run_id") for line in log.read_text().splitlines()]
    assert logged == [ids[0], ids[0], ids[1], ids[1], None]
    assert len({*ids, "inherited"}) == 3


def test_what_leaves_the_mac_has_one_bounded_line_without_secrets_or_folders(mac, run):
    verified(mac, hours_old=25.9)
    key = "AIza" + "SyA0madeup0madeup0madeup0madeup0mad"
    random = "abcDEF123456789" + "xyzQWERTY987"
    error = (
        f"Authorization: Bearer madeup{'0' * 6} key={key} token {random}\n"
        f"cannot copy '/srv/someone/Private Folder/a b/live.db' or {mac.home}, "
        "file:///Volumes/Secret Disk/copy.db: failed " + "x" * 2000
    )

    def child():
        mac.seconds += 3600
        raise RuntimeError(error)

    with pytest.raises(RuntimeError):
        run(child)
    [event] = mac.alarms
    sent = event.context["cause"]
    assert showing().endswith(f"The last run failed: {sent}")
    assert sent.startswith("RuntimeError: Authorization: Bearer [REDACTED] key=[REDACTED:google] token [REDACTED] ")
    assert "cannot copy 'live.db' or ~, file:copy.db: failed xxx" in sent
    for text in (showing(), event.human_message(), (mac.home / "inbox.md").read_text()):
        for private in ("madeup", random, "someone", "Private", "Folder", "Secret", str(mac.home)):
            assert private not in text
    assert len(sent) == deferral.REASON_LIMIT and "\n" not in sent


def test_a_child_that_defers_after_admission_is_named(mac, run):
    verified(mac, hours_old=25.9)

    def child():
        mac.seconds += 3600
        job_alerts.report("backup-daily", "VACUUM fallback needs 9 bytes, has 1", replace_reason=True)
        return 75

    assert run(child) == 75
    assert "The last try was held back: VACUUM fallback needs" in showing()


def test_the_alarm_stays_true_after_the_run_gave_up(mac, run, monkeypatch):
    verified(mac, hours_old=27)
    (mac.home / "lock").mkdir()
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 5000)
    assert run(lambda: pytest.fail("ran without the lock")) == 75
    assert f"The last try was held back: {LOCK_BUSY}" in showing()
    assert "waiting" not in showing()


# A typo in a setting never stops the backup


@pytest.mark.parametrize("bad", ["oops", "", "20,0", "0", "-1", "nan", "inf"])
@pytest.mark.parametrize("name", ["LOAD", "WINDOW_SECONDS", "RETRY_SECONDS", "PRESSURE_LEVEL", "EXPECTED_ALL_SECONDS"])
def test_a_bad_number_in_a_gate_setting_warns_and_uses_the_default(mac, run, monkeypatch, caplog, name, bad):
    monkeypatch.setenv(f"BRAINLAYER_BACKUP_HEAVY_{name}", bad)
    verified(mac, hours_old=1)
    mac.load = (15.0, 15.0, 15.0)
    assert run(lambda: 0) == 0
    assert mac.seconds == 0
    assert f"BRAINLAYER_BACKUP_HEAVY_{name}={bad!r}" in caplog.text


def test_a_bad_number_in_a_disk_setting_keeps_the_default_reserve(mac, monkeypatch):
    from brainlayer import backup_clone

    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    default = backup_clone.host_reserve_bytes(), backup_clone.divergence_allowance_bytes()
    assert default[0] == 40 * 1024**3 and default[1] > 0
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", "forty")
    monkeypatch.setenv("BRAINLAYER_BACKUP_CLONE_WRITE_BYTES_PER_SECOND", "fast")
    assert (backup_clone.host_reserve_bytes(), backup_clone.divergence_allowance_bytes()) == default
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", "0")
    assert backup_clone.host_reserve_bytes() == 0


def test_a_platform_without_load_averages_waits_like_an_unreadable_load(mac, monkeypatch):
    monkeypatch.delattr(gate.os, "getloadavg")
    verified(mac, hours_old=1)
    assert wait_for_admission(mac, give_up_after=60) is None
    assert "resource probe unavailable: AttributeError" in job_alerts.active_alerts()["backup-daily"]
    mac.seconds += 26 * 3600
    assert wait_for_admission(mac, give_up_after=60) == 0


@pytest.mark.parametrize("ending", ["refused", "fails", "verifies"])
def test_an_upload_run_raises_nothing_but_its_verified_copy_clears(mac, run, monkeypatch, ending):
    verified(mac, hours_old=50)
    if ending == "verifies":
        overdue.raise_alarm("backup-daily")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setattr(gate, "_upload_staging_reason", lambda: "staging busy" if ending == "refused" else None)

    def child():
        if ending == "fails":
            return 1
        verified(mac, hours_old=1, uploaded=True, verified=True)
        return 0

    assert run(child) == {"refused": 75, "fails": 1, "verifies": 0}[ending]
    assert showing() is None


def _health_tick(mac, coverage=None):
    return health_check.run_health_check(
        health_check.HealthCheckConfig(
            db_path=mac.home / "brainlayer.db",
            state_path=mac.home / "health-state.json",
            job_alert_path=mac.home / "alerts.json",
            backup_log_path=mac.home / "backup-daily.log",
            backup_staging_dir=mac.home,
            jsonl_backup_log_path=mac.home / "jsonl-backup.log",
            session_coverage_path=coverage or mac.home / "session-coverage.json",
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


def test_the_alarm_and_the_session_coverage_check_do_not_touch_each_other(mac):
    """Two backups, two logs: a database backup ends the alarm only, and a coverage gap raises nothing here."""
    coverage = mac.home / "session-coverage.json"
    coverage.write_text(json.dumps({"schema_version": 1, "error": "OSError"}))
    (mac.home / "jsonl-backup.log").write_text(json.dumps({"session_coverage_schema": 1, "error": "no space"}) + "\n")

    def tick():
        return {issue.code for issue in _health_tick(mac, coverage).issues}

    verified(mac, hours_old=1)
    assert "session_coverage_gap" in tick() and showing() is None
    mac.seconds += 26 * 3600
    overdue.raise_alarm("backup-daily")
    assert {"session_coverage_gap", f"job_alert_{ALERT}"} <= tick()
    verified(mac, hours_old=0)
    codes = tick()
    assert "session_coverage_gap" in codes and f"job_alert_{ALERT}" not in codes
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
    assert not overdue.raise_alarm("backup-daily").overdue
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
        "machine_id": "this-mac",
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
        BRAINLAYER_MACHINE_ID="this-mac",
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
