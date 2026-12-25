"""Admission tests: real mkdir custody and real alerts, no DB or backup I/O."""

import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import backup_daily as backup
from brainlayer import backup_heavy_gate as gate
from brainlayer import backup_overdue, job_alerts

REAL_DISK_REASON = gate._disk_reason
REAL_EXPECTED_PHASE_SECONDS = gate.expected_phase_seconds


@pytest.fixture
def admission(monkeypatch):
    assert Path(gate.__file__).is_relative_to(Path.cwd())
    root = Path.cwd() / ".build.noindex" / "pytest"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory)
        monkeypatch.setenv("HOME", str(path))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(path / "lock"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", str(path / "lock"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(path / "heavy.log"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "20")
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", "10")
        monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(path / "alerts.json"))
        monkeypatch.delenv(backup.BACKUP_SUPERVISED_CHILD_ENV, raising=False)
        monkeypatch.delenv("BRAINLAYER_BACKUP_PHASE", raising=False)
        monkeypatch.delenv("BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT", raising=False)
        monkeypatch.delenv(gate.priority.OCCURRENCE_ENV, raising=False)
        monkeypatch.delenv(gate.priority.RECOVERY_ENV, raising=False)
        monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_PRESSURE_LEVEL", raising=False)
        monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(path / "journal.log"))
        monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(path))
        clock = [0.0]
        # Keep simulated lane time out of stdlib time: background uploader/library
        # threads may sleep while this fixture is active (including Linux CI).
        lane_time = SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        )
        monkeypatch.setattr(gate, "time", lane_time)
        monkeypatch.setattr(backup, "time", lane_time)
        fresh = backup_overdue.Age(datetime.now().astimezone(), None, 26 * 3600)
        monkeypatch.setattr(backup_overdue, "read_age", lambda **kwargs: fresh)  # See test_backup_overdue.
        monkeypatch.setattr(gate, "_pressure_reason", lambda *args: None)
        monkeypatch.setattr(gate, "_disk_reason", lambda host, failed_proofs=None, **kwargs: None)
        monkeypatch.setattr(gate, "expected_phase_seconds", lambda: 60)
        monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 3600)
        yield path, clock


@pytest.fixture
def disk_admission(admission, monkeypatch):
    path, clock = admission
    free_gib = [58]
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", raising=False)
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(path))
    monkeypatch.setattr(backup, "get_db_path", lambda: path / "synthetic.db")
    monkeypatch.setattr(backup, "_database_logical_size_bytes", lambda db: 16 * 1024**3)
    monkeypatch.setattr(backup, "_estimated_gzip_bytes", lambda staging, size: 8 * 1024**3)
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: False)
    monkeypatch.setattr(backup, "_rotate_verified_archives_before_upload", lambda _, **kw: [])

    def space(volume, *, include_available):
        assert volume == path
        assert include_available is (sys.platform == "darwin")
        free = int(free_gib[0] * 1024**3)
        return backup.disk_space.DiskSpace(free, free, 0, "fake", "fake")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", space)
    monkeypatch.setattr(gate, "_disk_reason", REAL_DISK_REASON)
    return path, clock, free_gib


@pytest.mark.parametrize("closed", ["lock", "pressure"])
def test_main_waits_then_runs_when_gate_opens(admission, monkeypatch, closed):
    path, clock = admission
    lock = path / "lock"
    if closed == "lock":
        lock.mkdir()
    else:
        monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high" if clock[0] == 0 else None)
    sleeps = []

    def sleep(seconds):
        alert = job_alerts.active_alerts()["backup-daily"]
        assert "since " in alert
        assert ("swap too high" if closed == "pressure" else "lock held") in alert
        sleeps.append(seconds)
        clock[0] += seconds
        if closed == "lock":
            lock.rmdir()  # Only the simulated owning lane releases this lock.

    def run(seconds):
        assert sleeps == [10]
        assert lock.is_dir()
        assert "backup-daily" not in job_alerts.active_alerts()  # Admitted: no longer waiting.
        return 0

    monkeypatch.setattr(gate.time, "sleep", sleep)
    monkeypatch.setattr(backup, "_supervise_backup_process", run)
    assert backup.main() == 0
    assert not lock.exists()
    assert not job_alerts.active_alerts()
    assert "deferred:" in (path / "heavy.log").read_text()
    assert "released" in (path / "heavy.log").read_text()


def test_held_lock_expires_with_durable_alert_and_is_never_removed(admission, monkeypatch):
    path, clock = admission
    lock = path / "lock"
    lock.mkdir()
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 80)  # hard budget, 60s reserved
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *a, **kw: pytest.fail("backup started"))
    assert backup.main() == 75
    assert clock[0] == 20
    assert lock.is_dir()
    assert "remaining phase window exhausted" in job_alerts.active_alerts()["backup-daily"]
    assert "took" not in (path / "heavy.log").read_text()


@pytest.mark.parametrize("failure", [RuntimeError("failed"), SystemExit(143), KeyboardInterrupt()])
def test_owned_lock_released_on_every_unwind(admission, monkeypatch, failure):
    path, _ = admission

    def run(*args):
        assert (path / "lock").is_dir()
        raise failure

    monkeypatch.setattr(backup, "_supervise_backup_process", run)
    with pytest.raises(type(failure)):
        backup.main()
    assert not (path / "lock").exists()
    assert (path / "heavy.log").read_text().count("released") == 1


def test_term_unwinds_owned_lock(admission):
    path, _ = admission
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit, match="143"):
        with gate.backup_heavy_gate():
            signal.raise_signal(signal.SIGTERM)
    assert not (path / "lock").exists()
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("key", ["backup-daily", "backup-snapshot"])
def test_admission_clears_the_wait_alert_this_gate_raised(admission, monkeypatch, key):
    path, clock = admission
    assert job_alerts.alert_path() == path / "alerts.json"  # Never the real job-alerts.json.
    other = "backup-snapshot" if key == "backup-daily" else "backup-daily"
    job_alerts.report(other, "Database backup failed; check the backup log")
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high" if clock[0] == 0 else None)
    waits = []

    def sleep(seconds):
        waits.append(job_alerts.active_alerts()[key])
        clock[0] += seconds

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with gate.backup_heavy_gate(job_key=key):
        alerts = job_alerts.active_alerts()
        assert key not in alerts  # Admitted and running, so no longer "waiting behind the gate".
        assert alerts[other] == "Database backup failed; check the backup log"  # Only its own key.
    assert len(waits) == 1
    assert "waiting behind the heavy-work gate" in waits[0] and "swap too high" in waits[0]


@pytest.mark.parametrize("key", ["backup-daily", "backup-snapshot"])
def test_admission_without_a_wait_keeps_an_alert_this_gate_did_not_raise(admission, monkeypatch, key):
    path, _ = admission
    assert job_alerts.alert_path() == path / "alerts.json"  # Never the real job-alerts.json.
    previous_night = "Database backup failed; check the backup log"
    job_alerts.report(key, previous_night)
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: pytest.fail("the gate waited"))
    with gate.backup_heavy_gate(job_key=key):
        assert job_alerts.active_alerts()[key] == previous_night
    assert job_alerts.active_alerts()[key] == previous_night  # Only the backup's own end clears it.


def test_snapshot_deadline_bounds_admission(admission, monkeypatch):
    path, clock = admission
    (path / "lock").mkdir()
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setenv(backup.BACKUP_CALENDAR_DEADLINE_ENV, "135")
    monkeypatch.setattr(backup, "default_snapshot_timeout_seconds", lambda: 60)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *a, **kw: pytest.fail("backup started"))
    assert backup.main() == 75
    assert clock[0] == 15  # 135 - 60 receipt reserve - 60 seconds of useful work
    assert "backup-snapshot" in job_alerts.active_alerts()


@pytest.mark.parametrize(("swap", "load", "closed"), [(8.9, 11.9, False), (9, 1, True), (1, 12, True)])
@pytest.mark.parametrize("platform", ["linux", "freebsd"])
def test_non_darwin_pressure_thresholds_are_strict(monkeypatch, swap, load, closed, platform):
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        gate,
        "Path",
        lambda path: SimpleNamespace(
            read_text=lambda: f"SwapTotal: 32000000 kB\nSwapFree: {int(32000000 - swap * 1024**2)} kB\n"
        ),
    )
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, load, 0))
    assert bool(gate._pressure_reason(9, 12)) is closed


@pytest.mark.parametrize("value", ["unknown", "", "0", "-1", "3", "nan", "inf"])
def test_darwin_pressure_probe_failure_is_closed(monkeypatch, value):
    monkeypatch.setattr(gate.sys, "platform", "darwin")
    monkeypatch.setattr(gate, "_sysctl", lambda key: value)
    assert "memory pressure level unavailable" in gate._pressure_reason(2, 12)


@pytest.mark.parametrize(
    "failure",
    [subprocess.TimeoutExpired("sysctl", 5), subprocess.CalledProcessError(1, ["sysctl"]), FileNotFoundError("sysctl")],
)
def test_darwin_pressure_sysctl_failure_is_closed(monkeypatch, failure):
    monkeypatch.setattr(gate.sys, "platform", "darwin")

    def unavailable(key):
        raise failure

    monkeypatch.setattr(gate, "_sysctl", unavailable)
    assert f"memory pressure level unavailable ({type(failure).__name__})" == gate._pressure_reason(2, 12)


@pytest.mark.parametrize(
    ("memory_limit", "load_limit", "expected"),
    [
        (2.5, 12.5, "memory pressure level 4 (under 2.5), load 3.00 (under 12.5)"),
        (1e-5, 1e6, "memory pressure level 4 (under 1e-05), load 3.00 (under 1e+06)"),
    ],
)
def test_darwin_pressure_limit_format_matches_menu_contract(monkeypatch, memory_limit, load_limit, expected):
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(gate, "_sysctl", lambda key: "4")
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, 3, 0))
    assert gate._pressure_reason(memory_limit, load_limit) == expected


@pytest.mark.parametrize("load", [float("nan"), float("inf")])
def test_nonfinite_pressure_measurement_reason_names_memory(monkeypatch, load):
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(gate, "_sysctl", lambda key: "1")
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, load, 0))
    assert gate._pressure_reason(2, 12) == "non-finite memory/load measurement"


@pytest.mark.parametrize(
    ("level", "load", "limit", "closed"),
    [(1, 5, None, False), (2, 5, None, True), (4, 5, None, True), (1, 12, None, True), (2, 5, "4", False)],
)
def test_darwin_pressure_admission_uses_kernel_level(admission, monkeypatch, level, load, limit, closed):
    path, clock = admission
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "21600")
    monkeypatch.setattr(gate.os, "cpu_count", lambda: 6)  # A default load limit of 12.
    if limit is not None:
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_PRESSURE_LEVEL", limit)
    probes = []

    def sysctl(key):
        probes.append(key)
        return str(level) if key == "kern.memorystatus_vm_pressure_level" else "used = 20G"

    monkeypatch.setattr(gate, "_sysctl", sysctl)
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, load, 0))
    monkeypatch.setattr(gate, "_pressure_reason", REAL_PRESSURE_REASON)
    if closed:
        with (
            pytest.raises(gate.BackupGateDeferred, match=f"memory pressure level {level} .*load {load}"),
            gate.backup_heavy_gate(deadline=15),
        ):
            pytest.fail("kernel pressure or load was ignored")
        assert clock[0] == 15
    else:
        with gate.backup_heavy_gate(deadline=15):
            assert clock[0] == 0
            assert (path / "lock").is_dir()
    assert probes and set(probes) == {"kern.memorystatus_vm_pressure_level"}
    assert not (path / "lock").exists()


def test_pressure_window_ends_runs_under_lock_and_clears_alert_on_admission(admission, monkeypatch):
    path, clock = admission
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high")

    def run(seconds):
        assert clock[0] == 20
        assert (path / "lock").is_dir()
        assert "backup-daily" not in job_alerts.active_alerts()  # The heavy log keeps the ignored reason.
        assert seconds == 3580
        return 0

    monkeypatch.setattr(backup, "_supervise_backup_process", run)
    assert backup.main() == 0
    assert not job_alerts.active_alerts()
    assert not (path / "lock").exists()
    assert "running past window" in (path / "heavy.log").read_text()
    assert "ignoring pressure/load: swap too high" in (path / "heavy.log").read_text()


@pytest.fixture
def dated_admission(admission, monkeypatch):
    path, clock = admission
    due = datetime(2026, 12, 7, 14)
    wall = [due]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            value = wall[0] + timedelta(seconds=clock[0])
            return value if tz is None else value.astimezone(tz)

    monkeypatch.setattr(gate, "datetime", Clock)
    monkeypatch.setattr(gate.priority, "schedule", lambda home: (due.time(), None))
    monkeypatch.setenv(gate.priority.OCCURRENCE_ENV, due.isoformat())
    monkeypatch.setenv(gate.priority.RECOVERY_ENV, "1")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "21600")
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(
        gate, "_sysctl", lambda key: "2" if key == "kern.memorystatus_vm_pressure_level" else "used = 21.5G"
    )
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, 20, 0))
    monkeypatch.setattr(gate, "_pressure_reason", REAL_PRESSURE_REASON)
    return path, clock, wall, due


@pytest.mark.parametrize(("age", "admitted_at"), [(21660, 0), (21600, 0), (21595, 5), (3600, None)])
def test_dated_recovery_pressure_window_starts_at_due(dated_admission, age, admitted_at):
    path, clock, wall, due = dated_admission
    wall[0] = due + timedelta(seconds=age)
    if admitted_at is None:
        with (
            pytest.raises(gate.BackupGateDeferred, match="remaining phase window exhausted"),
            gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"),
        ):
            pytest.fail("recent due occurrence bypassed pressure")
        assert clock[0] == 15
        assert "running past window" not in (path / "heavy.log").read_text()
    else:
        with gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"):
            assert clock[0] == admitted_at
            assert (path / "lock").is_dir()
        log = (path / "heavy.log").read_text()
        assert "running past window after 21600s; ignoring pressure/load" in log
        assert "window measured from due time" in log
    assert not (path / "lock").exists()


@pytest.mark.parametrize(("window_remaining", "admitted"), [(10, True), (20, False)])
def test_dated_recovery_rechecks_pressure_window_under_lock(dated_admission, monkeypatch, window_remaining, admitted):
    path, clock, wall, due = dated_admission
    wall[0] = due + timedelta(seconds=21600 - window_remaining)
    pressure_probes, disk_custody = [], []

    def sysctl(key):
        assert key == "kern.memorystatus_vm_pressure_level"
        pressure_probes.append(clock[0])
        if len(pressure_probes) == 1:
            return "1"
        clock[0] += 5  # A later sysctl can spend the remainder of a recovery's 15-second admission.
        return "2"

    def disk(host, failed_proofs=None, *, deadline=None):
        assert deadline == 15
        disk_custody.append((path / "lock").exists())
        if len(disk_custody) == 1:
            clock[0] += 11  # Cross the pressure deadline during the pre-lock disk work.
        return None

    monkeypatch.setattr(gate, "_sysctl", sysctl)
    monkeypatch.setattr(gate.os, "cpu_count", lambda: 10)
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, 5, 0))
    monkeypatch.setattr(gate, "_disk_reason", disk)
    if admitted:
        with gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"):
            assert clock[0] == 11
            assert (path / "lock").is_dir()
        assert pressure_probes == [0]
        assert disk_custody == [False, True]  # Expiry still requires a disk recheck under custody.
        assert "ignoring pressure/load" in (path / "heavy.log").read_text()
    else:
        with (
            pytest.raises(gate.BackupGateDeferred, match="remaining phase window exhausted"),
            gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"),
        ):
            pytest.fail("pressure was ignored before the window expired")
        assert clock[0] == 16
        assert pressure_probes == [0, 11]
    assert not (path / "lock").exists()


@pytest.mark.parametrize("blocker", ["disk", "lock"])
def test_dated_past_window_preserves_disk_and_lane_custody(dated_admission, monkeypatch, blocker):
    path, clock, wall, due = dated_admission
    wall[0] = due + timedelta(hours=7)
    if blocker == "lock":
        (path / "lock").mkdir()
        (path / "lock" / "owner").write_text("foreign lane")
    else:
        monkeypatch.setattr(gate, "_disk_reason", lambda *a, **kw: "disk floor")
    with (
        pytest.raises(gate.BackupGateDeferred, match="remaining phase window exhausted"),
        gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"),
    ):
        pytest.fail("past-window admission bypassed disk or foreign custody")
    assert clock[0] == 15
    assert "running past window" not in (path / "heavy.log").read_text()
    if blocker == "lock":
        assert (path / "lock" / "owner").read_text() == "foreign lane"


def test_past_window_still_waits_for_another_lanes_lock(admission, monkeypatch):
    path, clock = admission
    lock = path / "lock"
    lock.mkdir()
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "load too high")

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] == 30:
            lock.rmdir()  # The simulated owner releases, never the backup.

    def run(seconds):
        assert clock[0] == 30
        assert lock.is_dir()
        assert "backup-daily" not in job_alerts.active_alerts()  # Admitted: no longer waiting.
        return 1

    monkeypatch.setattr(gate.time, "sleep", sleep)
    monkeypatch.setattr(backup, "_supervise_backup_process", run)
    assert backup.main() == 1
    assert not lock.exists()
    # A failed forced run reports its failure, never a stale "waiting" alert.
    assert job_alerts.active_alerts()["backup-daily"] == "Database backup failed; check the backup log"


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_invalid_config_warns_and_uses_the_default(admission, monkeypatch, caplog, value):
    """One typo used to stop every backup from then on."""
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "9000")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", value)
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "busy" if clock[0] < 1 else None)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == 0
    assert clock[0] == 600  # The default retry.
    assert "BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS" in caplog.text
    assert not (path / "lock").exists()


def test_an_error_in_the_gate_releases_the_lock_and_is_reported(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(path))
    with pytest.raises(IsADirectoryError):
        backup.main()
    assert not (path / "lock").exists()
    assert "backup-daily" in job_alerts.active_alerts()


@pytest.mark.parametrize(("brand", "host"), [("Apple M1 Pro", "m1"), ("Apple M4", "m4")])
def test_cpu_detection(monkeypatch, brand, host):
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_HOST", raising=False)
    monkeypatch.setattr(gate.sys, "platform", "darwin")
    monkeypatch.setattr(gate, "_sysctl", lambda key: brand)
    assert gate._host() == host


def test_m1_at_37_gib_still_runs_backup(disk_admission, monkeypatch):
    path, _, free_gib = disk_admission
    free_gib[0] = 37
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    monkeypatch.setattr(gate.sys, "platform", "darwin")
    monkeypatch.setattr(
        gate, "_sysctl", lambda key: "1" if key == "kern.memorystatus_vm_pressure_level" else "used = 1M"
    )
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0, 1, 0))
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: True)  # peak 34 GiB, no extra M1 reserve
    # Remove the fixture's pressure fake: exercise the production resource check.
    monkeypatch.setattr(gate, "_pressure_reason", REAL_PRESSURE_REASON)
    ran = []
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: ran.append(seconds) or 0)
    assert backup.main() == 0
    assert ran == [3600]
    assert not (path / "lock").exists()


REAL_PRESSURE_REASON = gate._pressure_reason


def test_m4_disk_floor_defers_and_alerts_even_past_pressure_window(disk_admission, monkeypatch):
    path, clock, _ = disk_admission
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 100)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *args: pytest.fail("disk floor waived"))
    assert backup.main() == 75
    assert clock[0] == 40  # Includes retries beyond the 20-second pressure window.
    assert "needs 66.001 GiB, has 58.000 GiB" in job_alerts.active_alerts()["backup-daily"]
    assert not (path / "lock").exists()
    assert "running past window" not in (path / "heavy.log").read_text()


def test_full_verify_peak_streams_without_second_compressed_copy(disk_admission, monkeypatch):
    _, _, free_gib = disk_admission
    free_gib[0] = 70
    assert REAL_DISK_REASON("m4") is None  # ordinary: 16 raw + 8 compressed + 2 floor + 40 reserve
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: True)
    assert REAL_DISK_REASON("m4") is None
    free_gib[0] = 66
    assert "needs 66.001 GiB, has 66.000 GiB" in REAL_DISK_REASON("m4")


def test_disk_floor_rechecks_under_lock(disk_admission, monkeypatch):
    path, clock, free_gib = disk_admission
    free_gib[0] = 100
    real_measure = backup.disk_space.measure_disk_space
    observations = []

    def measure(volume, **kwargs):
        observations.append((path / "lock").exists())
        free_gib[0] = 58 if len(observations) == 2 else 100
        return real_measure(volume, **kwargs)

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", measure)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == 0
    assert observations == [False, True, False, True]
    assert clock[0] == 10
    assert not job_alerts.active_alerts()


def test_disk_shortage_refreshes_existing_pressure_alert_without_clearing(disk_admission, monkeypatch):
    _, clock, free_gib = disk_admission
    free_gib[0] = 100
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high")
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 100)

    def sleep(seconds):
        assert "backup-daily" in job_alerts.active_alerts()
        clock[0] += seconds
        free_gib[0] = 58

    monkeypatch.setattr(gate.time, "sleep", sleep)
    assert backup.main() == 75
    assert "needs 66.001 GiB, has 58.000 GiB" in job_alerts.active_alerts()["backup-daily"]


def test_host_floor_is_configurable_and_zero_is_valid(disk_admission, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", "0")
    assert REAL_DISK_REASON("m4") is None
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", "60")
    assert "needs 86.001 GiB" in REAL_DISK_REASON("m4")


def test_disk_boundary_accepts_exact_peak_plus_reserve(disk_admission):
    _, _, free_gib = disk_admission
    free_gib[0] = 66 + 1 / 1024  # Includes the peak helper's 1 MiB copy allowance.
    assert REAL_DISK_REASON("m4") is None
    free_gib[0] -= 1 / 1024**3
    assert REAL_DISK_REASON("m4") is not None


def test_apfs_clone_budget_admits_m4_without_lowering_its_host_floor(disk_admission, monkeypatch):
    _, _, free_gib = disk_admission
    free_gib[0] = 60
    monkeypatch.setattr(backup.backup_clone, "supported", lambda *args: True)
    assert REAL_DISK_REASON("m4") is None
    free_gib[0] = 50
    assert "host floor" in REAL_DISK_REASON("m4")


def upload_receipt(path, *, streaming=False, name="2026-11-22.db.zst"):
    archive = path / name
    with archive.open("wb") as stream:
        stream.truncate(8 * 1024**3)  # Sparse metadata fixture; no payload is read or uploaded.
    row = {
        "snapshot": str(archive),
        "db": str(path / "synthetic.db"),
        "local_verified": True,
        "raw_sha256": "a" * 64 if streaming else None,
    }
    backup._append_json_log(backup._backup_log_path(None, db_path=path / "synthetic.db"), row)
    return archive


@pytest.mark.parametrize(("phase", "expected"), [("upload", 0), ("all", 75), ("snapshot", 75)])
def test_upload_at_60_gib_is_admitted_but_snapshot_is_not(disk_admission, monkeypatch, phase, expected):
    path, _, free_gib = disk_admission
    free_gib[0] = 60
    upload_receipt(path)
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", phase)
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 100)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == expected


def test_upload_streaming_full_verification_needs_no_new_payload_files(disk_admission, monkeypatch):
    path, _, free_gib = disk_admission
    free_gib[0] = 43
    upload_receipt(path, streaming=True)
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: True)
    monkeypatch.setattr(backup, "_database_logical_size_bytes", lambda db: pytest.fail("upload opened DB"))
    monkeypatch.setattr(backup, "_estimated_gzip_bytes", lambda *args: pytest.fail("upload budgeted compression"))
    assert REAL_DISK_REASON("m4") is None


def test_upload_legacy_full_verification_reserves_only_new_restore_and_download(disk_admission, monkeypatch):
    path, _, free_gib = disk_admission
    free_gib[0] = 60
    upload_receipt(path)
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: True)
    assert "needs 66.001 GiB" in REAL_DISK_REASON("m4")  # 16 restore + 8 download + 2 + 40.


def test_upload_budget_covers_batch_candidates_but_honors_selected_target(disk_admission, monkeypatch):
    path, _, free_gib = disk_admission
    free_gib[0] = 60
    selected = upload_receipt(path, streaming=True)
    upload_receipt(path, name="2026-11-21.db.zst")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda date: True)
    assert "needs 66.001 GiB" in REAL_DISK_REASON("m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT", selected.name)
    assert REAL_DISK_REASON("m4") is None


def test_alert_tracks_disk_then_pressure_then_lock(disk_admission, monkeypatch):
    path, clock, free_gib = disk_admission
    lock = path / "lock"
    lock.mkdir()
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_WINDOW_SECONDS", "100")
    # Pressure is checked before disk, so it opens at 0 for the disk shortage to name itself.
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high" if 10 <= clock[0] < 20 else None)

    def sleep(seconds):
        assert {0: "needs", 10: "swap too high", 20: "lock held"}[clock[0]] in job_alerts.active_alerts()[
            "backup-daily"
        ]
        clock[0] += seconds
        free_gib[0] = 100
        if clock[0] == 30:
            lock.rmdir()

    monkeypatch.setattr(gate.time, "sleep", sleep)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == 0
    assert not job_alerts.active_alerts()


@pytest.mark.parametrize(("phase", "seconds"), [("snapshot", 2400), ("upload", 1800), ("all", 4200)])
def test_expected_duration_is_phase_specific(admission, monkeypatch, phase, seconds):
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", phase)
    monkeypatch.delenv(f"BRAINLAYER_BACKUP_HEAVY_EXPECTED_{phase.upper()}_SECONDS", raising=False)
    assert REAL_EXPECTED_PHASE_SECONDS() == seconds
    monkeypatch.setenv(f"BRAINLAYER_BACKUP_HEAVY_EXPECTED_{phase.upper()}_SECONDS", "123")
    assert REAL_EXPECTED_PHASE_SECONDS() == 123


def test_late_lock_release_cannot_start_a_phase_without_its_expected_budget(admission, monkeypatch):
    path, clock = admission
    lock = path / "lock"
    lock.mkdir()
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_EXPECTED_UPLOAD_SECONDS", raising=False)
    monkeypatch.setattr(gate, "expected_phase_seconds", REAL_EXPECTED_PHASE_SECONDS)
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 2000)

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] >= 210:
            lock.rmdir()

    monkeypatch.setattr(gate.time, "sleep", sleep)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == 75
    assert clock[0] == 200  # Reserve 1800 seconds for upload, never the old 60-second tail.
    assert "phase window exhausted" in job_alerts.active_alerts()["backup-daily"]
    assert lock.is_dir()


def test_admission_clock_does_not_advance_when_a_background_thread_sleeps(admission):
    _, clock = admission
    sleeper = threading.Thread(target=lambda: time.sleep(0.001))
    sleeper.start()
    sleeper.join(timeout=1)
    assert not sleeper.is_alive()
    assert clock == [0.0]  # Other threads must never run this test's simulated lane callback.


def test_initial_budget_shorter_than_expected_phase_defers_and_alerts(admission, monkeypatch):
    path, _ = admission
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_EXPECTED_ALL_SECONDS", raising=False)
    monkeypatch.setattr(gate, "expected_phase_seconds", REAL_EXPECTED_PHASE_SECONDS)
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 1000)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: pytest.fail("short run started"))
    assert backup.main() == 75
    assert "needs 4200s expected work, has 1000s" in job_alerts.active_alerts()["backup-daily"]
    assert not (path / "lock").exists()


def test_unmeasurable_disk_is_not_waived_past_window(disk_admission, monkeypatch):
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 100)
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *args: pytest.fail("unknown disk admitted"))

    def fail(*args, **kwargs):
        raise OSError("synthetic disk probe failure")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", fail)
    assert backup.main() == 75
    assert "disk space measurement unavailable" in job_alerts.active_alerts()["backup-daily"]


@pytest.mark.parametrize("floor", ["-1", "nan", "inf"])
def test_invalid_host_floor_keeps_the_default_floor(disk_admission, monkeypatch, floor):
    path, _, _ = disk_admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", floor)
    assert backup.main() == 75  # 58 GiB are free: enough for the backup, not for the M4's 40 on top.
    assert "peak plus 40 GiB host floor" in job_alerts.active_alerts()["backup-daily"]
    assert not (path / "lock").exists()


def test_no_lock_churn_when_pressure_is_closed(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high")
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 80)
    assert backup.main() == 75
    log = (path / "heavy.log").read_text()
    assert "took" not in log and "released" not in log


def test_pressure_is_rechecked_under_lock(admission, monkeypatch):
    path, _ = admission
    probes = iter([None, "pressure changed", None, None])
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: next(probes))
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: 0)
    assert backup.main() == 0
    log = (path / "heavy.log").read_text()
    assert "pressure changed" in log
    assert log.count("took") == log.count("released") == 1


def test_host_detection_failure_names_the_gate(admission, monkeypatch):
    def fail():
        raise OSError("sysctl unavailable")

    monkeypatch.setattr(gate, "_host", fail)
    assert backup.main() == 75
    assert "heavy-work gate host detection failed" in job_alerts.active_alerts()["backup-daily"]


def test_admission_wait_reduces_child_budget(admission, monkeypatch):
    _, clock = admission
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "busy" if clock[0] == 0 else None)
    budgets = []
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda seconds: budgets.append(seconds) or 0)
    assert backup.main() == 0
    assert budgets == [3590]


def test_sigterm_while_waiting_keeps_first_deferral_alert(admission, monkeypatch):
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: "swap too high")
    monkeypatch.setattr(gate.time, "sleep", lambda seconds: signal.raise_signal(signal.SIGTERM))
    with pytest.raises(SystemExit, match="143"):
        backup.main()
    assert "swap too high" in job_alerts.active_alerts()["backup-daily"]


def test_sigkill_mid_wait_leaves_durable_alert(admission):
    path, _ = admission
    read_fd, write_fd = os.pipe()
    script = """
import os, signal
from brainlayer import backup_daily as backup, backup_heavy_gate as gate, backup_overdue
backup_overdue.read_age = lambda **kwargs: backup_overdue.Age(None, None, 3600)
gate._pressure_reason = lambda *args: 'swap too high'
gate._disk_reason = lambda host, failed_proofs=None, **kwargs: None
def wait(seconds):
    os.write(int(os.environ['BACKUP_TEST_READY_FD']), b'w')
    signal.pause()
gate.time.sleep = wait
backup._supervise_backup_process = lambda *args: (_ for _ in ()).throw(AssertionError('backup started'))
backup.main()
"""
    env = dict(os.environ, BACKUP_TEST_READY_FD=str(write_fd), PYTHONPATH=str(Path.cwd() / "src"))
    child = subprocess.Popen([sys.executable, "-c", script], env=env, pass_fds=(write_fd,), stdout=subprocess.DEVNULL)
    os.close(write_fd)
    try:
        assert select.select([read_fd], [], [], 10)[0], "child never reached the wait"
        assert os.read(read_fd, 1) == b"w"
        assert "since " in job_alerts.active_alerts(path / "alerts.json")["backup-daily"]
        child.kill()
        assert child.wait(timeout=5) == -signal.SIGKILL
        assert "swap too high" in job_alerts.active_alerts(path / "alerts.json")["backup-daily"]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        os.close(read_fd)


def test_m1_reserves_next_slot_while_another_lane_holds_lock(admission, monkeypatch):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    lock, next_slot = path / "lock", path / ".m1-heavy.next"
    lock.mkdir()

    def sleep(seconds):
        reservation = next_slot.read_text()
        assert reservation.startswith("brainlayer-backup backup-daily ")
        clock[0] += seconds
        lock.rmdir()  # Its owner releases; a competing cooperative lane backs off.
        competitor_took_lock = not next_slot.read_text().strip()
        if competitor_took_lock:
            lock.mkdir()
        assert not competitor_took_lock
        assert next_slot.read_text() == reservation

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with gate.backup_heavy_gate(deadline=30):
        assert lock.is_dir()
        assert not next_slot.exists()  # Remove, never empty, on acquisition.
    assert clock[0] == 10


def test_m1_respects_foreign_next_even_when_lock_is_free(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    next_slot = path / ".m1-heavy.next"
    next_slot.write_text("another-lane\n")
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=30):
            pytest.fail("backup stole another lane's slot")
    assert next_slot.read_text() == "another-lane\n"
    assert not (path / "lock").exists()


@pytest.mark.parametrize("ending", ["deadline", "signal", "exception"])
def test_m1_cleans_own_waiting_reservation(admission, monkeypatch, ending):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    (path / "lock").mkdir()
    next_slot = path / ".m1-heavy.next"

    def sleep(seconds):
        assert next_slot.read_text().startswith("brainlayer-backup ")
        if ending == "signal":
            signal.raise_signal(signal.SIGTERM)
        if ending == "exception":
            raise RuntimeError("synthetic failure")
        clock[0] += seconds

    monkeypatch.setattr(gate.time, "sleep", sleep)
    expected = {"deadline": gate.BackupGateDeferred, "signal": SystemExit, "exception": RuntimeError}[ending]
    with pytest.raises(expected):
        with gate.backup_heavy_gate(deadline=10):
            pytest.fail("held lock admitted")
    assert not next_slot.exists()
    assert (path / "lock").is_dir()


def test_m1_never_cleans_a_replacement_reservation(admission, monkeypatch):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    (path / "lock").mkdir()
    next_slot = path / ".m1-heavy.next"

    def sleep(seconds):
        assert next_slot.read_text().startswith("brainlayer-backup ")
        next_slot.write_text("replacement-lane")
        clock[0] += seconds

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=10):
            pytest.fail("held lock admitted")
    assert next_slot.read_text() == "replacement-lane"


def test_m1_reclaims_foreign_next_only_after_lock_observed_free_over_ten_minutes(admission, monkeypatch):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    next_slot = path / ".m1-heavy.next"
    next_slot.write_text("another-lane")
    os.utime(next_slot, (1, 1))  # Old file age alone cannot establish a free lock.

    def sleep(seconds):
        assert next_slot.read_text() == "another-lane"
        clock[0] += seconds

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with gate.backup_heavy_gate(deadline=650):
        assert clock[0] == 610
        assert not next_slot.exists()


def test_m1_does_not_follow_next_symlink(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    target = path / "foreign"
    target.write_text("")
    next_slot = path / ".m1-heavy.next"
    next_slot.symlink_to(target)
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=10):
            pytest.fail("unsafe reservation admitted")
    assert next_slot.is_symlink()
    assert target.read_text() == ""


def test_m4_never_reads_or_writes_next(admission, monkeypatch):
    path, _ = admission
    next_slot = path / ".m1-heavy.next"
    next_slot.symlink_to(path / "absent")
    with gate.backup_heavy_gate():
        assert next_slot.is_symlink()
    assert next_slot.is_symlink()
    assert not (path / ".m4-heavy.next").exists()


def test_m1_rechecks_foreign_reservation_after_resource_probe(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    next_slot = path / ".m1-heavy.next"

    def pressure(*args):
        next_slot.write_text("new-lane")
        return None

    monkeypatch.setattr(gate, "_pressure_reason", pressure)
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=10):
            pytest.fail("backup stole a slot published during its probe")
    assert next_slot.read_text() == "new-lane"
    assert not (path / "lock").exists()


@pytest.mark.parametrize("replacement", ["content", "inode", "mtime"])
def test_m1_stale_timer_restarts_for_fresh_reservation(admission, monkeypatch, replacement):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    next_slot = path / ".m1-heavy.next"
    next_slot.write_text("lane-x")

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] == 600:
            lock = path / "lock"
            lock.mkdir()  # X takes/releases between the backup's samples.
            if replacement == "inode":
                fresh = path / "fresh"
                fresh.write_text("lane-x")
                fresh.replace(next_slot)
            elif replacement == "content":
                next_slot.write_text("lane-y fresh")
            else:
                info = next_slot.stat()
                os.utime(next_slot, ns=(info.st_atime_ns, info.st_mtime_ns + 1))
            lock.rmdir()

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=650):
            pytest.fail("fresh reservation was reclaimed using X's old timer")
    assert next_slot.read_text() == ("lane-y fresh" if replacement == "content" else "lane-x")


@pytest.mark.parametrize("probe", ["pressure", "disk"])
def test_m1_resource_deferral_withdraws_reservation(admission, monkeypatch, probe):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    lock, next_slot = path / "lock", path / ".m1-heavy.next"
    lock.mkdir()
    monkeypatch.setattr(gate, f"_{probe}_reason", lambda *args, **kwargs: "resource unavailable" if clock[0] else None)

    def sleep(seconds):
        if clock[0] == 0:
            assert next_slot.exists()
            lock.rmdir()
        else:
            assert not next_slot.exists()
            lock.mkdir()  # Another cooperative lane can take the free lock.
            lock.rmdir()
        clock[0] += seconds

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=20):
            pytest.fail("resource deferral admitted")
    assert not next_slot.exists()


def test_m1_exclusive_publication_preserves_concurrent_foreign_slot(admission, monkeypatch):
    path, _ = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    (path / "lock").mkdir()
    next_slot = path / ".m1-heavy.next"
    # Exercise both the old replace publisher and the exclusive link publisher.
    for name in ("link", "replace"):
        original = getattr(gate.os, name)

        def publish(source, target, *args, _original=original, **kwargs):
            if Path(target) == next_slot:
                next_slot.write_text("concurrent-lane")
            return _original(source, target, *args, **kwargs)

        monkeypatch.setattr(gate.os, name, publish)

    def sleep(seconds):
        assert next_slot.read_text() == "concurrent-lane"
        raise RuntimeError("publication inspected")

    monkeypatch.setattr(gate.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="publication inspected"):
        with gate.backup_heavy_gate():
            pytest.fail("held lock admitted")
    assert next_slot.read_text() == "concurrent-lane"


def test_m1_post_lock_bounce_releases_waiting_slot(admission, monkeypatch):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    lock, next_slot = path / "lock", path / ".m1-heavy.next"
    lock.mkdir()

    def pressure(*args):
        return "transient pressure" if clock[0] == 10 and lock.exists() else None

    def sleep(seconds):
        if clock[0] == 0:
            assert next_slot.read_text().startswith("brainlayer-backup ")
            lock.rmdir()
        else:
            assert not lock.exists()  # Failed post-lock probe released custody.
            assert not next_slot.exists()  # Pressure deferral must not reserve the next slot.
        clock[0] += seconds

    monkeypatch.setattr(gate, "_pressure_reason", pressure)
    monkeypatch.setattr(gate.time, "sleep", sleep)
    with gate.backup_heavy_gate(deadline=40):
        assert clock[0] == 20
        assert lock.is_dir()
        assert not next_slot.exists()


@pytest.mark.parametrize("phase", ["snapshot", "all"])
def test_m4_second_slot(dated_admission, monkeypatch, phase):
    path, clock, _, _ = dated_admission
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", phase)
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: None)
    first, second = path / ".m4-heavy.lock", path / ".m4-heavy-2.lock"
    first.mkdir()
    foreign = "pid=2147483647\ncmd=private\n"
    (first / "owner").write_text(foreign)
    key = "backup-snapshot" if phase == "snapshot" else "backup-daily"
    with gate.backup_heavy_gate(deadline=15, job_key=key):
        assert clock[0] == 0
        assert f"pid={os.getpid()} " in (second / "owner").read_text()
    assert not second.exists()
    assert (first / "owner").read_text() == foreign


@pytest.mark.parametrize("brand", ["Apple M3 Max", "Intel(R) Core(TM) i7"])
def test_unidentified_host_keeps_one_slot(dated_admission, monkeypatch, brand):
    path, _, _, _ = dated_admission
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH")
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_HOST")
    monkeypatch.setattr(gate, "_sysctl", lambda key: brand)
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: None)
    (path / ".m4-heavy.lock").mkdir()
    with pytest.raises(gate.BackupGateDeferred), gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"):
        pytest.fail("only a real M4 has a second slot")


@pytest.mark.parametrize("race", [False, True])
def test_m4_both_held(dated_admission, monkeypatch, race):
    path, clock, _, _ = dated_admission
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH")
    monkeypatch.setattr(gate, "_pressure_reason", lambda *args: None)
    first, second = path / ".m4-heavy.lock", path / ".m4-heavy-2.lock"
    first.mkdir()
    (first / "owner").write_text("pid=2147483647\ncmd=private\n")
    if race:
        acquire = gate._acquire_backup_lock

        def competing_lane(lock, job):
            if lock == second:
                second.mkdir()
            return acquire(lock, job)

        monkeypatch.setattr(gate, "_acquire_backup_lock", competing_lane)
    else:
        second.mkdir()
    with pytest.raises(gate.BackupGateDeferred, match="lock held by another lane") as exc:
        with gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"):
            pytest.fail("both slots are held")
    assert clock[0] == 15
    assert ".m4-heavy.lock: pid=2147483647 not running" in str(exc.value)
    assert ".m4-heavy-2.lock: holder unknown" in str(exc.value)
    assert "private" not in (path / "heavy.log").read_text()
    assert (first / "owner").is_file() and second.is_dir()


def test_m4_holder_requires_matching_birth_token(dated_admission, monkeypatch):
    from brainlayer import supervisor_guard

    path, *_ = dated_admission
    owner = path / "owner"
    owner.write_text(f"lane=brainlayer-backup job=backup-daily pid={os.getpid()} start=now\n")
    assert gate._holder_status(path) == "holder unknown"
    owner.write_text(f"pid={os.getpid()}\npid_start=v2:darwin:123.000004\ncmd=private\n")
    monkeypatch.setattr(supervisor_guard, "start_time", lambda pid: "123:4")
    assert gate._holder_status(path) == f"pid={os.getpid()} running"
    monkeypatch.setattr(supervisor_guard, "start_time", lambda pid: "123:5")
    assert "not running (pid reused)" in gate._holder_status(path)
    owner.unlink()
    owner.symlink_to(path / "missing")
    assert gate._holder_status(path) == "holder unknown"


@pytest.mark.parametrize("host", ["m1", "m4"])
def test_m1_default_and_m4_override_stay_single_slot(admission, monkeypatch, host):
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", host)
    if host == "m1":
        monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH")
    else:
        monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(path / ".m4-heavy.lock"))
    lock = path / f".{host}-heavy.lock"
    lock.mkdir()
    with pytest.raises(gate.BackupGateDeferred):
        with gate.backup_heavy_gate(deadline=15):
            pytest.fail("single slot is held")
    assert clock[0] == 15 and lock.is_dir()
