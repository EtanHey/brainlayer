"""Real gate custody at deterministic snapshot/upload and reservation boundaries."""

import asyncio
import datetime as dt
import errno
import os
import signal
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from brainlayer import backup_daily as backup
from brainlayer import backup_heavy_gate as gate
from brainlayer import maintenance_calendar as calendar
from tests.test_backup_heavy_gate import admission  # noqa: F401
from tests.test_maintenance_calendar_completion import runner  # noqa: F401


@pytest.mark.parametrize("ending", ["normal", "exception", signal.SIGTERM, signal.SIGINT])
def test_heavy_owner_is_published_and_removed_on_unwind(admission, ending):  # noqa: F811
    path, _ = admission
    lock = path / "lock"

    def exercise():
        with gate.backup_heavy_gate(job_key="backup-snapshot"):
            fields = dict(field.split("=", 1) for field in (lock / "owner").read_text().split())
            assert fields.keys() == {"lane", "job", "pid", "start"}
            assert fields["lane"] == "brainlayer-backup"
            assert fields["job"] == "backup-snapshot"
            assert fields["pid"] == str(os.getpid())
            assert dt.datetime.fromisoformat(fields["start"]).utcoffset() is not None
            assert list(lock.iterdir()) == [lock / "owner"]  # No incomplete publication file.
            if ending == "exception":
                raise RuntimeError("child failed")
            if isinstance(ending, signal.Signals):
                signal.raise_signal(ending)

    if ending == "exception":
        with pytest.raises(RuntimeError, match="child failed"):
            exercise()
    elif isinstance(ending, signal.Signals):
        with pytest.raises(SystemExit) as stopped:
            exercise()
        assert stopped.value.code == 128 + ending
    else:
        exercise()
    assert not lock.exists()


@pytest.mark.parametrize("probe", ["pressure", "disk"])
def test_m1_post_lock_resource_deferral_frees_next_before_retry(admission, monkeypatch, probe):  # noqa: F811
    path, clock = admission
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    lock, next_slot = path / "lock", path / ".m1-heavy.next"
    lock.mkdir()

    def resource(*args, **kwargs):
        return "resource unavailable" if clock[0] == 10 and lock.exists() else None

    def retry(seconds):
        if clock[0] == 0:
            assert next_slot.read_text().startswith("brainlayer-backup ")
            lock.rmdir()  # Foreign owner releases between admission attempts.
        else:
            assert not lock.exists()
            assert not next_slot.exists()  # Check while deferred, before the next sample.
            lock.mkdir()  # A cooperative competing lane can proceed immediately.
            lock.rmdir()
        clock[0] += seconds

    monkeypatch.setattr(gate, f"_{probe}_reason", resource)
    monkeypatch.setattr(gate.time, "sleep", retry)
    with gate.backup_heavy_gate(deadline=40):
        assert clock[0] == 20
        assert not next_slot.exists()


def test_backup_release_preserves_replacement_owner(admission):  # noqa: F811
    path, _ = admission
    lock = path / "lock"
    parked = path / "parked"
    with pytest.raises(RuntimeError, match="Backup lock directory changed"), gate.backup_heavy_gate():
        lock.rename(parked)
        lock.mkdir()
        (lock / "owner").write_text("foreign owner")
    assert (lock / "owner").read_text() == "foreign owner"
    assert "brainlayer-backup" in (parked / "owner").read_text()


@pytest.mark.parametrize("foreign", [False, True])
def test_descriptor_open_failure_does_not_strand_heavy_slot(admission, monkeypatch, foreign):  # noqa: F811
    path, _ = admission
    lock = path / "lock"
    real_open = os.open

    def exhausted(candidate, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY and Path(candidate).parent == path:
            if foreign:
                if lock.exists():
                    lock.rename(path / "displaced")
                lock.mkdir()
            raise OSError(errno.EMFILE, "synthetic descriptor exhaustion")
        return real_open(candidate, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", exhausted)
        with pytest.raises(OSError, match="descriptor exhaustion"), gate.backup_heavy_gate():
            pytest.fail("admitted without custody")
    if foreign:
        assert lock.is_dir() and not list(lock.iterdir())
        lock.rmdir()
    assert not lock.exists()
    with gate.backup_heavy_gate():
        assert (lock / "owner").is_file()


@pytest.mark.parametrize("policy_platform", ["darwin", "linux"])
def test_native_claim_does_not_replace_empty_foreign_lock(tmp_path, monkeypatch, policy_platform):
    lock = tmp_path / "lock"
    lock.mkdir()
    foreign = lock.stat()
    with monkeypatch.context() as patch, pytest.raises(FileExistsError):
        patch.setattr(gate.sys, "platform", policy_platform)
        gate._acquire_backup_lock(lock, "backup-snapshot")
    assert os.path.samestat(foreign, lock.stat())
    assert list(tmp_path.iterdir()) == [lock]
    lock.rmdir()
    with monkeypatch.context() as patch:
        patch.setattr(gate.sys, "platform", policy_platform)
        directory, owner = gate._acquire_backup_lock(lock, "backup-snapshot")
    assert os.path.samestat(os.fstat(directory), lock.stat())
    gate._release_backup_lock(lock, directory, owner)
    assert not lock.exists()


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("snapshot_code", [0, 1, 75])
def test_calendar_releases_heavy_custody_before_upload(
    admission,  # noqa: F811
    runner,  # noqa: F811
    monkeypatch,
    tmp_path,
    weekly,
    snapshot_code,
):
    path, _ = admission
    (tmp_path / "fixture.env").write_text("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS=600\n")
    heavy, upload = path / "lock", path / "upload-lock"
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", str(upload))
    monkeypatch.setattr(gate, "expected_phase_seconds", lambda: 1)
    phases, events = [], []
    now = dt.datetime(2026, 12, 1, 4, 45)
    plan = calendar.calendar_steps("/fixture/python", "/fixture/cli", tmp_path, now.date())
    selected = plan.select(None if weekly else dt.date(2026, 11, 29))
    steps = [step for step in selected if step.name in {"backup-snapshot", "backup-daily"}]

    def snapshot_finished():
        assert heavy.is_dir()
        events.append("snapshot-finished")

    def upload_started():
        # Injected phase callback forces the precise handover: upload has begun,
        # and snapshot's supervisor returned, before another lane takes custody.
        assert events == ["snapshot-finished"]
        assert not heavy.exists(), "snapshot still holds the fleet slot during upload"
        assert upload.is_dir()
        heavy.mkdir()
        try:
            events.append("competitor-took-slot-during-upload")
        finally:
            heavy.rmdir()

    def supervised_child(*args, **kwargs):
        phase = os.environ["BRAINLAYER_BACKUP_PHASE"]
        phases.append(phase)
        if phase in {"snapshot", "all"}:
            snapshot_finished()
            if snapshot_code:
                return snapshot_code
        if phase in {"upload", "all"}:
            upload_started()
        return 0

    @asynccontextmanager
    async def hold(_client, _guard, env, _step, _now):
        yield env

    async def execute(step, env, **kwargs):
        with monkeypatch.context() as child:
            for key, value in env.items():
                child.setenv(key, value)
            return backup.main()

    monkeypatch.setattr(calendar, "step_hold", hold)
    monkeypatch.setattr(calendar, "_execute_step", execute)
    monkeypatch.setattr(backup, "_supervise_backup_process", supervised_child)
    assert asyncio.run(calendar.run_calendar(steps, runner.directory, runner.logs, now_fn=lambda: now)) == int(
        snapshot_code == 1
    )
    assert phases == (["snapshot", "upload"] if snapshot_code == 0 else ["snapshot"])
    assert events == (
        ["snapshot-finished", "competitor-took-slot-during-upload"] if snapshot_code == 0 else ["snapshot-finished"]
    )
    assert not heavy.exists()
    assert not upload.exists()


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("start_available", [False, True])
def test_daytime_calendar_runs_snapshot_then_upload(runner, monkeypatch, tmp_path, weekly, start_available):  # noqa: F811
    (tmp_path / "fixture.env").write_text("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS=600\n")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(runner.alerts))

    # The plan's lib-dir schedule must win over the package's schedule.
    def calendar_start(lib_dir=None):
        if lib_dir == tmp_path:
            return dt.time(14) if start_available else None
        return dt.time(3, 15)

    monkeypatch.setattr(calendar, "_configured_calendar_start", calendar_start)
    now = dt.datetime(2026, 12, 2, 14)
    plan = calendar.calendar_steps("/unused/python", "/unused/cli", tmp_path, now.date())
    runner.directory.mkdir(mode=0o700)
    calendar._atomic_write(
        runner.directory / "state.json",
        dict(deferrals={}, last_weekly="2026-11-22" if weekly else "2026-11-29"),
    )
    phases = []

    async def execute(step, env, **kwargs):
        if step.name in {"backup-snapshot", "backup-daily"}:
            phases.append((step.name, env["BRAINLAYER_BACKUP_PHASE"]))
        return 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    assert asyncio.run(calendar.run_calendar(plan, runner.directory, runner.logs, now_fn=lambda: now)) == 0
    finished = {row["step"]: row for row in runner.rows() if row["event"] == "finished"}
    if start_available:
        assert phases == [("backup-snapshot", "snapshot"), ("backup-daily", "upload")]
        assert finished["backup-snapshot"]["status"] == finished["backup-daily"]["status"] == "ok"
        assert not any(row.get("reason") == "snapshot-incomplete" for row in runner.rows())
    else:
        assert phases == []
        assert finished["backup-snapshot"]["status"] == "deferred"
        assert finished["backup-daily"]["reason"] == "snapshot-incomplete"
