"""A job cut off by a restart is due again the same day; a live or unreadable owner still blocks it."""

import asyncio
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import backup_daily, job_schedule_api, job_schedules
from brainlayer import maintenance_calendar as calendar
from brainlayer.migration_runtime import LaunchdRuntime
from brainlayer.supervisor_guard import start_time
from tests import test_backup_schedule as legacy
from tests import test_job_schedules as schedules
from tests.test_consolidation_plan import DOMAIN

setup = legacy.setup
job_app_host = legacy.job_app_host
installed = legacy.installed

GONE = 2147483647
NOON = dt.datetime(2026, 12, 6, 12, tzinfo=dt.UTC)  # A Sunday, so every weekly row is due too.


def schedule_row(name, wall="10:00"):
    row = dict(enabled=True, time=wall, weekday=7 if name in job_schedules.WEEKLY else None)
    if name in job_schedules.HELD_STEPS:
        row["legacy_quiet_window"] = False
    return row | dict(source="setting", revision="one", effective_at="2026-11-01T00:00:00+00:00")


def running(due, pid=GONE, birth="earlier-process", **extra):
    return dict(due_at=due.isoformat(), state="running", reason=None, pid=pid, birth=birth) | extra


def is_due(name, entry, now=NOON):
    return name in job_schedules.due_jobs({name: schedule_row(name)}, {name: entry}, now)


@pytest.mark.parametrize("name", [name for name in job_schedules.JOBS if name != "index"])
def test_every_job_whose_owner_is_gone_is_due_again_the_same_day(name):
    due = NOON.replace(hour=10)
    assert is_due(name, running(due))
    assert is_due(name, dict(due_at=due.isoformat(), state="stopped", reason=None))
    assert not is_due(name, running(due, os.getpid(), start_time(os.getpid())))
    for finished in ("ok", "failed"):
        assert not is_due(name, dict(due_at=due.isoformat(), state=finished, reason=None))


def test_a_cut_index_waits_for_its_next_scheduled_time():
    """A second pass over a batch that was already committed counts its sightings again."""
    due = NOON.replace(hour=10)
    for entry in (running(due), dict(due_at=due.isoformat(), state="stopped", reason=None)):
        assert not is_due("index", entry)
        assert is_due("index", entry, NOON + dt.timedelta(days=1))
    shown = job_schedules.scheduled_row("index", schedule_row("index"), NOON, {"index": running(due)}, {})
    assert shown["execution_state"] == "interrupted"
    assert is_due("index", dict(due_at=due.isoformat(), state="deferred", reason=None))


@pytest.mark.parametrize("name", sorted(job_schedules.HELD_STEPS))
def test_interrupted_held_job_waits_for_its_quiet_window(name):
    row = schedule_row(name, "04:00") | {"legacy_quiet_window": True}
    due = NOON.replace(hour=4)
    entries = {name: running(due)}
    assert not job_schedules.due_jobs({name: row}, entries, NOON)
    assert job_schedules.due_jobs({name: row}, entries, NOON.replace(hour=4, minute=5)) == {name: due}


@pytest.mark.parametrize(
    ("owner", "retried"),
    [("reused-pid", True), ("other-user-pid", True), ("live", False), ("unreadable", False), ("no-birth", False)],
)
def test_only_a_provably_gone_owner_is_retried(monkeypatch, owner, retried):
    due = NOON.replace(hour=10)
    pid, birth = os.getpid(), start_time(os.getpid())
    if owner == "reused-pid":
        birth = "earlier-process"
    elif owner == "other-user-pid":
        if os.getuid() == 0:
            pytest.skip("Every process is readable as root")
        pid, birth = 1, "earlier-process"  # A restart often hands a low pid to a root daemon.
    elif owner == "no-birth":
        birth = None
    elif owner == "unreadable":
        monkeypatch.setattr("brainlayer.supervisor_guard.start_time", lambda _pid: None)
    entry = running(due, pid, birth)
    assert is_due("decay", entry) is retried
    row = schedule_row("decay")
    state = job_schedules.scheduled_row("decay", row, NOON, {"decay": entry}, {})["execution_state"]
    assert state == ("interrupted" if retried else "running")


def test_a_job_that_keeps_dying_stops_after_the_recovery_attempt_limit(tmp_path):
    due, entries, starts = NOON.replace(hour=10), {}, 0
    while is_due("decay", entries.get("decay", dict(due_at="2026-12-01T10:00:00+00:00", state="ok"))):
        # A deferral between two cuts must not hand out fresh attempts.
        job_schedules.mark(tmp_path, entries, "decay", due, "deferred", "supervisor-status-unavailable")
        job_schedules.mark(tmp_path, entries, "decay", due, "running")
        entries["decay"].update(pid=GONE)
        starts += 1
        assert starts < 10
    assert starts == 1 + job_schedules.RECOVERY_ATTEMPTS == 3
    assert job_schedules.ledger(tmp_path)["decay"]["interruptions"] == job_schedules.RECOVERY_ATTEMPTS
    row = schedule_row("decay")
    assert job_schedules.scheduled_row("decay", row, NOON, entries, {})["execution_state"] == "interrupted"
    following = NOON + dt.timedelta(weeks=1)
    assert is_due("decay", entries["decay"], following)
    job_schedules.mark(tmp_path, entries, "decay", following.replace(hour=10), "running")
    assert "interruptions" not in entries["decay"]


@pytest.mark.parametrize("count", [None, "1", -1, True, 1.0])
def test_a_damaged_attempt_count_blocks_instead_of_resetting(count):
    assert not is_due("decay", running(NOON.replace(hour=10), interruptions=count))


def test_own_claim_is_not_counted_as_an_interruption(tmp_path):
    due, entries = NOON.replace(hour=10), {}
    for status in ("running", "running", "ok"):  # The database job claims for its snapshot, then its upload.
        job_schedules.mark(tmp_path, entries, "backup-daily", due, status)
        assert "interruptions" not in entries["backup-daily"]


@pytest.fixture
def lane(installed, monkeypatch):
    """A made-up home with one due job, a recording child and no real supervisor."""
    home, runner = installed
    log = home / "backup.jsonl"
    for name, value in {
        "HOME": home,
        "BRAINLAYER_DB": home / "fixture.db",
        "BRAINLAYER_ENV_FILE": home / "test.env",
        "BRAINLAYER_JOB_ALERT_PATH": home / "alerts.json",
        "BRAINLAYER_MACHINE_ID": "test-machine",
        "BRAINLAYER_BACKUP_LOG_PATH": log,
        "BRAINLAYER_BACKUP_LOG_PROVENANCE": "real",
        "BRAINLAYER_BACKUP_STAGING_DIR": home,
        "BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS": "120",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: fixture_client(home))
    runtime = LaunchdRuntime(DOMAIN, runner)
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    rows = schedules.indexed(job_schedule_api.list_jobs(home, runtime))
    now = dt.datetime.now().astimezone().replace(hour=14, minute=5, second=0, microsecond=0) + dt.timedelta(days=1)
    lib = home / "fake-lib"
    lib.mkdir()
    child = lib / "brainlayer-env-run.sh"
    child.write_text(
        "#!/bin/sh\n"
        'job="$BRAINLAYER_LAUNCHD_SERVICE"\n'
        'if [ "$job" = backup-daily ]; then job="$BRAINLAYER_BACKUP_PHASE"; fi\n'
        # Use up the marker before reporting the start: the test kills as soon as it sees the start.
        'hang=; if [ -f "$HOME/hang-$job" ]; then rm "$HOME/hang-$job"; hang=1; fi\n'
        'echo "$job" >> "$HOME/started"\n'
        'if [ -n "$hang" ]; then exec sleep 60; fi\n'
        'if [ -f "$HOME/busy-$job" ]; then exit 75; fi\n'
        'if [ -f "$HOME/room-$job" ]; then echo SNAPSHOT_ROOM_DEFERRED; exit 75; fi\n'
        'if [ -f "$HOME/refuse-$job" ]; then exit 1; fi\n'
    )
    child.chmod(0o755)

    def enable(name):
        with monkeypatch.context() as clock:
            clock.setattr(job_schedule_api, "local_now", lambda: now.replace(hour=0, minute=0))
            saved = schedules.change(home, runtime, name, rows[name], time="14:00", on=True)
        assert saved["status"] == "ok"

    directory = job_schedules.directory_for(home)
    plan = calendar.calendar_steps(sys.executable, "inert", lib, now.date())
    value = SimpleNamespace(home=home, now=now, directory=directory, lib=lib, plan=plan, enable=enable, log=log)
    value.started = lambda: (home / "started").read_text().split() if (home / "started").exists() else []
    value.ledger = lambda: job_schedules.ledger(directory)
    value.events = lambda: [json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()]
    value.tick = lambda now=now, **options: asyncio.run(
        calendar.run_calendar(plan, directory, home / "logs", per_job=True, now_fn=lambda: now, **options)
    )
    return value


def fixture_client(home):
    return SimpleNamespace(path=Path(home) / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set())


RUNNER = """
    import asyncio, datetime as dt, os, signal, sys, time
    from pathlib import Path
    from types import SimpleNamespace
    from brainlayer import job_schedules
    from brainlayer import maintenance_calendar as calendar

    home, now, die_before = Path(sys.argv[1]), dt.datetime.fromisoformat(sys.argv[2]), sys.argv[3]
    calendar.maintenance_control.control_client = lambda: SimpleNamespace(
        path=home / "socket", request=lambda: {}, _disabled=lambda *a, **k: set()
    )
    mark = job_schedules.mark

    def dying(directory, entries, name, due, status, *args, **kwargs):
        if status == die_before:
            os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(60)  # The kill can land a moment later: never reach the write.
        return mark(directory, entries, name, due, status, *args, **kwargs)

    job_schedules.mark = dying
    plan = calendar.calendar_steps(sys.executable, "inert", home / "fake-lib", now.date())
    sys.exit(
        asyncio.run(
            calendar.run_calendar(
                plan, job_schedules.directory_for(home), home / "logs",
                per_job=True, now_fn=lambda: now, install_signals=True,
            )
        )
    )
"""


def cut(lane, *, hang=None, sig=None, die_before="never"):
    """Run a real dispatcher process and end it the way a restart does."""
    seen = len(lane.started())
    if hang:
        (lane.home / f"hang-{hang}").touch()
    runner = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(RUNNER), str(lane.home), lane.now.isoformat(), die_before]
    )
    try:
        if hang:
            deadline = time.monotonic() + 30
            while hang not in lane.started()[seen:]:
                assert runner.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            runner.send_signal(sig)
        code = runner.wait(30)
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()
    # The guard reaps the child and only then lets go of the calendar lock.
    deadline = time.monotonic() + 40
    while not calendar._probe_calendar_custody(lane.directory):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return code


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_job_cut_off_by_a_restart_runs_again_the_same_day(lane, sig):
    lane.enable("jsonl-backup")
    cut(lane, hang="jsonl-backup", sig=sig)
    assert lane.ledger()["jsonl-backup"]["state"] == ("running" if sig == signal.SIGKILL else "stopped")
    assert lane.tick() == 0
    assert lane.started() == ["jsonl-backup"] * 2
    assert lane.ledger()["jsonl-backup"]["state"] == "ok"
    assert lane.tick() == 0
    assert lane.started() == ["jsonl-backup"] * 2


def test_stop_during_the_snapshot_leaves_a_claim_that_is_retried(lane):
    """The 24 Dec shape: the runner exits in order, yet nothing replaces the snapshot's claim."""
    lane.enable("backup-daily")
    assert cut(lane, hang="snapshot", sig=signal.SIGTERM) == 1
    rows = [row for row in lane.events() if row["event"] in {"finished", "summary"}]
    assert [(row["event"], row.get("status")) for row in rows] == [
        ("finished", "stopped"),
        ("finished", "skipped"),
        ("summary", None),
    ]
    assert lane.ledger()["backup-daily"]["state"] == "running"
    lane.tick()
    assert lane.started() == ["snapshot", "snapshot", "upload"]


def test_stop_during_the_upload_leaves_the_rest_to_the_hourly_upload(lane):
    lane.enable("backup-daily")
    assert cut(lane, hang="upload", sig=signal.SIGTERM) == 1
    entry = lane.ledger()["backup-daily"]
    assert entry["state"] == "stopped" and entry["upload_pending"] is True
    assert lane.tick() == 0
    assert lane.started() == ["snapshot", "upload"]


def test_restart_between_step_end_and_ledger_write_is_retried(lane):
    lane.enable("jsonl-backup")
    assert cut(lane, die_before="ok") == -signal.SIGKILL
    assert [row["status"] for row in lane.events() if row["event"] == "finished"] == ["ok"]
    assert lane.ledger()["jsonl-backup"]["state"] == "running"
    assert lane.tick() == 0
    assert lane.started() == ["jsonl-backup"] * 2
    assert lane.ledger()["jsonl-backup"]["state"] == "ok"


def test_two_dispatchers_at_once_start_one_run(lane, monkeypatch):
    lane.enable("jsonl-backup")
    due = lane.now.replace(minute=0)
    lane.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    (lane.directory / "job-occurrences.json").write_text(json.dumps({"jsonl-backup": running(due)}))
    (lane.directory / "job-occurrences.json").chmod(0o600)
    both_saw_it_due, admit, local = threading.Barrier(2, timeout=20), calendar._admit_calendar, threading.local()

    async def together(*args, **kwargs):
        # Both have read the ledger and found the job due; neither has the lock yet.
        assert not getattr(local, "met", False)
        local.met = True
        await asyncio.to_thread(both_saw_it_due.wait)
        return await admit(*args, **kwargs)

    monkeypatch.setattr(calendar, "_admit_calendar", together)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(lane.tick())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert codes == [0, 0]
    assert lane.started() == ["jsonl-backup"]
    assert lane.ledger()["jsonl-backup"]["state"] == "ok"


def finished_receipt(lane, *, minutes=2, **extra):
    archive = lane.home / f"{lane.now.date()}.db.zst"
    archive.write_bytes(b"verified archive")
    created = (lane.now.replace(minute=0) + dt.timedelta(minutes=minutes)).isoformat()
    row = dict(
        db=str(lane.home / "fixture.db"),
        snapshot=str(archive),
        snapshot_created_at=created,
        attempted_at=created,
        machine_id="test-machine",
        drive_folder="/".join(backup_daily.default_drive_folder_parts("test-machine")),
        backup_log_provenance="real",
        local_verified=True,
        local_integrity="ok",
        local_integrity_pragma="integrity_check",
        local_artifact=backup_daily._upload_identity(archive),
        uploaded=False,
        verified=False,
    )
    lane.log.write_text(json.dumps(row | extra) + "\n")
    return archive


@pytest.mark.parametrize("dated", [False, True], ids=["m1", "m4"])
@pytest.mark.parametrize("hours", [0, 8])
def test_cut_after_the_snapshot_continues_with_the_upload(lane, dated, hours):
    """Also after a long outage: the backup's own reuse check stops at six hours."""
    lane.enable("backup-daily")
    cut(lane, hang="upload", sig=signal.SIGKILL)
    assert lane.started() == ["snapshot", "upload"]
    finished_receipt(lane)
    lane.tick(now=lane.now + dt.timedelta(hours=hours), snapshot_schedule=dated)
    assert lane.started() == ["snapshot", "upload", "upload"]
    assert [row["event"] for row in lane.events()].count("snapshot-reused") == 1
    # No Drive proof was written, so the hourly upload recovery owns the rest.
    assert lane.ledger()["backup-daily"]["upload_pending"]


def test_cut_after_the_drive_copy_was_verified_takes_no_new_snapshot(lane):
    lane.enable("backup-daily")
    cut(lane, hang="upload", sig=signal.SIGKILL)
    finished_receipt(lane, uploaded=True, verified=True, local_removed=True).unlink()
    assert lane.tick() == 0
    assert "snapshot" not in lane.started()[2:]
    assert lane.ledger()["backup-daily"]["state"] == "ok"


@pytest.mark.parametrize("proof", ["missing", "truncated", "same-size", "before-the-slot", "revoked", "unreadable"])
def test_unproven_snapshot_is_taken_again(lane, proof):
    lane.enable("backup-daily")
    cut(lane, hang="upload", sig=signal.SIGKILL)
    archive = finished_receipt(
        lane,
        minutes=-60 if proof == "before-the-slot" else 2,
        **({"verification_error": "fixture"} if proof == "revoked" else {}),
    )
    if proof == "missing":
        archive.unlink()
    elif proof == "truncated":
        archive.write_bytes(b"verified")
    elif proof == "same-size":
        archive.write_bytes(b"damaged!!archive")
    elif proof == "unreadable":
        lane.log.write_text('{"snapshot": \n')
    if proof == "unreadable":
        # Drive proof cannot be read either, so the run still ends in an error, as before.
        with pytest.raises(backup_daily.BackupReceiptUnreadableError):
            lane.tick()
    else:
        lane.tick()
    assert lane.started()[2:] == ["snapshot", "upload"]


@pytest.mark.parametrize("place", ["drive_folder", "machine_id"])
@pytest.mark.parametrize("uploaded", [False, True], ids=["local-only", "uploaded-and-removed"])
def test_a_snapshot_for_another_place_is_not_reused(lane, place, uploaded):
    lane.enable("backup-daily")
    cut(lane, hang="upload", sig=signal.SIGKILL)
    done = dict(uploaded=True, verified=True, local_removed=True) if uploaded else {}
    archive = finished_receipt(lane, **{place: "earlier"}, **done)
    if uploaded:
        archive.unlink()
    receipts = lane.log.read_bytes()
    lane.tick()
    assert lane.started()[2:] == ["snapshot", "upload"]
    assert lane.log.read_bytes() == receipts
    if not uploaded:
        assert lane.ledger()["backup-daily"]["state"] == "deferred"


def test_a_damaged_archive_is_no_backup_and_stays_where_it_is(lane):
    lane.enable("backup-daily")
    cut(lane, hang="upload", sig=signal.SIGKILL)
    archive = finished_receipt(lane)
    archive.write_bytes(b"damaged!!archive")  # Same size, other bytes.
    # The real child refuses here: test_damaged_same_day_archive_stays_and_blocks_a_second_snapshot.
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    assert lane.started()[2:] == ["snapshot"]
    entry = lane.ledger()["backup-daily"]
    assert (entry["state"], entry["reason"]) == ("deferred", "snapshot-incomplete")
    assert list(lane.home.glob("*.db.zst*")) == [archive] and archive.read_bytes() == b"damaged!!archive"


def test_a_new_drive_folder_starts_no_extra_snapshot_recovery(lane, monkeypatch):
    """The five-minute recovery on the primary host keeps its own rule: this day has its snapshot."""
    lane.enable("backup-daily")
    archive = finished_receipt(lane)
    monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_FOLDER", "another-place")
    for minutes in (0, 5, 10):
        assert lane.tick(now=lane.now + dt.timedelta(minutes=minutes), snapshot_recovery=True) == 0
    assert lane.started() == []
    archive.unlink()  # The same recovery does run when the snapshot is gone.
    lane.tick(now=lane.now + dt.timedelta(minutes=15), snapshot_recovery=True)
    assert lane.started() == ["snapshot"]


def test_room_refusal_minute_wakes(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    room = lane.home / "room-snapshot"
    room.touch()
    for minute in range(10):
        lane.tick(lane.now + dt.timedelta(minutes=minute))
    assert len(lane.started()) == 1
    for minute, starts in [(14, 1), (15, 2), (74, 2), (75, 3), (134, 3)]:
        lane.tick(lane.now + dt.timedelta(minutes=minute))
        assert lane.started() == ["snapshot"] * starts
        assert lane.ledger()[name]["snapshot_room_refusals"] == starts
        assert "snapshot_attempts" not in lane.ledger()[name]
    room.unlink()
    finished_receipt(lane, minutes=140, uploaded=True, verified=True)
    lane.tick(lane.now + dt.timedelta(minutes=135))
    assert lane.started() == ["snapshot"] * 4 + ["upload"]
    entry = lane.ledger()[name]
    assert entry["state"] == "ok" and entry["snapshot_attempts"] == 1


def test_room_wait_survives_failure_and_ignores_old_marker(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    room = lane.home / "room-snapshot"
    room.touch()
    lane.tick()
    rows, entries, jobs = job_schedules.dispatch_inputs(lane.home, lane.directory, lane.now)
    assert name not in jobs
    due = job_schedules.due_jobs(rows, entries, lane.now)
    shown = job_schedules.scheduled_row(name, rows[name], lane.now, entries, due)
    assert shown["execution_state"] == "delayed"
    room.unlink()
    (lane.home / "busy-snapshot").touch()
    lane.tick(lane.now + dt.timedelta(minutes=15))
    assert "retry_at" not in lane.ledger()[name]
    (lane.home / "busy-snapshot").unlink()
    (lane.home / "refuse-snapshot").touch()
    lane.tick(lane.now + dt.timedelta(minutes=16))
    room.touch()
    lane.tick(lane.now + dt.timedelta(minutes=31))
    entry = lane.ledger()[name]
    assert entry["snapshot_room_refusals"] == 2 and entry["snapshot_attempts"] == 1
    assert entry["retry_at"] == (lane.now + dt.timedelta(minutes=91)).isoformat()


def test_room_wait_stops_at_last_start(lane, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "room-snapshot").touch()
    for minute in (10, 17, 18, 19, 59):
        lane.tick(lane.now.replace(hour=23, minute=minute))
    assert lane.started() == ["snapshot"] * 2
    assert lane.ledger()[name]["state"] == "failed"


@pytest.mark.parametrize("count", [None, -1, 0, "1", True, 1.0])
def test_damaged_room_count_waits_an_hour(count):
    _, retry = job_schedules.snapshot_room_retry(NOON, NOON, {"snapshot_room_refusals": count})
    assert retry == NOON + dt.timedelta(hours=1)


def test_failed_snapshot_minute_wakes_over_a_day(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    due = lane.now.replace(minute=0)
    starts = []
    for minute in range(24 * 60):
        now = due.replace(hour=0) + dt.timedelta(minutes=minute)
        # Reload the installed schedule and durable occurrence on every wake.
        rows, entries, jobs = job_schedules.dispatch_inputs(lane.home, lane.directory, now)
        if name in jobs:
            # Bound the cost on a regression. After five starts, count remaining admissions only.
            if len(starts) < 5:
                lane.tick(now)
            starts.append(now.strftime("%H:%M"))
        if now == due + dt.timedelta(minutes=1):
            shown = job_schedules.scheduled_row(
                name, rows[name], now, entries, job_schedules.due_jobs(rows, entries, now)
            )
            assert shown["execution_state"] == "delayed"
    assert len(starts) == 3
    assert starts == ["14:00", "14:15", "15:15"]
    assert lane.started() == ["snapshot"] * 3
    shown = job_schedules.scheduled_row(name, rows[name], now, entries, jobs)
    assert shown["execution_state"] == "failed"
    assert shown["next_run"] == (due + dt.timedelta(days=1)).isoformat()
    lane.tick(due + dt.timedelta(days=1))
    assert lane.started() == ["snapshot"] * 4
    assert lane.ledger()[name]["snapshot_attempts"] == 1


def test_second_snapshot_succeeds_after_wait(lane):
    lane.enable(job_schedules.DATABASE)
    refusal = lane.home / "refuse-snapshot"
    refusal.touch()
    lane.tick()
    refusal.unlink()
    lane.tick(lane.now + dt.timedelta(minutes=14))
    assert lane.started() == ["snapshot"]
    finished_receipt(lane, minutes=20, uploaded=True, verified=True)
    lane.tick(lane.now + dt.timedelta(minutes=15))
    lane.tick(lane.now + dt.timedelta(minutes=75))
    assert lane.started() == ["snapshot", "snapshot", "upload"]
    assert lane.ledger()[job_schedules.DATABASE]["state"] == "ok"


@pytest.mark.parametrize("count", [None, "1", -1, 0, True, 1.0, 3])
def test_invalid_or_exhausted_snapshot_count_blocks_retry(count):
    entry = dict(due_at=NOON.replace(hour=10).isoformat(), state="deferred", snapshot_attempts=count)
    assert not is_due(job_schedules.DATABASE, entry)


@pytest.mark.parametrize("recovery_first", [False, True])
def test_dated_room_wait_survives_recovery_wakes(lane, recovery_first):
    lane.enable(job_schedules.DATABASE)
    room = lane.home / "room-snapshot"
    room.touch()
    lane.tick(snapshot_schedule=not recovery_first, snapshot_recovery=recovery_first)
    lane.tick(lane.now + dt.timedelta(minutes=1), snapshot_schedule=True)
    for minute, starts in [(5, 1), (10, 1), (15, 2), (20, 2), (70, 2), (75, 3)]:
        lane.tick(lane.now + dt.timedelta(minutes=minute), snapshot_recovery=True)
        assert lane.started() == ["snapshot"] * starts
    lane.tick(lane.now.replace(hour=23, minute=20), snapshot_recovery=True)
    assert lane.started() == ["snapshot"] * 3
    lane.tick(lane.now + dt.timedelta(days=1), snapshot_recovery=True)
    assert lane.started() == ["snapshot"] * 4
    from brainlayer import backup_occurrence, job_alerts

    assert lane.now.date().isoformat() in job_alerts.active_alerts()[backup_occurrence.ALERT]


def test_dated_snapshot_failure_stays_with_dedicated_recovery(lane):
    lane.enable(job_schedules.DATABASE)
    (lane.home / "refuse-snapshot").touch()
    for minute in (0, 1, 15, 75):
        lane.tick(lane.now + dt.timedelta(minutes=minute), snapshot_schedule=True)
    assert lane.started() == ["snapshot"]
    entry = lane.ledger()[job_schedules.DATABASE]
    assert entry["snapshot_pending"] and "snapshot_attempts" not in entry and "retry_at" not in entry


@pytest.mark.parametrize("prior", [0, 1, 2])
def test_snapshot_room_lost_after_admission(lane, monkeypatch, prior, capsys):
    from brainlayer import backup_heavy_gate as gate
    from brainlayer import disk_space, job_alerts

    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    for minute in (0, 15)[:prior]:
        lane.tick(lane.now + dt.timedelta(minutes=minute))
    now = lane.now + dt.timedelta(minutes=(0, 15, 75)[prior])
    source = lane.home / "fixture.db"
    source.write_bytes(b"fixture")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setenv(backup_daily.BACKUP_SUPERVISED_CHILD_ENV, "1")
    monkeypatch.setattr(backup_daily, "_database_logical_size_bytes", lambda _: 1024)
    monkeypatch.setattr(backup_daily.backup_clone, "supported", lambda *_: False)
    monkeypatch.setattr(backup_daily, "_brainbar_writer_started_at", lambda _: None)
    monkeypatch.setattr(backup_daily, "_probe_raw_reclamation", lambda _: (False, "fixture"))
    free = 100 * 1024**3
    monkeypatch.setattr(
        disk_space, "measure_disk_space", lambda *a, **kw: disk_space.DiskSpace(free, free, 0, "statfs", "")
    )
    assert gate._disk_reason("m1") is None
    free = 1
    code = backup_daily._run_backup_process(100)
    assert code == 75
    assert "SNAPSHOT_ROOM_DEFERRED" in capsys.readouterr().out.splitlines()
    alert = job_alerts.active_alerts()["backup-snapshot"]
    assert "raw_after=1" in alert and "required=" in alert
    child = lane.lib / "brainlayer-env-run.sh"
    original = child.read_text()
    child.write_text(original.replace("exit 1", f"echo SNAPSHOT_ROOM_DEFERRED; exit {code}"))
    lane.tick(now)
    assert lane.started() == ["snapshot"] * (prior + 1)
    entry = lane.ledger()[name]
    assert entry["state"] == "deferred" and entry.get("snapshot_attempts", 0) == prior
    child.write_text(original)
    lane.tick(now + dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot"] * (prior + 1)
    lane.tick(now + dt.timedelta(minutes=15))
    assert lane.ledger()[name]["snapshot_attempts"] == prior + 1


def test_crash_before_recording_room_refusal_keeps_last_claim(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    lane.tick(lane.now + dt.timedelta(minutes=15))
    lane.now += dt.timedelta(minutes=75)
    (lane.home / "busy-snapshot").touch()
    assert cut(lane, die_before="deferred") == -signal.SIGKILL
    assert lane.ledger()[name]["state"] == "running"
    assert lane.ledger()[name]["snapshot_attempts"] == 3
    lane.tick(lane.now + dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot"] * 3


def test_busy_child_returns_only_its_own_attempt(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    busy = lane.home / "busy-snapshot"
    busy.touch()
    lane.tick(lane.now + dt.timedelta(minutes=15))
    assert lane.ledger()[name]["snapshot_attempts"] == 1
    busy.unlink()
    lane.tick(lane.now + dt.timedelta(minutes=16))
    assert lane.started() == ["snapshot"] * 3
    assert lane.ledger()[name]["retry_at"] == (lane.now + dt.timedelta(minutes=76)).isoformat()


def test_restart_cannot_give_back_the_last_snapshot_start(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    lane.tick(lane.now + dt.timedelta(minutes=15))
    lane.now += dt.timedelta(minutes=75)
    cut(lane, hang="snapshot", sig=signal.SIGKILL)
    lane.tick(lane.now + dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot"] * 3
    assert lane.ledger()[name]["snapshot_attempts"] == 3


@pytest.mark.parametrize("failures", [(5,), (-10, 5)])
def test_late_failure_gets_one_last_same_day_backup(lane, failures, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    child = lane.lib / "brainlayer-env-run.sh"
    child.write_text(
        child.read_text().replace(
            'echo "$job"',
            """if [ "$job" = snapshot ]; then
    [ "$BRAINLAYER_BACKUP_TIMEOUT_SECONDS" -ge 2400 ] || exit 75
fi
echo "$job" """,
        )
    )
    name = job_schedules.DATABASE
    lane.enable(name)
    refusal = lane.home / "refuse-snapshot"
    refusal.touch()
    evening = lane.now.replace(hour=23, minute=0)
    for minute in failures:
        lane.tick(evening + dt.timedelta(minutes=minute))
    refusal.unlink()
    lane.tick(evening.replace(minute=17))
    assert lane.started() == ["snapshot"] * len(failures)
    finished_receipt(lane, minutes=9 * 60 + 18, uploaded=True, verified=True)
    lane.tick(evening.replace(minute=18))
    assert lane.started() == ["snapshot"] * (len(failures) + 1) + ["upload"]
    entry = lane.ledger()[name]
    assert entry["state"] == "ok"
    assert entry["due_at"] == lane.now.replace(minute=0).isoformat()


@pytest.mark.parametrize("minute", [19, 45, 59])
def test_missed_retry_preserves_failure_and_waits_for_next_schedule(lane, minute, monkeypatch):
    from brainlayer import job_alerts

    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    lane.tick(lane.now.replace(hour=22, minute=50))
    failure = "Database backup failed; check the backup log"
    job_alerts.report("backup-snapshot", failure, replace_reason=True)
    late = lane.now.replace(hour=23, minute=minute)
    lane.tick(late)
    lane.tick(late.replace(minute=59))
    assert lane.started() == ["snapshot"]
    assert job_alerts.active_alerts()["backup-snapshot"] == failure
    entry = lane.ledger()[name]
    assert entry["state"] == "failed" and "retry_at" not in entry
    assert "next scheduled backup" in entry["reason"]
    assert name not in job_schedules.dispatch_inputs(lane.home, lane.directory, late.replace(minute=59))[2]


def test_retry_tracks_configured_snapshot_work(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_EXPECTED_SNAPSHOT_SECONDS", "3000")
    due = NOON.replace(hour=14)
    failed = due.replace(hour=23, minute=1)
    assert job_schedules._snapshot_retry_at(due, failed, 1) == failed.replace(minute=7, second=29)


@pytest.mark.parametrize("day", [dt.date(2026, 10, 25), dt.date(2027, 3, 26)])
@pytest.mark.parametrize(
    "hour,minute,retry",
    [(22, 50, (23, 5, 0)), (23, 5, (23, 17, 29)), (23, 18, (23, 18, 0)), (23, 19, None), (23, 45, None)],
)
def test_retry_on_clock_change_day_uses_local_midnight(tmp_path, day, hour, minute, retry):
    from zoneinfo import ZoneInfo

    due = dt.datetime.combine(day, dt.time(), ZoneInfo("Asia/Jerusalem"))
    name, entries = job_schedules.DATABASE, {}
    job_schedules.mark(tmp_path, entries, name, due, "running", claim_snapshot=True)
    failed = due.replace(hour=hour, minute=minute)
    assert failed.utcoffset() != due.utcoffset()
    job_schedules.mark(tmp_path, entries, name, due, "deferred", snapshot_failed_at=failed)
    if retry:
        assert entries[name]["retry_at"] == failed.replace(hour=retry[0], minute=retry[1], second=retry[2]).isoformat()
    else:
        assert entries[name]["state"] == "failed" and "retry_at" not in entries[name]
        assert "next scheduled backup" in entries[name]["reason"]


@pytest.mark.parametrize("intact", [True, False])
def test_killed_upload_after_third_snapshot_resumes_without_a_fourth(lane, intact):
    name = job_schedules.DATABASE
    lane.enable(name)
    refusal = lane.home / "refuse-snapshot"
    refusal.touch()
    lane.tick()
    lane.tick(lane.now + dt.timedelta(minutes=15))
    refusal.unlink()
    lane.now += dt.timedelta(minutes=75)
    cut(lane, hang="upload", sig=signal.SIGKILL)
    archive = finished_receipt(lane, minutes=20)
    if not intact:
        archive.write_bytes(b"damaged")
    lane.tick(lane.now + dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot"] * 3 + ["upload"] * (2 if intact else 1)
    assert lane.ledger()[name]["snapshot_attempts"] == 3


def test_far_future_snapshot_delay_does_not_block_or_reset_limit(lane):
    name = job_schedules.DATABASE
    lane.enable(name)
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    for minute in (1, 2, 3):
        entries = lane.ledger()
        entries[name]["retry_at"] = lane.now.replace(year=2999).isoformat()
        (lane.directory / "job-occurrences.json").write_text(json.dumps(entries))
        lane.tick(lane.now + dt.timedelta(minutes=minute))
    assert lane.started() == ["snapshot"] * 3


def test_waiting_snapshot_releases_reservation_for_transcripts(lane):
    lane.enable(job_schedules.DATABASE)
    (lane.home / "refuse-snapshot").touch()
    lane.tick()
    lane.enable("jsonl-backup")
    lane.tick(lane.now + dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot", "jsonl-backup"]


def test_dispatch_passes_local_due_to_nonprimary_snapshot(lane, monkeypatch):
    from brainlayer import backup_priority

    monkeypatch.delenv(calendar.OCCURRENCE_ENV, raising=False)
    lane.enable(job_schedules.DATABASE)
    child = lane.lib / "brainlayer-env-run.sh"
    child.write_text(
        '#!/bin/sh\necho "$BRAINLAYER_BACKUP_PHASE:$BRAINLAYER_SCHEDULED_BACKUP_DUE:$BRAINLAYER_SNAPSHOT_RECOVERY" >> "$HOME/started"\n'
    )
    lane.tick()
    due = lane.now.replace(minute=0, tzinfo=None)
    assert backup_priority.schedule(lane.home)[0] == due.time()
    assert lane.started() == [f"snapshot:{due.isoformat()}:0", "upload::"]


def test_snapshot_retry_between_dispatch_wakes(lane, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    lane.enable(job_schedules.DATABASE)
    refusal = lane.home / "refuse-snapshot"
    refusal.touch()
    evening = lane.now.replace(hour=23, minute=5, second=50)
    lane.tick(evening)
    refusal.unlink()
    finished_receipt(lane, minutes=9 * 60 + 17, uploaded=True, verified=True)
    lane.tick(evening.replace(minute=17))
    lane.tick(evening.replace(minute=18))
    assert lane.started() == ["snapshot", "snapshot", "upload"]
    assert lane.ledger()[job_schedules.DATABASE]["state"] == "ok"


def test_snapshot_retry_without_another_wake(lane, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    lane.enable(job_schedules.DATABASE)
    child = lane.lib / "brainlayer-env-run.sh"
    child.write_text(child.read_text() + 'if [ "$(wc -l < "$HOME/started")" -eq 1 ]; then exit 1; fi\n')
    finished_receipt(lane, minutes=9 * 60 + 18, uploaded=True, verified=True)
    assert lane.tick(lane.now.replace(hour=23, minute=18, second=10)) == 0
    assert lane.started() == ["snapshot", "snapshot", "upload"]
    entry = lane.ledger()[job_schedules.DATABASE]
    assert entry["state"] == "ok" and entry["snapshot_attempts"] == 2


def test_immediate_retries_still_spend_their_claims(lane):
    lane.enable(job_schedules.DATABASE)
    (lane.home / "refuse-snapshot").touch()
    now = lane.now.replace(hour=23, minute=18, second=10)
    lane.tick(now)
    assert lane.started() == ["snapshot"] * 3
    assert lane.ledger()[job_schedules.DATABASE]["state"] == "failed"
    lane.tick(now - dt.timedelta(minutes=1))
    assert lane.started() == ["snapshot"] * 3


def test_older_ledger_does_not_miss_the_last_wake():
    name = job_schedules.DATABASE
    due = NOON.replace(hour=14)
    rows = {name: schedule_row(name, "14:00")}
    entry = dict(due_at=due.isoformat(), state="deferred", reason="snapshot-incomplete")
    assert job_schedules.dispatch_due(rows, {name: entry}, due) == {name: due}
    entry.update(snapshot_attempts=1, retry_at=due.replace(hour=23, minute=18).isoformat())
    now = due.replace(hour=23, minute=17, second=50)
    assert job_schedules.dispatch_due(rows, {name: entry}, now) == {name: due}


def test_status_delay_cannot_start_snapshot_at_cutoff(lane, monkeypatch):
    lane.enable(job_schedules.DATABASE)
    now = lane.now.replace(hour=23, minute=18, second=10)
    client = fixture_client(lane.home)

    def delayed_status():
        nonlocal now
        now = now.replace(second=44)
        return {}

    client.request = delayed_status
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    asyncio.run(calendar.run_calendar(lane.plan, lane.directory, lane.home / "logs", per_job=True, now_fn=lambda: now))
    assert lane.started() == []
    assert lane.ledger()[job_schedules.DATABASE]["reason"] == job_schedules.SNAPSHOT_TOO_LATE


def test_session_waits_for_last_snapshot_retry(lane, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "5400")
    lane.enable(job_schedules.DATABASE)
    lane.enable("jsonl-backup")
    refusal = lane.home / "refuse-snapshot"
    refusal.touch()
    evening = lane.now.replace(hour=23, minute=5)
    lane.tick(evening)
    assert lane.started() == ["snapshot"]
    assert lane.ledger()["jsonl-backup"]["reason"] == "database-reservation"
    lane.tick(evening.replace(minute=6))
    assert lane.started() == ["snapshot"]
    refusal.unlink()
    finished_receipt(lane, minutes=9 * 60 + 18, uploaded=True, verified=True)
    lane.tick(evening.replace(minute=18))
    assert lane.started() == ["snapshot", "snapshot", "jsonl-backup", "upload"]
    assert lane.ledger()["jsonl-backup"]["state"] == "ok"


@pytest.mark.parametrize("end", ["expired", "exhausted", "busy", "disabled"])
def test_session_reservation_ends_even_without_a_snapshot(lane, monkeypatch, end):
    lane.enable(job_schedules.DATABASE)
    lane.enable("jsonl-backup")
    lane.enable("wal-checkpoint")  # Twenty minutes still fit before the last wake.
    (lane.home / "refuse-snapshot").touch()
    evening = lane.now.replace(hour=23, minute=5)
    lane.tick(evening.replace(hour=22, minute=55))
    assert lane.started() == ["snapshot", "wal-checkpoint"]
    if end == "busy":
        (lane.home / "busy-snapshot").touch()
    elif end == "disabled":
        client = fixture_client(lane.home)
        client._disabled = lambda *_a, **_k: {"com.brainlayer.backup-daily"}
        monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    if end != "expired":
        lane.tick(evening.replace(minute=18))
        if end == "exhausted":
            assert lane.started() == ["snapshot", "wal-checkpoint", "snapshot", "snapshot", "jsonl-backup"]
        else:
            assert "jsonl-backup" not in lane.started()
    lane.tick(evening.replace(minute=18, second=44))
    assert lane.started().count("jsonl-backup") == 1
    assert lane.ledger()["jsonl-backup"]["state"] == "ok"
