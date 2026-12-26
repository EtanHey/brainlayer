"""Per-job CLI, installer transitions and the dispatch boundary in isolated homes."""

import asyncio
import datetime as dt
import json
import os
import plistlib
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from brainlayer import backup_priority, cli_schedule, job_schedule_api, job_schedules
from brainlayer.cli import app
from brainlayer.migration_runtime import LaunchdRuntime
from tests import test_backup_schedule as legacy
from tests import test_launchd_consolidation as installation
from tests import test_service_supervisor
from tests.test_consolidation_plan import DOMAIN

setup = legacy.setup
job_app_host = legacy.job_app_host
installed = legacy.installed
native = test_service_supervisor.native


def indexed(result):
    assert result["status"] == "ok", result
    return {row["id"]: row for row in result["jobs"]}


def change(home, runtime, name, row, **kw):
    options = dict(time=None, on=False, off=False, default=False, weekday=None, revision=row["revision"])
    return job_schedule_api.save_job(home, runtime, name, **(options | kw))


def test_v2_wire_same_backup_rows_and_atomic_partial_changes(installed, monkeypatch):
    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cli_schedule, "_schedule_runtime", lambda: runtime)

    def cli(*args, code=0):
        reply = CliRunner().invoke(app, ["schedule", *args, "--schema", "2", "--json"])
        assert reply.exit_code == code, (reply.stdout, reply.exception)
        return json.loads(reply.stdout)

    original = indexed(cli("list"))
    assert set(original) == set(job_schedules.JOBS) | set(job_schedules.RESIDENT)
    assert all(original["watch"][k] is None for k in ("enabled", "time", "source", "revision", "next_run"))
    database = original["backup-daily"]
    session = original["jsonl-backup"]
    saved = cli("set", "jsonl-backup", "--time", "18:45", "--off", "--if-revision", session["revision"])["job"]
    assert (saved["enabled"], saved["time"], saved["next_run"]) == (False, "18:45", None)
    assert indexed(cli("list")) == original | {"jsonl-backup": saved}
    unchanged = cli("set", "jsonl-backup", "--on", "--if-revision", session["revision"], code=1)
    assert unchanged["code"] == "stale_revision" and unchanged["job"] == saved
    modified = cli("set", "jsonl-backup", "--time", "18:46", "--if-revision", saved["revision"])["job"]
    assert not modified["enabled"]
    restored = cli("set", "jsonl-backup", "--on", "--if-revision", modified["revision"])["job"]
    assert restored["enabled"] and restored["time"] == "18:46"
    changed = cli("set", "backup-daily", "--time", "16:30", "--if-revision", database["revision"])["job"]
    assert backup_priority.schedule(home)[0] == dt.time(16, 30)
    assert indexed(cli("list"))["jsonl-backup"] == restored
    assert changed["revision"] != database["revision"]
    reset = cli("set", "jsonl-backup", "--default", "--if-revision", restored["revision"])["job"]
    assert (reset["source"], reset["time"], reset["enabled"]) == ("default", "14:00", True)
    assert indexed(cli("list"))["backup-daily"] == changed
    assert cli("set", "unknown", "--on", "--if-revision", "x", code=1)["job"] is None
    assert cli("set", "watch", "--on", "--if-revision", "x", code=1)["code"] == "read_only"
    assert cli("set", "backup-daily", "--weekday", "9", "--if-revision", changed["revision"], code=1)["job"] == changed
    aggregate = legacy.current(home, runner)
    assert aggregate["time"] is None and not aggregate["editable"] and aggregate["reason"]
    assert legacy.set_time(home, runner, time="12:00")["status"] == "error"
    assert indexed(cli("list"))["backup-daily"] == changed


def test_conditional_saves_and_failed_reload_return_committed_row(installed):
    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    before = indexed(job_schedule_api.list_jobs(home, runtime))
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(change, home, runtime, "maintenance-weekly", before["maintenance-weekly"], time=wall, weekday=6)
            for wall in ("01:25", "05:20")
        ]
    replies = [f.result() for f in futures]
    assert sorted(r["status"] for r in replies) == ["error", "ok"]
    assert replies[0]["job"] == replies[1]["job"]
    assert [r["code"] for r in replies if r["status"] == "error"] == ["stale_revision"]
    runner.fail = legacy.MAINTENANCE
    failed = change(home, runtime, "backup-daily", before["backup-daily"], time="16:30", off=True)
    assert failed["status"] == "error" and failed["job"] == before["backup-daily"]
    assert backup_priority.schedule(home)[0] == dt.time(14)
    runner.interval = 42
    assert job_schedule_api.list_jobs(home, runtime)["code"] == "unavailable"


def upgrade_shared(setup, monkeypatch, tmp_path, wall, *, off=False, last_weekly=None):
    home = setup[0]
    old_root = tmp_path / "old"
    templates = old_root / "scripts/launchd"
    shutil.copytree(installation.ROOT / "scripts/launchd", templates)
    path = templates / legacy.NAME
    document = plistlib.loads(path.read_bytes())
    document.pop("StartInterval")
    document["ProgramArguments"].remove("--dispatch-schedules")
    path.write_bytes(plistlib.dumps(document))
    runner = legacy.CalendarLaunchctl()
    with monkeypatch.context() as patch:
        patch.setattr(installation, "ROOT", old_root)
        old = installation.invoke(setup, runner, keg="old")
    assert job_schedules.SCHEDULES not in old
    if wall:
        assert legacy.set_time(home, runner, time=wall)["status"] == "ok"
    if off:
        assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    if last_weekly is not None:
        directory = job_schedules.directory_for(home)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        (directory / "state.json").write_text(json.dumps({"last_weekly": last_weekly}))
    installation.invoke(setup, runner, keg="new")
    return runner, LaunchdRuntime(DOMAIN, runner)


@pytest.mark.parametrize(
    ("wall", "off"), [(None, False), ("16:30", False), ("16:30", True), ("05:20", False), ("02:15", False)]
)
def test_upgrade_legacy_aggregate_once_then_preserve_distinct_rows(
    setup, job_app_host, monkeypatch, tmp_path, wall, off
):
    home = setup[0]
    runner, runtime = upgrade_shared(setup, monkeypatch, tmp_path, wall, off=off)
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    held = {"maintenance-nightly", "maintenance-weekly", "repair-fts"}
    for name in job_schedules.JOBS:
        expected_time = wall or "14:00"
        enabled = not off
        if name in held and enabled:
            expected_time = max("04:00", expected_time)
            enabled = expected_time < "05:50"
        assert rows[name]["time"] == expected_time
        assert rows[name]["enabled"] == enabled
        assert bool(rows[name]["next_run"]) == enabled
        assert rows[name]["source"] == ("setting" if wall else "default")
    saved = change(home, runtime, "jsonl-backup", rows["jsonl-backup"], off=True, time="21:00")
    assert saved["status"] == "ok"
    for keg in ("new", "next"):
        installation.invoke(setup, runner, keg=keg)
        assert indexed(job_schedule_api.list_jobs(home, runtime)) == rows | {"jsonl-backup": saved["job"]}


@pytest.mark.parametrize(
    ("wall", "hour", "minute", "explicit", "expected_budget"),
    [
        (None, 14, 0, False, None),
        ("05:20", 5, 25, False, 1500),
        ("05:20", 14, 0, False, None),
        (None, 14, 0, True, 3600),
    ],
)
def test_upgraded_writer_holds_require_an_eligible_window(
    setup, job_app_host, monkeypatch, tmp_path, wall, hour, minute, explicit, expected_budget
):
    from brainlayer import maintenance_calendar as calendar

    home = setup[0]
    _, runtime = upgrade_shared(setup, monkeypatch, tmp_path, wall)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BRAINLAYER_DB", str(home / "scratch.db"))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    monkeypatch.setenv("BRAINLAYER_MAINTENANCE_HOLD_MAX_S", "3600")
    # An inherited ambient value must never turn a shared schedule into a daytime lease.
    monkeypatch.setenv("BRAINLAYER_JOB_WINDOW_HOUR", "14")
    sunday = dt.datetime.now().astimezone() + dt.timedelta(days=7)
    now = (sunday + dt.timedelta(days=7 - sunday.isoweekday())).replace(
        hour=hour, minute=minute, second=0, microsecond=0
    )
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    held = {"maintenance-nightly", "maintenance-weekly", "repair-fts"}
    if explicit:
        for name in held:
            assert change(home, runtime, name, rows[name], on=True)["status"] == "ok"
    # Isolate writer-hold admission from backup admission; the DB reservation has a separate dispatch test.
    assert change(home, runtime, "backup-daily", rows["backup-daily"], off=True)["status"] == "ok"
    directory = job_schedules.directory_for(home)
    plan = calendar.calendar_steps(sys.executable, "fixture", home, now.date())
    client = SimpleNamespace(
        path=home / "socket", aliases={}, request=lambda *_a, **_k: {}, _disabled=lambda *_a, **_k: set()
    )
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    budgets = {}

    async def execute(step, env, **kwargs):
        if step.name in held:
            deadline = float(env["BRAINLAYER_MAINTENANCE_HOLD_DEADLINE"])
            budgets[step.name] = deadline - calendar.maintenance_control.hold_clock()
        # Keep the weekly result from satisfying the nightly row; exercise both holds.
        return 75 if step.name == "maintenance-weekly" else 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", per_job=True, now_fn=lambda: now)) == 0
    if expected_budget is None:
        assert budgets == {}
    else:
        assert set(budgets) == held
        assert all(abs(budget - expected_budget) < 5 for budget in budgets.values()), budgets


def test_inherited_weekly_catchup_observes_next_shared_trigger_and_hold_deadline():
    row = dict(weekday=7, time="05:20", enabled=True, effective_at="2026-12-01T00:00:00Z", legacy_quiet_window=True)
    rows = {"maintenance-weekly": row}
    monday = dt.datetime(2026, 12, 7, tzinfo=dt.UTC)
    assert job_schedules.due_jobs(rows, {}, monday.replace(hour=5)) == {}
    sunday_due = (monday - dt.timedelta(days=1)).replace(hour=5, minute=20)
    assert job_schedules.due_jobs(rows, {}, monday.replace(hour=5, minute=25)) == {"maintenance-weekly": sunday_due}
    assert job_schedules.due_jobs(rows, {}, monday.replace(hour=5, minute=50)) == {}


def test_weekly_next_occurrence_rolls_week_and_tracks_zone():
    row = dict(weekday=7, time="05:20", enabled=True, effective_at="2026-01-01T00:00:00Z")
    now = dt.datetime(2026, 3, 1, 5, 20, tzinfo=ZoneInfo("America/New_York"))
    assert job_schedules.occurrence(row, now, future=True).isoformat() == "2026-03-08T05:20:00-04:00"
    assert job_schedules.occurrence(row, now, future=False) == now


def test_actual_children_catch_up_restart_and_delayed_dispatch(installed, monkeypatch):
    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    monkeypatch.setattr(
        calendar.maintenance_control,
        "control_client",
        lambda: SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set()),
    )
    runtime = LaunchdRuntime(DOMAIN, runner)
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    now = dt.datetime.now().astimezone() + dt.timedelta(days=1)
    now = now.replace(hour=12, minute=20, second=0, microsecond=0)
    with monkeypatch.context() as clock:
        clock.setattr(job_schedule_api, "local_now", lambda: now.replace(hour=0, minute=0))
        for name, wall in (("jsonl-backup", "12:15"), ("wal-checkpoint", "13:30")):
            assert change(home, runtime, name, rows[name], time=wall, on=True)["status"] == "ok"
    directory = job_schedules.directory_for(home)
    lib = home / "lib"
    lib.mkdir()
    recorder = lib / "brainlayer-env-run.sh"
    output = home / "ran"
    recorder.write_text(
        '#!/bin/sh\necho "$BRAINLAYER_LAUNCHD_SERVICE" >> "$HOME/ran"\nif [ -f "$HOME/defer" ]; then exit 75; fi\n'
    )
    recorder.chmod(0o755)
    plan = calendar.calendar_steps(sys.executable, "fixture", lib, now.date())

    def tick(**options):
        assert (
            asyncio.run(
                calendar.run_calendar(plan, directory, home / "logs", now_fn=lambda: now, per_job=True, **options)
            )
            == 0
        )

    (home / "defer").touch()
    tick()
    assert output.read_text().splitlines() == ["jsonl-backup"]
    assert job_schedules.ledger(directory)["jsonl-backup"]["state"] == "deferred"
    (home / "defer").unlink()
    tick()
    tick()
    now = now.replace(hour=15)
    tick()
    tick()
    assert output.read_text().splitlines() == ["jsonl-backup", "jsonl-backup", "wal-checkpoint"]
    assert job_schedules.ledger(directory)["wal-checkpoint"]["state"] == "ok"
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    assert change(home, runtime, "jsonl-backup", rows["jsonl-backup"], off=True)["status"] == "ok"
    tick(transcript_recovery=True)
    assert len(output.read_text().splitlines()) == 3


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("BRAINLAYER_TEST_DISPOSABLE_LAUNCHD") != "1",
    reason="Requires a disposable macOS LaunchAgent",
)
def test_disposable_launchd_executes_only_due_session_and_restart_does_not_repeat(
    setup, job_app_host, monkeypatch, native
):
    from tests.test_service_supervisor import eventually

    home = setup[0]
    socket_dir, start, _ = native
    supervisor, _, _ = start()
    label = "com.brainlayer.schedule-dispatch-proof." + uuid.uuid4().hex
    domain = f"gui/{os.getuid()}"
    target = domain + "/" + label
    scratch = socket_dir.resolve() / (label + ".plist")
    directory = job_schedules.directory_for(home)
    lib, logs = home / ".local/lib/brainlayer", home / "logs"
    lib.mkdir(parents=True)
    logs.mkdir()
    recorder = lib / "brainlayer-env-run.sh"
    recorder.write_text('#!/bin/sh\necho "$BRAINLAYER_LAUNCHD_SERVICE" >> "$HOME/ran"\n')
    recorder.chmod(0o755)

    def native_call(*args):
        return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True, check=False)

    def prepare(document):
        args = document["ProgramArguments"]
        return dict(
            ProgramArguments=[sys.executable, *args[args.index("-m") :]],
            EnvironmentVariables=dict(
                HOME=str(home),
                BRAINLAYER_DB=str(home / "scratch.db"),
                BRAINLAYER_ENV_FILE=str(setup[2]),
                BRAINLAYER_JOB_ALERT_PATH=str(home / "alerts.json"),
                BRAINLAYER_SUPERVISOR_SOCKET=str(socket_dir / "control.sock"),
                BRAINLAYER_BACKUP_HEAVY_HOST="m1",
                PYTHONPATH=str(installation.ROOT / "src"),
                PATH="/usr/bin:/bin:/usr/sbin:/sbin",
            ),
            StandardErrorPath=str(logs / "launchd.err"),
            StandardOutPath=str(logs / "launchd.out"),
        )

    route = legacy._disposable_transport(setup[1] / legacy.NAME, native_call, domain, label, scratch, prepare)
    try:
        installation.invoke(setup, route)
        assert legacy.set_time(home, route, off=True)["status"] == "ok"
        runtime = LaunchdRuntime(DOMAIN, route)
        rows = indexed(job_schedule_api.list_jobs(home, runtime))
        now = dt.datetime.now().astimezone()
        with monkeypatch.context() as patch:
            patch.setattr(job_schedule_api, "local_now", lambda: now.replace(hour=0, minute=0, second=0, microsecond=0))
            later = now + dt.timedelta(hours=4)
            if later.date() == now.date():
                assert (
                    change(home, runtime, "backup-daily", rows["backup-daily"], time=later.strftime("%H:%M"), on=True)[
                        "status"
                    ]
                    == "ok"
                )
            assert (
                change(home, runtime, "jsonl-backup", rows["jsonl-backup"], time=now.strftime("%H:%M"), on=True)[
                    "status"
                ]
                == "ok"
            )
        # Exercise the installed argv and real guard/exec, without waiting a calendar day.
        assert native_call("kickstart", target).returncode == 0

        def finished():
            return job_schedules.ledger(directory).get("jsonl-backup", {}).get("state") == "ok"

        eventually(finished, timeout=25)
        assert (home / "ran").read_text().splitlines() == ["jsonl-backup"]

        def idle():
            result = native_call("print", target)
            return "\tstate = not running" in result.stdout

        eventually(idle, timeout=10)
        assert native_call("kickstart", target).returncode == 0
        eventually(idle, timeout=15)
        assert (home / "ran").read_text().splitlines() == ["jsonl-backup"]
    finally:
        if native_call("print", target).returncode == 0:
            assert native_call("bootout", target).returncode == 0
        assert native_call("print", target).returncode == 113
        supervisor.terminate()
        supervisor.wait(timeout=5)


@pytest.mark.parametrize("weekly_code", [0, 75])
def test_only_successful_due_weekly_substitutes_light_check(installed, monkeypatch, weekly_code):
    from contextlib import asynccontextmanager

    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    runtime = LaunchdRuntime(DOMAIN, runner)
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    now = dt.datetime.now().astimezone() + dt.timedelta(days=1)
    now = now.replace(hour=16, minute=0)
    for name in ("maintenance-nightly", "maintenance-weekly"):
        options = dict(weekday=now.isoweekday()) if name == "maintenance-weekly" else {}
        assert change(home, runtime, name, rows[name], time="14:00", on=True, **options)["status"] == "ok"

    @asynccontextmanager
    async def granted(_client, _guard, env, _step, _now):
        yield env

    calls = []

    async def execute(step, env, **kwargs):
        calls.append(step.name)
        return weekly_code if step.name == "maintenance-weekly" else 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    monkeypatch.setattr(calendar, "step_hold", granted)
    monkeypatch.setattr(
        calendar.maintenance_control,
        "control_client",
        lambda: SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set()),
    )
    directory = job_schedules.directory_for(home)
    plan = calendar.calendar_steps(sys.executable, "fixture", home, now.date())
    assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", per_job=True, now_fn=lambda: now)) == 0
    assert calls == (["maintenance-weekly"] if weekly_code == 0 else ["maintenance-weekly", "maintenance-nightly"])
    entries = job_schedules.ledger(directory)
    assert entries["maintenance-nightly"]["reason"] == ("satisfied-by-weekly" if weekly_code == 0 else None)
    assert set(entries) == {"maintenance-weekly", "maintenance-nightly"}


def test_snapshot_precedes_upload_and_timer_never_proves_backup(installed, monkeypatch):
    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BRAINLAYER_DB", str(home / "scratch.db"))
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(home / "test.env"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    monkeypatch.setattr(
        calendar.maintenance_control,
        "control_client",
        lambda: SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set()),
    )
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    runtime = LaunchdRuntime(DOMAIN, runner)
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    now = dt.datetime.now().astimezone().replace(hour=14, minute=5) + dt.timedelta(days=1)
    with monkeypatch.context() as clock:
        clock.setattr(job_schedule_api, "local_now", lambda: now.replace(hour=0, minute=0))
        for name, wall in (("backup-daily", "14:00"), ("jsonl-backup", "18:00")):
            assert change(home, runtime, name, rows[name], time=wall, on=True)["status"] == "ok"
    directory = job_schedules.directory_for(home)
    lib = home / "fake-lib"
    lib.mkdir()
    recorder = lib / "brainlayer-env-run.sh"
    recorder.write_text(
        '#!/bin/sh\necho "$BRAINLAYER_BACKUP_PHASE" >> "$HOME/phases"\n'
        'if [ "$BRAINLAYER_BACKUP_PHASE" = snapshot ] && [ -f "$HOME/busy" ]; then exit 75; fi\n'
    )
    recorder.chmod(0o755)
    plan = calendar.calendar_steps(sys.executable, "inert", lib, now.date())

    def run():
        assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", per_job=True, now_fn=lambda: now)) == 0

    (home / "busy").touch()
    run()
    assert (home / "phases").read_text().splitlines() == ["snapshot"]
    (home / "busy").unlink()
    run()
    run()
    assert (home / "phases").read_text().splitlines() == ["snapshot", "snapshot", "upload"]
    entry = job_schedules.ledger(directory)["backup-daily"]
    assert entry["state"] == "deferred" and entry["reason"] == "dated-upload-unconfirmed" and entry["upload_pending"]


@pytest.mark.parametrize("after_midnight", [False, True])
def test_retry_follows_failed_sessions_even_after_other_jobs_ran(installed, monkeypatch, after_midnight):
    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    monkeypatch.setenv("HOME", str(home))
    runtime = LaunchdRuntime(DOMAIN, runner)
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    now = job_schedule_api.local_now()
    now = (now + dt.timedelta(days=1)).replace(hour=11, minute=0, second=0, microsecond=0)
    with monkeypatch.context() as clock:
        clock.setattr(job_schedule_api, "local_now", lambda: now.replace(hour=0))
        row = indexed(job_schedule_api.list_jobs(home, runtime))["jsonl-backup"]
        session = change(home, runtime, "jsonl-backup", row, time="09:00", on=True)["job"]
    directory = job_schedules.directory_for(home)
    directory.mkdir(exist_ok=True, parents=True)
    job_schedules.mark(directory, {}, "jsonl-backup", now.replace(hour=9), "failed")
    calendar.record(directory, event="runner", kind="nightly", scheduled_date=now.date().isoformat(), steps=["decay"])
    if after_midnight:
        now = (now + dt.timedelta(days=1)).replace(hour=1)
    assert calendar._schedule_recovery_selection(directory, now, True)["steps"] == ["jsonl-backup"]
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    monkeypatch.setattr(
        calendar.maintenance_control,
        "control_client",
        lambda: SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set()),
    )
    lib = home / "fixture-exec"
    lib.mkdir()
    recorder = lib / "brainlayer-env-run.sh"
    recorder.write_text('#!/bin/sh\necho "$BRAINLAYER_LAUNCHD_SERVICE" >> "$HOME/retried"\n')
    recorder.chmod(0o755)
    plan = calendar.calendar_steps(sys.executable, "inert", lib, now.date())
    reply = {}
    options = dict(per_job=True, failed_recovery=True, now_fn=lambda: now, recovery_result=reply)
    assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", recovery_status=True, **options)) == 0
    assert reply["status"] == "ready" and not (home / "retried").exists()
    if after_midnight:
        options = dict(per_job=True, transcript_recovery=True, now_fn=lambda: now)
        with monkeypatch.context() as fresh:
            fresh.setattr(calendar, "_transcripts_fresh", lambda _now: True)
            assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", **options)) == 0
            assert not (home / "retried").exists()
    assert asyncio.run(calendar.run_calendar(plan, directory, home / "logs", **options)) == 0
    assert (home / "retried").read_text().splitlines() == ["jsonl-backup"]
    assert job_schedules.ledger(directory)["jsonl-backup"]["state"] == "ok"
    job_schedules.mark(directory, {}, "jsonl-backup", now.replace(hour=9), "failed")
    active = runner(["launchctl", "print", legacy.TARGET]).stdout
    assert job_schedules.observed_session_setting(home, active)[1] is True
    assert change(home, runtime, "jsonl-backup", session, off=True)["status"] == "ok"
    assert calendar._schedule_recovery_selection(directory, now, True)["steps"] == []
    assert job_schedules.observed_session_setting(home, active)[1] is False


def test_migration_recovers_when_first_dispatch_record_write_is_interrupted(setup, job_app_host, monkeypatch):
    from brainlayer import launchd_consolidation

    home = setup[0]
    runner = legacy.CalendarLaunchctl()
    publish = launchd_consolidation.update

    def interrupted(receipt, old, new, *args):
        if (
            receipt.name == "migration.json"
            and job_schedules.SCHEDULES in json.loads(new)
            and job_schedules.SCHEDULES not in json.loads(old)
        ):
            raise OSError("fixture interrupted schedule installation")
        return publish(receipt, old, new, *args)

    with monkeypatch.context() as crash:
        crash.setattr(launchd_consolidation, "update", interrupted)
        with pytest.raises(OSError, match="fixture interrupted"):
            installation.invoke(setup, runner)
    runtime = LaunchdRuntime(DOMAIN, runner)
    assert job_schedule_api.list_jobs(home, runtime)["code"] == "unavailable"
    installation.invoke(setup, runner)
    repaired = indexed(job_schedule_api.list_jobs(home, runtime))
    installation.invoke(setup, runner)
    assert indexed(job_schedule_api.list_jobs(home, runtime)) == repaired


def test_interrupted_child_claim_is_due_again_until_its_retries_are_used(tmp_path):
    now = dt.datetime(2026, 12, 5, 10, tzinfo=dt.UTC)
    row = dict(
        enabled=True, time="10:00", weekday=None, source="setting", revision="one", effective_at="2026-12-04T00:00:00Z"
    )
    entries = {"decay": dict(due_at=now.isoformat(), state="running", pid=2147483647, birth="fixture-prior-process")}
    due = job_schedules.due_jobs({"decay": row}, entries, now)
    assert due == {"decay": now}
    assert job_schedules.scheduled_row("decay", row, now, entries, due)["execution_state"] == "delayed"
    entries["decay"]["interruptions"] = job_schedules.RECOVERY_ATTEMPTS
    due = job_schedules.due_jobs({"decay": row}, entries, now)
    assert not due
    assert job_schedules.scheduled_row("decay", row, now, entries, due)["execution_state"] == "interrupted"


def test_primary_snapshot_waits_for_its_dedicated_retry(tmp_path):
    now = dt.datetime(2026, 12, 5, 14, tzinfo=dt.UTC)
    rows = {"backup-daily": dict(enabled=True, weekday=None, time="14:00", effective_at=now.isoformat())}
    entries = {}
    assert job_schedules.due_jobs(rows, entries, now)
    job_schedules.mark(tmp_path, entries, "backup-daily", now, "deferred", "snapshot-incomplete", snapshot_pending=True)
    assert not job_schedules.due_jobs(rows, entries, now + dt.timedelta(minutes=1))
    assert job_schedules.recovery_due(rows, entries, "backup-daily", now + dt.timedelta(hours=1))
    assert job_schedules.due_jobs(rows, entries, now + dt.timedelta(days=1))


def test_database_save_reports_commit_if_live_readback_fails(installed, monkeypatch):
    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    row = indexed(job_schedule_api.list_jobs(home, runtime))["backup-daily"]
    real = job_schedules.ledger
    calls = 0

    def ledger(directory):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("fixture readback failed")
        return real(directory)

    with monkeypatch.context() as fault:
        fault.setattr(job_schedules, "ledger", ledger)
        result = change(home, runtime, "backup-daily", row, time="13:00")
    saved = indexed(job_schedule_api.list_jobs(home, runtime))["backup-daily"]
    assert saved["time"] == "13:00" and saved["revision"] != row["revision"]
    assert result["status"] == "error" and result["code"] == "unavailable"
    assert result["committed"] and "saved" in result["reason"]


def test_status_retry_crossing_database_reservation_defers_before_spawn(installed, monkeypatch):
    from dataclasses import replace

    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(home / "alerts.json"))
    assert legacy.set_time(home, runner, off=True)["status"] == "ok"
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    for name, wall in (("backup-daily", "14:00"), ("jsonl-backup", "01:00")):
        assert change(home, runtime, name, rows[name], time=wall, on=True)["status"] == "ok"
    due = (job_schedule_api.local_now() + dt.timedelta(days=1)).replace(hour=14, minute=0, second=0, microsecond=0)
    now = due - backup_priority.LEAD_TIME - dt.timedelta(seconds=64)
    plan = calendar.calendar_steps(sys.executable, "fixture", home, due.date())
    plan = replace(plan, candidates=tuple(replace(step, timeout=60) for step in plan.candidates))
    real_status = calendar._supervisor_status

    async def delayed_status(*args, **kwargs):
        nonlocal now
        if kwargs.get("step") == "jsonl-backup":
            now += dt.timedelta(seconds=14)
        return await real_status(*args, **kwargs)

    client = SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set())
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    monkeypatch.setattr(calendar, "_supervisor_status", delayed_status)
    spawns = []

    async def execute(step, env, **kwargs):
        spawns.append(step.name)
        return 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    directory = job_schedules.directory_for(home)
    assert (
        asyncio.run(
            calendar.run_calendar(plan, directory, home / "logs", per_job=True, shutdown_timeout=2, now_fn=lambda: now)
        )
        == 0
    )
    assert spawns == []
    assert job_schedules.ledger(directory)["jsonl-backup"]["reason"] == "database-reservation"


@pytest.mark.parametrize("completed", [False, True])
def test_midweek_upgrade_uses_legacy_weekly_completion(setup, job_app_host, monkeypatch, tmp_path, completed):
    from brainlayer import launchd_calendar

    home = setup[0]
    now = dt.datetime(2027, 1, 4, 5, 25, tzinfo=dt.UTC)
    monkeypatch.setattr(launchd_calendar, "local_now", lambda: now)

    class MigrationClock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(dt, "datetime", MigrationClock)
    upgrade_shared(setup, monkeypatch, tmp_path, "05:20", last_weekly="2027-01-03" if completed else "2026-12-27")
    _, _, journal = job_schedule_api.backup.read_journal(home)
    rows = job_schedules.records(journal)
    due = job_schedules.due_jobs(rows, {}, now)
    assert set(job_schedules.WEEKLY).intersection(due) == (set() if completed else job_schedules.WEEKLY)
    if not completed:
        assert all(due[name].date().isoformat() == "2027-01-03" for name in job_schedules.WEEKLY)
    late = job_schedules.due_jobs(rows, {}, now.replace(hour=14))
    assert not {"maintenance-weekly", "repair-fts"}.intersection(late)


@pytest.mark.parametrize("same_artifact", [True, False])
def test_recovered_upload_tracks_original_occurrence_after_database_time_edit(installed, monkeypatch, same_artifact):
    from brainlayer import backup_daily
    from brainlayer import maintenance_calendar as calendar

    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    now = (job_schedule_api.local_now() + dt.timedelta(days=1)).replace(hour=16, minute=0, second=0, microsecond=0)
    due = now.replace(hour=14)
    directory = job_schedules.directory_for(home)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = home / "fixture.db"
    snapshot = home / "snapshot.db.zst"
    snapshot.write_bytes(b"fixture")
    log = home / "backup.jsonl"
    for name, value in {
        "HOME": home,
        "BRAINLAYER_DB": db,
        "BRAINLAYER_JOB_ALERT_PATH": home / "alerts.json",
        "BRAINLAYER_MACHINE_ID": "test-machine",
        "BRAINLAYER_BACKUP_LOG_PATH": log,
        "BRAINLAYER_BACKUP_LOG_PROVENANCE": "real",
        "BRAINLAYER_BACKUP_STAGING_DIR": home,
    }.items():
        monkeypatch.setenv(name, str(value))
    job_schedules.mark(directory, {}, "backup-daily", due, "deferred", "dated-upload-unconfirmed", upload_pending=True)
    row = indexed(job_schedule_api.list_jobs(home, runtime))["backup-daily"]
    assert change(home, runtime, "backup-daily", row, time="13:00")["status"] == "ok"
    receipt = dict(
        db=str(db),
        snapshot=str(snapshot),
        machine_id="test-machine",
        drive_folder="/".join(backup_daily.default_drive_folder_parts("test-machine")),
        snapshot_created_at=due.isoformat(),
        attempted_at=due.isoformat(),
        local_verified=True,
        local_artifact=backup_daily._upload_identity(snapshot),
        backup_log_provenance="real",
        uploaded=False,
        verified=False,
    )
    log.write_text(json.dumps(receipt) + "\n")
    client = SimpleNamespace(path=home / "socket", request=lambda: {}, _disabled=lambda *_a, **_k: set())
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    attempts = []

    async def execute(step, env, **kwargs):
        attempts.append(env["BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT"])
        with log.open("a") as f:
            proof = receipt | dict(uploaded=True, verified=True, attempted_at=now.isoformat())
            if not same_artifact:
                proof["snapshot"] = str(home / "different.db.zst")
            f.write(json.dumps(proof) + "\n")
        return 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    plan = calendar.calendar_steps(sys.executable, "fixture", home, now.date())
    assert asyncio.run(
        calendar.run_calendar(plan, directory, home / "logs", per_job=True, upload_recovery=True, now_fn=lambda: now)
    ) == (0 if same_artifact else 1)
    assert attempts == [snapshot.name]
    event = job_schedules.ledger(directory)["backup-daily"]
    assert event["due_at"] == due.isoformat()
    assert event["state"] == ("ok" if same_artifact else "deferred")
    assert bool(event.get("upload_pending")) != same_artifact


@pytest.mark.parametrize("mode", ["shared", "first-independent-save", "independent"])
def test_unconfirmed_database_recovery_reports_working_retry(installed, monkeypatch, mode):
    from brainlayer import backup_schedule

    home, runner = installed
    runtime = LaunchdRuntime(DOMAIN, runner)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cli_schedule, "_schedule_runtime", lambda: runtime)
    rows = indexed(job_schedule_api.list_jobs(home, runtime))
    if mode == "independent":
        assert change(home, runtime, "jsonl-backup", rows["jsonl-backup"], time="10:00")["status"] == "ok"
    if mode == "shared":
        args = ["schedule", "set", "backup"]
    else:
        args = ["schedule", "set", "backup-daily", "--schema", "2", "--if-revision", rows["backup-daily"]["revision"]]
    args.extend(["--time", "16:30", "--json"])

    def prevent_rollback(*args):
        raise OSError("rollback unavailable")

    runner.fail = legacy.MAINTENANCE
    with monkeypatch.context() as patch:
        patch.setattr(backup_schedule, "recover_schedule", prevent_rollback)
        failure = CliRunner().invoke(app, args)
    assert failure.exit_code == 1
    reason = json.loads(failure.stdout)["reason"]
    assert "recovery could not be confirmed" in reason
    assert backup_schedule.PENDING in backup_schedule.read_journal(home)[2]
    if mode == "shared":
        assert "brainlayer schedule set backup with the intended option" in reason
    else:
        assert "brainlayer schedule set backup-daily --schema 2" in reason and "--if-revision" in reason
        listing = job_schedule_api.list_jobs(home, runtime)
        assert listing["code"] == "unavailable" and "backup-daily --schema 2" in listing["reason"]
    retry = CliRunner().invoke(app, args)
    assert retry.exit_code == 0, retry.stdout
    assert json.loads(retry.stdout)["job"]["time"] == "16:30"
    assert backup_schedule.PENDING not in backup_schedule.read_journal(home)[2]
    if mode != "shared":
        assert legacy.set_time(home, runner, time="18:00")["status"] == "error"
