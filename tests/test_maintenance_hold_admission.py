"""Drive the calendar against a private supervisor and a queue with controlled mtimes."""

import asyncio
import datetime as dt
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from brainlayer import job_schedules as jobs
from brainlayer import maintenance_calendar as calendar
from tests._clock import patch_clock
from tests.test_job_schedules import job_app_host, setup, upgrade_shared  # noqa: F401
from tests.test_maintenance_control import control, native  # noqa: F401
from tests.test_service_supervisor import eventually


@pytest.fixture
def lane(request, monkeypatch):
    path, _, query, initial = request.getfixturevalue("control")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(path / "alerts.json"))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(path / "queue"))
    queue = path / "queue" / "write.jsonl"
    queue.parent.mkdir()
    client = calendar.maintenance_control.control_client()
    send = client.request
    pauses = []

    def observe(action="status", *args, **kwargs):
        if action == "pause":
            pauses.append(action)
        return send(action, *args, **kwargs)

    monkeypatch.setattr(client, "request", observe)
    return path, queue, pauses, query, initial


def write(queue, now):
    queue.touch()
    os.utime(queue, (now.timestamp(), now.timestamp()))


def finished(directory):
    return [
        r
        for line in (directory / "runs.jsonl").read_text().splitlines()
        if (r := json.loads(line))["event"] == "finished"
    ]


@pytest.mark.parametrize("race", [False, True])
def test_recent_write_before_or_during_hold(lane, monkeypatch, race):
    path, queue, pauses, query, initial = lane
    now = dt.datetime(2026, 12, 20, 4, tzinfo=dt.UTC)
    if race:
        client = calendar.maintenance_control.control_client()
        send = client.request

        def write_on_pause(action="status", *args, **kwargs):
            if action == "pause":
                write(queue, now)
            return send(action, *args, **kwargs)

        monkeypatch.setattr(client, "request", write_on_pause)
    else:
        write(queue, now)
    marker = path / "ran"
    steps = [calendar.Step(name, ("/usr/bin/touch", str(marker)), 10) for name in sorted(calendar.MAINTENANCE_STEPS)]
    directory = path / "calendar"
    assert asyncio.run(calendar.run_calendar(steps, directory, path / "logs", now_fn=lambda: now)) == 0
    assert pauses == (["pause"] if race else [])
    assert not marker.exists()
    assert [(r["step"], r["status"], r["returncode"]) for r in finished(directory)] == [
        (step.name, "deferred", 75) for step in steps
    ]
    eventually(lambda: all(s["pid"] and not s["paused"] for s in query()["components"].values() if s["configured"]))
    assert not (path / "maintenance.json").exists()
    if not race:
        assert {k: s["pid"] for k, s in query()["components"].items()} == {k: s["pid"] for k, s in initial.items()}


@pytest.mark.parametrize("quiet_at", [None, 104])
def test_busy_window_reloads_backoff_and_retries_when_quiet(lane, request, monkeypatch, tmp_path, quiet_at):
    path, queue, pauses, _, _ = lane
    fixture = request.getfixturevalue("setup")
    request.getfixturevalue("job_app_host")
    home = fixture[0]
    upgrade_shared(fixture, monkeypatch, tmp_path, "04:00")
    monkeypatch.setenv("HOME", str(home))
    start = (dt.datetime.now().astimezone() + dt.timedelta(days=8)).replace(hour=4, minute=0, second=0, microsecond=0)
    directory = jobs.directory_for(home)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = "maintenance-nightly"
    _, entries, due = jobs.dispatch_inputs(home, directory, start)
    for other, date in due.items():
        if other not in {name, "repair-fts"}:
            jobs.mark(directory, entries, other, date, "ok")
    marker = path / "ran"
    step = calendar.Step(
        name, ("/bin/sh", "-c", 'test ! -f "$1" || exit 75; touch "$2"', "fixture", str(queue), str(marker)), 10
    )
    repair = calendar.Step("repair-fts", ("/usr/bin/touch", str(path / "repaired")), 10)
    plan = calendar.CalendarPlan(start.date(), (step, repair))
    tries = []
    for minute in range(120):
        now = start + dt.timedelta(minutes=minute)
        if quiet_at is None or minute < quiet_at:
            write(queue, now)
        else:
            queue.unlink(missing_ok=True)
        if name in jobs.dispatch_inputs(home, directory, now)[2]:
            tries.append(minute)
            assert tries == list(range(0, minute + 1, 9)), tries
        assert asyncio.run(calendar.run_calendar(plan, directory, path / "logs", per_job=True, now_fn=lambda: now)) == 0
    assert tries == list(range(0, 109, 9))
    runs = finished(directory)
    assert [r["status"] for r in runs if r["step"] == "repair-fts"] == ["ok"]
    assert (path / "repaired").exists()
    assert [r["status"] for r in runs if r["step"] == name] == ["deferred"] * 12 + ["ok" if quiet_at else "deferred"]
    assert marker.exists() == bool(quiet_at)
    assert len(pauses) == 1 + int(bool(quiet_at))  # One repair, plus nightly only when quiet.


@pytest.mark.parametrize("month, day, hour, fold", [(11, 1, 1, 1), (3, 8, 3, 0)])
def test_retry_across_clock_change(tmp_path, month, day, hour, fold):
    now = dt.datetime(2026, month, day, 1, 55, tzinfo=ZoneInfo("America/New_York"))
    retry = jobs.hold_retry_at({"legacy_quiet_window": False}, now)
    assert retry.timestamp() - now.timestamp() == 540
    assert (retry.hour, retry.minute, retry.fold) == (hour, 4, fold)
    name = "maintenance-nightly"
    jobs.mark(tmp_path, {}, name, now, "deferred", retry_at=retry)
    stored = dt.datetime.fromisoformat(jobs.ledger(tmp_path)[name]["retry_at"])
    assert stored.timestamp() == retry.timestamp()


@pytest.mark.parametrize("error", ["RuntimeError", "IsADirectoryError"])
def test_queue_warning_once_per_attempt(tmp_path, monkeypatch, caplog, error):
    path = tmp_path / "private-settings"
    if error == "RuntimeError":
        path.write_text("BRAINLAYER_QUEUE_DIR=private-one\nBRAINLAYER_QUEUE_DIR=private-two\n")
    else:
        path.mkdir()
    monkeypatch.delenv("BRAINLAYER_MAINTENANCE_FD", raising=False)
    monkeypatch.setattr(calendar, "MaintenanceHold", MagicMock())
    monkeypatch.setattr(calendar, "guard_lease", MagicMock())
    env = {"BRAINLAYER_ENV_FILE": str(path)}
    step = calendar.Step("maintenance-nightly", ("true",), 10)

    async def attempt():
        async with calendar.step_hold(None, None, env, step):
            pass

    asyncio.run(attempt())
    assert caplog.messages == [f"Queue check skipped for BRAINLAYER_QUEUE_DIR ({error})"]


def test_late_tick_leaves_one_chance_before_hold_cutoff():
    row = {"legacy_quiet_window": True}
    now = dt.datetime(2026, 12, 20, 5, 43, tzinfo=dt.UTC)
    last = jobs.hold_retry_at(row, now)
    assert last == now.replace(minute=48)
    assert calendar.maintenance_control.hold_budget(last) > 0
    assert calendar.maintenance_control.hold_budget(jobs.hold_retry_at(row, last)) <= 0
    assert jobs.hold_retry_at({"legacy_quiet_window": False}, now) == now + dt.timedelta(minutes=9)


@pytest.mark.parametrize("fail_on", [1, 2])
def test_unreadable_queue_defers_only_maintenance(tmp_path, monkeypatch, caplog, fail_on):
    now = dt.datetime(2026, 12, 20, 4, tzinfo=dt.UTC)
    directory = tmp_path / "calendar"
    directory.mkdir(mode=0o700)
    queue = tmp_path / "private-entry.jsonl"
    write(queue, now - dt.timedelta(hours=1))
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "fixture.env"))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path))
    monkeypatch.delenv("BRAINLAYER_MAINTENANCE_FD", raising=False)
    stat = Path.stat
    calls = 0

    def denied(path, *args, **kwargs):
        nonlocal calls
        if path == queue:
            calls += 1
            if calls == fail_on:
                raise PermissionError("private detail", str(queue))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    monkeypatch.setattr(calendar, "_admit_calendar", AsyncMock(return_value=(MagicMock(), MagicMock())))
    guard = MagicMock(pid=123)
    monkeypatch.setattr(calendar, "launch_guard", MagicMock(return_value=guard))
    monkeypatch.setattr(calendar, "start_time", lambda pid: "fixture")
    monkeypatch.setattr(calendar, "pulse", AsyncMock())
    client = MagicMock(path=tmp_path / "unused.sock")
    client._disabled.return_value = set()
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    hold = MagicMock()
    monkeypatch.setattr(calendar, "MaintenanceHold", hold)
    monkeypatch.setattr(calendar, "guard_lease", MagicMock())
    monkeypatch.setattr(calendar, "report", MagicMock())
    execute = AsyncMock(return_value=0)
    monkeypatch.setattr(calendar, "_execute_step", execute)
    names = ["maintenance-nightly", "backup-daily", "jsonl-backup"]
    steps = [calendar.Step(name, ("unused",), 10) for name in names]
    asyncio.run(calendar.run_calendar(steps, directory, tmp_path / "logs", now_fn=lambda: now))
    assert [call.args[0].name for call in execute.await_args_list] == names[1:]
    assert calls == fail_on
    assert hold.return_value.__exit__.call_count == fail_on - 1
    rows = finished(directory)
    assert [(row["step"], row["status"]) for row in rows] == list(zip(names, ["deferred", "ok", "ok"]))
    assert rows[0]["returncode"] == 75
    assert rows[0]["reason"] == "queue-unreadable:PermissionError"
    output = (directory / "runs.jsonl").read_text() + caplog.text
    assert queue.name not in output and "private detail" not in output


@pytest.mark.parametrize("failure", ["stat", "listing", "second-sample"])
def test_unreadable_queue_alerts_standalone(tmp_path, monkeypatch, capsys, failure):
    from brainlayer import job_alerts, maintenance

    entry = tmp_path / "private-entry.jsonl"
    entry.touch()
    stat = Path.stat

    def denied(path, *args, **kwargs):
        if path == entry:
            raise PermissionError("private detail", str(entry))
        return stat(path, *args, **kwargs)

    if failure == "stat":
        monkeypatch.setattr(Path, "stat", denied)
    elif failure == "listing":
        deny_listing(monkeypatch, tmp_path)
    else:
        patch_clock(monkeypatch, maintenance, sleep=lambda _: deny_listing(monkeypatch, tmp_path))
    config = maintenance.MaintenanceConfig(
        queue_dir=tmp_path, db_path=tmp_path / "unused.db", idle_sample_seconds=1, log_path=tmp_path / "job.log"
    )
    config.now_fn = lambda: dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)
    monkeypatch.setattr(maintenance, "MaintenanceConfig", lambda: config)

    def run(mode, *, dry_run):
        maintenance._check_idle(config)
        return maintenance.MaintenanceResult(mode, dry_run)

    monkeypatch.setattr(maintenance, "run_maintenance", run)
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    code = maintenance._main(["--light"])
    result = json.loads(capsys.readouterr().out)
    assert code == maintenance.EXIT_FAILED and result["outcome"] == "failed"
    assert result["reason"] == "queue-unreadable:PermissionError"
    assert not maintenance._is_deliberate_deferral(result["reason"])
    assert job_alerts.active_alerts() == {
        "maintenance-light": "BrainLayer light maintenance failed: queue-unreadable:PermissionError"
    }
    assert json.loads(config.log_path.read_text())["reason"] == result["reason"]


def deny_listing(monkeypatch, directory):
    scan = os.scandir

    def denied(path):
        if path == directory or path == str(directory):
            raise PermissionError("private detail", str(directory))
        return scan(path)

    monkeypatch.setattr(os, "scandir", denied)


def test_unreadable_queue_listing_and_missing_directory(tmp_path, monkeypatch):
    from brainlayer import maintenance

    queue = tmp_path / "private-queue"
    env = {"BRAINLAYER_ENV_FILE": str(tmp_path / "fixture.env"), "BRAINLAYER_QUEUE_DIR": str(queue)}
    assert calendar._check_queue(env, calendar.local_now) is False
    assert maintenance._queue_files(queue) == []
    queue.mkdir()
    deny_listing(monkeypatch, queue)
    with pytest.raises(calendar.QueueUnreadable, match="^queue-unreadable:PermissionError$"):
        calendar._check_queue(env, calendar.local_now)
    with pytest.raises(maintenance.MaintenanceAbort, match="^queue-unreadable:PermissionError$"):
        maintenance._queue_files(queue)


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("recent-queue-write", "Deferred 3 nights"),
        ("queue-unreadable:PermissionError", "Deferred 3 nights: queue-unreadable"),
    ],
)
def test_queue_threshold_alert(tmp_path, monkeypatch, reason, expected):
    from brainlayer import job_alerts

    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    state = {"deferrals": {}}
    step = calendar.Step("maintenance-nightly", ("unused",), 10)
    for day in (1, 2, 3):
        calendar.finish(tmp_path, state, step, 75, dt.date(2026, 12, day), 3, reason=reason)
        assert job_alerts.active_alerts() == ({} if day < 3 else {"maintenance-light": expected})


@pytest.mark.parametrize(
    "first, fourth, fifth",
    [
        ("Deferred 3 nights", "Deferred 4 nights: queue-unreadable", "Deferred 5 nights"),
        ("BrainLayer maintenance-nightly exited 1; see its log",) * 3,
    ],
)
def test_an_open_deferral_alert_follows_each_night(tmp_path, monkeypatch, first, fourth, fifth):
    from brainlayer import job_alerts

    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    job_alerts.report("maintenance-light", first)
    state = {"deferrals": {"maintenance-light": {"date": "2026-12-03", "count": 3}}}
    step = calendar.Step("maintenance-nightly", ("unused",), 10)
    calendar.finish(tmp_path, state, step, 75, dt.date(2026, 12, 4), 3, reason="queue-unreadable:PermissionError")
    assert job_alerts.active_alerts() == {"maintenance-light": fourth}
    calendar.finish(tmp_path, state, step, 75, dt.date(2026, 12, 5), 3, reason="recent-queue-write")
    assert job_alerts.active_alerts() == {"maintenance-light": fifth}


def test_drained_queue_entry_does_not_defer(tmp_path, monkeypatch):
    entry = tmp_path / "drained.jsonl"
    entry.touch()
    stat = Path.stat

    def drained(path, *args, **kwargs):
        if path == entry:
            raise FileNotFoundError
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", drained)
    env = {"BRAINLAYER_ENV_FILE": str(tmp_path / "fixture.env"), "BRAINLAYER_QUEUE_DIR": str(tmp_path)}
    assert calendar._check_queue(env, calendar.local_now) is False


def test_launchd_queue_override_and_grace_boundary(tmp_path):
    now = dt.datetime(2026, 12, 20, 4, tzinfo=dt.UTC)
    config = tmp_path / "fixture.env"
    config.write_text(f'BRAINLAYER_QUEUE_DIR="{tmp_path}"\n')
    env = {"BRAINLAYER_ENV_FILE": str(config), "BRAINLAYER_QUEUE_DIR": str(tmp_path / "other")}
    queue = tmp_path / "published.jsonl"
    write(queue, now)
    with pytest.raises(calendar.QueueBusy):
        calendar._check_queue(env, lambda: now + dt.timedelta(seconds=179))
    calendar._check_queue(env, lambda: now + dt.timedelta(seconds=180))


@pytest.mark.parametrize("invalid", ["x", 123])
def test_bad_retry_does_not_block_other_due_jobs(request, monkeypatch, tmp_path, invalid):
    fixture = request.getfixturevalue("setup")
    request.getfixturevalue("job_app_host")
    home = fixture[0]
    upgrade_shared(fixture, monkeypatch, tmp_path, "04:00")
    now = (dt.datetime.now().astimezone() + dt.timedelta(days=8)).replace(hour=4, minute=0)
    directory = jobs.directory_for(home)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    _, entries, due = jobs.dispatch_inputs(home, directory, now)
    name = "maintenance-nightly"
    assert name in due and "backup-daily" in due
    jobs.mark(directory, entries, name, due[name], "deferred")
    ledger = directory / "job-occurrences.json"
    entries[name]["retry_at"] = invalid
    ledger.write_text(json.dumps(entries))
    assert jobs.dispatch_inputs(home, directory, now)[2] == due


def test_duplicate_queue_setting_leaves_decision_to_child_and_runs_backup(lane, monkeypatch):
    path, queue, pauses, _, _ = lane
    now = dt.datetime(2026, 12, 20, 4, tzinfo=dt.UTC)
    write(queue, now)
    config = path / "test.env"
    config.write_text(f"BRAINLAYER_QUEUE_DIR={queue.parent}\n" * 2)
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(config))
    directory = path / "calendar"
    steps = [
        calendar.Step(name, ("/usr/bin/touch", str(path / name)), 10)
        for name in ("maintenance-nightly", "backup-daily")
    ]
    assert asyncio.run(calendar.run_calendar(steps, directory, path / "logs", now_fn=lambda: now)) == 0
    assert pauses == ["pause"]
    assert all((path / step.name).exists() for step in steps)
