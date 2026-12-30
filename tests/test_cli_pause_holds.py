"""Real CLI, temporary home, no launchd or supervisor traffic."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from brainlayer import cli
from brainlayer.pause import pause_lock, pause_sentinel_state


@pytest.fixture
def control(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_SOCKET", raising=False)
    path = tmp_path / "pause.sentinel"
    commands = []
    monkeypatch.setattr(cli, "_run_launchctl", lambda args: commands.append(args) or 0)

    def run(action, *args):
        return CliRunner().invoke(cli.app, [action, "--pause-sentinel-path", str(path), *args])

    return path, commands, run


def test_independent_ends(control):
    path, _, run = control
    now = datetime.now(UTC)
    end = (now + timedelta(hours=2)).isoformat()
    path.write_text(json.dumps(dict(labels=["one"], reason="copy", expires_at=end)))
    result = run("pause", "--label", "one", "--label", "two", "--ttl-seconds", "60")
    assert result.exit_code == 0, result.output
    row = json.loads(path.read_text())
    assert row["expires_at"] == end and row["reason"] == "copy"
    assert row["labels"] == ["one", "two"]
    assert pause_sentinel_state(path, now + timedelta(minutes=2))[0]["labels"] == ["one"]
    assert run("pause", "--label", "two", "--ttl-seconds", "10800").exit_code == 0
    assert pause_sentinel_state(path, now + timedelta(minutes=130))[0]["labels"] == ["two"]


def test_selective_resume(control):
    path, commands, run = control
    path.write_text(json.dumps(dict(labels=["one", "two"], reason="copy")))
    result = run("resume", "--label", "two")
    assert result.exit_code == 0, result.output
    row = json.loads(path.read_text())
    assert row["labels"] == ["one"] and row["reason"] == "copy" and "expires_at" not in row
    assert [Path(cmd[-1]).name for cmd in commands if cmd[1] == "bootstrap"] == ["two.plist"]
    commands.clear()
    assert run("resume", "--label", "missing").exit_code != 0
    assert not commands and path.exists()


@pytest.mark.parametrize("interrupted", [False, True])
def test_resume_saves_each_verified_job_before_trying_the_next(control, monkeypatch, interrupted):
    path, _, run = control
    watch, drain, last = "com.brainlayer.watch", "com.brainlayer.drain", "com.brainlayer.health-check"
    # The old sentinel has neither a deadline nor a per-job map.
    path.write_text(json.dumps({"labels": [watch, drain, last], "reason": "copy"}))
    attempted = []
    loaded = set()
    before_drain = []

    def service(args):
        label = Path(args[-1]).name.removesuffix(".plist")
        if args[1] == "bootstrap":
            attempted.append(label)
            if label == drain:
                before_drain.extend(json.loads(path.read_text())["labels"])
                if interrupted:
                    raise OSError("interrupted")
            else:
                loaded.add(label)
        return 113 if args[1] == "print" and label not in loaded else 0

    monkeypatch.setattr(cli, "_run_launchctl", service)
    reply = run("resume")
    message = "interrupted" if interrupted else f"failed to resume launchd label {drain}"
    assert reply.exit_code == 1 and message in reply.output
    assert attempted == ([watch, drain] if interrupted else [watch, drain, last])
    assert before_drain == [drain, last]
    remaining = [drain, last] if interrupted else [drain]
    assert json.loads(path.read_text()) == {
        "labels": remaining,
        "label_expires_at": dict.fromkeys(remaining),
        "reason": "copy",
    }


@pytest.fixture
def health_tick(control, tmp_path, monkeypatch):
    from brainlayer import health_check as health
    from tests.test_stability_health_check import _make_db, _ok_canary

    path, commands, _ = control
    monkeypatch.setattr(health, "_emit_heal_event", lambda event: None)
    monkeypatch.setattr("brainlayer.health_facts.collect_facts", lambda *args: (None, {}))
    monkeypatch.setattr("brainlayer.health_verdict.evaluate", lambda *args, **kwargs: SimpleNamespace(state={}))
    config = health.HealthCheckConfig(
        db_path=tmp_path / "fixture.db",
        state_path=tmp_path / "health.json",
        pause_sentinel_path=path,
        socket_path=tmp_path / "unused.sock",
        job_opt_path=None,
        source_jsonl_globs=[],
        heal=True,
        heal_min_consecutive_failures=1,
    )
    _make_db(config.db_path, total=1, vector_rows=1)
    down = set()

    def service(args):
        commands.append(args)
        label = Path(args[-1]).name.removesuffix(".plist")
        if args[1] == "bootout":
            down.add(label)
        if args[1] in {"bootstrap", "kickstart"}:
            down.discard(label)
        return CompletedProcess(args, 113 if args[1] == "print" and label in down else 0, "", "")

    monkeypatch.setattr(cli, "_run_launchctl", service)

    def tick(during_search=lambda: None, runner=service, clock=lambda: datetime.now(UTC)):
        def canary(*args):
            during_search()
            return _ok_canary(*args)

        return health.run_health_check(
            config, ps_output_fn=lambda: "", socket_request_fn=canary, command_runner=runner, now_fn=clock
        )

    return config, down, service, tick


def test_health_respects_pause_completed_during_search(control, health_tick):
    path, commands, _ = control
    config, down, _, tick = health_tick
    held = {config.watch_label, config.hotlane_label}

    def during_search():
        with pause_lock(path, blocking=False):
            pass  # The search may take seconds and must not own this lock.
        cli.pause_command(sorted(held), path, 3600)
        assert down == held
        commands.clear()

    result = tick(during_search)
    assert result.canary_ok and set(pause_sentinel_state(path)[0]["labels"]) == held
    assert down == held
    assert not any(args[1] in {"bootout", "bootstrap", "kickstart"} for args in commands)
    assert "watch_unloaded" not in {issue.code for issue in result.issues}


def test_health_rechecks_after_probes_and_before_retry(control, health_tick):
    path, commands, _ = control
    config, down, service, tick = health_tick
    down.add(config.watch_label)
    config.state_path.write_text(json.dumps({"heal_failures": {f"{config.watch_label}:watch_unloaded": 2}}))
    held = []

    def runner(args):
        response = service(args)
        if args[1] == "print" and Path(args[-1]).name in {config.watch_label, config.hotlane_label}:
            held.append(Path(args[-1]).name)
            path.write_text(json.dumps({"labels": held}))
        return response

    result = tick(runner=runner)
    assert set(held) == {config.watch_label, config.hotlane_label}
    assert not any(args[1] in {"bootout", "bootstrap", "kickstart"} for args in commands)
    assert not any(action.startswith("heal_escalation:") for action in result.actions)


def test_health_defers_busy_pause_lock_without_spending_retry(control, health_tick):
    path, commands, _ = control
    config, down, _, tick = health_tick
    down.add(config.watch_label)
    config.heal_circuit_breaker_limit = 2
    with pause_lock(path):
        result = tick()
        assert not any(args[1] in {"bootout", "bootstrap", "kickstart"} for args in commands)
        for label in (config.watch_label, config.hotlane_label):
            assert any(label in action and "pause_lock_busy" in action for action in result.actions)
    retry = tick()
    assert f"bootstrap:{config.watch_label}" in retry.actions
    assert f"kickstart:{config.hotlane_label}" in retry.actions


def test_health_holds_lock_only_through_revival_and_uses_current_time(control, health_tick):
    path, _, _ = control
    config, down, service, tick = health_tick
    now = datetime(2026, 12, 1, tzinfo=UTC)
    down.add(config.watch_label)
    path.write_text(json.dumps({"labels": [config.watch_label, config.hotlane_label], "expires_at": now.isoformat()}))
    started = []

    def during_search():
        nonlocal now
        now += timedelta(seconds=1)

    def runner(args):
        if args[1] in {"bootstrap", "kickstart"}:
            with pytest.raises(BlockingIOError), pause_lock(path, blocking=False):
                pass
            started.append(args[1])
        return service(args)

    tick(during_search, runner, lambda: now)
    assert started == ["bootstrap", "kickstart"]
    with pause_lock(path, blocking=False):
        pass


def test_health_recovery_rechecks_pause_after_discovering_dead_owner(control, health_tick, monkeypatch):
    path, commands, _ = control
    config, down, service, tick = health_tick
    down.add(config.watch_label)
    marker = path.with_name("fleet-watchdog-hold.json")
    marker.write_text(json.dumps({"pid": 12345, "pid_start_time": "old", "jobs": ["watch"], "operator_disabled": True}))
    monkeypatch.setattr("brainlayer.maintenance._pid_is_alive", lambda pid: False)

    def runner(args):
        if args[1] == "print-disabled":
            path.write_text(json.dumps({"labels": [config.watch_label]}))
        return service(args)

    tick(runner=runner)
    assert config.watch_label in down
    assert not any(args[1] == "bootstrap" for args in commands)


def test_health_rechecks_pause_before_lifecycle_restart(control, health_tick, tmp_path):
    from tests.test_job_lifecycle_health import FakeCommands, _setup

    path, _, _ = control
    config, _, service, tick = health_tick
    old, current, config.job_opt_path = _setup(tmp_path, ("drain", {"KeepAlive": True}))
    config.job_plist_dir = tmp_path
    fake = FakeCommands(current, old)

    def runner(args):
        if args[:2] == ["lsof", "-p"]:
            path.write_text(json.dumps({"labels": [config.drain_label]}))
            return fake(args)
        if args[0] == "launchctl" and args[-1].endswith(config.drain_label):
            return fake(args)
        return service(args)

    result = tick(runner=runner)
    assert path.exists()
    assert not any(args[1] == "kickstart" for args in fake.commands)
    state = json.loads(config.state_path.read_text())["job_lifecycle"]
    assert not state.get(config.drain_label, {}).get("attempts")
    assert not any(action.startswith("kickstart_failed:") for action in result.actions)


def test_health_never_resumes_a_supervisor_pause_during_bootstrap(control, health_tick, tmp_path, monkeypatch):
    from brainlayer.supervisor_adapters import SupervisorCommands

    path, _, _ = control
    config, _, service, tick = health_tick
    client = SupervisorCommands(tmp_path / "unused.sock", service, pause_path=path)
    state = {"configured": True, "paused": False, "pid": None, "starts": 1, "exit_timeout": 1}
    states = {name: dict(state, pid=7) for name in client.aliases.values()}
    states["watch"] = state
    mutations = []

    def request(action="status", component="*", **kwargs):
        if action != "status":
            mutations.append((action, component))
        return {name: part.copy() for name, part in states.items()}

    def fallback(args):
        if args[1] == "print-disabled":
            # The supervisor accepted a pause after status was sampled.
            state["paused"] = True
        return service(args)

    client.fallback = fallback
    monkeypatch.setattr(client, "request", request)
    tick(runner=client)
    assert state["paused"]
    assert not any(component == "watch" for _, component in mutations)


@pytest.mark.parametrize("action", ["pause", "resume"])
@pytest.mark.parametrize("raw", [b"{", b"{}", b'{"labels":[1]}', b'{"labels":["one"],"expires_at":"?"}', b"\xff"])
def test_bad_hold_survives(control, raw, action):
    path, commands, run = control
    path.write_bytes(raw)
    result = run(action, *(["--label", "two"] if action == "pause" else []))
    assert result.exit_code != 0 and "sentinel" in result.output
    assert path.read_bytes() == raw and not commands


def test_supervised_batch(control, tmp_path):
    path, commands, run = control
    journal = tmp_path / ".local/share/brainlayer/supervisor/migration.json"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"phase":"migrated"}')
    journal.chmod(0o600)
    result = run("pause", "--label", "one", "--label", "com.brainlayer.watch")
    assert result.exit_code != 0 and "NOT paused: one, com.brainlayer.watch" in result.output
    assert "has no end" in result.output
    assert "control.sock" in result.output and "watch" in result.output
    assert not commands and not path.exists()


def test_atomic_expired_replacement(control, monkeypatch):
    path, _, run = control
    original = '{"labels":["old"],"expires_at":"2000-01-01T00:00:00Z"}'
    path.write_text(original)
    replace = os.replace
    observed = []

    def observe(src, dst):
        if dst == path:
            assert path.read_text() == original and path.parent == Path(src).parent
            observed.append(json.loads(Path(src).read_text())["labels"])
        replace(src, dst)

    monkeypatch.setattr(os, "replace", observe)
    result = run("pause", "--label", "new")
    assert result.exit_code == 0, result.output
    assert observed == [["new"]]


def test_simultaneous_pauses(control, monkeypatch):
    path, _, _ = control
    first, release, second = Event(), Event(), Event()

    def launch(args):
        if args[-1].endswith("/one"):
            first.set()
            assert release.wait(5)
        else:
            second.set()
        return 0

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    a, b = [Thread(target=cli.pause_command, args=([name], path, 60)) for name in ("one", "two")]
    a.start()
    try:
        assert first.wait(5)
        b.start()
        assert not second.wait(0.2)
    finally:
        release.set()
        a.join(5)
        b.join(5)
    assert second.is_set() and json.loads(path.read_text())["labels"] == ["one", "two"]


def test_repeat_skips_unloaded_job_and_reports_other_failures(control, monkeypatch):
    path, commands, run = control
    path.write_text('{"labels":["already-down"]}')

    def launch(args):
        commands.append(args)
        if args[-1].endswith("/already-down"):
            return 113
        return 1 if args[-1].endswith("/failed") else 0

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    result = run("pause", "--label", "already-down", "--label", "failed", "--label", "new")
    assert result.exit_code == 1 and "failed" in result.output
    assert [Path(cmd[-1]).name for cmd in commands if cmd[1] == "bootout"] == ["failed", "new"]
    assert json.loads(path.read_text())["labels"] == ["already-down", "failed", "new"]


@pytest.mark.parametrize("bootout", [3, 113])
def test_pausing_a_job_that_is_already_down_succeeds(control, monkeypatch, bootout):
    path, commands, run = control

    def launch(args):
        commands.append(args[1])
        return bootout if args[1] == "bootout" else 113

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    result = run("pause", "--label", "down")
    assert result.exit_code == 0, result.output
    assert commands == ["bootout", "print"]
    assert json.loads(path.read_text())["labels"] == ["down"]


def test_a_shorter_pause_says_which_end_applies(control):
    path, _, run = control
    end = (datetime.now(UTC) + timedelta(hours=9)).replace(microsecond=0).isoformat()
    path.write_text(json.dumps(dict(labels=["one"], expires_at=end)))
    result = run("pause", "--label", "one", "--ttl-seconds", "60")
    assert result.exit_code == 0 and f"until={end}" in result.output


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_refuse_dangling_sentinel(control, action):
    path, commands, run = control
    missing = path.with_name("missing")
    path.symlink_to(missing)
    result = run(action, *(["--label", "two"] if action == "pause" else []))
    assert result.exit_code != 0 and "sentinel" in result.output
    assert path.is_symlink() and not missing.exists() and not commands
