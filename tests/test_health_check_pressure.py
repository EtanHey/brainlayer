import fcntl
import json
import os
import subprocess
from pathlib import Path

import pytest

import brainlayer.health_check as health
from tests.test_stability_health_check import _clock_at, _make_db, _ok_canary, _ps_output_stub


@pytest.mark.parametrize("live_socket", [True, False])
def test_canary_timeout_recycles_only_helper_when_daemon_answers(tmp_path, monkeypatch, live_socket):
    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    commands = []
    child = "456 123 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-123.sock"
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: live_socket, raising=False)

    def runner(args):
        commands.append(args)
        output = ""
        if args[:2] == ["launchctl", "print"]:
            output = "pid = 123"
        elif args[:2] == ["ps", "-o"]:
            output = "S"
        elif args[0] == "ps":
            output = child
        return subprocess.CompletedProcess(args, 0, output, "")

    def timeout(*_):
        raise TimeoutError("socket read timed out")

    config = health.HealthCheckConfig(db_path=db, state_path=tmp_path / "state", heal=True)
    for minute in (25, 30):
        result = health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=timeout,
            command_runner=runner,
            now_fn=_clock_at(minute),
        )
    daemon_restarts = [a for a in result.actions if a == "kickstart:com.brainlayer.brainbar-daemon"]
    if live_socket:
        assert "recycle_helper:456" in result.actions
        assert ["kill", "-TERM", "456"] in commands
        assert not daemon_restarts
    else:
        assert daemon_restarts
        assert not any(a[0] == "kill" for a in commands)


@pytest.mark.parametrize(
    "rows",
    [
        "456 999 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-123.sock",
        "456 123 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-999.sock",
        "456 123 /python -m other --socket-path /tmp/brainbar-hybrid-123.sock",
        "",
    ],
)
def test_helper_identity_mismatch_never_signals_or_restarts(rows, monkeypatch):
    monkeypatch.setattr(health, "_launchd_process_state", lambda *_: (123, "S"))
    commands = []

    def runner(args):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, rows, "")

    assert health._recycle_hybrid_helper("daemon", runner).startswith("recycle_helper_skipped:")
    assert all(args[0] == "ps" for args in commands)


@pytest.mark.parametrize(
    "response,expected",
    [
        ({"id": 2, "result": {}}, True),
        ({"id": 1, "result": {}}, False),
        ({"id": 2, "error": {}}, False),
        ([], False),
    ],
)
def test_ping_requires_matching_success_response(monkeypatch, tmp_path, response, expected):
    monkeypatch.setattr(health, "_brainbar_request", lambda *_: response)
    assert health._brainbar_answers_ping(tmp_path / "socket", 10) is expected


@pytest.mark.parametrize("change", ["child_changed", "daemon_changed", "child_not_unique"])
def test_revalidation_changes_never_signal(change, monkeypatch):
    child = "456 123 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-123.sock"
    states = iter([(123, "S"), (999, "S") if change == "daemon_changed" else (123, "S")])
    monkeypatch.setattr(health, "_launchd_process_state", lambda *_: next(states))
    commands = []

    def runner(args):
        commands.append(args)
        output = child
        if change == "child_not_unique":
            output += "\n" + child.replace("456", "457")
        if change == "child_changed" and args[1] == "-p":
            output = child.replace("456 123", "456 999")
        return subprocess.CompletedProcess(args, 0, output, "")

    assert health._recycle_hybrid_helper("daemon", runner) == f"recycle_helper_skipped:{change}"
    assert all(args[0] == "ps" for args in commands)


def test_slow_alive_ping_uses_canary_budget_and_only_recycles_helper(tmp_path, monkeypatch):
    import socket
    import threading
    import time

    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    monkeypatch.chdir(tmp_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind("ping.sock")
    server.listen(1)
    server.settimeout(5)
    elapsed = []
    errors = []

    def slow_daemon():
        try:
            with server.accept()[0] as conn:
                conn.settimeout(5)
                request = json.loads(conn.recv(4096))
                assert request["method"] == "ping"
                start = time.monotonic()
                threading.Event().wait(2.2)
                elapsed.append(time.monotonic() - start)
                conn.sendall(b'{"jsonrpc":"2.0","id":2,"result":{}}\n')
        except Exception as exc:
            errors.append(exc)
        finally:
            server.close()

    commands = []
    child = "456 123 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-123.sock"

    def runner(args):
        commands.append(args)
        output = ""
        if args[:2] == ["launchctl", "print"]:
            output = "pid = 123"
        elif args[:2] == ["ps", "-o"]:
            output = "S"
        elif args[0] == "ps":
            output = child
        return subprocess.CompletedProcess(args, 0, output, "")

    def timeout(*_):
        raise TimeoutError("canary timed out")

    config = health.HealthCheckConfig(
        db_path=db,
        state_path=tmp_path / "state",
        socket_path=Path("ping.sock"),
        heal=True,
        heal_min_consecutive_failures=1,
    )
    # Observe the actual socket budget; do not replace the ping with a constant.
    budgets = []
    request_fn = health._brainbar_request

    def observe(path, request, budget):
        budgets.append(budget)
        return request_fn(path, request, budget)

    monkeypatch.setattr(health, "_brainbar_request", observe)
    worker = threading.Thread(target=slow_daemon)
    worker.start()
    try:
        result = health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=timeout,
            command_runner=runner,
            now_fn=_clock_at(25),
        )
    finally:
        worker.join(6)
    assert not worker.is_alive() and not errors
    assert 2 < elapsed[0] < config.socket_timeout_seconds
    assert budgets == [config.socket_timeout_seconds]
    assert "recycle_helper:456" in result.actions
    assert "kickstart:com.brainlayer.brainbar-daemon" not in result.actions


# --- Heal gate: a failing search canary never restarts BrainBar while the Mac is under memory
# pressure. Four kickstarts on 21-22 Nov (all before #1850) restarted it inside overload episodes,
# dropped every in-flight request, forced a cold ~2.7 GB helper reload, and cured nothing.

DAEMON = "com.brainlayer.brainbar-daemon"
PRESSURE_KEY = "kern.memorystatus_vm_pressure_level"


def _retrieval_error(*_):
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": "Error: search failed"}], "isError": True},
    }


def _closed_without_response(*_):
    raise RuntimeError("BrainBar socket closed without response")


def _timed_out(*_):
    raise TimeoutError("timed out")


HELPER = "456 123 /python -m brainlayer.brainbar_hybrid_helper --socket-path /tmp/brainbar-hybrid-123.sock"


def _gate_runner(commands, *, pressure=None, state="S", child=""):
    """Fake launchctl/ps/sysctl: the daemon is pid 123 in ``state`` with ``child`` as its process
    rows; ``pressure`` is the sysctl answer."""

    def runner(args):
        commands.append(args)
        if args[-1] == PRESSURE_KEY:
            if isinstance(pressure, BaseException):
                raise pressure
            if isinstance(pressure, subprocess.CompletedProcess):
                return pressure
            return subprocess.CompletedProcess(args, 0, f"{pressure}\n", "")
        output = ""
        if args[:2] == ["launchctl", "print"]:
            output = "pid = 123"
        elif args[:2] == ["ps", "-o"]:
            output = state
        elif args[0] == "ps":
            output = child
        return subprocess.CompletedProcess(args, 0, output, "")

    return runner


def _heal_once(tmp_path, monkeypatch, *, canary, ping_ok, runner):
    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    events = []
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: ping_ok)
    monkeypatch.setattr(health, "_emit_heal_event", events.append)
    config = health.HealthCheckConfig(
        db_path=db, state_path=tmp_path / "state", heal=True, heal_min_consecutive_failures=1
    )
    result = health.run_health_check(
        config,
        ps_output_fn=_ps_output_stub(""),
        socket_request_fn=canary,
        command_runner=runner,
        now_fn=_clock_at(25),
    )
    assert "brain_search_canary_failed" in [issue.code for issue in result.issues]
    return result, events


def _kickstarts(commands):
    return [args for args in commands if args[:3] == ["launchctl", "kickstart", "-k"]]


def _daemon_kickstarts(commands):
    return [args for args in _kickstarts(commands) if args[-1].endswith(f"/{DAEMON}")]


def _sysctl_reads(commands):
    return [args for args in commands if args[-1] == PRESSURE_KEY]


# Every canary failure the heal may restart for: everything except #1850's "timeout + ping ok".
RESTARTABLE_FAILURES = [
    pytest.param(_timed_out, False, id="timeout-no-ping"),
    pytest.param(_retrieval_error, False, id="error-no-ping"),
    pytest.param(_retrieval_error, True, id="error-ping-ok"),
    pytest.param(_closed_without_response, True, id="closed-ping-ok"),
]


@pytest.mark.parametrize("level", [2, 4])
@pytest.mark.parametrize("canary,ping_ok", RESTARTABLE_FAILURES)
def test_canary_failure_under_memory_pressure_backs_off_instead_of_restarting(
    tmp_path, monkeypatch, canary, ping_ok, level
):
    commands = []
    result, events = _heal_once(
        tmp_path, monkeypatch, canary=canary, ping_ok=ping_ok, runner=_gate_runner(commands, pressure=level)
    )
    assert not _daemon_kickstarts(commands)
    assert f"kickstart:{DAEMON}" not in result.actions
    assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:pressure={level}" in result.actions
    assert len(_sysctl_reads(commands)) == 1
    [backoff] = [event for event in events if event["_type"] == "heal_backoff"]
    assert backoff["memory_pressure_level"] == level
    assert backoff["ping_ok"] is ping_ok


@pytest.mark.parametrize("canary,ping_ok", RESTARTABLE_FAILURES)
def test_canary_failure_on_a_calm_mac_still_restarts_the_daemon(tmp_path, monkeypatch, canary, ping_ok):
    commands = []
    result, _ = _heal_once(
        tmp_path, monkeypatch, canary=canary, ping_ok=ping_ok, runner=_gate_runner(commands, pressure=1)
    )
    assert f"kickstart:{DAEMON}" in result.actions
    assert len(_daemon_kickstarts(commands)) == 1
    assert not [action for action in result.actions if action.startswith("heal_backoff:")]


@pytest.mark.parametrize("level", [2, 4])
def test_canary_heal_timeout_with_live_ping_holds_helper_under_pressure(tmp_path, monkeypatch, level):
    commands = []
    result, _ = _heal_once(
        tmp_path,
        monkeypatch,
        canary=_timed_out,
        ping_ok=True,
        runner=_gate_runner(commands, pressure=level, child=HELPER),
    )
    assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:pressure={level}" in result.actions
    assert "recycle_helper:456" not in result.actions
    assert not any(args[0] == "kill" for args in commands)
    assert not _daemon_kickstarts(commands)
    assert len(_sysctl_reads(commands)) == 1


@pytest.mark.parametrize("ping_ok", [True, False])
def test_canary_heal_calm_timeout_logs_pressure_and_ping(tmp_path, monkeypatch, ping_ok):
    from io import StringIO

    commands = []
    log = StringIO()
    with health.health_event_logging(log):
        result, _ = _heal_once(
            tmp_path,
            monkeypatch,
            canary=_timed_out,
            ping_ok=ping_ok,
            runner=_gate_runner(commands, pressure=1, child=HELPER),
        )
    expected = "recycle_helper:456" if ping_ok else f"kickstart:{DAEMON}"
    assert expected in result.actions
    assert len(_sysctl_reads(commands)) == 1
    if ping_ok:
        assert not _daemon_kickstarts(commands)
    else:
        assert not any(args[0] == "kill" for args in commands)
    [line] = [line for line in log.getvalue().splitlines() if f"heal action label={DAEMON}" in line]
    assert "memory_pressure_level=1" in line
    assert f"ping_ok={ping_ok}" in line


def test_canary_heal_cli_default_reaches_ping_with_ten_second_budget(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from brainlayer.cli import app

    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    monkeypatch.setenv(health.HEAL_MIN_CONSECUTIVE_FAILURES_ENV, "1")
    budgets = []
    commands = []

    def ping(path, request, budget):
        assert request["method"] == "ping"
        budgets.append(budget)
        return {"id": 2, "result": {}}

    monkeypatch.setattr(health, "_brainbar_request", ping)
    monkeypatch.setattr(health, "_emit_heal_event", lambda _: None)
    run = health.run_health_check

    def injected_run(config):
        return run(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=_timed_out,
            command_runner=_gate_runner(commands, pressure=1, child=HELPER),
            now_fn=_clock_at(25),
        )

    monkeypatch.setattr(health, "run_health_check", injected_run)
    result = CliRunner().invoke(
        app, ["health-check", "--db", str(db), "--state-path", str(tmp_path / "state"), "--heal", "--json"]
    )
    assert result.exit_code == 1, result.output
    assert "recycle_helper:456" in json.loads(result.stdout)["actions"]
    assert budgets == [health.HYBRID_SEARCH_BUDGET_SECONDS + health.CANARY_FALLBACK_AND_MARGIN_SECONDS]


@pytest.mark.parametrize(
    "pressure,reason",
    [
        (OSError("sysctl missing"), "OSError"),
        (subprocess.CompletedProcess(["sysctl"], 1, "", "unknown oid"), "rc=1"),
        (subprocess.CompletedProcess(["sysctl"], 0, "warn\n", ""), "unparsed"),
    ],
    ids=["raises", "nonzero", "garbage"],
)
@pytest.mark.parametrize("ping_ok", [True, False])
def test_unreadable_pressure_keeps_recovery_and_says_so(tmp_path, monkeypatch, pressure, reason, ping_ok):
    commands = []
    result, _ = _heal_once(
        tmp_path,
        monkeypatch,
        canary=_timed_out,
        ping_ok=ping_ok,
        runner=_gate_runner(commands, pressure=pressure, child=HELPER),
    )
    expected = "recycle_helper:456" if ping_ok else f"kickstart:{DAEMON}"
    assert expected in result.actions
    assert len(_daemon_kickstarts(commands)) == (0 if ping_ok else 1)
    assert f"heal_pressure_unavailable:{DAEMON}:brain_search_canary_failed:{reason}" in result.actions


def test_uninterruptible_daemon_keeps_its_state_backoff_under_pressure(tmp_path, monkeypatch):
    commands = []
    result, _ = _heal_once(
        tmp_path, monkeypatch, canary=_timed_out, ping_ok=False, runner=_gate_runner(commands, pressure=2, state="U")
    )
    assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:pid=123:state=U" in result.actions
    assert not [action for action in result.actions if "pressure=" in action]
    assert not _daemon_kickstarts(commands)


def test_other_labels_still_restart_under_memory_pressure(tmp_path):
    db = tmp_path / "brain.db"
    _make_db(db, total=4, vector_rows=3)
    commands = []
    result = health.run_health_check(
        health.HealthCheckConfig(db_path=db, state_path=tmp_path / "state", heal=True, heal_min_consecutive_failures=1),
        ps_output_fn=_ps_output_stub(
            "123 /usr/bin/python scripts/hotlane_brainbar_daemon.py --interval 1 --backlog-batch 0\n"
        ),
        socket_request_fn=_ok_canary,
        command_runner=_gate_runner(commands, pressure=4),
        now_fn=_clock_at(25),
    )
    assert "hotlane_backlog_disabled" in [issue.code for issue in result.issues]
    assert [args[-1].rsplit("/", 1)[-1] for args in _kickstarts(commands)] == ["com.brainlayer.hotlane-brainbar"]
    assert not _sysctl_reads(commands)


@pytest.fixture
def heal_episode(tmp_path, monkeypatch):
    assert Path(health.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    db = tmp_path / "brain.db"
    _make_db(db, total=3, vector_rows=3)
    events = []
    commands = []
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: False)
    monkeypatch.setattr(health, "_emit_heal_event", events.append)

    def tick(*, pressure=1, state="S", threshold=2, canary=_retrieval_error):
        config = health.HealthCheckConfig(
            db_path=db,
            state_path=tmp_path / "state",
            heal=True,
            heal_min_consecutive_failures=threshold,
        )
        return health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=canary,
            command_runner=_gate_runner(commands, pressure=pressure, state=state),
            now_fn=_clock_at(25),
        )

    return tick, commands, events


@pytest.mark.parametrize("hold", [{"pressure": 2}, {"state": "U"}], ids=["pressure", "state-U"])
@pytest.mark.parametrize("threshold", [1, 2])
def test_deliberate_holds_never_exhaust_breaker(heal_episode, hold, threshold):
    tick, commands, events = heal_episode
    results = [tick(**hold, threshold=threshold) for _ in range(5)]
    assert not any(action.startswith(f"heal_escalation:{DAEMON}:") for result in results for action in result.actions)
    assert all(any(action.startswith("heal_backoff:") for action in result.actions) for result in results[1:])
    assert not _daemon_kickstarts(commands)
    assert not any(event["_type"] == "heal_escalation" and event["label"] == DAEMON for event in events)


@pytest.mark.parametrize("hold", [{"pressure": 2}, {"state": "U"}], ids=["pressure", "state-U"])
def test_cleared_hold_allows_next_failing_tick_to_heal(heal_episode, hold):
    tick, commands, _ = heal_episode
    for _ in range(5):
        tick(**hold)
    result = tick()
    assert f"kickstart:{DAEMON}" in result.actions
    assert len(_daemon_kickstarts(commands)) == 1


def test_update_custody_and_pressure_holds_preserve_breaker_until_heal(heal_episode, tmp_path, monkeypatch):
    tick, commands, events = heal_episode
    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(tmp_path))
    key = health._heal_key(DAEMON, "brain_search_canary_failed")
    tick()

    def assert_deferred(result):
        saved = json.loads((tmp_path / "state").read_text())
        assert saved["heal_failures"][key] == 1
        assert key not in saved["heal_tripped"]
        assert not any(action.startswith(f"heal_escalation:{DAEMON}:") for action in result.actions)
        assert not _daemon_kickstarts(commands)

    with (tmp_path / "update-custody.lock").open("a") as updater:
        fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(5):
            assert_deferred(tick(pressure=2))
    for _ in range(5):
        result = tick(pressure=2)
        assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:pressure=2" in result.actions
        assert_deferred(result)

    result = tick()
    assert f"kickstart:{DAEMON}" in result.actions
    assert len(_daemon_kickstarts(commands)) == 1
    assert json.loads((tmp_path / "state").read_text())["heal_failures"][key] == 2
    assert not any(event["_type"] == "heal_escalation" and event["label"] == DAEMON for event in events)


def test_real_heals_still_escalate_once_per_episode(heal_episode):
    tick, commands, events = heal_episode
    results = [tick() for _ in range(5)]
    assert len(_daemon_kickstarts(commands)) == 1
    assert sum(action.startswith(f"heal_escalation:{DAEMON}:") for result in results for action in result.actions) == 1
    assert len([event for event in events if event["_type"] == "heal_escalation" and event["label"] == DAEMON]) == 1
    tick(canary=_ok_canary)
    assert not tick().actions
    assert f"kickstart:{DAEMON}" in tick().actions


@pytest.mark.parametrize("hold", [{"pressure": 2}, {"state": "U"}], ids=["pressure", "state-U"])
def test_hold_after_real_heal_preserves_remaining_breaker_budget(heal_episode, hold):
    tick, commands, events = heal_episode
    tick()
    tick()
    for _ in range(4):
        result = tick(**hold)
        assert any(action.startswith("heal_backoff:") for action in result.actions)
    assert not any(event["_type"] == "heal_escalation" and event["label"] == DAEMON for event in events)
    assert f"heal_escalation:{DAEMON}:brain_search_canary_failed" in tick().actions
    assert len(_daemon_kickstarts(commands)) == 1


def test_missing_store_holds_restart_until_restored(tmp_path, monkeypatch):
    db = tmp_path / "brain.db"
    commands = []
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: True)
    monkeypatch.setattr(health, "_emit_heal_event", lambda *_: None)
    config = health.HealthCheckConfig(
        db_path=db, state_path=tmp_path / "state", heal=True, heal_min_consecutive_failures=2
    )

    def check():
        return health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=_retrieval_error,
            command_runner=_gate_runner(commands, pressure=1),
            now_fn=_clock_at(25),
        )

    first = check()
    assert json.loads(config.state_path.read_text())["verdict"]["checks"]["search"]["state"] == "red"
    second = check()
    assert json.loads(config.state_path.read_text())["verdict"]["checks"]["search"]["state"] == "red"
    assert not _daemon_kickstarts(commands)
    assert not db.exists()
    for result in (first, second):
        assert result.canary_ok is False
        issue = next(i for i in result.issues if i.code == "brain_search_canary_failed")
        assert issue.severity == "critical"
        assert (
            "the store file is missing; BrainBar is not restarted, because it would start an empty one" in issue.message
        )
    assert any("store_missing" in action for action in second.actions)
    _make_db(db, total=3, vector_rows=3)
    check()
    assert len(_daemon_kickstarts(commands)) == 1


@pytest.mark.parametrize("missing", [True, False])
def test_timeout_breaker_with_and_without_store(tmp_path, monkeypatch, missing):
    db = tmp_path / "brain.db"
    if not missing:
        _make_db(db, total=3, vector_rows=3)
    commands = []
    events = []
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: True)
    monkeypatch.setattr(health, "_emit_heal_event", events.append)
    config = health.HealthCheckConfig(
        db_path=db, state_path=tmp_path / "state", heal=True, heal_min_consecutive_failures=2
    )

    def tick():
        return health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=_timed_out,
            command_runner=_gate_runner(commands, pressure=1, child=HELPER),
            now_fn=_clock_at(25),
        ).actions

    rounds = [tick() for _ in range(5)]
    key = health._heal_key(DAEMON, "brain_search_canary_failed")
    saved = json.loads(config.state_path.read_text())
    assert not _daemon_kickstarts(commands)
    kills = commands.count(["kill", "-TERM", "456"])
    if missing:
        assert kills == 0
        assert saved["heal_failures"][key] == 1
        assert key not in saved["heal_tripped"]
        hold = f"heal_backoff:{DAEMON}:brain_search_canary_failed:store_missing"
        assert all(hold in actions for actions in rounds[1:])
        assert sum(event.get("reason") == "store_missing" for event in events) == 4
        _make_db(db, total=3, vector_rows=3)
        assert "recycle_helper:456" in tick()
    else:
        assert kills == 1
        assert "recycle_helper:456" in rounds[1]
        assert f"heal_escalation:{DAEMON}:brain_search_canary_failed" in rounds[2]
        assert key in saved["heal_tripped"]


def _store_ticks(tmp_path, monkeypatch, commands):
    db = tmp_path / "store" / "brain.db"
    db.parent.mkdir()
    monkeypatch.setattr(health, "_brainbar_answers_ping", lambda *_: True)
    monkeypatch.setattr(health, "_emit_heal_event", lambda _event: None)
    config = health.HealthCheckConfig(
        db_path=db,
        state_path=tmp_path / "state",
        queue_dir=tmp_path / "queue",
        drain_health_path=tmp_path / "drain.json",
        heal=True,
        heal_min_consecutive_failures=2,
    )

    def tick(request=_timed_out):
        actions = health.run_health_check(
            config,
            ps_output_fn=_ps_output_stub(""),
            socket_request_fn=request,
            command_runner=_gate_runner(commands, pressure=1, child=HELPER),
            now_fn=_clock_at(25),
        ).actions
        return actions, json.loads(config.state_path.read_text())

    return db, tick


@pytest.mark.parametrize("request_fn", [_timed_out, _retrieval_error])
def test_an_old_trip_does_not_restart_brainbar_once_the_store_is_missing(tmp_path, monkeypatch, request_fn):
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    key = health._heal_key(DAEMON, "brain_search_canary_failed")
    _make_db(db, total=3, vector_rows=3)
    for _ in range(3):
        _, state = tick(request_fn)
    assert key in state["heal_tripped"]
    _, state = tick(request_fn)  # Keep the same failure episode open until the store disappears.
    assert key in state["heal_tripped"]
    db.unlink()
    commands.clear()
    rounds = [tick(request_fn) for _ in range(4)]
    assert not _kickstarts(commands) and ["kill", "-TERM", "456"] not in commands
    assert all(key not in state["heal_tripped"] for _, state in rounds)
    hold = f"heal_backoff:{DAEMON}:brain_search_canary_failed:store_missing"
    assert all(hold in actions for actions, _ in rounds[1:])
    _make_db(db, total=3, vector_rows=3)
    tick(request_fn)
    assert _daemon_kickstarts(commands) or ["kill", "-TERM", "456"] in commands


def test_a_repair_before_the_absence_does_not_spend_the_one_after_it(tmp_path, monkeypatch):
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    _make_db(db, total=3, vector_rows=3)
    tick(), tick()
    assert commands.count(["kill", "-TERM", "456"]) == 1
    db.unlink()
    tick(), tick(), tick()
    _make_db(db, total=3, vector_rows=3)
    actions, _ = tick()
    assert "recycle_helper:456" in actions
    assert commands.count(["kill", "-TERM", "456"]) == 2


def test_the_drain_is_not_restarted_while_the_store_is_missing(tmp_path, monkeypatch):
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "a.jsonl").write_text('{"kind":"store","content":"invented"}\n')
    (tmp_path / "drain.json").write_text(json.dumps({"drained_total": 7, "updated_at": _clock_at(25)().isoformat()}))
    drain = "com.brainlayer.drain"
    for _ in range(6):
        actions, state = tick()
    assert not [command for command in _kickstarts(commands) if command[-1].endswith(drain)]
    assert f"heal_backoff:{drain}:drain_no_progress:store_missing" in actions
    assert not [key for key in state["heal_tripped"] if drain in key]


def test_missing_store_resets_only_dependent_breaker_during_update(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(tmp_path))
    monkeypatch.setattr(health, "_emit_heal_event", lambda *_: None)
    config = health.HealthCheckConfig(db_path=tmp_path / "absent", heal=True, heal_min_consecutive_failures=2)
    canary, other = "brain_search_canary_failed", "brainbar_unloaded"
    keys = [health._heal_key(DAEMON, code) for code in (canary, other)]
    result = health.HealthCheckResult(
        "now", False, [health.HealthIssue(code, "critical", code) for code in (canary, other)]
    )
    with (tmp_path / "update-custody.lock").open("a") as updater:
        fcntl.flock(updater, fcntl.LOCK_EX | fcntl.LOCK_NB)
        counts, trips = health._apply_heals(
            result=result,
            issue_labels={code: (DAEMON, tmp_path / "fake") for code in (canary, other)},
            previous_failures=dict.fromkeys(keys, 3),
            previous_tripped=set(keys),
            config=config,
            command_runner=lambda *_: pytest.fail("unexpected command"),
        )
    assert counts == {keys[0]: 1, keys[1]: 3}
    assert trips == {keys[1]}


@pytest.mark.parametrize(
    ("reason", "words"),
    [
        ("store_missing", "store missing"),
        ("store_inaccessible", "store cannot be read"),
        ("store_not_file", "store path is not a file"),
    ],
)
def test_missing_store_backlog_message_and_page(tmp_path, monkeypatch, reason, words):
    pages = []
    monkeypatch.setattr(health, "_log_health_event", lambda kind, message, **kw: pages.append(message))
    config = health.HealthCheckConfig(db_path=tmp_path / "absent", heal=True)
    result = health.HealthCheckResult("now", False, [health.HealthIssue("queue_backed_up", "warning", "backlog")])
    result.actions.append(f"heal_backoff:{config.drain_label}:queue_backed_up:{reason}")
    health._report_queue_backlog(
        config=config,
        result=result,
        state={},
        queue_count=config.queue_auto_heal_count,
        queue_bytes=10,
        queue_should_page=True,
        pause_explanation=None,
        heal_blocking_reason=None,
        previous_failures={},
        heal_failures={},
        heal_tripped=set(),
        now=_clock_at(25)(),
    )
    for text in (result.issues[0].message, pages[0]):
        assert f"outcome={words}; no repair until it is back" in text
        assert "uninterruptible" not in text


@pytest.mark.parametrize(
    ("kind", "description"),
    [("missing", "store file is missing"), ("folder", "folder"), ("inaccessible", "PermissionError")],
)
def test_store_look_holds_repairs_and_writes_red(tmp_path, monkeypatch, kind, description):
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    events = []
    monkeypatch.setattr(health, "_emit_heal_event", events.append)

    def timeout_with_path(*_):
        raise TimeoutError(f"could not open {db}")

    mode = db.parent.stat().st_mode
    if kind == "folder":
        db.mkdir()
    elif kind == "inaccessible":
        if os.geteuid() == 0:
            pytest.skip("root can traverse a closed directory")
        _make_db(db, total=3, vector_rows=3)
    try:
        if kind == "inaccessible":
            db.parent.chmod(0)
        for _ in range(3):
            _, state = tick(timeout_with_path)
            assert state["verdict"]["checks"]["search"]["state"] == "red"
    finally:
        db.parent.chmod(mode)
    messages = [
        e["message"]
        for e in events
        if e["_type"] == "health_issue_detected" and e["issue_code"] == "brain_search_canary_failed"
    ]
    assert len(messages) == 3
    assert all(description in message and str(tmp_path) not in message for message in messages)
    key = health._heal_key(DAEMON, "brain_search_canary_failed")
    assert state["heal_failures"][key] == 1
    assert key not in state["heal_tripped"]
    assert not _daemon_kickstarts(commands) and ["kill", "-TERM", "456"] not in commands
    if kind == "folder":
        db.rmdir()
    if not db.exists():
        _make_db(db, total=3, vector_rows=3)
    assert "recycle_helper:456" in tick()[0]


def test_store_look_is_shared_when_store_returns_after_issue(tmp_path, monkeypatch):
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    tick()

    def restore(event):
        if event["_type"] == "health_issue_detected" and event["issue_code"] == "brain_search_canary_failed":
            assert "store file is missing" in event["message"]
            _make_db(db, total=3, vector_rows=3)

    monkeypatch.setattr(health, "_emit_heal_event", restore)
    actions, state = tick()
    assert db.is_file()
    assert state["canary_status"] == "store_missing"
    assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:store_missing" in actions
    assert ["kill", "-TERM", "456"] not in commands


@pytest.mark.parametrize("failure", [_retrieval_error, _timed_out])
@pytest.mark.parametrize("change", ["file", "folder", "inaccessible"])
def test_store_lost_during_search_holds_repair(tmp_path, monkeypatch, failure, change):
    if change == "inaccessible" and os.geteuid() == 0:
        pytest.skip("root can traverse a closed directory")
    commands = []
    db, tick = _store_ticks(tmp_path, monkeypatch, commands)
    _make_db(db, total=3, vector_rows=3)
    tick(failure)
    commands.clear()
    mode = db.parent.stat().st_mode
    target = db if change == "file" else db.parent
    away = tmp_path / "away"

    def lose_store(*args):
        if change == "inaccessible":
            db.parent.chmod(0)
        else:
            target.rename(away)
        return failure(*args)

    try:
        actions, state = tick(lose_store)
    finally:
        if change == "inaccessible":
            db.parent.chmod(mode)
        elif away.exists():
            away.rename(target)
    assert not _daemon_kickstarts(commands) and ["kill", "-TERM", "456"] not in commands
    reason = "store_inaccessible" if change == "inaccessible" else "store_missing"
    assert f"heal_backoff:{DAEMON}:brain_search_canary_failed:{reason}" in actions
    key = health._heal_key(DAEMON, "brain_search_canary_failed")
    assert state["heal_failures"][key] == 1
    assert key not in state["heal_tripped"]
    tick(failure)
    assert _daemon_kickstarts(commands) or ["kill", "-TERM", "456"] in commands
