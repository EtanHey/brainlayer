import json
import plistlib
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from brainlayer import brainbar_activation as activation
from brainlayer.cli import app


@pytest.fixture(autouse=True)
def isolated_activation_clock(monkeypatch):
    monkeypatch.setattr(activation, "time", SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep))


@pytest.fixture
def installed(monkeypatch, tmp_path):
    monkeypatch.setattr(activation.sys, "platform", "darwin")
    monkeypatch.delenv("BRAINLAYER_MCP_SOCKET", raising=False)
    monkeypatch.delenv("MCPLAYER_BRAINLAYER_FRONT", raising=False)
    agents = tmp_path / "LaunchAgents"
    agents.mkdir()
    app_path = tmp_path / "BrainBar.app" / "Contents" / "MacOS"
    app_path.mkdir(parents=True)
    for label, binary in activation.JOBS:
        executable = app_path / binary
        executable.touch(mode=0o700)
        (agents / f"{label}.plist").write_bytes(plistlib.dumps({"Label": label, "ProgramArguments": [str(executable)]}))
    calls = []
    states = {label: True for label, _ in activation.JOBS}
    monkeypatch.setattr(
        activation, "running_bundle_matches", lambda *a, **k: any(call[0] == "bootstrap" for call in calls)
    )

    def launchctl(args, **kwargs):
        calls.append(args[1:])
        if args[1] == "bootout":
            states[args[2].split("/")[-1]] = False
        if args[1] == "bootstrap":
            states[Path(args[3]).stem] = True
        rc = 113 if args[1] == "print" and not states[args[2].split("/")[-1]] else 0
        return SimpleNamespace(returncode=rc, stdout="", stderr="")

    monkeypatch.setattr(activation.subprocess, "run", launchctl)
    monkeypatch.setattr(activation.Path, "is_socket", lambda _: True)
    monkeypatch.setattr(activation, "get_current_mcp_bridge_bin", lambda: "/fixture/bridge")
    verified = []
    monkeypatch.setattr(activation, "verify_mcp_transport", lambda **kw: verified.append(kw) or 5)
    return agents, calls, verified


def test_activate_replaces_both_jobs_once_then_verifies(installed):
    agents, calls, verified = installed
    report = activation.activate(agents, timeout_seconds=90)
    assert report["ok"] and report["tool_count"] == 5
    assert [call[0] for call in calls] == ["print-disabled"] + ["print", "bootout", "print", "bootstrap"] * 2
    assert verified[0]["bridge_command"] == "/fixture/bridge"
    assert 0 < verified[0]["timeout_seconds"] <= 90


@pytest.mark.parametrize("failure", ["bootstrap", "verify", "socket"])
def test_failure_unloads_attempts_without_retry_or_config_rollback(installed, monkeypatch, failure):
    agents, calls, verified = installed
    if failure == "bootstrap":
        run = activation.subprocess.run

        def fail(args, **kwargs):
            if args[1] == "bootstrap":
                calls.append(args[1:])
                return SimpleNamespace(returncode=7, stdout="", stderr="")
            return run(args, **kwargs)

        monkeypatch.setattr(activation.subprocess, "run", fail)
    elif failure == "verify":

        def fail_verify(**kwargs):
            raise RuntimeError("MCP initialize failed")

        monkeypatch.setattr(activation, "verify_mcp_transport", fail_verify)
    else:
        monkeypatch.setattr(activation.Path, "is_socket", lambda _: False)
        ticks = iter([0] * 200 + [100])
        monkeypatch.setattr(activation.time, "monotonic", lambda: next(ticks, 100))
        monkeypatch.setattr(activation.time, "sleep", lambda _: None)
    report = activation.activate(agents, timeout_seconds=90)
    assert not report["ok"] and report["reason"]
    assert not report["rollback_attempted"] and not report["service_ready"]
    assert sum(call[0] == "bootstrap" for call in calls) == (1 if failure == "bootstrap" else 2)
    assert calls[-1][0] == "bootout"
    if failure == "socket":
        assert not verified


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_deadline_does_not_launch(installed, timeout):
    agents, calls, _ = installed
    assert not activation.activate(agents, timeout_seconds=timeout)["ok"]
    assert not calls


def test_missing_plist_or_bridge_does_not_stop_old_jobs(installed, monkeypatch):
    agents, calls, _ = installed
    monkeypatch.setattr(activation, "get_current_mcp_bridge_bin", lambda: None)
    assert not activation.activate(agents)["ok"]
    assert not calls
    monkeypatch.setattr(activation, "get_current_mcp_bridge_bin", lambda: "/fixture/bridge")
    (agents / f"{activation.JOBS[1][0]}.plist").unlink()
    assert not activation.activate(agents)["ok"]
    assert not calls


@pytest.mark.parametrize("flags,expected", [(["--verify"], True), (["--no-verify"], False), ([], True)])
def test_cli_emits_json_and_propagates_failure(monkeypatch, flags, expected):
    captured = []

    def fail(*args, **kwargs):
        captured.append(kwargs)
        return {"ok": False, "reason": "socket_timeout"}

    monkeypatch.setattr(activation, "activate", fail)
    result = CliRunner().invoke(app, ["brainbar", "activate", *flags, "--timeout", "125"])
    assert result.exit_code == 1 and json.loads(result.stdout)["reason"] == "socket_timeout"
    assert captured == [{"timeout_seconds": 125.0, "verify": expected, "automatic": False}]


@pytest.mark.parametrize("payload", [[], {"Label": "wrong"}, {"ProgramArguments": 42}])
def test_malformed_plist_fails_before_any_launch(installed, payload):
    agents, calls, _ = installed
    (agents / f"{activation.JOBS[0][0]}.plist").write_bytes(plistlib.dumps(payload))
    assert activation.activate(agents)["stage"] == "preflight"
    assert not calls


def test_first_install_bootstraps_missing_labels(installed, monkeypatch):
    agents, calls, _ = installed
    run = activation.subprocess.run

    def unloaded(args, **kwargs):
        result = run(args, **kwargs)
        return SimpleNamespace(returncode=113, stdout="", stderr="") if args[1] == "print" else result

    monkeypatch.setattr(activation.subprocess, "run", unloaded)
    assert activation.activate(agents)["ok"]
    assert [call[0] for call in calls] == ["print-disabled"] + ["print", "bootstrap"] * 2


def test_failed_cleanup_is_reported_without_relaunch(installed, monkeypatch):
    agents, calls, _ = installed
    run = activation.subprocess.run

    def timeout(args, **kwargs):
        if args[1] == "bootstrap":
            run(args, **kwargs)
            raise activation.subprocess.TimeoutExpired(args, 10)
        result = run(args, **kwargs)
        return SimpleNamespace(returncode=1, stdout="", stderr="") if len(calls) > 5 else result

    monkeypatch.setattr(activation.subprocess, "run", timeout)
    report = activation.activate(agents)
    assert not report["ok"] and report["cleanup_errors"]
    assert [call[0] for call in calls] == ["print-disabled", "print", "bootout", "print", "bootstrap", "bootout"]


def test_socket_override_cannot_verify_a_different_daemon(installed, monkeypatch):
    agents, calls, _ = installed
    monkeypatch.setenv("BRAINLAYER_MCP_SOCKET", "/fixture/other.sock")
    assert not activation.activate(agents)["ok"]
    assert not calls


def test_healthy_rerun_never_restarts(installed, monkeypatch):
    agents, calls, verified = installed
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: True, raising=False)
    result = activation.activate(agents)
    assert result["ok"] and result["stage"] == "already_running"
    assert not any(call[0] in {"bootout", "bootstrap"} for call in calls)
    assert verified


def test_failed_probe_of_healthy_loaded_bundle_preserves_service(installed, monkeypatch):
    agents, calls, _ = installed
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: True, raising=False)

    def fail(**kwargs):
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(activation, "verify_mcp_transport", fail)
    assert not activation.activate(agents)["ok"]
    assert not any(call[0] in {"bootout", "bootstrap"} for call in calls)


def test_no_verify_skips_mcp(installed, monkeypatch):
    agents, _, verified = installed
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: True, raising=False)
    assert activation.activate(agents, verify=False)["ok"]
    assert not verified


def test_bootout_waits_for_disappearance_and_bootstrap_race_is_accepted(installed, monkeypatch):
    agents, calls, _ = installed
    monkeypatch.setattr(
        activation, "running_bundle_matches", lambda *a, **k: any(call[0] == "bootstrap" for call in calls)
    )
    prints = {}

    def run(args, **kwargs):
        calls.append(args[1:])
        if args[1] == "print-disabled":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if args[1] == "print":
            key = args[2]
            prints[key] = prints.get(key, 0) + 1
            # initially loaded, teardown still loaded, then absent; racing bootstrap loads it
            rc = 113 if prints[key] == 3 else 0
            return SimpleNamespace(returncode=rc, stdout="", stderr="")
        return SimpleNamespace(returncode=5 if args[1] == "bootstrap" else 0, stdout="", stderr="")

    monkeypatch.setattr(activation.subprocess, "run", run)
    monkeypatch.setattr(activation.time, "sleep", lambda _: None)
    assert activation.activate(agents)["ok"]
    assert all(count >= 4 for count in prints.values())


def test_disabled_label_is_explicit(installed, monkeypatch):
    agents, calls, _ = installed

    def run(args, **kwargs):
        calls.append(args[1:])
        return SimpleNamespace(returncode=0, stdout=f'"{activation.JOBS[0][0]}" => true', stderr="")

    monkeypatch.setattr(activation.subprocess, "run", run)
    result = activation.activate(agents)
    assert not result["ok"] and result["stage"] == "disabled"
    assert not any(call[0] == "bootstrap" for call in calls)


def test_successful_mcp_on_stale_binary_is_not_ready(installed, monkeypatch):
    agents, _, _ = installed
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: False)
    # Startup operations see ample budget; the final identity check must fail loudly.
    result = activation.activate(agents)
    assert not result["ok"] and result["stage"] == "running_identity"


def test_ui_identity_failure_keeps_the_daemon_that_answered(installed, monkeypatch):
    """25 Dec 2026: activation unloaded the daemon that had just answered MCP, so search was down."""
    agents, calls, _ = installed
    asked = []
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: False)
    monkeypatch.setattr(
        activation, "running_job_matches", lambda app, label, binary, **k: asked.append(label) or True, raising=False
    )
    result = activation.activate(agents)
    assert not result["ok"] and result["stage"] == "running_identity"
    last_start = max(index for index, call in enumerate(calls) if call[0] == "bootstrap")
    assert [call[1].rsplit("/", 1)[-1] for call in calls[last_start + 1 :]] == ["com.brainlayer.brainbar"]
    assert result["service_ready"] and asked == ["com.brainlayer.brainbar-daemon"]


@pytest.mark.parametrize("daemon", [False, TimeoutError("inspection deadline"), RuntimeError("launchctl print failed")])
def test_unproven_daemon_binary_still_fails_closed(installed, monkeypatch, daemon):
    agents, calls, _ = installed
    monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: False)

    def matches(*args, **kwargs):
        if isinstance(daemon, Exception):
            raise daemon
        return daemon

    monkeypatch.setattr(activation, "running_job_matches", matches, raising=False)
    result = activation.activate(agents)
    assert not result["ok"] and not result["service_ready"]
    assert [call[0] for call in calls[-2:]] == ["bootout", "bootout"]


def _recovery(monkeypatch, tmp_path, agents, state, version="2.0.0"):
    root = tmp_path / "update-root"
    root.mkdir()
    (root / "update-state").write_text(state)
    monkeypatch.setenv("BRAINBAR_UPDATE_ROOT", str(root))
    program = plistlib.loads((agents / f"{activation.JOBS[1][0]}.plist").read_bytes())["ProgramArguments"][0]
    info = Path(program).parents[1] / "Info.plist"
    info.write_bytes(plistlib.dumps({"CFBundleShortVersionString": version}))
    return root / "update-state"


@pytest.mark.parametrize("already_running", [False, True])
def test_verified_activation_closes_the_recovery_it_finished(installed, monkeypatch, tmp_path, already_running):
    agents, _, _ = installed
    if already_running:
        monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: True)
    state = _recovery(monkeypatch, tmp_path, agents, "op-1\nrecovery-required\nStep consolidate failed\n2.0.0\n")
    report = activation.activate(agents)
    activation.close_finished_recovery(report)
    assert report["ok"] and report["update_recovery_closed"] is True
    lines = state.read_text().splitlines()
    assert lines[:2] == ["op-1", "success"] and lines[3] == "2.0.0"
    assert not list(state.parent.glob("update-state-*"))


@pytest.mark.parametrize(
    "state",
    [
        pytest.param("op-1\nrecovery-required\nStep cask failed\n2.0.1\n", id="another-version"),
        pytest.param("op-1\nrecovery-required\nStep cask failed\n", id="older-helper-names-no-version"),
        pytest.param("op-1\ncask\nRollback copy\n2.0.0\n", id="interrupted-step"),
        pytest.param("op-1\nfailed\nStep cask failed\n2.0.0\n", id="already-settled"),
    ],
)
def test_other_updater_states_stay_as_they_are(installed, monkeypatch, tmp_path, state):
    agents, _, _ = installed
    path = _recovery(monkeypatch, tmp_path, agents, state)
    report = activation.activate(agents)
    activation.close_finished_recovery(report)
    assert report["ok"] and path.read_text() == state


@pytest.mark.parametrize("case", ["unverified", "failed", "updater-running"])
def test_recovery_stays_open_without_a_full_check(installed, monkeypatch, tmp_path, case):
    agents, _, _ = installed
    state = "op-1\nrecovery-required\nStep consolidate failed\n2.0.0\n"
    path = _recovery(monkeypatch, tmp_path, agents, state)
    if case == "failed":
        monkeypatch.setattr(activation, "running_bundle_matches", lambda *a, **k: False)
    report = activation.activate(agents, verify=case != "unverified")
    with (path.parent / "update-custody.lock").open("a") as updater:
        if case == "updater-running":
            activation.fcntl.flock(updater, activation.fcntl.LOCK_EX)
        activation.close_finished_recovery(report)
    assert path.read_text() == state


def test_cli_activation_closes_the_recovery(installed, monkeypatch, tmp_path):
    agents, _, _ = installed
    path = _recovery(monkeypatch, tmp_path, agents, "op-1\nrecovery-required\nStep cask failed\n2.0.0\n")
    verified = activation.activate(agents)
    monkeypatch.setattr(activation, "activate", lambda *a, **k: verified)
    result = CliRunner().invoke(app, ["brainbar", "activate", "--verify"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["update_recovery_closed"] is True
    assert path.read_text().splitlines()[1] == "success"


def test_lock_failure_has_complete_receipt(tmp_path):
    result = activation.activate(tmp_path / "missing")
    assert not result["ok"] and result["cleanup_errors"] == []
    assert result["rollback_attempted"] is False


@pytest.mark.parametrize("release", [True, False])
def test_manual_lock_wait_uses_its_activation_deadline(installed, monkeypatch, release):
    agents, calls, _ = installed
    now, attempts, budgets = [0.0], [], []
    host_time, host_fcntl = activation.time, activation.fcntl
    host_functions = (host_time.monotonic, host_time.sleep, host_fcntl.flock)
    # Other threads' stdlib sleeps/locks must not advance or consume this fixture.
    monkeypatch.setattr(
        activation,
        "time",
        SimpleNamespace(monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)),
    )

    def flock(*args):
        attempts.append(now[0])
        if not release or len(attempts) == 1:
            raise BlockingIOError("held by supervisor")

    monkeypatch.setattr(
        activation,
        "fcntl",
        SimpleNamespace(flock=flock, LOCK_EX=host_fcntl.LOCK_EX, LOCK_NB=host_fcntl.LOCK_NB),
    )
    monkeypatch.setattr(activation, "_activate", lambda *a, **kw: budgets.append(kw["timeout_seconds"]) or {"ok": True})
    result = activation.activate(agents, timeout_seconds=0.25)
    assert len(attempts) > 1 and not calls, result
    assert attempts == pytest.approx([0.0, 0.1] if release else [0.0, 0.1, 0.2])
    assert (host_time.monotonic, host_time.sleep, host_fcntl.flock) == host_functions
    if release:
        assert result["ok"] and 0 < budgets[0] < 0.25
    else:
        assert result["stage"] == "activation_lock" and "deadline" in result["reason"]
        assert not budgets and now[0] == 0.25


def test_automatic_lock_contention_defers_without_waiting_or_failure(installed, monkeypatch):
    agents, calls, _ = installed

    def held(*args):
        raise BlockingIOError("held by manual activation")

    monkeypatch.setattr(activation.fcntl, "flock", held)
    monkeypatch.setattr(activation.time, "sleep", lambda _: pytest.fail("automatic activation must not wait"))
    result = activation.activate(agents, automatic=True)
    assert result["stage"] == "deferred" and not calls and result["cleanup_errors"] == []


def test_manual_activation_proceeds_after_real_flock_is_released(installed, monkeypatch):
    agents, calls, _ = installed
    waits = []
    system_sleep = time.sleep
    with (agents / ".brainbar-activation.lock").open("a") as holder:
        activation.fcntl.flock(holder, activation.fcntl.LOCK_EX | activation.fcntl.LOCK_NB)

        def release(seconds):
            waits.append(seconds)
            activation.fcntl.flock(holder, activation.fcntl.LOCK_UN)

        monkeypatch.setattr(activation.time, "sleep", release)
        assert time.sleep is system_sleep, "Activation clock patches must not affect background threads"
        assert activation.activate(agents)["ok"]
    assert len(waits) == 1 and calls


def test_concurrent_activations_launch_once(installed, monkeypatch):
    """The in-app helper and the supervisor may activate together; the flock lets one launch."""
    import threading

    agents, calls, _ = installed
    launchctl = activation.subprocess.run
    second = {}

    def racing(args, **kwargs):
        if args[1] == "bootstrap" and "thread" not in second:
            second["thread"] = threading.Thread(
                target=lambda: second.update(report=activation.activate(agents, timeout_seconds=30))
            )
            second["thread"].start()
            time.sleep(0.3)  # The second caller is now waiting on the activation flock.
        return launchctl(args, **kwargs)

    monkeypatch.setattr(activation.subprocess, "run", racing)
    first = activation.activate(agents, timeout_seconds=30)
    second["thread"].join(timeout=10)
    assert first["ok"] and first["stage"] == "verified"
    assert second["report"]["ok"] and second["report"]["stage"] == "already_running"
    assert [call[0] for call in calls].count("bootstrap") == len(activation.JOBS)
