import json
import os
import plistlib
import shutil
import signal
import subprocess
import sys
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

    from brainlayer import brainbar_stray_copy
    from tests._clock import patch_clock

    monkeypatch.setattr(brainbar_stray_copy, "all_pids", lambda: [])
    agents, calls, _ = installed
    launchctl = activation.subprocess.run
    second = {}
    contended = threading.Event()
    released = threading.Event()

    def wait_for_release(seconds):
        assert threading.current_thread() is second["thread"]
        contended.set()
        assert released.wait(timeout=5), "first activation did not release the lock"

    patch_clock(monkeypatch, activation, sleep=wait_for_release)

    def racing(args, **kwargs):
        if args[1] == "bootstrap" and "thread" not in second:
            second["thread"] = threading.Thread(
                target=lambda: second.update(report=activation.activate(agents, timeout_seconds=30))
            )
            second["thread"].start()
            assert contended.wait(timeout=2), "second activation never retried the busy lock"
        return launchctl(args, **kwargs)

    monkeypatch.setattr(activation.subprocess, "run", racing)
    try:
        first = activation.activate(agents, timeout_seconds=30)
    finally:
        released.set()
        if "thread" in second:
            second["thread"].join(timeout=10)
            assert not second["thread"].is_alive()
    assert first["ok"] and first["stage"] == "verified"
    assert second["report"]["ok"] and second["report"]["stage"] == "already_running"
    assert [call[0] for call in calls].count("bootstrap") == len(activation.JOBS)


def _reopened(installed, monkeypatch, copy):
    """Our own app exits while another copy runs, so the identity check fails until that copy is gone."""
    _, calls, _ = installed

    def matches(*args, **kwargs):
        if not any(call[0] == "bootstrap" for call in calls):
            return False
        try:
            copy.wait(timeout=1)  # The kernel hides an exiting process a moment before its parent sees the exit.
        except subprocess.TimeoutExpired:
            return False
        return True

    monkeypatch.setattr(activation, "running_bundle_matches", matches)
    run = activation.subprocess.run
    unloaded = {label for label, _ in activation.JOBS}  # `brew upgrade --cask` removed both jobs.

    def launchctl(args, **kwargs):
        if args[1] == "bootstrap":
            unloaded.discard(Path(args[3]).stem)
        if args[1] == "print" and args[2].split("/")[-1] in unloaded:
            calls.append(args[1:])
            return SimpleNamespace(returncode=113, stdout="", stderr="")
        return run(args, **kwargs)

    monkeypatch.setattr(activation.subprocess, "run", launchctl)


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("cc"), reason="needs macOS and a C compiler")
def test_app_reopened_by_homebrew_does_not_block_activation(installed, brainbar_copy, monkeypatch):
    agents, _, verified = installed
    copy = brainbar_copy.start()
    _reopened(installed, monkeypatch, copy)
    report = activation.activate(agents, timeout_seconds=30)
    assert report["ok"] and report["service_ready"] and verified, json.dumps(report)
    assert report["stray_copies_ended"] == [copy.pid]


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("cc"), reason="needs macOS and a C compiler")
def test_copy_that_does_not_quit_leaves_the_running_service_alone(installed, brainbar_copy, monkeypatch):
    """Both jobs are loaded, and the app's job runs the same file as the copy."""
    agents, calls, _ = installed
    service, copy = brainbar_copy.start(stubborn=True), brainbar_copy.start()
    run, kill, signals = activation.subprocess.run, os.kill, []

    def launchctl(args, **kwargs):
        result = run(args, **kwargs)
        if args[1] == "print":
            result.stdout = f"\tstate = running\n\tpid = {service.pid}\n"
        return result

    def record(pid, number):
        signals.append((pid, number))
        kill(pid, number)

    monkeypatch.setattr(activation.subprocess, "run", launchctl)
    monkeypatch.setattr(os, "kill", record)
    report = activation.activate(agents, timeout_seconds=3)
    assert not report["ok"] and report["stage"] == "stray_copy"
    assert f"PID {copy.pid}. Quit it, then try again" in report["reason"]
    assert signals == [(copy.pid, signal.SIGTERM)]
    assert {call[0] for call in calls} == {"print-disabled", "print"}
    assert service.poll() is None and copy.poll() is None


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("cc"), reason="needs macOS and a C compiler")
def test_automatic_activation_leaves_a_copy_opened_by_hand_alone(installed, brainbar_copy, monkeypatch):
    """Both jobs are absent and no brew runs: the supervisor's tick must not close the app a person opened."""
    from brainlayer import brainbar_auto_activation

    agents, _, _ = installed
    monkeypatch.setattr(brainbar_auto_activation, "brew_active", lambda: False)
    copy = brainbar_copy.start()
    _reopened(installed, monkeypatch, copy)
    report = activation.activate(agents, timeout_seconds=30, automatic=True)
    assert copy.poll() is None, json.dumps(report)
    assert report["stage"] == "running_identity" and "stray_copies_ended" not in report


def test_copies_are_ended_before_any_launchd_change(installed, monkeypatch):
    agents, calls, _ = installed
    seen = []

    def end(executable, label, *, timeout):
        seen.append((executable, label, [call[0] for call in calls]))
        return [10]

    monkeypatch.setattr(activation, "end_stray_copies", end)
    report = activation.activate(agents)
    app = agents.parent / "BrainBar.app/Contents/MacOS/BrainBar"
    assert report["ok"] and report["stray_copies_ended"] == [10]
    assert seen == [(app, "com.brainlayer.brainbar", ["print-disabled"])]


@pytest.mark.parametrize("quits", [True, False])
def test_activation_waits_for_partial_cleanup(installed, monkeypatch, quits):
    from brainlayer import brainbar_stray_copy as copies

    agents, calls, verified = installed
    assert activation.end_stray_copies is copies.end_stray_copies
    executable = agents.parent / "BrainBar.app/Contents/MacOS/BrainBar"
    table = {pid: copies.Process(pid, os.getuid(), (100, 1), "BrainBar") for pid in (10, 11)}
    signals = []
    elapsed = 0.0

    def process(pid):
        if signals and pid == 11:
            raise copies.IdentityUnknown("PID 11 unreadable")
        return table.get(pid)

    def sleep(seconds):
        nonlocal elapsed
        assert [call[0] for call in calls] == ["print-disabled"]
        elapsed += seconds
        if quits:
            table.pop(10)

    monkeypatch.setattr(copies, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(copies, "all_pids", lambda: list(table))
    monkeypatch.setattr(copies, "process", process)
    monkeypatch.setattr(copies, "executable_path", lambda pid: os.path.realpath(executable))
    monkeypatch.setattr(copies, "job_pids", lambda label, timeout: set())
    monkeypatch.setattr(copies.os, "kill", lambda pid, number: signals.append((pid, number)))
    report = activation.activate(agents, timeout_seconds=30)
    assert signals == [(10, signal.SIGTERM)]
    if quits:
        assert 10 not in table and report["ok"]
        assert report["stray_copies_ended"] == [10]
        assert any(call[0] == "bootstrap" for call in calls)
    else:
        assert not report["ok"] and report["stage"] == "stray_copy"
        assert elapsed == 10 and "PID 10" in report["reason"]
        assert [call[0] for call in calls] == ["print-disabled"] and not verified
    assert report["stray_copies_unknown"] == "PID 11 unreadable"


def test_unknown_copies_change_nothing_about_activation(installed, monkeypatch):
    agents, calls, _ = installed

    def unknown(*args, **kwargs):
        raise activation.IdentityUnknown("the process list could not be read")

    monkeypatch.setattr(activation, "end_stray_copies", unknown)
    report = activation.activate(agents)
    assert report["ok"] and report["stray_copies_unknown"] == "the process list could not be read"
    assert [call[0] for call in calls].count("bootstrap") == len(activation.JOBS)


def test_automatic_activation_never_looks_for_a_copy(installed, monkeypatch):
    from brainlayer import brainbar_auto_activation

    agents, _, _ = installed
    monkeypatch.setattr(brainbar_auto_activation, "brew_active", lambda: False)
    monkeypatch.setattr(activation, "end_stray_copies", lambda *a, **k: pytest.fail("a copy was asked to quit"))
    assert activation.activate(agents, automatic=True)["ok"]
