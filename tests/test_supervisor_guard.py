"""Custody primitives use private directories and real process groups."""

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import supervisor_guard as guard
from brainlayer.supervisor_guard import Custody, group_exists, peer_uid, start_time
from tests._clock import patch_clock


@pytest.mark.parametrize("error", [FileNotFoundError, ProcessLookupError, PermissionError])
def test_linux_birth_identity_when_process_exits_during_stat_read(monkeypatch, error):
    monkeypatch.setattr(guard, "sys", SimpleNamespace(platform="linux"))

    def vanished(path):
        assert path == Path("/proc/12345/stat")
        raise error()

    monkeypatch.setattr(Path, "read_text", vanished)
    if error is PermissionError:
        with pytest.raises(PermissionError):
            start_time(12345)
    else:
        assert start_time(12345) is None


def test_lock_journal_and_birth_identity_recovery(tmp_path):
    child = subprocess.Popen((sys.executable, "-c", "import time; time.sleep(60)"), start_new_session=True)
    try:
        with Custody(tmp_path) as custody:
            birth = start_time(child.pid)
            assert birth is not None
            custody.record(child.pid, birth)
            with pytest.raises(BlockingIOError):
                with Custody(tmp_path):
                    pass
        with Custody(tmp_path) as custody:
            custody.recover(0.2)
        child.wait(timeout=2)
        assert not group_exists(child.pid)
        assert json.loads((tmp_path / "groups.json").read_text())["groups"] == {}
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


@pytest.mark.parametrize("journal_kind", ["legacy", "current", "previous-boot"])
def test_stale_birth_or_previous_boot_starts_and_preserves_unrelated_process(tmp_path, journal_kind):
    child = subprocess.Popen((sys.executable, "-c", "import time; time.sleep(60)"), start_new_session=True)
    try:
        boot = getattr(guard, "boot_time", lambda: "current")()
        groups = {
            str(child.pid): {
                "pgid": child.pid,
                "start_time": start_time(child.pid) if journal_kind == "previous-boot" else "different-birth",
            }
        }
        document = (
            groups
            if journal_kind == "legacy"
            else {"boot_time": boot if journal_kind == "current" else "previous-boot", "groups": groups}
        )
        (tmp_path / "groups.json").write_text(json.dumps(document))
        with Custody(tmp_path) as custody:
            custody.recover(0.1)
        assert child.poll() is None
        assert json.loads((tmp_path / "groups.json").read_text()) == {"boot_time": boot, "groups": {}}
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def test_directory_and_peer_identity(tmp_path):
    left, right = socket.socketpair()
    with left, right:
        assert peer_uid(left) == os.getuid()
    tmp_path.chmod(0o755)
    with pytest.raises(PermissionError):
        with Custody(tmp_path):
            pass


@pytest.mark.parametrize("quiesced", [False, True])
def test_guard_kills_frozen_or_overdue_quiesced_parent_and_reaps_before_unlock(tmp_path, quiesced):
    import select
    import time

    code = """
import inspect,os,sys,time
from pathlib import Path
from brainlayer.supervisor_guard import Custody,launch_guard,gated_spawn,start_time
with Custody(Path(sys.argv[1])) as custody:
 guard=launch_guard(custody,.3,.1,**({"shutdown_timeout":.1} if "shutdown_timeout" in inspect.signature(launch_guard).parameters else {}))
 child,gate=gated_spawn((sys.executable,'-c','import time; time.sleep(60)'),os.environ,None,None)
 custody.record(child.pid,start_time(child.pid))
 guard.stdin.write(('+%s\\nH\\n'%child.pid).encode()); guard.stdin.flush()
 os.write(gate,b'R'); os.close(gate)
 if sys.argv[2]=='True': guard.stdin.write(b'Q\\n'); guard.stdin.flush()
 print(child.pid,flush=True)
 while True:
  guard.stdin.write(b'H\\n'); guard.stdin.flush(); time.sleep(.05)
"""
    parent = subprocess.Popen((sys.executable, "-c", code, str(tmp_path), str(quiesced)), stdout=subprocess.PIPE)
    group = None
    try:
        assert select.select([parent.stdout], [], [], 3)[0]
        group = int(parent.stdout.readline())
        os.kill(parent.pid, signal.SIGSTOP)  # No SIGCONT, including in cleanup.
        assert parent.wait(timeout=3) == -signal.SIGKILL
        deadline = time.monotonic() + 3
        while group_exists(group) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not group_exists(group)
        # The guard inherits flock until every group is gone.
        while True:
            try:
                with Custody(tmp_path) as custody:
                    custody.recover(0.1)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline
                time.sleep(0.02)
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait()
        if group and group_exists(group):
            os.killpg(group, signal.SIGKILL)


def test_gate_eof_prevents_execution_and_release_preserves_env_and_append_log(tmp_path):
    import time

    from brainlayer.supervisor_guard import gated_spawn

    output = tmp_path / "child.log"
    output.write_text("existing\n")
    argv = (sys.executable, "-c", "import os; print(os.environ['BL_GATE_TEST'],flush=True)")
    with output.open("ab") as log:
        child, gate = gated_spawn(argv, os.environ | {"BL_GATE_TEST": "released"}, log, None)
        time.sleep(0.1)
        assert output.read_text() == "existing\n"
        os.close(gate)
        assert child.wait(timeout=2) != 0
        assert output.read_text() == "existing\n"
        child, gate = gated_spawn(argv, os.environ | {"BL_GATE_TEST": "released"}, log, None)
        os.write(gate, b"R")
        os.close(gate)
        assert child.wait(timeout=2) == 0
    assert output.read_text() == "existing\nreleased\n"


@pytest.mark.parametrize("probe_error", [None, ProcessLookupError])
def test_unreadable_live_birth_fails_without_signal(tmp_path, monkeypatch, probe_error):
    child = subprocess.Popen((sys.executable, "-c", "import time; time.sleep(60)"), start_new_session=True)
    try:
        with Custody(tmp_path) as custody:
            custody.record(child.pid, start_time(child.pid))
            saved = custody.journal.read_bytes()

            def unreadable(pid):
                if probe_error:
                    raise probe_error()
                return None

            monkeypatch.setattr(guard, "start_time", unreadable)
            with pytest.raises(RuntimeError, match="identity"):
                custody.recover(0.1)
            assert str(child.pid) in custody.groups and child.poll() is None
            assert custody.journal.read_bytes() == saved
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


@pytest.mark.parametrize("probe_error", [None, ProcessLookupError])
def test_recovery_when_leader_exits_between_group_and_birth_checks(tmp_path, monkeypatch, probe_error):
    child = subprocess.Popen((sys.executable, "-c", "import time; time.sleep(60)"), start_new_session=True)
    try:
        with Custody(tmp_path) as custody:
            custody.record(child.pid, start_time(child.pid))

            def exit_before_birth(pid):
                assert pid == child.pid
                child.kill()
                child.wait(timeout=2)
                if probe_error:
                    raise probe_error()
                return None

            monkeypatch.setattr(guard, "start_time", exit_before_birth)
            custody.recover(0.1)
            assert custody.groups == {}
            assert json.loads(custody.journal.read_text())["groups"] == {}
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


def test_recovery_keeps_journal_when_birth_probe_is_denied(tmp_path, monkeypatch):
    with Custody(tmp_path) as custody:
        custody.record(12345, "recorded-birth")
        saved = custody.journal.read_bytes()
        monkeypatch.setattr(guard, "group_exists", lambda _: True)

        def denied(_):
            raise PermissionError("birth probe denied")

        monkeypatch.setattr(guard, "start_time", denied)
        with pytest.raises(PermissionError, match="birth probe denied"):
            custody.recover(0.1)
        assert custody.journal.read_bytes() == saved


def test_unkillable_group_reap_has_deadline_and_reports_it(tmp_path):
    import select

    code = """
import inspect,os,sys,subprocess
from brainlayer.supervisor_guard import reap_groups
child=subprocess.Popen((sys.executable,'-c','import time; time.sleep(60)'),start_new_session=True)
print(child.pid,flush=True)
killpg=os.killpg
os.killpg=lambda pgid,sig: killpg(pgid,0) if sig==0 else None
reap_groups({child.pid},.01,**({'timeout':.1} if 'timeout' in inspect.signature(reap_groups).parameters else {}))
"""
    parent = subprocess.Popen((sys.executable, "-c", code), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    group = None
    try:
        assert select.select([parent.stdout], [], [], 3)[0]
        group = int(parent.stdout.readline())
        assert parent.wait(timeout=2) != 0
        assert b"deadline" in parent.stderr.readline().lower()
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait()
        if group:
            os.killpg(group, signal.SIGKILL)


@pytest.mark.parametrize("delay,budget,ready", [(5.2, None, True), (0.3, 0.1, False)])
def test_guard_startup_delayed_readiness_is_bounded(tmp_path, monkeypatch, delay, budget, ready):
    import time

    original = subprocess.Popen
    guards = []

    def delayed(argv, **kwargs):
        command = list(argv)
        command[2] = f"import time; time.sleep({delay}); " + command[2]
        process = original(command, **kwargs)
        guards.append(process)
        return process

    monkeypatch.setattr(guard.subprocess, "Popen", delayed)
    options = {} if budget is None else {"startup_timeout": budget}
    with Custody(tmp_path) as custody:
        began = time.monotonic()
        try:
            if ready:
                child = guard.launch_guard(custody, 30, 0.1, **options)
                child.stdin.close()
                assert child.wait(timeout=2) == 0
                assert time.monotonic() - began >= delay
            else:
                with pytest.raises(RuntimeError, match="guard startup failed.*timeout"):
                    guard.launch_guard(custody, 30, 0.1, **options)
                assert time.monotonic() - began < 2
        finally:
            for child in guards:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=2)


@pytest.mark.parametrize("quiesced", [False, True])
@pytest.mark.parametrize("sink_failure", [False, True])
def test_timeout_records_parent_birth_mode_and_groups_before_signal(tmp_path, monkeypatch, quiesced, sink_failure):
    from types import SimpleNamespace

    clock, actions = [0.0], []
    path = tmp_path / "guard-events.jsonl"

    def emit(**row):
        if row["event"] != "guard-timeout":
            return
        actions.append("diagnostic-attempt")
        if sink_failure:
            raise OSError("private sink unavailable")
        path.write_text(json.dumps(dict(schema_version=1, **row)) + "\n")

    patch_clock(monkeypatch, guard, monotonic=lambda: clock[0])
    monkeypatch.setattr(guard.os, "getppid", lambda: 1234)
    monkeypatch.setattr(guard.os, "getpid", lambda: 5678)
    monkeypatch.setattr(guard.os, "write", lambda *_: 1)
    monkeypatch.setattr(guard.os, "close", lambda *_: None)
    monkeypatch.setattr(guard.os, "read", lambda *_: b"+2468\nH\n" + (b"Q\n" if quiesced else b""))

    def select(read, write, error, timeout):
        if not actions:
            actions.append("protocol")
            clock[0] = 1.0
            return [0], [], []
        clock[0] += timeout
        return [], [], []

    def kill(pid, sig):
        assert actions[-1] == "diagnostic-attempt"
        assert (pid, sig) == (1234, signal.SIGKILL)
        if not sink_failure:
            row = json.loads(path.read_text())
            assert row["schema_version"] == 1
            assert row["health_event"] == "supervisor_guard_timeout"
            assert (row["parent_pid"], row["parent_start_time"], row["guard_pid"]) == (1234, "parent-birth", 5678)
            assert row["mode"] == ("shutdown" if quiesced else "heartbeat")
            assert row["guard_mode"] == ("Q" if quiesced else "H")
            assert row["registered_pgids"] == [2468]
            assert row["last_heartbeat_age_s"] == pytest.approx(2.1 if quiesced else 2.0)
            assert row["reason"] == ("shutdown-timeout" if quiesced else "heartbeat-timeout")
        actions.append("kill")

    def reap(groups, *args, **kwargs):
        assert actions[-1] == "kill" and groups == {2468}
        actions.append("reap")

    if sink_failure:

        def unavailable(fd):
            raise RuntimeError("diagnostic thread unavailable")

        monkeypatch.setattr(guard, "DiagnosticSink", unavailable)
    monkeypatch.setattr(guard.select, "select", select)
    monkeypatch.setattr(guard.os, "kill", kill)
    monkeypatch.setattr(guard, "reap_groups", reap)
    guard.run_guard(
        1234,
        2,
        99,
        0.1,
        shutdown_timeout=0.1,
        parent_birth="parent-birth",
        diagnostics=SimpleNamespace(emit=emit),
        diagnostic_fd=987 if sink_failure else None,
    )
    assert actions[-2:] == ["kill", "reap"]


def test_unavailable_diagnostic_file_does_not_prevent_guard_startup(tmp_path, monkeypatch):
    def unavailable(path):
        raise OSError("private sink unavailable")

    monkeypatch.setattr(guard.DiagnosticSink, "open_fd", unavailable)
    with Custody(tmp_path) as custody:
        child = guard.launch_guard(custody, 30, 0.1)
        child.stdin.close()
        assert child.wait(timeout=2) == 0


def test_timeout_flushes_slow_sink_after_signal_before_exit(tmp_path, monkeypatch):
    import time

    from brainlayer.supervisor_diagnostics import DiagnosticSink

    killed, sinks = [], []
    path = tmp_path / "events.jsonl"
    original = DiagnosticSink._write

    def slow_write(self):
        time.sleep(0.15)
        assert killed, "enforcement waited for the sink"
        original(self)

    def sink(fd):
        instance = DiagnosticSink(fd)
        sinks.append(instance)
        return instance

    monkeypatch.setattr(DiagnosticSink, "_write", slow_write)
    monkeypatch.setattr(guard, "DiagnosticSink", sink)
    monkeypatch.setattr(guard.os, "getppid", lambda: 1234)
    monkeypatch.setattr(guard.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(guard.select, "select", lambda *args: ([], [], []))
    ready_read, ready_write = os.pipe()
    began = time.monotonic()
    try:
        guard.run_guard(1234, 0.1, ready_write, 0.1, parent_birth="birth", diagnostic_fd=DiagnosticSink.open_fd(path))
        elapsed = time.monotonic() - began
        assert killed == [(1234, signal.SIGKILL)]
        assert 0.15 <= elapsed < 2.2
        assert any(json.loads(line)["event"] == "guard-timeout" for line in path.read_text().splitlines())
    finally:
        os.close(ready_read)
        for instance in sinks:
            instance.close()
            instance.writer.join(timeout=2)


@pytest.fixture
def guard_env(tmp_path, monkeypatch):
    env_file = tmp_path / "brainlayer.env"
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env_file))
    monkeypatch.delenv(guard.GUARD_TIMEOUT_ENV, raising=False)
    return env_file


def test_guard_timeout_defaults_to_120_seconds(guard_env):
    assert guard.GUARD_TIMEOUT_ENV == "BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS"
    assert guard.DEFAULT_GUARD_TIMEOUT_SECONDS == 120
    assert guard.configured_guard_timeout() == 120


def test_guard_timeout_env_override_and_env_file_override(guard_env, monkeypatch):
    monkeypatch.setenv(guard.GUARD_TIMEOUT_ENV, "45.5")
    assert guard.configured_guard_timeout() == 45.5
    for bound in ("10", "900"):
        monkeypatch.setenv(guard.GUARD_TIMEOUT_ENV, bound)
        assert guard.configured_guard_timeout() == float(bound)
    guard_env.write_text(f"{guard.GUARD_TIMEOUT_ENV}=300\n")
    assert guard.configured_guard_timeout() == 300  # The launchd env file wins, as for the other knobs.


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "-inf", "9.99", "900.5", "901", "abc", ""])
@pytest.mark.parametrize("source", ["environ", "env-file"])
def test_invalid_guard_timeout_raises_never_falls_back(guard_env, monkeypatch, value, source):
    if source == "environ":
        monkeypatch.setenv(guard.GUARD_TIMEOUT_ENV, value)
    else:
        guard_env.write_text(f"{guard.GUARD_TIMEOUT_ENV}={value}\n")
    with pytest.raises(ValueError, match=guard.GUARD_TIMEOUT_ENV):
        guard.configured_guard_timeout()


@pytest.mark.parametrize("value", ["$(bad)", "`bad`", '"$(echo 60)"', "6`echo 0`"])
@pytest.mark.parametrize("process_value", [None, "240"])
def test_unsupported_env_file_substitution_raises_never_falls_back(guard_env, monkeypatch, value, process_value):
    # The shared parser skips these lines as absent; for this knob that would silently mean 120 (or the
    # process value), so a present-but-unsupported assignment must fail loudly instead.
    if process_value is not None:
        monkeypatch.setenv(guard.GUARD_TIMEOUT_ENV, process_value)
    guard_env.write_text(f"OTHER=1\nexport {guard.GUARD_TIMEOUT_ENV}={value}\n")
    with pytest.raises(ValueError, match=f"{guard.GUARD_TIMEOUT_ENV}.*unsupported"):
        guard.configured_guard_timeout()


def test_substitution_on_other_knobs_keeps_the_shared_parser_contract(guard_env):
    from brainlayer.config import configured_brainlayer_env_value

    guard_env.write_text("BRAINLAYER_BACKUP_TIMEOUT_SECONDS=$(bad)\nOTHER=`bad`\n")
    assert guard.configured_guard_timeout() == 120
    assert configured_brainlayer_env_value("BRAINLAYER_BACKUP_TIMEOUT_SECONDS", guard_env) is None
    assert configured_brainlayer_env_value("OTHER", guard_env) is None


def _scripted_guard(monkeypatch, script, timeout):
    """Run run_guard in-process on a fake clock; script items are (silence_s, bytes_or_None)."""
    clock, kills, reaps, selects = [0.0], [], [], []
    pending = list(script)
    patch_clock(monkeypatch, guard, monotonic=lambda: clock[0])
    monkeypatch.setattr(guard.os, "getppid", lambda: 1234)
    monkeypatch.setattr(guard.os, "write", lambda *_: 1)
    monkeypatch.setattr(guard.os, "close", lambda *_: None)
    monkeypatch.setattr(guard, "emit", lambda *_args, **_row: None)
    monkeypatch.setattr(guard.os, "kill", lambda pid, sig: kills.append((clock[0], pid, sig)))
    monkeypatch.setattr(guard, "reap_groups", lambda groups, *a, **k: reaps.append((clock[0], set(groups))))
    data = [b""]

    def select(read, write, error, wait):
        selects.append(wait)
        if pending and pending[0][0] <= wait:
            silence, data[0] = pending.pop(0)
            clock[0] += silence
            return [0], [], []
        if pending:
            pending[0] = (pending[0][0] - wait, pending[0][1])
        clock[0] += wait  # An honest select: it waited the whole requested interval.
        return [], [], []

    monkeypatch.setattr(guard.select, "select", select)
    monkeypatch.setattr(guard.os, "read", lambda *_: data[0])
    guard.run_guard(1234, timeout, 0, 0.1, 5, parent_birth="birth")
    return kills, reaps, selects


def test_default_guard_survives_60s_silent_parent_and_kills_past_120s(guard_env, monkeypatch):
    timeout = guard.configured_guard_timeout()
    # 60 s of silence (the 2026-10-28 stalls were 31-36 s), then one more heartbeat, then silence.
    kills, reaps, _ = _scripted_guard(monkeypatch, [(0, b"+2468\nH\n"), (60, b"H\n")], timeout)
    assert kills == [(180.0, 1234, signal.SIGKILL)]  # 120 s after the last heartbeat, never at 60 s.
    assert reaps == [(180.0, {2468})]


def test_eof_from_dead_parent_reaps_at_once_regardless_of_timeout(guard_env, monkeypatch):
    kills, reaps, _ = _scripted_guard(monkeypatch, [(0, b"+2468\nH\n"), (5, b"")], guard.configured_guard_timeout())
    assert kills == []
    assert reaps == [(5.0, {2468})]
