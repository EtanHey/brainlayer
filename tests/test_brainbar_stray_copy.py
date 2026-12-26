"""Which BrainBar copy may be asked to quit, and what happens when that is not certain."""

import os
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from brainlayer import brainbar_stray_copy as stray_copy

LABEL = "com.brainlayer.brainbar"
UID = os.getuid()


def job(rc=113, stdout=""):
    return lambda label, timeout: SimpleNamespace(returncode=rc, stdout=stdout)


@pytest.fixture
def host(monkeypatch, tmp_path):
    """Invented processes: {pid: (Process, executable)}. A signalled process quits unless it is stubborn."""
    executable = tmp_path / "BrainBar.app/Contents/MacOS/BrainBar"
    table, signals, stubborn = {}, [], set()

    def add(pid, path=executable, uid=UID, started=(100, 1), name="BrainBar"):
        table[pid] = (stray_copy.Process(pid, uid, started, name), path and os.path.realpath(path))

    def kill(pid, number):
        signals.append((pid, number))
        if pid not in stubborn:
            table.pop(pid, None)

    monkeypatch.setattr(stray_copy, "all_pids", lambda: list(table))
    monkeypatch.setattr(stray_copy, "process", lambda pid: table.get(pid, (None,))[0])
    monkeypatch.setattr(stray_copy, "executable_path", lambda pid: table[pid][1])
    monkeypatch.setattr(stray_copy.os, "kill", kill)
    monkeypatch.setattr(stray_copy, "loaded", job())
    return SimpleNamespace(
        executable=executable,
        add=add,
        table=table,
        signals=signals,
        stubborn=stubborn,
        end=lambda timeout=0.2: stray_copy.end_stray_copies(executable, LABEL, timeout=timeout),
    )


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(job(), id="job-not-loaded"),
        pytest.param(job(0, "\tstate = not running\n\tlast exit code = 0\n"), id="job-loaded-without-a-process"),
        pytest.param(job(0, "\tstate = running\n\tpid = 900\n"), id="job-has-its-own-process"),
    ],
)
def test_only_the_copy_outside_the_launchagent_is_asked_to_quit(host, monkeypatch, answer):
    monkeypatch.setattr(stray_copy, "loaded", answer)
    host.add(10)
    if "900" in answer(LABEL, 1).stdout:
        host.add(900)
    host.add(11, uid=UID + 1)
    host.add(12, path=host.executable.parents[3] / "Other.app/Contents/MacOS/BrainBar")
    host.add(13, path=host.executable.with_name("BrainBarDaemon"), name="BrainBarDaemon")
    host.add(14, path="/bin/tail", name="tail")
    assert host.end() == [10]
    assert host.signals == [(10, signal.SIGTERM)]


def test_nothing_to_do_does_not_ask_launchd(host, monkeypatch):
    monkeypatch.setattr(stray_copy, "loaded", lambda *a: pytest.fail("launchd was asked without a copy"))
    assert host.end() == [] and host.signals == []


def _refuse(error):
    def loaded(label, timeout):
        raise error

    return loaded


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(job(0, ""), id="empty-answer"),
        pytest.param(job(0, "\tstate = running\n"), id="running-without-a-pid"),
        pytest.param(job(0, "\tstate = something new\n"), id="state-we-do-not-know"),
        pytest.param(_refuse(RuntimeError("launchctl print failed: 5")), id="launchctl-failed"),
        pytest.param(_refuse(subprocess.TimeoutExpired("launchctl", 1)), id="launchctl-timed-out"),
    ],
)
def test_an_unclear_launchd_answer_stops_nothing(host, monkeypatch, answer):
    monkeypatch.setattr(stray_copy, "loaded", answer)
    host.add(10)
    with pytest.raises(stray_copy.IdentityUnknown):
        host.end()
    assert host.signals == []


def test_one_unreadable_copy_stops_nothing(host):
    host.add(10)
    host.add(11, path=None)
    with pytest.raises(stray_copy.IdentityUnknown):
        host.end()
    assert host.signals == []


def test_a_reused_pid_never_gets_the_signal(host, monkeypatch):
    """The copy exits while launchd answers, and another process takes its PID."""
    host.add(10)

    def answer(label, timeout):
        host.add(10, path="/bin/tail", started=(200, 1), name="tail")
        return SimpleNamespace(returncode=113, stdout="")

    monkeypatch.setattr(stray_copy, "loaded", answer)
    assert host.end() == []
    assert host.signals == [] and 10 in host.table


def test_a_copy_that_exits_by_itself_is_not_claimed(host, monkeypatch):
    host.add(10)

    def gone(pid, number):
        del host.table[pid]
        raise ProcessLookupError

    monkeypatch.setattr(stray_copy.os, "kill", gone)
    assert host.end() == []


def test_a_job_started_during_the_check_is_left_alone(host, monkeypatch):
    host.add(10)

    def answer(label, timeout):
        host.add(20)  # launchd starts our copy after the list was taken.
        return SimpleNamespace(returncode=0, stdout="\tstate = spawn scheduled\n")

    monkeypatch.setattr(stray_copy, "loaded", answer)
    assert host.end() == [10]
    assert host.signals == [(10, signal.SIGTERM)] and 20 in host.table


def test_a_copy_that_does_not_quit_is_named_and_never_forced(host):
    host.add(10)
    host.stubborn.add(10)
    with pytest.raises(TimeoutError, match="PID 10. Quit it, then try again"):
        host.end()
    assert host.signals == [(10, signal.SIGTERM)]


def test_a_truncated_process_list_is_not_trusted(monkeypatch):
    library = SimpleNamespace(proc_listallpids=lambda pids, size: 5 if pids is None else len(pids))
    monkeypatch.setattr(stray_copy, "_libproc", lambda: library)
    with pytest.raises(stray_copy.IdentityUnknown):
        stray_copy.all_pids()


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("cc"), reason="needs macOS and a C compiler")
def test_real_processes_are_told_apart_by_their_executable(brainbar_copy, monkeypatch):
    monkeypatch.setattr(stray_copy, "loaded", job())
    executable = brainbar_copy.executable
    copy = brainbar_copy.start()
    # It only claims the installed path in its arguments, as `ps` would show it.
    impostor = brainbar_copy.start(path=executable.parents[3] / "Other/BrainBar", argv=[str(executable)])
    assert stray_copy.end_stray_copies(executable, LABEL, timeout=5) == [copy.pid]
    assert copy.wait(timeout=5) == -signal.SIGTERM
    time.sleep(0.1)
    assert impostor.poll() is None


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("cc"), reason="needs macOS and a C compiler")
def test_the_kernel_identity_tells_two_runs_of_one_program_apart(brainbar_copy):
    before = time.time()
    first, second = (stray_copy.process(brainbar_copy.start().pid) for _ in range(2))
    assert first.uid == UID and first.name == "BrainBar"
    assert before - 1 <= first.started[0] <= time.time() + 1
    assert first.started < second.started
