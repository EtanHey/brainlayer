"""Which BrainBar copy may be asked to quit, and what happens when that is not certain."""

import ctypes
import errno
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
    executable.parent.mkdir(parents=True)
    executable.touch()
    table, signals, stubborn, unclear = {}, [], set(), set()

    def add(pid, path=executable, uid=UID, started=(100, 1), name="BrainBar"):
        table[pid] = (stray_copy.Process(pid, uid, started, name), path and os.path.realpath(path))

    def kill(pid, number):
        signals.append((pid, number))
        if pid not in stubborn:
            table.pop(pid, None)

    def process(pid):
        if pid in unclear:
            raise stray_copy.IdentityUnknown(f"PID {pid} could not be read")
        return table.get(pid, (None,))[0]

    monkeypatch.setattr(stray_copy, "all_pids", lambda: list(table))
    monkeypatch.setattr(stray_copy, "process", process)
    monkeypatch.setattr(stray_copy, "executable_path", lambda pid: table[pid][1])
    monkeypatch.setattr(stray_copy.os, "kill", kill)
    monkeypatch.setattr(stray_copy, "loaded", job())
    return SimpleNamespace(
        executable=executable,
        add=add,
        table=table,
        signals=signals,
        stubborn=stubborn,
        unclear=unclear,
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
        pytest.param(job(0, "\tstate = running\n\tpid = 0\n"), id="pid-zero"),
        pytest.param(job(0, "\tstate = running\n\tpart = {\n\t\tpid = 10\n\t}\n"), id="pid-of-a-part"),
        pytest.param(job(0, "\tpart = {\n\t\tstate = exited\n\t}\n"), id="state-of-a-part"),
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
    """The copy exits while launchd answers, and a new run of the same program takes its PID."""
    host.add(10)

    def answer(label, timeout):
        host.add(10, started=(200, 1))
        return SimpleNamespace(returncode=113, stdout="")

    monkeypatch.setattr(stray_copy, "loaded", answer)
    assert host.end() == []
    assert host.signals == [] and 10 in host.table


def test_second_copy_revalidated_after_first_signal(host, monkeypatch):
    host.add(10)
    host.add(11)
    kill = stray_copy.os.kill
    replacement = host.executable.with_name("Other")

    def reuse_second_pid(pid, number):
        kill(pid, number)
        if pid == 10:
            host.add(11, path=replacement, started=(200, 1))

    monkeypatch.setattr(stray_copy.os, "kill", reuse_second_pid)
    ended = host.end()
    assert host.signals == [(10, signal.SIGTERM)]
    assert ended == [10]
    assert host.table[11] == (stray_copy.Process(11, UID, (200, 1), "BrainBar"), os.path.realpath(replacement))


def _moved_away(host):
    host.add(10, path=host.executable.parents[3] / "Old.app/Contents/MacOS/BrainBar")


def _replaced(host):
    new = host.executable.with_name("new")
    new.touch()
    new.replace(host.executable)


def _second_copy_unclear(host):
    host.unclear.add(11)


def test_two_stable_copies_both_quit(host):
    host.add(10)
    host.add(11)
    assert host.end() == [10, 11]
    assert host.signals == [(10, signal.SIGTERM), (11, signal.SIGTERM)]


def _second_copy_changed_path(host):
    host.add(11, path=host.executable.with_name("Other"))


@pytest.mark.parametrize("change", [_second_copy_unclear, _second_copy_changed_path, _replaced])
def test_uncertainty_after_first_signal_stops_further_signals(host, monkeypatch, change):
    host.add(10)
    host.add(11)
    host.add(12)
    kill = stray_copy.os.kill

    def change_after_first(pid, number):
        kill(pid, number)
        if pid == 10:
            change(host)

    monkeypatch.setattr(stray_copy.os, "kill", change_after_first)
    with pytest.raises(stray_copy.IdentityUnknown):
        host.end()
    assert host.signals == [(10, signal.SIGTERM)]
    assert set(host.table) == {11, 12}


@pytest.mark.parametrize("change", [_moved_away, _replaced, _second_copy_unclear])
def test_a_change_while_launchd_answers_stops_nothing(host, monkeypatch, change):
    host.add(10)
    host.add(11)

    def answer(label, timeout):
        change(host)
        return SimpleNamespace(returncode=113, stdout="")

    monkeypatch.setattr(stray_copy, "loaded", answer)
    with pytest.raises(stray_copy.IdentityUnknown):
        host.end()
    assert host.signals == []


@pytest.mark.parametrize(
    "size,error,gone",
    [
        pytest.param(0, errno.ESRCH, True, id="no-such-process"),
        pytest.param(0, errno.EPERM, True, id="another-users"),
        pytest.param(0, errno.EIO, False, id="failed-read"),
        pytest.param(0, 0, False, id="failed-without-a-reason"),
        pytest.param(100, 0, False, id="short-read"),
    ],
)
def test_only_no_such_process_counts_as_gone(monkeypatch, size, error, gone):
    def proc_pidinfo(*args):
        ctypes.set_errno(error)
        return size

    monkeypatch.setattr(stray_copy, "_libproc", lambda: SimpleNamespace(proc_pidinfo=proc_pidinfo))
    if gone:
        assert stray_copy.process(10) is None
    else:
        with pytest.raises(stray_copy.IdentityUnknown):
            stray_copy.process(10)


@pytest.fixture
def clock(monkeypatch):
    """A made-up clock: only sleeping and the steps of a test move it."""
    now = SimpleNamespace(seconds=0.0, sleeps=[])

    def sleep(seconds):
        now.sleeps.append(seconds)
        now.seconds += seconds

    monkeypatch.setattr(stray_copy, "time", SimpleNamespace(monotonic=lambda: now.seconds, sleep=sleep))
    return now


@pytest.mark.parametrize("quits", [True, False])
def test_an_unclear_read_while_waiting_is_not_an_exit(host, clock, monkeypatch, quits):
    host.add(10)
    monkeypatch.setattr(stray_copy.os, "kill", lambda pid, number: host.unclear.add(pid))
    sleep = stray_copy.time.sleep

    def readable_again(seconds):
        sleep(seconds)
        if quits:
            host.unclear.clear()
            host.table.clear()

    stray_copy.time.sleep = readable_again
    if quits:
        assert host.end() == [10] and len(clock.sleeps) == 1
    else:
        with pytest.raises(TimeoutError, match="PID 10. Quit it, then try again"):
            host.end()


def test_a_slow_check_leaves_no_time_for_a_signal(host, clock, monkeypatch):
    host.add(10)
    budgets = []

    def slow_list():
        clock.seconds += 0.75
        return [10]

    def slow_answer(label, timeout):
        budgets.append(timeout)
        clock.seconds += 0.5
        return SimpleNamespace(returncode=113, stdout="")

    monkeypatch.setattr(stray_copy, "all_pids", slow_list)
    monkeypatch.setattr(stray_copy, "loaded", slow_answer)
    with pytest.raises(TimeoutError):
        host.end(timeout=1)
    assert budgets == [0.25] and host.signals == []


def test_the_time_is_checked_before_each_signal(host, clock, monkeypatch):
    host.add(10)
    host.add(11)
    kill = stray_copy.os.kill

    def slow_kill(pid, number):
        kill(pid, number)
        clock.seconds += 1

    monkeypatch.setattr(stray_copy.os, "kill", slow_kill)
    with pytest.raises(TimeoutError):
        host.end(timeout=1)
    assert host.signals == [(10, signal.SIGTERM)]


@pytest.mark.parametrize("stubborn", [True, False])
def test_signal_deadline_names_partial_progress(host, clock, monkeypatch, stubborn):
    host.add(10)
    host.add(11)
    if stubborn:
        host.stubborn.add(10)
    kill = stray_copy.os.kill

    def slow_kill(pid, number):
        kill(pid, number)
        clock.seconds += 1

    monkeypatch.setattr(stray_copy.os, "kill", slow_kill)
    with pytest.raises(TimeoutError, match="PID 10") as error:
        host.end(timeout=1)
    assert error.value.ended == ([] if stubborn else [10])
    assert error.value.pending == ([10] if stubborn else [])
    assert host.signals == [(10, signal.SIGTERM)] and not clock.sleeps


def test_the_last_sleep_ends_at_the_deadline(host, clock):
    host.add(10)
    host.stubborn.add(10)
    with pytest.raises(TimeoutError):
        host.end(timeout=0.125)
    assert clock.seconds == 0.125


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
