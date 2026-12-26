"""Real-process lifecycle acceptance; all signals target privately owned PIDs."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from brainlayer.service_supervisor import Component, Supervisor

BOOT = """
import asyncio,sys
from pathlib import Path
from brainlayer.service_supervisor import Component,Supervisor
p=Path(sys.argv[1])
resistant="import signal,time,os; signal.signal(signal.SIGTERM,signal.SIG_IGN); open(%r,'w').write(str(os.getpid())); time.sleep(60)"
leaf=resistant % str(p/'descendant')
watch="import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',%r]); open(%r,'w').write('ready'); time.sleep(60)" % (leaf,str(p/'watch'))
drain=resistant % str(p/'drain')
s=Supervisor({'watch':Component((sys.executable,'-c',watch),exit_timeout=1),
 'drain':Component((sys.executable,'-c',drain),exit_timeout=.15),
 'off':Component((sys.executable,'-c',drain),enabled=False)},p/'control.sock',backoff=.3)
s.shutdown_timeout=.6
s.stable_uptime=.3
async def main():
 task=asyncio.create_task(s.run(install_signals=True))
 while s.guard is None and not task.done(): await asyncio.sleep(.01)
 if s.guard: (p/'guard').write_text(str(s.guard.pid))
 await task
asyncio.run(main())
"""


def exists(group):
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def eventually(probe, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe():
            return
        time.sleep(0.02)
    assert probe()


STDERR_TAIL = 4000


@contextmanager
def child_stderr(path, limit=STDERR_TAIL):
    """Attach the bounded tail of fixture-owned child stderr to a failing shutdown check.

    The original exception and traceback are re-raised unchanged; only a PEP 678 note is added.
    """
    try:
        yield
    except (AssertionError, subprocess.TimeoutExpired) as error:
        try:
            data = (path / "errors").read_bytes()
        except OSError as read_error:
            text = f"<unreadable: {read_error!r}>"
        else:
            omitted = max(0, len(data) - limit)
            text = (f"...[{omitted} earlier bytes omitted]\n" if omitted else "") + (
                data[omitted:].decode(errors="replace") or "<empty>"
            )
        error.add_note(f"fixture-owned child stderr (last {limit} bytes):\n{text}")
        raise


@pytest.fixture
def native():
    with tempfile.TemporaryDirectory(prefix="bl-s-", dir="/var/tmp") as directory:
        path, processes, groups = Path(directory), [], set()

        def request(action="status", component="*"):
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(0.6 if action == "status" else 2)
                client.connect(str(path / "control.sock"))
                client.sendall(json.dumps(dict(action=action, component=component)).encode() + b"\n")
                response = json.loads(client.makefile("rb").readline())
                groups.update(c["pid"] for c in response.get("components", {}).values() if c["pid"])
                return response

        def start():
            for name in ("watch", "drain", "descendant", "guard"):
                (path / name).unlink(missing_ok=True)
            output = (path / "errors").open("ab")
            process = subprocess.Popen((sys.executable, "-c", BOOT, str(path)), stderr=output)
            output.close()
            processes.append(process)

            def ready():
                assert process.poll() is None
                return all((path / n).exists() for n in ("descendant", "drain", "guard"))

            try:
                # Interpreter/import startup under CI load is not a lifecycle deadline.
                eventually(ready, timeout=10)
            except AssertionError:
                missing = [n for n in ("descendant", "drain", "guard") if not (path / n).exists()]
                pytest.fail(
                    f"supervisor startup failed: returncode={process.poll()}, missing={missing}, "
                    f"stderr={(path / 'errors').read_text()}"
                )
            snapshot = request()["components"]
            return process, snapshot, int((path / "guard").read_text())

        try:
            yield path, start, request
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()  # Never SIGCONT a frozen supervisor.
                process.wait(timeout=3)
            for group in groups:
                if exists(group):
                    os.killpg(group, signal.SIGKILL)
            eventually(lambda: not any(exists(g) for g in groups))


def test_startup_reports_early_supervisor_death(native, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "BOOT", "raise RuntimeError('injected startup failure')")
    with pytest.raises(pytest.fail.Exception, match="(?s)returncode=1.*injected startup failure"):
        native[1]()


def test_nonzero_shutdown_failure_carries_child_stderr(native, monkeypatch):
    boot = BOOT.replace(
        "asyncio.run(main())", "try: asyncio.run(main())\nfinally: raise RuntimeError('known child shutdown error')"
    )
    monkeypatch.setattr(sys.modules[__name__], "BOOT", boot)
    path, start, _ = native
    process, _, _ = start()
    process.terminate()
    with pytest.raises(AssertionError) as failure:
        with child_stderr(path):
            assert process.wait(timeout=2) == 0
    assert "assert 1 == 0" in str(failure.value)  # The original assertion survives unchanged.
    assert failure.traceback[-1].path == Path(__file__)
    assert "RuntimeError: known child shutdown error" in "\n".join(getattr(failure.value, "__notes__", ()))


def test_shutdown_wait_timeout_carries_bounded_child_stderr(tmp_path):
    with (tmp_path / "errors").open("ab") as output:
        script = "import sys,time; sys.stderr.write('x'*9000+'known wedge'); sys.stderr.flush(); time.sleep(60)"
        process = subprocess.Popen((sys.executable, "-c", script), stderr=output)
    try:
        eventually(lambda: (tmp_path / "errors").read_bytes().endswith(b"known wedge"))
        with pytest.raises(subprocess.TimeoutExpired) as failure:
            with child_stderr(tmp_path):
                process.wait(timeout=0.2)
    finally:
        process.kill()
        process.wait(timeout=3)
    notes = "\n".join(getattr(failure.value, "__notes__", ()))
    assert notes.endswith("known wedge") and "x" * STDERR_TAIL not in notes and "omitted" in notes


def test_healthy_supervisor_survives_slow_custody_write(native, monkeypatch):
    slow_journal = """
import time
from brainlayer.supervisor_guard import Custody
save=Custody._save
delayed=False
def slow_save(custody):
 global delayed
 save(custody)
 if custody.groups and not delayed:
  delayed=True
  time.sleep(.8)
Custody._save=slow_save
"""
    monkeypatch.setattr(sys.modules[__name__], "BOOT", BOOT.replace("s=Supervisor(", slow_journal + "\ns=Supervisor("))
    path, start, request = native
    process, initial, _ = start()
    assert request()["components"]["watch"]["pid"] == initial["watch"]["pid"]
    process.terminate()
    with child_stderr(path):
        assert process.wait(timeout=2) == 0


@pytest.mark.parametrize("death", [signal.SIGSTOP, signal.SIGKILL])
def test_guard_recovers_permanent_freeze_or_parent_death(native, death, monkeypatch):
    # Only intentional freeze acceptance needs a subsecond heartbeat deadline.
    monkeypatch.setattr(sys.modules[__name__], "BOOT", BOOT.replace("backoff=.3)", "backoff=.3,guard_timeout=.4)"))
    path, start, request = native
    process, before, _ = start()
    os.kill(process.pid, death)
    assert process.wait(timeout=2) == -signal.SIGKILL
    eventually(lambda: not any(exists(c["pid"]) for c in before.values() if c["pid"]))
    replacement, after, _ = start()
    assert all(after[n]["starts"] == 1 and after[n]["pid"] != before[n]["pid"] for n in ("watch", "drain"))
    replacement.terminate()
    with child_stderr(path):
        assert replacement.wait(timeout=2) == 0


def test_journal_recovers_if_guard_and_parent_both_die(native):
    path, start, request = native
    process, before, guard = start()
    os.kill(guard, signal.SIGKILL)
    process.kill()
    process.wait(timeout=2)
    assert any(exists(c["pid"]) for c in before.values() if c["pid"])
    replacement, after, _ = start()
    assert not any(exists(c["pid"]) for c in before.values() if c["pid"])
    assert after["off"]["pid"] is None
    replacement.terminate()
    with child_stderr(path):
        assert replacement.wait(timeout=2) == 0


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP, 0])
def test_total_shutdown_disarms_guard_and_stale_socket_restarts(native, stop_signal):
    path, start, request = native
    if not stop_signal:
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(path / "control.sock"))
    process, before, _ = start()
    began = time.monotonic()
    os.kill(process.pid, stop_signal or signal.SIGTERM)
    with child_stderr(path):
        assert process.wait(timeout=2) == 0
        assert time.monotonic() - began < 1.5
    assert not any(exists(c["pid"]) for c in before.values() if c["pid"])
    (path / "control.sock").touch()  # Stale endpoint must not cause a launchd crash loop.
    replacement, _, _ = start()
    duplicate = subprocess.run((sys.executable, "-c", BOOT, str(path)), capture_output=True, timeout=2)
    assert duplicate.returncode != 0 and b"lock" in duplicate.stderr.lower()
    assert request()["components"]["drain"]["starts"] == 1
    replacement.terminate()
    with child_stderr(path):
        assert replacement.wait(timeout=2) == 0


def test_crashed_group_cleanup_does_not_block_controls_and_off_is_skipped(native):
    path, start, request = native
    process, before, _ = start()
    os.kill(before["watch"]["pid"], signal.SIGKILL)
    eventually(lambda: request()["components"]["watch"]["pid"] is None)
    assert request()["components"]["drain"]["pid"] == before["drain"]["pid"]
    restarted = request("restart", "drain")
    assert restarted["components"]["drain"]["pid"] != before["drain"]["pid"]
    eventually(lambda: request()["components"]["watch"]["starts"] == 2)
    eventually(lambda: request()["components"]["watch"]["failures"] == 0)
    assert "error" not in request("resume")
    assert "error" not in request("restart")
    paused = request("pause", "watch")["components"]["watch"]
    assert paused["paused"] and paused["pid"] is None
    time.sleep(0.4)
    assert request()["components"]["watch"]["starts"] == paused["starts"]
    assert "error" in request("resume", "off")
    process.terminate()
    with child_stderr(path):
        assert process.wait(timeout=2) == 0


def test_retirement_and_constructor_remain_inactive(tmp_path):
    for name in ("enrichment", "com.brainlayer.enrichment"):
        with pytest.raises(ValueError, match="retired"):
            Supervisor({name: Component((sys.executable,))}, tmp_path / "unused.sock")
    inactive = Supervisor({"watch": Component((sys.executable,))}, tmp_path / "unused.sock")
    assert inactive.components["watch"].process is None and not inactive.path.exists()


@pytest.mark.parametrize(
    "stage,timeout,delay", [("spawn", 0.4, 0.9), ("record", 0.4, 0.9), ("record", 30, 31), ("forget", 0.4, 0.9)]
)
def test_slow_control_io_keeps_loop_and_guard_live(native, monkeypatch, stage, timeout, delay):
    from concurrent.futures import ThreadPoolExecutor

    from brainlayer.supervisor_adapters import SupervisorCommands

    injection = f"""
import time
import brainlayer.service_supervisor as module
from brainlayer.supervisor_guard import Custody
original = module.gated_spawn if {stage!r} == 'spawn' else getattr(Custody, {stage!r})
def slow(*args, **kwargs):
 if (p/'slow').exists() and ({stage!r} != 'record' or args[2] is not None):
  (p/'slow').unlink()
  (p/'entered').touch()
  time.sleep({delay})
 return original(*args, **kwargs)
if {stage!r} == 'spawn': module.gated_spawn = slow
else: setattr(Custody, {stage!r}, slow)
"""
    boot = BOOT.replace("s=Supervisor(", injection + "\ns=Supervisor(")
    monkeypatch.setattr(
        sys.modules[__name__], "BOOT", boot.replace("backoff=.3)", f"backoff=.3,guard_timeout={timeout})")
    )
    path, start, request = native
    process, before, _ = start()
    client = SupervisorCommands(path / "control.sock", lambda args: None)
    (path / "slow").touch()
    with ThreadPoolExecutor() as executor:
        pending = executor.submit(client.request, "restart", "drain", timeout=delay + 5)
        eventually(lambda: (path / "entered").exists())
        try:
            # A status client must still run while the mutation is waiting on real blocking I/O.
            during = request()
            assert "components" in during
            assert during["components"]["drain"]["pid"] is None  # Gated startup is not readiness.
            after = pending.result(timeout=delay + 5)
        except (OSError, ValueError):
            # Before the fix the real guard kills this exact parent at its unchanged deadline.
            if process.poll() is None:
                process.wait(timeout=timeout + 3)
            assert process.returncode != -signal.SIGKILL, f"guard killed parent during {stage}"
            raise
    assert after["drain"]["starts"] == before["drain"]["starts"] + 1
    assert request()["components"]["drain"]["pid"] == after["drain"]["pid"]
    process.terminate()
    with child_stderr(path):
        assert process.wait(timeout=2) == 0


def test_disconnected_control_runs_mutation_once(native):
    path, start, request = native
    process, before, _ = start()
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path / "control.sock"))
        client.sendall(b'{"action":"restart","component":"drain"}\n')
        client.shutdown(socket.SHUT_RDWR)
    eventually(lambda: request()["components"]["drain"]["starts"] == before["drain"]["starts"] + 1)
    assert request()["components"]["watch"]["pid"] == before["watch"]["pid"]
    process.terminate()
    with child_stderr(path):
        assert process.wait(timeout=2) == 0
    assert "Unhandled exception" not in (path / "errors").read_text()


def test_cancelled_start_retains_writer_lock_until_worker_finishes(tmp_path, monkeypatch):
    import asyncio
    import threading

    async def scenario():
        supervisor = Supervisor({}, tmp_path / "unused")
        entered, release, finished = threading.Event(), threading.Event(), []

        def write(child):
            entered.set()
            release.wait(5)
            finished.append(True)

        monkeypatch.setattr(supervisor, "_start", write)
        task = supervisor._schedule_start(Component(("unused",)))
        try:
            while not entered.is_set():
                await asyncio.sleep(0.01)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0.01)
                assert not task.done() and supervisor.io_lock.locked() and not finished
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert finished and not supervisor.io_lock.locked() and not supervisor.operations

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["birth", "unexpected"])
def test_start_failure_keeps_heartbeating_without_releasing_or_orphaning_child(native, monkeypatch, caplog, failure):
    import asyncio

    import brainlayer.service_supervisor as module

    path, _, _ = native
    spawned, records, sent = [], [], []
    spawn, record = module.gated_spawn, module.Custody.record

    def tracked_spawn(*args, **kwargs):
        process, gate = spawn(*args, **kwargs)
        spawned.append(process)
        return process, gate

    def tracked_record(*args):
        records.append(args[1:])
        return record(*args)

    monkeypatch.setattr(module, "gated_spawn", tracked_spawn)
    monkeypatch.setattr(module.Custody, "record", tracked_record)
    monkeypatch.setattr(module, "start_time", lambda pid: None)

    async def scenario():
        marker = path / "executed"
        child = Component((sys.executable, "-c", f"open({str(marker)!r},'w').close()"))
        supervisor = Supervisor({"test": child}, path / "control.sock", backoff=60)
        send = supervisor._send

        def tracked_send(line):
            sent.append(line)
            send(line)

        def unexpected(component):
            raise ValueError("injected startup explosion")

        monkeypatch.setattr(supervisor, "_send", tracked_send)
        if failure == "unexpected":
            monkeypatch.setattr(supervisor, "_start", unexpected)
        task = asyncio.create_task(supervisor.run())

        async def until(probe):
            while not probe():
                if task.done():
                    await task
                    pytest.fail("supervisor stopped during startup failure")
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(until(lambda: child.failures == 1 and child.startup is None), 5)
            assert child.error == (
                "cannot establish child birth identity"
                if failure == "birth"
                else "startup failed: injected startup explosion"
            )
            assert child.retry_at > time.monotonic() and child.starts == 0 and child.process is None
            assert not marker.exists() and not records and not supervisor.custody.groups
            assert not any(line.startswith("+") for line in sent)
            assert len(spawned) == (failure == "birth")
            for process in spawned:
                assert process.returncode == 1 and not exists(process.pid)
                with pytest.raises(ChildProcessError):
                    os.waitpid(process.pid, os.WNOHANG)
            pulses = sent.count("H")
            await asyncio.wait_for(until(lambda: sent.count("H") >= pulses + 2), 5)
            if failure == "unexpected":
                assert "supervisor component startup failed" in caplog.text
                assert "ValueError: injected startup explosion" in caplog.text
        finally:
            supervisor.stop.set()
            try:
                await task
            finally:
                for process in spawned:
                    process.wait(timeout=2)

    asyncio.run(scenario())


@pytest.mark.parametrize("wedge", ["loop", "worker"])
def test_guard_kills_wedged_loop_or_overdue_io_and_reaps(native, monkeypatch, wedge):
    injection = f"""
import time
import brainlayer.service_supervisor as module
original = module.gated_spawn
def stuck(*args, **kwargs):
 if (p/'wedge').exists():
  while True: time.sleep(.05)
 return original(*args, **kwargs)
if {wedge!r} == 'worker': module.gated_spawn = stuck
else:
 tick = Supervisor._tick
 def blocked(self):
  if (p/'wedge').exists():
   while True: time.sleep(.05)
  return tick(self)
 Supervisor._tick = blocked
"""
    boot = BOOT.replace("s=Supervisor(", injection + "\ns=Supervisor(")
    boot = boot.replace("backoff=.3)", "backoff=.3,guard_timeout=.4,operation_timeout=.5)")
    monkeypatch.setattr(sys.modules[__name__], "BOOT", boot)
    path, start, _ = native
    process, before, _ = start()
    (path / "wedge").touch()
    if wedge == "worker":
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path / "control.sock"))
            client.sendall(b'{"action":"restart","component":"drain"}\n')
    assert process.wait(timeout=3) == -signal.SIGKILL
    eventually(lambda: not any(exists(c["pid"]) for c in before.values() if c["pid"]))


@pytest.mark.parametrize("failure", ["write", "drain", "wait_closed"])
def test_control_disconnect_is_expected_but_other_errors_surface(tmp_path, monkeypatch, failure):
    import asyncio

    monkeypatch.setattr("brainlayer.service_supervisor.peer_uid", lambda sock: os.getuid())

    class Writer:
        closed = False

        def get_extra_info(self, key):
            return None

        def write(self, data):
            if failure == "write":
                raise BrokenPipeError("peer left")

        async def drain(self):
            if failure == "drain":
                raise ConnectionResetError("peer left")

        def close(self):
            self.closed = True

        async def wait_closed(self):
            raise BrokenPipeError("peer left")

    async def scenario():
        reader, writer = asyncio.StreamReader(), Writer()
        reader.feed_data(b'{"action":"status"}\n')
        await Supervisor({}, tmp_path / "unused")._control(reader, writer)
        assert writer.closed
        writer.wait_closed = unexpected
        reader.feed_data(b'{"action":"status"}\n')
        with pytest.raises(RuntimeError, match="unexpected"):
            await Supervisor({}, tmp_path / "unused")._control(reader, writer)

    async def unexpected():
        raise RuntimeError("unexpected")

    asyncio.run(scenario())


@pytest.mark.parametrize("slow_forget", [False, True], ids=["normal", "slow-forget"])
def test_overdue_operation_records_reason_before_heartbeat_suppression(native, monkeypatch, slow_forget):
    injection = f"""
import time
import brainlayer.service_supervisor as module
original = module.gated_spawn
def stuck(*args, **kwargs):
 if (p/'wedge').exists():
  while True: time.sleep(.05)
 return original(*args, **kwargs)
module.gated_spawn = stuck
from brainlayer.supervisor_guard import Custody
forget = Custody.forget
def slow_forget(*args, **kwargs):
 if {slow_forget!r} and (p/'wedge').exists(): time.sleep(.7)
 return forget(*args, **kwargs)
Custody.forget = slow_forget
"""
    boot = BOOT.replace("s=Supervisor(", injection + "\ns=Supervisor(")
    # Ordinary custody I/O can take longer on a loaded runner; the spawn wedge never ends.
    boot = boot.replace("backoff=.3)", "backoff=.3,guard_timeout=.4,operation_timeout=2)")
    monkeypatch.setattr(sys.modules[__name__], "BOOT", boot)
    path, start, _ = native
    process, before, _ = start()
    (path / "wedge").touch()
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path / "control.sock"))
        client.sendall(b'{"action":"restart","component":"drain"}\n')
    assert process.wait(timeout=6) == -signal.SIGKILL
    eventually(lambda: not any(exists(c["pid"]) for c in before.values() if c["pid"]))
    rows = [json.loads(line) for line in (path / "operation-events.jsonl").read_text().splitlines()]
    row = next((row for row in rows if row["event"] == "heartbeat-suppressed"), None)
    assert row is not None, "missing heartbeat-suppressed event"
    assert row["reason"] == "operation-overdue" and row["operation"] == "spawn:drain"
    assert row["age_s"] >= row["budget_s"] == 2
    assert row["deadline_monotonic"] == row["started_monotonic"] + 2
    assert row["parent_pid"] == process.pid and row["parent_start_time"]
    timeouts = [json.loads(line) for line in (path / "guard-events.jsonl").read_text().splitlines()]
    timeout = next((row for row in timeouts if row["event"] == "guard-timeout"), None)
    assert timeout is not None, "missing guard-timeout event"
    assert timeout["ts"] >= row["ts"]


def test_blocking_callable_without_qualname_is_tracked_before_start(tmp_path):
    import asyncio
    from functools import partial

    async def scenario():
        supervisor = Supervisor({}, tmp_path / "unused")
        assert await supervisor._blocking(partial(int, "42")) == 42
        assert not supervisor.operations

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["scheduler", "startup-error", "formatting"])
@pytest.mark.parametrize("journal", ["available", "unavailable"])
def test_slow_scheduler_logging_does_not_block_status(native, monkeypatch, stage, journal):
    import asyncio
    import logging
    import threading
    import traceback

    from brainlayer.supervisor_adapters import SupervisorCommands
    from brainlayer.supervisor_diagnostics import DiagnosticSink

    path = native[0]
    ready, release = threading.Event(), threading.Event()
    replies, errors, messages = [], [], []
    original_format = traceback.format_exception

    def blocked_format(*args, **kwargs):
        ready.set()
        assert release.wait(5)
        return original_format(*args, **kwargs)

    if stage == "formatting":
        monkeypatch.setattr(traceback, "format_exception", blocked_format)

    class BlockedLog(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())
            if stage != "formatting":
                ready.set()
                assert release.wait(5)

    logger = logging.getLogger("brainlayer.service_supervisor")
    monkeypatch.setattr(logger, "handlers", [BlockedLog()])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    child = Component((sys.executable, "-c", "pass"), interval=1, enabled=False)
    child.retry_at = time.monotonic() - 12
    supervisor = Supervisor({"probe": child}, path / "control.sock")
    journal_path = path / "operations.jsonl" if journal == "available" else path / "missing" / "operations.jsonl"
    supervisor.diagnostics = DiagnosticSink.open(journal_path, journal_optional=True)

    def request():
        try:
            assert ready.wait(5)
            replies.append(SupervisorCommands(supervisor.path, lambda _: None).request())
        except BaseException as exc:
            errors.append(exc)
        finally:
            release.set()

    def report():
        try:
            if stage == "scheduler":
                supervisor._report_interval_delay(child, "scheduler-gap")
            else:
                child.interval = 0
                child.startup = asyncio.get_running_loop().create_future()
                child.startup.set_exception(RuntimeError("private startup failure"))
                supervisor._tick()
        finally:
            ready.set()

    async def scenario():
        async with await asyncio.start_unix_server(supervisor._control, path=str(supervisor.path)):
            supervisor.path.chmod(0o600)
            client = threading.Thread(target=request)
            client.start()
            asyncio.get_running_loop().call_soon(report)
            try:
                await asyncio.to_thread(client.join, 6)
                assert not client.is_alive()
            finally:
                release.set()
                client.join(1)

    try:
        asyncio.run(scenario())
    finally:
        supervisor.diagnostics.close(drain=2)
    assert not errors, errors
    assert replies and "probe" in replies[0]
    if journal == "available":
        events = [json.loads(line) for line in journal_path.read_text().splitlines()]
        assert events[0]["event"] == ("interval-delayed" if stage == "scheduler" else "component-startup-failed")
        assert events[0]["component"] == "probe"
    else:
        assert not journal_path.exists()
        assert "journal unavailable" in messages.pop(0)
    assert len(messages) == 1
    assert (
        "periodic component probe delayed" if stage == "scheduler" else "RuntimeError: private startup failure"
    ) in messages[0]


def test_supervisor_guard_timeout_defaults_to_120_and_reads_override(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "brainlayer.env"))
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS", raising=False)
    assert Supervisor({}, tmp_path / "s.sock").guard_timeout == 120
    monkeypatch.setenv("BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS", "240")
    assert Supervisor({}, tmp_path / "s.sock").guard_timeout == 240
    assert Supervisor({}, tmp_path / "s.sock", guard_timeout=0.4).guard_timeout == 0.4  # Explicit wins.
    monkeypatch.setenv("BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError, match="BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS"):
        Supervisor({}, tmp_path / "s.sock")


@pytest.mark.parametrize("target", ["brainbar-activation", "*"])
def test_socket_restart_forces_ready_activation(tmp_path, monkeypatch, target):
    import asyncio

    from brainlayer.brainbar_auto_activation import ActivationCheck
    from brainlayer.brainbar_identity import JOBS

    # Relative socket name keeps long worktree paths within the Unix socket limit.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"stage": "ready", "identity": {"app": str(tmp_path)}}))
    state.with_suffix(".lock").touch()
    for label, _ in JOBS:
        (tmp_path / f"{label}.plist").touch()
    (tmp_path / "Contents/MacOS").mkdir(parents=True)
    (tmp_path / "Contents/MacOS/BrainBar").touch()
    (tmp_path / "Contents/Info.plist").touch()
    check = ActivationCheck(tmp_path, state, tmp_path / "update")
    assert not check.skip()
    check.ready = True
    assert check.skip()
    activation = Component((sys.executable, "-c", "pass"), interval=5, activation_check=check)
    other = Component((sys.executable, "-c", "pass"), interval=60)
    for component in (activation, other):
        component.schedule_after(180)
    supervisor = Supervisor({"brainbar-activation": activation, "watch": other}, Path("control.sock"))

    async def scenario():
        task = asyncio.create_task(supervisor.run())
        try:
            async with asyncio.timeout(15):
                while supervisor.guard is None and not task.done():
                    await asyncio.sleep(0.01)
                reader, writer = await asyncio.open_unix_connection(str(supervisor.path))
                try:
                    writer.write(json.dumps({"action": "restart", "component": target}).encode() + b"\n")
                    response = json.loads(await reader.readline())
                finally:
                    writer.close()
                    await writer.wait_closed()
                assert "error" not in response, response
                assert response["components"]["brainbar-activation"]["starts"] == 1
                assert other.starts == int(target == "*")
        finally:
            supervisor.stop.set()
            await task

    asyncio.run(scenario())
