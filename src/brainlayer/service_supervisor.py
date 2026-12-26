"""Resident job supervision with guarded child custody and a responsive control socket."""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path

from brainlayer import supervisor_guard
from brainlayer.brainbar_auto_activation import ActivationCheck, AutoActivator
from brainlayer.brainbar_update_custody import UpdateInProgress, live_update_pid, update_custody, verified_replacement
from brainlayer.paths import supervisor_socket_path
from brainlayer.supervisor_diagnostics import DiagnosticSink, emit
from brainlayer.supervisor_guard import Custody, gated_spawn, launch_guard, peer_uid, start_time, stop_group


def child_environment(env):
    """Launchd-like base; unrelated supervisor configuration never reaches children."""
    keys = ("HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "__CF_USER_TEXT_ENCODING")
    return {k: os.environ[k] for k in keys if k in os.environ} | {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"} | env


@dataclass
class Component:
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    stdout: Path | None = None
    stderr: Path | None = None
    enabled: bool = True
    exit_timeout: float = 60
    cwd: Path | None = None
    interval: float = 0
    run_timeout: float = 300
    policy: dict = field(default_factory=dict)
    backoff: float | None = None
    update_root: Path | None = None
    activation_check: ActivationCheck | None = None
    process: subprocess.Popen | None = field(default=None, init=False)
    paused: bool = field(default=False, init=False)
    pause_owner: str = field(default="", init=False)
    starts: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)
    retry_at: float = field(default=0, init=False)
    retry_wall_at: float | None = field(default=None, init=False)
    error: str = field(default="", init=False)
    started_at: float = field(default=0, init=False)
    cleanup: asyncio.Task | None = field(default=None, init=False)
    startup: asyncio.Task | None = field(default=None, init=False)
    last_exit_code: int | None = field(default=None, init=False)
    last_run_at: float | None = field(default=None, init=False)
    cleanup_retry_at: float = field(default=0, init=False)
    delay_reason: str = field(default="", init=False)
    delay_reported_at: float = field(default=0, init=False)

    def schedule_after(self, delay):
        self.retry_at = time.monotonic() + delay
        self.retry_wall_at = time.time() + delay if self.interval else None

    def retry_delay(self):
        # Keep retry_at in uptime units for existing callers. The paired wall deadline
        # also makes periodic work due after sleep, when Darwin uptime barely advances.
        delay = self.retry_at - time.monotonic()
        if self.interval and self.retry_wall_at is not None:
            delay = min(delay, self.retry_wall_at - time.time())
        return delay

    def status(self):
        return dict(
            configured=self.enabled,
            exit_timeout=self.exit_timeout,
            paused=self.paused,
            pause_owner=self.pause_owner,
            pid=self.process.pid
            if self.process and self.process.poll() is None and (self.startup is None or self.startup.done())
            else None,
            starts=self.starts,
            failures=self.failures,
            error=self.error,
            interval=self.interval,
            last_exit_code=self.last_exit_code,
            last_run_at=self.last_run_at,
            next_run_at=time.time() + max(0, self.retry_delay())
            if self.interval and self.enabled and not self.paused
            else None,
        )


@dataclass
class Operation:
    label: str
    started: float
    deadline: float
    reported: bool = False


class Supervisor:
    def __init__(
        self,
        components: dict[str, Component],
        path: Path | None = None,
        *,
        backoff: float = 10,
        guard_timeout: float | None = None,
        shutdown_timeout: float = 15,
        stable_uptime: float = 60,
        operation_timeout: float = 120,
    ):
        if any(name.removeprefix("com.brainlayer.") in {"enrich", "enrichment"} for name in components):
            raise ValueError("enrichment is retired")
        if guard_timeout is None:
            guard_timeout = supervisor_guard.configured_guard_timeout()
        if not all(
            math.isfinite(v) and v > 0
            for v in (backoff, guard_timeout, shutdown_timeout, stable_uptime, operation_timeout)
        ) or not all(map(self._valid_component, components.values())):
            raise ValueError("commands and timing bounds must be valid")
        self.components, self.path = components, path if path is not None else supervisor_socket_path()
        prefix = Path(sys.prefix).resolve()
        self.keg_path = prefix.parent.parent if prefix.name == "venv" and prefix.parent.name == "libexec" else None
        self.backoff, self.guard_timeout = backoff, guard_timeout
        self.shutdown_timeout, self.stable_uptime = shutdown_timeout, stable_uptime
        self.stop, self.lock = asyncio.Event(), asyncio.Lock()
        self.guard: subprocess.Popen | None = None
        self.custody, self.deadline = None, None
        self.recovery = None
        self.recovery_at = 0
        self.io_lock, self.operations = asyncio.Lock(), {}
        self.operation_timeout = operation_timeout
        self.diagnostics = None
        self.parent_birth = None

    @staticmethod
    def _valid_component(child):
        return (
            bool(child.argv)
            and math.isfinite(child.exit_timeout)
            and child.exit_timeout >= 0
            and math.isfinite(child.interval)
            and child.interval >= 0
            and math.isfinite(child.run_timeout)
            and child.run_timeout > 0
        )

    async def _blocking(self, operation, *args, label=None):
        """Keep loop progress observable; never abandon a worker holding custody on cancellation."""
        label = label or getattr(operation, "__qualname__", type(operation).__name__)
        began = time.monotonic()
        worker = asyncio.get_running_loop().run_in_executor(None, operation, *args)
        self.operations[worker] = Operation(label, began, began + self.operation_timeout)
        cancelled = None
        try:
            while True:
                try:
                    result = await asyncio.shield(worker)
                    break
                except asyncio.CancelledError as exc:
                    cancelled = exc
            if cancelled is not None:
                raise cancelled
            return result
        finally:
            self.operations.pop(worker, None)

    def _heartbeat_allowed(self):
        now = time.monotonic()
        overdue = [op for op in self.operations.values() if now >= op.deadline]
        for op in overdue:
            if not op.reported:
                emit(
                    self.diagnostics,
                    event="heartbeat-suppressed",
                    reason="operation-overdue",
                    operation=op.label,
                    started_monotonic=op.started,
                    deadline_monotonic=op.deadline,
                    age_s=now - op.started,
                    budget_s=self.operation_timeout,
                    parent_pid=os.getpid(),
                    parent_start_time=self.parent_birth,
                    guard_pid=self.guard.pid if self.guard else None,
                )
                op.reported = True
        return not overdue

    async def _start_pending(self, child):
        # No filesystem work on the event loop or under the shared journal lock.
        if child.activation_check and await self._blocking(child.activation_check.skip):
            child.schedule_after(child.interval)
            return
        async with self.io_lock:  # Spawn/record/forget share one durable journal writer.
            if not self.stop.is_set() and not child.paused:
                name = next((name for name, component in self.components.items() if component is child), "unregistered")
                await self._blocking(self._start, child, label=f"spawn:{name}")

    def _schedule_start(self, child):
        if child.startup is None:
            child.startup = asyncio.create_task(self._start_pending(child))
        return child.startup

    @staticmethod
    async def _wait_start(child):
        if child.startup is not None:
            startup = child.startup
            await asyncio.shield(startup)
            if child.startup is startup:
                child.startup = None

    def status(self) -> dict:
        return {"components": {name: child.status() for name, child in self.components.items()}}

    def _send(self, line: str):
        os.write(self.guard.stdin.fileno(), (line + "\n").encode())

    async def _reap(self, child: Component):
        process = child.process
        if process is None:
            return
        await stop_group(
            process,
            child.exit_timeout,
            lambda: (self.deadline, self.shutdown_timeout / 2) if self.deadline is not None else None,
        )
        async with self.io_lock:
            await self._blocking(self.custody.forget, self.guard, process.pid)
        child.cleanup_retry_at = 0
        child.process = None

    async def _stop_child(self, child: Component):
        await self._wait_start(child)  # A gated launch must finish before reaping or releasing custody.
        if child.cleanup is None:
            child.cleanup = asyncio.create_task(self._reap(child))
        await asyncio.shield(child.cleanup)
        child.cleanup = None

    def _failed(self, child: Component, error: str):
        child.failures += 1
        child.error = error
        self._report_interval_delay(child, "startup-failed")
        child.schedule_after(min(300, (child.backoff or self.backoff) * 2 ** min(child.failures - 1, 30)))

    def _report_interval_delay(self, child, reason):
        if not child.interval:
            return
        now = time.monotonic()
        if child.delay_reason == reason and now - child.delay_reported_at < 60:
            return
        child.delay_reason, child.delay_reported_at = reason, now
        name = next((name for name, component in self.components.items() if component is child), None)
        if name is None:
            return
        delay = max(0, -child.retry_delay()) if child.retry_at else 0
        emit(
            self.diagnostics,
            event="interval-delayed",
            component=name,
            reason=reason,
            delay_s=delay,
            pid=child.process.pid if child.process else None,
            pause_owner=child.pause_owner,
            error=child.error,
        )

    def _startup_fds(self, files, child):
        if child.update_root is None:
            return {}
        try:
            lease = files.enter_context(update_custody(child.update_root))
        except UpdateInProgress:
            # Consolidation needs continuous jobs from the exact verified replacement.
            if child.interval or not verified_replacement(child.update_root, self.keg_path):
                raise
            return {}
        # Interval work retains custody until exit. Continuous jobs release it
        # after startup registration and are drained separately.
        return {"extra_fds": (lease,)} if child.interval else {}

    def _defer_start_for_update(self, child):
        if child is self.components.get("brainbar-activation"):
            activation = AutoActivator(
                Path.home() / "Library/LaunchAgents",
                self.path.with_name("brainbar-activation.json"),
                update_root=child.update_root,
            )
            alerts = child.env.get("BRAINLAYER_JOB_ALERT_PATH")
            activation.note_update_deferral(True, alerts_path=Path(alerts) if alerts else None)
        child.error = "BrainBar is updating"
        self._report_interval_delay(child, "brainbar-update")
        child.schedule_after(min(child.interval or 5, 5))

    def _start(self, child: Component):
        gate = None
        unidentified = None
        try:
            with ExitStack() as files:
                files.enter_context(
                    supervisor_guard.component_gate(self.path.parent, operation="supervisor:" + " ".join(child.argv))
                )
                spawn_options = self._startup_fds(files, child)
                stdout = files.enter_context(child.stdout.open("ab")) if child.stdout else None
                stderr = files.enter_context(child.stderr.open("ab")) if child.stderr else None
                child.process, gate = gated_spawn(
                    child.argv,
                    child_environment(child.env),
                    stdout,
                    stderr,
                    cwd=child.cwd,
                    policy=child.policy,
                    **spawn_options,
                )
                birth = start_time(child.process.pid)
                if birth is None:
                    unidentified = child.process
                    self._failed(child, "cannot establish child birth identity")
                    return
                self.custody.record(child.process.pid, birth)
                self._send(f"+{child.process.pid}")
                os.write(gate, b"R")
                child.starts += 1
                child.started_at, child.error = time.monotonic(), ""
                child.last_run_at = time.time()
                child.delay_reason = ""
                if child.interval:
                    child.schedule_after(child.interval)
        except UpdateInProgress:
            self._defer_start_for_update(child)
        except BlockingIOError:
            self._report_interval_delay(child, "maintenance-lease-held")
            child.error = "maintenance lease held"
            child.schedule_after(0.5)
        except OSError as exc:
            self._failed(child, str(exc))
        finally:
            if gate is not None:
                os.close(gate)  # On failure the wrapper exits without running the command.
            if unidentified is not None:
                unidentified.wait()  # Reap the unregistered wrapper after gate EOF, in this worker.
                child.process = None

    def _tick_recovery(self):
        if self.recovery and self.recovery.done():
            try:
                self.recovery.result()
            except BlockingIOError:
                pass  # A live holder or inherited child still owns the lease.
            except Exception as exc:
                # After a restart nothing carries a pause owner; report on every component then.
                owners = [c for c in self.components.values() if c.pause_owner] or self.components.values()
                for child in owners:
                    child.error = f"maintenance recovery failed: {exc}"
            self.recovery = None
        # The journal alone drives recovery and expiry: a restarted supervisor has no pause owners.
        if self.recovery is None and time.monotonic() >= self.recovery_at:
            self.recovery = asyncio.create_task(self._blocking(self._recover_hold))
            self.recovery_at = time.monotonic() + 1

    def _report_overdue_interval(self, child):
        if not (child.interval and child.retry_at and child.retry_delay() <= 0):
            return
        if not child.enabled:
            reason = "configured-off"
        elif child.paused:
            reason = "paused"
        elif child.startup is not None and not child.startup.done():
            reason = "startup-pending"
        elif child.cleanup is not None:
            reason = "cleanup-pending"
        elif child.cleanup_retry_at:
            reason = "cleanup-backoff"
        elif child.process is not None and child.process.poll() is None:
            reason = "previous-run-active"
        else:
            reason = "scheduler-gap"
        if reason != "scheduler-gap" or child.retry_delay() <= -1:
            self._report_interval_delay(child, reason)

    def _settle_startup(self, child):
        if child.startup is not None:
            if not child.startup.done():
                return False
            try:
                child.startup.result()
            except Exception as exc:
                emit(
                    self.diagnostics,
                    event="component-startup-failed",
                    component=next(
                        (name for name, component in self.components.items() if component is child), "unregistered"
                    ),
                    exception=type(exc).__name__,
                    error=str(exc),
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                self._failed(child, f"startup failed: {exc}")
            finally:
                child.startup = None
        return True

    def _settle_cleanup(self, child):
        if child.cleanup and child.cleanup.done():
            try:
                child.cleanup.result()
            except Exception as exc:
                child.error = f"cleanup failed: {exc}"
                child.cleanup_retry_at = time.monotonic() + self.backoff
            child.cleanup = None
        if time.monotonic() < child.cleanup_retry_at:
            return False  # Keep custody; failed reaping never authorizes another child.
        if child.cleanup_retry_at:
            if child.cleanup is not None:
                return False  # A control-initiated reap still owns this cleanup.
            child.cleanup_retry_at = 0
            child.cleanup = asyncio.create_task(self._reap(child))
            return False  # Retry cleanup without recounting/replacing the original exit.
        return True

    def _record_exit(self, child):
        if child.process and child.process.poll() is not None and child.cleanup is None:
            child.last_exit_code = child.process.returncode
            if child.activation_check:
                child.activation_check.ready = child.last_exit_code == 0
            if child.interval:
                # Keep the start-based deadline: an exit observed after sleep must
                # not postpone already-overdue work by another whole interval.
                if child.last_exit_code not in {0, 75}:
                    child.failures += 1
                    child.error = f"exited {child.last_exit_code}"
                else:
                    child.failures, child.error = 0, ""
            else:
                self._failed(child, f"exited {child.process.returncode}")
            child.cleanup = asyncio.create_task(self._reap(child))

    def _check_runtime(self, child):
        if (
            child.interval
            and child.process
            and child.process.poll() is None
            and child.cleanup is None
            and time.monotonic() - child.started_at >= child.run_timeout
        ):
            child.last_exit_code, child.error = 124, "interval worker timed out"
            child.failures += 1
            child.schedule_after(child.interval)
            child.cleanup = asyncio.create_task(self._reap(child))
        if (
            not child.interval
            and child.process
            and child.process.poll() is None
            and time.monotonic() - child.started_at >= self.stable_uptime
        ):
            child.failures = 0

    def _tick(self):
        self._tick_recovery()
        for child in self.components.values():
            self._report_overdue_interval(child)
            if not self._settle_startup(child) or not self._settle_cleanup(child):
                continue
            self._record_exit(child)
            self._check_runtime(child)
            if child.enabled and not child.paused and child.process is None and child.retry_delay() <= 0:
                self._schedule_start(child)

    def _recover_hold(self):
        from .maintenance_control import recover_hold

        if self.path.with_name("maintenance.json").exists():
            recover_hold(self.path)

    @staticmethod
    def _require_update_owner(gated, owner: str):
        roots = {child.update_root for child in gated}
        live_owner = live_update_pid(roots.pop()) if len(roots) == 1 else None
        if live_owner is None or str(live_owner) != owner:
            raise ValueError("drain requires the live update owner")

    async def _drain_for_update(self, owner: str):
        gated = [child for child in self.components.values() if child.update_root is not None]
        self._require_update_owner(gated, owner)
        async with self.lock:
            if self.stop.is_set():
                raise RuntimeError("supervisor stopping")
            await asyncio.gather(*(self._wait_start(child) for child in gated))
            self._require_update_owner(gated, owner)
            if any(child.process and child.process.poll() is None for child in gated if child.interval):
                raise RuntimeError("interval work still running")
            # No persistent pause to recover. The installer holds the exclusive flock
            # and all scheduler paths still check it when attempting to restart.
            continuous = [child for child in gated if not child.interval]
            results = await asyncio.gather(*(self._stop_child(child) for child in continuous), return_exceptions=True)
            self._require_continuous_drain(continuous, results)

    @staticmethod
    def _require_continuous_drain(continuous, results):
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if any(child.process is not None for child in continuous):
            raise RuntimeError("continuous jobs did not drain")

    @staticmethod
    def _restartable(child):
        return child.enabled and not child.paused

    @staticmethod
    def _resume_selection(selected, name, owner):
        if name != "*" and not selected[0].enabled:
            raise ValueError("component is configured OFF or paused")
        paused = [child for child in selected if child.enabled and child.paused]
        if any(child.pause_owner != owner for child in paused):
            raise ValueError("pause belongs to another owner")
        return paused

    def _control_selection(self, action, name, owner):
        selected = list(self.components.values()) if name == "*" else [self.components[name]]
        if action == "resume":
            return self._resume_selection(selected, name, owner)
        if action == "restart" and name != "*" and not self._restartable(selected[0]):
            raise ValueError("component is configured OFF or paused")
        if action == "restart" or (action == "pause" and owner):
            return list(filter(self._restartable, selected))
        return selected

    async def _apply_control(self, action, name, owner):
        async with self.lock:
            if self.stop.is_set():
                raise RuntimeError("supervisor stopping")
            selected = self._control_selection(action, name, owner)
            for child in selected:
                child.paused = True
                child.pause_owner = owner
            results = await asyncio.gather(*(self._stop_child(c) for c in selected), return_exceptions=True)
            if any(isinstance(r, BaseException) for r in results):
                raise RuntimeError("control could not quiesce every selected group")
            if action != "pause" and not self.stop.is_set():
                for child in selected:
                    child.paused, child.retry_at, child.pause_owner = False, 0, ""
                    if child.activation_check:
                        child.activation_check.ready = False
                    self._schedule_start(child)
                    await self._wait_start(child)
                if action == "restart" and any(c.process is None for c in selected):
                    raise RuntimeError("restart did not start every component: " + "; ".join(c.error for c in selected))

    async def _control(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            if peer_uid(writer.get_extra_info("socket")) != os.getuid():
                raise PermissionError("control peer uid differs")
            message = json.loads(await asyncio.wait_for(reader.readline(), 2))
            action, name = message["action"], message.get("component", "*")
            owner = message.get("owner", "")
            if not isinstance(owner, str) or len(owner) > 128:
                raise ValueError("invalid pause owner")
            if action not in {"status", "pause", "resume", "restart", "drain-for-update"} or (
                name != "*" and name not in self.components
            ):
                raise ValueError("unknown action or component")
            if action == "drain-for-update":
                await self._drain_for_update(owner)
            elif action != "status":
                await self._apply_control(action, name, owner)
            response = self.status()
        except Exception as exc:
            response = {"error": str(exc)}
        try:
            writer.write(json.dumps(response).encode() + b"\n")
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass  # An ambiguous disconnect never authorizes replaying the mutation.
        finally:
            writer.close()
            with suppress(ConnectionResetError, BrokenPipeError):
                await writer.wait_closed()

    async def run(self, *, install_signals: bool = False):
        """Kernel exclusion precedes stale endpoint cleanup and recorded-group recovery."""
        loop, handlers, server = asyncio.get_running_loop(), {}, None
        grace = min(1, self.shutdown_timeout / 2)
        with Custody(self.path.parent) as self.custody:
            self.custody.recover(grace)
            self.path.unlink(missing_ok=True)
            sock = socket.socket(socket.AF_UNIX)
            try:
                sock.bind(str(self.path))
                os.chmod(self.path, 0o600)
                server = await asyncio.start_unix_server(self._control, sock=sock, limit=4096, start_serving=False)
                if install_signals:
                    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                        handlers[sig] = signal.getsignal(sig)
                        loop.add_signal_handler(sig, self.stop.set)
                self.parent_birth = start_time(os.getpid())
                self.diagnostics = DiagnosticSink.open(
                    self.path.parent / "operation-events.jsonl", journal_optional=True
                )
                self.guard = launch_guard(self.custody, self.guard_timeout, grace, self.shutdown_timeout)
                await server.start_serving()
                await self._serve_until_stopped()
            finally:
                await self._shutdown(loop, handlers, server, sock)

    async def _serve_until_stopped(self):
        while not self.stop.is_set():
            if self.guard.poll() is not None:
                raise RuntimeError("supervisor heartbeat guard exited")
            if self._heartbeat_allowed():
                self._send("H")
            self._tick()
            await asyncio.sleep(min(0.1, self.guard_timeout / 4))

    async def _shutdown(self, loop, handlers, server, sock):
        self.stop.set()
        self.deadline = time.monotonic() + self.shutdown_timeout
        if self.guard and self.guard.poll() is None:
            try:
                self._send("Q")  # Disarm before bounded shutdown.
            except BrokenPipeError:
                pass  # Still clean every child if the guard died.
        if self.recovery:
            await asyncio.gather(self.recovery, return_exceptions=True)
        if server:
            server.close()
            await server.wait_closed()
        else:
            sock.close()
        results = await self._shutdown_children()
        for sig, previous in handlers.items():
            loop.remove_signal_handler(sig)
            signal.signal(sig, previous)
        self.path.unlink(missing_ok=True)
        if self.diagnostics:
            self.diagnostics.close()
        if any(isinstance(r, BaseException) for r in results):
            raise RuntimeError("shutdown deadline exceeded; guard retains orphan custody")

    async def _shutdown_children(self):
        # Shorten already-running cleanup too; all groups share the same total deadline.
        for child in self.components.values():
            child.exit_timeout = min(child.exit_timeout, self.shutdown_timeout / 2)
        results = await asyncio.gather(*(self._stop_child(c) for c in self.components.values()), return_exceptions=True)
        if self.guard:
            self.guard.stdin.close()  # EOF still cleans any remaining registered groups.
            while self.guard.poll() is None and time.monotonic() < self.deadline:
                await asyncio.sleep(0.02)
        return results
