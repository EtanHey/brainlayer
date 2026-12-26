"""Coordinate the backup client, BrainBar's private VACUUM writer and the health check."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

from .paths import resolve_db_path

# Installed only inside _serialized_backup_run, never inferred from a busy lock.
custody: ContextVar[tuple[int, float | None] | None] = ContextVar("backup_custody", default=None)
cleanup_log: ContextVar[Path | None] = ContextVar("backup_cleanup_log", default=None)
_clock = time.monotonic
_sleep = time.sleep
_LSOF = "/usr/sbin/lsof" if sys.platform == "darwin" else "/usr/bin/lsof"
_LSOF_TIMEOUT = 30
# Two five-second initialize calls, a three-second pause, lsof and scheduling slack.
SWEEP_WAIT_PER_COPY = _LSOF_TIMEOUT + 20
_wall_ns = time.time_ns
_DIRECTORY = re.compile(r"\.brainbar-vacuum-[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", re.I | re.ASCII)
_ATTEMPT = re.compile(r"\.\d{4}-\d{2}-\d{2}\.db\.attempt-[1-9]\d*-[a-f0-9]{32}", re.ASCII)
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_COPY_LOCK = ".backup-vacuum.lock"


# Leave the gate five seconds for disk checks, lock acquisition and admission.
_cleanup_until: ContextVar[float | None] = ContextVar("cleanup_until", default=None)


class _CleanupExpired(Exception):
    pass


@contextmanager
def cleanup_budget(deadline: float | None):
    token = _cleanup_until.set(None if deadline is None else deadline - 5)
    try:
        yield
    finally:
        _cleanup_until.reset(token)


def cleanup_timeout(limit: float | None) -> float | None:
    until = _cleanup_until.get()
    if until is None:
        return limit
    left = until - time.monotonic()
    if left <= 0:
        raise _CleanupExpired
    return left if limit is None else min(left, limit)


def _regular(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1


def _owns_lock(root: Path, fd: int) -> bool:
    info = os.fstat(fd)
    if not _regular(info) or not os.path.samestat(info, (root / ".backup.lock").lstat()):
        return False
    # Reassert on the caller's own open file description, never a fresh one.
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return True


@contextmanager
def copying(root: Path, limit: int):
    """Publish the client's actual budget without changing the dashboard's ISO lock timestamp."""
    held = custody.get()
    if held is None:
        yield
        return
    lock, deadline = held
    if not _owns_lock(root, lock):
        raise RuntimeError("Backup staging lock changed before VACUUM")
    fd = os.open(root / _COPY_LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not _regular(os.fstat(fd)):
            raise RuntimeError("Unsafe backup copy lock")
        until = _clock() + 1
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = until - _clock()
                if remaining <= 0:
                    raise
                _sleep(min(0.05, remaining))
        start = _clock()
        end = start + limit
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps([start, min(end, deadline) if deadline is not None else end]).encode())
        yield
    finally:
        os.close(fd)


def client_copying(root: Path) -> bool:
    """Both exclusive flocks must still be held. Old timestamps alone never suppress a heal."""
    try:
        for name in (_COPY_LOCK, ".backup.lock"):
            fd = os.open(root / name, _READ)
            try:
                if not _regular(os.fstat(fd)):
                    return False
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    if name == _COPY_LOCK:
                        start, end = json.loads(os.read(fd, 128))
                        if not (math.isfinite(end) and 0 <= start <= _clock() < end):
                            return False
                else:
                    return False
            finally:
                os.close(fd)
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    return True


def _dead_owner(data: bytes) -> str | None:
    from . import supervisor_guard

    owner = json.loads(data)
    if not isinstance(owner, dict) or owner.keys() != {"pid", "start", "target"}:
        return None
    pid, start, target = owner["pid"], owner["start"], owner["target"]
    birth = r"[1-9][0-9]*:(?:0|[1-9][0-9]{0,5})" if sys.platform == "darwin" else r"[1-9][0-9]*"
    if not (
        type(pid) is int
        and 0 < pid < 2**31
        and isinstance(start, str)
        and re.fullmatch(birth, start)
        and isinstance(target, str)
        and _ATTEMPT.fullmatch(target)
    ):
        return None
    try:
        os.kill(pid, 0)  # Existence probe only. An unreadable live birth is not proof of death.
    except ProcessLookupError:
        return target
    current = supervisor_guard.start_time(pid)
    # A replacement must have a later birth, never accept a future owner record.
    if current and tuple(map(int, current.split(":"))) > tuple(map(int, start.split(":"))):
        return target
    return None


def _only_our_open_files(folder: Path, files: dict[str, int]) -> bool:
    # Positive control: lsof must see every pin we just opened, and no other handle.
    timeout = cleanup_timeout(_LSOF_TIMEOUT)
    result = subprocess.run(
        [_LSOF, "-nP", "-Fpf", "--", *(str(folder / name) for name in files)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    lines = result.stdout.splitlines()
    return (
        result.returncode == 0
        and not result.stderr
        and lines[:1] == [f"p{os.getpid()}"]
        and sorted(lines[1:]) == sorted(f"f{fd}" for fd in files.values())
    )


def _unchanged(info: os.stat_result, current: os.stat_result) -> bool:
    return (
        os.path.samestat(info, current)
        and info.st_ctime_ns == current.st_ctime_ns
        and info.st_mtime_ns == current.st_mtime_ns
        and info.st_size == current.st_size
    )


def _unpublished(folder: Path, target: str) -> None:
    for suffix in ("", ".complete"):
        try:
            (folder.parent / (target + suffix)).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("published target or receipt")


def _inspect(folder: Path, lock: int, stack: ExitStack, *, writer_epoch: Callable[[], float] | None = None):
    """Retry needs the raw. Admission can also finish a previous cleanup with an aged journal."""
    directory = os.open(folder, _READ | os.O_DIRECTORY)
    stack.callback(os.close, directory)
    parent = os.fstat(directory)
    if not _DIRECTORY.fullmatch(folder.name) or parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) != 0o700:
        raise ValueError("foreign directory")
    if resolve_db_path().resolve().parent == folder:
        raise ValueError("contains the configured database")
    names = set(os.listdir(directory))
    if (writer_epoch is None and "raw.db" not in names) or names - {"raw.db", "raw.db-journal", "owner.json"}:
        raise ValueError("receipt, missing raw or unexpected entry")
    if writer_epoch is not None and "raw.db-journal" not in names:
        raise ValueError("missing raw.db-journal")
    files = {}
    infos = {}
    for name in names:
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if not _regular(info):
            raise ValueError("unsafe entry")
        fd = os.open(name, _READ, dir_fd=directory)
        stack.callback(os.close, fd)
        if not _unchanged(info, os.fstat(fd)):
            raise ValueError("entry changed")
        files[name], infos[name] = fd, info

    newest = max(max(i.st_ctime_ns, i.st_mtime_ns) for i in (parent, *infos.values()))
    now = _wall_ns()
    if writer_epoch is not None and now - newest <= 3600 * 10**9:
        raise ValueError("last change within one hour or in the future")
    target = ""
    if "owner.json" in files:
        if infos["owner.json"].st_size > 1024 or not (target := _dead_owner(os.read(files["owner.json"], 1024))):
            raise ValueError("writer live or unknown")
        _unpublished(folder, target)
    elif writer_epoch is not None:
        try:
            epoch = writer_epoch()
        except (OSError, RuntimeError):
            if cleanup_timeout(8) < 8:  # Pause plus one full initialize.
                raise _CleanupExpired from None
            _sleep(3)
            epoch = writer_epoch()
        if not math.isfinite(epoch) or epoch <= newest / 10**9 or epoch > now / 10**9:
            raise ValueError("no later writer")
    else:
        raise ValueError("no exact owner")
    if not _only_our_open_files(folder, files):
        raise ValueError("open files or uncertain lsof")
    # SQLite spills pages before writing page one. Never discard a possible finished database.
    if "raw.db" in files and os.read(files["raw.db"], 100) != bytes(min(100, infos["raw.db"].st_size)):
        raise ValueError("possibly finished raw")
    if (
        not _owns_lock(folder.parent, lock)
        or not _unchanged(parent, folder.lstat())
        or set(os.listdir(directory)) != names
    ):
        raise ValueError("staging changed")
    for name, info in infos.items():
        if not _unchanged(info, os.stat(name, dir_fd=directory, follow_symlinks=False)):
            raise ValueError("entry changed")
    if target:
        _unpublished(folder, target)
    if writer_epoch is not None and _wall_ns() < now:
        raise ValueError("wall clock moved backwards")
    return directory, parent, infos, target


def dead_attempts(root: Path) -> set[str]:
    """Read-only retry proof. The space already occupied remains charged by the filesystem."""
    from .backup_daily import BackupTimeoutError

    held = custody.get()
    if held is None:
        return set()
    stopped = set()
    try:
        if root.is_symlink() or not _owns_lock(root, held[0]):
            return set()
        for folder in root.glob(".brainbar-vacuum-*"):
            try:
                with ExitStack() as stack:
                    _, _, _, target = _inspect(folder, held[0], stack)
                stopped.add(target)
            except BackupTimeoutError:
                raise
            except Exception:
                continue  # Without proof keep this attempt's full reservation.
    except BackupTimeoutError:
        raise
    except OSError:
        return set()
    return stopped


def describe(folder: Path) -> str:
    try:
        fd = os.open(folder, _READ | os.O_DIRECTORY)
        try:
            raw = os.stat("raw.db", dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(raw.st_mode):
                return f"{folder.absolute()}/raw.db bytes={raw.st_size}"
        finally:
            os.close(fd)
    except TimeoutError:
        raise
    except OSError:
        pass
    return f"{folder.absolute()} bytes=unknown"


def inventory(root: Path) -> str:
    from .backup_daily import BackupTimeoutError

    try:
        return ", ".join(describe(folder) for folder in sorted(root.glob(".brainbar-vacuum-*")))
    except BackupTimeoutError:
        raise
    except Exception as exc:
        return f"{root} inventory unavailable ({type(exc).__name__})"


def log_cleanup(message: str) -> None:
    from .backup_heavy_gate import _log

    line = " ".join(message.splitlines())
    if (path := cleanup_log.get()) is not None:
        try:
            _log(path, line)
        except (OSError, ValueError) as exc:
            line += f" (gate log unavailable: {type(exc).__name__})"
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass  # A closed log pipe cannot turn optional cleanup into a backup failure.


def sweep(root: Path, writer_epoch: Callable[[], float], lock: int | None) -> None:
    """Admission only. Keep the copy lock until all unlink operations have finished."""
    from .backup_daily import DEFAULT_STAGING_DIR

    if root != DEFAULT_STAGING_DIR:
        log_cleanup(f"Backup cleanup skipped in {root}: non-default staging directory")
        return
    if root.resolve(strict=True) != root:
        log_cleanup(f"Backup cleanup skipped in {root}: symlink in staging path")
        return
    if not callable(writer_epoch):
        log_cleanup(f"Backup cleanup skipped in {root}: no writer probe")
        return
    for folder in sorted(root.glob(".brainbar-vacuum-*")):
        detail = f"{folder} bytes=unknown"
        try:
            cleanup_timeout(None)
            detail = describe(folder)
            if lock is None or custody.get() is not None or not _owns_lock(root, lock):
                raise ValueError("no staging custody before admission")
            with ExitStack() as stack:
                copy = os.open(root / _COPY_LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
                stack.callback(os.close, copy)
                if not _regular(os.fstat(copy)):
                    raise ValueError("unsafe copy lock")
                try:
                    fcntl.flock(copy, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError("copy lock busy") from exc
                directory, parent, infos, _ = _inspect(folder, lock, stack, writer_epoch=writer_epoch)
                cleanup_timeout(None)
                if not os.path.samestat(os.fstat(copy), (root / _COPY_LOCK).lstat()):
                    raise ValueError("copy lock changed")
                # Leave the journal until last so even an interrupted cleanup can be rechecked.
                for name in ("raw.db", "owner.json", "raw.db-journal"):
                    if name in infos:
                        if not _unchanged(infos[name], os.stat(name, dir_fd=directory, follow_symlinks=False)):
                            raise ValueError("entry replaced during cleanup")
                        # Deliver the gate's stop only after recording the successful unlink.
                        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
                        try:
                            os.unlink(name, dir_fd=directory)
                            detail = f"{folder} (cleanup incomplete)"
                            kind = "interrupted private copy" if name == "raw.db" else "private copy metadata"
                            log_cleanup(
                                f"Backup removed {kind}: {folder / name} bytes={infos[name].st_size}"
                                " (closed, unfinished and older than one hour)"
                            )
                        finally:
                            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                if not os.path.samestat(parent, folder.lstat()):
                    raise ValueError("directory replaced during cleanup")
                folder.rmdir()
        except _CleanupExpired:
            log_cleanup("Backup cleanup skipped: admission deadline near, retry on next run")
            return
        except subprocess.SubprocessError as exc:
            if (until := _cleanup_until.get()) is not None and time.monotonic() >= until:
                log_cleanup("Backup cleanup skipped: admission deadline near, retry on next run")
                return
            log_cleanup(f"Backup retained private copy: {detail} (lsof failed: {type(exc).__name__})")
        except Exception as exc:
            log_cleanup(f"Backup retained private copy: {detail} ({type(exc).__name__}: {exc})")
