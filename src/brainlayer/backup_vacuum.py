"""Coordinate the backup client, BrainBar's private VACUUM writer and the health check."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

# Installed only inside _serialized_backup_run, never inferred from a busy lock.
custody: ContextVar[tuple[int, float | None] | None] = ContextVar("backup_custody", default=None)
_clock = time.monotonic
_DIRECTORY = re.compile(r"\.brainbar-vacuum-[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", re.I | re.ASCII)
_ATTEMPT = re.compile(r"\.\d{4}-\d{2}-\d{2}\.db\.attempt-[1-9]\d*-[a-f0-9]{32}", re.ASCII)
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_COPY_LOCK = ".backup-vacuum.lock"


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
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
    result = subprocess.run(
        ["lsof", "-nP", "-Fpf", "--", *(str(folder / name) for name in files)],
        capture_output=True,
        text=True,
        timeout=5,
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


def _reclaim(folder: Path, lock: int, writer_epoch: Callable[[], float], stack: ExitStack) -> str:
    directory = os.open(folder, _READ | os.O_DIRECTORY)
    stack.callback(os.close, directory)
    parent = os.fstat(directory)
    if not _DIRECTORY.fullmatch(folder.name) or parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) != 0o700:
        raise ValueError("foreign directory")
    names = set(os.listdir(directory))
    if "raw.db" not in names or names - {"raw.db", "raw.db-journal", "owner.json"}:
        raise ValueError("receipt, missing raw or unexpected entry")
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

    target = ""
    if "owner.json" in files:
        if infos["owner.json"].st_size > 1024 or not (target := _dead_owner(os.read(files["owner.json"], 1024))):
            raise ValueError("writer live or unknown")
        for suffix in ("", ".complete"):
            try:
                (folder.parent / (target + suffix)).lstat()
            except FileNotFoundError:
                continue
            raise ValueError("published target or receipt")
    else:
        epoch = writer_epoch()
        if not math.isfinite(epoch) or epoch <= max(max(i.st_ctime, i.st_mtime) for i in infos.values()):
            raise ValueError("no later writer")
    if not _only_our_open_files(folder, files):
        raise ValueError("open files or uncertain lsof")
    # SQLite spills pages before writing page one. Never discard a possible finished
    # database, even if the daemon died between SQLITE_DONE and linking the receipt.
    if os.read(files["raw.db"], 100) != bytes(min(100, infos["raw.db"].st_size)):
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
    for name in ("raw.db", "raw.db-journal", "owner.json"):
        if name in names:
            if not _unchanged(infos[name], os.stat(name, dir_fd=directory, follow_symlinks=False)):
                raise ValueError("entry replaced during cleanup")
            os.unlink(name, dir_fd=directory)
    if os.path.samestat(parent, folder.lstat()):
        folder.rmdir()
    return target


def describe(folder: Path) -> str:
    try:
        fd = os.open(folder, _READ | os.O_DIRECTORY)
        try:
            raw = os.stat("raw.db", dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(raw.st_mode):
                return f"{folder.name}/raw.db bytes={raw.st_size}"
        finally:
            os.close(fd)
    except TimeoutError:
        raise
    except OSError:
        pass
    return f"{folder.name} bytes=unknown"


def inventory(root: Path) -> str:
    return ", ".join(describe(folder) for folder in sorted(root.glob(".brainbar-vacuum-*")))


def sweep(root: Path, writer_epoch: Callable[[], float], lock: int | None = None) -> dict[str, str]:
    """Return exact attempt names whose private copies were reclaimed, never infer one from age."""
    if root.is_symlink():
        return {}
    if lock is None and (held := custody.get()) is not None:
        lock = held[0]
    removed = {}
    for folder in sorted(root.glob(".brainbar-vacuum-*")):
        detail = describe(folder)
        try:
            if lock is None or not _owns_lock(root, lock):
                raise ValueError("no staging custody")
            with ExitStack() as stack:
                target = _reclaim(folder, lock, writer_epoch, stack)
        except TimeoutError as exc:
            from .backup_daily import BackupTimeoutError

            if isinstance(exc, BackupTimeoutError):
                raise
            print(f"Backup retained private copy: {detail} (probe timed out)", flush=True)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Backup retained private copy: {detail} ({exc})", flush=True)
        else:
            print(f"Backup removed interrupted private copy: {detail}", flush=True)
            if target:
                removed[target] = detail
    return removed
