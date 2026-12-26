"""End an installed BrainBar that runs outside our LaunchAgent.

`brew upgrade --cask` quits BrainBar and opens it again through LaunchServices. Our own copy exits while
another one runs, so activation cannot succeed until that copy is gone.
"""

import ctypes
import errno
import os
import re
import signal
import struct
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from .brainbar_identity import loaded

# launchctl's words for a loaded job that has no process. Any other state without a PID is unknown.
IDLE_STATES = {"not running", "spawn scheduled", "waiting", "exited"}


class IdentityUnknown(Exception):
    """Something about the running copies could not be proven, so none may be signalled."""


class Process(NamedTuple):
    """One kernel process: a reused PID has another start time."""

    pid: int
    uid: int
    started: tuple[int, int]
    name: str


def _libproc():
    try:
        return ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    except OSError as exc:
        raise IdentityUnknown("the process table could not be opened") from exc


def process(pid: int) -> Process | None:
    """The process, or None when it is gone or another user's. Every other failed read is unknown."""
    # sys/proc_info.h: PROC_PIDTBSDINFO, 136-byte proc_bsdinfo: uid at 20, comm at 48, start timeval at 120.
    info = ctypes.create_string_buffer(136)
    lib = _libproc()
    ctypes.set_errno(0)
    if (size := lib.proc_pidinfo(pid, 3, 0, info, len(info))) != len(info):
        if size <= 0 and ctypes.get_errno() in (errno.ESRCH, errno.EPERM):
            return None  # No such process (a zombie too), or another user's.
        raise IdentityUnknown(f"PID {pid} could not be read")
    return Process(
        pid,
        struct.unpack_from("I", info.raw, 20)[0],
        struct.unpack_from("QQ", info.raw, 120),
        info.raw[48:64].split(b"\0")[0].decode("utf-8", "replace"),
    )


def executable_path(pid: int) -> str | None:
    """The path of the file the process runs, from the kernel and not from its arguments."""
    path = ctypes.create_string_buffer(4096)
    return os.fsdecode(path.value) if _libproc().proc_pidpath(pid, path, len(path)) > 0 else None


def all_pids() -> list[int]:
    lib = _libproc()
    pids = (ctypes.c_int * (max(lib.proc_listallpids(None, 0), 0) + 256))()
    count = lib.proc_listallpids(pids, ctypes.sizeof(pids))
    if not 0 < count < len(pids):
        raise IdentityUnknown("the process list could not be read")
    return pids[:count]


def path_of(found: Process) -> str | None:
    """Its executable path, or None when it is gone by now."""
    path = executable_path(found.pid)
    if path is None and process(found.pid) == found:
        raise IdentityUnknown(f"the executable of PID {found.pid} could not be read")
    return path


def installed_copies(executable: Path) -> list[Process]:
    """This user's processes that run the installed executable."""
    installed, copies = os.path.realpath(executable), []
    for pid in all_pids():
        found = process(pid)
        if found is None or found.uid != os.getuid() or found.name != executable.name:
            continue
        if path_of(found) == installed:
            copies.append(found)
    return copies


def file_identity(executable: Path) -> tuple[int, int]:
    try:
        info = os.stat(executable)
    except OSError as exc:
        raise IdentityUnknown("the installed app could not be read") from exc
    return info.st_dev, info.st_ino


def job_pids(label: str, timeout: float) -> set[int]:
    """The PID launchd runs for this label. An answer without a PID counts only when launchd says it is idle."""
    try:
        result = loaded(label, timeout)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise IdentityUnknown(f"launchd could not be asked about {label}") from exc
    if result.returncode:
        return set()  # 113: not loaded.
    # One tab: the job's own lines. Deeper ones belong to its parts.
    pids = {int(pid) for pid in re.findall(r"(?m)^\tpid = ([1-9]\d*)$", result.stdout)}
    state = re.search(r"(?m)^\tstate = (.*)$", result.stdout)
    if not pids and (state is None or state[1] not in IDLE_STATES):
        raise IdentityUnknown(f"launchd did not say which process runs {label}")
    return pids


def has_exited(copy: Process) -> bool:
    try:
        return process(copy.pid) != copy
    except IdentityUnknown:
        return False


def end_stray_copies(executable: Path, label: str, *, timeout: float) -> list[int]:
    """Ask every copy outside the LaunchAgent to quit, and return the PIDs whose exit is confirmed. Never force.

    Raises IdentityUnknown before any signal when in doubt, TimeoutError when the time ends without that proof.
    """
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        if (seconds := deadline - time.monotonic()) <= 0:
            raise TimeoutError("no time left to end another BrainBar copy")
        return seconds

    installed_file = file_identity(executable)
    copies = installed_copies(executable)
    if not copies:
        return []
    # Ask launchd after listing: a job that started in between is not on the list.
    own = job_pids(label, remaining())
    # Look at everything again before the first signal: one doubt, and nobody is asked.
    confirmed = []
    for copy in copies:
        if copy.pid in own:
            continue
        path = path_of(copy)
        if process(copy.pid) != copy:
            continue  # It is gone, and its PID may belong to another process by now.
        if path != os.path.realpath(executable):
            raise IdentityUnknown(f"PID {copy.pid} no longer runs the installed app")
        confirmed.append(copy)
    if file_identity(executable) != installed_file:
        raise IdentityUnknown("the installed app changed during the check")
    asked = []
    for copy in confirmed:
        remaining()
        try:
            os.kill(copy.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        asked.append(copy)
    while alive := [copy.pid for copy in asked if not has_exited(copy)]:
        if (seconds := deadline - time.monotonic()) <= 0:
            raise TimeoutError(
                "another BrainBar copy did not quit: PID " + ", ".join(map(str, alive)) + ". Quit it, then try again"
            )
        time.sleep(min(0.05, seconds))
    return [copy.pid for copy in asked]
