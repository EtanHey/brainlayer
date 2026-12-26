"""End an installed BrainBar that runs outside our LaunchAgent.

`brew upgrade --cask` quits BrainBar and opens it again through LaunchServices. Our own copy exits while
another one runs, so activation cannot succeed until that copy is gone.
"""

import ctypes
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
    # sys/proc_info.h: PROC_PIDTBSDINFO, 136-byte proc_bsdinfo: uid at 20, comm at 48, start timeval at 120.
    info = ctypes.create_string_buffer(136)
    if _libproc().proc_pidinfo(pid, 3, 0, info, len(info)) != len(info):
        return None  # Exited, a zombie, or another user's.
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


def installed_copies(executable: Path) -> list[Process]:
    """This user's processes that run the installed executable."""
    installed, copies = os.path.realpath(executable), []
    for pid in all_pids():
        found = process(pid)
        if found is None or found.uid != os.getuid() or found.name != executable.name:
            continue
        path = executable_path(pid)
        if path == installed:
            copies.append(found)
        elif path is None and process(pid) == found:
            raise IdentityUnknown(f"the executable of PID {pid} could not be read")
    return copies


def job_pids(label: str, timeout: float) -> set[int]:
    """The PID launchd runs for this label. An answer without a PID counts only when launchd says it is idle."""
    try:
        result = loaded(label, timeout)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise IdentityUnknown(f"launchd could not be asked about {label}") from exc
    if result.returncode:
        return set()  # 113: not loaded.
    pids = {int(pid) for pid in re.findall(r"(?m)^\s*pid\s*=\s*(\d+)\s*$", result.stdout)}
    state = re.search(r"(?m)^\s*state\s*=\s*(.*?)\s*$", result.stdout)
    if not pids and (state is None or state[1] not in IDLE_STATES):
        raise IdentityUnknown(f"launchd did not say which process runs {label}")
    return pids


def end_stray_copies(executable: Path, label: str, *, timeout: float) -> list[int]:
    """Ask every copy outside the LaunchAgent to quit, wait for it, and return the PIDs asked. Never force.

    Raises IdentityUnknown before any signal when in doubt, TimeoutError when a copy does not quit.
    """
    deadline = time.monotonic() + timeout
    copies = installed_copies(executable)
    if not copies:
        return []
    # Ask launchd after listing: a job that started in between is not on the list.
    own = job_pids(label, timeout)
    asked = []
    for copy in copies:
        # The PID may belong to another process by now; only the one we identified gets the signal.
        if copy.pid in own or process(copy.pid) != copy:
            continue
        try:
            os.kill(copy.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        asked.append(copy)
    while alive := [copy.pid for copy in asked if process(copy.pid) == copy]:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "another BrainBar copy did not quit: PID " + ", ".join(map(str, alive)) + ". Quit it, then try again"
            )
        time.sleep(0.05)
    return [copy.pid for copy in asked]
