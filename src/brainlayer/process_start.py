"""Process identity fallback shared by maintenance and writer pid files."""

import ctypes
import os
import struct
import subprocess
import sys
from pathlib import Path


def ps_start_time(pid: int) -> str | None:
    # A busy Mac can take more than a second to start ps. Retry only a timeout.
    for timeout in (1, 2):
        try:
            result = subprocess.run(
                ["ps", "-o", "lstart=", "-p", str(pid)],
                capture_output=True,
                check=False,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            continue
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return " ".join(result.stdout.split()) or None
    return None


def kernel_start_time(pid: int) -> str | None:
    """The start of `pid` as macOS keeps it, `kernel:<seconds>:<microseconds>`.

    ps prints the same moment in its caller's time zone and language, so two programs can read
    one living owner differently. None elsewhere (/proc has neither) and for a pid that is gone.
    """
    if sys.platform != "darwin":
        return None
    # sys/proc_info.h: PROC_PIDTBSDINFO, 136-byte proc_bsdinfo, timeval at 120 (as supervisor_guard.start_time).
    info = ctypes.create_string_buffer(136)
    try:
        proc = ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None  # the ps line still names the owner
    if proc.proc_pidinfo(pid, 3, 0, info, len(info)) != len(info):
        return None
    return "kernel:{}:{}".format(*struct.unpack_from("QQ", info.raw, 120))


def linux_proc_stat_start_time(stat_text: str) -> str | None:
    end_comm = stat_text.rfind(")")
    if end_comm == -1:
        fields = stat_text.split()
        return fields[21] if len(fields) > 21 else None
    fields_after_comm = stat_text[end_comm + 2 :].split()
    return fields_after_comm[19] if len(fields_after_comm) > 19 else None


def pid_start_time(pid: int) -> str | None:
    try:
        stat_path = Path("/proc") / str(pid) / "stat"
        if stat_path.exists():
            return linux_proc_stat_start_time(stat_path.read_text(encoding="utf-8"))
    except OSError:
        pass
    return ps_start_time(pid)


def pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
