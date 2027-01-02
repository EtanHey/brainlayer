"""Local socket checks for clients, hooks and the supervisor."""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import struct
import sys
import threading
from collections.abc import Callable
from pathlib import Path


def refuse_production_brainbar_socket(address: str | os.PathLike[str]) -> None:
    """Keep the guard effective when a child replaces its test PYTHONPATH."""
    if os.environ.get("BRAINLAYER_FORBID_BRAINBAR_SOCKET") != "1":
        return
    resolved = Path(os.path.realpath(os.fspath(address)))
    tmp_dir = Path(os.path.realpath("/tmp"))
    if resolved == tmp_dir / "brainbar.sock" or (
        resolved.parent == tmp_dir and resolved.name.startswith("brainbar-hybrid-") and resolved.name.endswith(".sock")
    ):
        raise RuntimeError(f"unit test refused production BrainBar socket: {address}")


def peer_uid(sock: socket.socket) -> int:
    if sys.platform == "darwin":
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        if ctypes.CDLL(None, use_errno=True).getpeereid(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)):
            raise OSError(ctypes.get_errno(), "getpeereid")
        return uid.value
    return struct.unpack("iII", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


# Keep only active refusals. A successful check ends the episode for that path.
_refused: dict[str, int | None] = {}
_peer_lock = threading.Lock()


def require_same_user(
    sock: socket.socket,
    path: str | os.PathLike[str],
    *,
    report: Callable[[str], None] = logging.getLogger(__name__).warning,
) -> None:
    """Verify every connection and report only changes in peer status."""
    uid = os.getuid()
    target = os.fspath(path)
    try:
        peer = peer_uid(sock)
    except Exception:
        peer = None

    with _peer_lock:
        if peer == uid:
            if target not in _refused:
                return
            del _refused[target]
            state = "verified"
        else:
            state = "refused" if _refused.get(target, uid) != peer else None
            _refused[target] = peer
    if state:
        observed = peer if peer is not None else "unknown"
        report(f"Socket peer {state} path={target!r} uid={uid} peer_uid={observed}")
    if peer != uid:
        raise PermissionError("local socket peer unavailable")
