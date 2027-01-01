#!/usr/bin/env python3
"""Append-only queue for plugin tool observations."""

from __future__ import annotations

import fcntl
import json
import os
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Literal


@contextmanager
def _locked(path, mode, remaining=None):
    # A different plugin version may have replaced the file before we acquired the lock.
    while remaining is None or remaining() > 0:
        with path.open(mode) as handle:
            operation = fcntl.LOCK_SH if mode == "rb" else fcntl.LOCK_EX
            if remaining is None:
                fcntl.flock(handle, operation)
            else:
                while True:
                    try:
                        fcntl.flock(handle, operation | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        delay = min(0.02, remaining())
                        if delay <= 0:
                            yield None
                            return
                        time.sleep(delay)
            if os.path.samestat(os.fstat(handle.fileno()), path.stat()):
                if mode != "rb":
                    os.fchmod(handle.fileno(), 0o600)
                yield handle
                return
    yield None


def append_queue_event(queue_path: Path, event: dict[str, Any]) -> None:
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(queue_path, "a+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        separator = b"\n" if end and os.pread(handle.fileno(), 1, end - 1) != b"\n" else b""
        handle.write(separator + json.dumps(event, ensure_ascii=True).encode() + b"\n")


def read_queue_events(queue_path: Path) -> list[dict[str, Any]]:
    if not queue_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with _locked(queue_path, "rb") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _invalid_number(_value):
    raise ValueError("non-finite JSON number")


def _quarantine(path, line, stats, *, rejected=False):
    target = path.with_name(path.name + ".quarantine")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(target, flags, 0o600), "ab") as output:
        info = os.fstat(output.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("quarantine must be a private regular file")
        os.fchmod(output.fileno(), 0o600)
        output.write(line)
        output.flush()
        os.fsync(output.fileno())
    # A previous sync failure can leave the name visible but not durable on retry.
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if stats is not None:
        stats["quarantined"] = stats.get("quarantined", 0) + 1
        if rejected:
            stats["rejected_path"] = str(target)


def quarantine_notice(stats) -> str:
    message = f"quarantined {stats['quarantined']} queue records"
    if "rejected_path" in stats:
        message += f" including rejected observations in {stats['rejected_path']}"
    return message


def _skip_blank_prefix(handle):
    """Skip complete blank lines, retaining leading whitespace on a damaged record."""
    offset = 0
    while block := handle.read(1024 * 1024):
        if block.translate(None, b" \t\r\n"):
            first = len(block) - len(block.lstrip(b" \t\r\n"))
            newline = block.rfind(b"\n", 0, first)
            if newline >= 0:
                offset = handle.tell() - len(block) + newline + 1
            handle.seek(offset)
            return offset
        newline = block.rfind(b"\n")
        if newline >= 0:
            offset = handle.tell() - len(block) + newline + 1
    return handle.tell()


def flush_queue(
    queue_path: Path,
    sender: Callable[[list[dict[str, Any]]], Literal["rejected"] | None],
    batch_size: int = 50,
    *,
    remaining=None,
    stats=None,
) -> int:
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    if not queue_path.exists():
        # A PostToolUse writer may have created and populated the queue since exists().
        with queue_path.open("a", encoding="utf-8") as empty:
            os.fchmod(empty.fileno(), 0o600)
        return 0

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if queue_path.is_symlink():
        queue_path = queue_path.resolve(strict=True)
    with _locked(queue_path, "r+b", remaining) as handle:
        if handle is None:
            return 0
        sent_count = 0
        offset = _skip_blank_prefix(handle)
        while remaining is None or remaining() > 0:
            batch = []
            blanks = bytearray()
            start = offset
            while len(batch) < batch_size:
                line = handle.readline()
                if not line:
                    break
                if not line.strip(b" \t\r\n"):
                    if not batch:
                        start = handle.tell()
                    else:
                        blanks.extend(line)
                    continue
                try:
                    event = json.loads(line.decode("utf-8"), parse_constant=_invalid_number)
                except (ValueError, RecursionError):
                    event = None
                if not isinstance(event, dict):
                    if batch:
                        handle.seek(-len(line), os.SEEK_CUR)
                    else:
                        _quarantine(queue_path, line, stats)
                        blanks.extend(b" " * (len(line) - 1) + b"\n")
                    break
                if not batch:
                    first_line = line
                batch.append(event)
                blanks.extend(b" " * (len(line) - 1) + b"\n")
            if batch:
                if remaining is not None and remaining() <= 0:
                    break
                try:
                    outcome = sender(batch)
                except Exception:
                    break
                if outcome == "rejected":
                    if len(batch) != 1:
                        break  # Never quarantine a neighbor on an ambiguous batch failure.
                    _quarantine(queue_path, first_line, stats, rejected=True)
                else:
                    sent_count += len(batch)
            offset = handle.tell()
            if offset == start:
                break
            # Checkpoint only after acceptance or durable quarantine, without moving the tail.
            if os.pwrite(handle.fileno(), blanks, start) != offset - start:
                raise OSError("short queue checkpoint")
        # Legacy callers can already be waiting on this inode. Never swap it or move the tail.
        if offset == os.fstat(handle.fileno()).st_size:
            handle.truncate(0)
        elif stats is not None and remaining is not None:
            stats["blank_bytes"] = offset
    return sent_count


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: queue-flusher.py <append|flush> <queue_path>", file=sys.stderr)
        return 1

    command = sys.argv[1]
    queue_path = Path(sys.argv[2])

    if command == "append":
        append_queue_event(queue_path, json.loads(sys.stdin.read() or "{}"))
        return 0

    if command == "flush":
        from importlib import util

        hook_path = queue_path.resolve().parents[0]
        plugin_root = hook_path.parent if hook_path.name == "scripts" else None
        if plugin_root is None:
            plugin_root = Path(__file__).resolve().parents[1]
        spec = util.spec_from_file_location("brainbar_hook", plugin_root / "scripts" / "brainbar-hook.py")
        module = util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        stats = {}
        flushed = flush_queue(queue_path, module._send_queue_batch_to_brainbar, batch_size=1, stats=stats)
        if stats:
            print(quarantine_notice(stats), file=sys.stderr)
        print(flushed)
        return 0

    print(f"unknown command: {command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
