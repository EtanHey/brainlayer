"""Bound the launchd logs owned by BrainLayer jobs, including open append logs."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
import plistlib
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.parsers.expat import ExpatError

DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_KEEP_BYTES = 2 * 1024 * 1024
SAVE_BEFORE_CUT_BYTES = 50 * 1024 * 1024


def _job_log_paths(agents_dir: Path) -> tuple[set[Path], list[str]]:
    paths: set[Path] = set()
    errors: list[str] = []
    for pattern in ("com.brainlayer.*.plist", "com.etanhey.brainlayer-*.plist"):
        for agent in agents_dir.glob(pattern):
            try:
                with agent.open("rb") as stream:
                    plist = plistlib.load(stream)
                if not isinstance(plist, dict):
                    raise ValueError("plist root is not a dictionary")
            except (OSError, ValueError, ExpatError) as exc:
                errors.append(f"{agent.stem}: {type(exc).__name__}: {exc}")
                continue
            if plist.get("Label") != agent.stem:
                continue
            for key in ("StandardOutPath", "StandardErrorPath"):
                value = plist.get(key)
                if isinstance(value, str):
                    path = Path(value).expanduser()
                    if path.is_absolute():
                        paths.add(path)
    return paths, errors


def _clone(fd: int, destination: Path) -> None:
    """Darwin's clone-only operation never falls back to copying file contents."""
    library = ctypes.CDLL(None, use_errno=True)
    clone = getattr(library, "fclonefileat", None)
    if clone is None:
        raise OSError("APFS fclonefileat unavailable")
    clone.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    clone.restype = ctypes.c_int
    directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if clone(fd, directory, os.fsencode(destination.name), 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), destination)
    finally:
        os.close(directory)


def _save_first_large_log(fd: int, path: Path, info: os.stat_result, keep_bytes: int) -> int:
    # A replacement at the same path needs its own snapshot. Do not mistake a
    # similarly named pre-existing file for a successful clone of this inode.
    birth = getattr(info, "st_birthtime_ns", None)
    if birth is None:
        birth = int(getattr(info, "st_birthtime", 0) * 1e9)
    identity = f"{info.st_ino}-{birth}"
    prefix = f"{path.name}.before-limit-"
    for candidate in path.parent.iterdir():
        if candidate.name.startswith(prefix) and candidate.name.endswith(f"-{identity}"):
            saved = candidate.lstat()
            if (
                stat.S_ISREG(saved.st_mode)
                and saved.st_uid == os.getuid()
                and saved.st_size > SAVE_BEFORE_CUT_BYTES
                # A refused cut leaves a clone behind. Save again once the log holds lines that are
                # neither in that clone nor in the tail we keep.
                and info.st_size <= saved.st_size + keep_bytes
            ):
                return saved.st_size
    date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = path.with_name(f"{prefix}{date}-{identity}")
    try:
        _clone(fd, destination)
    except OSError as exc:
        raise OSError(f"cannot clone {path}, leaving it intact: {exc}") from exc
    saved = destination.lstat()
    if not stat.S_ISREG(saved.st_mode) or saved.st_size < info.st_size or os.path.samestat(saved, info):
        raise OSError(f"clone verification failed for {destination}, leaving {path} intact")
    print(f"Saved whole log at {destination}", file=sys.stderr, flush=True)
    return saved.st_size


def _cap_file(path: Path, *, max_bytes: int, keep_bytes: int, line_safe: bool = False) -> bool:
    if ".before-limit-" in path.name:
        return False
    try:
        file_stat = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(file_stat.st_mode):
        raise ValueError(f"refusing symlink log path: {path}")
    # Frozen logs stay as they are; a backup receipt named by the caller lives in the same folder.
    if not line_safe and path.resolve().is_relative_to(Path.home().resolve() / ".local/share/brainlayer/logs"):
        return False
    if path.name == "backup-daily.log" and not line_safe:
        return False
    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_uid != os.getuid() or file_stat.st_nlink != 1:
        raise ValueError(f"refusing non-regular, non-owned, or linked log: {path}")
    if file_stat.st_size <= max_bytes:
        return False

    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        if line_safe:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"busy backup log; retry cap after append: {path}") from exc
        opened_stat = os.fstat(fd)
        if not stat.S_ISREG(opened_stat.st_mode) or opened_stat.st_uid != os.getuid() or opened_stat.st_nlink != 1:
            raise ValueError(f"log changed while opening: {path}")
        if opened_stat.st_size <= max_bytes:
            return False
        saved_end = None
        if not line_safe and opened_stat.st_size > SAVE_BEFORE_CUT_BYTES:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            saved_end = _save_first_large_log(fd, path, opened_stat, keep_bytes)
            opened_stat = os.fstat(fd)
        if line_safe and os.pread(fd, 1, opened_stat.st_size - 1) != b"\n":
            raise ValueError(f"incomplete backup record; refusing log cap: {path}")
        tail = os.pread(fd, keep_bytes, opened_stat.st_size - keep_bytes)
        if line_safe and os.pread(fd, 1, opened_stat.st_size - keep_bytes - 1) != b"\n":
            newline = tail.find(b"\n")
            tail = tail[newline + 1 :] if newline >= 0 else b""
        if line_safe and not tail:
            candidate = os.pread(fd, max_bytes, opened_stat.st_size - max_bytes)
            boundary = candidate.rfind(b"\n", 0, len(candidate) - 1)
            if candidate.endswith(b"\n") and boundary >= 0:
                tail = candidate[boundary + 1 :]
            elif candidate.endswith(b"\n") and os.pread(fd, 1, opened_stat.st_size - max_bytes - 1) == b"\n":
                tail = candidate
            else:
                raise ValueError(f"cap would retain no complete backup record: {path}")
        if line_safe:
            # Daily receipts carry provenance; JSONL archive receipts do not.
            # Preserve the latest real receipt even after diagnostic/test records.
            latest_real = None
            snapshots = {}
            with os.fdopen(os.dup(fd), "rb") as records:
                records.seek(0)
                while True:
                    offset = records.tell()
                    line = records.readline()
                    if not line:
                        break
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if isinstance(record, dict) and isinstance(record.get("snapshot"), str):
                        snapshots[record["snapshot"]] = (offset, record)
                    if isinstance(record, dict) and record.get("backup_log_provenance") == "real":
                        latest_real = offset
            for offset, record in snapshots.values():
                if record.get("local_verified") is True and not (record.get("uploaded") and record.get("verified")):
                    if opened_stat.st_size - offset > max_bytes:
                        raise ValueError(f"cap would erase pending local snapshot receipt: {path}")
                    if offset < opened_stat.st_size - len(tail):
                        tail = os.pread(fd, opened_stat.st_size - offset, offset)
            if latest_real is not None and latest_real < opened_stat.st_size - len(tail):
                if opened_stat.st_size - latest_real > max_bytes:
                    raise ValueError(f"cap would erase last real-provenance receipt: {path}")
                tail = os.pread(fd, opened_stat.st_size - latest_real, latest_real)
        if not line_safe:
            refreshed = False
            for _ in range(5):
                current = os.fstat(fd)
                if len(tail) != keep_bytes:
                    raise OSError(f"short log tail read, leaving log intact: {path}")
                if saved_end is None and current.st_size > SAVE_BEFORE_CUT_BYTES:
                    raise OSError(
                        f"log grew past the size that is saved first, leaving it intact until next pass: {path}"
                    )
                if current.st_size == opened_stat.st_size and (
                    saved_end is None or opened_stat.st_size - len(tail) <= saved_end
                ):
                    break
                # Growth can move the next tail past a previously sufficient clone.
                if saved_end is not None and current.st_size - keep_bytes > saved_end:
                    if refreshed:
                        raise OSError(f"log grew beyond the fresh copy, leaving it intact until next pass: {path}")
                    saved_end = _save_first_large_log(fd, path, current, keep_bytes)
                    refreshed = True
                    current = os.fstat(fd)
                opened_stat = current
                tail = os.pread(fd, keep_bytes, opened_stat.st_size - keep_bytes)
            else:
                raise OSError(f"log grew while reading the tail, retry on next pass: {path}")
        os.ftruncate(fd, 0)  # Keep the inode held by launchd's O_APPEND descriptors.
        while tail:
            written = os.write(fd, tail)  # Append so a concurrent writer is never overwritten.
            if written <= 0:
                raise OSError(f"could not restore log tail: {path}")
            tail = tail[written:]
        os.fsync(fd)
        return True
    finally:
        os.close(fd)


def cap_job_logs(
    agents_dir: Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    keep_bytes: int = DEFAULT_KEEP_BYTES,
    manifest_path: Path | None = None,
    calendar_logs: Path | None = None,
    backup_logs: tuple[Path, ...] = (),
) -> list[Path]:
    """Trim oversized installed-job logs in place and return paths changed."""
    if not 0 < keep_bytes < max_bytes:
        raise ValueError("keep_bytes must be positive and less than max_bytes")
    if not agents_dir.is_dir():
        raise FileNotFoundError(f"LaunchAgents directory missing: {agents_dir}")
    paths, errors = _job_log_paths(agents_dir)
    if manifest_path is None:
        from .supervisor_adapters import supervisor_owns_jobs

        try:
            if supervisor_owns_jobs():
                manifest_path = Path.home() / ".local/share/brainlayer/supervisor/jobs.json"
        except (OSError, ValueError) as exc:
            errors.append(f"cannot tell who runs the jobs: {exc}")
    if manifest_path is not None:
        from .paths import supervisor_socket_path
        from .supervisor_jobs import load_components

        try:
            for child in load_components(manifest_path, supervisor_socket_path()).values():
                paths.update(p for p in (child.stdout, child.stderr) if p is not None)
        except (OSError, ValueError, TypeError) as exc:
            # Say so, and still cap every log that is known.
            errors.append(f"cannot read supervised jobs from {manifest_path}: {exc}")
    if calendar_logs is not None:
        from .maintenance_calendar import NAMES

        paths.update(calendar_logs / f"{name}.{stream}.log" for name in NAMES for stream in ("out", "err"))
    paths.update(backup_logs)
    if not paths:
        errors.insert(0, f"no BrainLayer job log paths found in {agents_dir}")
    trimmed: list[Path] = []
    for path in sorted(paths):
        try:
            if _cap_file(path, max_bytes=max_bytes, keep_bytes=keep_bytes, line_safe=path in backup_logs):
                trimmed.append(path)
        except (OSError, ValueError) as exc:  # One bad log must not keep the others growing.
            errors.append(f"{path}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))
    return trimmed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents-dir", type=Path, default=Path.home() / "Library/LaunchAgents")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--keep-bytes", type=int, default=DEFAULT_KEEP_BYTES)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--calendar-logs", type=Path)
    parser.add_argument("--backup-log", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        cap_job_logs(
            args.agents_dir,
            max_bytes=args.max_bytes,
            keep_bytes=args.keep_bytes,
            manifest_path=args.manifest,
            calendar_logs=args.calendar_logs,
            backup_logs=tuple(args.backup_log),
        )
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
