"""Nightly JSONL transcript backups to Google Drive and iCloud Drive.

To seed a newly enabled iCloud destination, run the installed wrapper manually
with a larger wall-clock budget, for example::

    BRAINLAYER_BACKUP_TIMEOUT_SECONDS=14400 \\
    BRAINLAYER_JSONL_BACKUP_ICLOUD_DIR="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Archives/brainlayer-jsonl-backups" \\
    BRAINLAYER_PYTHON=/opt/homebrew/opt/brainlayer/libexec/venv/bin/python \\
    /path/to/installed/jsonl-backup.sh

The wrapper preserves the explicit timeout and the module reads it through
``_configured_backup_timeout_seconds``. The wrapper defaults to a 7200-second
run limit. The LaunchAgent's 1800-second ``ExitTimeOut`` is only its stop grace.
Set
``BRAINLAYER_JSONL_BACKUP_ICLOUD_TIMEOUT_SECONDS`` to replace the default
per-copy floor; archive-size scaling still applies when it requires more time.

Install note: commit `launchd/com.brainlayer.jsonl-backup.plist`, render its
`__BRAINLAYER_PYTHON__` placeholder through `hook_python.render_launchd_plist`,
then install it after merge with the repo's launchd flow; this module
intentionally does not install the agent itself.

What is backed up: every row of ``backup_sources``, the one table this job and
the coverage check share. Transcripts are stored as they are on disk, a
``.jsonl.zst`` under its own name. SQLite conversation stores are stored as raw
restore units (database, WAL and shared-memory file together).

Old files of sources added to the table never travel with the nightly files: a
run takes them afterwards, in bounded parts, each its own archive
(``claude-jsonl-backlog-...``), each recorded in state before the next and
logged in ``jsonl-backup-backlog.log``. The run's own log row says how many
were still waiting when it finished.
"""

from __future__ import annotations

import datetime as dt
import errno
import fcntl
import functools
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic as _monotonic
from time import sleep as _sleep
from typing import Any

from . import backup_daily, backup_sources
from .backup_sources import BackupSourceRoot
from .queue_io import enqueue_store

DEFAULT_FOLDER_PARTS = ["Brain Drive", "06_ARCHIVE", "backups", "claude-jsonl"]
DEFAULT_FOREVER_FOLDER_PARTS = ["Brain Drive", "06_ARCHIVE", "backups", "claude-jsonl-forever"]
DEFAULT_STATE_PATH = Path.home() / ".local" / "share" / "brainlayer" / "jsonl-backup-state.json"
DEFAULT_STAGING_DIR = Path.home() / ".local" / "share" / "brainlayer" / "jsonl-backups"
DEFAULT_LOG_PATH = Path.home() / ".local" / "share" / "brainlayer" / "logs" / "jsonl-backup.log"
DEFAULT_ICLOUD_DIR = (
    Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "Archives" / "brainlayer-jsonl-backups"
)
# A distinct sibling of golems' reserved path avoids shared naming/pruning ownership.
DEFAULT_ACTIVE_SKIP_SECONDS = 10 * 60
DEFAULT_TIMEOUT_SECONDS = 7200
DEFAULT_ICLOUD_TIMEOUT_SECONDS = 300
# Old files of newly added sources go up after the nightly run, in parts of this size (before
# compression). The Drive upload cannot resume in a later run, so a part has to be small enough to
# finish; each finished part is durable on its own.
BACKLOG_PART_BYTES_ENV = "BRAINLAYER_JSONL_BACKUP_BACKLOG_PART_BYTES"
DEFAULT_BACKLOG_PART_BYTES = 1024**3
BACKLOG_PARTS_PER_RUN = 3
BACKLOG_MAX_SECONDS = 45 * 60
BACKLOG_MIN_SECONDS = 10 * 60
# Left of the job's time limit for the coverage measurement and the exit.
BACKLOG_END_MARGIN_SECONDS = 5 * 60
BACKLOG_RAW_FLOOR_BYTES = 2 * 1024**3
# Free space a part must leave: the database backup's own reserve on an M4, a working margin elsewhere.
BACKLOG_DISK_RESERVE_BYTES = {"m4": 45 * 1024**3}
BACKLOG_DEFAULT_DISK_RESERVE_BYTES = 15 * 1024**3
# 20 MiB/s is a conservative local iCloud Drive floor. It keeps a large seed
# from receiving only the fixed five-minute budget while avoiding optimistic
# network throughput assumptions in the deadline calculation.
ICLOUD_MIN_BYTES_PER_SECOND = 20 * 1024 * 1024
ICLOUD_DIR_ENV = "BRAINLAYER_JSONL_BACKUP_ICLOUD_DIR"
ICLOUD_TIMEOUT_ENV = "BRAINLAYER_JSONL_BACKUP_ICLOUD_TIMEOUT_SECONDS"
BRAINLAYER_JSONL_BACKUP_RETENTION_ENV = "BRAINLAYER_JSONL_BACKUP_RETENTION"
# Remote pruning remains opt-in; local receipt-backed retention has its own default.
RETENTION_ENABLED = False
JSONL_RETENTION = backup_daily.DriveRetentionPolicy(
    keep_latest=30,
    filename_prefix="claude-jsonl-",
    filename_suffix=".tar.gz",
)


def default_source_roots() -> list[BackupSourceRoot]:
    """The shared source table. The job keeps no list of its own: ``backup_sources`` is the only one."""
    return backup_sources.source_roots()


class BacklogRoomError(RuntimeError):
    """Too little free disk for the next part. Nothing was written; a later run tries again."""


@dataclass(frozen=True)
class JsonlCandidate:
    path: Path
    root: Path
    root_index: int
    mtime: float
    size: int
    tool: str = ""
    added: bool = False
    login_tables: tuple[str, ...] = ()


def _today() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()


def _configured_backup_timeout_seconds() -> int | None:
    raw = os.environ.get(backup_daily.BACKUP_TIMEOUT_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_TIMEOUT_SECONDS
    try:
        seconds = int(raw)
    except ValueError as exc:
        raise ValueError(f"{backup_daily.BACKUP_TIMEOUT_ENV} must be an integer number of seconds") from exc
    return seconds if seconds > 0 else None


def _backlog_part_bytes() -> int:
    raw = os.environ.get(BACKLOG_PART_BYTES_ENV, "").strip()
    try:
        size = int(raw) if raw else DEFAULT_BACKLOG_PART_BYTES
    except ValueError as exc:
        raise ValueError(f"{BACKLOG_PART_BYTES_ENV} must be a whole number of bytes") from exc
    if size < 1:
        raise ValueError(f"{BACKLOG_PART_BYTES_ENV} must be positive")
    return size


def _configured_icloud_dir() -> Path | None:
    """Return the opt-in iCloud destination; Drive-only is the default."""
    raw = os.environ.get(ICLOUD_DIR_ENV, "").strip()
    return Path(raw).expanduser() if raw else None


def _configured_icloud_timeout_seconds() -> float:
    raw = os.environ.get(ICLOUD_TIMEOUT_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_ICLOUD_TIMEOUT_SECONDS
    try:
        seconds = float(raw)
    except ValueError as exc:
        raise ValueError(f"{ICLOUD_TIMEOUT_ENV} must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{ICLOUD_TIMEOUT_ENV} must be a finite number greater than 0 seconds")
    return seconds


def _icloud_deadline_for_archive(
    archive_path: Path,
    *,
    timeout_seconds: float | None = None,
) -> float:
    """Set an archive-sized budget when the iCloud copy operation begins."""
    archive_size = Path(archive_path).expanduser().stat().st_size
    configured_timeout = _configured_icloud_timeout_seconds() if timeout_seconds is None else timeout_seconds
    return _monotonic() + max(configured_timeout, archive_size / ICLOUD_MIN_BYTES_PER_SECOND)


def _load_state(path: Path) -> dict[str, Any]:
    path = Path(path).expanduser()
    if not path.exists():
        return {"files": {}}
    data = json.loads(path.read_text(encoding="utf-8") or "{}")
    if not isinstance(data, dict):
        return {"files": {}}
    files = data.get("files")
    if not isinstance(files, dict):
        data["files"] = {}
    return data


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temp_path.unlink(missing_ok=True)


def _append_json_log(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()  # Flush before close releases the lock shared with log_cap.


def _discover_jsonl_candidates(source_roots: Sequence[Path | BackupSourceRoot]) -> list[JsonlCandidate]:
    candidates = [
        JsonlCandidate(
            path=source.path,
            root=source.root.path,
            root_index=source.root_index,
            mtime=source.mtime,
            size=source.size,
            tool=source.tool,
            added=source.root.added,
            login_tables=source.root.login_tables,
        )
        for source in backup_sources.iter_source_files(source_roots)
        if source.first
    ]
    candidates.sort(key=lambda item: item.path.as_posix())
    return candidates


def _state_matches(
    entry: Any,
    candidate: JsonlCandidate,
    surviving_archives: dict[str, str | None] | None = None,
) -> bool:
    """A file is covered only while a SURVIVING archive object holds its exact bytes.

    ``surviving_archives`` is the set of archive object names still present in the
    backup folder. When it is supplied (the upload path) an entry must name one of
    them and its recorded content hash must still match the file on disk. Entries
    written before archive provenance was recorded name no archive, so they cannot
    prove survival and are deliberately treated as uncovered -- re-bundling costs a
    night of upload, trusting them can cost the only remaining copy.
    """
    if not isinstance(entry, dict):
        return False
    if entry.get("mtime") != candidate.mtime or entry.get("size") != candidate.size:
        return False
    if surviving_archives is None:
        return True
    archive_id = entry.get("archive_id")
    if not isinstance(archive_id, str) or archive_id not in surviving_archives:
        return False
    recorded_md5 = entry.get("archive_md5")
    if isinstance(recorded_md5, str) and recorded_md5:
        live_md5 = surviving_archives[archive_id]
        # An object we cannot re-verify cannot prove coverage. Fail closed: the cost is
        # re-bundling, the cost of the other direction is the only remaining copy.
        if not isinstance(live_md5, str) or live_md5 != recorded_md5:
            return False
    recorded_hash = entry.get("sha256")
    if not isinstance(recorded_hash, str) or not recorded_hash:
        return False
    try:
        return recorded_hash == _sha256_file(candidate.path)
    except OSError:
        # The source vanished between discovery and hashing. It cannot prove coverage, and it
        # must not abort the run: this job is what PREVENTS data loss, so a single unreadable
        # file taking the whole nightly backup down is the wrong failure. _drop_vanished keeps
        # it out of the bundle too, so returning False here cannot strand it in `changed`.
        return False


def _backup_unit_key(candidate: JsonlCandidate) -> tuple[int, str]:
    return (candidate.root_index, backup_sources.sqlite_main(candidate.path.as_posix()))


def _backup_units(candidates: Sequence[JsonlCandidate]) -> list[list[JsonlCandidate]]:
    grouped: dict[tuple[int, str], list[JsonlCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(_backup_unit_key(candidate), []).append(candidate)
    return list(grouped.values())


def _unit_mtime(unit: Sequence[JsonlCandidate]) -> float:
    return max(candidate.mtime for candidate in unit)


def _unit_bytes(unit: Sequence[JsonlCandidate]) -> int:
    return sum(candidate.size for candidate in unit)


def _hold_back_login_data(
    candidates: list[JsonlCandidate], scratch: Path
) -> tuple[list[JsonlCandidate], list[JsonlCandidate]]:
    """Take out the stores that keep login tokens in the same file as the conversations."""
    kept: list[JsonlCandidate] = []
    held: list[JsonlCandidate] = []
    for unit in _backup_units(candidates):
        store = Path(backup_sources.sqlite_main(unit[0].path.as_posix()))
        is_store = store.name.endswith(backup_sources.SQLITE_SUFFIXES)
        if is_store and backup_sources.holds_login_data(store, unit[0].login_tables, scratch):
            held.extend(unit)
        else:
            kept.extend(unit)
    return kept, held


def _split_backlog(
    candidates: list[JsonlCandidate], state_files: dict[str, Any], *, now: float, room: int | None
) -> tuple[list[JsonlCandidate], list[list[JsonlCandidate]]]:
    """Separate tonight's files from the old, never-archived files of sources added to the table.

    Only a file of an added source with no state entry can wait. Tonight's run still takes, up to
    ``room`` bytes, each tool's newest finished file, so every source has one in an archive from the
    first run, and the files written in the last two days. A backlog part has no ``room``: all of them
    wait. The rest is returned newest first, T3's provider folders before all others.
    """
    tonight: list[JsonlCandidate] = []
    fresh: list[list[JsonlCandidate]] = []
    newest: dict[str, list[JsonlCandidate]] = {}
    waiting: list[list[JsonlCandidate]] = []
    for unit in sorted(_backup_units(candidates), key=_unit_mtime, reverse=True):
        if not unit[0].added or any(candidate.path.as_posix() in state_files for candidate in unit):
            tonight.extend(unit)
        elif now - _unit_mtime(unit) < backup_sources.SETTLED_SECONDS:
            fresh.append(unit)
        elif unit[0].tool not in newest:
            newest[unit[0].tool] = unit
        else:
            waiting.append(unit)
    for unit in [*newest.values(), *fresh]:
        size = _unit_bytes(unit)
        if room is not None and size <= room:
            tonight.extend(unit)
            room -= size
        else:
            waiting.append(unit)
    waiting.sort(key=lambda unit: (not unit[0].tool.startswith(backup_sources.T3_PROVIDER), -_unit_mtime(unit)))
    return tonight, waiting


def _backlog_part(waiting: list[list[JsonlCandidate]], part_bytes: int) -> list[JsonlCandidate]:
    """The next units that fit one part; always at least one, so an oversized store still goes up."""
    part: list[JsonlCandidate] = []
    room = part_bytes
    for unit in waiting:
        if part and _unit_bytes(unit) > room:
            break
        part.extend(unit)
        room -= _unit_bytes(unit)
    return part


def _require_backlog_room(staging_dir: Path, part_bytes: int) -> None:
    """A part must fit uncompressed, with room to spare, before any of it is written."""
    from .backup_heavy_gate import _host
    from .disk_space import measure_disk_space

    space = measure_disk_space(staging_dir)
    reserve = BACKLOG_DISK_RESERVE_BYTES.get(_host(), BACKLOG_DEFAULT_DISK_RESERVE_BYTES)
    if space.free_now_bytes < part_bytes + BACKLOG_RAW_FLOOR_BYTES or space.available_bytes < part_bytes + reserve:
        raise BacklogRoomError("not enough free disk space for the next part")


def _select_backup_candidates(
    candidates: list[JsonlCandidate],
    *,
    state: dict[str, Any],
    now: float,
    active_skip_seconds: int,
    surviving_archives: dict[str, str | None] | None = None,
) -> tuple[list[JsonlCandidate], list[JsonlCandidate], int, int]:
    grouped: dict[tuple[int, str], list[JsonlCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(_backup_unit_key(candidate), []).append(candidate)

    changed: list[JsonlCandidate] = []
    active: list[JsonlCandidate] = []
    covered = 0
    vanished = 0
    state_files = state.get("files", {})
    for backup_unit in grouped.values():
        if any(now - candidate.mtime < active_skip_seconds for candidate in backup_unit):
            active.extend(backup_unit)
            continue
        if all(
            _state_matches(state_files.get(candidate.path.as_posix()), candidate, surviving_archives)
            for candidate in backup_unit
        ):
            covered += len(backup_unit)
            continue
        readable = [c for c in backup_unit if c.path.exists()]
        vanished += len(backup_unit) - len(readable)
        changed.extend(readable)
    return changed, active, covered, vanished


def _list_surviving_archives(
    service: Any, folder_parts: list[str], by_name: dict[str, list[dict[str, Any]]] | None = None
) -> dict[str, str | None]:
    """Surviving archive objects in the backup folder, keyed by Drive object ID.

    Keyed by ID, never by name: Drive permits duplicate names in one folder, so a
    same-named replacement would otherwise masquerade as the original object and
    prove a survival that never happened. The value is the object's md5Checksum
    when Drive reports one, so out-of-band modification of a surviving object is
    detectable too.

    ``by_name``, when given, is filled from the same listing with every object's
    id, size, md5Checksum and trashed flag under its name, for receipt reconciliation.
    """
    folder_id = backup_daily.ensure_drive_folder_chain(service, folder_parts)
    surviving: dict[str, str | None] = {}
    page_token = None
    while True:
        response = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                spaces="drive",
                fields="nextPageToken,files(id,name,md5Checksum,size,trashed)",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,
            )
            .execute()
        )
        for item in response.get("files", []):
            file_id = item.get("id")
            if isinstance(file_id, str) and file_id:
                surviving[file_id] = item.get("md5Checksum")
                if by_name is not None and isinstance(item.get("name"), str):
                    by_name.setdefault(item["name"], []).append(
                        {key: item.get(key) for key in ("id", "size", "md5Checksum", "trashed")}
                    )
        page_token = response.get("nextPageToken")
        if not page_token:
            break
    return surviving


def _archive_name(candidate: JsonlCandidate) -> str:
    try:
        relative = candidate.path.relative_to(candidate.root)
    except ValueError:
        relative = Path(candidate.path.name)
    return f"source-{candidate.root_index}/{relative.as_posix()}"


def _forever_enabled() -> bool:
    return os.environ.get("BRAINLAYER_JSONL_FOREVER", "").strip().lower() in {"1", "true", "yes", "on"}


def _retention_enabled() -> bool:
    return RETENTION_ENABLED or os.environ.get(BRAINLAYER_JSONL_BACKUP_RETENTION_ENV, "").strip().lower() in {
        "1",
        "true",
    }


def _local_retention_enabled() -> bool:
    return os.environ.get("BRAINLAYER_JSONL_BACKUP_LOCAL_RETENTION", "1").strip().lower() in {"1", "true"}


def _md5_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def _drive_archive_receipt(path: Path, uploaded: dict[str, Any], *, now: float) -> dict[str, Any]:
    md5 = _md5_file(path)
    return {
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": _sha256_file(path),
        "archive_md5": md5,
        "verified": uploaded.get("md5Checksum") == md5,
        "verified_at": now,
        "archive_id": uploaded.get("id"),
    }


def reconcile_drive_receipts(
    staging_dir: Path, *, state: dict[str, Any], now: float, drive_objects: dict[str, list[dict[str, Any]]]
) -> list[str]:
    """Give each receipt-less local archive a receipt when Drive holds exactly one live identical copy.

    Archives made before #1776 have no receipt, so the sweep can never retire them. A receipt is
    written only for a single same-named, untrashed Drive object whose size and md5Checksum match
    the local bytes. ``verified_at`` is never earlier than now: the 14-day clock starts here, so a
    reconciled receipt cannot authorize deletion in the run that writes it. Existing receipts,
    verified or not, are never replaced.
    """
    receipts = state.setdefault("drive_archives", {})
    if not isinstance(receipts, dict):
        return []
    verified_at = max(now, time.time())
    reconciled = []
    for path in sorted(_local_archive_paths(staging_dir)):
        if path.name in receipts:
            continue
        candidates = drive_objects.get(path.name, [])
        if not candidates:
            continue
        size = path.stat().st_size
        sized = []
        for remote in candidates:
            try:
                remote_size = int(remote.get("size"))
            except (TypeError, ValueError):
                continue
            if remote.get("trashed") is False and remote_size == size and remote.get("id"):
                sized.append(remote)
        if not sized:
            continue  # Hash a multi-GB archive only when some live copy has its exact size.
        md5 = _md5_file(path)
        matches = [remote for remote in sized if remote.get("md5Checksum") == md5]
        if len(matches) != 1:
            continue
        remote = matches[0]
        receipts[path.name] = {
            "name": path.name,
            "size": size,
            "sha256": _sha256_file(path),
            "archive_md5": md5,
            "verified": True,
            "verified_at": verified_at,
            "archive_id": remote["id"],
            "source": "reconciled",
        }
        reconciled.append(path.name)
    return reconciled


def _local_archive_paths(staging_dir: Path) -> list[Path]:
    roots = {staging_dir}
    parent = staging_dir if staging_dir.name == "jsonl-backups" else staging_dir.parent
    if parent.name == "jsonl-backups":
        roots.add(parent)
        roots.update(
            p
            for p in parent.iterdir()
            if p.name.startswith(("release-", "recovery-")) and p.is_dir() and not p.is_symlink()
        )
    return [p for root in roots for p in root.glob("claude-jsonl-*.tar.gz") if p.is_file() and not p.is_symlink()]


def _retention_warning(log_path: Path, error: str) -> None:
    print(f"JSONL local retention disabled for this run: {error}", file=sys.stderr, flush=True)
    try:
        _append_json_log(log_path, {"event": "local_retention_error", "error": error})
    except Exception:
        pass  # Logging failure must not stop the backup either.


def _log_local_retention_report(log_path: Path, entry: dict[str, Any]) -> None:
    """Visibility must never stop a sweep or hide its returned deletion list."""
    try:
        _append_json_log(log_path, entry)
    except Exception as exc:
        try:
            print(f"JSONL local retention reporting unavailable: {exc}", file=sys.stderr, flush=True)
        except Exception:
            pass  # Even an unavailable stderr cannot turn reporting into a sweep failure.


def _report_blocked_local_archives(staging_dir: Path, *, log_path: Path, now: float, reason: str) -> None:
    """Report a global veto without entering the deletion function or hashing files."""
    days = int(os.environ.get("BRAINLAYER_JSONL_BACKUP_LOCAL_RETENTION_DAYS", "14"))
    held_bytes = 0
    young_bytes = 0
    kept = []
    for path in _local_archive_paths(staging_dir):
        age = now - path.stat().st_mtime
        if age < days * 86400:
            young_bytes += path.stat().st_size
            continue
        size = path.stat().st_size
        held_bytes += size
        kept.append({"name": path.name, "bytes": size, "first_reason": "sweep_blocked", "eligible_at": None})
    _log_local_retention_report(
        log_path,
        {
            "event": "local_retention_summary",
            "kept": kept,
            "blocking_error": reason,
            "bytes_held": held_bytes,
            "bytes_young": young_bytes,
            "bytes_eligible_next": 0,
            "next_eligible_at": None,
            "message": f"JSONL local retention: {held_bytes / 1024**3:.2f} GiB ({held_bytes} bytes) held; "
            f"next eligibility unknown: {reason}",
        },
    )


def prune_local_archives(
    staging_dir: Path,
    *,
    state_path: Path,
    log_path: Path,
    now: float,
    surviving_archives: dict[str, str | None],
) -> list[str]:
    """Caller holds the staging lock; only durable exact-archive receipts authorize unlink."""
    blocked_reason = None if _local_retention_enabled() else "local_retention_disabled"
    days = int(os.environ.get("BRAINLAYER_JSONL_BACKUP_LOCAL_RETENTION_DAYS", "14"))
    if days < 14:
        raise ValueError("local JSONL retention must be at least 14 days")
    receipts = _load_state(state_path).get("drive_archives", {})
    archives = _local_archive_paths(staging_dir)
    newest = max(archives, key=lambda p: (p.stat().st_mtime, p.as_posix()), default=None)
    deleted = []
    held: list[dict[str, Any]] = []

    def keep(path: Path, reason: str, eligible_at: float | None = None) -> None:
        age = now - path.stat().st_mtime
        if reason in {"verification_age", "mtime_age"} or (reason == "newest_sibling" and age < days * 86400):
            verified_at = receipt.get("verified_at") if isinstance(receipt, dict) else None
            if (
                isinstance(receipt, dict)
                and receipt.get("verified") is True
                and isinstance(verified_at, (int, float))
                and math.isfinite(verified_at)
            ):
                eligible_at = max(path.stat().st_mtime, verified_at) + days * 86400
            elif reason == "verification_age":
                reason = "verification_date_missing"
        elif reason == "md5_or_drive":
            if not receipt.get("archive_md5"):
                reason = "receipt_md5_missing"
            elif receipt.get("archive_id") not in surviving_archives:
                reason = "drive_absent"
            elif surviving_archives.get(receipt.get("archive_id")) != receipt["archive_md5"]:
                reason = "drive_md5_mismatch"
            else:
                reason = "local_md5_mismatch"
        eligible_date = None
        if eligible_at is not None:
            try:
                eligible_date = dt.datetime.fromtimestamp(eligible_at, dt.UTC).isoformat()
            except (OverflowError, OSError, ValueError):
                reason = "verification_date_out_of_range"
        entry = {
            "name": path.name,
            "bytes": path.stat().st_size,
            "age_days": age / 86400,
            "reason": reason,
            "eligible_at": eligible_date,
        }
        if blocked_reason:
            entry["blocking_error"] = blocked_reason
        held.append(entry)

    for path in archives:
        age = now - path.stat().st_mtime
        receipt = receipts.get(path.name, {}) if isinstance(receipts, dict) else {}
        if blocked_reason:
            keep(path, "sweep_blocked")
            continue
        if path == newest or age < days * 86400:
            keep(path, "newest_sibling" if path == newest else "mtime_age")
            continue
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            keep(
                path,
                "no_receipt" if not isinstance(receipts, dict) or path.name not in receipts else "unverified_receipt",
            )
            continue
        if (
            not isinstance(receipt.get("verified_at"), (int, float))
            or not math.isfinite(receipt["verified_at"])
            or now - receipt["verified_at"] < days * 86400
        ):
            keep(path, "verification_age")
            continue
        if (
            not receipt.get("archive_md5")
            or surviving_archives.get(receipt.get("archive_id")) != receipt["archive_md5"]
            or _md5_file(path) != receipt["archive_md5"]
        ):
            keep(path, "md5_or_drive")
            continue
        if (
            receipt.get("name") != path.name
            or receipt.get("size") != path.stat().st_size
            or not receipt.get("archive_id")
            or receipt.get("sha256") != _sha256_file(path)
        ):
            keep(path, "exact_receipt_mismatch")
            continue
        # A durable intent makes every unlink auditable even if the process dies immediately after it.
        _append_json_log(
            log_path,
            {
                "event": "local_retention_delete",
                "name": path.name,
                "age_days": age / 86400,
                "verified_receipt_id": receipt["archive_id"],
            },
        )
        with log_path.open("a") as handle:
            os.fsync(handle.fileno())
        path.unlink()
        deleted.append(path.name)
        _append_json_log(
            log_path,
            {
                "event": "local_retention_deleted",
                "name": path.name,
                "age_days": age / 86400,
                "verified_receipt_id": receipt["archive_id"],
            },
        )
    next_date = min((row["eligible_at"] for row in held if row["eligible_at"] is not None), default=None)
    next_bytes = sum(row["bytes"] for row in held if next_date is not None and row["eligible_at"] == next_date)
    held_bytes = sum(row["bytes"] for row in held if row["age_days"] >= days)
    young_bytes = sum(row["bytes"] for row in held if row["age_days"] < days)
    message = (
        f"JSONL local retention: {held_bytes / 1024**3:.2f} GiB ({held_bytes} bytes) held past {days} days; "
        f"{young_bytes / 1024**3:.2f} GiB ({young_bytes} bytes) younger than {days} days; "
    )
    message += (
        f"{next_bytes / 1024**3:.2f} GiB ({next_bytes} bytes) pass the age gate at {next_date}, "
        "subject to exact receipt, live Drive/hash and newest checks"
        if next_date is not None
        else "next eligibility unknown (no dated age hold)"
    )
    _log_local_retention_report(
        log_path,
        {
            "event": "local_retention_summary",
            "kept": [
                {
                    "name": row["name"],
                    "bytes": row["bytes"],
                    "first_reason": row["reason"],
                    "eligible_at": row["eligible_at"],
                }
                for row in held
                if row["age_days"] >= days
            ],
            "bytes_held": held_bytes,
            "bytes_young": young_bytes,
            "bytes_eligible_next": next_bytes,
            "next_eligible_at": next_date,
            "message": message,
        },
    )
    return deleted


def _prune_drive_backups_to_trash(
    service: Any,
    *,
    folder_parts: list[str],
    retention_policy: backup_daily.DriveRetentionPolicy,
) -> list[str]:
    """Move old JSONL Drive archives to trash without hard-deleting them."""
    folder_id = backup_daily.ensure_drive_folder_chain(service, folder_parts)
    files: list[dict[str, Any]] = []
    page_token = None
    while True:
        response = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                spaces="drive",
                fields="nextPageToken,files(id,name)",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,
            )
            .execute()
        )
        files.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    dated = []
    for item in files:
        parsed = backup_daily._parse_snapshot_date(
            item.get("name", ""),
            prefix=retention_policy.filename_prefix,
            suffix=retention_policy.filename_suffix,
        )
        if parsed:
            dated.append((parsed, item))

    dated.sort(key=lambda pair: pair[0], reverse=True)
    keep_ids = {item["id"] for _, item in dated[: retention_policy.keep_latest]}
    trashed: list[str] = []
    for _, item in dated:
        if item["id"] in keep_ids:
            continue
        service.files().update(
            fileId=item["id"],
            body={"trashed": True},
            supportsAllDrives=True,
        ).execute()
        trashed.append(item["name"])
    return trashed


class ICloudDeadlineExceeded(RuntimeError):
    """The local iCloud operation budget expired without disproving an object."""


class ICloudProbeError(RuntimeError):
    """Foundation state could not be read, so the object was not disproved."""


def _check_icloud_deadline(deadline: float | None, phase: str) -> None:
    if deadline is not None and _monotonic() >= deadline:
        raise ICloudDeadlineExceeded(f"iCloud operation deadline exceeded during {phase}")


def _sha256_file(path: Path, *, deadline: float | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            _check_icloud_deadline(deadline, f"hashing {path}")
            digest.update(chunk)
    _check_icloud_deadline(deadline, f"hashing {path}")
    return digest.hexdigest()


def _sha256_gzip_payload(path: Path, *, deadline: float | None = None) -> str:
    """Address valid gzip archives by their logical payload, not header metadata.

    Retrying a bundle can change the gzip header timestamp while preserving the
    tar payload. A payload-derived destination therefore reuses the same iCloud
    object after a later Drive failure instead of accumulating untracked copies.
    Non-gzip inputs retain byte-addressed behavior for compatibility.
    """
    digest = hashlib.sha256()
    try:
        with gzip.open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                _check_icloud_deadline(deadline, f"hashing gzip payload {path}")
                digest.update(chunk)
    except backup_daily.BackupTimeoutError:
        raise
    except (gzip.BadGzipFile, EOFError, OSError):
        return _sha256_file(path, deadline=deadline)
    _check_icloud_deadline(deadline, f"hashing gzip payload {path}")
    return digest.hexdigest()


_ICLOUD_STATUS_SCRIPT = r"""
ObjC.import("Foundation");
const args = $.NSProcessInfo.processInfo.arguments;
const action = ObjC.unwrap(args.objectAtIndex(args.count - 2));
const path = ObjC.unwrap(args.lastObject);
const url = $.NSURL.fileURLWithPath(path);
function resourceValue(key) {
    const value = Ref();
    const error = Ref();
    if (!url.getResourceValueForKeyError(value, key, error)) {
        const detail = error[0] ? ObjC.unwrap(error[0].localizedDescription) : "unknown error";
        throw new Error(detail);
    }
    if (value[0] === undefined || value[0] === null) return null;
    const unwrapped = ObjC.unwrap(value[0]);
    return unwrapped === undefined ? null : unwrapped;
}
if (action === "download") {
    const error = Ref();
    if (!$.NSFileManager.defaultManager.startDownloadingUbiquitousItemAtURLError(url, error)) {
        const detail = error[0] ? ObjC.unwrap(error[0].localizedDescription) : "unknown error";
        throw new Error(detail);
    }
}
const uploadError = resourceValue($.NSURLUbiquitousItemUploadingErrorKey);
JSON.stringify({
    is_ubiquitous: resourceValue($.NSURLIsUbiquitousItemKey),
    is_uploaded: resourceValue($.NSURLUbiquitousItemIsUploadedKey),
    is_uploading: resourceValue($.NSURLUbiquitousItemIsUploadingKey),
    downloading_status: resourceValue($.NSURLUbiquitousItemDownloadingStatusKey),
    uploading_error: uploadError === null ? null : String(uploadError)
});
"""


_ICLOUD_TRASH_SCRIPT = r"""
ObjC.import("Foundation");
const path = ObjC.unwrap($.NSProcessInfo.processInfo.arguments.lastObject);
const url = $.NSURL.fileURLWithPath(path);
const resultingURL = Ref();
const error = Ref();
if (!$.NSFileManager.defaultManager.trashItemAtURLResultingItemURLError(url, resultingURL, error)) {
    const detail = error[0] ? ObjC.unwrap(error[0].localizedDescription) : "unknown error";
    throw new Error(detail);
}
"""


def _normalized_icloud_download_status(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    prefix = "NSURLUbiquitousItemDownloadingStatus"
    if text.startswith(prefix):
        text = text[len(prefix) :]
    return text[:1].lower() + text[1:] if text else text


def _quarantine_unverified_icloud_item(path: Path) -> None:
    """Hide an unverified iCloud item without deleting personal backup data."""
    if not path.exists():
        return
    hidden_name = path.name if path.name.startswith(".") else f".{path.name}"
    os.replace(path, path.with_name(f"{hidden_name}.{uuid.uuid4().hex}.unverified"))


def _trash_icloud_item(path: Path) -> None:
    """Move a stale iCloud copy to macOS Trash, preserving recovery."""
    path = Path(path)
    if not path.exists():
        return
    try:
        subprocess.run(
            [
                "/usr/bin/osascript",
                "-l",
                "JavaScript",
                "-e",
                _ICLOUD_TRASH_SCRIPT,
                "--",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=_configured_icloud_timeout_seconds(),
        )
    except backup_daily.BackupTimeoutError:
        raise
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() or str(exc)
        raise ICloudProbeError(f"iCloud trash operation failed for {path}: {detail}") from exc
    except OSError as exc:
        raise ICloudProbeError(f"iCloud trash operation could not run for {path}: {exc}") from exc


def _trash_stale_unverified_icloud_items(icloud_dir: Path, logical_sha256: str) -> None:
    """Trash failed copies only after this run verified the same logical archive."""
    if not logical_sha256:
        return
    prefix = f".claude-jsonl-{logical_sha256}"
    matching = sorted(Path(icloud_dir).glob(f"{prefix}*.unverified"), key=lambda path: path.stat().st_mtime)
    # Keep one recoverable failed copy even after a verified copy exists; repeated
    # failures must not accumulate, while the newest quarantined bytes remain available.
    targets = matching[:-1] if len(matching) > 1 else matching
    for path in targets:
        _trash_icloud_item(path)


def _icloud_item_state(
    path: Path,
    *,
    request_download: bool = False,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Read authoritative iCloud state, optionally forcing cloud materialization."""
    try:
        completed = subprocess.run(
            [
                "/usr/bin/osascript",
                "-l",
                "JavaScript",
                "-e",
                _ICLOUD_STATUS_SCRIPT,
                "--",
                "download" if request_download else "status",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except backup_daily.BackupTimeoutError:
        raise
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() or str(exc)
        raise ICloudProbeError(f"iCloud status probe failed for {path}: {detail}") from exc
    except OSError as exc:
        raise ICloudProbeError(f"iCloud status probe could not run for {path}: {exc}") from exc
    try:
        state = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ICloudProbeError(f"iCloud status returned invalid JSON: {completed.stdout!r}") from exc
    if not isinstance(state, dict):
        raise ICloudProbeError(f"iCloud status returned a non-object: {state!r}")
    state["downloading_status"] = _normalized_icloud_download_status(state.get("downloading_status"))
    return state


def copy_archive_to_icloud(
    archive_path: Path,
    icloud_dir: Path,
    *,
    timeout_seconds: float | None = None,
    poll_interval_seconds: float = 2.0,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Copy to iCloud, force materialization, then verify authoritative state and bytes."""
    archive_path = Path(archive_path).expanduser()
    icloud_dir = Path(icloud_dir).expanduser()
    expected_size = archive_path.stat().st_size
    configured_timeout = _configured_icloud_timeout_seconds() if timeout_seconds is None else timeout_seconds
    deadline = (
        deadline
        if deadline is not None
        else _icloud_deadline_for_archive(
            archive_path,
            timeout_seconds=configured_timeout,
        )
    )

    def remaining_seconds() -> float:
        return max(deadline - _monotonic(), 0.001)

    icloud_dir.mkdir(parents=True, exist_ok=True)
    _check_icloud_deadline(deadline, "preparing the iCloud directory")
    expected_sha256 = _sha256_file(archive_path, deadline=deadline)
    logical_sha256 = _sha256_gzip_payload(archive_path, deadline=deadline)
    suffix = "".join(archive_path.suffixes)
    destination = icloud_dir / f"claude-jsonl-{logical_sha256}{suffix}"
    placeholder = destination.with_name(f".{destination.name}.icloud")

    def receipt(
        *,
        reused: bool,
        proof_deadline: float | None = deadline,
        proven_size: int | None = None,
        proven_sha256: str | None = None,
    ) -> dict[str, Any]:
        _check_icloud_deadline(proof_deadline, "building the iCloud receipt")
        actual_size = destination.stat().st_size if proven_size is None else proven_size
        actual_sha256 = _sha256_file(destination, deadline=proof_deadline) if proven_sha256 is None else proven_sha256
        return {
            "path": str(destination),
            "status": "verified",
            "uploaded": True,
            "materialization": "MATERIALIZED",
            "bytes": actual_size,
            "sha256": actual_sha256,
            "source_sha256": expected_sha256,
            "logical_sha256": logical_sha256,
            "downloading_status": "current",
            "reused": reused,
        }

    def pending_receipt() -> dict[str, Any]:
        return {
            "path": str(destination),
            "status": "pending",
            "uploaded": False,
            "materialization": "MATERIALIZED",
            "bytes": expected_size,
            "sha256": expected_sha256,
            "source_sha256": expected_sha256,
            "logical_sha256": logical_sha256,
            "downloading_status": "current",
            "reused": False,
        }

    # A logical address is immutable. If a prior verified copy already occupies
    # it, materialize and validate that object rather than replacing it before a
    # retry is proven. Gzip header metadata may differ while the tar payload is
    # identical, which is exactly what the logical address represents.
    if destination.exists() or placeholder.exists():
        try:
            status_path = placeholder if not destination.exists() and placeholder.exists() else destination
            state = _icloud_item_state(
                status_path,
                request_download=True,
                timeout_seconds=remaining_seconds(),
            )
            while True:
                uploading_error = state.get("uploading_error")
                if uploading_error:
                    raise RuntimeError(f"existing iCloud upload failed for {destination}: {uploading_error}")
                uploaded = state.get("is_uploaded") is True and state.get("is_uploading") is False
                materialized = state.get("downloading_status") == "current" and destination.is_file()
                if state.get("is_ubiquitous") is True and uploaded and materialized:
                    actual_logical_sha256 = _sha256_gzip_payload(destination, deadline=deadline)
                    if actual_logical_sha256 != logical_sha256:
                        raise RuntimeError(
                            "iCloud logical-address collision: "
                            f"path={destination} expected={logical_sha256} actual={actual_logical_sha256}"
                        )
                    result = receipt(reused=True)
                    _trash_stale_unverified_icloud_items(icloud_dir, logical_sha256)
                    return result
                if _monotonic() >= deadline:
                    if state.get("is_uploading") is True and destination.is_file():
                        return pending_receipt()
                    raise ICloudDeadlineExceeded(
                        "existing iCloud copy was not uploaded and materialized before its deadline: "
                        f"path={destination} state={state!r}"
                    )
                _sleep(min(poll_interval_seconds, remaining_seconds()))
                status_path = placeholder if not destination.exists() and placeholder.exists() else destination
                state = _icloud_item_state(
                    status_path,
                    request_download=True,
                    timeout_seconds=remaining_seconds(),
                )
        except Exception as exc:
            # This path was not proven usable. Preserve it under a unique hidden
            # name, then let the normal fresh-copy path repair the logical address.
            if isinstance(
                exc,
                (
                    backup_daily.BackupTimeoutError,
                    ICloudDeadlineExceeded,
                    ICloudProbeError,
                    subprocess.TimeoutExpired,
                ),
            ):
                raise
            _quarantine_unverified_icloud_item(destination)
            _quarantine_unverified_icloud_item(placeholder)
            if _monotonic() >= deadline:
                raise

    temp_path = icloud_dir / f".{destination.name}.{os.getpid()}.partial"
    try:
        with archive_path.open("rb") as source, temp_path.open("xb") as destination_handle:
            while chunk := source.read(1024 * 1024):
                _check_icloud_deadline(deadline, f"copying {archive_path} to iCloud")
                destination_handle.write(chunk)
            _check_icloud_deadline(deadline, f"copying {archive_path} to iCloud")
            destination_handle.flush()
            os.fsync(destination_handle.fileno())
        _check_icloud_deadline(deadline, "publishing the iCloud copy")
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)

    # The local phase ends only after the published destination has its own exact
    # size/hash proof. The network phase may still be in progress after this point;
    # that is a durable pending receipt, not a failed local copy.
    actual_size = destination.stat().st_size
    actual_sha256 = _sha256_file(destination, deadline=deadline)
    if actual_size != expected_size or actual_sha256 != expected_sha256:
        _quarantine_unverified_icloud_item(destination)
        raise RuntimeError(
            "iCloud local copy content mismatch: "
            f"expected size={expected_size} sha256={expected_sha256}, "
            f"actual size={actual_size} sha256={actual_sha256}"
        )

    # The local copy/hash budget is complete. Network status gets a fresh phase
    # budget, so an expired disk-scaled deadline cannot become a 0.001-second
    # osascript timeout on the upload probe.
    network_deadline = _monotonic() + configured_timeout

    def network_remaining_seconds() -> float:
        return max(network_deadline - _monotonic(), 0.001)

    verified = False
    pending = False
    try:
        state = _icloud_item_state(destination, request_download=True, timeout_seconds=network_remaining_seconds())
        while True:
            uploading_error = state.get("uploading_error")
            if uploading_error:
                raise RuntimeError(f"iCloud upload failed for {destination}: {uploading_error}")
            uploaded = state.get("is_uploaded") is True and state.get("is_uploading") is False
            materialized = state.get("downloading_status") == "current" and destination.is_file()
            if state.get("is_ubiquitous") is True and uploaded and materialized:
                actual_size = destination.stat().st_size
                proof_deadline = _icloud_deadline_for_archive(
                    destination,
                    timeout_seconds=configured_timeout,
                )
                try:
                    actual_sha256 = _sha256_file(destination, deadline=proof_deadline)
                except ICloudDeadlineExceeded:
                    pending = True
                    return pending_receipt()
                if actual_size != expected_size or actual_sha256 != expected_sha256:
                    raise RuntimeError(
                        "iCloud copy content mismatch: "
                        f"expected size={expected_size} sha256={expected_sha256}, "
                        f"actual size={actual_size} sha256={actual_sha256}"
                    )
                verified = True
                result = receipt(
                    reused=False,
                    proof_deadline=proof_deadline,
                    proven_size=actual_size,
                    proven_sha256=actual_sha256,
                )
                _trash_stale_unverified_icloud_items(icloud_dir, logical_sha256)
                return result
            if _monotonic() >= deadline and state.get("is_uploading") is True and destination.is_file():
                pending = True
                return pending_receipt()
            if _monotonic() >= network_deadline:
                if state.get("is_uploading") is True and destination.is_file():
                    pending = True
                    return pending_receipt()
                placeholder = destination.with_name(f".{destination.name}.icloud")
                materialization = "PLACEHOLDER" if placeholder.exists() or not destination.exists() else "PENDING"
                raise RuntimeError(
                    "iCloud copy was not uploaded and materialized before its deadline: "
                    f"path={destination} materialization={materialization} state={state!r}"
                )
            _sleep(min(poll_interval_seconds, network_remaining_seconds()))
            placeholder = destination.with_name(f".{destination.name}.icloud")
            status_path = placeholder if not destination.exists() and placeholder.exists() else destination
            state = _icloud_item_state(status_path, request_download=True, timeout_seconds=network_remaining_seconds())
    finally:
        if not verified and not pending:
            _quarantine_unverified_icloud_item(destination)
            _quarantine_unverified_icloud_item(destination.with_name(f".{destination.name}.icloud"))


def _icloud_copy_receipt(copy_result: dict[str, Any], icloud_dir: Path) -> tuple[str, dict[str, Any]]:
    """Reduce a verified copy result to the durable state needed for later revalidation."""
    path = Path(copy_result.get("path", "")).expanduser()
    directory = Path(icloud_dir).expanduser()
    if not path.name or path.parent != directory:
        raise RuntimeError(f"iCloud copy receipt is outside the configured directory: {path}")
    size = copy_result.get("bytes")
    sha256 = copy_result.get("sha256")
    if not isinstance(size, int) or size < 0 or not isinstance(sha256, str) or len(sha256) != 64:
        raise RuntimeError(f"iCloud copy receipt is missing exact-byte proof: {copy_result!r}")
    status = copy_result.get("status", "verified")
    if status not in {"pending", "verified"}:
        raise RuntimeError(f"iCloud copy receipt has an invalid status: {copy_result!r}")
    receipt = {
        "path": str(path),
        "bytes": size,
        "sha256": sha256,
        "status": status,
    }
    logical_sha256 = copy_result.get("logical_sha256")
    if isinstance(logical_sha256, str) and logical_sha256:
        receipt["logical_sha256"] = logical_sha256
    return path.name, receipt


def _drop_pending_icloud_archive(state: dict[str, Any], archive_name: str) -> None:
    files = state.get("files")
    if isinstance(files, dict):
        for entry in files.values():
            if isinstance(entry, dict) and entry.get("icloud_archive") == archive_name:
                entry.pop("icloud_archive", None)
                entry["icloud_required"] = True
    receipts = state.get("icloud_archives")
    if isinstance(receipts, dict):
        receipts.pop(archive_name, None)


def _resolve_pending_icloud_receipts(state: dict[str, Any], icloud_dir: Path) -> bool:
    """Resolve pending copies with a cheap status/hash check before inventory selection."""
    receipts = state.get("icloud_archives")
    if not isinstance(receipts, dict):
        return False
    directory = Path(icloud_dir).expanduser()
    changed = False
    for archive_name, receipt in list(receipts.items()):
        if not isinstance(receipt, dict) or receipt.get("status") != "pending":
            continue
        path = Path(receipt.get("path", directory / archive_name)).expanduser()
        if path.parent != directory or not path.is_file():
            _drop_pending_icloud_archive(state, archive_name)
            changed = True
            continue
        item_state = _icloud_item_state(path, request_download=False, timeout_seconds=5.0)
        uploading_error = item_state.get("uploading_error")
        if uploading_error:
            raise RuntimeError(f"iCloud upload failed for {path}: {uploading_error}")
        uploaded = item_state.get("is_uploaded") is True and item_state.get("is_uploading") is False
        materialized = item_state.get("downloading_status") == "current" and path.is_file()
        if not (item_state.get("is_ubiquitous") is True and uploaded and materialized):
            continue
        expected_size = receipt.get("bytes")
        expected_sha256 = receipt.get("sha256")
        if (
            not isinstance(expected_size, int)
            or not isinstance(expected_sha256, str)
            or path.stat().st_size != expected_size
            or _sha256_file(path) != expected_sha256
        ):
            _quarantine_unverified_icloud_item(path)
            _drop_pending_icloud_archive(state, archive_name)
            changed = True
            continue
        receipt.update(
            {
                "status": "verified",
                "uploaded": True,
                "materialization": "MATERIALIZED",
                "downloading_status": "current",
            }
        )
        changed = True
        _trash_stale_unverified_icloud_items(directory, receipt.get("logical_sha256", ""))

    if changed:
        state["icloud_archives"] = dict(receipts)
        state["icloud_directory"] = str(directory)
        state["icloud_verified"] = not any(
            isinstance(receipt, dict) and receipt.get("status") == "pending" for receipt in receipts.values()
        )
    return changed


def _icloud_inventory_is_verified(
    state: dict[str, Any],
    candidates: list[JsonlCandidate],
    icloud_dir: Path,
    *,
    timeout_seconds: float | None = None,
    poll_interval_seconds: float = 2.0,
    validated_sources: set[str] | None = None,
    pending_sources: set[str] | None = None,
    deadline: float | None = None,
) -> bool:
    """Revalidate every iCloud object that current source-state entries rely on.

    Finder placeholders are not proof. Each referenced object is requested for
    download, required to report authoritative uploaded/current state, then
    checked against the exact size and SHA-256 persisted after its original copy.
    Legacy marker-only state therefore bootstraps once instead of being trusted.
    """
    directory = Path(icloud_dir).expanduser()
    files = state.get("files")
    candidates_by_path = {candidate.path.as_posix(): candidate for candidate in candidates}
    if state.get("icloud_directory") != str(directory):
        unavailable_sources = []
        if isinstance(files, dict):
            unavailable_sources = sorted(
                source_path
                for source_path, entry in files.items()
                if source_path not in candidates_by_path
                and isinstance(entry, dict)
                and (entry.get("icloud_required") is True or bool(entry.get("icloud_archive")))
            )
        if unavailable_sources:
            raise RuntimeError(
                "iCloud directory changed and the new destination cannot be seeded because "
                f"previously covered sources are unavailable: sources={unavailable_sources!r}"
            )
        return False

    receipts = state.get("icloud_archives")
    if not isinstance(files, dict):
        return not candidates
    if not isinstance(receipts, dict):
        receipts = {}

    referenced_by_sources: dict[str, set[str]] = {}
    complete = True
    for source_path, entry in files.items():
        candidate = candidates_by_path.get(source_path)
        if not isinstance(entry, dict):
            continue
        # Changed/new sources are selected for this run and receive a new receipt.
        if candidate is not None and (entry.get("mtime") != candidate.mtime or entry.get("size") != candidate.size):
            continue
        archive_name = entry.get("icloud_archive")
        if not isinstance(archive_name, str) or not archive_name or Path(archive_name).name != archive_name:
            if candidate is None:
                if entry.get("icloud_required") is True:
                    raise RuntimeError(
                        "iCloud coverage cannot be repaired because a required source is unavailable: "
                        f"source={source_path}"
                    )
                # State predating the optional iCloud leg can retain Drive-only
                # entries after their local source disappears. Such an entry never
                # claimed iCloud coverage, so it is outside this inventory.
                continue
            complete = False
            continue
        referenced_by_sources.setdefault(archive_name, set()).add(source_path)

    if candidates and not referenced_by_sources:
        return False

    def invalid_archive(archive_name: str, reason: str, *, quarantine: bool = False) -> bool:
        unavailable_sources = sorted(referenced_by_sources[archive_name] - candidates_by_path.keys())
        if unavailable_sources:
            raise RuntimeError(
                "iCloud coverage cannot be repaired because its archive is invalid and a source is unavailable: "
                f"archive={archive_name} reason={reason} sources={unavailable_sources!r}"
            )
        if quarantine:
            destination = directory / archive_name
            _quarantine_unverified_icloud_item(destination)
            _quarantine_unverified_icloud_item(directory / f".{archive_name}.icloud")
        return False

    configured_timeout = _configured_icloud_timeout_seconds() if timeout_seconds is None else timeout_seconds
    deadline = deadline if deadline is not None else _monotonic() + configured_timeout
    for archive_name in sorted(referenced_by_sources):
        try:
            _check_icloud_deadline(deadline, f"validating iCloud inventory archive {archive_name}")
            receipt = receipts.get(archive_name)
            if not isinstance(receipt, dict):
                invalid_archive(archive_name, "missing exact-byte receipt")
                complete = False
                continue
            expected_size = receipt.get("bytes")
            expected_sha256 = receipt.get("sha256")
            if (
                not isinstance(expected_size, int)
                or expected_size < 0
                or not isinstance(expected_sha256, str)
                or len(expected_sha256) != 64
            ):
                invalid_archive(archive_name, "malformed exact-byte receipt")
                complete = False
                continue
            if receipt.get("status") == "pending":
                destination = directory / archive_name
                if (
                    destination.is_file()
                    and destination.stat().st_size == expected_size
                    and _sha256_file(destination, deadline=deadline) == expected_sha256
                ):
                    if pending_sources is not None:
                        pending_sources.update(referenced_by_sources[archive_name])
                else:
                    invalid_archive(archive_name, "pending archive is missing or its bytes changed")
                complete = False
                continue

            destination = directory / archive_name
            placeholder = directory / f".{archive_name}.icloud"
            if not destination.exists() and not placeholder.exists():
                invalid_archive(archive_name, "archive and placeholder are missing")
                complete = False
                continue

            archive_valid = True
            while True:
                _check_icloud_deadline(deadline, f"probing iCloud inventory archive {archive_name}")
                remaining = max(deadline - _monotonic(), 0.001)
                status_path = placeholder if not destination.exists() and placeholder.exists() else destination
                item_state = _icloud_item_state(
                    status_path,
                    request_download=True,
                    timeout_seconds=remaining,
                )
                uploaded = item_state.get("is_uploaded") is True and item_state.get("is_uploading") is False
                materialized = item_state.get("downloading_status") == "current" and destination.is_file()
                if item_state.get("uploading_error"):
                    invalid_archive(
                        archive_name,
                        f"upload error: {item_state['uploading_error']}",
                        quarantine=True,
                    )
                    archive_valid = False
                    break
                if item_state.get("is_ubiquitous") is True and uploaded and materialized:
                    if (
                        destination.stat().st_size != expected_size
                        or _sha256_file(destination, deadline=deadline) != expected_sha256
                    ):
                        invalid_archive(
                            archive_name,
                            "materialized bytes do not match the receipt",
                            quarantine=True,
                        )
                        archive_valid = False
                    elif validated_sources is not None:
                        validated_sources.update(referenced_by_sources[archive_name])
                    break
                if _monotonic() >= deadline:
                    raise ICloudDeadlineExceeded(
                        f"iCloud operation deadline exceeded while materializing inventory archive {archive_name}"
                    )
                _sleep(min(poll_interval_seconds, remaining))
            if not archive_valid:
                complete = False
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if isinstance(
                exc,
                (
                    backup_daily.BackupTimeoutError,
                    ICloudDeadlineExceeded,
                    ICloudProbeError,
                    subprocess.TimeoutExpired,
                ),
            ):
                raise
            if isinstance(exc, RuntimeError) and str(exc).startswith("iCloud coverage cannot be repaired"):
                raise
            invalid_archive(archive_name, str(exc))
            complete = False
            continue
    referenced_sources = set().union(*referenced_by_sources.values()) if referenced_by_sources else set()
    return complete and candidates_by_path.keys() <= referenced_sources


def _upload_forever_files(
    candidates: list[JsonlCandidate],
    *,
    service: Any,
    credentials: Any,
    staging_dir: Path,
    forever_folder_parts: list[str],
    machine_id: str,
) -> list[dict[str, Any]]:
    staging_dir = Path(staging_dir).expanduser()
    staging_dir.mkdir(parents=True, exist_ok=True)
    uploaded: list[dict[str, Any]] = []
    folder_ids_by_root_index: dict[int, str] = {}
    for candidate in candidates:
        with tempfile.TemporaryDirectory(prefix=".forever-", dir=staging_dir) as tmp_dir:
            suffix = backup_sources.session_suffix(candidate.path) or ".bin"
            temp_path = Path(tmp_dir) / f"payload{suffix}"
            shutil.copyfile(candidate.path, temp_path)
            sha256 = _sha256_file(temp_path)
            forever_name = f"{sha256}{suffix}"
            forever_path = Path(tmp_dir) / forever_name
            os.replace(temp_path, forever_path)
            folder_parts = [*forever_folder_parts, f"source-{candidate.root_index}"]
            folder_id = folder_ids_by_root_index.get(candidate.root_index)
            if folder_id is None:
                folder_id = backup_daily.ensure_drive_folder_chain(service, folder_parts)
                folder_ids_by_root_index[candidate.root_index] = folder_id
            drive_file = backup_daily.upload_file_to_drive_raw(
                forever_path,
                folder_id,
                credentials,
                machine_id=machine_id,
            )
            file_id = drive_file.get("id")
            if not file_id:
                raise RuntimeError(f"Drive forever upload response missing file id: {drive_file!r}")
            backup_daily.verify_drive_upload(
                service,
                file_id=file_id,
                expected_name=forever_name,
                expected_size=forever_path.stat().st_size,
                expected_machine_id=machine_id,
            )
            uploaded.append(
                {
                    "source_root_index": candidate.root_index,
                    "source_suffix": suffix,
                    "drive_file": drive_file,
                    "sha256": sha256,
                    "folder_parts": folder_parts,
                }
            )
    return uploaded


class _HashingReader:
    """File wrapper that digests exactly the bytes handed to tarfile.

    tarfile pulls through ``read``, so the digest is of the archived content itself --
    not of a separate read that could see different bytes -- at O(buffer) memory rather
    than O(file). The largest real source JSONL is ~375MB, so that distinction matters.
    """

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self._digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        chunk = self._handle.read(size)
        self._digest.update(chunk)
        return chunk

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def create_jsonl_bundle_with_digests(
    candidates: list[JsonlCandidate], staging_dir: Path, *, date_stamp: str
) -> tuple[Path | None, dict[str, str], dict[str, int]]:
    """Bundle completed source snapshots; return no archive when every source vanished."""
    if not candidates:
        raise ValueError("create_jsonl_bundle requires at least one candidate")
    staging_dir = Path(staging_dir).expanduser()
    staging_dir.mkdir(parents=True, exist_ok=True)
    archive_path = staging_dir / f"claude-jsonl-{date_stamp}.tar.gz"
    with tempfile.NamedTemporaryFile(
        prefix=f".{archive_path.name}.", suffix=".tmp", dir=staging_dir, delete=False
    ) as tmp:
        temp_path = Path(tmp.name)
    digests: dict[str, str] = {}
    sizes: dict[str, int] = {}
    try:
        with tarfile.open(temp_path, "w:gz") as tar:
            tar.dereference = True
            for candidate in candidates:
                # Open before fstat so unlink/rotation cannot invalidate the metadata.
                # Snapshot one member on disk before writing its tar header: an ENOENT
                # even partway through a read must leave no partial member in the gzip.
                # Hash exactly the snapshot bytes, at O(buffer) memory. Following links
                # and dereferencing hardlinks keeps every source a regular member.
                with tempfile.TemporaryFile(dir=staging_dir) as snapshot:
                    try:
                        with candidate.path.open("rb") as handle:
                            info = tar.gettarinfo(fileobj=handle, arcname=_archive_name(candidate))
                            reader = _HashingReader(handle)
                            tarfile.copyfileobj(reader, snapshot, info.size)
                    except OSError as exc:
                        if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
                            continue
                        raise
                    snapshot.seek(0)
                    tar.addfile(info, snapshot)
                digests[candidate.path.as_posix()] = reader.hexdigest()
                sizes[candidate.path.as_posix()] = info.size
        if not digests:
            return None, digests, sizes
        os.replace(temp_path, archive_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return archive_path, digests, sizes


def create_jsonl_bundle(candidates: list[JsonlCandidate], staging_dir: Path, *, date_stamp: str) -> Path | None:
    """Return only the archive path, or None when every candidate vanished."""
    archive_path, _, _ = create_jsonl_bundle_with_digests(candidates, staging_dir, date_stamp=date_stamp)
    return archive_path


def _partial_bundle_date(name: str) -> dt.date | None:
    match = re.fullmatch(r"\.claude-jsonl-(?:backlog-)?(\d{4}-\d{2}-\d{2})(?:-\d{12}-\d+)?\.tar\.gz\.[^.]+\.tmp", name)
    if match is None:
        return None
    try:
        return dt.date.fromisoformat(match.group(1))
    except ValueError:
        return None


def _audit_staging_temps(staging_dir: Path) -> None:
    for path in sorted(Path(staging_dir).iterdir()):
        if path.is_symlink():
            continue
        if path.is_file() and _partial_bundle_date(path.name) is not None:
            print(f"JSONL crash remnant: name={path.name} bytes={path.stat().st_size}", file=sys.stderr)
        elif path.is_dir() and path.name.startswith(".forever-"):
            size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink())
            print(f"JSONL forever crash remnant: name={path.name} bytes={size}", file=sys.stderr)


def _cleanup_stale_staging_temps(staging_dir: Path, *, older_than_days: int = 7) -> None:
    """Remove only this job's old bundle temps while holding its lock, if free."""
    staging_dir = Path(staging_dir).expanduser()
    if older_than_days < 1:
        raise ValueError("older_than_days must be positive")
    with (staging_dir / ".jsonl-backup.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            cutoff = time.time() - older_than_days * 86400
            for path in staging_dir.iterdir():
                if _partial_bundle_date(path.name) is None or path.is_symlink():
                    continue
                try:
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_mtime >= cutoff:
                        continue
                    # A replaced candidate cannot inherit the prior file's age proof.
                    current = path.lstat()
                    if current.st_ino != info.st_ino or current.st_dev != info.st_dev:
                        continue
                    path.unlink()
                except FileNotFoundError:
                    continue
                print(f"JSONL old temp removed: name={path.name} bytes={info.st_size}", file=sys.stderr)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _compare_member_to_source(extracted: Any, source_path: Path, *, bundle_digest: str | None = None) -> str:
    """Compare archived bytes with the live source, or their bundle-time digest if it vanished."""
    try:
        source = source_path.open("rb")
    except FileNotFoundError:
        if bundle_digest is None:
            raise
        digest = hashlib.sha256()
        while member_chunk := extracted.read(1024 * 1024):
            digest.update(member_chunk)
        return "vanished" if digest.hexdigest() == bundle_digest else "diverged"
    with source:
        while member_chunk := extracted.read(1024 * 1024):
            if source.read(len(member_chunk)) != member_chunk:
                return "diverged"
        return "append_snapshot" if source.read(1) else "exact"


def verify_jsonl_bundle(
    archive_path: Path,
    *,
    expected_file_count: int | None = None,
    expected_candidates: list[JsonlCandidate] | None = None,
    expected_digests: dict[str, str] | None = None,
    expected_sizes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify a bundle; production callers should supply expected_candidates for content proof."""
    if expected_candidates is not None:
        candidate_count = len(expected_candidates)
        if expected_file_count is not None and expected_file_count != candidate_count:
            raise ValueError("expected_file_count does not match expected_candidates")
        expected_file_count = candidate_count
    if expected_file_count is None:
        raise ValueError("expected_file_count or expected_candidates is required")

    result: dict[str, Any] = {
        "verified": False,
        "bundled_file_count": expected_file_count,
        "archive_listing_count": 0,
        "content_verified_file_count": 0,
        "append_snapshot_file_count": 0,
        "vanished_after_bundle_file_count": 0,
    }
    try:
        subprocess.run(["gunzip", "-t", str(archive_path)], check=True, capture_output=True, text=True)
        result["gzip_test"] = True
        listing = subprocess.run(["tar", "-tzf", str(archive_path)], check=True, capture_output=True, text=True)
        entries = [line for line in listing.stdout.splitlines() if line.strip() and not line.endswith("/")]
        result["archive_listing_count"] = len(entries)
        if len(entries) != expected_file_count:
            result["verification_error"] = (
                f"tar listing count mismatch: expected={expected_file_count} actual={len(entries)}"
            )
            return result
        if expected_candidates is not None:
            expected_by_name = {_archive_name(candidate): candidate for candidate in expected_candidates}
            if len(expected_by_name) != len(expected_candidates):
                result["verification_error"] = "duplicate archive member name generated for source files"
                return result
            with tarfile.open(archive_path, "r:gz") as archive:
                members = [member for member in archive.getmembers() if not member.isdir()]
                actual_names = [member.name for member in members]
                if len(actual_names) != len(set(actual_names)):
                    result["verification_error"] = "archive contains duplicate member names"
                    return result
                if set(actual_names) != set(expected_by_name):
                    result["verification_error"] = "archive member names do not match source files"
                    return result
                for member in members:
                    if not member.isfile():
                        result["verification_error"] = f"archive member is not a regular file: {member.name}"
                        return result
                    candidate = expected_by_name[member.name]
                    expected_size = (expected_sizes or {}).get(candidate.path.as_posix(), candidate.size)
                    if member.size != expected_size:
                        result["verification_error"] = f"archive member size differs from bundle: {member.name}"
                        return result
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        result["verification_error"] = f"archive member cannot be read: {member.name}"
                        return result
                    comparison = _compare_member_to_source(
                        extracted,
                        candidate.path,
                        bundle_digest=(expected_digests or {}).get(candidate.path.as_posix()),
                    )
                    if comparison == "diverged":
                        result["verification_error"] = f"archive member differs from source bytes: {member.name}"
                        return result
                    if comparison == "append_snapshot":
                        result["append_snapshot_file_count"] += 1
                    elif comparison == "vanished":
                        result["vanished_after_bundle_file_count"] += 1
                    result["content_verified_file_count"] += 1
        result["verified"] = True
    except backup_daily.BackupTimeoutError:
        raise
    except Exception as exc:
        result.setdefault("gzip_test", False)
        result["verification_error"] = str(exc)
    return result


def _update_state_for_uploaded(
    state: dict[str, Any],
    candidates: list[JsonlCandidate],
    archive_name: str | None = None,
    *,
    archive_id: str | None = None,
    archive_md5: str | None = None,
    digests: dict[str, str] | None = None,
    icloud_dir: Path | None = None,
    icloud_copy: dict[str, Any] | None = None,
    clear_icloud_verification: bool = False,
) -> dict[str, Any]:
    """Record which archive object carries each file, and the bytes it carried.

    Without this provenance a later prune cannot know it is removing the last
    surviving copy of a file, which is exactly how a covered file becomes
    unrecoverable while state still reports it as backed up.
    """
    files = dict(state.get("files") or {})
    existing_icloud_directory = state.get("icloud_directory")
    icloud_archive_name: str | None = None
    icloud_receipt: dict[str, Any] | None = None
    icloud_copy_status = "verified"
    if icloud_copy is not None:
        if icloud_dir is None:
            raise RuntimeError("an iCloud copy receipt requires its configured directory")
        icloud_archive_name, icloud_receipt = _icloud_copy_receipt(icloud_copy, icloud_dir)
        icloud_copy_status = icloud_receipt["status"]
    for candidate in candidates:
        entry: dict[str, Any] = {"mtime": candidate.mtime, "size": candidate.size}
        if archive_name and archive_id:
            entry["archive"] = archive_name
            entry["archive_id"] = archive_id
            if archive_md5:
                entry["archive_md5"] = archive_md5
            digest = (digests or {}).get(candidate.path.as_posix())
            entry["sha256"] = digest if digest else _sha256_file(candidate.path)
        if icloud_archive_name is not None:
            entry["icloud_archive"] = icloud_archive_name
        elif isinstance(existing_icloud_directory, str) and existing_icloud_directory:
            entry["icloud_required"] = True
        files[candidate.path.as_posix()] = entry
    updated = {
        "files": files,
        "drive_archives": dict(state.get("drive_archives") or {}),
        "local_retention_revoke_pending": state.get("local_retention_revoke_pending", False),
        "updated_at": dt.datetime.now(dt.UTC).isoformat(),
    }

    archives = dict(state.get("icloud_archives") or {})
    if icloud_archive_name is not None and icloud_receipt is not None:
        archives[icloud_archive_name] = icloud_receipt
    referenced_archives = {
        entry.get("icloud_archive")
        for entry in files.values()
        if isinstance(entry, dict) and isinstance(entry.get("icloud_archive"), str)
    }
    retained_archives = {name: receipt for name, receipt in archives.items() if name in referenced_archives}
    if retained_archives:
        updated["icloud_archives"] = retained_archives

    if icloud_dir is not None:
        updated["icloud_directory"] = str(Path(icloud_dir).expanduser())
        if not clear_icloud_verification and icloud_copy_status == "verified":
            updated["icloud_verified"] = True
        elif icloud_copy_status == "pending":
            updated["icloud_verified"] = False
    elif not clear_icloud_verification and state.get("icloud_verified") is True:
        existing_directory = state.get("icloud_directory")
        if isinstance(existing_directory, str) and existing_directory:
            updated["icloud_directory"] = existing_directory
            updated["icloud_verified"] = True
    return updated


def _enqueue_run_summary(result: dict[str, Any], *, queue_dir: Path | None) -> None:
    if result["status"] == "uploaded":
        content = (
            f"JSONL backup uploaded {result['bundled_file_count']} files to Drive; "
            f"verified={result['verified']} archive={result.get('archive')}"
        )
        importance = 7 if result.get("verified") else 9
    elif result["status"] == "created":
        content = (
            f"JSONL backup created local bundle with {result['bundled_file_count']} files; "
            f"verified={result['verified']} archive={result.get('archive')}"
        )
        importance = 6 if result.get("verified") else 9
    else:
        content = f"JSONL backup {result['message']}"
        importance = 5
    enqueue_store(
        content=content,
        memory_type="milestone",
        project="brainlayer",
        tags=["backup", "jsonl"],
        importance=importance,
        source="jsonl_backup",
        queue_dir=queue_dir,
    )


def backlog_log_path(log_path: Path) -> Path:
    """Beside the nightly log, whose last line has to stay the nightly run's own row."""
    return log_path.with_name(f"{log_path.stem}-backlog{log_path.suffix}")


def _record_run(result: dict[str, Any], *, log_path: Path, queue_dir: Path | None, backlog: bool) -> None:
    if not backlog:
        _append_json_log(log_path, result)
        _enqueue_run_summary(result, queue_dir=queue_dir)
        return
    if result.get("uploaded") is True:
        result["backlog_remaining_file_count"] -= result["bundled_file_count"]
        result["backlog_remaining_bytes"] -= result["bundled_source_bytes"]
    _append_json_log(backlog_log_path(log_path), result)


def _serialized_by_staging_dir(function):
    """Serialize discovery through state persistence for one staging directory."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        staging_dir = Path(kwargs.get("staging_dir", DEFAULT_STAGING_DIR)).expanduser()
        staging_dir.mkdir(parents=True, exist_ok=True)
        _cleanup_stale_staging_temps(staging_dir)
        lock_path = staging_dir / ".jsonl-backup.lock"
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            return function(*args, **kwargs)

    return wrapper


@_serialized_by_staging_dir
def run_backup(
    *,
    source_roots: list[Path | BackupSourceRoot] | None = None,
    state_path: Path = DEFAULT_STATE_PATH,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    log_path: Path = DEFAULT_LOG_PATH,
    queue_dir: Path | None = None,
    folder_parts: list[str] = DEFAULT_FOLDER_PARTS,
    date_stamp: str | None = None,
    now: float | None = None,
    upload: bool = True,
    active_skip_seconds: int = DEFAULT_ACTIVE_SKIP_SECONDS,
    forever_folder_parts: list[str] = DEFAULT_FOREVER_FOLDER_PARTS,
    icloud_dir: Path | None = None,
    backlog: bool = False,
    backlog_part_bytes: int | None = None,
) -> dict[str, Any]:
    """Back up tonight's changed files or, with ``backlog``, one part of the old files still waiting.

    A backlog part runs after a finished nightly run. It repeats none of that run's Drive listing,
    retention or iCloud inventory work, and logs beside the nightly log, whose last row stays the run's.
    """
    date_stamp = date_stamp or _today()
    _audit_staging_temps(Path(staging_dir).expanduser())
    now = time.time() if now is None else now
    attempted_at = dt.datetime.fromtimestamp(now, dt.UTC).isoformat()
    retention_enabled = _retention_enabled() and not backlog
    retention_receipt = {
        "retention": "enabled" if retention_enabled else "disabled",
        "retention_mode": "trash",
        "retention_deleted": [],
    }
    roots = source_roots or default_source_roots()
    state_path = Path(state_path).expanduser()
    state = _load_state(state_path)
    part_bytes = _backlog_part_bytes() if backlog_part_bytes is None else backlog_part_bytes
    candidates, held_back = _hold_back_login_data(_discover_jsonl_candidates(roots), Path(staging_dir).expanduser())
    candidates, waiting = _split_backlog(
        candidates, state.get("files") or {}, now=now, room=None if backlog else part_bytes
    )
    if backlog:
        candidates = _backlog_part(waiting, part_bytes)
        _require_backlog_room(Path(staging_dir).expanduser(), sum(candidate.size for candidate in candidates))
    retention_receipt.update(
        {
            "backlog_remaining_file_count": sum(map(len, waiting)),
            "backlog_remaining_bytes": sum(map(_unit_bytes, waiting)),
            "held_back_login_file_count": len(held_back),
        }
    )
    selection_state = state
    icloud_bootstrap_pending = False
    pending_icloud_sources: set[str] = set()
    if upload and icloud_dir is not None and not backlog:
        if _resolve_pending_icloud_receipts(state, icloud_dir):
            _atomic_write_json(state_path, state)
        validated_icloud_sources: set[str] = set()
        icloud_covered = _icloud_inventory_is_verified(
            state,
            candidates,
            icloud_dir,
            validated_sources=validated_icloud_sources,
            pending_sources=pending_icloud_sources,
        )
        if not icloud_covered:
            # Legacy state proves only Drive coverage. The first iCloud-enabled run
            # must seed iCloud with every source rather than falsely returning no-op.
            state_files = state.get("files") or {}
            selection_state = {
                "files": {
                    source_path: entry
                    for source_path, entry in state_files.items()
                    if source_path in validated_icloud_sources
                }
            }
            icloud_bootstrap_pending = True
    credentials = None
    service = None
    surviving_archives: dict[str, str | None] | None = None
    drive_objects: dict[str, list[dict[str, Any]]] = {}
    if backlog:
        surviving_archives = {}  # A waiting file has no state entry, so no archive can vouch for it.
    elif upload:
        # 2026-09-09 retention incident / PR #815: 22 uploaded+verified daily bundles
        # later disappeared under retention while unchanged files still read as covered.
        # The live Drive inventory must be fetched BEFORE coverage is decided; otherwise
        # state can vouch for an object that no longer exists. CI pins this ordering in
        # backup_retention_invariant.py.
        # Authenticate only when a listing is actually needed. When no entry claims
        # archive-backed coverage there is nothing to verify, so a run that would be a
        # clean no-op does not touch Drive. Once entries DO claim coverage the listing is
        # unavoidable -- survival cannot be proven without asking.
        if state.get("drive_archives") or any(
            isinstance(e, dict) and e.get("archive_id") for e in (state.get("files") or {}).values()
        ):
            try:
                credentials = backup_daily.get_drive_credentials()
                service = backup_daily.build_drive_service()
                surviving_archives = _list_surviving_archives(service, folder_parts, drive_objects)
            except Exception as exc:
                surviving_archives = {}
                # A listing that failed mid-pagination already filled drive_objects in part.
                drive_objects.clear()
                retention_receipt["local_retention_error"] = f"Drive inventory unavailable: {exc}"
                _retention_warning(log_path, retention_receipt["local_retention_error"])
        else:
            surviving_archives = {}
    retention_receipt["local_retention_deleted"] = []
    retention_receipt["local_retention_reconciled"] = []
    if state.get("local_retention_revoke_pending"):
        retention_receipt["local_retention_error"] = (
            "Receipt loss after interrupted Drive pruning; local retention receipts need reconciliation"
        )
        _retention_warning(log_path, retention_receipt["local_retention_error"])
    if upload and drive_objects and "local_retention_error" not in retention_receipt:
        try:
            reconciled = reconcile_drive_receipts(
                Path(staging_dir).expanduser(), state=state, now=now, drive_objects=drive_objects
            )
            if reconciled:
                _atomic_write_json(state_path, state)
                _append_json_log(log_path, {"event": "local_retention_reconciled", "names": reconciled})
            retention_receipt["local_retention_reconciled"] = reconciled
        except Exception as exc:
            retention_receipt["local_retention_error"] = f"receipt reconciliation failed: {exc}"
            _retention_warning(log_path, retention_receipt["local_retention_error"])
    if backlog:
        pass  # The nightly run just swept the local archives.
    elif upload and "local_retention_error" not in retention_receipt:
        try:
            retention_receipt["local_retention_deleted"] = prune_local_archives(
                Path(staging_dir).expanduser(),
                state_path=state_path,
                log_path=log_path,
                now=now,
                surviving_archives=(surviving_archives or {}),
            )
        except Exception as exc:
            retention_receipt["local_retention_error"] = str(exc)
            _retention_warning(log_path, str(exc))
    elif upload:
        try:
            _report_blocked_local_archives(
                Path(staging_dir).expanduser(),
                log_path=log_path,
                now=now,
                reason=retention_receipt["local_retention_error"],
            )
        except Exception as exc:
            _retention_warning(log_path, f"Blocked sweep reporting failed: {exc}")
    changed, active, covered, vanished = _select_backup_candidates(
        candidates,
        state=selection_state,
        now=now,
        active_skip_seconds=active_skip_seconds,
        surviving_archives=surviving_archives,
    )

    # A byte-stable pending iCloud copy is deliberately neither covered nor
    # eligible for a replacement bundle. Its existing upload gets another run
    # to resolve; only a missing or changed copy is selected again.
    pending_candidates = [candidate for candidate in changed if candidate.path.as_posix() in pending_icloud_sources]
    if pending_candidates:
        changed = [candidate for candidate in changed if candidate.path.as_posix() not in pending_icloud_sources]

    archive_path = None
    bundle_digests: dict[str, str] = {}
    bundle_sizes: dict[str, int] = {}
    if changed:
        archive_path, bundle_digests, bundle_sizes = create_jsonl_bundle_with_digests(
            changed, staging_dir, date_stamp=date_stamp
        )
        bundled = [candidate for candidate in changed if candidate.path.as_posix() in bundle_digests]
        vanished += len(changed) - len(bundled)
        changed = bundled

    if archive_path is None and pending_candidates:
        error = (
            f"iCloud coverage is pending; repair deferred while {len(pending_candidates)} source(s) finish uploading"
        )
        result = {
            "attempted_at": attempted_at,
            "status": "deferred",
            "uploaded": False,
            "verified": False,
            "already_covered_files": covered,
            "discovered_file_count": len(candidates),
            "skipped_active_count": len(active),
            "vanished_source_count": vanished,
            "icloud_pending_file_count": len(pending_candidates),
            "icloud_repair_deferred": True,
            "error": error,
            "message": error,
            **retention_receipt,
        }
        _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
        return result

    if archive_path is None and icloud_bootstrap_pending and active:
        error = (
            "iCloud coverage is not verified; repair deferred because "
            f"{len(active)} discovered source(s) are still active"
        )
        result = {
            "attempted_at": attempted_at,
            "status": "deferred",
            "uploaded": False,
            "verified": False,
            "already_covered_files": covered,
            "discovered_file_count": len(candidates),
            "skipped_active_count": len(active),
            "vanished_source_count": vanished,
            "icloud_repair_deferred": True,
            "error": error,
            "message": error,
            **retention_receipt,
        }
        _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
        return result

    if archive_path is None:
        result: dict[str, Any] = {
            "attempted_at": attempted_at,
            "status": "no-op",
            "uploaded": False,
            "verified": True,
            "already_covered_files": covered,
            "discovered_file_count": len(candidates),
            "skipped_active_count": len(active),
            "vanished_source_count": vanished,
            "message": f"no-op, {covered} files already covered",
            **retention_receipt,
        }
        _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
        return result

    archive_size = archive_path.stat().st_size
    result = {
        "attempted_at": attempted_at,
        "status": "created",
        "archive": str(archive_path),
        "bytes": archive_size,
        "uploaded": False,
        "verified": False,
        "bundled_file_count": len(changed),
        "bundled_source_bytes": _unit_bytes(changed),
        "skipped_active_count": len(active),
        "already_covered_files": covered,
        "vanished_source_count": vanished,
        "source_file_count": len(candidates),
        "forever_uploaded_file_count": 0,
        "forever_files": [],
        **retention_receipt,
    }

    result.update(
        verify_jsonl_bundle(
            archive_path,
            expected_candidates=changed,
            expected_digests=bundle_digests,
            expected_sizes=bundle_sizes,
        )
    )
    if result["verified"] and upload:
        try:
            machine_id = backup_daily.resolve_machine_id()
        except backup_daily.InvalidMachineIdError as exc:
            result.update(
                {
                    "status": "failed",
                    "uploaded": False,
                    "verified": False,
                    "error": str(exc),
                    "message": str(exc),
                    "error_code": exc.error_code,
                }
            )
            _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
            return result
        # iCloud goes first: a failed iCloud verification must not create an
        # unrecorded duplicate Drive object that consumes the retention window.
        if icloud_dir is not None:
            result["icloud_copy"] = copy_archive_to_icloud(
                archive_path,
                icloud_dir,
            )
        if service is None:
            credentials = backup_daily.get_drive_credentials()
            service = backup_daily.build_drive_service()
        folder_id = backup_daily.ensure_drive_folder_chain(service, folder_parts)
        uploaded = backup_daily.upload_file_to_drive_raw(
            archive_path,
            folder_id,
            credentials,
            machine_id=machine_id,
        )
        file_id = uploaded.get("id")
        if not file_id:
            raise RuntimeError(f"Drive upload response missing file id: {uploaded!r}")
        backup_daily.verify_drive_upload(
            service,
            file_id=file_id,
            expected_name=archive_path.name,
            expected_size=archive_size,
            expected_machine_id=machine_id,
        )
        result.update(
            {
                "status": "uploaded",
                "uploaded": True,
                "drive_file": uploaded,
                "archive_id": file_id,
                "md5Checksum": uploaded.get("md5Checksum"),
            }
        )
        state.setdefault("drive_archives", {})[archive_path.name] = _drive_archive_receipt(
            archive_path, uploaded, now=time.time()
        )
        # Only a nightly run can finish the iCloud seed; a backlog part leaves an unfinished one unfinished.
        icloud_seed_incomplete = bool(
            (icloud_bootstrap_pending and active) or (backlog and state.get("icloud_verified") is not True)
        )
        # The same incident was two individually reasonable deletions composed together:
        # successful upload removed local staging, then Drive retention removed the remote
        # bundle. Persist the exact Drive object and archived-source digests before either
        # deletion path runs so the next selection cannot silently trust the dead copy.
        _atomic_write_json(
            state_path,
            _update_state_for_uploaded(
                state,
                changed,
                archive_path.name,
                archive_id=file_id,
                archive_md5=uploaded.get("md5Checksum"),
                digests=bundle_digests,
                # An active source was deliberately omitted from this bootstrap.
                # Leave the global marker unset so the next run seeds that source.
                icloud_dir=icloud_dir,
                icloud_copy=result.get("icloud_copy"),
                clear_icloud_verification=icloud_seed_incomplete,
            ),
        )
        try:
            # Do not move this ahead of the provenance write or loosen `_state_matches` to
            # mtime/size. That exact shape left 22 successful nights with no surviving bundle.
            retained_state = _load_state(state_path)
            authorized = retained_state.get("drive_archives", {})
            if retention_enabled:
                retained_state["drive_archives"] = {}
                retained_state["local_retention_revoke_pending"] = True
                _atomic_write_json(state_path, retained_state)
            deleted = (
                _prune_drive_backups_to_trash(
                    service,
                    folder_parts=folder_parts,
                    retention_policy=JSONL_RETENTION,
                )
                if retention_enabled
                else []
            )
            if retention_enabled:
                retained_state["drive_archives"] = {
                    name: receipt for name, receipt in authorized.items() if name not in deleted
                }
                retained_state["local_retention_revoke_pending"] = False
                _atomic_write_json(state_path, retained_state)
            result["retention_deleted"] = deleted
            if _forever_enabled():
                forever_files = _upload_forever_files(
                    changed,
                    service=service,
                    credentials=credentials,
                    staging_dir=staging_dir,
                    forever_folder_parts=forever_folder_parts,
                    machine_id=machine_id,
                )
                result["forever_files"] = forever_files
                result["forever_uploaded_file_count"] = len(forever_files)
        except Exception:
            if retention_enabled:
                _retention_warning(log_path, "Drive prune interrupted; receipt reconciliation required")
                from .job_alerts import report

                report(
                    "jsonl-retention",
                    "Drive prune interrupted; receipt reconciliation required",
                    path=state_path.parent / "job-alerts.json",
                    notify=lambda _: None,
                )
            raise
        finally:
            result["local_archive_removed"] = False
    elif not result["verified"]:
        result["status"] = "failed"
        result["message"] = f"local bundle verification failed: {result.get('verification_error', 'unknown error')}"
        _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
        return result

    _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
    return result


def _raise_backup_timeout(signum, frame) -> None:  # noqa: ARG001
    raise backup_daily.BackupTimeoutError("jsonl backup exceeded configured wall-clock timeout")


def _append_terminal_failure(log_path: Path, result: dict[str, Any]) -> None:
    """Persist terminal failures without hiding the original failure if logging also breaks."""
    try:
        _append_json_log(log_path, result)
    except Exception as exc:
        result["attempt_log_error"] = str(exc)


def _run_nightly(settings: dict[str, Any], timeout_seconds: int | None) -> tuple[int, dict[str, Any]]:
    from .job_alerts import report

    log_path = settings["log_path"]
    previous_alarm_handler = None
    if timeout_seconds is not None:
        previous_alarm_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_backup_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        result = run_backup(**settings)
    except backup_daily.BackupTimeoutError:
        result = {
            "attempted_at": dt.datetime.now(dt.UTC).isoformat(),
            "status": "failed",
            "uploaded": False,
            "verified": False,
            "error": f"timed out after {timeout_seconds}s",
        }
        _append_terminal_failure(log_path, result)
        report("jsonl-backup", "Transcript backup timed out; check the backup log")
        print(json.dumps(result, sort_keys=True), flush=True)
        return 124, result
    except Exception as exc:
        result = {
            "attempted_at": dt.datetime.now(dt.UTC).isoformat(),
            "status": "failed",
            "uploaded": False,
            "verified": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _append_terminal_failure(log_path, result)
        report("jsonl-backup", "Transcript backup failed; check the backup log")
        print(json.dumps(result, sort_keys=True), flush=True)
        return 1, result
    finally:
        if timeout_seconds is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_alarm_handler)
    print(json.dumps(result, sort_keys=True), flush=True)
    report("jsonl-retention", result.get("local_retention_error"))
    code = 0 if result.get("verified", True) else 1
    report("jsonl-backup", None if code == 0 else "Transcript backup failed verification; check the backup log")
    return code, result


def _drain_backlog(settings: dict[str, Any], *, waiting: int, seconds: float) -> tuple[int, int, str | None]:
    """Upload old files in bounded parts: (files still waiting, parts uploaded, what stopped it).

    Runs only after tonight's own files are safe, and never raises: whatever goes wrong here leaves
    the nightly result alone, and the files stay in line for the next run.
    """
    staging_dir, state_path = Path(settings["staging_dir"]).expanduser(), Path(settings["state_path"]).expanduser()
    started = dt.datetime.now()
    deadline = _monotonic() + seconds
    longest = 0.0
    parts = 0
    stamp = ""
    previous_handler = signal.signal(signal.SIGALRM, _raise_backup_timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(1.0, seconds))
        while waiting > 0 and parts < BACKLOG_PARTS_PER_RUN:
            if deadline - _monotonic() < max(BACKLOG_MIN_SECONDS, 1.5 * longest):
                break
            part_started = _monotonic()
            stamp = f"backlog-{started:%Y-%m-%d-%H%M%S%f}-{parts + 1}"
            part = run_backup(**settings, backlog=True, date_stamp=stamp)
            waiting = part["backlog_remaining_file_count"]
            if part.get("uploaded") is not True:
                # Nothing bundled: every file of the part was in use or gone. That is not a fault.
                return waiting, parts, None if part["verified"] else "an archive part failed its check"
            parts += 1
            longest = max(longest, _monotonic() - part_started)
        return waiting, parts, None
    except BacklogRoomError as exc:
        return waiting, parts, str(exc)
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        # The unrecorded partial holds only copies of files that are still on disk and still waiting.
        name = f"claude-jsonl-{stamp}.tar.gz"
        if name not in (_load_state(state_path).get("drive_archives") or {}):
            (staging_dir / name).unlink(missing_ok=True)
        _append_terminal_failure(
            backlog_log_path(settings["log_path"]),
            {"attempted_at": dt.datetime.now(dt.UTC).isoformat(), "status": "failed", "error": str(exc)},
        )
        timed_out = isinstance(exc, backup_daily.BackupTimeoutError)
        return waiting, parts, "ran out of time" if timed_out else f"stopped by {type(exc).__name__}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _write_coverage(state_path: Path, *, waiting: int, parts: int, problem: str | None) -> None:
    """Measure what is covered and leave it for the health sweep. A failure here never fails the backup."""
    from . import session_coverage
    from .job_alerts import report

    try:
        path = session_coverage.coverage_path()
        try:
            document = session_coverage.measure(_load_state(Path(state_path).expanduser()).get("files") or {})
        except Exception as exc:
            document = session_coverage.not_measured(exc)
        document["backlog"] = session_coverage.backlog_progress(
            session_coverage.read(path), waiting=waiting, parts=parts, problem=problem
        )
        session_coverage.write(path, document)
        report("session-coverage", None)
    except Exception as exc:
        # Without the file the sweep cannot tell a failure from a first night.
        report("session-coverage", f"Session coverage could not be saved ({type(exc).__name__})")


def main() -> int:
    started = _monotonic()
    timeout_seconds = _configured_backup_timeout_seconds()
    settings = {
        "staging_dir": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_STAGING_DIR", str(DEFAULT_STAGING_DIR))),
        "state_path": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_STATE_PATH", str(DEFAULT_STATE_PATH))),
        "log_path": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_LOG_PATH", str(DEFAULT_LOG_PATH))),
        "folder_parts": os.environ.get("BRAINLAYER_JSONL_BACKUP_DRIVE_FOLDER", "/".join(DEFAULT_FOLDER_PARTS)).split(
            "/"
        ),
        "icloud_dir": _configured_icloud_dir(),
    }
    code, result = _run_nightly(settings, timeout_seconds)
    waiting, parts, problem = result.get("backlog_remaining_file_count", 0), 0, None
    if code == 0 and waiting:
        left = BACKLOG_MAX_SECONDS
        if timeout_seconds is not None:
            left = min(left, timeout_seconds - (_monotonic() - started) - BACKLOG_END_MARGIN_SECONDS)
        waiting, parts, problem = _drain_backlog(settings, waiting=waiting, seconds=left)
    if code != 124:  # Out of time: the supervisor is about to stop this process.
        _write_coverage(settings["state_path"], waiting=waiting, parts=parts, problem=problem)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
