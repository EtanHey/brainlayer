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
``.jsonl.zst`` under its own name. The first twelve rows store SQLite
conversation stores as raw restore units (database, WAL and shared-memory file
together); every later row stores one checked file per store, made from a
private copy, with the WAL's rows in it and without login tables
(``session_stores``). One file or store that cannot be read is left out and
counted; it never costs the others their night.

Old files of sources added to the table never travel with the nightly files: a
run takes them afterwards, in bounded parts, each its own archive
(``claude-jsonl-backlog-...``), each recorded in state before the next and
logged in ``jsonl-backup-backlog.log``. The run's own log row says how many
were still waiting when it finished. A finished part that Drive did not confirm
stays on disk, and the next run sends that same file first.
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
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic as _monotonic
from time import sleep as _sleep
from typing import Any

from . import backup_daily, backup_sources, session_coverage, session_stores
from .backup_sources import BackupSourceRoot
from .paths import mkdir_runtime_directory
from .queue_io import enqueue_store
from .store_rules import StoreRules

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
# Set for one run by hand: the weekly stores go up although their week is not over.
WEEKLY_NOW_ENV = "BRAINLAYER_JSONL_BACKUP_WEEKLY_NOW"
BACKLOG_MAX_SECONDS = 75 * 60  # A weekly copy of a 38 GB T3 store took 30 min, its upload about 10.
BACKLOG_NIGHT_SECONDS = 45 * 60  # 20:00 to 06:00: later jobs wait behind this one and have a window around 04:00.
BACKLOG_MIN_SECONDS = 10 * 60
# Left of the job's time limit for the coverage measurement and the exit.
BACKLOG_END_MARGIN_SECONDS = 5 * 60
BACKLOG_RAW_FLOOR_BYTES = 2 * 1024**3
# Free space a part must leave: the database backup's own reserve on an M4, a working margin elsewhere.
BACKLOG_DISK_RESERVE_BYTES = {"m4": 45 * 1024**3}
BACKLOG_DEFAULT_DISK_RESERVE_BYTES = 15 * 1024**3
BACKLOG_PREFIX = "claude-jsonl-backlog-"
# Finished parts Drive has not confirmed are kept. With this many on disk no new one is made.
BACKLOG_MAX_UNSENT_PARTS = 3
# A store in use changes all day; one archive a night is enough.
STORE_REST_SECONDS = 12 * 60 * 60
IN_USE = "in use"
PARKED = "in an archive that is not sent yet"
# Kept beside a store's member, so an archive can be sent by a later run without any other record.
LIVE_STORE_HEADER = "BRAINLAYER.live"
# A member's own digest from bundling, so that a later run can tell an archive that was damaged since.
DIGEST_HEADER = "BRAINLAYER.sha256"
# Added to the name of a part that failed its own check: kept, never sent, its files go into another part.
FAILED_SUFFIX = ".failed"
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
    # Archived as a clean private copy. ``mtime`` and ``size`` are the live store's, with its log.
    store: bool = False
    rules: StoreRules | None = None  # of this store only what they name
    weekly: bool = False
    own_files: bool = False  # never a database, whatever it is called
    identity: tuple[int, ...] = ()  # Absent when resuming an archive from an earlier run.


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
    mkdir_runtime_directory(path.parent)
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
    mkdir_runtime_directory(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()  # Flush before close releases the lock shared with log_cap.


def _discover_jsonl_candidates(
    source_roots: Sequence[Path | BackupSourceRoot], skipped: backup_sources.Skipped | None = None
) -> list[JsonlCandidate]:
    candidates = [
        JsonlCandidate(
            path=source.path,
            root=source.root.path,
            root_index=source.root_index,
            mtime=source.mtime,
            size=source.size,
            tool=source.tool,
            added=source.root.added,
            store=source.store,
            rules=source.root.rules,
            weekly=source.root.weekly,
            own_files=source.root.own_files,
            identity=source.identity,
        )
        for source in backup_sources.iter_source_files(source_roots, skipped)
        if source.first
    ]
    candidates.sort(key=lambda item: item.path.as_posix())
    return candidates


def _source_sha256(candidate: JsonlCandidate) -> str:
    """The digest of what is on disk now, to compare with the digest recorded when it was archived."""
    if candidate.store:
        return session_stores.live_digest(candidate.path)
    return _sha256_file(candidate.path)


def _state_matches(
    entry: Any,
    candidate: JsonlCandidate,
    surviving_archives: dict[str, str | None] | None = None,
    receipts: Mapping[str, Any] | None = None,
) -> bool:
    """A file is covered only while a SURVIVING archive object holds its exact bytes.

    ``surviving_archives`` is the set of archive object names still present in the
    backup folder. When it is supplied (the upload path) an entry must name one of
    them and its recorded content hash must still match the file on disk. Entries
    written before archive provenance was recorded name no archive, so they cannot
    prove survival and are deliberately treated as uncovered -- re-bundling costs a
    night of upload, trusting them can cost the only remaining copy. An archive whose
    receipt says that Drive's checksum was wrong proves nothing either.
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
    if not backup_sources.archive_holds(entry, receipts or {}, surviving_archives):
        return False
    recorded_hash = entry.get("sha256")
    if not isinstance(recorded_hash, str) or not recorded_hash:
        return False
    try:
        return recorded_hash == _source_sha256(candidate)
    except backup_daily.BackupTimeoutError:
        raise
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


def _count_by_tool(reasons: Mapping[str, str], candidates: Sequence[JsonlCandidate]) -> dict[str, dict[str, int]]:
    """{tool: {reason: files}} for a log row, which names no file. A store and its sidecars count once."""
    units: dict[str, tuple[str, str]] = {}
    for candidate in candidates:
        path = candidate.path.as_posix()
        if path in reasons:
            units.setdefault(backup_sources.sqlite_main(path), (candidate.tool or "sessions", reasons[path]))
    counted: dict[str, dict[str, int]] = {}
    for tool, reason in units.values():
        row = counted.setdefault(tool, {})
        row[reason] = row.get(reason, 0) + 1
    return counted


def _waits_for_its_own_part(unit: Sequence[JsonlCandidate], state: Mapping[str, Any], *, now: float) -> bool:
    """A store with an older archive that tonight's nightly archive had no room for."""
    if not unit[0].store:
        return False
    candidate = unit[0]
    entry = state["files"][candidate.path.as_posix()]
    if 0 <= now - entry.get("archived_at", 0) < STORE_REST_SECONDS:
        return False
    return (entry.get("mtime"), entry.get("size")) != (
        candidate.mtime,
        candidate.size,
    ) or not backup_sources.archive_holds(entry, state.get("drive_archives") or {}, state.get("drive_listing") or {})


def _split_backlog(
    candidates: list[JsonlCandidate],
    state: Mapping[str, Any],
    *,
    now: float,
    room: int | None,
    old_files_first: bool = False,
) -> tuple[list[JsonlCandidate], list[list[JsonlCandidate]]]:
    """Separate tonight's files from the old, never-archived files of sources added to the table.

    A file of an added source with no state entry can wait. Tonight's run still takes, up to
    ``room`` bytes, each tool's newest finished file, so every source has one in an archive from the
    first run, and the files written in the last two days. A backlog part has no ``room``: all of them
    wait, and so do the changed stores that did not fit into the nightly archive. Those come first, the
    one with the oldest archive before the others, then T3's provider folders, then the rest; newest first.
    ``old_files_first`` puts the stores last: a night's first part is for the old files.
    """
    state_files = state.get("files") or {}
    tonight: list[JsonlCandidate] = []
    fresh: list[list[JsonlCandidate]] = []
    newest: dict[str, list[JsonlCandidate]] = {}
    known: list[list[JsonlCandidate]] = []
    waiting: list[list[JsonlCandidate]] = []
    for unit in sorted(_backup_units(candidates), key=_unit_mtime, reverse=True):
        if not unit[0].added or any(candidate.path.as_posix() in state_files for candidate in unit):
            tonight.extend(unit)
            if room is None and unit[0].added and _waits_for_its_own_part(unit, state, now=now):
                known.append(unit)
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
    # A store with rules can take all of a night's time, so it never goes before files that only need their turn.
    waiting.sort(
        key=lambda unit: (
            unit[0].rules is not None,
            not unit[0].tool.startswith(backup_sources.T3_PROVIDER),
            -_unit_mtime(unit),
        )
    )
    known.sort(key=lambda unit: state_files[unit[0].path.as_posix()].get("archived_at", 0))
    return tonight, [*waiting, *known] if old_files_first else [*known, *waiting]


def _postpone_large_stores(
    changed: list[JsonlCandidate], room: int
) -> tuple[list[JsonlCandidate], list[list[JsonlCandidate]]]:
    """Changed stores beyond ``room`` bytes go up after the nightly archive, so none can cost it the night."""
    tonight = [candidate for candidate in changed if not candidate.store]
    postponed = []
    for candidate in sorted((item for item in changed if item.store), key=lambda item: item.size):
        if candidate.size <= room:
            tonight.append(candidate)
            room -= candidate.size
        else:
            postponed.append([candidate])
    return tonight, postponed


def _files_in_use(
    candidates: Sequence[JsonlCandidate], state: Mapping[str, Any], *, now: float, active_skip_seconds: int
) -> dict[str, float]:
    """{path: when a run first passed it over} for the files their tools are writing right now."""
    before = state.get("in_use") or {}
    return {
        candidate.path.as_posix(): before.get(candidate.path.as_posix(), now)
        for unit in _backup_units(candidates)
        if not unit[0].store and now - _unit_mtime(unit) < active_skip_seconds
        for candidate in unit
    }


def _backlog_part(
    waiting: list[list[JsonlCandidate]],
    part_bytes: int,
    *,
    disk_room: int,
    busy_since: float,
    left_out: dict[str, str],
    not_again: Set[str] = frozenset(),
) -> list[JsonlCandidate]:
    """The next units that fit one part; a unit larger than a part goes alone.

    A unit that cannot go now (in use, no disk space, already left out tonight) is passed over, with its
    reason in ``left_out``, before the part is filled: it must not hold up the ones behind it. A file in
    ``not_again`` was passed over on an earlier night and is taken although it is in use.
    """
    part: list[JsonlCandidate] = []
    room = part_bytes
    archive = tarfile.RECORDSIZE + 2 * tarfile.BLOCKSIZE  # end blocks and final record padding
    largest_copy = 0
    for unit in waiting:
        if any(candidate.path.as_posix() in left_out for candidate in unit):
            continue
        size = _unit_bytes(unit)
        # Tar header, PAX headers (path, digest, live store), and block padding per member.
        packed = archive + size + sum(4096 + len(os.fsencode(_archive_name(c))) for c in unit)
        scratch = max(largest_copy, *(2 * c.size if c.store else c.size for c in unit))
        # Allow 1% for expansion of already compressed data plus filesystem block rounding.
        staging = packed + packed // 100 + scratch + 16 * 1024
        # A selective copy can clone a large input and bounds its output against actual free space.
        if unit[0].rules is not None and not part:
            staging = archive + 16 * 1024
        reason = None
        if (
            not unit[0].store
            and _unit_mtime(unit) > busy_since
            and not_again.isdisjoint(candidate.path.as_posix() for candidate in unit)
        ):
            reason = IN_USE
        elif not part and staging > disk_room:
            reason = session_stores.NO_ROOM
        if reason:
            left_out.update({candidate.path.as_posix(): reason for candidate in unit})
            continue
        if part and (size > room or staging > disk_room):
            break
        part.extend(unit)
        room -= size
        archive, largest_copy = packed, scratch
    return part


def _backlog_disk_room(staging_dir: Path) -> int:
    """Bytes a part may take: what stays free is the database backup's own reserve."""
    from .backup_heavy_gate import _host
    from .disk_space import measure_disk_space

    space = measure_disk_space(staging_dir)
    reserve = BACKLOG_DISK_RESERVE_BYTES.get(_host(), BACKLOG_DEFAULT_DISK_RESERVE_BYTES)
    return min(space.free_now_bytes - BACKLOG_RAW_FLOOR_BYTES, space.available_bytes - reserve)


class _ReserveWriter:
    """Recheck raw free bytes before allocating each block of snapshot or gzip output."""

    def __init__(self, handle: Any, staging_dir: Path) -> None:
        self.handle = handle
        self.staging_dir = staging_dir
        self.remaining = 0

    def write(self, data: bytes) -> int:
        if len(data) > self.remaining:
            from .disk_space import measure_disk_space

            # A raw probe needs no macOS capacity subprocess. Check at most 256 KiB ahead.
            space = measure_disk_space(self.staging_dir, include_available=False)
            room = space.free_now_bytes - BACKLOG_RAW_FLOOR_BYTES - 16 * 1024
            if len(data) > room:
                raise BacklogRoomError("not enough free disk space for the next part")
            self.remaining = min(256 * 1024, room)
        self.remaining -= len(data)
        return self.handle.write(data)


def _select_backup_candidates(
    candidates: list[JsonlCandidate],
    *,
    state: dict[str, Any],
    now: float,
    active_skip_seconds: int,
    surviving_archives: dict[str, str | None] | None = None,
    not_again: Set[str] = frozenset(),
) -> tuple[list[JsonlCandidate], list[JsonlCandidate], int, int]:
    """(to archive, passed over because they are in use, already covered, gone).

    A file in ``not_again`` was passed over by the last run and is taken in use: the archive holds what was
    written until then, and the file goes again once it has grown.
    """
    grouped: dict[tuple[int, str], list[JsonlCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(_backup_unit_key(candidate), []).append(candidate)

    changed: list[JsonlCandidate] = []
    active: list[JsonlCandidate] = []
    covered = 0
    vanished = 0
    state_files = state.get("files", {})
    receipts = state.get("drive_archives") or {}
    for backup_unit in grouped.values():
        # A store is archived from a private copy, so its tool may have it open.
        in_use = any(now - candidate.mtime < active_skip_seconds for candidate in backup_unit)
        if (
            in_use
            and not backup_unit[0].store
            and not_again.isdisjoint(candidate.path.as_posix() for candidate in backup_unit)
        ):
            active.extend(backup_unit)
            continue
        if all(
            _state_matches(state_files.get(candidate.path.as_posix()), candidate, surviving_archives, receipts)
            for candidate in backup_unit
        ):
            # Reuse the digest check just made, including on the first night with pre-identity state.
            if surviving_archives is not None:
                for candidate in backup_unit:
                    state_files[candidate.path.as_posix()]["identity"] = list(candidate.identity)
            covered += len(backup_unit)
            continue
        for candidate in backup_unit:
            entry = state_files.get(candidate.path.as_posix())
            if surviving_archives and _state_matches(entry, candidate):
                # Same time and size but other bytes, or an archive that is gone.
                if not _state_matches(entry, candidate, surviving_archives, receipts):
                    entry["mtime"] = None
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


def _without_resting(candidates: list[JsonlCandidate], state: Mapping[str, Any], *, now: float) -> list[JsonlCandidate]:
    """The candidates less the weekly stores whose week is not over, unless a run by hand asks for them."""
    if os.environ.get(WEEKLY_NOW_ENV, "").strip().lower() in {"1", "true", "yes", "on"}:
        return candidates
    files = state.get("files") or {}
    return [
        candidate
        for candidate in candidates
        if not (candidate.weekly and backup_sources.is_resting(files.get(candidate.path.as_posix()), state, now=now))
    ]


def _stores_dated_ahead(candidates: list[JsonlCandidate], state: Mapping[str, Any], *, now: float) -> list[str]:
    """Tools with a store whose last upload has a date still to come. It is due now, and the check says why."""
    files = state.get("files") or {}
    return sorted(
        {
            candidate.tool
            for candidate in candidates
            if candidate.store and backup_sources.is_dated_ahead(files.get(candidate.path.as_posix()), state, now=now)
        }
    )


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
    before_trash: Callable[[set[str]], set[str]],
) -> list[tuple[str, str]]:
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
    approved = before_trash({item["id"] for _, item in dated if item["id"] not in keep_ids})
    trashed: list[tuple[str, str]] = []
    for _, item in dated:
        if item["id"] not in approved:
            continue
        service.files().update(
            fileId=item["id"],
            body={"trashed": True},
            supportsAllDrives=True,
        ).execute()
        trashed.append((item["id"], item["name"]))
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
    mkdir_runtime_directory(staging_dir)
    uploaded: list[dict[str, Any]] = []
    folder_ids_by_root_index: dict[int, str] = {}
    for candidate in candidates:
        with tempfile.TemporaryDirectory(prefix=".forever-", dir=staging_dir) as tmp_dir:
            suffix = backup_sources.session_suffix(candidate.path) or ".bin"
            temp_path = Path(tmp_dir) / f"payload{suffix}"
            if candidate.store:
                try:
                    with _clean_copy(candidate, staging_dir) as copy:
                        os.replace(copy.path, temp_path)
                except (session_stores.LeftOut, FileNotFoundError):
                    continue  # Its archive is already on Drive.
            else:
                shutil.copyfile(candidate.path, temp_path)
                with temp_path.open("rb") as copy:
                    if _hides_store(candidate, copy):
                        continue  # The next run leaves it out by name.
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


class _HashingWriter:
    """Identify the exact gzip bytes for the queue without another pass over the archive."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        written = self.handle.write(data)
        self.digest.update(data[:written])
        return written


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


def _hides_store(candidate: JsonlCandidate, copy: Any) -> bool:
    """Look again at the bytes that would go up: the file may have changed, or been unreadable, when it was found."""
    copy.seek(0)
    found = candidate.own_files and copy.read(16).startswith(backup_sources.SQLITE_HEADS)
    copy.seek(0)
    return found


def _add_plain_member(
    tar: tarfile.TarFile, candidate: JsonlCandidate, snapshot: Any, *, reserve: Path | None = None
) -> tuple[tarfile.TarInfo, str]:
    """Snapshot one source on disk and describe it; the caller adds it to the archive."""
    # Open before fstat so unlink/rotation cannot invalidate the metadata.
    # Snapshot one member on disk before writing its tar header: an ENOENT
    # even partway through a read must leave no partial member in the gzip.
    # Hash exactly the snapshot bytes, at O(buffer) memory. Following links
    # and dereferencing hardlinks keeps every source a regular member.
    with candidate.path.open("rb") as handle:
        info = tar.gettarinfo(fileobj=handle, arcname=_archive_name(candidate))
        reader = _HashingReader(handle)
        tarfile.copyfileobj(reader, _ReserveWriter(snapshot, reserve) if reserve else snapshot, info.size)
    if _hides_store(candidate, snapshot):
        raise session_stores.LeftOut(session_stores.HIDDEN_STORE)
    info.pax_headers = {DIGEST_HEADER: reader.hexdigest()}
    return info, reader.hexdigest()


def _add_store_member(
    tar: tarfile.TarFile, candidate: JsonlCandidate, copy: session_stores.CleanCopy
) -> tuple[int, str]:
    """Add a store's clean copy; its header says what the live store was, for a later run."""
    digest = _sha256_file(copy.path)
    with copy.path.open("rb") as handle:
        info = tar.gettarinfo(fileobj=handle, arcname=_archive_name(candidate))
        info.mtime = copy.mtime
        info.pax_headers = {
            DIGEST_HEADER: digest,
            LIVE_STORE_HEADER: json.dumps(
                {
                    "mtime": copy.mtime,
                    "size": copy.size,
                    "sha256": copy.live_sha256,
                    "login_tables": copy.login_tables,
                    "login_values": copy.login_values,
                    "not_copied": copy.not_copied,
                    "new_names": copy.new_names,
                }
            ),
        }
        tar.addfile(info, handle)
    return info.size, digest


def _clean_copy(candidate: JsonlCandidate, folder: Path) -> AbstractContextManager[session_stores.CleanCopy]:
    """A store with rules can be larger than what is free, so its copy asks for room the way an archive does."""
    room = None if candidate.rules is None else lambda: _backlog_disk_room(folder)
    return session_stores.clean_copy(candidate.path, folder, rules=candidate.rules, room=room)


def create_jsonl_bundle_with_digests(
    candidates: list[JsonlCandidate],
    staging_dir: Path,
    *,
    date_stamp: str,
    left_out: dict[str, str] | None = None,
    copies: dict[str, session_stores.CleanCopy] | None = None,
    queue_nightly: bool = False,
    backlog: bool = False,
) -> tuple[Path | None, dict[str, str], dict[str, int]]:
    """Bundle completed source snapshots; return no archive when every source vanished.

    With ``left_out``, a source that cannot be read or copied is recorded there with its reason and the
    others go on; without it, the error is raised. A full or read-only disk of our own always is.
    ``copies`` receives what each store was when it was copied.
    """
    if not candidates:
        raise ValueError("create_jsonl_bundle requires at least one candidate")
    staging_dir = Path(staging_dir).expanduser()
    mkdir_runtime_directory(staging_dir)
    archive_path = staging_dir / f"claude-jsonl-{date_stamp}.tar.gz"
    if not queue_nightly and not backlog and archive_path in _pending_nights(staging_dir, {}):
        raise FileExistsError(f"local bundle would replace a pending upload: {archive_path.name}")
    with tempfile.NamedTemporaryFile(
        prefix=f".{archive_path.name}.", suffix=".tmp", dir=staging_dir, delete=False
    ) as tmp:
        temp_path = Path(tmp.name)
    digests: dict[str, str] = {}
    sizes: dict[str, int] = {}
    stream: _ReserveWriter | _HashingWriter | None = None
    try:
        with ExitStack() as output:
            if backlog or queue_nightly:
                handle = output.enter_context(temp_path.open("wb"))
                stream = _ReserveWriter(handle, staging_dir) if backlog else _HashingWriter(handle)
                tar = output.enter_context(tarfile.open(temp_path, "w:gz", fileobj=stream))
            else:
                tar = output.enter_context(tarfile.open(temp_path, "w:gz"))
            tar.dereference = True
            for candidate in candidates:
                key = candidate.path.as_posix()
                with ExitStack() as opened:
                    try:
                        if candidate.store:
                            copy = opened.enter_context(_clean_copy(candidate, staging_dir))
                        else:
                            snapshot = opened.enter_context(tempfile.TemporaryFile(dir=staging_dir))
                            info, digest = _add_plain_member(
                                tar, candidate, snapshot, reserve=staging_dir if backlog else None
                            )
                    except backup_daily.BackupTimeoutError:
                        raise
                    except (OSError, session_stores.LeftOut) as exc:
                        if getattr(exc, "errno", None) == errno.ENOENT or isinstance(exc, FileNotFoundError):
                            continue
                        if left_out is None or getattr(exc, "errno", None) in session_stores.OWN_DISK_ERRORS:
                            raise
                        # tarfile reports a file that shrank while it was read without an error number.
                        shrank = isinstance(exc, OSError) and exc.errno is None
                        left_out[key] = (
                            str(exc)
                            if isinstance(exc, session_stores.LeftOut)
                            else session_stores.CHANGING
                            if shrank
                            else session_stores.UNREADABLE
                        )
                        continue
                    if isinstance(stream, _ReserveWriter):
                        stream.remaining = 0  # The copy just consumed space.
                    if candidate.store:
                        sizes[key], digests[key] = _add_store_member(tar, candidate, copy)
                        if copies is not None:
                            copies[key] = copy
                    else:
                        tar.addfile(info, snapshot)
                        sizes[key], digests[key] = info.size, digest
        if not digests:
            return None, digests, sizes
        if isinstance(stream, _HashingWriter):
            # Publish the intent first. An interruption after the rename must leave a retry,
            # even on a first run with no state file or on a date with an older receipt.
            marker = _pending_marker(archive_path, stream.digest.hexdigest())
            marker.touch(mode=0o600, exist_ok=False)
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


_LEFTOVER = "a leftover store copy could not be removed"


def _cleanup_locked(staging_dir: Path, older_than_days: int = 7) -> bool:
    """The same lock must cover both this sweep and all subsequent copies."""
    ready = True
    cutoff = time.time() - older_than_days * 86400
    for path in staging_dir.iterdir():
        if path.name.startswith(session_stores.CHAT_PREFIX):
            if not session_stores.remove_copy(path):
                ready = False
            continue
        if path.name.startswith((session_stores.COPY_PREFIX, session_stores.COVERAGE_PREFIX)):
            session_stores.remove_copy(path, older_than=time.time() - 86400)
            continue
        if _partial_bundle_date(path.name) is None:
            continue
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_mtime >= cutoff:
                continue
            if not os.path.samestat(info, path.lstat()):
                continue
            path.unlink()
        except FileNotFoundError:
            continue
        print(f"JSONL old temp removed: name={path.name} bytes={info.st_size}", file=sys.stderr)
    return ready


def _cleanup_stale_staging_temps(staging_dir: Path, *, older_than_days: int = 7) -> None:
    """Remove only this job's old bundle temps while holding its lock, if free."""
    staging_dir = Path(staging_dir).expanduser()
    if older_than_days < 1:
        raise ValueError("older_than_days must be positive")
    with (staging_dir / ".jsonl-backup.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            for path in staging_dir.glob(".store-*"):
                print(f"Left in staging, backup lock held: {path.name!r}", file=sys.stderr)
            return
        _cleanup_locked(staging_dir, older_than_days)


def _sha256_stream(handle: Any) -> str:
    return hashlib.file_digest(handle, "sha256").hexdigest()


def _compare_member_to_source(extracted: Any, source_path: Path, *, bundle_digest: str | None = None) -> str:
    """Compare archived bytes with the live source, or their bundle-time digest if it vanished."""
    try:
        source = source_path.open("rb")
    except FileNotFoundError:
        if bundle_digest is None:
            raise
        return "vanished" if _sha256_stream(extracted) == bundle_digest else "diverged"
    except PermissionError:
        return "diverged"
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
    sealed: bool = False,
    rewritten: list[str] | None = None,
) -> dict[str, Any]:
    """Verify a bundle; production callers should supply expected_candidates for content proof.

    A store's member, and every member of a ``sealed`` archive from an earlier run, is compared with its
    digest from bundling: the live file is a different one. With ``rewritten``, a source that was
    rewritten after it was bundled is named there instead of failing the whole archive, provided the
    archive still holds exactly the bytes that were bundled.
    """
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
                    bundle_digest = (expected_digests or {}).get(candidate.path.as_posix())
                    if sealed or candidate.store:
                        comparison = "exact" if _sha256_stream(extracted) == bundle_digest else "diverged"
                    else:
                        comparison = _compare_member_to_source(extracted, candidate.path, bundle_digest=bundle_digest)
                        if comparison == "diverged" and rewritten is not None:
                            if _sha256_stream(archive.extractfile(member)) == bundle_digest:
                                rewritten.append(candidate.path.as_posix())
                                comparison = "rewritten"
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
    archived_at: float | None = None,
    logins: Mapping[str, Mapping[str, Any]] | None = None,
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
            entry["sha256"] = digest if digest else _source_sha256(candidate)
            if candidate.identity:
                entry["identity"] = list(candidate.identity)
            if archived_at is not None:
                entry["archived_at"] = archived_at
            entry.update((logins or {}).get(candidate.path.as_posix(), {}))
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
    if "weekly_copies" in state:
        updated["weekly_copies"] = state["weekly_copies"]
    listing = dict(state.get("drive_listing") or {})
    if archive_id:
        listing[archive_id] = archive_md5
    if listing:
        updated["drive_listing"] = listing
        # Before there was anything to list, the first confirmed upload says what Drive holds.
        updated["drive_listed_at"] = state.get("drive_listed_at") or archived_at
        updated["drive_listing_failed"] = state.get("drive_listing_failed", False)
    done = {candidate.path.as_posix() for candidate in candidates}
    updated["in_use"] = {path: since for path, since in (state.get("in_use") or {}).items() if path not in done}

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
    _append_json_log(backlog_log_path(log_path), result)


@dataclass
class _Bundle:
    """What one archive holds: made by this run, or read back from an archive an earlier run could not send."""

    path: Path | None = None
    sources: list[JsonlCandidate] = field(default_factory=list)
    digests: dict[str, str] = field(default_factory=dict)  # of the members
    sizes: dict[str, int] = field(default_factory=dict)
    live_digests: dict[str, str] = field(default_factory=dict)  # of the sources, where these are other bytes
    logins: dict[str, dict[str, Any]] = field(default_factory=dict)  # what the copies of the stores do not have

    def add_live(
        self,
        path: str,
        *,
        sha256: str,
        login_tables: Sequence[str],
        login_values: int,
        not_copied: Mapping[str, int],
        new_names: Sequence[str],
    ) -> None:
        self.live_digests[path] = sha256
        removed = {
            "login_tables": list(login_tables),
            "login_values": login_values,
            "not_copied": dict(not_copied),
            "new_names": list(new_names),
        }
        self.logins[path] = {name: value for name, value in removed.items() if value}

    def count(self, what: str) -> int:
        found = [removed[what] for removed in self.logins.values() if what in removed]
        return sum(len(value) if isinstance(value, list) else value for value in found)


def _new_bundle(
    changed: list[JsonlCandidate],
    staging_dir: Path,
    *,
    date_stamp: str,
    left_out: dict[str, str],
    queue_nightly: bool,
    backlog: bool,
) -> _Bundle:
    copies: dict[str, session_stores.CleanCopy] = {}
    path, digests, sizes = create_jsonl_bundle_with_digests(
        changed,
        staging_dir,
        date_stamp=date_stamp,
        left_out=left_out,
        copies=copies,
        queue_nightly=queue_nightly,
        backlog=backlog,
    )
    bundle = _Bundle(path, digests=digests, sizes=sizes)
    for candidate in changed:
        key = candidate.path.as_posix()
        if copy := copies.get(key):
            # The state remembers the store as it was copied: a later write makes it a changed file again.
            candidate = replace(candidate, mtime=copy.mtime, size=copy.size)
            bundle.add_live(
                key,
                sha256=copy.live_sha256,
                login_tables=copy.login_tables,
                login_values=copy.login_values,
                not_copied=copy.not_copied,
                new_names=copy.new_names,
            )
        if key in digests:
            bundle.sources.append(candidate)
    return bundle


def _read_bundle(path: Path, roots: Sequence[Path | BackupSourceRoot]) -> _Bundle:
    """An archive says itself which files it holds: a member's folder is the row, its header the live store.

    The digests are the ones from bundling. Only an archive of an older version has none; its bytes as they
    are now have to do.
    """
    bundle = _Bundle(path)
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            folder, _, relative = member.name.partition("/")
            index = int(folder.removeprefix("source-"))
            given = roots[index]
            root = given if isinstance(given, BackupSourceRoot) else BackupSourceRoot(Path(given))
            root = replace(root, path=root.path.expanduser())
            live = json.loads(member.pax_headers.get(LIVE_STORE_HEADER, "null"))
            source = JsonlCandidate(
                path=root.path / relative,
                root=root.path,
                root_index=index,
                mtime=live["mtime"] if live else member.mtime,
                size=live["size"] if live else member.size,
                tool=root.label(root.path / relative),
                added=root.added,
                store=live is not None,
                rules=root.rules,
                weekly=root.weekly,
                own_files=root.own_files,
            )
            key = source.path.as_posix()
            bundle.sources.append(source)
            digest = member.pax_headers.get(DIGEST_HEADER)
            bundle.digests[key] = digest or _sha256_stream(archive.extractfile(member))
            bundle.sizes[key] = member.size
            if live:
                bundle.add_live(
                    key,
                    **{name: live[name] for name in ("sha256", "login_tables", "login_values")},
                    # An archive from before there were rules has neither.
                    not_copied=live.get("not_copied", {}),
                    new_names=live.get("new_names", ()),
                )
    return bundle


def _proven_sources(
    bundle: _Bundle, state: Mapping[str, Any], incomplete: Mapping[str, str], *, resumed: bool
) -> list[JsonlCandidate]:
    """The sources this archive may vouch for.

    A raw store whose log could not be read, or that was rewritten meanwhile, is only half a copy, so its
    whole unit stays unproven. A ``resumed`` archive, from an earlier run, never replaces a newer record.
    """
    # SQLite rebuilds a -shm itself, so that file alone never spoils a copy.
    half = {backup_sources.sqlite_main(path) for path in incomplete if not path.endswith("-shm")}
    packed_at = bundle.path.stat().st_mtime if resumed and bundle.path else None
    proven = []
    for source in bundle.sources:
        path = source.path.as_posix()
        recorded = (state.get("files") or {}).get(path) or {}
        # Rotation can preserve or even roll back a source mtime. A newer archive wins too.
        superseded = packed_at is not None and (
            (recorded.get("archived_at") or 0) > packed_at or (recorded.get("mtime") or 0) > source.mtime
        )
        if backup_sources.sqlite_main(path) not in half and not superseded:
            proven.append(source)
    return proven


def _is_proven(path: Path, state: Mapping[str, Any]) -> bool:
    receipt = (state.get("drive_archives") or {}).get(path.name)
    return isinstance(receipt, dict) and receipt.get("verified") is True


def _pending_marker(path: Path, digest: str) -> Path:
    return path.with_name(f".{path.name}.{digest}.pending")


def _is_pending_marker(marker: Path) -> bool:
    try:
        info = marker.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1


def _forget_pending(path: Path, digest: str) -> None:
    marker = _pending_marker(path, digest)
    if _is_pending_marker(marker):
        marker.unlink(missing_ok=True)


def _night_markers(staging_dir: Path) -> Iterator[tuple[Path, str]]:
    for marker in staging_dir.glob(".claude-jsonl-*.tar.gz.*.pending"):
        match = re.fullmatch(r"\.(claude-jsonl-\d{4}-\d{2}-\d{2}\.tar\.gz)\.([a-f0-9]{64})\.pending", marker.name)
        if not match or not _is_pending_marker(marker):
            continue
        name, digest = match.groups()
        yield staging_dir / name, digest


def _clear_orphan_markers(staging_dir: Path, date_stamp: str) -> None:
    """Under the staging lock, discard markers left by interrupted publishes, even on a quiet night."""
    markers: dict[Path, list[str]] = {}
    for path, digest in _night_markers(staging_dir):
        markers.setdefault(path, []).append(digest)
    for path, digests in markers.items():
        try:
            info = path.lstat()
        except FileNotFoundError:
            if path.name != f"claude-jsonl-{date_stamp}.tar.gz":
                continue
            current = None
        else:
            if not stat.S_ISREG(info.st_mode):
                continue
            try:
                current = _sha256_file(path)
            except backup_daily.BackupTimeoutError:
                raise
            except OSError as exc:
                print(f"Keeping pending markers for {path.name}: {exc}", file=sys.stderr)
                continue
        for digest in digests:
            if digest != current:
                _forget_pending(path, digest)


def _pending_nights(staging_dir: Path, state: Mapping[str, Any]) -> Iterator[Path]:
    # Never infer upload permission from a dated filename alone (shared folders, local-only runs).
    for path, digest in _night_markers(staging_dir):
        if path.is_symlink() or not path.is_file():
            continue
        if _is_proven(path, state) and state["drive_archives"][path.name].get("sha256") == digest:
            continue
        yield path


def unsent_parts(staging_dir: Path, state: Mapping[str, Any]) -> list[Path]:
    """Finished archives Drive has not confirmed, smallest first. They are kept until it has."""
    staging_dir = Path(staging_dir)
    parts = set(_pending_nights(staging_dir, state))
    parts.update(
        path
        for path in staging_dir.glob(f"{BACKLOG_PREFIX}*.tar.gz")
        if not path.is_symlink() and path.is_file() and not _is_proven(path, state)
    )
    return sorted(parts, key=lambda path: (path.stat().st_size, path.name))


def failed_parts(staging_dir: Path) -> list[Path]:
    """Archives that failed their own check. Nothing removes them; a person has to look."""
    return sorted(Path(staging_dir).glob(f"claude-jsonl-*.tar.gz{FAILED_SUFFIX}"))


def _keep_unproven_archive(
    staging_dir: Path, date_stamp: str, state: Mapping[str, Any], listing: Mapping[str, str | None], *, now: float
) -> None:
    """A second run on one date reuses the archive's name, so the first archive is moved aside and sent again.

    It is replaced only when tonight's ``listing`` has that same archive: an earlier night's proof says
    nothing about an archive that is gone from Drive since, and a failed listing is empty.
    """
    path = staging_dir / f"claude-jsonl-{date_stamp}.tar.gz"
    if not path.is_file():
        return
    digest = _sha256_file(path)
    if not _is_proven(path, state) or listing.get(state["drive_archives"][path.name].get("archive_id")) != _md5_file(
        path
    ):
        saved = staging_dir / f"{BACKLOG_PREFIX}{dt.datetime.fromtimestamp(now):%Y-%m-%d-%H%M%S%f}-0.tar.gz"
        if os.path.lexists(saved):
            raise FileExistsError(saved)
        os.replace(path, saved)
    _forget_pending(path, digest)


def _serialized_by_staging_dir(function):
    """Serialize discovery through state persistence for one staging directory."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        staging_dir = Path(kwargs.get("staging_dir", DEFAULT_STAGING_DIR)).expanduser()
        mkdir_runtime_directory(staging_dir)
        lock_path = staging_dir / ".jsonl-backup.lock"
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if not _cleanup_locked(staging_dir):
                kwargs["_stores_blocked"] = True
            return function(*args, **kwargs)

    return wrapper


@_serialized_by_staging_dir
def run_backup(
    *,
    run_id: str | None = None,
    unreadable_roots: set[str] | None = None,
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
    old_files_first: bool = False,
    resume: Path | None = None,
    left_out: dict[str, str] | None = None,
    _stores_blocked: bool = False,
) -> dict[str, Any]:
    """Back up tonight's changed files or, with ``backlog``, one part of the old files still waiting.

    ``resume`` sends a finished part an earlier run could not send, instead of making one. ``left_out``
    is shared by the runs of one night: every file or store that could not go, with the reason. A
    backlog part passes over what is already in it.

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
    if run_id is not None:
        retention_receipt["run_id"] = run_id
    roots = source_roots or default_source_roots()
    state_path = Path(state_path).expanduser()
    state = _load_state(state_path)
    part_bytes = _backlog_part_bytes() if backlog_part_bytes is None else backlog_part_bytes
    staging_dir = Path(staging_dir).expanduser()
    left_out = {} if left_out is None else left_out
    if not backlog:
        _clear_orphan_markers(staging_dir, date_stamp)
    already_left_out = set(left_out)
    skipped = backup_sources.Skipped()
    found = _discover_jsonl_candidates(roots, skipped)
    discovered = _without_resting(found, state, now=now)
    # Random staging names do not identify the store. Stop private copies for this night only.
    if _stores_blocked:
        left_out.update({c.path.as_posix(): _LEFTOVER for c in discovered if c.store})
    eligible = [c for c in discovered if left_out.get(c.path.as_posix()) != _LEFTOVER]
    if unreadable_roots is not None:
        unreadable_roots.update(skipped.unreadable_roots)
    if skipped.unreadable_roots:
        retention_receipt["unreadable_roots"] = sorted(skipped.unreadable_roots)
    candidates, waiting = _split_backlog(
        eligible, state, now=now, room=None if backlog else part_bytes, old_files_first=old_files_first
    )
    bundle = _Bundle()
    if resume is not None:
        if resume.is_symlink() or resume not in unsent_parts(staging_dir, state):
            raise ValueError("archive is no longer pending")
        if not resume.name.startswith(BACKLOG_PREFIX) and not _is_pending_marker(
            _pending_marker(resume, _sha256_file(resume))
        ):
            raise ValueError("pending nightly archive has changed")
        bundle = _read_bundle(resume, roots)
        # Whether or not it can be sent now, its files must not go into another part tonight.
        for source in bundle.sources:
            left_out.setdefault(source.path.as_posix(), PARKED)
        already_left_out.update(left_out)
        candidates = bundle.sources
    elif backlog:
        candidates = _backlog_part(
            waiting,
            part_bytes,
            disk_room=_backlog_disk_room(staging_dir),
            busy_since=now - active_skip_seconds,
            left_out=left_out,
            # Tonight's nightly run has just written down what it passed over; that does not count yet.
            not_again={p for p, since in (state.get("in_use") or {}).items() if now - since >= STORE_REST_SECONDS},
        )

    def files_left_out() -> dict[str, dict[str, int]]:
        new = {path: reason for path, reason in left_out.items() if path not in already_left_out}
        return _count_by_tool(new, discovered)

    retention_receipt.update(
        {
            session_coverage.DUE_FIELD: session_coverage.SCHEMA_VERSION,
            "backlog_remaining_file_count": sum(map(len, waiting)),
            "backlog_remaining_bytes": sum(map(_unit_bytes, waiting)),
            "left_out": files_left_out(),
            "left_out_by_name": dict(skipped.login_names),
            "left_out_by_folder": dict(skipped.folder_names),
            "links_outside_home": dict(skipped.links_outside),
            "links_and_databases": dict(skipped.links_and_stores),
            "stores_dated_ahead": _stores_dated_ahead(found, state, now=now),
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
    listed = False  # An empty folder is an answer; a failed listing is none.
    drive_objects: dict[str, list[dict[str, Any]]] = {}
    if backlog:
        surviving_archives = state.get("drive_listing") or {}  # The nightly run just asked.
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
        if (
            state.get("drive_archives")
            or any(_pending_nights(staging_dir, state))
            or any(isinstance(e, dict) and e.get("archive_id") for e in (state.get("files") or {}).values())
        ):
            try:
                credentials = backup_daily.get_drive_credentials()
                service = backup_daily.build_drive_service()
                surviving_archives = _list_surviving_archives(service, folder_parts, drive_objects)
                state["drive_listing"] = dict(surviving_archives)
                state["drive_listed_at"] = now
                state["drive_listing_failed"] = False
                listed = True
            except Exception as exc:
                surviving_archives = {}
                # The check may still count by the last listing that worked, and says so. Nothing else may.
                state["drive_listing_failed"] = retention_receipt["drive_listing_failed"] = True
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
        candidates if resume is None else [],
        state=selection_state,
        now=now,
        active_skip_seconds=active_skip_seconds,
        surviving_archives=surviving_archives,
        not_again=(state.get("in_use") or {}).keys(),
    )
    if upload and not backlog:
        # What Drive holds tonight decides what the coverage check may count, also if nothing is sent. What
        # is in use stays written down until an archive has it.
        in_use = _files_in_use(discovered, state, now=now, active_skip_seconds=active_skip_seconds)
        if in_use or state.get("in_use") or "drive_listing_failed" in state:
            state["in_use"] = in_use
            _atomic_write_json(state_path, state)

    # A byte-stable pending iCloud copy is deliberately neither covered nor
    # eligible for a replacement bundle. Its existing upload gets another run
    # to resolve; only a missing or changed copy is selected again.
    pending_candidates = [candidate for candidate in changed if candidate.path.as_posix() in pending_icloud_sources]
    if pending_candidates:
        changed = [candidate for candidate in changed if candidate.path.as_posix() not in pending_icloud_sources]
    if not backlog:
        changed, postponed = _postpone_large_stores(changed, part_bytes)
        waiting = [*postponed, *waiting]
        retention_receipt["backlog_remaining_file_count"] = sum(map(len, waiting))
        retention_receipt["backlog_remaining_bytes"] = sum(map(_unit_bytes, waiting))

    if changed:
        if upload:
            _keep_unproven_archive(staging_dir, date_stamp, state, surviving_archives if listed else {}, now=now)
        bundle = _new_bundle(
            changed,
            staging_dir,
            date_stamp=date_stamp,
            left_out=left_out,
            queue_nightly=upload and not backlog,
            backlog=backlog,
        )
        retention_receipt["left_out"] = files_left_out()
        vanished += len(changed) - len(bundle.sources) - sum(c.path.as_posix() in left_out for c in changed)
    changed, archive_path = bundle.sources, bundle.path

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
        if backlog and waiting and session_stores.NO_ROOM in left_out.values():
            _append_json_log(backlog_log_path(log_path), {"attempted_at": attempted_at, **retention_receipt})
            raise BacklogRoomError("not enough free disk space for the next part")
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
        "login_tables_left_out": bundle.count("login_tables"),
        "login_values_left_out": bundle.count("login_values"),
        "skipped_active_count": len(active),
        "already_covered_files": covered,
        "vanished_source_count": vanished,
        "source_file_count": len(candidates),
        "forever_uploaded_file_count": 0,
        "forever_files": [],
        **retention_receipt,
    }

    if backlog:
        result["resumed"] = resume is not None
        result["larger_than_one_part"] = _unit_bytes(changed) > part_bytes
    rewritten: list[str] = []
    result.update(
        verify_jsonl_bundle(
            archive_path,
            expected_candidates=changed,
            expected_digests=bundle.digests,
            expected_sizes=bundle.sizes,
            sealed=resume is not None,
            rewritten=rewritten,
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
        receipt = _drive_archive_receipt(archive_path, uploaded, now=time.time())
        receipt["contains_app_chats"] = any(
            source.rules is not None or source.tool == "t3 attachments" for source in bundle.sources
        )
        state.setdefault("drive_archives", {})[archive_path.name] = receipt
        if receipt["verified"] is not True:
            # Drive holds other bytes than were sent. No file counts as backed up, so the next run sends
            # them again, and the local archive stays.
            _atomic_write_json(state_path, state)
            error = "Drive's checksum of the uploaded archive is wrong"
            result.update({"status": "failed", "uploaded": False, "verified": False, "error": error, "message": error})
            _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
            return result
        # Drive permits duplicate filenames. Keep each verified weekly member by object ID.
        for source in bundle.sources:
            if source.weekly:
                state.setdefault("weekly_copies", {})[file_id] = {
                    "md5": receipt["archive_md5"],
                    "bytes": bundle.sizes[source.path.as_posix()],
                }
        left_out.update({path: session_stores.CHANGING for path in rewritten})
        result["left_out"] = files_left_out()
        proven = _proven_sources(bundle, state, {} if resume is not None else left_out, resumed=resume is not None)
        if backlog:
            sent = {source.path.as_posix() for source in proven}
            waiting = [unit for unit in waiting if not sent.issuperset(c.path.as_posix() for c in unit)]
            result["backlog_remaining_file_count"] = sum(map(len, waiting))
            result["backlog_remaining_bytes"] = sum(map(_unit_bytes, waiting))
        # Only a nightly run can finish the iCloud seed; a backlog part leaves an unfinished one unfinished.
        icloud_seed_incomplete = bool(
            (icloud_bootstrap_pending and (active or left_out or any(unit[0].store for unit in waiting)))
            or (backlog and state.get("icloud_verified") is not True)
        )
        # The same incident was two individually reasonable deletions composed together:
        # successful upload removed local staging, then Drive retention removed the remote
        # bundle. Persist the exact Drive object and archived-source digests before either
        # deletion path runs so the next selection cannot silently trust the dead copy.
        _atomic_write_json(
            state_path,
            _update_state_for_uploaded(
                state,
                proven,
                archive_path.name,
                archive_id=file_id,
                archive_md5=uploaded.get("md5Checksum"),
                digests={**bundle.digests, **bundle.live_digests},
                archived_at=now if resume is None else resume.stat().st_mtime,
                logins=bundle.logins,
                # An active source was deliberately omitted from this bootstrap.
                # Leave the global marker unset so the next run seeds that source.
                icloud_dir=icloud_dir,
                icloud_copy=result.get("icloud_copy"),
                clear_icloud_verification=icloud_seed_incomplete,
            ),
        )
        if not archive_path.name.startswith(BACKLOG_PREFIX):
            _forget_pending(archive_path, receipt["sha256"])
        try:
            # Do not move this ahead of the provenance write or loosen `_state_matches` to
            # mtime/size. That exact shape left 22 successful nights with no surviving bundle.
            retained_state = _load_state(state_path)
            authorized = retained_state.get("drive_archives", {})
            if retention_enabled:
                retained_state["drive_archives"] = {}
                retained_state["local_retention_revoke_pending"] = True
                _atomic_write_json(state_path, retained_state)

            def revoke_coverage(ids: set[str]) -> set[str]:
                # With chat sources, only a verified ordinary archive can be pruned. Missing receipts,
                # including same-name replacements and interrupted uploads, cannot authorize removal.
                if any(isinstance(root, BackupSourceRoot) and (root.rules or root.own_files) for root in roots):
                    ids &= {
                        item["archive_id"]
                        for item in authorized.values()
                        if item.get("contains_app_chats") is False
                        and item.get("verified") is True
                        and item.get("archive_md5")
                        and retained_state.get("drive_listing", {}).get(item.get("archive_id")) == item["archive_md5"]
                    }
                # Legacy files prove coverage by listing and checksum alone. A trash
                # request can succeed even if its reply never reaches this process.
                listing = retained_state.get("drive_listing", {})
                if not ids.isdisjoint(listing):
                    for archive_id in ids:
                        listing.pop(archive_id, None)
                    _atomic_write_json(state_path, retained_state)
                return ids

            trashed = (
                _prune_drive_backups_to_trash(
                    service,
                    folder_parts=folder_parts,
                    retention_policy=JSONL_RETENTION,
                    before_trash=revoke_coverage,
                )
                if retention_enabled
                else []
            )
            if retention_enabled:
                # Drive allows multiple uploads with the same name. The receipt may belong
                # to a survivor even when another upload of that night was trashed.
                trashed_ids = {archive_id for archive_id, _ in trashed}
                retained_state["drive_archives"] = {
                    name: receipt
                    for name, receipt in authorized.items()
                    if receipt.get("archive_id") not in trashed_ids
                }
                for trashed_id in trashed_ids:
                    retained_state.get("drive_listing", {}).pop(trashed_id, None)
                retained_state["local_retention_revoke_pending"] = False
                _atomic_write_json(state_path, retained_state)
            result["retention_deleted"] = [name for _, name in trashed]
            if _forever_enabled():
                forever_files = _upload_forever_files(
                    [c for c in changed if not (c.store and _stores_blocked)],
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
        if backlog:
            os.replace(archive_path, archive_path.with_name(archive_path.name + FAILED_SUFFIX))
        _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
        return result

    _record_run(result, log_path=log_path, queue_dir=queue_dir, backlog=backlog)
    return result


def _start_time_limit(seconds: float) -> None:
    """It fires again: the standard library drops errors in places, and the time limit's is an ``OSError``."""
    signal.setitimer(signal.ITIMER_REAL, seconds, 30)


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
        _start_time_limit(timeout_seconds)
    try:
        result = run_backup(**settings)
    except backup_daily.BackupTimeoutError:
        result = {
            "attempted_at": dt.datetime.now(dt.UTC).isoformat(),
            "status": "failed",
            "uploaded": False,
            "verified": False,
            "error": f"timed out after {timeout_seconds}s",
            "exit_code": 124,
            "run_id": settings["run_id"],
            session_coverage.DUE_FIELD: session_coverage.SCHEMA_VERSION,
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
            "run_id": settings["run_id"],
            session_coverage.DUE_FIELD: session_coverage.SCHEMA_VERSION,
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


@dataclass
class _Drain:
    waiting: int  # old files without an archive
    parts: int = 0  # archives sent
    problem: str | None = None  # what stopped it


def _drain_backlog(settings: dict[str, Any], *, waiting: int, seconds: float) -> _Drain:
    """Send old files in bounded parts, after the parts an earlier run could not send.

    Runs only after tonight's own files are safe, and never raises: whatever goes wrong here leaves
    the nightly result alone, and the files stay in line for the next run. A finished archive is never
    removed here. Earlier parts get at most half of the time, so one that cannot be sent never keeps
    the files behind it waiting; ``BACKLOG_MAX_UNSENT_PARTS`` and the disk reserve bound what stays.
    """
    staging_dir, state_path = Path(settings["staging_dir"]).expanduser(), Path(settings["state_path"]).expanduser()
    started = _monotonic()
    longest = 0.0
    drain = _Drain(waiting)

    def left_of(budget: float) -> float:
        return budget - (_monotonic() - started)

    def attempt(budget: float, archive_name: str, **options: Any) -> dict[str, Any] | None:
        """One archive; None after a fault, which is in the log and in ``drain.problem``."""
        try:
            _start_time_limit(max(1.0, left_of(budget)))
            part = run_backup(**settings, backlog=True, **options)
        except BacklogRoomError as exc:
            drain.problem = str(exc)
        except Exception as exc:
            signal.setitimer(signal.ITIMER_REAL, 0)
            timed_out = isinstance(exc, backup_daily.BackupTimeoutError)
            drain.problem = "ran out of time" if timed_out else f"stopped by {type(exc).__name__}"
            archive = staging_dir / archive_name
            row = {"attempted_at": dt.datetime.now(dt.UTC).isoformat(), "status": "failed", "error": str(exc)}
            if archive.is_file():  # Finished but not confirmed: kept, and the next run sends it first.
                row.update({"archive": str(archive), "bytes": archive.stat().st_size, "kept": True})
            _append_terminal_failure(backlog_log_path(settings["log_path"]), row)
        else:
            drain.waiting = part["backlog_remaining_file_count"]
            if part.get("uploaded") is True:
                drain.parts += 1
                return part
            if part["verified"]:
                return part  # Nothing could go: every file of the part was left out or is gone.
            drain.problem = "an archive part failed its check"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return None

    previous_handler = signal.signal(signal.SIGALRM, _raise_backup_timeout)
    try:
        for archive in unsent_parts(staging_dir, _load_state(state_path)):
            if left_of(seconds / 2) < 1:
                drain.problem = "ran out of time"
                break
            attempt(seconds / 2, archive.name, resume=archive)
        date = dt.datetime.now()
        for number in range(1, 2 * BACKLOG_PARTS_PER_RUN + 1):
            if drain.waiting <= 0 or drain.parts >= BACKLOG_PARTS_PER_RUN:
                break
            kept = len(unsent_parts(staging_dir, _load_state(state_path))) + len(failed_parts(staging_dir))
            if kept >= BACKLOG_MAX_UNSENT_PARTS:
                drain.problem = f"{BACKLOG_MAX_UNSENT_PARTS} finished archives are not sent yet"
                break
            if left_of(seconds) < max(BACKLOG_MIN_SECONDS, 1.5 * longest):
                break
            part_started, left_out = _monotonic(), len(settings["left_out"])
            stamp = f"backlog-{date:%Y-%m-%d-%H%M%S%f}-{number}"
            # The first part is for the old files, so several large stores never take every turn.
            part = attempt(seconds, f"claude-jsonl-{stamp}.tar.gz", date_stamp=stamp, old_files_first=number == 1)
            if part is None or (part.get("uploaded") is not True and len(settings["left_out"]) == left_out):
                break
            longest = max(longest, _monotonic() - part_started)
    except Exception as exc:
        drain.problem = f"stopped by {type(exc).__name__}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    return drain


def _write_coverage(settings: dict[str, Any], drain: _Drain, dated_ahead: Sequence[str] = ()) -> None:
    """Measure what is covered and leave it for the health sweep. A failure here never fails the backup.

    ``dated_ahead`` comes from the start of the night: a good upload since then has replaced the wrong date.
    """
    from .job_alerts import report

    try:
        path = session_coverage.coverage_path()
        staging_dir = Path(settings["staging_dir"]).expanduser()
        state: dict[str, Any] = {}
        try:
            state = _load_state(Path(settings["state_path"]).expanduser())
            document = session_coverage.measure(
                state,
                left_out=settings["left_out"],
                unreadable_roots=settings["unreadable_roots"],
                memory_path=path.with_name(session_coverage.MEMORY_FILE),
                scratch=staging_dir,
            )
            document["stores_dated_ahead"] = list(dated_ahead)
        except Exception as exc:
            document = session_coverage.not_measured(exc)
        document["run_id"] = settings["run_id"]
        document["backlog"] = session_coverage.backlog_progress(
            session_coverage.read(path),
            waiting=drain.waiting,
            parts=drain.parts,
            problem=drain.problem,
            unsent=[part.stat().st_mtime for part in unsent_parts(staging_dir, state)],
            failed=len(failed_parts(staging_dir)),
        )
        session_coverage.write(path, document)
        report("session-coverage", None)
    except Exception as exc:
        report("session-coverage", f"Session coverage could not be saved ({type(exc).__name__})")


def main() -> int:
    started = _monotonic()
    timeout_seconds = _configured_backup_timeout_seconds()
    settings = {
        "run_id": uuid.uuid4().hex,
        "unreadable_roots": set(),
        "staging_dir": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_STAGING_DIR", str(DEFAULT_STAGING_DIR))),
        "state_path": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_STATE_PATH", str(DEFAULT_STATE_PATH))),
        "log_path": Path(os.environ.get("BRAINLAYER_JSONL_BACKUP_LOG_PATH", str(DEFAULT_LOG_PATH))),
        "folder_parts": os.environ.get("BRAINLAYER_JSONL_BACKUP_DRIVE_FOLDER", "/".join(DEFAULT_FOLDER_PARTS)).split(
            "/"
        ),
        "icloud_dir": _configured_icloud_dir(),
        "left_out": {},
    }
    with session_coverage.publishing(settings["log_path"], settings["run_id"]):
        return _run_and_measure(settings, started, timeout_seconds)


def _run_and_measure(settings: dict[str, Any], started: float, timeout_seconds: int | None) -> int:
    session_coverage.announce_first_measurement()
    code, result = _run_nightly(settings, timeout_seconds)
    drain = _Drain(result.get("backlog_remaining_file_count", 0))
    if result.get("drive_listing_failed"):
        drain.problem = "Drive could not be listed"
    elif code == 0:
        left = BACKLOG_MAX_SECONDS if 6 <= dt.datetime.now().hour < 20 else BACKLOG_NIGHT_SECONDS
        if timeout_seconds is not None:
            left = min(left, timeout_seconds - (_monotonic() - started) - BACKLOG_END_MARGIN_SECONDS)
        if left > 0:
            drain = _drain_backlog(settings, waiting=drain.waiting, seconds=left)
    if code != 124:  # Out of time: the supervisor is about to stop this process.
        _write_coverage(settings, drain, result.get("stores_dated_ahead", ()))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
