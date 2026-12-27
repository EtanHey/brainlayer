"""Inspect held fallback copies without replaying them or exposing note text."""

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

import apsw


class UnreadableHold(Exception):
    """Keep the live file too: the hold may be a partially published crash retry."""


def read_hold(path: Path) -> Iterator[tuple[float, dict]]:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        raise UnreadableHold from None
    try:
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UnreadableHold
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not os.path.samestat(info, os.fstat(fd)):
                raise UnreadableHold
            for line in stream:
                event = json.loads(line.decode("utf-8"))
                if not isinstance(event, dict):
                    raise UnreadableHold
                metadata = event.get("metadata")
                if not (
                    event.get("fallback_source_path")
                    or isinstance(metadata, dict)
                    and metadata.get("fallback_source_path")
                ):
                    raise UnreadableHold
                yield info.st_mtime, event
    except (OSError, ValueError, RecursionError):
        raise UnreadableHold from None


@contextmanager
def _snapshot(db: Path):
    with closing(apsw.Connection(str(db.expanduser()), flags=apsw.SQLITE_OPEN_READONLY)) as conn:
        conn.set_busy_timeout(50)
        conn.execute("BEGIN")
        yield conn


def _note_key(event: dict) -> str:
    from .fallback_replay import remapped_fallback_id

    key = event.get("chunk_id")
    metadata = event.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    source = event.get("fallback_source_path") or metadata.get("fallback_source_path")
    if isinstance(key, str) and re.fullmatch("fallback-[0-9a-f]{16}", key):
        project = event.get("project")
        if isinstance(project, str) and isinstance(source, str):
            path = Path(source)
            origin = event.get("origin_repo_path") or metadata.get("origin_repo_path")
            if not path.is_absolute() and isinstance(origin, str):
                path = Path(origin) / path
            try:
                return remapped_fallback_id(path, project, key) or key
            except RecursionError:
                # An unreadable source cannot establish a remap. The hold itself parsed.
                return key
        return key
    # Legacy records without a stable ID can be counted but cannot prove a database match.
    identity = json.dumps([source, event.get("content"), event.get("project")], sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()


def _stored_ids(conn: apsw.Connection, keys: list[str]) -> set[str]:
    aliases = conn.execute("SELECT 1 FROM sqlite_schema WHERE name='chunk_id_alias'").fetchone()
    stored = set()
    for start in range(0, len(keys), 500):
        batch = keys[start : start + 500]
        marks = ",".join("?" for _ in batch)
        stored.update(row[0] for row in conn.execute(f"SELECT id FROM chunks WHERE id IN ({marks})", batch))
        if aliases:
            sql = f"""SELECT old_chunk_id FROM chunk_id_alias JOIN chunks ON id = canonical_chunk_id
                      WHERE old_chunk_id IN ({marks})"""
            stored.update(row[0] for row in conn.execute(sql, batch))
    return stored


def held_queue_issue(queue: Path, db: Path, now: datetime, *, snapshot=_snapshot) -> tuple[str, str] | None:
    """Keep just the oldest timestamp for each distinct note, never its text."""
    try:
        paths = [p for p in queue.expanduser().iterdir() if p.name.endswith(".jsonl.held")]
    except FileNotFoundError:
        return None
    except OSError:
        return "held_queue", "Held note count unknown. Check queue folder permissions."
    damaged = 0
    pending: dict[str, float] = {}
    for path in paths:
        try:
            # Admit a file only after the entire stream has parsed.
            notes = {_note_key(event): stamp for stamp, event in read_hold(path)}
        except (UnreadableHold, RecursionError):
            damaged += 1
            continue
        for key, stamp in notes.items():
            pending[key] = min(stamp, pending.get(key, stamp))

    uncertain = False
    if pending:
        try:
            with snapshot(db) as conn:
                stored = _stored_ids(conn, [key for key in pending if key.startswith("fallback-")])
            for key in stored:
                pending.pop(key, None)
        except (apsw.Error, OSError, RuntimeError, UnicodeError):
            uncertain = True
    if not pending and not damaged:
        return None
    overdue = False
    parts = []
    if pending:
        oldest = datetime.fromtimestamp(min(pending.values()), UTC)
        overdue = not uncertain and (now - oldest).total_seconds() > 86400
        noun = "note" if len(pending) == 1 else "notes"
        qualifier = " (storage unverified)" if uncertain else ""
        parts.append(f"{len(pending)} held {noun} since {oldest.isoformat(timespec='seconds')}{qualifier}.")
        parts.append("Check scopes.yaml and restore missing sources.")
    if damaged:
        parts.append(f"{damaged} unreadable *.jsonl.held excluded.")
        parts.append("Inspect, then move out of the queue by hand.")
    return ("held_queue_overdue" if overdue else "held_queue"), " ".join(parts)
