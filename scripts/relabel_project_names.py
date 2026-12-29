#!/usr/bin/env python3
"""Repair old worktree project labels. Preview by default. Use a separate undo file per store."""

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import shlex
import sqlite3
import stat
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainlayer.note_project import encode_folder, encoded_project, repository_project, session_folder
from brainlayer.paths import resolve_db_path
from brainlayer.watcher import default_watch_roots
from brainlayer.watcher_bridge import workspace_folder

HEAD_BYTES = 65536
TURN_SECONDS = 0.09
TURN_ROWS = 1000
BARE = re.compile(r"t3-[0-9a-f]{8}(?:-[0-9a-f]{16})?")
ENCODED = re.compile(r"^(?:-(?:Users|home)-.+?-|(?:Users|home)-.+?-(?:Gits-|-t3-worktrees-))")
Change = tuple[str, str, str]


def read_head(home, path):
    """Anchor every component, including the provider root, against symlink swaps."""
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(home, flags | os.O_DIRECTORY)
    try:
        parts = path.relative_to(home).parts
        for part in parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=fd), "rb") as stream:
            if stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return stream.read(HEAD_BYTES)
        return b""
    finally:
        os.close(fd)


def session_answer(source, home, roots):
    if not source:
        return None, "missing source"
    path = Path(source)
    if ".." in path.parts or path.suffix != ".jsonl":
        return None, "outside session roots"
    root = next((r for r in roots if path.is_relative_to(r)), None)
    if root is None:
        return None, "outside session roots"
    try:
        head = read_head(home, path)
    except (OSError, ValueError):
        return None, "unavailable file"
    folder = path.relative_to(root).parts[0] if root.name == "projects" else None
    for line in head.splitlines():
        try:
            entry = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(entry, dict):
            continue
        if folder:
            cwd = session_folder(folder, entry.get("cwd"))
            if cwd:
                return repository_project(cwd), "unresolved folder"
        elif workspace := workspace_folder(entry):
            # The watcher's basename fallback is not evidence for a repair.
            return repository_project(workspace[0]), "unresolved folder"
    return None, "no launch folder"


def classify(old, home_prefix):
    if old and BARE.fullmatch(old):
        return "bare"
    if old and (ENCODED.match(old) or old.startswith(("/", "~/", home_prefix))):
        return "path"
    return "other"


def plan(db, since, limit):
    """Page without pinning the WAL while opening files. Resolve conflicts before limiting writes."""
    home = Path.home()
    roots = [root.resolved_path for root in default_watch_roots(home)]
    home_prefix = encode_folder(str(home)) + "-"
    sessions = {}
    fallbacks = {}
    answers = defaultdict(set)
    candidates: list[Change] = []
    counts = Counter()
    end = db.execute("SELECT max(rowid) FROM chunks").fetchone()[0]
    last = None
    while end is not None and last != end:
        page = db.execute(
            """SELECT rowid,id,project,source_file FROM chunks
               WHERE rowid BETWEEN ? AND ? AND (? IS NULL OR created_at >= ?)
               ORDER BY rowid LIMIT 4096""",
            (last + 1 if last is not None else -(2**63), end, since, since),
        ).fetchall()
        if not page:
            break
        last = page[-1][0]
        for _, key, old, source in page:
            kind = classify(old, home_prefix)
            if source not in sessions:
                sessions[source] = session_answer(source, home, roots)
            new, reason = sessions[source]
            if kind == "other":
                counts["other: different session name" if new and new != old else "other: unchanged"] += 1
                continue
            if kind == "path" and not new:
                if old not in fallbacks:
                    fallbacks[old] = repository_project(old) if old.startswith(("/", "~/")) else encoded_project(old)
                new = fallbacks[old]
                reason = "no safe decoding"
            if not new or BARE.fullmatch(new) or "/" in new or not new.isprintable():
                counts[f"{kind}: left ({reason})"] += 1
                continue
            # A shared historical label can represent several repositories.
            # Never transfer a resolved session's answer to an unresolved bare row.
            answers[old].add(new)
            candidates.append((key, old, new))
    changes = []
    for key, old, new in candidates:
        if len(answers[old]) > 1:
            outcome = "left (conflict)"
        elif old == new:
            outcome = "left (already correct)"
        elif limit is not None and len(changes) >= limit:
            outcome = "left (limit)"
        else:
            changes.append((key, old, new))
            outcome = "to change"
        counts[f"{classify(old, home_prefix)}: {outcome}"] += 1
    counts["other: different session name"] += 0
    for label, total in sorted(counts.items()):
        print(label, total)
    for name, total in sorted(Counter(row[2] for row in changes).items()):
        print("new project", json.dumps(name), total)
    return changes


def previous_records(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("Use a private, regular 0600 rollback file.")
    with path.open("rb") as previous:
        for line in previous:
            row = json.loads(line)
            if not isinstance(row, list) or len(row) != 3 or not all(isinstance(v, str) for v in row):
                raise ValueError("Invalid rollback record.")
            yield line, row


def artifact(path, changes=None):
    """Publish complete JSONL generations atomically so interrupted appends cannot tear a line."""
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if changes is None:
            undo = [(key, new, old) for _, (key, old, new) in previous_records(path)]
            undo.reverse()
            return undo
        out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with out:
                os.fchmod(out.fileno(), 0o600)
                if path.exists() or path.is_symlink():
                    for line, _ in previous_records(path):
                        out.write(line if line.endswith(b"\n") else line + b"\n")
                for row in changes:
                    out.write((json.dumps(row) + "\n").encode())
                out.flush()
                os.fsync(out.fileno())
            os.replace(out.name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(out.name)
            raise
        os.fsync(directory)
    finally:
        os.close(directory)


def check_history(db, allow):
    if (
        not allow
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='chunks_bitemporal_update' COLLATE NOCASE"
        ).fetchone()
    ):
        raise ValueError("This store records history on every update. Pass --allow-history to accept that cost.")


class BusyLimitExceeded(Exception):
    pass


def write(db, changes: list[Change], allow=False, busy_limit_seconds=120):
    db.execute("PRAGMA wal_autocheckpoint=0")
    offset = updated = turns = 0
    longest = 0
    last_commit = monotonic()
    timeout_ms = None
    while offset < len(changes):
        try:
            # Bound SQLite's own lock wait as well as the pause between attempts.
            remaining = busy_limit_seconds - (monotonic() - last_commit)
            wait_ms = int(max(0, min(0.1, remaining)) * 1000)
            if wait_ms != timeout_ms:
                db.execute(f"PRAGMA busy_timeout={wait_ms}")
                timeout_ms = wait_ms
            db.execute("BEGIN IMMEDIATE")
            start = monotonic()
            check_history(db, allow)
            changed = 0
            for index in range(offset, min(offset + TURN_ROWS, len(changes))):
                key, old, new = changes[index]
                changed += db.execute("UPDATE chunks SET project=? WHERE id=? AND project=?", (new, key, old)).rowcount
                if monotonic() - start >= TURN_SECONDS:
                    break
            db.commit()
        except sqlite3.OperationalError as exc:
            db.rollback()
            if exc.sqlite_errorcode & 255 != sqlite3.SQLITE_BUSY:
                raise
            remaining = busy_limit_seconds - (monotonic() - last_commit)
            if remaining > 0:
                sleep(min(0.05, remaining))
            if monotonic() - last_commit >= busy_limit_seconds:
                raise BusyLimitExceeded(
                    f"Store busy for {busy_limit_seconds:g}s without progress. "
                    f"Rows updated {updated}, skipped {offset - updated}."
                ) from exc
            continue
        except BaseException:
            db.rollback()
            raise
        last_commit = monotonic()
        longest = max(longest, last_commit - start)
        offset = index + 1
        updated += changed
        turns += 1
        if turns % 8 == 0:
            db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        if offset < len(changes):
            sleep(0.01)
    print(f"updated {updated}, skipped {offset - updated}, turns {turns}, longest {longest * 1000:.2f} ms")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=resolve_db_path())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    parser.add_argument("--rollback-artifact", type=Path)
    parser.add_argument("--allow-history", action="store_true")
    parser.add_argument(
        "--busy-limit-seconds",
        type=float,
        default=120,
        help="Maximum seconds without a commit when busy (default %(default)s).",
    )
    parser.add_argument("--limit-rows", type=int, help="Cap planned updates after checking all matching groups.")
    parser.add_argument(
        "--since", type=date.fromisoformat, metavar="YYYY-MM-DD", help="Include chunks created on or after this date."
    )
    args = parser.parse_args(argv)
    writing = args.apply or args.rollback
    if not math.isfinite(args.busy_limit_seconds) or args.busy_limit_seconds <= 0:
        parser.error("Use a finite positive --busy-limit-seconds.")
    if writing and not args.rollback_artifact:
        parser.error("Writes require --rollback-artifact FILE.")
    if args.limit_rows is not None and args.limit_rows < 1:
        parser.error("Use a positive row limit.")
    if args.rollback and (args.since or args.limit_rows):
        parser.error("Rollback replays the complete artifact.")
    try:
        if writing:
            protected = [Path(str(args.db.resolve()) + suffix) for suffix in ("", "-wal", "-shm", "-journal")]
            target = args.rollback_artifact
            if any(
                target.resolve() == p.resolve() or (target.exists() and p.exists() and target.samefile(p))
                for p in protected
            ):
                raise ValueError("Keep the rollback artifact separate from the database and its sidecars.")
        uri = args.db.absolute().as_uri() + ("?mode=rw" if writing else "?mode=ro")
        with contextlib.closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=0.1)) as db:
            check_history(db, args.allow_history)
            if args.rollback:
                changes = artifact(args.rollback_artifact)
            else:
                changes = plan(db, args.since.isoformat() if args.since else None, args.limit_rows)
                if args.apply:
                    artifact(args.rollback_artifact, changes)
            if writing:
                write(db, changes, args.allow_history, args.busy_limit_seconds)
        return 0
    except BusyLimitExceeded as exc:
        retry = shlex.join([sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
        print(f"{exc}\nRetry: {retry}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("Stopped. Committed changes are covered by the rollback file.", file=sys.stderr)
        return 130
    except (OSError, sqlite3.Error, ValueError, RecursionError) as exc:
        print(str(exc) if type(exc) is ValueError else f"Repair failed ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
