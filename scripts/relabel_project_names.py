#!/usr/bin/env python3
"""Repair old worktree project labels. Preview by default. Use a separate undo file per store."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import sqlite3
import stat
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from time import monotonic, sleep, time_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainlayer.note_project import encode_folder, encoded_project, repository_project, session_folder
from brainlayer.paths import resolve_db_path
from brainlayer.watcher import default_watch_roots
from brainlayer.watcher_bridge import workspace_folder

HEAD_BYTES = 65536
# Reserve time for syncing the journal and committing before yielding to other writers.
TURN_SECONDS = 0.002
TURN_ROWS = 256
BARE = re.compile(r"t3-[0-9a-f]{8}(?:-[0-9a-f]{16})?")
ENCODED = re.compile(r"^(?:-(?:Users|home)-.+?-|(?:Users|home)-.+?-(?:Gits-|-t3-worktrees-))")
Change = tuple[str, str, str]
Record = Change | tuple[str, str, str, str]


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


def path_answer(old, home):
    if old.startswith(("/", "~/")):
        return repository_project(old), "no safe decoding"
    name = encoded_project(old)
    # A T3 marker proves where the repository name ends, but '-' in the
    # encoded name can stand for any punctuation. The Gits form uses the
    # same configured names without the unlisted T3 spelling fallback.
    marker = re.search(r"--t3-worktrees-(.+)-t3-[0-9a-f]{8}(?:-[0-9a-f]{16})?$", old)
    if marker and "-" in marker[1] and not marker[1].startswith("Gits-"):
        known = encoded_project(encode_folder(str(home / "Gits")) + "-" + marker[1])
        if not known or known != name:
            return None, "ambiguous spelling"
    return name, "no safe decoding"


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
                    fallbacks[old] = path_answer(old, home)
                new, reason = fallbacks[old]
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


def journal_records(stream):
    """Yield validated rows and raw lines. Only an interrupted final write has no row."""
    for line in stream:
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n") or not line.startswith(b"["):
                raise ValueError("Invalid rollback record.") from None
            yield None, line
            return
        if not isinstance(row, list) or len(row) not in (3, 4) or not all(isinstance(v, str) for v in row):
            raise ValueError("Invalid rollback record.")
        if len(row) == 4:
            if re.fullmatch("[0-9a-f]{64}", row[3]):
                raise ValueError("This file uses an older whole-row check. Use the version that wrote it.")
            if not re.fullmatch("v2:[0-9a-f]{64}", row[3]):
                raise ValueError("Invalid rollback record.")
        yield row, line


def forget_undo(path, confirmed):
    try:
        with contextlib.ExitStack() as stack:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, directory)
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(path.name, flags, dir_fd=directory)
            stack.callback(os.close, fd)
            stream = stack.enter_context(os.fdopen(fd, "rb", closefd=False))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("The rollback file is in use.", file=sys.stderr)
                return 1
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600
            ):
                raise ValueError
            count = 0
            incomplete = False
            for row, _ in journal_records(stream):
                if row is None:
                    incomplete = True
                else:
                    count += 1
            if not count:
                raise ValueError
            eligible = info.st_mtime_ns + 7 * 86400 * 10**9
            ready = time_ns() >= eligible
            if not confirmed or not ready:
                changed = datetime.fromtimestamp(info.st_mtime_ns // 10**9, timezone.utc).date()
                print(f"{count} records, {info.st_size} bytes, last changed {changed} UTC.")
                if incomplete:
                    print("The final record is incomplete.")
                if not ready:
                    day = datetime.fromtimestamp(eligible // 10**9, timezone.utc).date()
                    print(f"Keep until {day} UTC (seven full days).")
                    return 1
                return 0
            current = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
            if (
                not os.path.samestat(info, current)
                or current.st_uid != info.st_uid
                or current.st_mode != info.st_mode
                or current.st_nlink != 1
                or current.st_mtime_ns != info.st_mtime_ns
            ):
                raise ValueError
            os.unlink(path.name, dir_fd=directory)
            try:
                os.fsync(directory)
            except OSError:
                print(f"Removed {count} records but could not sync the folder.", file=sys.stderr)
                return 1
            print(f"Removed the rollback file with {count} records.")
            return 0
    except (OSError, ValueError, RecursionError, OverflowError):
        print("Cannot verify a private, unchanged rollback file with complete records.", file=sys.stderr)
        return 1


@contextlib.contextmanager
def open_journal(path, *, apply):
    """Validate once, before any SQLite write, and serialize users of this file."""
    flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    if apply:
        flags |= os.O_CREAT
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        fd = stream.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("Use a private, regular 0600 rollback file.")
        undo = []
        for row, line in journal_records(stream):
            if row is None:
                # No commit can precede a complete, synced line. Leave
                # every earlier line intact, even after a partial write.
                os.ftruncate(fd, info.st_size - len(line))
                os.fsync(fd)
                print("Dropped an incomplete final rollback record.", file=sys.stderr)
                break
            if not apply:
                key, old, new, *proof = row
                undo.append((key, new, old, *proof))
            elif not line.endswith(b"\n"):
                # A complete legacy record need not have a final newline.
                if os.write(fd, b"\n") != 1:
                    raise OSError("Short write to rollback file")
                os.fsync(fd)
        if apply:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        else:
            if any(len(row) == 3 for row in undo):
                print(
                    "Legacy rollback records match id and project only. They cannot detect reused ids.", file=sys.stderr
                )
            undo.reverse()
        yield (path, fd), undo


def append_batch(db, journal, records):
    """Put only this batch on disk before making its SQLite changes visible."""
    path, fd = journal
    data = "".join(json.dumps(row) + "\n" for row in records).encode()
    info = os.fstat(fd)
    try:
        if os.write(fd, data) != len(data):
            raise OSError("Short write to rollback file")
        os.fsync(fd)
        if not os.path.samestat(info, path.lstat()):
            raise ValueError("Rollback file was replaced before commit.")
        db.commit()
    except BaseException:
        if db.in_transaction:
            # Preserve the original error if cleanup also failed.
            with contextlib.suppress(OSError):
                os.ftruncate(fd, info.st_size)
                os.fsync(fd)
        raise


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


def identity_query(db):
    # Older stores may lack conversation_id. Adding a nullable column
    # later must leave their existing proofs valid.
    columns = {row[1] for row in db.execute("PRAGMA table_info(chunks)")}
    conversation = "conversation_id" if "conversation_id" in columns else "NULL"
    return f"SELECT id, content, source_file, {conversation}, created_at, project FROM chunks WHERE id=?"


def row_version(row):
    """Hash the typed identity fields and label without copying note text into the journal."""
    return "v2:" + hashlib.sha256(repr(row).encode()).hexdigest()


def write(db, changes: list[Record], allow=False, busy_limit_seconds=120, *, journal=None):
    db.execute("PRAGMA wal_autocheckpoint=0")
    identity = identity_query(db)
    offset = updated = turns = changed_since_run = 0
    update = "UPDATE chunks SET project=? WHERE id=? AND project=?"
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
            changed = conflicts = 0
            records = []
            for index in range(offset, min(offset + TURN_ROWS, len(changes))):
                key, old, new, *proof = changes[index]
                if journal is None:
                    row = db.execute(identity, (key,)).fetchone()
                    if row is not None and row[-1] == new:
                        # Already restored, including a repeated record after a crash.
                        pass
                    elif row is None or row[-1] != old or (proof and row_version(row) != proof[0]):
                        conflicts += 1
                    else:
                        changed += db.execute(update, (new, key, old)).rowcount
                elif db.execute(update, (new, key, old)).rowcount:
                    # Read after UPDATE to include any trigger effects.
                    row = db.execute(identity, (key,)).fetchone()
                    if row is None or row[-1] != new:
                        raise ValueError("Updated row changed before recording its rollback.")
                    records.append((key, old, new, row_version(row)))
                    changed += 1
                if monotonic() - start >= TURN_SECONDS:
                    break
            if records:
                append_batch(db, journal, records)
            else:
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
                    f"Rows updated {updated}, skipped {offset - updated - changed_since_run}, "
                    f"{changed_since_run} changed since the run."
                ) from exc
            continue
        except BaseException:
            db.rollback()
            raise
        last_commit = monotonic()
        longest = max(longest, last_commit - start)
        offset = index + 1
        updated += changed
        changed_since_run += conflicts
        turns += 1
        if turns % 8 == 0:
            db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        if offset < len(changes):
            sleep(0.01)
    skipped = offset - updated - changed_since_run
    print(f"updated {updated}, skipped {skipped}, turns {turns}, longest {longest * 1000:.2f} ms")
    if changed_since_run:
        print(f"Warning: {changed_since_run} changed since the run and could not be restored.", file=sys.stderr)
        return 4
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev="--forget-undo" not in argv)
    parser.add_argument("--db", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--rollback", action="store_true")
    mode.add_argument(
        "--forget-undo", action="store_true", help="Preview removal of a rollback file after seven full days."
    )
    parser.add_argument("--yes", action="store_true", help="Confirm removal with --forget-undo.")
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
    if "--forget-undo" in argv:
        # Argument errors can echo private paths and values.
        def refuse(_message):
            parser.exit(2, "Use --forget-undo with --rollback-artifact FILE and optionally --yes.\n")

        parser.error = refuse
    args = parser.parse_args(argv)
    if args.forget_undo:
        if (
            "--forget-undo" not in argv
            or not args.rollback_artifact
            or args.db is not None
            or args.limit_rows is not None
            or args.allow_history
            or args.since
        ):
            parser.error("Invalid removal arguments.")
        return forget_undo(args.rollback_artifact, args.yes)
    if args.yes:
        parser.error("--yes requires --forget-undo.")
    if args.db is None:
        args.db = resolve_db_path()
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
            if not args.rollback:
                changes = plan(db, args.since.isoformat() if args.since else None, args.limit_rows)
            if writing:
                with open_journal(args.rollback_artifact, apply=args.apply) as (journal, undo):
                    return write(
                        db,
                        undo if args.rollback else changes,
                        args.allow_history,
                        args.busy_limit_seconds,
                        journal=journal if args.apply else None,
                    )
        return 0
    except BusyLimitExceeded as exc:
        retry = shlex.join([sys.executable, str(Path(__file__).resolve()), *argv])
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
