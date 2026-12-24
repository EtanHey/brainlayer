"""Private copies of other tools' SQLite stores: complete, checked, and without their login tables.

A store belongs to a tool that may be writing it right now. BrainLayer never opens such a file with
SQLite when it has a write-ahead log or an unfinished transaction beside it: it copies the files,
checks that none of them moved meanwhile, and opens the copy. The copy is thrown away after use.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from .backup_daily import BackupTimeoutError

# Why a store or file is not in tonight's archive. These words reach the log and the health row.
UNREADABLE = "cannot be read"
DAMAGED = "damaged, or not a database"
CHANGING = "kept changing while it was copied"
NO_ROOM = "no free disk space for a copy"
TOO_LARGE = "too large to look into"
LOGIN = "its login tables could not be removed"

_WAITS = (0.0, 0.1, 0.3, 1.0, 2.0)  # before each attempt, while the tool keeps writing
_CLONE_BYTES = 64 * 1024 * 1024  # from this size a clone is worth starting a process
FREE_FLOOR_BYTES = 2 * 1024**3
_PROGRESS_STEPS = 100_000
COPY_PREFIX = ".store-"  # a private copy's folder in the staging folder
# Errors of our own disk, never the other tool's file: these stop the run.
OWN_DISK_ERRORS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EROFS})


class LeftOut(Exception):
    """This one store or file cannot go into an archive tonight. ``str()`` is one of the reasons above."""


_LOGIN_WORDS = re.compile(
    r"o?auth\d*|auth[nz]|authentications?|authorizations?|credentials?|creds?|logins?|secrets?|cookies?|"
    r"(?:o?auth|access|refresh|session|bearer|id|api)?tokens?|accounts?|passwords?|passwd|passphrases?|apikeys?"
)


def name_words(name: str) -> list[str]:
    """The parts of a name: ``accessToken``, ``access_token`` and ``ACCESS-TOKEN`` have the same two."""
    return [word.lower() for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)]


def login_words(words: list[str]) -> set[int]:
    """Which parts of a name say that it holds logins."""
    found = {place for place, word in enumerate(words) if _LOGIN_WORDS.fullmatch(word)}
    for place, pair in enumerate(zip(words, words[1:])):
        if pair[0] in ("api", "private") and pair[1] in ("key", "keys"):
            found |= {place, place + 1}
    return found


def _parts(store: Path) -> tuple[Path, Path, Path]:
    """What SQLite needs to see the last committed state. It rebuilds a ``-shm`` itself."""
    return store, Path(f"{store}-wal"), Path(f"{store}-journal")


def _identity(store: Path) -> tuple[tuple[int, int, int] | None, ...]:
    found = []
    for part in _parts(store):
        try:
            info = part.stat()
        except FileNotFoundError:
            found.append(None)
        else:
            found.append((info.st_ino, info.st_size, info.st_mtime_ns))
    if found[0] is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(store))
    return tuple(found)


def live_stat(store: Path) -> tuple[float, int]:
    """(newest change, size) of a store with its log: any write moves one of them."""
    main = store.stat()
    try:
        wal = Path(f"{store}-wal").stat()
    except FileNotFoundError:
        return main.st_mtime, main.st_size
    return max(main.st_mtime, wal.st_mtime), main.st_size + wal.st_size


def live_digest(store: Path) -> str:
    """The digest of a store and its log as they are on disk."""
    digest = hashlib.sha256()
    for part in _parts(store)[:2]:
        try:
            with part.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        except FileNotFoundError:
            if part == store:
                raise
    return digest.hexdigest()


def _copy_file(source: Path, target: Path) -> None:
    """A clone takes no space and no time, so a big store has no chance to change halfway."""
    if sys.platform == "darwin" and source.stat().st_size >= _CLONE_BYTES:
        if subprocess.run(["/bin/cp", "-c", str(source), str(target)], capture_output=True).returncode == 0:
            target.chmod(0o600)
            return
    shutil.copyfile(source, target)


def _copy_once(store: Path, target: Path) -> bool:
    """Copy a store with its log and journal; False when any of them changed meanwhile."""
    before = _identity(store)
    for part, copy in zip(_parts(store), _parts(target)):
        copy.unlink(missing_ok=True)
        try:
            _copy_file(part, copy)
        except FileNotFoundError:
            if part == store:
                raise
    return _identity(store) == before


def _copy_settled(store: Path, target: Path) -> tuple[float, int]:
    """Copy a store between two of its tool's writes; returns ``live_stat`` of what was copied."""
    for wait in _WAITS:
        time.sleep(wait)
        copied = live_stat(store)  # Before the copy: a write in between costs one more copy tomorrow, no row.
        # Room for the copy and, beside it, the compact file made from it.
        if shutil.disk_usage(target.parent).free < 2 * copied[1] + FREE_FLOOR_BYTES:
            raise LeftOut(NO_ROOM)
        if _copy_once(store, target):
            return copied
    raise LeftOut(CHANGING)


@contextmanager
def _source_errors() -> Iterator[None]:
    """Turn what one bad file can raise into ``LeftOut``; let everything else stop the run."""
    try:
        yield
    except (BackupTimeoutError, FileNotFoundError, LeftOut):
        raise
    except OSError as exc:
        if exc.errno in OWN_DISK_ERRORS:
            raise
        raise LeftOut(UNREADABLE) from exc
    except sqlite3.Error as exc:
        if "interrupted" in str(exc):  # Only the job's own time limit interrupts a statement.
            raise BackupTimeoutError("time limit reached inside a store") from exc
        if "disk is full" in str(exc):
            raise LeftOut(NO_ROOM) from exc
        raise LeftOut(DAMAGED) from exc


def _connect(copy: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(copy, isolation_level=None)
    # Python handles signals only between its own instructions, so a long statement has to call some.
    connection.set_progress_handler(lambda: 0, _PROGRESS_STEPS)
    connection.execute("PRAGMA trusted_schema=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA ignore_check_constraints=ON")
    return connection


def table_names(connection: sqlite3.Connection) -> list[str]:
    return [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]


def quoted(table: str) -> str:
    """SQLite cannot bind a table name, so it is quoted as an identifier."""
    return '"' + table.replace('"', '""') + '"'


def has_row(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(f"SELECT 1 FROM {quoted(table)} LIMIT 1").fetchone() is not None  # noqa: S608


def _drop_login_tables(connection: sqlite3.Connection) -> int:
    names = [name for name in table_names(connection) if not name.lower().startswith("sqlite_")]
    login = [name for name in names if login_words(name_words(name))]
    try:
        for name in login:
            # A full-text table takes its helper tables with it.
            connection.execute(f"DROP TABLE IF EXISTS {quoted(name)}")
    except sqlite3.Error as exc:
        if "interrupted" in str(exc):
            raise
        raise LeftOut(LOGIN) from exc
    return len(login)


@dataclass(frozen=True)
class CleanCopy:
    path: Path  # one compact file, no log beside it
    mtime: float  # the live store, as it was when it was copied
    size: int
    live_sha256: str
    login_tables: int  # left out of the copy


@contextmanager
def clean_copy(store: Path, scratch: Path) -> Iterator[CleanCopy]:
    """The store as one checked file: the log's rows are in it, the login tables and their bytes are not.

    ``VACUUM INTO`` writes only live rows into a new file, so nothing of a removed table is left in
    free pages. It keeps row ids, the user version and full-text tables.
    """
    with tempfile.TemporaryDirectory(prefix=COPY_PREFIX, dir=scratch) as folder:
        raw, clean = Path(folder) / "raw.db", Path(folder) / "clean.db"
        with _source_errors():
            mtime, size = _copy_settled(store.resolve(), raw)
            digest = live_digest(raw)
            with closing(_connect(raw)) as connection:
                if connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                    raise LeftOut(DAMAGED)
                login_tables = _drop_login_tables(connection)
                connection.execute("VACUUM INTO ?", (str(clean),))
            for part in _parts(raw):
                part.unlink(missing_ok=True)
        yield CleanCopy(clean, mtime, size, digest, login_tables)


@contextmanager
def reading(store: Path, scratch: Path, *, max_copy_bytes: int) -> Iterator[sqlite3.Connection]:
    """Read a store someone else may have open. ``immutable`` keeps SQLite from creating files beside it."""
    with _source_errors():
        if not any(part.exists() and part.stat().st_size for part in _parts(store)[1:]):
            with closing(sqlite3.connect(f"{store.absolute().as_uri()}?immutable=1", uri=True)) as connection:
                yield connection
            return
        if live_stat(store)[1] > max_copy_bytes:
            raise LeftOut(TOO_LARGE)
        with tempfile.TemporaryDirectory(prefix=COPY_PREFIX, dir=scratch) as folder:
            copy = Path(folder) / "store.db"
            _copy_settled(store, copy)
            with closing(_connect(copy)) as connection:
                yield connection
