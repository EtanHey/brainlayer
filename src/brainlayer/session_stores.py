"""Private copies of other tools' SQLite stores: complete, checked, and without their logins.

A store belongs to a tool that may be writing it right now. BrainLayer never opens such a file with
SQLite. It copies the files, including any write-ahead log or unfinished transaction,
checks that none of them moved meanwhile, and opens the copy. The copy is thrown away after use.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import sqlite3
import stat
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
LOGIN = "its logins could not be removed"

_WAITS = (0.0, 0.1, 0.3, 1.0, 2.0)  # before each attempt, while the tool keeps writing
_CLONE_BYTES = 64 * 1024 * 1024  # from this size a clone is worth starting a process
FREE_FLOOR_BYTES = 2 * 1024**3
_PROGRESS_STEPS = 100_000
COPY_PREFIX = ".store-"
COVERAGE_PREFIX = ".coverage-"
_OWNER = ".brainlayer-copy-v1"
# Errors of our own disk, never the other tool's file: these stop the run.
OWN_DISK_ERRORS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EROFS})


class LeftOut(Exception):
    """This one store or file cannot go into an archive tonight. ``str()`` is one of the reasons above."""


def _owner(path: Path, info: os.stat_result) -> bytes:
    return f"{path.name} {info.st_dev} {info.st_ino}\n".encode()


def remove_copy(path: Path, *, older_than: float | None = None) -> None:
    """Only remove a complete, recognized scratch layout. Never walk into a child directory."""
    try:
        fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            folder = os.fstat(fd)
            if older_than is not None and folder.st_mtime >= older_than:
                raise ValueError("recent copy")
            names = set(os.listdir(fd))
            databases = ("raw.db", "clean.db") if path.name.startswith(COPY_PREFIX) else ("store.db",)
            allowed = {_OWNER} | {db + suffix for db in databases for suffix in ("", "-wal", "-shm", "-journal")}
            if _OWNER not in names:
                raise ValueError("no ownership marker")
            for name in names:
                entry = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if name not in allowed or not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
                    raise ValueError(f"unexpected entry {name!r}")
            with os.fdopen(os.open(_OWNER, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as marker:
                if marker.read(512) != _owner(path, folder):
                    raise ValueError("ownership marker does not match")
            for name in names - {_OWNER}:
                os.unlink(name, dir_fd=fd)
            os.unlink(_OWNER, dir_fd=fd)
            if os.path.samestat(folder, path.lstat()):
                path.rmdir()
        finally:
            os.close(fd)
    except BackupTimeoutError:
        raise
    except (OSError, ValueError) as exc:
        print(f"JSONL scratch kept: {path.name} ({exc})", file=sys.stderr)


@contextmanager
def _copy_folder(scratch: Path, prefix: str) -> Iterator[Path]:
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))
    try:
        with (folder / _OWNER).open("xb") as marker:
            marker.write(_owner(folder, folder.lstat()))
        yield folder
    finally:
        remove_copy(folder)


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


# Names of one login value. Not ``tokens`` or ``token_count``: those are usage counts.
_CREDENTIALS = frozenset(
    "accesstoken refreshtoken idtoken authtoken bearertoken sessiontoken apikey password clientsecret cookie".split()
)
_KEY_COLUMNS = frozenset({"key", "k", "name", "setting"})
_VALUE_COLUMNS = frozenset({"value", "val", "v", "data"})
_SHORT_KEY = 128


def names_credential(name: str) -> bool:
    """``access_token``, ``userPassword`` and ``openai-api-key``: the last words are a login value's name."""
    words = name_words(name)
    return any("".join(words[-count:]) in _CREDENTIALS for count in (1, 2))


def key_names_credential(key: str) -> bool:
    """The same for the key of a settings row, part by part: ``cursorAuth/accessToken``."""
    if len(key) > _SHORT_KEY or any(character.isspace() for character in key):
        return False  # A title or a sentence, not a setting's name.
    return any(names_credential(part) for part in re.split(r"[/.:]", key))


def _parts(store: Path) -> tuple[Path, Path, Path]:
    """What SQLite needs to see the last committed state. It rebuilds a ``-shm`` itself."""
    return store, Path(f"{store}-wal"), Path(f"{store}-journal")


def _identity(store: Path) -> tuple[tuple[int, int, int, int] | None, ...]:
    found = []
    for part in _parts(store):
        try:
            info = part.stat()
        except FileNotFoundError:
            found.append(None)
        else:
            found.append((info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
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


def _copy_once(store: Path, target: Path, *, max_copy_bytes: int | None = None) -> bool:
    """Copy a store with its log and journal; False when any of them changed meanwhile."""
    before = _identity(store)
    if max_copy_bytes is not None and sum(part[1] for part in before if part) > max_copy_bytes:
        raise LeftOut(TOO_LARGE)
    for part, copy in zip(_parts(store), _parts(target)):
        copy.unlink(missing_ok=True)
        try:
            _copy_file(part, copy)
        except FileNotFoundError:
            if part == store:
                raise
    return _identity(store) == before


def _copy_settled(store: Path, target: Path, *, max_copy_bytes: int | None = None) -> tuple[float, int]:
    """Copy a store between two of its tool's writes; returns ``live_stat`` of what was copied."""
    for wait in _WAITS:
        time.sleep(wait)
        copied = live_stat(store)  # Before the copy: a write in between costs one more copy tomorrow, no row.
        # Room for the copy and, beside it, the compact file made from it.
        if shutil.disk_usage(target.parent).free < 2 * copied[1] + FREE_FLOOR_BYTES:
            raise LeftOut(NO_ROOM)
        if _copy_once(store, target, max_copy_bytes=max_copy_bytes):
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
    connection.execute("PRAGMA foreign_keys=OFF")
    return connection


def table_names(connection: sqlite3.Connection) -> list[str]:
    return [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]


def quoted(table: str) -> str:
    """SQLite cannot bind a table name, so it is quoted as an identifier."""
    return '"' + table.replace('"', '""') + '"'


def has_row(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(f"SELECT 1 FROM {quoted(table)} LIMIT 1").fetchone() is not None  # noqa: S608


_CONTENT_TABLE = re.compile(r"""\bcontent\s*=\s*(?:"([^"]+)"|'([^']+)'|\[([^]]+)\]|([\w$]+))""", re.IGNORECASE)


def _virtual_tables(connection: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    """{name: (its definition, the table whose text it indexes)}."""
    found = {}
    for name, sql in connection.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND rootpage=0"):
        content = _CONTENT_TABLE.search(sql)
        found[name] = sql, next(filter(None, content.groups())).lower() if content else ""
    return found


def _blank_logins(connection: sqlite3.Connection, table: str) -> int:
    """Replace login values in one table; returns how many rows and columns lost one."""
    columns = [name for _, name, *_ in connection.execute(f"PRAGMA table_info({quoted(table)})")]
    logins = {name: "1" for name in columns if names_credential(name)}
    keys = [name for name in columns if name.lower() in _KEY_COLUMNS]
    if keys:
        is_login = " OR ".join(
            f"(typeof({quoted(key)})='text' AND key_names_login(CAST({quoted(key)} AS BLOB)))" for key in keys
        )
        logins = {name: is_login for name in columns if name.lower() in _VALUE_COLUMNS} | logins
    blanked = 0
    for name, condition in logins.items():
        column = quoted(name)
        column_bytes = f"CAST({column} AS BLOB)"  # Text of another tool need not be valid.
        blanked += connection.execute(
            f"UPDATE {quoted(table)} SET {column}=CASE typeof({column}) "  # noqa: S608
            f"WHEN 'text' THEN removed_login({column_bytes}) ELSE CAST(removed_login({column_bytes}) AS BLOB) END "
            f"WHERE typeof({column}) IN ('text','blob') AND length({column})>0 AND ({condition})"
        ).rowcount
    return blanked


def _remove_logins(connection: sqlite3.Connection) -> tuple[list[str], int]:
    """Empty the login tables and replace login values in the others: (names of the emptied, values replaced).

    The tables stay, because views, triggers and links name them. No trigger runs meanwhile: one on a login
    table could delete chats. Equal values get one equal label, so a unique column and a link by value
    hold. A store without a login is left exactly as it is.
    """
    labels: dict[object, str] = {}
    connection.create_function("removed_login", 1, lambda value: labels.setdefault(value, f"removed-{len(labels) + 1}"))
    connection.create_function(  # The bytes may be UTF-16; the names looked for are plain ASCII.
        "key_names_login", 1, lambda key: key_names_credential(key.replace(b"\0", b"").decode(errors="replace"))
    )
    try:
        connection.execute("BEGIN")
        virtual = _virtual_tables(connection)
        names = [name for name in table_names(connection) if not name.lower().startswith("sqlite_")]
        login = [name for name in names if login_words(name_words(name)) and has_row(connection, name)]
        triggers = connection.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
        for name, _ in triggers:
            connection.execute(f"DROP TRIGGER {quoted(name)}")
        changed = {name.lower() for name in login}
        for name in login:
            if name in virtual:  # Its helper tables keep words of deleted rows, so they go and come back with it.
                connection.execute(f"DROP TABLE {quoted(name)}")
        left = table_names(connection)
        emptied = [name for name in login if name in virtual or name in left]
        for name in left:
            if name in login:
                connection.execute(f"DELETE FROM {quoted(name)}")  # noqa: S608
        blanked = 0
        for name in names:
            if name in left and name not in login and name not in virtual:
                if replaced := _blank_logins(connection, name):
                    blanked += replaced
                    changed.add(name.lower())
        if not changed:
            connection.execute("ROLLBACK")
            return [], 0
        for name, (sql, content) in virtual.items():
            if name in login:
                connection.execute(sql)
            elif content in changed:  # A search index of a changed table still has the old words.
                connection.execute(f"INSERT INTO {quoted(name)}({quoted(name)}) VALUES ('rebuild')")  # noqa: S608
        for name in ("sqlite_stat3", "sqlite_stat4"):  # The query planner's samples of real values.
            if name in left:
                connection.execute(f"DELETE FROM {name}")  # noqa: S608
        for _, sql in triggers:
            connection.execute(sql)
        connection.execute("COMMIT")
    except sqlite3.Error as exc:
        if "interrupted" in str(exc):
            raise
        raise LeftOut(LOGIN) from exc
    return emptied, blanked


@dataclass(frozen=True)
class CleanCopy:
    path: Path  # one compact file, no log beside it
    mtime: float  # the live store, as it was when it was copied
    size: int
    live_sha256: str
    login_tables: tuple[str, ...]  # the ones that had rows; empty in the copy
    login_values: int  # replaced in other tables


@contextmanager
def clean_copy(store: Path, scratch: Path) -> Iterator[CleanCopy]:
    """The store as one checked file: the log's rows are in it, the logins and their bytes are not.

    ``VACUUM INTO`` writes only live rows into a new file, so nothing of a removed login is left in
    free pages. It keeps row ids, the user version and full-text tables.
    """
    with _copy_folder(scratch, COPY_PREFIX) as folder:
        raw, clean = folder / "raw.db", folder / "clean.db"
        with _source_errors():
            mtime, size = _copy_settled(store.resolve(), raw)
            digest = live_digest(raw)
            with closing(_connect(raw)) as connection:
                if connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                    raise LeftOut(DAMAGED)
                login_tables, login_values = _remove_logins(connection)
                connection.execute("VACUUM INTO ?", (str(clean),))
            for part in _parts(raw):
                part.unlink(missing_ok=True)
        yield CleanCopy(clean, mtime, size, digest, tuple(login_tables), login_values)


@contextmanager
def reading(store: Path, scratch: Path, *, max_copy_bytes: int) -> Iterator[sqlite3.Connection]:
    """Only connect to a settled private copy, even if the store currently has no journal."""
    with _source_errors():
        if live_stat(store)[1] > max_copy_bytes:
            raise LeftOut(TOO_LARGE)
        with _copy_folder(scratch, COVERAGE_PREFIX) as folder:
            copy = folder / "store.db"
            _copy_settled(store, copy, max_copy_bytes=max_copy_bytes)
            with closing(_connect(copy)) as connection:
                yield connection
