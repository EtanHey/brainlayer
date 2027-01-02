"""Private copies of other tools' SQLite stores: complete, checked, and without their logins.

A store belongs to a tool that may be writing it right now. BrainLayer never opens such a file with
SQLite. It copies the files, including any write-ahead log or unfinished transaction,
checks that none of them moved meanwhile, and opens the copy. The copy is thrown away after use.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .backup_daily import BackupTimeoutError
from .store_rules import JsonKeeper, SignIns, StoreRules, TableRule, Unreadable, shown, unknown_signins

# Why a store or file is not in tonight's archive. These words reach the log and the health row.
UNREADABLE = "cannot be read"
DAMAGED = "damaged, or not a database"
HIDDEN_STORE = "a database under another name"
CHANGING = "kept changing while it was copied"
NO_ROOM = "no free disk space for a copy"
TOO_LARGE = "too large to look into"
LOGIN = "its logins could not be removed"
SIGNINS = "its sign-in settings could not be read"
NEW_SHAPE = "its conversations are not where they were"
UNREADABLE_CHATS = "some of its conversations cannot be read"

_WAITS = (0.0, 0.1, 0.3, 1.0, 2.0)  # before each attempt, while the tool keeps writing
_CLONE_BYTES = 64 * 1024 * 1024  # from this size a clone is worth it for a store that may also be copied
FREE_FLOOR_BYTES = 2 * 1024**3
_PROGRESS_STEPS = 100_000
COPY_PREFIX = ".store-"
CHAT_PREFIX = ".store-chat-"
COVERAGE_PREFIX = ".coverage-"
_OWNER = ".brainlayer-copy-v1"
# Errors of our own disk, never the other tool's file: these stop the run.
OWN_DISK_ERRORS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EROFS})


class LeftOut(Exception):
    """This one store or file cannot go into an archive tonight. ``str()`` is one of the reasons above."""


def _owner(path: Path, info: os.stat_result) -> bytes:
    return f"{path.name} {info.st_dev} {info.st_ino}\n".encode()


def remove_copy(path: Path, *, older_than: float | None = None) -> bool:
    """Only remove a complete, recognized scratch layout. Never walk into a child directory."""
    try:
        fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            folder = os.fstat(fd)
            if folder.st_uid != os.getuid():
                raise ValueError("foreign owner")
            if older_than is not None and folder.st_mtime >= older_than:
                raise ValueError("recent copy")
            names = set(os.listdir(fd))
            databases = ("raw.db", "clean.db") if path.name.startswith(COPY_PREFIX) else ("store.db",)
            allowed = {_OWNER} | {db + suffix for db in databases for suffix in ("", "-wal", "-shm", "-journal")}
            marked = _OWNER in names
            if names and not marked:
                raise ValueError("no ownership marker")
            for name in names:
                entry = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if (
                    name not in allowed
                    or not stat.S_ISREG(entry.st_mode)
                    or entry.st_nlink != 1
                    or entry.st_uid != folder.st_uid
                ):
                    raise ValueError(f"unexpected entry {name!r}")
            if marked:
                with os.fdopen(os.open(_OWNER, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as marker:
                    text = marker.read(512)
                owner = _owner(path, folder)
                # A run that was killed while it made or removed the folder leaves it empty, or with part of the marker.
                if text != owner and (len(names) > 1 or not owner.startswith(text)):
                    raise ValueError("ownership marker does not match")
            for name in names - {_OWNER}:
                os.unlink(name, dir_fd=fd)
            if marked:
                os.unlink(_OWNER, dir_fd=fd)
            if not os.path.samestat(folder, path.lstat()):
                raise ValueError("copy folder changed")
            path.rmdir()
            return True
        finally:
            os.close(fd)
    except BackupTimeoutError:
        raise
    except (OSError, ValueError) as exc:
        print(f"JSONL scratch kept: {path.name} ({exc})", file=sys.stderr)
        return False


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


def _clone(source: Path, target: Path) -> bool:
    """A clone takes no space and no time. Not ``cp -c``: where it cannot clone it copies, and says nothing."""
    if sys.platform != "darwin":
        return False
    if ctypes.CDLL(None).clonefile(os.fsencode(source), os.fsencode(target), 0) != 0:
        return False
    target.chmod(0o600)
    return True


def _copy_file(
    source: Path, target: Path, room: Callable[[], int] | None = None, check: Callable[[], None] | None = None
) -> None:
    """With ``room``, a full copy is made only when that many bytes may be taken; it is asked right before."""
    size = source.stat().st_size
    if (room is not None or size >= _CLONE_BYTES) and _clone(source, target):
        return
    if room is not None and size > room():
        raise LeftOut(NO_ROOM)
    if check is None:
        shutil.copyfile(source, target)
    else:
        with source.open("rb") as incoming, target.open("wb") as outgoing:
            while chunk := incoming.read(1024 * 1024):
                check()
                outgoing.write(chunk)


def _copy_once(
    store: Path,
    target: Path,
    room: Callable[[], int] | None = None,
    check: Callable[[], None] | None = None,
    max_copy_bytes: int | None = None,
) -> bool:
    """Copy a store with its log and journal; False when any of them changed meanwhile."""
    before = _identity(store)
    if max_copy_bytes is not None and sum(part[1] for part in before if part) > max_copy_bytes:
        raise LeftOut(TOO_LARGE)
    for part, copy in zip(_parts(store), _parts(target)):
        copy.unlink(missing_ok=True)
        try:
            if check:
                _copy_file(part, copy, room, check)
            else:
                _copy_file(part, copy, *([] if room is None else [room]))
        except FileNotFoundError:
            if part == store:
                raise
    return _identity(store) == before


def _copy_settled(
    store: Path,
    target: Path,
    *,
    room: Callable[[], int] | None = None,
    deadline: float | None = None,
    max_copy_bytes: int | None = None,
) -> tuple[float, int]:
    """Copy a store between two of its tool's writes; returns ``live_stat`` of what was copied.

    Its size has to be free twice, for this copy and for the compact file made from it. A store with ``room``
    can be far larger than what is taken from it: a clone of it needs none, and the new file has its own limit.
    """

    def check() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise BackupTimeoutError("time limit copying a store")

    for wait in _WAITS:
        if deadline is not None:
            wait = min(wait, max(0, deadline - time.monotonic()))
        time.sleep(wait)
        check()
        copied = live_stat(store)  # Before the copy: a write in between costs one more copy tomorrow, no row.
        if room is None and shutil.disk_usage(target.parent).free < 2 * copied[1] + FREE_FLOOR_BYTES:
            raise LeftOut(NO_ROOM)
        if _copy_once(store, target, room, check if deadline is not None else None, max_copy_bytes):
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
    # Of a store with rules: {table or kind of row: rows that are not in the copy}, and which of these are new.
    not_copied: dict[str, int] = field(default_factory=dict)
    new_names: tuple[str, ...] = ()


_TYPES = frozenset({"TEXT", "INTEGER", "REAL", "BLOB"})


def _ordinary_tables(connection: sqlite3.Connection, schema: str) -> list[str]:
    """No search index, and none of an index's helper tables."""
    found = connection.execute(f"SELECT name, rootpage FROM {schema}.sqlite_master WHERE type='table'").fetchall()
    virtual = tuple(f"{name}_" for name, page in found if not page)
    return [
        name for name, page in found if page and not name.lower().startswith("sqlite_") and not name.startswith(virtual)
    ]


def _signin_texts(connection: sqlite3.Connection, rules: StoreRules) -> Iterator[str]:
    for table, columns in rules.signins.items():
        # Qualify columns: SQLite can otherwise silently read a missing quoted name as a literal.
        source = f"live.{quoted(table)} AS s"
        if columns:
            names = ", ".join(f"s.{quoted(name)}" for name in columns)
            rows = connection.execute(f"SELECT {names} FROM {source}")  # noqa: S608
        else:
            kept = rules.tables.get(table)
            kinds = kept.kinds if kept else []

            def signin_key(key: str | bytes | None) -> int:
                """1 for a credential, 2 for other Cursor auth settings that might hold one."""
                if isinstance(key, bytes):
                    key = key.decode()
                if not key or key.partition(":")[0] in kinds:
                    return 0
                if key.lower().startswith("secret://") or key_names_credential(key):
                    return 1
                if not key.lower().startswith("cursorauth/"):
                    return 0
                words = name_words(key.partition("/")[2])
                metadata = {"plan", "membershiptype", "signupkind", "signuptype", "email", "cachedemail"}
                if "".join(words) in metadata:
                    return 0
                names = {"token", "key", "secret", "credential", "credentials", "passphrase", "passwd", "password"}
                if words and words[-1] in names:
                    return 1
                return 2

            if table == "cursorDiskKV":
                # Composer settings share a row with messages. Collect them before copying any bubble.
                for (payload,) in connection.execute(
                    "SELECT value FROM live.cursorDiskKV WHERE CAST(key AS TEXT) GLOB 'composerData:*'"
                ):
                    if payload is None:
                        continue
                    if not isinstance(payload, (bytes, str)):
                        raise LeftOut(SIGNINS)
                    data = json.loads(payload)
                    if isinstance(data, dict):
                        for key, value in data.items():
                            if value is None:
                                continue
                            if key in (
                                "blobEncryptionKey",
                                "speculativeSummarizationEncryptionKey",
                            ) or names_credential(key):
                                if not isinstance(value, str):
                                    raise LeftOut(SIGNINS)
                                yield value
            connection.create_function("signin_key", 1, signin_key)
            query = f"SELECT signin_key(s.key), s.value FROM {source} WHERE signin_key(s.key)"  # noqa: S608
            rows = connection.execute(query)
        for row in rows:
            unknown = not columns and row[0] == 2
            for value in row if columns else row[1:]:
                if isinstance(value, bytes):
                    value = value.decode()
                if value is not None:
                    if not isinstance(value, str):
                        raise LeftOut(SIGNINS)
                    if unknown:
                        yield from unknown_signins(value)
                    else:
                        yield value


def _keeper(connection: sqlite3.Connection, rules: StoreRules, tables: list[str]) -> JsonKeeper:
    if not rules.signins.keys() <= set(tables):
        raise LeftOut(SIGNINS)
    try:
        return JsonKeeper(rules, SignIns(_signin_texts(connection, rules)))
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise
        raise LeftOut(SIGNINS) from None
    except (ValueError, RecursionError, OverflowError):
        raise LeftOut(SIGNINS) from None


def _kept_rows(
    connection: sqlite3.Connection, keeper: JsonKeeper, table: str, columns: list[str], kind: str, where: str
) -> Iterator[tuple]:
    names = ", ".join(map(quoted, columns))
    query = f"SELECT {kind}, {names} FROM live.{quoted(table)}{where}"  # noqa: S608
    try:
        for category, *values in connection.execute(query):
            keeper.signins.matched = False
            yield tuple(keeper(table, name, category, value) for name, value in zip(columns, values, strict=True))
    except Unreadable as exc:
        print(f"Not copied, a conversation cannot be read: {exc}", file=sys.stderr)
        raise LeftOut(UNREADABLE_CHATS) from None


def _projection(connection: sqlite3.Connection, table: str, rule: TableRule) -> tuple[dict[str, str], list[str]]:
    declared = {
        name: kind.upper() for _, name, kind, *_ in connection.execute(f"PRAGMA live.table_xinfo({quoted(table)})")
    }
    kept = rule.columns | set(rule.json_columns)
    if not kept <= declared.keys():
        raise LeftOut(NEW_SHAPE)
    return declared, [name for name in declared if name in kept]


def _selection(rule: TableRule) -> tuple[str, str, str]:
    if not rule.kind_column:
        return "''", "", ""
    column = kind = quoted(rule.kind_column)
    if rule.kind_ends_at:
        kind = f"substr({column}, 1, max(instr({column}, '{rule.kind_ends_at}') - 1, 0))"
    kind = f"(CAST({kind} AS TEXT) COLLATE BINARY)"
    known = ", ".join(f"'{name}'" for name in rule.kinds)
    return kind, f" WHERE {kind} IN ({known})", f" WHERE {kind} IS NULL OR {kind} NOT IN ({known})"


def _copy_table(
    connection: sqlite3.Connection, table: str, rule: TableRule, keeper: JsonKeeper
) -> tuple[dict[str, int], list[str]]:
    """Copy what ``rule`` names: ({kind of row left out: rows}, the columns nobody knows).

    The new table is described in our own words: a default, a check or a name in the app's own description can
    hold anything.
    """
    source = f"live.{quoted(table)}"
    if connection.execute(f"PRAGMA live.quick_check({quoted(table)})").fetchone() != ("ok",):
        raise LeftOut(DAMAGED)
    declared, columns = _projection(connection, table, rule)
    kind, where, excluded = _selection(rule)
    skipped: dict[str, int] = {}
    if excluded:
        for name, rows in connection.execute(
            f"SELECT CAST({kind} AS BLOB), count(*) FROM {source}{excluded} GROUP BY 1"  # noqa: S608
        ):
            label = f"{table}: {keeper.signins.text(shown(name or ''))}"
            skipped[label] = skipped.get(label, 0) + rows
    described = (f"{quoted(name)} {declared[name] if declared[name] in _TYPES else ''}" for name in columns)
    connection.execute(f"CREATE TABLE main.{quoted(table)} ({', '.join(described)})")
    connection.executemany(
        f"INSERT INTO main.{quoted(table)} VALUES ({', '.join('?' * len(columns))})",  # noqa: S608
        _kept_rows(connection, keeper, table, columns, kind, where),
    )
    unknown = declared.keys() - set(columns) - rule.left_out
    return skipped, [f"{table}.{keeper.signins.text(shown(name))}" for name in unknown]


def count_signins(store: Path, scratch: Path, rules: StoreRules, *, seconds: float) -> dict:
    """Measure the retained rows on a private snapshot. Use the job's staging directory as scratch.

    Only completed tables appear in finished. The budget includes copying and reading settings.
    A row counts once even if multiple strings match. No cleaned database is written.
    """
    deadline = time.monotonic() + seconds
    finished: dict[str, dict[str, int]] = {}

    def expired() -> bool:
        return time.monotonic() >= deadline

    def check() -> None:
        if expired():
            raise BackupTimeoutError("time limit counting rows")

    try:
        check()
        with (scratch / ".jsonl-backup.lock").open("a") as lock, _source_errors():
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with _copy_folder(scratch, CHAT_PREFIX) as folder:
                raw = Path(folder) / "raw.db"
                _copy_settled(
                    store.resolve(),
                    raw,
                    room=lambda: shutil.disk_usage(scratch).free - FREE_FLOOR_BYTES,
                    deadline=deadline,
                )
                with closing(_connect(Path(":memory:"))) as connection:
                    connection.set_progress_handler(expired, 1000)
                    connection.execute("ATTACH DATABASE ? AS live", (str(raw),))
                    tables = _ordinary_tables(connection, "live")
                    keeper = _keeper(connection, rules, tables)
                    for table, rule in rules.tables.items():
                        check()
                        if table not in tables:
                            if rules.needs(table):
                                raise LeftOut(NEW_SHAPE)
                            continue
                        _, columns = _projection(connection, table, rule)
                        kind, where, _ = _selection(rule)
                        rows = matches = 0
                        for _ in _kept_rows(connection, keeper, table, columns, kind, where):
                            check()
                            rows += 1
                            matches += keeper.signins.matched
                        check()
                        finished[table] = {"rows": rows, "matched_rows": matches}
    except BackupTimeoutError:
        return {"finished": finished, "timed_out": True}
    return {"finished": finished, "timed_out": False}


def _copy_by_rules(raw: Path, clean: Path, rules: StoreRules, room: int) -> tuple[dict[str, int], tuple[str, ...]]:
    """Write a new file with only what ``rules`` name; what they do not name is never written to it.

    It has no other table, and no index, trigger or search table: a search table has the words of what was
    left out.
    """
    with closing(_connect(clean)) as connection:
        connection.execute("PRAGMA journal_mode=OFF")
        page_bytes = connection.execute("PRAGMA page_size").fetchone()[0]
        connection.execute(f"PRAGMA max_page_count={max(1, room // page_bytes)}")  # Beyond it: "disk is full".
        connection.execute("ATTACH DATABASE ? AS live", (str(raw),))
        tables = _ordinary_tables(connection, "live")
        if any(rules.needs(table) for table in rules.tables.keys() - set(tables)):
            raise LeftOut(NEW_SHAPE)
        keeper = _keeper(connection, rules, tables)
        not_copied: Counter[str] = Counter()
        new: list[str] = []
        connection.execute("BEGIN")
        for table in tables:
            if rule := rules.tables.get(table):
                skipped, new_columns = _copy_table(connection, table, rule, keeper)
                new += new_columns
                not_copied.update(skipped)
            else:
                rows = connection.execute(f"SELECT count(*) FROM live.{quoted(table)}").fetchone()[0]  # noqa: S608
                not_copied[keeper.signins.text(shown(table))] += rows
        connection.execute("COMMIT")
        connection.execute("DETACH DATABASE live")
        if connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
            raise LeftOut(DAMAGED)
        new += [name for name in +not_copied if rules.is_new(name)]
        for table, names in keeper.unknown.items():
            count = len(names)
            new.append(f"{table}: {count} unknown JSON field{'s' if count != 1 else ''}")
        return dict(+(not_copied + keeper.counted)), tuple(sorted(new))


@contextmanager
def clean_copy(
    store: Path, scratch: Path, *, rules: StoreRules | None = None, room: Callable[[], int] | None = None
) -> Iterator[CleanCopy]:
    """The store as one checked file: the log's rows are in it, the logins and their bytes are not.

    ``VACUUM INTO`` writes only live rows into a new file, so nothing of a removed login is left in
    free pages. It keeps row ids, the user version and full-text tables.

    With ``rules`` the file has only what they name (``_copy_by_rules``). ``room`` then says how many bytes may be
    taken at that moment: all of them for the first copy, where the disk cannot clone, and after that half of
    them for the file, because the archive it goes into needs the other half.
    """
    if rules is not None and room is None:

        def room() -> int:
            return shutil.disk_usage(scratch).free - FREE_FLOOR_BYTES

    with _copy_folder(scratch, CHAT_PREFIX if rules is not None else COPY_PREFIX) as folder:
        raw, clean = folder / "raw.db", folder / "clean.db"
        with _source_errors():
            store = store.resolve()
            mtime, size = _copy_settled(store, raw, room=room)
            digest = live_digest(raw)
            if rules is not None:
                if (left := room() // 2) <= 0:
                    raise LeftOut(NO_ROOM)
                not_copied, new_names = _copy_by_rules(raw, clean, rules, left)
                copy = CleanCopy(clean, mtime, size, digest, (), 0, not_copied, new_names)
            else:
                with closing(_connect(raw)) as connection:
                    if connection.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                        raise LeftOut(DAMAGED)
                    login_tables, login_values = _remove_logins(connection)
                    connection.execute("VACUUM INTO ?", (str(clean),))
                copy = CleanCopy(clean, mtime, size, digest, tuple(login_tables), login_values)
            for part in _parts(raw):
                part.unlink(missing_ok=True)
        yield copy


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
