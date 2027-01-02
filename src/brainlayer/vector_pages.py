"""Where each exact vector lies in the store's file, so that a search need not walk to it.

sqlite-vec keeps 1,024 vectors in one blob of 4 MB. SQLite stores such a blob as a
chain of 1,025 pages, each naming only the next, so one vector costs about 470 page
reads. This module remembers the page numbers and reads the two pages that count.

Why that is the same answer, and not a guess:

- A block's chain is fixed while the block exists. sqlite-vec writes the blob once,
  under an AUTOINCREMENT id that is never given out again, and then only writes INTO
  it. VACUUM and a rebuilt table change the schema version, a replaced file changes its
  identity, and each of them drops the whole list.
- Nothing but sqlite-vec may write these rows; a test holds our own code to that. A
  repair that has to do it by hand must also change the schema version.
- Pages are read through SQLite's own open file (``Connection.read``), never through a
  second one: closing that would drop SQLite's locks. Such a read does not see the
  write-ahead log, so a page that occurs anywhere in the log is never read this way.
  While our read transaction is open, a checkpoint can only copy pages that are in
  the log up to our view, so every other page in the file is exactly as we may see it.
- Each page read must still name the page that follows it in the list.

Whoever is not sure gets nothing, and the caller asks sqlite-vec as before.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections import deque
from collections.abc import Iterable, Iterator, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import apsw
import numpy as np

from .flat_binary import _FAILURES, _SUPPORTED, _identity, _Unavailable

_PAGE = 4096
_LINKED = _PAGE - 4  # an overflow page starts with the number of the next one
_VECTOR = 4096  # FLOAT[1024]
_BLOCK = 1024 * _VECTOR
_SCHEMA = "createvirtualtablechunk_vectorsusingvec0(chunk_idtextprimarykey,embeddingfloat[1024])"
_FRAME = 24 + _PAGE
_NOOP = getattr(apsw, "SQLITE_CHECKPOINT_NOOP", None)  # since SQLite 3.51: copies nothing, only counts
_MAX_FRAMES = 65_536  # 256 MB of log. Reading its page numbers takes about 60 ms.


@dataclass
class _Pages:
    identity: tuple[str, int, int]
    schema: int
    root: int
    newest: int = 0  # highest block id ever given out
    todo: deque[int] = field(default_factory=deque)
    blocks: dict[int, tuple[int, np.ndarray]] = field(default_factory=dict)
    # Only failed blocks in this WAL generation need warning history.
    failures: dict[int, set[type[Exception]]] | None = None
    # The write-ahead log: pages in its first published frames, and in the ones after them.
    logged: set[int] = field(default_factory=set)
    recent: set[int] = field(default_factory=set)
    salt: bytes = b""
    settled: int = 0
    cut: bool = False
    wake: bool = False  # one early idle look after a foreground cut
    untried: int = 0  # front of todo, before blocks deferred during this pass
    versions: MutableMapping[apsw.Connection, int] = field(default_factory=weakref.WeakKeyDictionary)

    def in_log(self, first: int, count: int = 1) -> bool:
        wanted = range(first, first + count)
        return not (self.logged.isdisjoint(wanted) and self.recent.isdisjoint(wanted))


_pages: _Pages | None = None
_lock = threading.Lock()
_warned = False
_refusals: set[str] = set()
_TROUBLE = (_Unavailable, *_FAILURES, IndexError, apsw.Error)


def _learning_supported() -> bool:
    # 3.51.3 exposes both APIs but rejects read-only CHECKPOINT_NOOP with MisuseError.
    # Check the linked library separately for APSW builds using system SQLite.
    return (
        _NOOP is not None
        and all(callable(getattr(apsw.Connection, name, None)) for name in ("reserve_bytes", "read", "wal_checkpoint"))
        and tuple(map(int, apsw.apswversion().split(".")[:2])) >= (3, 53)
        and tuple(map(int, apsw.sqlitelibversion().split(".")[:2])) >= (3, 53)
    )


@contextmanager
def _pinned(conn: apsw.Connection) -> Iterator[None]:
    """One view of the store: a SELECT left on a row keeps SQLite's read transaction open."""
    if not conn.readonly("main") or conn.in_transaction or conn.txn_state("main") != apsw.SQLITE_TXN_NONE:
        raise _Unavailable("reader")
    pin = conn.cursor()
    try:
        pin.execute("SELECT rootpage FROM main.sqlite_schema LIMIT 1")
        if conn.txn_state("main") != apsw.SQLITE_TXN_READ:
            raise _Unavailable("snapshot")
        yield
    finally:
        pin.close()


def _newest(conn: apsw.Connection) -> int:
    row = conn.execute("SELECT seq FROM main.sqlite_sequence WHERE name='chunk_vectors_chunks'").fetchone()
    return row[0] if row else 0


def _still_valid(conn: apsw.Connection, pages: _Pages) -> bool:
    return (
        _identity(conn) == pages.identity
        and conn.pragma("schema_version") == pages.schema
        and _newest(conn) >= pages.newest
    )


def _start(conn: apsw.Connection) -> _Pages:
    """An empty list for this file, if it has the one layout this module knows."""
    sql = dict(conn.execute("SELECT name, sql FROM main.sqlite_schema WHERE name GLOB 'chunk_vectors*'"))
    if not sql:
        raise _Unavailable("empty")
    root = conn.execute(
        "SELECT rootpage FROM main.sqlite_schema WHERE name='chunk_vectors_vector_chunks00' AND type='table'"
    ).fetchone()
    if (
        root is None
        or "".join((sql.get("chunk_vectors") or "").lower().split()) != _SCHEMA
        or "autoincrement" not in (sql.get("chunk_vectors_chunks") or "").lower()
        or conn.pragma("journal_mode") != "wal"
        or conn.pragma("auto_vacuum") != 0
        or conn.reserve_bytes("main") != 0
    ):
        raise _Unavailable("layout")
    if conn.execute("SELECT vec_version()").fetchone()[0] not in _SUPPORTED:
        raise _Unavailable("version")
    if conn.pragma("page_size") != _PAGE:
        raise _Unavailable("page_size")
    return _Pages(_identity(conn), conn.pragma("schema_version"), root[0])


def _published(conn: apsw.Connection) -> tuple[bytes, int]:
    """The log's salt, and how many of its frames SQLite has published. Call it before the read begins.

    Frames up to there stay as they are until the log starts again. That restarts the count
    before the first new frame is written, together with a header under a new salt. So the
    number is good for a log that still carries this salt when the read has begun.
    """
    if _NOOP is None or conn.in_transaction:
        return b"", 0
    try:
        whole, header = conn.read("main", 1, 0, 32)
        return (header[16:24], conn.wal_checkpoint("main", mode=_NOOP)[0]) if whole else (b"", 0)
    except apsw.Error:  # the log is not open yet, or somebody is busy with it
        return b"", 0


class _ScanCut(_Unavailable):
    """A partial scan is useful only as a starting point for another idle look."""

    def __init__(self, more: bool):
        super().__init__("log")
        self.more = more


def _read_log(conn: apsw.Connection, pages: _Pages, published: tuple[bytes, int], foreground: bool = False) -> None:
    """Note every page in the write-ahead log. Must run inside the read it is for.

    The frames of our view cannot change while we read, and all carry the salt of the
    log's header. Frames after them can: a rolled back or killed write leaves some, and
    the next writer writes over them, under the same salt. Noting too many costs a slow
    read, no more, but what was noted from such a frame says nothing the next time.
    So only published frames are remembered, and the ones after them are read each time.
    """
    # Unchanged on this connection: nothing was published since it was here, so whatever
    # was noted then or later has every frame of this view.
    version = conn.pragma("data_version")
    if pages.versions.get(conn) == version:
        return
    pages.versions.clear()  # a scan that breaks off leaves the notes incomplete for everyone
    whole, header = conn.read("main", 1, 0, 32)
    salt = header[16:24] if whole else b""
    if salt != pages.salt:
        pages.salt, pages.settled, pages.logged = salt, 0, set()
        pages.failures = None
    pages.recent = set()
    if whole and int.from_bytes(header[8:12], "big") != _PAGE:
        raise _Unavailable("log")
    settled = max(pages.settled, published[1]) if salt == published[0] else pages.settled
    index = pages.settled
    if foreground and settled - index > _MAX_FRAMES:
        # We already know this search cannot finish the scan.
        pages.cut = True
        raise _ScanCut(True)
    if pages.cut and whole and settled == index:
        # A huge uncommitted or abandoned tail cannot be saved. If it still
        # exceeds the budget, refuse cheaply. Small commits write over such a tail
        # step by step; only a new start of the log surely ends it.
        complete, head = conn.read("main", 1, 32 + (index + _MAX_FRAMES) * _FRAME, 24)
        if complete and head[8:16] == salt:
            raise _ScanCut(False)
    while whole:
        complete, head = conn.read("main", 1, 32 + index * _FRAME, 24)
        if not complete or head[8:16] != salt:
            break
        if index - pages.settled >= _MAX_FRAMES:
            pages.settled = min(settled, index)
            pages.recent.clear()
            pages.cut = True
            raise _ScanCut(True)
        (pages.logged if index < settled else pages.recent).add(int.from_bytes(head[:4], "big"))
        index += 1
    pages.settled = min(settled, index)
    pages.cut = False
    pages.versions[conn] = version


def _number(data: bytes, at: int) -> tuple[int, int]:
    """SQLite's variable-length integer, and the position after it."""
    value = 0
    for _ in range(8):
        value, at = value << 7 | data[at] & 0x7F, at + 1
        if data[at - 1] < 0x80:
            return value, at
    return value << 8 | data[at], at + 1


def _file_pages(conn: apsw.Connection, first: int, count: int) -> bytes:
    whole, data = conn.read("main", 0, (first - 1) * _PAGE, count * _PAGE)
    return data if whole else b""


def _follow(conn: apsw.Connection, pages: _Pages, block: int) -> tuple[int, np.ndarray] | None:
    """The page numbers of one block, from the table's root. None if there is no such block."""

    def node(page: int) -> bytes:
        data = b"" if pages.in_log(page) else _file_pages(conn, page, 1)
        if not data:
            raise _Unavailable("logged")
        return data

    def cells(data: bytes, start: int) -> list[int]:
        count = int.from_bytes(data[3:5], "big")
        return np.frombuffer(data, ">u2", count, start).tolist()

    tree = node(pages.root)
    for _ in range(8):
        if tree[0] != 5:
            break
        # An inner page: go to the first child whose highest id is not below ours.
        child = next((at for at in cells(tree, 12) if _number(tree, at + 4)[0] >= block), 8)
        tree = node(int.from_bytes(tree[child : child + 4], "big"))
    if tree[0] != 13:
        raise _Unavailable("tree")
    for at in cells(tree, 8):
        size, at = _number(tree, at)
        found, at = _number(tree, at)
        if found == block:
            break
    else:
        return None

    # The record: its header (whose last entry is the blob's type), a number, the blob.
    kind, field_at = 0, at + 1
    while field_at < at + tree[at]:
        kind, field_at = _number(tree, field_at)
    if kind != 2 * _BLOCK + 12:
        raise _Unavailable("record")
    # SQLite's rule for how much of a long record stays on the tree page.
    local = 489 + (size - 489) % _LINKED
    local = local if local <= _PAGE - 35 else 489
    count = -((local - size) // _LINKED)
    chain, done, step = np.zeros(count + 1, np.uint32), 0, 16
    page = int.from_bytes(tree[at + local : at + local + 4], "big")
    while done < count:
        # Most chains are long runs of neighbours, so read ahead and keep what holds.
        step = min(step, count - done)
        data = _file_pages(conn, page, step) if page else b""
        if not data:
            if step == 1 or not page:
                raise _Unavailable("chain")
            step = 1  # past the end of the file
            continue
        links = np.frombuffer(data, ">u4")[:: _PAGE // 4]
        breaks = np.flatnonzero(links != np.arange(page + 1, page + step + 1))
        run = int(breaks[0]) + 1 if len(breaks) else step
        if pages.in_log(page, run):
            raise _Unavailable("logged")
        chain[done : done + run] = np.arange(page, page + run)
        done, page = done + run, int(links[run - 1])
        step = min(step * 4, 256) if run == step else 4
    if page:
        raise _Unavailable("chain")
    return size - _BLOCK - local, chain


def _vector(conn: apsw.Connection, pages: _Pages, block: int, slot: int) -> bytes | None:
    shift, chain = pages.blocks[block]
    start = slot * _VECTOR + shift
    if start < 0 or slot >= 1024:
        return None  # the first vector begins on the tree page
    first, last = start // _LINKED, (start + _VECTOR - 1) // _LINKED
    parts = []
    for page, following in zip(chain[first : last + 1].tolist(), chain[first + 1 : last + 2].tolist()):
        if pages.in_log(page):
            return None
        data = _file_pages(conn, page, 1)
        if not data or int.from_bytes(data[:4], "big") != following:
            del pages.blocks[block]
            pages.todo.appendleft(block)
            pages.untried += 1
            return None
        parts.append(data[4:])
    start -= first * _LINKED
    return b"".join(parts)[start : start + _VECTOR]


def read(cursor: apsw.Cursor, chunk_ids: Iterable[str]) -> dict[str, bytes]:
    """The vectors whose place is known for certain. Ask sqlite-vec for the others."""
    global _pages
    pages = _pages
    if pages is None or not _lock.acquire(blocking=False):
        return {}
    found = {}
    try:
        if not pages.blocks or pages.cut:
            return {}
        conn = cursor.get_connection()
        published = _published(conn)
        with _pinned(conn):
            if not _still_valid(conn, pages):
                _pages = None
                return {}
            _read_log(conn, pages, published, True)
            for chunk_id in chunk_ids:
                place = conn.execute(
                    "SELECT chunk_id, chunk_offset FROM main.chunk_vectors_rowids WHERE id=?", (chunk_id,)
                ).fetchone()
                if place and place[0] in pages.blocks:
                    vector = _vector(conn, pages, *place)
                    if vector is not None:
                        found[chunk_id] = vector
    except _ScanCut as exc:
        pages.wake = exc.more
        return {}
    except _TROUBLE:
        return {}
    finally:
        _lock.release()
    return found


def learning_requested() -> bool:
    pages = _pages
    return pages is not None and pages.wake


def acknowledge_request() -> None:
    # The serial helper consumes this before opening its reader. Even a failed
    # open must go back to normal sleep, as must an unpublished WAL tail.
    pages = _pages
    if pages is not None:
        pages.wake = False


def learn(cursor: apsw.Cursor, seconds: float) -> int:
    """Follow blocks that are not in the list yet, newest first, for about this long.

    Returns how many were added. Reads each block once, 4 MB. Call it when nobody waits.
    """
    return learn_idle(cursor, seconds)[0]


def learn_idle(cursor: apsw.Cursor, seconds: float) -> tuple[int, bool]:
    """Return blocks added and whether another idle gap can advance this pass."""
    global _pages, _warned
    added = 0
    if not _lock.acquire(blocking=False):
        return 0, False
    try:
        if not _learning_supported():
            if not _warned:
                _warned = True
                logging.getLogger(__name__).warning(
                    "Vector page learning unavailable. Using SQLite for exact vectors. "
                    "Upgrade APSW and SQLite for reserve_bytes and read-only CHECKPOINT_NOOP."
                )
            return 0, False
        conn, until = cursor.get_connection(), time.monotonic() + seconds
        published = _published(conn)
        with _pinned(conn):
            if _pages is None or not _still_valid(conn, _pages):
                _pages = None
                _pages = _start(conn)
            pages, newest = _pages, _newest(conn)
            if newest > pages.newest:
                pages.untried += newest - pages.newest
            pages.todo.extendleft(range(pages.newest + 1, newest + 1))
            pages.newest = newest
            _read_log(conn, pages, published)  # also with nothing to learn: the next search has less to read
            if not pages.untried:
                pages.untried = len(pages.todo)
            for _ in range(pages.untried):
                pages.untried -= 1
                block = pages.todo.popleft()
                try:
                    followed = _follow(conn, pages, block)
                except _Unavailable as exc:
                    _warn_refusal(exc)
                    pages.todo.append(block)  # it was written to a moment ago, later
                except Exception as exc:
                    pages.todo.append(block)
                    if pages.failures is None:
                        pages.failures = {}
                    reasons = pages.failures.setdefault(block, set())
                    if type(exc) not in reasons:
                        reasons.add(type(exc))
                        logging.getLogger(__name__).warning(
                            "Vector page learning deferred block %d (%s). Using SQLite for exact vectors.",
                            block,
                            type(exc).__name__,
                        )
                    return added, False
                else:
                    if pages.failures is not None:
                        pages.failures.pop(block, None)
                        if not pages.failures:
                            pages.failures = None
                    if followed:
                        pages.blocks[block] = followed
                        added += 1
                if time.monotonic() >= until:
                    break
            return added, bool(pages.untried)
    except _ScanCut as exc:
        return added, exc.more
    except _Unavailable as exc:
        _warn_refusal(exc)
    except _TROUBLE:
        pass
    finally:
        _lock.release()
    return added, False


def _warn_refusal(exc: _Unavailable) -> None:
    reason = str(exc)
    if reason in {"layout", "version", "page_size", "tree", "record", "chain"} and reason not in _refusals:
        _refusals.add(reason)
        logging.getLogger(__name__).warning(
            "Vector page learning unavailable (%s). Using SQLite for exact vectors.", reason
        )
