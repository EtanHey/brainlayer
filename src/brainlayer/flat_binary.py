"""A single bounded, read-only mirror of vec0 binary chunks for the BrainBar helper."""

from __future__ import annotations

import json
import logging
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import apsw
import numpy as np

from . import search_profile
from .date_range import created_between
from .readonly_snapshot import _source_matches

_logger = logging.getLogger(__name__)
_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_WIDTH = 128  # BIT[1024]
_WIDE_K = 40_000
_WIDE_BUDGET_MS = 250
_LAST_LIMIT = 80_000
# 136 bytes a row, only for rows that exist: 952 MiB when full. Two stores merged
# (2.5M rows, 12,000 more a day) fit for over a year.
_MAX_ROWS = 7_340_032
_WARN_AT = 0.85
_WORDS = _WIDTH // 8
_BLOCK = 16_384
_DEAD = 0xFFFF  # above every real distance
_SPARE_ROWS = 65_536  # new rows, or deleted ones still in place, before all is read again
# 2M rows on an M4 Max: 19 ms with one thread, 10 with two, 7 with three, 6.4
# with four. Three leave most cores to dictation. Small tables use the caller only.
_THREADS = 3
_PARALLEL_ROWS = 6 * _BLOCK
_SUPPORTED = {"v0.1.6", "v0.1.9"}
_SCHEMA = "CREATE VIRTUAL TABLE chunk_vectors_binary USING vec0(chunk_id TEXT PRIMARY KEY, embedding BIT[1024])"
# The lookup accepts a global prefix, all selected notes, or a suffix with a remaining row limit.
_Lookup = Callable[..., tuple[list[tuple], bool]]


class _Unavailable(Exception):
    """Only constant, query-independent reason codes may be reported."""


def _hamming(block: np.ndarray, query: np.ndarray, words: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Distances of one block of fingerprints, stored as 16 columns of 64-bit words."""
    np.bitwise_xor(block, query, out=words)
    if hasattr(np, "bitwise_count"):
        np.bitwise_count(words, out=counts)
        return np.add.reduce(counts, axis=0, dtype=np.uint16)
    # On NumPy 1.x sum pairs, nibbles and bytes
    # in parallel, then collect each 64-bit word's count in its high byte.
    words -= (words >> np.uint64(1)) & np.uint64(0x5555555555555555)
    mask = np.uint64(0x3333333333333333)
    words[:] = (words & mask) + ((words >> np.uint64(2)) & mask)
    words[:] = (words + (words >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    words *= np.uint64(0x0101010101010101)
    words >>= np.uint64(56)
    return np.add.reduce(words, axis=0, dtype=np.uint16)


def _first_k(positions: np.ndarray, distances: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The k nearest, the earlier position first on a tie, still in position order."""
    if len(distances) <= k:
        return positions, distances
    cutoff = np.partition(distances, k - 1)[k - 1]
    keep = distances < cutoff
    tied = np.flatnonzero(distances == cutoff)
    keep[tied[: k - np.count_nonzero(keep)]] = True
    return positions[keep], distances[keep]


def _workers() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(_THREADS - 1, thread_name_prefix="flat-binary")
    return _pool


@dataclass
class _Matrix:
    """Every row in vec0's own tie order: chunk by chunk, last slot first.

    A deleted row keeps its place and is only skipped, so nothing has to move.
    Only ``_refresh`` changes a matrix, and never while a scan is running.
    """

    vectors: np.ndarray  # 16 columns of 64-bit words, with room for new rows
    rowids: np.ndarray
    chunks: np.ndarray  # chunk ids, ascending
    starts: np.ndarray  # first position of each chunk, then the end of the last
    stored: np.ndarray  # validity bitmap of each chunk when its rows were read
    valid: np.ndarray  # the same bitmap now
    dead: np.ndarray  # positions of rows deleted since they were read, ascending
    live: int
    mark: int | None  # highest row id ever given out, None if ids can come back
    schema: int

    def _scan(self, query: np.ndarray, k: int, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        words = np.empty((_WORDS, min(_BLOCK, hi - lo)), np.uint64)
        counts = np.empty(words.shape, np.uint8)
        positions, distances, held = [], [], 0
        bound = _DEAD
        for i in range(lo, hi, _BLOCK):
            j = min(i + _BLOCK, hi)
            d = _hamming(self.vectors[:, i:j], query, words[:, : j - i], counts[:, : j - i])
            first, last = np.searchsorted(self.dead, (i, j))
            d[self.dead[first:last] - i] = _DEAD
            # Later rows lose ties, so only a strictly nearer one can still win.
            nearer = np.flatnonzero(d < bound)
            if not len(nearer):
                continue
            positions.append(nearer + i)
            distances.append(d[nearer])
            held += len(nearer)
            if held >= 2 * k:
                best = _first_k(np.concatenate(positions), np.concatenate(distances), k)
                positions, distances, held = [best[0]], [best[1]], k
                bound = best[1].max()
        if not positions:
            return np.empty(0, np.intp), np.empty(0, np.uint16)
        return _first_k(np.concatenate(positions), np.concatenate(distances), k)

    def _positions(self, rows: list[tuple[int, int, int]]) -> np.ndarray:
        """Map shadow rows into vec0 tie order, including holes at load and later deletions."""
        rowids, chunks, slots = np.asarray(rows, dtype=np.int64).reshape(-1, 3).T
        indices = np.searchsorted(self.chunks, chunks)
        if np.any(indices == len(self.chunks)) or np.any(self.chunks[indices] != chunks):
            raise _Unavailable("mapping")
        if np.any((slots < 0) | (slots >= 1024)):
            raise _Unavailable("mapping")
        byte, bit = np.divmod(slots, 8)
        if not np.all((self.valid[indices, byte] >> bit) & 1):
            raise _Unavailable("mapping")

        # Slots run backwards. Rank in stored because later deletions leave
        # their positions in place. Full chunks need no bitmap rank.
        ends = self.starts[indices + 1]
        positions = ends - 1 - slots
        sparse = ends - self.starts[indices] != 1024
        if sparse.any():
            chunks_used, inverse = np.unique(indices[sparse], return_inverse=True)
            stored = self.stored[chunks_used]
            through_byte = np.cumsum(_POPCOUNT[stored], axis=1, dtype=np.int16)
            j = byte[sparse]
            above = stored[inverse, j] >> (bit[sparse] + 1)
            positions[sparse] = ends[sparse] - through_byte[inverse, j] + _POPCOUNT[above]
        if np.any(self.rowids[positions] != rowids):
            raise _Unavailable("mapping")
        positions.sort()
        return positions

    def nearest_in(self, query: bytes, rows: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Rank selected (rowid, chunk, slot) triples, all of them."""
        take = self._positions(rows)
        block = self.vectors[:, take]
        q = np.frombuffer(query, np.uint64)[:, None]
        distances = _hamming(block, q, np.empty_like(block), np.empty(block.shape, np.uint8))
        order = np.argsort(distances, kind="stable")
        return self.rowids[take[order]], distances[order]

    def nearest(self, query: bytes, k: int, skip: int = 0) -> str:
        if len(query) != _WIDTH or not 0 <= skip < k <= _WIDE_K:
            raise _Unavailable("dimensions")
        q = np.frombuffer(query, np.uint64)[:, None]
        n = int(self.starts[-1])
        share = n if n < _PARALLEL_ROWS else -(-n // (_THREADS * _BLOCK)) * _BLOCK
        jobs = [_workers().submit(self._scan, q, k, lo, min(lo + share, n)) for lo in range(share, n, share or 1)]
        try:
            parts = [self._scan(q, k, 0, share)]
            parts += [job.result() for job in jobs]
        finally:
            wait(jobs)  # Nobody may still be reading when the next refresh writes.
        take = np.concatenate([part[0] for part in parts])
        distances = np.concatenate([part[1] for part in parts])
        order = np.argsort(distances, kind="stable")[skip:k]
        return json.dumps(list(zip(self.rowids[take[order]].tolist(), distances[order].tolist())))


def _chunks(conn) -> Iterator[tuple[int, bytes, int]]:
    """Id, validity bitmap and row count of every chunk, without its rows."""
    # The default vec0 layout uses 1024 slots. Bound BLOB sizes before they
    # cross into Python, including on a damaged or incompatible shadow table.
    for chunk_id, valid in conn.execute("""
        SELECT chunk_id, CASE WHEN typeof(validity)='blob' AND length(validity)=128 THEN validity END
        FROM main.chunk_vectors_binary_chunks ORDER BY chunk_id
    """):
        if not isinstance(valid, bytes):
            raise _Unavailable("validity")
        yield chunk_id, valid, int.from_bytes(valid, "little").bit_count()


def _too_big(rows: int, chunks: int) -> bool:
    return rows > _MAX_ROWS or chunks * 1024 > 2 * _MAX_ROWS


def _directory(conn: apsw.Connection) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, bitmaps, counts, n = [], [], [], 0
    for chunk_id, valid, count in _chunks(conn):
        ids.append(chunk_id)
        bitmaps.append(valid)
        counts.append(count)
        n += count
        if _too_big(n, len(ids)):
            raise _Unavailable("capacity")
    bitmap = np.frombuffer(b"".join(bitmaps), np.uint8).reshape(-1, 128)
    return np.array(ids, np.int64), bitmap, np.array(counts, np.int64)


def limit_note(conn) -> str | None:
    """What to tell the owner once the table nears or passes the limit, by the same count as the scan.

    Raises ValueError on a table the scan would refuse as well: then nobody knows how full it is.
    """
    if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='chunk_vectors_binary_chunks'").fetchone():
        return None
    rows = chunks = 0
    try:
        for _, _, count in _chunks(conn):
            rows += count
            chunks += 1
            if _too_big(rows, chunks):  # Proven, so the rest is not read and the count stays open.
                if rows > _MAX_ROWS:
                    used = f"more than {_MAX_ROWS:,} notes"
                else:
                    used = f"more than {2 * _MAX_ROWS:,} places in its table, many of them empty"
                return f"Fast search is off: {used}. Searches find the same notes, but each takes seconds."
    except _Unavailable:
        raise ValueError("its table is damaged or has another layout") from None
    room = chunks * 1024
    share = max(rows / _MAX_ROWS, room / (2 * _MAX_ROWS))
    if share < _WARN_AT:
        return None
    if 2 * rows >= room:
        used = f"{rows:,} of at most {_MAX_ROWS:,} notes"
    else:
        used = f"{room:,} of at most {2 * _MAX_ROWS:,} places in its table, more than half of them empty"
    return f"Fast search is {int(share * 100)}% full: {used}. Past that, each search takes seconds."


def _read_rows(conn: apsw.Connection, matrix: _Matrix, first: int) -> int:
    """Read the rows of every chunk from index ``first`` on into their places."""
    if first == len(matrix.chunks):
        return 0
    index = first
    for chunk_id, valid, ids, blob in conn.execute(
        """
        SELECT c.chunk_id, c.validity, CASE WHEN length(c.rowids)=8192 THEN c.rowids END,
               CASE WHEN length(b.vectors)=131072 THEN b.vectors END
        FROM main.chunk_vectors_binary_chunks c
        LEFT JOIN main.chunk_vectors_binary_vector_chunks00 b ON b.rowid=c.chunk_id
        WHERE c.chunk_id >= ? ORDER BY c.chunk_id
    """,
        (int(matrix.chunks[first]),),
    ):
        if not isinstance(ids, bytes) or not isinstance(blob, bytes):
            raise _Unavailable("layout")
        # vec0 keeps the earlier chunk on equal distance, but within a
        # chunk its minimum scan prefers the LAST valid slot on equality.
        slots = np.flatnonzero(np.unpackbits(np.frombuffer(valid, np.uint8), bitorder="little"))[::-1]
        if index >= len(matrix.chunks) or chunk_id != matrix.chunks[index]:
            raise _Unavailable("row_count")
        pos, end = matrix.starts[index : index + 2]
        if end - pos != len(slots):
            raise _Unavailable("row_count")
        matrix.vectors[:, pos:end] = np.frombuffer(blob, np.uint64).reshape(1024, _WORDS)[slots].T
        matrix.rowids[pos:end] = np.frombuffer(ids, "<i8")[slots]
        index += 1
    if index != len(matrix.chunks):
        raise _Unavailable("row_count")
    return int(matrix.starts[-1] - matrix.starts[first])


def _mark(conn: apsw.Connection) -> int | None:
    """vec0 gives every inserted row a new AUTOINCREMENT id, which SQLite never reuses."""
    rowids = conn.execute("SELECT sql FROM main.sqlite_schema WHERE name='chunk_vectors_binary_rowids'").fetchone()
    if not rowids or "integer primary key autoincrement" not in " ".join(rowids[0].lower().split()):
        return None
    seq = conn.execute("SELECT seq FROM main.sqlite_sequence WHERE name='chunk_vectors_binary_rowids'").fetchone()
    return seq[0] if seq else 0


def _load(conn: apsw.Connection) -> _Matrix:
    schema = conn.execute("SELECT sql FROM main.sqlite_schema WHERE name='chunk_vectors_binary'").fetchone()
    if not schema or "".join(schema[0].lower().split()) != "".join(_SCHEMA.lower().split()):
        raise _Unavailable("schema")
    chunks, valid, counts = _directory(conn)
    n = int(counts.sum())
    # The room for new rows costs no memory until rows are written there.
    room = min(n + _SPARE_ROWS, _MAX_ROWS)
    matrix = _Matrix(
        vectors=np.empty((_WORDS, room), np.uint64),
        rowids=np.empty(room, np.int64),
        chunks=chunks,
        starts=np.concatenate(([0], np.cumsum(counts))),
        stored=valid,
        valid=valid,
        dead=np.empty(0, np.int64),
        live=n,
        mark=_mark(conn),
        schema=conn.pragma("schema_version"),
    )
    _read_rows(conn, matrix, 0)
    return matrix


def _refresh(conn: apsw.Connection, matrix: _Matrix) -> int | None:
    """Bring the matrix to the pinned view. Returns the rows read, or None if it needs a full load.

    vec0 refuses UPDATE on a BIT vector, so a row's fingerprint can only change
    by DELETE plus INSERT, and the INSERT brings a row id above the old mark.
    A row that was valid before, is valid now and sits in no chunk with such an
    id is therefore the same row. A rebuilt or vacuumed table changes the schema
    version. The caller drops a matrix whose refresh raised.
    """
    if matrix.mark is None or conn.pragma("schema_version") != matrix.schema:
        return None
    mark = _mark(conn)
    if mark is None or mark < matrix.mark:
        return None
    chunks, valid, counts = _directory(conn)

    # Everything from the first chunk that is new or got a new row is read
    # again. vec0 only inserts into the newest chunk, so that is the very end.
    reread = chunks[~np.isin(chunks, matrix.chunks)][:1].tolist()
    if mark > matrix.mark:
        low, unplaced = conn.execute(
            "SELECT min(chunk_id), count(*) - count(chunk_id) FROM main.chunk_vectors_binary_rowids WHERE rowid > ?",
            (matrix.mark,),
        ).fetchone()
        if unplaced:
            return None
        if low is not None:
            reread.append(low)
    if reread:
        kept, fresh = np.searchsorted(matrix.chunks, min(reread)), np.searchsorted(chunks, min(reread))
    else:
        kept, fresh = len(matrix.chunks), len(chunks)

    # Before that point rows can only have disappeared, alone or with their chunk.
    still = np.zeros((kept, 128), np.uint8)
    still[np.searchsorted(matrix.chunks, chunks[:fresh])] = valid[:fresh]
    if (still & ~matrix.valid[:kept]).any():
        return None
    holes = np.flatnonzero((still != matrix.stored[:kept]).any(axis=1))
    before = np.unpackbits(matrix.stored[holes], axis=1, bitorder="little")[:, ::-1]
    after = np.unpackbits(still[holes], axis=1, bitorder="little")[:, ::-1]
    places = matrix.starts[holes, None] + np.cumsum(before, axis=1, dtype=np.int64) - 1
    dead = places[before > after]
    starts = np.concatenate((matrix.starts[: kept + 1], matrix.starts[kept] + np.cumsum(counts[fresh:])))
    if starts[-1] > len(matrix.rowids) or len(dead) > _SPARE_ROWS:
        return None

    matrix.chunks = np.concatenate((matrix.chunks[:kept], chunks[fresh:]))
    matrix.stored = np.concatenate((matrix.stored[:kept], valid[fresh:]))
    matrix.valid = np.concatenate((still, valid[fresh:]))
    matrix.starts, matrix.dead = starts, dead
    matrix.live, matrix.mark = int(counts.sum()), mark
    return _read_rows(conn, matrix, int(kept))


def _identity(conn: apsw.Connection) -> tuple[str, int, int]:
    filename = conn.filename
    if not filename:
        raise _Unavailable("file")
    path = Path(filename)
    stat = path.lstat()
    identity = (stat.st_dev, stat.st_ino)
    if not _source_matches(conn, path, identity):
        raise _Unavailable("file")
    return filename, *identity


@dataclass(frozen=True)
class _Snapshot:
    matrix: _Matrix
    identity: tuple[str, int, int]
    thread: threading.Thread
    reader: weakref.ReferenceType
    version: int

    def use(self, conn: apsw.Connection, identity: tuple[str, int, int], version: int) -> str:
        """How far this matrix still serves the pinned view: reuse, refresh or load."""
        if self.identity != identity or self.thread is not threading.current_thread():
            return "load"
        owner = self.reader()
        if owner is conn:
            return "reuse" if self.version == version else "refresh"
        # The helper rotates through a FIFO of stores with thread-local
        # readers. A fresh read on the previous idle reader AFTER this one
        # pinned its view proves no commit intervened between the two views.
        # Never compare two connections' data_version numbers or borrow a
        # different thread's connection. A busy witness costs a refresh. Only a
        # living one proves the path still means the file the matrix came from:
        # its open handle keeps the inode number from being given out again.
        try:
            if owner is None or _identity(owner) != identity:
                return "load"
            idle = not owner.in_transaction and owner.txn_state("main") == apsw.SQLITE_TXN_NONE
            return "reuse" if idle and owner.pragma("data_version") == self.version else "refresh"
        except (_Unavailable, OSError, apsw.BusyError, apsw.LockedError, apsw.ConnectionClosedError, apsw.IOError):
            # Only the previous reader failed. Rebuild on the pinned current
            # view instead of letting a stale witness force MATCH indefinitely.
            return "load"


_snapshot: _Snapshot | None = None
_scan_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None  # guarded by _scan_lock


# Bound the count before doing any random lookups on the vec0 shadow table.
_SELECTED_LIMIT = 20_000
_TAG_DATE_BUDGET_MS = 100


def _selected_rows(
    conn: apsw.Connection, table: str, chunk_id: str, where: str, params: list, limit: int
) -> list[tuple[int, int, int]] | None:
    """Where the fingerprints of these notes are, or None if there are too many notes to look up."""
    probe = f"SELECT 1 FROM {table} WHERE {where} LIMIT 1 OFFSET ?"
    if conn.execute(probe, (*params, limit)).fetchone() is not None:
        return None
    sql = f"""
        SELECT m.rowid, m.chunk_id, m.chunk_offset FROM {table}
        CROSS JOIN main.chunk_vectors_binary_rowids m ON m.id = {chunk_id}
        WHERE {where}
    """
    return list(conn.execute(sql, params))


def _tag_rows(conn: apsw.Connection, tag: str, limit: int | None = None) -> list[tuple[int, int, int]] | None:
    return _selected_rows(conn, "chunk_tags t", "t.chunk_id", "t.tag = ?", [tag], limit or _SELECTED_LIMIT)


def _date_rows(
    conn: apsw.Connection, created: tuple[str | None, str | None], limit: int | None = None
) -> list[tuple[int, int, int]] | None:
    clauses, params = created_between("c.created_at", *created, indexed=True)
    return _selected_rows(conn, "chunks c", "c.id", " AND ".join(clauses), params, limit or _SELECTED_LIMIT)


def _tag_date_rows(
    conn: apsw.Connection, tag: str, created: tuple[str | None, str | None]
) -> list[tuple[int, int, int]] | None:
    """One deadline for both driving probes, the overlap probe and the vector mappings."""
    deadline = monotonic() + _TAG_DATE_BUDGET_MS / 1000
    return _within_budget(conn, deadline, lambda: _probe_tag_date_rows(conn, tag, created), "tagDateTimeout")


def _within_budget(conn: apsw.Connection, deadline: float, work: Callable, timeout: str | None = None):
    expired = False

    def progress() -> bool:
        nonlocal expired
        expired = monotonic() >= deadline
        return expired

    # Keep any caller's progress handler installed. Only consume our own interrupt.
    handler = object()
    conn.set_progress_handler(progress, 1000, id=handler)
    try:
        rows = work()
        if not progress():
            return rows
    except apsw.InterruptError:
        if not expired:
            raise
    finally:
        conn.set_progress_handler(None, id=handler)
    if timeout:
        search_profile.observation(timeout, 1)
    return None


def _probe_tag_date_rows(
    conn: apsw.Connection, tag: str, created: tuple[str | None, str | None], limit: int | None = None
) -> list[tuple[int, int, int]] | None:
    """Bound the ordinary driving set. The final look can probe a sparse overlap until its deadline."""
    clauses, params = created_between("c.created_at", *created, indexed=True)
    dates = " AND ".join(clauses)
    # Allow two selection windows of indexed probes, still at most one of vector lookups.
    budget = 2 * (limit or _SELECTED_LIMIT)
    if conn.execute(f"SELECT 1 FROM chunks c WHERE {dates} LIMIT 1 OFFSET ?", (*params, budget)).fetchone() is None:
        table = "chunks c CROSS JOIN chunk_tags t ON t.chunk_id = c.id"
    elif conn.execute("SELECT 1 FROM chunk_tags WHERE tag = ? LIMIT 1 OFFSET ?", (tag, budget)).fetchone() is None:
        table = "chunk_tags t CROSS JOIN chunks c ON c.id = t.chunk_id"
    elif limit is not None:
        table = "chunks c JOIN chunk_tags t ON t.chunk_id = c.id"
    else:
        return None
    return _selected_rows(conn, table, "c.id", f"t.tag = ? AND {dates}", [tag, *params], limit or _SELECTED_LIMIT)


def _search(
    conn: apsw.Connection,
    raw_query: bytes,
    lookup: _Lookup,
    tag: str | None,
    created: tuple[str | None, str | None],
    n_results: int | None,
    page_size: int | None,
) -> tuple[list[tuple], bool, bool]:
    global _snapshot
    if (
        conn is None
        or sys.byteorder != "little"
        or not conn.readonly("main")
        or conn.in_transaction
        or conn.txn_state("main") != apsw.SQLITE_TXN_NONE
    ):
        raise _Unavailable("reader")

    # Leave one SELECT positioned on a row to keep SQLite's implicit read
    # transaction open through the metadata join and any retry. Closing just
    # our cursor releases it on every exit, without BEGIN/COMMIT/ROLLBACK.
    pin = conn.cursor()
    try:
        pin.execute("SELECT rootpage FROM main.sqlite_schema LIMIT 1")
        if conn.txn_state("main") != apsw.SQLITE_TXN_READ:
            raise _Unavailable("snapshot")
        identity = _identity(conn)
        version = conn.pragma("data_version")
        if not isinstance(version, int) or conn.execute("SELECT vec_version()").fetchone()[0] not in _SUPPORTED:
            raise _Unavailable("version")
        query = conn.execute("SELECT vec_quantize_binary(?)", (raw_query,)).fetchone()[0]
        state = _snapshot.use(conn, identity, version) if _snapshot is not None else "load"
        matrix, rows_read = _snapshot.matrix if state != "load" else None, 0
        if state != "reuse":
            # A refresh writes into the matrix, so a failed one must leave none behind.
            _snapshot = None
            changed = _refresh(conn, matrix) if matrix is not None else None
            if changed is None:
                matrix = None  # release the old matrix before allocating its replacement
                matrix = _load(conn)
                changed = matrix.live
            rows_read = changed

        def selection(limit: int | None = None):
            # One of the two is enough: the caller's SQL still applies every filter.
            rows = _tag_rows(conn, tag, limit) if tag else None
            if rows is None and any(created):
                rows = _date_rows(conn, created, limit)
                if rows is None and tag and limit is None:
                    return _tag_date_rows(conn, tag, created)
            return rows

        def exact(selected):
            global _snapshot
            try:
                ids, distances = matrix.nearest_in(query, selected)
            except _Unavailable:
                _snapshot = None  # Read all again next time, as below.
                raise
            ranked = json.dumps(list(zip(ids.tolist(), distances.tolist())))
            return lookup(lambda _k: ranked, True)

        looked = 0

        def candidates(k: int, skip: int = 0) -> str:
            global _snapshot
            nonlocal looked
            looked = k
            winners = matrix.nearest(query, k, skip) if skip else matrix.nearest(query, k)
            # A broken shadow mapping must not look like a legitimate filter
            # miss. Check just the K rowid probes, before applying predicates.
            count = conn.execute(
                """
                SELECT count(m.id) FROM json_each(?) j CROSS JOIN main.chunk_vectors_binary_rowids m
                ON m.rowid = (j.value ->> 0)
            """,
                (winners,),
            ).fetchone()[0]
            if count != min(k, matrix.live) - skip:
                _snapshot = None  # a refresh would trust the rest of this matrix, so read it all again
                raise _Unavailable("mapping")
            return winners

        rows = selection()
        found, retried = lookup(candidates) if rows is None else exact(rows)
        complete = rows is not None or not (tag or any(created)) or looked >= matrix.live
        # A hybrid search asks for a larger reranking pool. Leave it intact if
        # the requested page was already filled by the ordinary looks.
        if not complete and n_results is not None and len(found) < (page_size or n_results) and looked < _WIDE_K:
            prefix = looked

            def last_look():
                selected = selection(_LAST_LIMIT)
                if selected is not None:
                    return exact(selected)[0], True  # Replace the prefix, which is already in this ranking.
                if not any(created):
                    return None  # Scattered tag probes across the wide prefix routinely time out.
                extra = lookup(lambda _k: candidates(_WIDE_K, prefix), remaining=n_results - len(found))[0]
                return found + extra, looked >= matrix.live

            def sparse_overlap():
                selected = _probe_tag_date_rows(conn, tag, created, _LAST_LIMIT)
                return exact(selected)[0] if selected is not None else None

            deadline = monotonic() + _WIDE_BUDGET_MS / 1000
            result = _within_budget(conn, deadline, last_look)
            if result is not None:
                found, complete = result
                # Both sets were large. Spend only the remaining time on their
                # intersection, keeping the wide results if the join times out.
                still_short = not complete and len(found) < (page_size or n_results)
                if still_short and tag and any(created) and monotonic() < deadline:
                    matches = _within_budget(conn, deadline, sparse_overlap)
                    if matches is not None:
                        found, complete = matches, True
            retried = True
        if conn.txn_state("main") != apsw.SQLITE_TXN_READ or _identity(conn) != identity:
            raise _Unavailable("snapshot")
        _snapshot = _Snapshot(matrix, identity, threading.current_thread(), weakref.ref(conn), version)
        # BrainBar and the latency bench know only these two words.
        search_profile.observation("flat", "reuse" if state == "reuse" else "load")
        search_profile.observation("flatRows", rows_read)
        # Global candidates are ordered. Once filled, the answer cannot improve beyond this prefix.
        return found, retried, complete or (n_results is not None and len(found) >= n_results)
    finally:
        pin.close()


# RuntimeError: a scan thread could not be started.
_FAILURES = (
    apsw.SQLError,
    OSError,
    MemoryError,
    ValueError,
    TypeError,
    OverflowError,
    AttributeError,
    RuntimeError,
)


def search(
    cursor: apsw.Cursor,
    raw_query: bytes,
    lookup: _Lookup,
    *,
    tag: str | None = None,
    created: tuple[str | None, str | None] = (None, None),
    n_results: int | None = None,
    page_size: int | None = None,
) -> tuple[list[tuple], bool, bool]:
    """The rows, whether they took a retry, and whether the flat scan covered the requested tag or dates.

    Use one process-wide scan slot. Contending readers run native MATCH immediately.
    """
    if len(raw_query) != _WIDTH * 8 * 4:
        # Only float32[1024] is eligible. Preserve vec0's own input errors.
        return *lookup(None), False
    reason = "busy"
    if _scan_lock.acquire(blocking=False):
        try:
            return _search(cursor.get_connection(), raw_query, lookup, tag, created, n_results, page_size)
        except _Unavailable as exc:
            reason = str(exc)
        except _FAILURES as exc:
            reason = type(exc).__name__
        finally:
            _scan_lock.release()
    search_profile.observation("flatFallback", reason)
    _logger.warning("Flat binary scan unavailable (%s), using sqlite-vec MATCH", reason)
    return *lookup(None), False
