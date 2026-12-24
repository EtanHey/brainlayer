"""A single bounded, read-only mirror of vec0 binary chunks for the BrainBar helper."""

from __future__ import annotations

import json
import logging
import sys
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import apsw
import numpy as np

from . import search_profile
from .readonly_snapshot import _source_matches

_logger = logging.getLogger(__name__)
_WIDTH = 128  # BIT[1024]
_MAX_ROWS = 2_621_440  # 340 MiB including int64 rowids, about 259 MiB at 2M rows
_BLOCK = 16_384
_SUPPORTED = {"v0.1.6", "v0.1.9"}
_SCHEMA = "CREATE VIRTUAL TABLE chunk_vectors_binary USING vec0(chunk_id TEXT PRIMARY KEY, embedding BIT[1024])"
_Lookup = Callable[[Callable[[int], str] | None], tuple[list[tuple], bool]]


class _Unavailable(Exception):
    """Only constant, query-independent reason codes may be reported."""


def _hamming(block: np.ndarray, query: np.ndarray) -> np.ndarray:
    scratch = np.bitwise_xor(block, query)
    if hasattr(np, "bitwise_count"):
        np.bitwise_count(scratch, out=scratch)
        return scratch.sum(axis=1, dtype=np.uint16)
    # On NumPy 1.x sum pairs, nibbles and bytes
    # in parallel, then collect each 64-bit word's count in its high byte.
    words = scratch.view(np.uint64)
    words -= (words >> 1) & np.uint64(0x5555555555555555)
    mask = np.uint64(0x3333333333333333)
    words[:] = (words & mask) + ((words >> 2) & mask)
    words[:] = (words + (words >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    words *= np.uint64(0x0101010101010101)
    return (words >> 56).sum(axis=1, dtype=np.uint16)


@dataclass(frozen=True)
class _Matrix:
    vectors: np.ndarray
    rowids: np.ndarray

    def nearest(self, query: bytes, k: int) -> str:
        if len(query) != _WIDTH or not 0 < k <= 4096:
            raise _Unavailable("dimensions")
        q = np.frombuffer(query, np.uint8)
        distances = np.empty(len(self.rowids), np.uint16)
        for i in range(0, len(distances), _BLOCK):
            distances[i : i + _BLOCK] = _hamming(self.vectors[i : i + _BLOCK], q)

        # The distance array and its partition copy cost at most 5 MiB each.
        # A corpus-wide tie must not materialize millions of int64 offsets.
        if k < len(distances):
            cutoff = np.partition(distances, k - 1)[k - 1]
            better = np.flatnonzero(distances < cutoff)
            take = np.empty(k, dtype=np.intp)
            pos = len(better)
            take[:pos] = better
            for i in range(0, len(distances), _BLOCK):
                tied = np.flatnonzero(distances[i : i + _BLOCK] == cutoff)[: k - pos]
                take[pos : pos + len(tied)] = i + tied
                pos += len(tied)
                if pos == k:
                    break
        else:
            take = np.arange(len(distances))
        take = take[np.argsort(distances[take], kind="stable")]
        return json.dumps(list(zip(self.rowids[take].tolist(), distances[take].tolist())))


def _load(conn: apsw.Connection) -> _Matrix:
    schema = conn.execute("SELECT sql FROM main.sqlite_schema WHERE name='chunk_vectors_binary'").fetchone()
    if not schema or "".join(schema[0].lower().split()) != "".join(_SCHEMA.lower().split()):
        raise _Unavailable("schema")

    # The default vec0 layout uses 1024 slots. Bound BLOB sizes before they
    # cross into Python, including on a damaged or incompatible shadow table.
    n = slots_read = 0
    for (valid,) in conn.execute("""
        SELECT CASE WHEN length(validity)=128 THEN validity END
        FROM main.chunk_vectors_binary_chunks
    """):
        if not isinstance(valid, bytes):
            raise _Unavailable("validity")
        n += int.from_bytes(valid, "little").bit_count()
        slots_read += 1024
        if n > _MAX_ROWS or slots_read > 2 * _MAX_ROWS:
            raise _Unavailable("capacity")

    vectors = np.empty((n, _WIDTH), dtype=np.uint8)
    rowids = np.empty(n, dtype=np.int64)
    pos = 0
    for valid, ids, blob in conn.execute("""
        SELECT c.validity, CASE WHEN length(c.rowids)=8192 THEN c.rowids END,
               CASE WHEN length(b.vectors)=131072 THEN b.vectors END
        FROM main.chunk_vectors_binary_chunks c
        LEFT JOIN main.chunk_vectors_binary_vector_chunks00 b ON b.rowid=c.chunk_id
        ORDER BY c.chunk_id
    """):
        if not isinstance(ids, bytes) or not isinstance(blob, bytes):
            raise _Unavailable("layout")
        # vec0 keeps the earlier chunk on equal distance, but within a
        # chunk its minimum scan prefers the LAST valid slot on equality.
        slots = np.flatnonzero(np.unpackbits(np.frombuffer(valid, np.uint8), bitorder="little"))[::-1]
        end = pos + len(slots)
        vectors[pos:end] = np.frombuffer(blob, np.uint8).reshape(1024, _WIDTH)[slots]
        rowids[pos:end] = np.frombuffer(ids, "<i8")[slots]
        pos = end
    if pos != n:
        raise _Unavailable("row_count")
    return _Matrix(vectors, rowids)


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

    def matches(self, conn: apsw.Connection, identity: tuple[str, int, int], version: int) -> bool:
        if self.identity != identity or self.thread is not threading.current_thread():
            return False
        owner = self.reader()
        if owner is conn:
            return self.version == version
        # The helper rotates through a FIFO of stores with thread-local
        # readers. A fresh read on the previous idle reader AFTER this one
        # pinned its view proves no commit intervened between the two views.
        # Never compare two connections' data_version numbers or borrow a
        # different thread's connection. A dead or busy witness costs a load.
        try:
            return (
                owner is not None
                and not owner.in_transaction
                and owner.txn_state("main") == apsw.SQLITE_TXN_NONE
                and _identity(owner) == identity
                and owner.pragma("data_version") == self.version
            )
        except (_Unavailable, OSError, apsw.BusyError, apsw.LockedError, apsw.ConnectionClosedError, apsw.IOError):
            # Only the previous reader failed. Rebuild on the pinned current
            # view instead of letting a stale witness force MATCH indefinitely.
            return False


_snapshot: _Snapshot | None = None
_scan_lock = threading.Lock()


def _search(conn: apsw.Connection, raw_query: bytes, lookup: _Lookup) -> tuple[list[tuple], bool]:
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
        reuse = _snapshot is not None and _snapshot.matches(conn, identity, version)
        if not reuse:
            _snapshot = None  # release the old matrix before allocating its replacement
            matrix = _load(conn)
        else:
            matrix = _snapshot.matrix

        def candidates(k: int) -> str:
            winners = matrix.nearest(query, k)
            # A broken shadow mapping must not look like a legitimate filter
            # miss. Check just the K rowid probes, before applying predicates.
            count = conn.execute(
                """
                SELECT count(m.id) FROM json_each(?) j CROSS JOIN main.chunk_vectors_binary_rowids m
                ON m.rowid = (j.value ->> 0)
            """,
                (winners,),
            ).fetchone()[0]
            if count != min(k, len(matrix.rowids)):
                raise _Unavailable("mapping")
            return winners

        result = lookup(candidates)
        if conn.txn_state("main") != apsw.SQLITE_TXN_READ or _identity(conn) != identity:
            raise _Unavailable("snapshot")
        _snapshot = _Snapshot(matrix, identity, threading.current_thread(), weakref.ref(conn), version)
        search_profile.observation("flat", "reuse" if reuse else "load")
        return result
    finally:
        pin.close()


def search(cursor: apsw.Cursor, raw_query: bytes, lookup: _Lookup) -> tuple[list[tuple], bool]:
    """Use one process-wide scan slot. Contending readers run native MATCH immediately."""
    if len(raw_query) != _WIDTH * 8 * 4:
        # Only float32[1024] is eligible. Preserve vec0's own input errors.
        return lookup(None)
    reason = "busy"
    if _scan_lock.acquire(blocking=False):
        try:
            return _search(cursor.get_connection(), raw_query, lookup)
        except _Unavailable as exc:
            reason = str(exc)
        except (apsw.SQLError, OSError, MemoryError, ValueError, TypeError, OverflowError, AttributeError) as exc:
            reason = type(exc).__name__
        finally:
            _scan_lock.release()
    search_profile.observation("flatFallback", reason)
    _logger.warning("Flat binary scan unavailable (%s), using sqlite-vec MATCH", reason)
    return lookup(None)
