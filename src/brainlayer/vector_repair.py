"""Find and repair stored vectors that the indexing model did not write.

Two one-off scripts from early 2026 wrote BAAI/bge-m3 vectors over part of the store. They have the
same length as today's vectors, so nothing failed, but vector search cannot find those notes.
`reembed-backfill` fills missing vectors only and never looks at a vector that exists.

The test is cheap and needs no model. Every vector of the indexing model points roughly the same
way: its cosine with a fixed reference direction is 0.35 or more, while another model's is about 0.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import os
import shutil
import sqlite3
import stat
import time
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple, Sequence

import apsw

from .embeddings import DEFAULT_MODEL, EMBEDDING_DIM, embedding_input
from .readonly_snapshot import _source_matches

# Mean direction of 64 made-up sentences under REFERENCE_MODEL, as int8. The sentences live in
# tests/test_vector_repair.py, which recomputes this when the model is available.
REFERENCE_MODEL = "BAAI/bge-large-en-v1.5"
_REFERENCE_B64 = (
    "+gL4BOj7DAETExUBAvLr+PMB9AsN/efz8Q3/9Rwa/gQA9gf2B/oA7gf5Cujm7PX6E+3/BAXvAgX4/OoMGAII4wII9vj7+vwK8fPz"
    "BwQH9R4JBgf38v4NFAgB/Bn7/gwT8QX/+wsMBQ/rCPz57/wGBQj1+RMFEfkAFgII9Pj19R7xAPr8+QkE+A0HBfIDAAUo+gABCfAN"
    "7v4L//z3+/wFBPQU+gz3BvTy+vMRCPj1GRgK/w8L9PkJEgQDCfv9+wIC9hb+/fECEOfxCfgO6/MVEfUDDfzq/gT8BQ0A/fIPAAIH"
    "B/8b+/n0DAITC/kWEP38AQkOCAUPB/YDB/gODgT9BgoX8/MFCP33B/wACffx9vXt9e77D+od9gj79R0LC/wMDA719f399/UDBPbr"
    "/vj98/0N+fcSDvIa9gfmDw377/EB9AD8+gUA5Qv0/PjvBv/9/fb6DxH4/gv5BQbq+P35CwEPDhX29AMKDwUC+ffqAwcW+Ar2+wT2"
    "9RUDDvII9gAO/vv4/fME/f4N9frmDwkKBQr5Awz2++QQ/f7wAAYD+vXzCgf+7Oz6CwjnAvcMCgD3APLuEhvzA+8HDOn9+wwMCwIG"
    "Eu0Z8v/wA/kO9w37/P35FBD6Cgz2Bgb9DPQLBfQE8BH//PTvBwX6FQ0KBfbzAfHzCQcH8vcI/fXr9f4H+QkCCAwMDAX/Dw3f6/76"
    "FgT57+P/9/Hv7v4BEP/58Q349QP5/ijzAAD+CgP48wX8CAX1EvcE+QLr8AXvBvMLEwPz9OzyA/kF9vgN+w0iAQLgARH1+AL39/P4"
    "9foO8R366e4ND/oO/voF9AT6Ff7vHxPs7Pf9+/gAA/4MCf8M+P/z9hnoA/T+/v8aBwQECx37AhTz6fT8/QfzBgoJ/u718fr1+fkJ"
    "+gHxD+8D9/303ujx+QTv8/gUAPUH9AYL9hIK/Af2BPj4B/L79O30Bf39Afv8GwAI+AAOBwcB/QANAgUK8AcA/QISBPsQ7/YI4e4A"
    "/wH47wAN+gYJEBf3+gQT8OYDCAkC7QwCBhIF6xL0/PwI//ztEA8BDwgH/PQCGA4P/wQI8/sEAwD8+QLzAQf0+gn6F/cE+fURF+kH"
    "Df0CEgsD8P0DB/j48QYC+AL89/IF5QEUAfUIEAL+HgQQFPf1BvD4AvYDAeX8BPTxDg/1AREWBuwC9Qv3CfHy+fH4//PyFwsIDPEF"
    "Cxb2DgX+A/UF/fYE/vL3CA0B9urx5ALsFgQBEO5/DAz/ChQB+wL0D/wABPsF7AES7fj//xwADRHr9/IM6Q329A7/+P/1/hD+9QQQ"
    "AAoa9BAIGgPtCAz7CPsFBfoQ8f8GBPXrBgH/Ag0H8xQP9P/zAPoRD/Lx8gcLDgAHBw=="
)
FLOAT_CUT = 0.2
BINARY_CUT = 0.165
# `run --apply` refuses when the census lists more of the store than this. The leftover this was
# built for is well below it; a changed indexing model would list nearly everything.
MASS_CHANGE_SHARE = 0.15
# One text the model cannot embed is skipped. This many in a row means the model is wrong.
MAX_REJECTED_IN_A_ROW = 64
_SLOTS = 1024  # vec0's default chunk size
_FLOAT_BYTES = EMBEDDING_DIM * 4
_BINARY_BYTES = EMBEDDING_DIM // 8
_FREE_FLOOR_BYTES = 2 * 1024**3
_NOTE_BYTES = 5 * 1024  # one note's undo data, and about what its write adds to the WAL
_FILE_FORMAT = "3"
_WINDOW = 256  # vec0 chunks of sign bits held at a time while two tables are compared
# The active-row contract of VectorStore._insert_current_chunk_vector, minus doctor's round-trip
# probes, which carry random vectors on purpose.
_ACTIVE = (
    "COALESCE(c.content, '') != '' AND COALESCE(c.source, '') != 'doctor' "
    "AND c.archived_at IS NULL AND c.superseded_by IS NULL AND c.aggregated_into IS NULL"
)
_BUSY = (apsw.BusyError, apsw.LockedError)


class VectorRepairError(RuntimeError):
    """The repair refused to continue; the store is consistent."""


# ── The door that let it happen ─────────────────────────────────────


def refuse_foreign_model(model_name: str, conn: Any | None = None) -> None:
    """Refuse to write `model_name` vectors into a store indexed with another model.

    With `conn`, only a real store (vec0 tables) is refused, so a scratch table stays usable.
    """
    if model_name == DEFAULT_MODEL:
        return
    if conn is not None:
        row = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'chunk_vectors'").fetchone()
        if row is None or "vec0" not in str(row[0]).lower():
            return
    raise VectorRepairError(
        f"refusing to write {model_name} vectors: this store is indexed with {DEFAULT_MODEL}, and "
        "vectors from two models in one table cannot be compared"
    )


def refuse_foreign_store(model_name: str, db_path: str | Path) -> None:
    """The same refusal before anything opens the store for writing.

    It leaves no trace on a refused store and creates nothing at a mistyped path. A store it cannot
    read this way is left to the caller's own check on its connection.
    """
    path = Path(db_path).resolve()
    if not path.is_file():
        raise VectorRepairError("store not found")
    flags = apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI
    try:
        # immutable: no journal, no -shm file, no locks.
        with closing(apsw.Connection(path.as_uri() + "?immutable=1", flags=flags)) as conn:
            refuse_foreign_model(model_name, conn)
    except apsw.Error:
        return


# ── The test ────────────────────────────────────────────────────────


def reference_direction():
    import numpy as np

    if REFERENCE_MODEL != DEFAULT_MODEL:
        raise VectorRepairError(f"the reference direction is for {REFERENCE_MODEL}, not {DEFAULT_MODEL}")
    raw = np.frombuffer(base64.b64decode(_REFERENCE_B64), np.int8).astype(np.float32)
    return raw / np.linalg.norm(raw)


def float_scores(matrix):
    """Cosine with the reference direction; a zero or non-finite vector scores 0."""
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1)
    scores = (matrix @ reference_direction()) / np.where(norms > 0, norms, 1)
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def binary_scores(bits):
    """The same test on sign bits: 1 = every sign agrees, about 0 = unrelated."""
    import numpy as np

    popcount = np.array([bin(value).count("1") for value in range(256)], np.uint8)
    reference = np.packbits(reference_direction() > 0, bitorder="little")
    return 1 - 2 * popcount[bits ^ reference].sum(axis=1, dtype=np.int32) / EMBEDDING_DIM


def _is_foreign(blob: bytes) -> bool:
    import numpy as np

    return bool(float_scores(np.frombuffer(blob, np.float32).reshape(1, -1))[0] < FLOAT_CUT)


def _bits_foreign(bits: bytes) -> bool:
    import numpy as np

    return bool(binary_scores(np.frombuffer(bits, np.uint8).reshape(1, -1))[0] < BINARY_CUT)


def _sign_bits(vector: bytes) -> bytes:
    """The bits sqlite-vec's vec_quantize_binary gives for this float vector."""
    import numpy as np

    return np.packbits(np.frombuffer(vector, np.float32) > 0, bitorder="little").tobytes()


def matches_model(vector: Sequence[float]) -> bool:
    """Could the indexing model have written this vector? For doors that import finished vectors."""
    import numpy as np

    array = np.asarray(vector, np.float32)
    return array.shape == (EMBEDDING_DIM,) and not _is_foreign(array.tobytes())


# ── What one note has stored, and what is wrong with it ─────────────


class Stored(NamedTuple):
    """Both vectors of a note (None = no row) and their sqlite-vec row ids.

    sqlite-vec never reuses a row id, so a row that someone deleted and inserted again is another row
    even when its bytes are the same.
    """

    vector: bytes | None
    bits: bytes | None
    vector_rowid: int | None
    bits_rowid: int | None

    @property
    def pair(self) -> tuple[bytes | None, bytes | None]:
        return self.vector, self.bits


class Note(NamedTuple):
    """One note at one moment. `text` is None unless the note is active and has text."""

    exists: bool
    text: str | None
    now: Stored


DAMAGE_KINDS = ("foreign_float", "wrong_binary", "missing_float", "missing_binary")


def damage(now: Stored, has_binary: bool) -> str | None:
    """What is wrong with a note's pair, or None. No vector at all is `reembed-backfill`'s job."""
    if now.vector is None:
        return None if now.bits is None else "missing_float"
    if _is_foreign(now.vector):
        return "foreign_float"
    if not has_binary:
        return None
    if now.bits is None:
        return "missing_binary"
    if now.bits != _sign_bits(now.vector) or _bits_foreign(now.bits):
        return "wrong_binary"
    return None


def _has_table(conn: Any, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def _pages(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _marks(items: Sequence[Any]) -> str:
    return ",".join("?" * len(items))


# ── Scanning whole tables ───────────────────────────────────────────


def _table_vectors(conn: Any, table: str, page: int) -> Iterator[tuple[Any, Any]]:
    """(row ids, vectors) per vec0 chunk. Pages keep each read transaction short."""
    import numpy as np

    is_float = table == "chunk_vectors"
    width = _FLOAT_BYTES if is_float else _BINARY_BYTES
    chunk_ids = [row[0] for row in conn.execute(f"SELECT chunk_id FROM {table}_chunks ORDER BY chunk_id")]
    for window in _pages(chunk_ids, page):
        rows = conn.execute(
            f"SELECT c.validity, c.rowids, v.vectors FROM {table}_chunks c "
            f"LEFT JOIN {table}_vector_chunks00 v ON v.rowid = c.chunk_id WHERE c.chunk_id BETWEEN ? AND ?",
            (window[0], window[-1]),
        )
        for validity, rowids, vectors in rows:
            sizes = (len(validity or b""), len(rowids or b""), len(vectors or b""))
            if sizes != (_SLOTS // 8, _SLOTS * 8, _SLOTS * width):
                raise VectorRepairError(f"unsupported {table} layout")
            used = np.unpackbits(np.frombuffer(validity, np.uint8), bitorder="little").astype(bool)
            matrix = np.frombuffer(vectors, np.float32 if is_float else np.uint8).reshape(_SLOTS, -1)
            yield np.frombuffer(rowids, np.int64)[used], matrix[used]


def _good_floats(conn: Any) -> Iterator[tuple[Any, Any]]:
    """(row ids, sign bits) of the float vectors that pass, up to _WINDOW table chunks at a time."""
    import numpy as np

    ids, signs = [], []
    for rowids, matrix in _table_vectors(conn, "chunk_vectors", 32):
        passed = float_scores(matrix) >= FLOAT_CUT
        ids.append(rowids[passed])
        signs.append(np.packbits(matrix[passed] > 0, axis=1, bitorder="little"))
        if len(ids) == _WINDOW:
            yield np.concatenate(ids), np.concatenate(signs)
            ids, signs = [], []
    if ids:
        yield np.concatenate(ids), np.concatenate(signs)


def _find(wanted: Any, sorted_ids: Any) -> tuple[Any, Any]:
    """(which of `wanted` occur in `sorted_ids`, where those are)."""
    import numpy as np

    at = np.searchsorted(sorted_ids, wanted)
    found = at < len(sorted_ids)
    found[found] = sorted_ids[at[found]] == wanted[found]
    return found, at[found]


def _suspects(conn: Any, has_binary: bool) -> tuple[int, list[str]]:
    """(float vectors stored, chunk ids not proven good). Callers look at each of those again.

    A pair is good when both vectors pass and every sign bit agrees. The bits are compared as they
    are, not hashed. Memory stays bounded: one window of sign bits (about 34 MB) at a time, with one
    pass over the small binary table for each.
    """
    import numpy as np

    if not has_binary:
        rowids = np.array([row[0] for row in conn.execute("SELECT rowid FROM chunk_vectors_rowids")], np.int64)
        pairs = np.stack([rowids, rowids], axis=1)
    else:
        joined = conn.execute(
            "SELECT f.rowid, COALESCE(b.rowid, -1) FROM chunk_vectors_rowids f "
            "LEFT JOIN chunk_vectors_binary_rowids b ON b.id = f.id"
        )
        pairs = np.fromiter((value for row in joined for value in row), np.int64).reshape(-1, 2)
    pairs = pairs[np.argsort(pairs[:, 0])]
    good = np.zeros(len(pairs), bool)
    for rowids, signs in _good_floats(conn):
        found, at = _find(rowids, pairs[:, 0])
        if not has_binary:
            good[at] = True
            continue
        signs, bits_ids = signs[found], pairs[at, 1]
        order = np.argsort(bits_ids)
        for ids, bits in _table_vectors(conn, "chunk_vectors_binary", 200):
            here, where = _find(ids, bits_ids[order])
            mine, bits = order[where], bits[here]
            same = (bits == signs[mine]).all(axis=1) & (binary_scores(bits) >= BINARY_CUT)
            good[at[mine[same]]] = True

    suspects: list[str] = []
    if has_binary:
        without_float = conn.execute(
            "SELECT b.id FROM chunk_vectors_binary_rowids b "
            "LEFT JOIN chunk_vectors_rowids f ON f.id = b.id WHERE f.rowid IS NULL"
        )
        suspects.extend(row[0] for row in without_float)
    for page in _pages(pairs[~good, 0].tolist(), 500):
        found = conn.execute(f"SELECT id FROM chunk_vectors_rowids WHERE rowid IN ({_marks(page)})", tuple(page))
        suspects.extend(row[0] for row in found)
    return len(pairs), suspects


def count_foreign_vectors(conn: Any) -> dict[str, int] | None:
    """Doctor's cheap check: active notes whose BINARY vector fails the test (1/32 of the float data).

    A foreign float vector beside good bits, a mismatched pair and a missing row need `check`.
    None = this store has no binary table.
    """
    if not _has_table(conn, "chunk_vectors_binary"):
        return None
    total, bad = 0, []
    for rowids, bits in _table_vectors(conn, "chunk_vectors_binary", 200):
        total += len(rowids)
        bad.extend(rowids[binary_scores(bits) < BINARY_CUT].tolist())
    foreign = 0
    for page in _pages(bad, 500):
        foreign += conn.execute(
            "SELECT COUNT(*) FROM chunk_vectors_binary_rowids r JOIN chunks c ON c.id = r.id "
            f"WHERE r.rowid IN ({_marks(page)}) AND {_ACTIVE}",
            tuple(page),
        ).fetchone()[0]
    return {"vectors": total, "foreign": foreign}


# ── The store ───────────────────────────────────────────────────────


class _Store:
    """One store file, opened plainly: opening VectorStore for writing runs its schema setup."""

    def __init__(self, db_path: str | Path, *, write: bool) -> None:
        import sqlite_vec

        from .vector_store import skip_connection_hooks

        self.path = Path(db_path).resolve()
        if not self.path.is_file():
            raise VectorRepairError("store not found")
        info = self.path.stat()
        self._file = (info.st_dev, info.st_ino)
        flags = apsw.SQLITE_OPEN_READWRITE if write else apsw.SQLITE_OPEN_READONLY
        # Those hooks can add statistics tables or change the journal mode just by opening the store.
        with skip_connection_hooks("connection_optimize", "connection_wal", "connection_busy_timeout"):
            self.conn = apsw.Connection(str(self.path), flags=flags)
        try:
            self.conn.setbusytimeout(5000)
            self.conn.enableloadextension(True)
            self.conn.loadextension(sqlite_vec.loadable_path())
            self.conn.enableloadextension(False)
            self._layout = self._read_layout()
            self.refuse_if_changed()
            if not _has_table(self.conn, "chunk_vectors_rowids"):
                raise VectorRepairError("this is not a BrainLayer store with vectors")
            self.has_binary = "chunk_vectors_binary" in self._layout
        except BaseException:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()

    def _read_layout(self) -> dict[str, str]:
        return dict(
            self.conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE name IN ('chunk_vectors', 'chunk_vectors_binary')"
            )
        )

    def refuse_if_changed(self) -> None:
        """Stop when the file or its vector tables are not the ones this command opened.

        Writes to a file that no longer has this name would be lost. A binary table that another
        program just made would be left out of the pair.
        """
        if not _source_matches(self.conn, self.path, self._file):
            raise VectorRepairError("the store file was replaced while this command had it open")
        if self._read_layout() != self._layout:
            raise VectorRepairError(
                "another program changed the vector tables while this command ran, so it stopped; what it wrote is "
                "complete. Run it again; notes that are then counted as changed need a new census"
            )

    def look(self, chunk_id: str) -> Note:
        """Text, state and both vectors from one snapshot, so another writer cannot come in between."""
        if self.conn.in_transaction:
            return self._look(chunk_id)
        self.conn.execute("BEGIN")
        try:
            return self._look(chunk_id)
        finally:
            self.conn.execute("ROLLBACK")

    def _look(self, chunk_id: str) -> Note:
        row = self.conn.execute(
            f"SELECT CASE WHEN {_ACTIVE} THEN c.content END FROM chunks c WHERE c.id = ?", (chunk_id,)
        ).fetchone()
        vector, vector_rowid = self._one("chunk_vectors", chunk_id)
        bits, bits_rowid = self._one("chunk_vectors_binary", chunk_id) if self.has_binary else (None, None)
        return Note(row is not None, row[0] if row else None, Stored(vector, bits, vector_rowid, bits_rowid))

    def _one(self, table: str, chunk_id: str) -> tuple[bytes | None, int | None]:
        rowid = self.conn.execute(f"SELECT rowid FROM {table}_rowids WHERE id = ?", (chunk_id,)).fetchone()
        row = self.conn.execute(f"SELECT embedding FROM {table} WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return (bytes(row[0]), rowid[0]) if row and rowid else (None, None)

    def replace_pair(self, chunk_id: str, seen: Note, vector: bytes | None, bits: bytes | None) -> Counter:
        """Make both tables hold exactly this pair (None = no row), if the note still is what was `seen`.

        The one place that writes or deletes vectors, so the check sits here, in the same write
        transaction: text, state, both vectors and their row ids. An empty result means the note
        changed and nothing was written.

        The float vector is updated in place, so 4 KB per note is not added to the file. sqlite-vec
        rejects an UPDATE of a bit column with a computed value, so that row is deleted and inserted.
        """
        if not self.conn.in_transaction:
            raise RuntimeError("replacing vectors requires a write transaction")
        if self.look(chunk_id) != seen:
            return Counter()
        touched = Counter(chunk_vectors_rows=1)
        if vector is None:
            self.conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,))
        elif seen.now.vector is None:
            self.conn.execute("INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)", (chunk_id, vector))
        else:
            self.conn.execute("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", (vector, chunk_id))
        if self.has_binary:
            self.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,))
            if bits is not None:
                self.conn.execute(
                    "INSERT INTO chunk_vectors_binary (chunk_id, embedding) VALUES (?, vec_bit(?))", (chunk_id, bits)
                )
            touched["chunk_vectors_binary_rows"] = 1
        return touched

    # The markers: whose write a note's vectors are, kept in the store so that they commit, roll
    # back and travel in a backup together with that write. One row per note, so a later repair of
    # the same note takes it over. The table exists only while it has rows.

    def mark(self, repair_id: bytes, chunk_id: str) -> None:
        """Record, in the transaction of the write, that this repair file wrote what the note holds now."""
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS vector_repair_marks(chunk_id TEXT PRIMARY KEY, repair_id BLOB NOT NULL, "
            "vector_rowid INTEGER, bits_rowid INTEGER, vector_sha BLOB, bits_sha BLOB) WITHOUT ROWID"
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO vector_repair_marks VALUES (?, ?, ?, ?, ?, ?)",
            (chunk_id, repair_id, *_fingerprint(self.look(chunk_id).now)),
        )

    def marks(self, repair_id: bytes, chunk_ids: Sequence[str]) -> dict[str, tuple]:
        """What this repair file left behind, for those of the notes that it wrote."""
        if not _has_table(self.conn, "vector_repair_marks"):
            return {}
        rows = self.conn.execute(
            "SELECT chunk_id, vector_rowid, bits_rowid, vector_sha, bits_sha FROM vector_repair_marks "
            f"WHERE repair_id = ? AND chunk_id IN ({_marks(chunk_ids)})",
            (repair_id, *chunk_ids),
        )
        return {chunk_id: fingerprint for chunk_id, *fingerprint in rows}

    def marked_ids(self, repair_id: bytes) -> set[str]:
        if not _has_table(self.conn, "vector_repair_marks"):
            return set()
        rows = self.conn.execute("SELECT chunk_id FROM vector_repair_marks WHERE repair_id = ?", (repair_id,))
        return {chunk_id for (chunk_id,) in rows}

    def unmark(self, chunk_ids: Iterable[str]) -> None:
        """Forget these markers. The last one takes the table with it, in the same transaction."""
        for chunk_id in chunk_ids:
            self.conn.execute("DELETE FROM vector_repair_marks WHERE chunk_id = ?", (chunk_id,))
        if self.conn.execute("SELECT 1 FROM vector_repair_marks LIMIT 1").fetchone() is None:
            self.conn.execute("DROP TABLE vector_repair_marks")

    def count_active(self) -> int:
        """Active notes that have a vector: what the census can list."""
        has_vector = "c.id IN (SELECT id FROM chunk_vectors_rowids)"
        if self.has_binary:
            has_vector = f"({has_vector} OR c.id IN (SELECT id FROM chunk_vectors_binary_rowids))"
        return self.conn.execute(f"SELECT COUNT(*) FROM chunks c WHERE {_ACTIVE} AND {has_vector}").fetchone()[0]

    def bad_notes(self) -> tuple[int, int, Iterator[tuple[str, str, Stored, str]]]:
        """(vectors stored, suspects, the active notes among them that are damaged right now)."""
        total, suspects = _suspects(self.conn, self.has_binary)
        return total, len(suspects), self._confirmed(suspects)

    def _confirmed(self, suspects: list[str]) -> Iterator[tuple[str, str, Stored, str]]:
        for chunk_id in suspects:
            _, text, now = self.look(chunk_id)
            if text and (kind := damage(now, self.has_binary)):
                yield chunk_id, text, now, kind
        self.refuse_if_changed()

    def count_bad(self) -> dict[str, int]:
        total, _, notes = self.bad_notes()
        kinds = Counter(kind for *_, kind in notes)
        return {"vectors": total, "bad": sum(kinds.values()), **{kind: kinds[kind] for kind in DAMAGE_KINDS}}

    def in_transaction(self, work: Callable[[], Any], pause: float, held: list[float]) -> Any:
        """Run `work` under the write lock, waiting out other writers, then leave them a gap."""
        for attempt in range(12):
            try:
                self.conn.execute("BEGIN IMMEDIATE")
                break
            except _BUSY:
                time.sleep(min(0.25 * 2**attempt, 5.0))
        else:
            raise VectorRepairError("another writer kept the store busy; run the same command again to continue")
        started = time.monotonic()
        try:
            self.refuse_if_changed()
            result = work()
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        held.append(time.monotonic() - started)
        time.sleep(pause)
        return result


# ── The private repair file ─────────────────────────────────────────


def _create_repair_file(path: Path, store: _Store) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        raise VectorRepairError("the repair file already exists; choose a new name") from None
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE listed(chunk_id TEXT PRIMARY KEY, content_sha BLOB, pair_sha BLOB, chars INTEGER);
        -- The listed vectors of each note, synced before the store may commit a write to it.
        -- Whether that write happened is known only from the store's markers.
        CREATE TABLE undo(chunk_id TEXT PRIMARY KEY, old_float BLOB, old_bits BLOB);
        """
    )
    meta = {
        "format": _FILE_FORMAT,
        "complete": "0",
        "repair_id": uuid.uuid4().hex,
        "store": str(store.path),
        "active": str(store.count_active()),
    }
    with conn:
        conn.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    return conn


def _open_repair_file(path: Path, store: _Store) -> sqlite3.Connection:
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise VectorRepairError("repair file not found") from None
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.getuid():
        raise VectorRepairError("the repair file must be a regular file of yours with mode 0600")
    conn = sqlite3.connect(path)
    try:
        _refuse_unusable_file(conn, store)
        conn.execute("PRAGMA synchronous=EXTRA")
        conn.execute("PRAGMA fullfsync=1")  # on a Mac, only this makes the drive write its own cache out
        conn.execute("PRAGMA busy_timeout=60000")  # a dry undo reads the whole file in one snapshot
    except BaseException:
        conn.close()
        raise
    return conn


def _refuse_unusable_file(book: sqlite3.Connection, store: _Store) -> None:
    try:
        meta = _meta(book)
    except sqlite3.DatabaseError:
        raise VectorRepairError("the repair file is empty or damaged; make a new census") from None
    if meta.get("store") != str(store.path):
        raise VectorRepairError("the repair file was made for another store")
    if meta.get("complete") != "1":
        raise VectorRepairError("the census did not finish; make a new one")
    if meta.get("format") != _FILE_FORMAT:
        raise VectorRepairError("the repair file is from another version of this command; make a new census")


def _meta(book: sqlite3.Connection) -> dict[str, str]:
    return dict(book.execute("SELECT key, value FROM meta"))


def _sha(data: bytes | str | None) -> bytes | None:
    if data is None:
        return None
    return hashlib.sha256(data.encode("utf-8", "surrogatepass") if isinstance(data, str) else data).digest()


def _pair_sha(pair: tuple[bytes | None, bytes | None]) -> bytes:
    return hashlib.sha256(b"|".join(_sha(part) or b"none" for part in pair)).digest()


def _fingerprint(now: Stored) -> list[Any]:
    """What a marker keeps: the same bytes written again by anyone else have new row ids."""
    return [now.vector_rowid, now.bits_rowid, _sha(now.vector), _sha(now.bits)]


class _Saved(NamedTuple):
    chunk_id: str
    old: tuple[bytes | None, bytes | None]
    content_sha: bytes


def _valid_pair(chunk_id: str, vector: bytes | None, bits: bytes | None, expected: bytes) -> bool:
    return (
        isinstance(chunk_id, str)
        and bool(chunk_id)
        and all(part is None or isinstance(part, bytes) for part in (vector, bits))
        and _pair_sha((vector, bits)) == expected
    )


def _refuse_damage(count: int) -> None:
    if count:
        noun = "pair" if count == 1 else "pairs"
        raise VectorRepairError(f"{count} damaged vector {noun} in the repair file. Use an intact repair file")


def _saved_pages(book: sqlite3.Connection, size: int) -> Iterator[list[_Saved]]:
    # Read ids and vectors from the same table row, never from the chunk_id index.
    last = -(1 << 63)
    while rows := book.execute(
        "SELECT u.rowid, u.chunk_id, u.old_float, u.old_bits, l.content_sha, l.pair_sha "
        "FROM undo u NOT INDEXED LEFT JOIN listed l USING (chunk_id) "
        "WHERE u.rowid >= ? ORDER BY u.rowid LIMIT ?",
        (last, size),
    ).fetchall():
        page = []
        damaged = 0
        for _, chunk_id, vector, bits, sha, expected in rows:
            if not _valid_pair(chunk_id, vector, bits, expected):
                damaged += 1
            page.append(_Saved(chunk_id, (vector, bits), sha))
        _refuse_damage(damaged)
        yield page
        last = rows[-1][0] + 1
        if last > (1 << 63) - 1:
            return


# ── One run or undo ─────────────────────────────────────────────────


class _Session:
    def __init__(self, store: _Store, book: sqlite3.Connection, book_path: Path) -> None:
        self.store, self.book, self.book_path = store, book, book_path
        meta = _meta(book)
        try:
            self.repair_id = bytes.fromhex(meta["repair_id"])
            self.active = int(meta["active"])
            if len(self.repair_id) != 16 or len(meta["repair_id"]) != 32 or self.active < 0:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise VectorRepairError("damaged repair file metadata. Use an intact repair file") from None
        self.held: list[float] = []

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Keep every other run and undo out."""
        path = self.store.path.with_name(self.store.path.name + ".repair-vectors.lock")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise VectorRepairError("another repair or undo is working on this store") from None
            yield
        finally:
            os.close(fd)

    def refuse_full_disk(self, notes: int) -> None:
        """Undo data on the repair file's disk, and as much for the store's WAL on the store's disk."""
        need: Counter = Counter()
        folders: dict[int, Path] = {}
        for folder in (self.book_path.resolve().parent, self.store.path.parent):
            device = folder.stat().st_dev
            folders[device] = folder
            need[device] += notes * _NOTE_BYTES
        for device, folder in folders.items():
            if shutil.disk_usage(folder).free < _FREE_FLOOR_BYTES + need[device]:
                raise VectorRepairError(
                    "not enough free disk space for the undo data and the store's log; "
                    "what is already written is complete, so free some space and run the same command again"
                )

    def finish(self) -> None:
        from .search_repo import clear_hybrid_search_cache

        self.store.conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        clear_hybrid_search_cache(str(self.store.path))

    def summary(self, counts: Counter, started: float) -> dict[str, Any]:
        ordered = sorted(self.held)
        return {
            **counts,
            "seconds": round(time.monotonic() - started, 1),
            "write_median_ms": round(ordered[len(ordered) // 2] * 1000, 1) if ordered else 0.0,
            "write_max_ms": round(ordered[-1] * 1000, 1) if ordered else 0.0,
        }


@contextmanager
def _session(db_path: str | Path, repair_file: str | Path, *, apply: bool) -> Iterator[_Session]:
    book_path = Path(repair_file)
    with closing(_Store(db_path, write=apply)) as store, closing(_open_repair_file(book_path, store)) as book:
        session = _Session(store, book, book_path)
        if not apply:
            yield session
            return
        with session.locked():
            yield session
            session.finish()


@contextmanager
def _clean_refusals() -> Iterator[None]:
    """A full disk or a damaged file ends in one plain line. These messages carry no note text."""
    try:
        yield
    except (apsw.Error, sqlite3.Error) as exc:
        raise VectorRepairError(f"SQLite stopped the command ({type(exc).__name__}: {exc})") from exc
    except OSError as exc:
        raise VectorRepairError(f"the system stopped the command ({exc.strerror or type(exc).__name__})") from exc


# ── Census and check (read-only) ────────────────────────────────────


@_clean_refusals()
def census(db_path: str | Path, repair_file: str | Path) -> dict[str, int]:
    """List every active note whose stored vectors are damaged. The store is only read."""
    out_path = Path(repair_file)
    with closing(_Store(db_path, write=False)) as store:
        if out_path.exists():
            raise VectorRepairError("the repair file already exists; choose a new name")
        total, suspects, notes = store.bad_notes()
        kinds: Counter = Counter()
        with closing(_create_repair_file(out_path, store)) as out, out:
            for chunk_id, text, now, kind in notes:
                out.execute(
                    "INSERT INTO listed VALUES (?, ?, ?, ?)", (chunk_id, _sha(text), _pair_sha(now.pair), len(text))
                )
                kinds[kind] += 1
            out.execute("UPDATE meta SET value = '1' WHERE key = 'complete'")
            active = int(_meta(out)["active"])
    listed = sum(kinds.values())
    return {
        "vectors": total,
        "active_notes": active,
        "listed": listed,
        **{kind: kinds[kind] for kind in DAMAGE_KINDS},
        "not_listed": suspects - listed,
    }


@_clean_refusals()
def check(db_path: str | Path) -> dict[str, int]:
    """Count the active notes with damaged vectors, by kind. Reads both tables; the store is only read."""
    with closing(_Store(db_path, write=False)) as store:
        return store.count_bad()


# ── Repair ──────────────────────────────────────────────────────────

Embedder = Callable[[list[str]], Sequence[Sequence[float]]]


class _Planned(NamedTuple):
    chunk_id: str
    text: str
    before: Stored


class _Ready(NamedTuple):
    chunk_id: str
    text: str
    before: Stored
    vector: bytes
    bits: bytes | None


def _plan(store: _Store, page: Sequence[tuple[str, bytes, bytes]], counts: Counter) -> list[_Planned]:
    """The notes of this page that are still what the census saw."""
    todo: list[_Planned] = []
    for chunk_id, content_sha, pair_sha in page:
        exists, text, now = store.look(chunk_id)
        if exists and text is None:
            counts["inactive"] += 1
        elif text is None or now.pair == (None, None):
            counts["gone"] += 1
        elif damage(now, store.has_binary) is None:
            counts["already_good"] += 1
        elif _sha(text) != content_sha or _pair_sha(now.pair) != pair_sha:
            counts["changed"] += 1
        else:
            todo.append(_Planned(chunk_id, text, now))
    return todo


def embed_each(embed: Embedder, texts: list[str]) -> list[bytes | None]:
    """One vector per text, None where the model gave nothing usable. A bad text costs only itself."""
    import numpy as np

    try:
        vectors = np.asarray(embed(texts), dtype=np.float32)
        usable = vectors.shape == (len(texts), EMBEDDING_DIM)
    except Exception:  # counted as rejected; many in a row stop the run
        usable = False
    if usable:
        blobs = [vector.tobytes() for vector in vectors]
        return [None if _is_foreign(blob) or _bits_foreign(_sign_bits(blob)) else blob for blob in blobs]
    if len(texts) == 1:
        return [None]
    return [vector for text in texts for vector in embed_each(embed, [text])]


class _Encoder:
    """Embeds planned notes. Skips a text the model cannot handle; stops when it handles none."""

    def __init__(self, embed: Embedder | None, has_binary: bool) -> None:
        self.embed, self.has_binary, self.rejected_in_a_row = embed, has_binary, 0

    def __call__(self, todo: list[_Planned], counts: Counter) -> list[_Ready]:
        if self.embed is None:
            self.embed = _local_embedder()
        ready = []
        for page in _pages(todo, MAX_REJECTED_IN_A_ROW):
            vectors = embed_each(self.embed, [embedding_input(item.text) for item in page])
            for item, vector in zip(page, vectors, strict=True):
                if vector is None:
                    counts["rejected"] += 1
                    self._count_rejection()
                    continue
                self.rejected_in_a_row = 0
                ready.append(_Ready(*item, vector, _sign_bits(vector) if self.has_binary else None))
        return ready

    def _count_rejection(self) -> None:
        self.rejected_in_a_row += 1
        if self.rejected_in_a_row >= MAX_REJECTED_IN_A_ROW:
            raise VectorRepairError(
                f"the model gave no usable vector for {self.rejected_in_a_row} notes in a row, so it is broken or not "
                "the indexing model; nothing from this batch was written"
            )


def _local_embedder() -> Embedder:
    """This process's own model. The shared embed service would queue live searches behind us."""
    from .embeddings import EmbeddingModel

    model = EmbeddingModel(DEFAULT_MODEL)
    try:
        model._load_model()
    except Exception as exc:
        raise VectorRepairError(f"the indexing model could not be loaded ({type(exc).__name__})") from exc
    return lambda texts: model.embed_texts(texts, batch_size=32)


def _publish(session: _Session, part: Sequence[_Ready], pause: float) -> Counter:
    """Write one small batch.

    The old vectors are synced to the repair file first. Then the store commits the new vectors and
    their markers together. A crash at any point leaves nothing to work out: a marker means written.
    """
    store = session.store
    with session.book as book:
        book.executemany(
            "INSERT OR REPLACE INTO undo VALUES (?, ?, ?)", [(item.chunk_id, *item.before.pair) for item in part]
        )

    def write() -> Counter:
        done: Counter = Counter()
        for item in part:
            planned = Note(True, item.text, item.before)
            if touched := store.replace_pair(item.chunk_id, planned, item.vector, item.bits):
                store.mark(session.repair_id, item.chunk_id)
                done.update(touched, repaired=1)
            else:
                done["changed"] += 1
        return done

    return store.in_transaction(write, pause, session.held)


def _refuse_mass_change(listed: int, active: int) -> None:
    share = listed / max(active, 1)
    if share > MASS_CHANGE_SHARE:
        raise VectorRepairError(
            f"the census lists {share:.0%} of the active notes; a leftover would be under {MASS_CHANGE_SHARE:.0%}. "
            "If you really mean to rewrite that much, add --allow-mass-change"
        )


@_clean_refusals()
def repair(
    db_path: str | Path,
    repair_file: str | Path,
    *,
    apply: bool = False,
    limit: int | None = None,
    embed: Embedder | None = None,
    encode_batch: int = 256,
    write_batch: int = 16,
    pause: float = 0.05,
    allow_mass_change: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Re-embed the listed notes. Without `apply`, only say what would happen.

    Safe to stop and run again: a note whose vectors are already good is skipped.
    """
    started, planned = time.monotonic(), 0
    counts: Counter = Counter(repaired=0, already_good=0, changed=0, inactive=0, gone=0, rejected=0)
    with _session(db_path, repair_file, apply=apply) as session:
        store = session.store
        if apply:
            missing = store.marked_ids(session.repair_id)
            if missing:
                known = session.book.execute("SELECT u.chunk_id FROM undo u NOT INDEXED JOIN listed l USING (chunk_id)")
                missing.difference_update(chunk_id for (chunk_id,) in known)
                if missing:
                    raise VectorRepairError(
                        "the repair file is missing marked notes. "
                        "Use the newest copy, or make a new census to repair the rest"
                    )
        # Similar lengths together: a batch costs as much as its longest text.
        listed = session.book.execute(
            "SELECT chunk_id, content_sha, pair_sha FROM listed ORDER BY chars, chunk_id"
        ).fetchall()
        if apply:
            if not allow_mass_change:
                _refuse_mass_change(len(listed), session.active)
            counts.update(chunk_vectors_rows=0, chunk_vectors_binary_rows=0, bad_before=store.count_bad()["bad"])
        encode = _Encoder(embed, store.has_binary)
        if encode_batch <= 0:
            raise ValueError("encode_batch must be positive")
        start = 0
        while start < len(listed):
            remaining = len(listed) - start
            if limit is not None:
                remaining = min(remaining, limit - (counts["repaired"] if apply else planned))
            if remaining <= 0:
                break
            # Advance only over the rows examined. A rejected or changed note leaves room for another.
            page = listed[start : start + min(encode_batch, remaining)]
            start += len(page)
            todo = _plan(store, page, counts)
            planned += len(todo)
            if not todo or not apply:
                continue
            session.refuse_full_disk(remaining)
            ready = encode(todo, counts)
            left = len(ready) + len(listed) - start
            for part in _pages(ready, write_batch):
                session.refuse_full_disk(left if limit is None else min(left, limit - counts["repaired"]))
                counts.update(_publish(session, part, pause))
                left -= len(part)
            if on_progress:
                on_progress(counts["repaired"], len(listed))
        if apply:
            counts["bad_after"] = store.count_bad()["bad"]
        else:
            counts["would_repair"] = planned
    return {"listed": len(listed), **session.summary(counts, started)}


# ── Undo ────────────────────────────────────────────────────────────


def _verify_undo(session: _Session) -> bool:
    """Check even the last pair before the first write in the caller's snapshot."""
    missing = session.store.marked_ids(session.repair_id)
    marked = bool(missing)
    rows = session.book.execute(
        "SELECT u.chunk_id, u.old_float, u.old_bits, l.pair_sha "
        "FROM undo u NOT INDEXED LEFT JOIN listed l USING (chunk_id)"
    )
    damaged = 0
    for chunk_id, vector, bits, expected in rows:
        if not _valid_pair(chunk_id, vector, bits, expected):
            damaged += 1
        # A crash can leave saved pairs with no corresponding store marker.
        missing.discard(chunk_id)
    _refuse_damage(damaged)
    if missing:
        raise VectorRepairError("the repair file is missing marked notes. Use the complete repair file")
    return marked


def _undo_verdict(row: _Saved, note: Note, marker: list[Any] | None) -> str:
    """'restored' only if this file's marker is there and the note is still as that write left it."""
    if not note.exists:
        return "gone"
    if note.now.pair == row.old:
        return "already_restored"
    if marker is None:
        return "not_ours"
    if note.text is not None and marker == _fingerprint(note.now):
        return "restored" if _sha(note.text) == row.content_sha else "text_mismatch"
    return "changed"


@_clean_refusals()
def undo(
    db_path: str | Path,
    repair_file: str | Path,
    *,
    apply: bool = False,
    write_batch: int = 16,
    pause: float = 0.05,
    on_integrity_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Put back, byte for byte, the vectors that runs with this repair file replaced.

    Only where the store has this file's marker, and the text, both vectors and their rows are still
    what that write left. The saved vectors stay in the repair file, so an interrupted undo is simply
    run again. Keep a marker if only the text hash differs, since the file itself may be damaged.
    """
    started = time.monotonic()
    counts: Counter = Counter(restored=0, already_restored=0, changed=0, not_ours=0, gone=0)
    with _session(db_path, repair_file, apply=apply) as session:
        store = session.store
        session.book.execute("BEGIN")
        if apply:
            if on_integrity_check:
                on_integrity_check()
            if session.book.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise VectorRepairError("repair file integrity check failed. Use an intact repair file")
        marked = _verify_undo(session)
        if not apply:
            session.book.rollback()
        saved = left = session.book.execute("SELECT COUNT(*) FROM undo").fetchone()[0]

        def restore(rows: list[_Saved]) -> Counter:
            done: Counter = Counter()
            markers = store.marks(session.repair_id, [row.chunk_id for row in rows])
            for row in rows:
                note = store.look(row.chunk_id)
                verdict = _undo_verdict(row, note, markers.get(row.chunk_id))
                if verdict == "text_mismatch":
                    markers.pop(row.chunk_id)
                    done["changed"] += 1
                    done["markers_kept"] += 1
                    continue
                done[verdict] += 1
                if apply and verdict == "restored":
                    done.update(store.replace_pair(row.chunk_id, note, *row.old))
            if apply and markers:
                store.unmark(markers)
            return done

        if apply:
            counts.update(chunk_vectors_rows=0, chunk_vectors_binary_rows=0, bad_before=store.count_bad()["bad"])
        for rows in _saved_pages(session.book, write_batch):
            if apply and marked:
                session.refuse_full_disk(left)
                counts.update(store.in_transaction(partial(restore, rows), pause, session.held))
            else:
                counts.update(restore(rows))
            left -= len(rows)
        if not marked and counts["not_ours"]:
            raise VectorRepairError(
                "the store has no record of a write by this repair file, so nothing was changed. Either its undo is "
                "already complete, or it never wrote, or the store was replaced by a copy without that record"
            )
        if apply:
            counts["bad_after"] = store.count_bad()["bad"]
        else:
            counts["would_restore"] = counts.pop("restored")
    summary = session.summary(counts, started)
    if counts["markers_kept"]:
        summary["retry"] = "An intact repair file can still undo these notes if their text is unchanged."
    return {"saved": saved, **summary}
