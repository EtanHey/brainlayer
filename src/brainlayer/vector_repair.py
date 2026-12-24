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
_FILE_FORMAT = "2"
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

    sqlite-vec never reuses a row id. Every other writer deletes and inserts, so it leaves new ids
    in both tables; this module updates the float vector in place. That tells two identical vectors
    from two writers apart.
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


def _digests(bits: Any) -> Any:
    """64 bits per row, equal for equal sign bits, so a scan need not hold 128 bytes per note."""
    import numpy as np

    odd = np.random.default_rng(2018).integers(0, 2**63, _BINARY_BYTES // 8, dtype=np.uint64) * 2 + 1
    return (np.ascontiguousarray(bits).view(np.uint64) * odd).sum(axis=1, dtype=np.uint64)


class _Scan:
    """Row ids of one vector table with the verdict and sign digest of each, sorted for lookups."""

    def __init__(self, conn: Any, table: str, page: int) -> None:
        import numpy as np

        rowids, failed, digests = [np.empty(0, np.int64)], [np.empty(0, bool)], [np.empty(0, np.uint64)]
        for ids, matrix in _table_vectors(conn, table, page):
            if table == "chunk_vectors":
                failed.append(float_scores(matrix) < FLOAT_CUT)
                digests.append(_digests(np.packbits(matrix > 0, axis=1, bitorder="little")))
            else:
                failed.append(binary_scores(matrix) < BINARY_CUT)
                digests.append(_digests(matrix))
            rowids.append(ids)
        unsorted = np.concatenate(rowids)
        order = np.argsort(unsorted)
        self.rowids = unsorted[order]
        self.failed = np.concatenate(failed)[order]
        self.digests = np.concatenate(digests)[order]

    def look_up(self, wanted: Any) -> tuple[Any, Any]:
        """(not seen or failing, digest) for each wanted row id."""
        import numpy as np

        if not len(self.rowids):
            return np.ones(len(wanted), bool), np.zeros(len(wanted), np.uint64)
        at = np.minimum(np.searchsorted(self.rowids, wanted), len(self.rowids) - 1)
        return (self.rowids[at] != wanted) | self.failed[at], self.digests[at]


def _suspects(conn: Any, has_binary: bool) -> tuple[int, list[str]]:
    """(float vectors read, chunk ids that look damaged). Callers look at each note again."""
    import numpy as np

    floats = _Scan(conn, "chunk_vectors", 32)
    ids: list[str] = []
    if has_binary:
        bits = _Scan(conn, "chunk_vectors_binary", 200)
        joined = conn.execute(
            "SELECT f.rowid, COALESCE(b.rowid, -1) FROM chunk_vectors_rowids f "
            "LEFT JOIN chunk_vectors_binary_rowids b ON b.id = f.id"
        )
        pairs = np.fromiter((value for row in joined for value in row), np.int64).reshape(-1, 2)
        float_bad, float_digest = floats.look_up(pairs[:, 0])
        bits_bad, bits_digest = bits.look_up(pairs[:, 1])
        rowids = pairs[:, 0][float_bad | bits_bad | (float_digest != bits_digest)].tolist()
        without_float = conn.execute(
            "SELECT b.id FROM chunk_vectors_binary_rowids b "
            "LEFT JOIN chunk_vectors_rowids f ON f.id = b.id WHERE f.rowid IS NULL"
        )
        ids.extend(row[0] for row in without_float)
    else:
        rowids = floats.rowids[floats.failed].tolist()
    for page in _pages(rowids, 500):
        found = conn.execute(f"SELECT id FROM chunk_vectors_rowids WHERE rowid IN ({_marks(page)})", tuple(page))
        ids.extend(row[0] for row in found)
    return len(floats.rowids), ids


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

        self.path = Path(db_path).resolve()
        if not self.path.is_file():
            raise VectorRepairError("store not found")
        info = self.path.stat()
        self._file = (info.st_dev, info.st_ino)
        # A device number can change at the next boot, so prefer the creation time where there is one.
        self.identity = f"{info.st_ino}:{getattr(info, 'st_birthtime', info.st_dev)}"
        flags = apsw.SQLITE_OPEN_READWRITE if write else apsw.SQLITE_OPEN_READONLY
        self.conn = apsw.Connection(str(self.path), flags=flags)
        try:
            self.conn.setbusytimeout(5000)
            self.conn.enableloadextension(True)
            self.conn.loadextension(sqlite_vec.loadable_path())
            self.conn.enableloadextension(False)
            self.refuse_if_replaced()
            if not _has_table(self.conn, "chunk_vectors_rowids"):
                raise VectorRepairError("this is not a BrainLayer store with vectors")
            self.has_binary = _has_table(self.conn, "chunk_vectors_binary")
        except BaseException:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()

    def refuse_if_replaced(self) -> None:
        """Writes to a file that no longer has this name would be lost, and the lock is by name."""
        if not _source_matches(self.conn, self.path, self._file):
            raise VectorRepairError("the store file was replaced while this command had it open")

    def sequence(self) -> int:
        """Grows with every inserted vector; smaller than before means an older copy was put back."""
        return self.conn.execute(
            "SELECT COALESCE(SUM(seq), 0) FROM sqlite_sequence "
            "WHERE name IN ('chunk_vectors_rowids', 'chunk_vectors_binary_rowids')"
        ).fetchone()[0]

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

    def bad_notes(self) -> tuple[int, int, Iterator[tuple[str, str, Stored, str]]]:
        """(vectors read, suspects, the active notes among them that are damaged right now)."""
        total, suspects = _suspects(self.conn, self.has_binary)
        return total, len(suspects), self._confirmed(suspects)

    def _confirmed(self, suspects: list[str]) -> Iterator[tuple[str, str, Stored, str]]:
        for chunk_id in suspects:
            _, text, now = self.look(chunk_id)
            if text and (kind := damage(now, self.has_binary)):
                yield chunk_id, text, now, kind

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
            self.refuse_if_replaced()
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


def _create_repair_file(path: Path, store: _Store, vectors: int) -> sqlite3.Connection:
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
        -- One row per note: the vectors just before our last write to it, and what we wrote.
        -- 'pending'   synced before the store commits; the write may or may not have happened
        -- 'written'   the store committed; the row ids are the ones our write left behind
        -- 'uncertain' found pending after a crash and impossible to tell from someone else's write
        CREATE TABLE undo(chunk_id TEXT PRIMARY KEY, state TEXT, content_sha BLOB,
                          new_float_sha BLOB, new_bits_sha BLOB, old_float BLOB, old_bits BLOB,
                          float_rowid INTEGER, bits_rowid INTEGER);
        """
    )
    meta = {
        "format": _FILE_FORMAT,
        "complete": "0",
        "token": uuid.uuid4().hex,
        "store": str(store.path),
        "identity": store.identity,
        "sequence": str(store.sequence()),
        "vectors": str(vectors),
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
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA fullfsync=1")  # on a Mac, only this makes the drive write its own cache out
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


def _set_meta(book: sqlite3.Connection, **values: Any) -> None:
    """The caller commits."""
    book.executemany("UPDATE meta SET value = ? WHERE key = ?", [(str(value), key) for key, value in values.items()])


def _sha(data: bytes | str | None) -> bytes | None:
    if data is None:
        return None
    return hashlib.sha256(data.encode("utf-8", "surrogatepass") if isinstance(data, str) else data).digest()


def _pair_sha(now: Stored) -> bytes:
    return hashlib.sha256(b"|".join(_sha(part) or b"none" for part in now.pair)).digest()


class _Saved(NamedTuple):
    """One row of the undo table."""

    chunk_id: str
    state: str
    content_sha: bytes
    new_float_sha: bytes
    new_bits_sha: bytes | None
    old_float: bytes | None
    old_bits: bytes | None
    float_rowid: int | None
    bits_rowid: int | None

    def holds_ours(self, now: Stored) -> bool:
        return (_sha(now.vector), _sha(now.bits)) == (self.new_float_sha, self.new_bits_sha)

    def holds_old(self, now: Stored) -> bool:
        return now.pair == (self.old_float, self.old_bits)

    def settled(self, now: Stored, only_us: bool) -> str | None:
        """The state of a row found pending: did the write it announces happen? None = no.

        It is ours if the float vector was replaced in place, which no other writer does, and no
        repair with another file has worked on the store since (`only_us`).
        """
        if not self.holds_ours(now):
            return None
        same_float_row = self.float_rowid is not None and self.float_rowid == now.vector_rowid
        same_bits_row = self.bits_rowid in (None, now.bits_rowid)
        return "written" if only_us and same_float_row and same_bits_row else "uncertain"


def _saved_pages(book: sqlite3.Connection, states: Sequence[str], size: int) -> Iterator[list[_Saved]]:
    last = ""
    while rows := book.execute(
        f"SELECT {', '.join(_Saved._fields)} FROM undo WHERE state IN ({_marks(states)}) AND chunk_id > ? "
        "ORDER BY chunk_id LIMIT ?",
        (*states, last, size),
    ).fetchall():
        last = rows[-1][0]
        yield [_Saved(*row) for row in rows]


def _record(book: sqlite3.Connection, sequence: int, written: dict[str, Stored], dropped: Iterable[str]) -> None:
    """Settle the rows whose outcome is known."""
    with book:
        book.executemany(
            "UPDATE undo SET state = 'written', float_rowid = ?, bits_rowid = ? WHERE chunk_id = ?",
            [(now.vector_rowid, now.bits_rowid, chunk_id) for chunk_id, now in written.items()],
        )
        book.executemany("DELETE FROM undo WHERE chunk_id = ?", [(chunk_id,) for chunk_id in dropped])
        _set_meta(book, sequence=sequence)


# ── One run or undo ─────────────────────────────────────────────────


class _Session:
    def __init__(self, store: _Store, book: sqlite3.Connection, book_path: Path) -> None:
        self.store, self.book, self.book_path = store, book, book_path
        self.meta = _meta(book)
        self.lock_path = store.path.with_name(store.path.name + ".repair-vectors.lock")
        self.only_us = self.nobody_since()
        self.held: list[float] = []

    def nobody_since(self) -> bool:
        """The lock file names the repair file that last worked on this store: is that still ours?"""
        try:
            return self.lock_path.read_text() in ("", self.meta["token"])
        except FileNotFoundError:
            return True

    def refuse_other_store(self) -> None:
        """The path alone does not identify a store: the file may have been swapped or put back."""
        advice = "If you restored it from a backup, add --accept-replaced-store"
        if self.meta["identity"] != self.store.identity:
            raise VectorRepairError(f"the store file at this path is not the one the census read. {advice}")
        if self.store.sequence() < int(self.meta["sequence"]):
            raise VectorRepairError(f"the store is older than this repair file's last look at it. {advice}")

    @contextmanager
    def locked(self, accept_replaced: bool) -> Iterator[None]:
        """Keep every other run and undo out, and settle what a crash left open."""
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise VectorRepairError("another repair or undo is working on this store") from None
            self.only_us = self.nobody_since()
            if accept_replaced:
                self._adopt_store()
            self._settle_leftovers()
            # Only now: until here the lock file must still name whoever worked last.
            os.ftruncate(fd, 0)
            os.pwrite(fd, self.meta["token"].encode(), 0)
            os.fsync(fd)
            yield
        finally:
            os.close(fd)

    def _adopt_store(self) -> None:
        with self.book:
            # The copy may be older than our writes, so each of them has to be looked at again.
            self.book.execute("UPDATE undo SET state = 'pending' WHERE state = 'written'")
            _set_meta(self.book, identity=self.store.identity, sequence=self.store.sequence())

    def _settle_leftovers(self) -> None:
        for rows in _saved_pages(self.book, ["pending"], 200):
            written: dict[str, Stored] = {}
            uncertain, dropped = [], []
            for row in rows:
                now = self.store.look(row.chunk_id).now
                state = row.settled(now, self.only_us)
                if state == "written":
                    written[row.chunk_id] = now
                else:
                    (uncertain if state else dropped).append(row.chunk_id)
            with self.book:
                self.book.executemany(
                    "UPDATE undo SET state = 'uncertain' WHERE chunk_id = ?", [(chunk_id,) for chunk_id in uncertain]
                )
            _record(self.book, self.store.sequence(), written, dropped)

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
                raise VectorRepairError("not enough free disk space for the undo data and the store's log")

    def finish(self) -> None:
        from .search_repo import clear_hybrid_search_cache

        with self.book:
            _set_meta(self.book, sequence=self.store.sequence())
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
def _session(db_path: str | Path, repair_file: str | Path, *, apply: bool, accept_replaced: bool) -> Iterator[_Session]:
    book_path = Path(repair_file)
    with closing(_Store(db_path, write=apply)) as store, closing(_open_repair_file(book_path, store)) as book:
        session = _Session(store, book, book_path)
        if not accept_replaced:
            session.refuse_other_store()
        if not apply:
            yield session
            return
        with session.locked(accept_replaced):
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
        with closing(_create_repair_file(out_path, store, total)) as out, out:
            for chunk_id, text, now, kind in notes:
                out.execute("INSERT INTO listed VALUES (?, ?, ?, ?)", (chunk_id, _sha(text), _pair_sha(now), len(text)))
                kinds[kind] += 1
            _set_meta(out, complete=1)
    listed = sum(kinds.values())
    return {
        "vectors": total,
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


def _plan(store: _Store, page: Sequence[tuple[str, bytes, bytes]], room: int | None, counts: Counter) -> list[_Planned]:
    """The notes of this page that are still what the census saw."""
    todo: list[_Planned] = []
    for chunk_id, content_sha, pair_sha in page:
        if room is not None and len(todo) >= room:
            break
        exists, text, now = store.look(chunk_id)
        if exists and text is None:
            counts["inactive"] += 1
        elif text is None or now.pair == (None, None):
            counts["gone"] += 1
        elif damage(now, store.has_binary) is None:
            counts["already_good"] += 1
        elif _sha(text) != content_sha or _pair_sha(now) != pair_sha:
            counts["changed"] += 1
        else:
            todo.append(_Planned(chunk_id, text, now))
    return todo


def _embed_each(embed: Embedder, texts: list[str]) -> list[bytes | None]:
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
    return [vector for text in texts for vector in _embed_each(embed, [text])]


class _Encoder:
    """Embeds planned notes. Skips a text the model cannot handle; stops when it handles none."""

    def __init__(self, embed: Embedder | None, has_binary: bool) -> None:
        self.embed, self.has_binary, self.rejected_in_a_row = embed, has_binary, 0

    def __call__(self, todo: list[_Planned], counts: Counter) -> list[_Ready]:
        if self.embed is None:
            self.embed = _local_embedder()
        ready = []
        for page in _pages(todo, MAX_REJECTED_IN_A_ROW):
            vectors = _embed_each(self.embed, [embedding_input(item.text) for item in page])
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

    Order: old vectors synced to the repair file, then the store's transaction, then the outcome in
    the repair file. A crash in between leaves rows 'pending', which the next run or undo settles.
    """
    store, book = session.store, session.book
    with book:
        book.executemany(
            "INSERT OR REPLACE INTO undo VALUES (?, 'pending', ?, ?, ?, ?, ?, ?, NULL)",
            [
                (
                    item.chunk_id,
                    _sha(item.text),
                    _sha(item.vector),
                    _sha(item.bits),
                    *item.before.pair,
                    item.before.vector_rowid,
                )
                for item in part
            ],
        )

    def write() -> tuple[Counter, dict[str, Stored]]:
        done: Counter = Counter()
        written = {}
        for item in part:
            planned = Note(True, item.text, item.before)
            touched = store.replace_pair(item.chunk_id, planned, item.vector, item.bits)
            if not touched:
                done["changed"] += 1
                continue
            done.update(touched, repaired=1)
            written[item.chunk_id] = store.look(item.chunk_id).now
        return done, written

    done, written = store.in_transaction(write, pause, session.held)
    _record(book, store.sequence(), written, [item.chunk_id for item in part if item.chunk_id not in written])
    return done


def _refuse_mass_change(listed: int, vectors: int) -> None:
    share = listed / max(vectors, 1)
    if share > MASS_CHANGE_SHARE:
        raise VectorRepairError(
            f"the census lists {share:.0%} of the store; a leftover would be under {MASS_CHANGE_SHARE:.0%}. "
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
    accept_replaced: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Re-embed the listed notes. Without `apply`, only say what would happen.

    Safe to stop and run again: a note whose vectors are already good is skipped.
    """
    started, planned = time.monotonic(), 0
    counts: Counter = Counter(repaired=0, already_good=0, changed=0, inactive=0, gone=0, rejected=0)
    with _session(db_path, repair_file, apply=apply, accept_replaced=accept_replaced) as session:
        store = session.store
        # Similar lengths together: a batch costs as much as its longest text.
        listed = session.book.execute(
            "SELECT chunk_id, content_sha, pair_sha FROM listed ORDER BY chars, chunk_id"
        ).fetchall()
        if apply:
            if not allow_mass_change:
                _refuse_mass_change(len(listed), int(session.meta["vectors"]))
            counts.update(chunk_vectors_rows=0, chunk_vectors_binary_rows=0, bad_before=store.count_bad()["bad"])
        encode = _Encoder(embed, store.has_binary)
        for start in range(0, len(listed), encode_batch):
            room = len(listed) if limit is None else limit - planned
            if not room:
                break
            todo = _plan(store, listed[start : start + encode_batch], room, counts)
            planned += len(todo)
            if not todo or not apply:
                continue
            session.refuse_full_disk(min(len(listed) - start, room))
            for part in _pages(encode(todo, counts), write_batch):
                counts.update(_publish(session, part, pause))
            if on_progress:
                on_progress(counts["repaired"], len(listed))
        if apply:
            counts["bad_after"] = store.count_bad()["bad"]
        else:
            counts["would_repair"] = planned
    return {"listed": len(listed), **session.summary(counts, started)}


# ── Undo ────────────────────────────────────────────────────────────


def _undo_verdict(session: _Session, row: _Saved, note: Note) -> str:
    """'restored' only if everything about the note is still as our write left it."""
    now = note.now
    if not note.exists:
        return "gone"
    if row.holds_old(now):
        return "already_restored"
    # Only a dry run still meets pending rows; --apply has settled them by now.
    state = row.settled(now, session.only_us) if row.state == "pending" else row.state
    if state == "uncertain":
        return "uncertain"
    our_rows = row.state == "pending" or (row.float_rowid, row.bits_rowid) == (now.vector_rowid, now.bits_rowid)
    if state and our_rows and row.holds_ours(now) and _sha(note.text) == row.content_sha:
        return "restored"
    return "changed"


@_clean_refusals()
def undo(
    db_path: str | Path,
    repair_file: str | Path,
    *,
    apply: bool = False,
    write_batch: int = 16,
    pause: float = 0.05,
    accept_replaced: bool = False,
) -> dict[str, Any]:
    """Put back, byte for byte, the vectors that runs with this repair file replaced.

    Only where the text, both vectors and their rows are still what our write left. The saved
    vectors stay in the repair file, so an interrupted undo is simply run again.
    """
    started = time.monotonic()
    counts: Counter = Counter(restored=0, already_restored=0, changed=0, uncertain=0, gone=0)
    with _session(db_path, repair_file, apply=apply, accept_replaced=accept_replaced) as session:
        store = session.store
        saved = session.book.execute("SELECT COUNT(*) FROM undo").fetchone()[0]

        def restore(rows: list[_Saved]) -> Counter:
            done: Counter = Counter()
            for row in rows:
                note = store.look(row.chunk_id)
                verdict = _undo_verdict(session, row, note)
                done[verdict] += 1
                if apply and verdict == "restored":
                    done.update(store.replace_pair(row.chunk_id, note, row.old_float, row.old_bits))
            return done

        if apply:
            session.refuse_full_disk(saved)
            counts.update(chunk_vectors_rows=0, chunk_vectors_binary_rows=0, bad_before=store.count_bad()["bad"])
        for rows in _saved_pages(session.book, ["written", "uncertain", "pending"], write_batch):
            if apply:
                counts.update(store.in_transaction(partial(restore, rows), pause, session.held))
            else:
                counts.update(restore(rows))
        if apply:
            counts["bad_after"] = store.count_bad()["bad"]
        else:
            counts["would_restore"] = counts.pop("restored")
    return {"saved": saved, **session.summary(counts, started)}
