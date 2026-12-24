"""Find and repair stored vectors that the indexing model did not write.

Two one-off scripts from early 2026 wrote BAAI/bge-m3 vectors over part of the store. They have the
same length as today's vectors, so nothing failed, but vector search cannot find those notes.
`reembed-backfill` fills missing vectors only and never looks at a vector that exists.

The test is cheap and needs no model. Every vector of the indexing model points roughly the same
way: its cosine with a fixed reference direction is 0.35 or more, while another model's is about 0.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import sqlite3
import stat
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import apsw

from .embeddings import DEFAULT_MODEL, EMBEDDING_DIM, embedding_input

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
_SLOTS = 1024  # vec0's default chunk size
_FLOAT_BYTES = EMBEDDING_DIM * 4
_BINARY_BYTES = EMBEDDING_DIM // 8
_FREE_FLOOR_BYTES = 2 * 1024**3
_PROBE_SOURCE = "doctor"  # doctor's round-trip probes carry random vectors on purpose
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


def _foreign_rowids(conn: Any, table: str, page: int) -> tuple[int, list[int]]:
    """(vectors read, rowids that fail the test). Pages keep each read transaction short."""
    import numpy as np

    width = _FLOAT_BYTES if table == "chunk_vectors" else _BINARY_BYTES
    chunk_ids = [row[0] for row in conn.execute(f"SELECT chunk_id FROM {table}_chunks ORDER BY chunk_id")]
    total, bad = 0, []
    for start in range(0, len(chunk_ids), page):
        window = chunk_ids[start : start + page]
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
            if table == "chunk_vectors":
                scores = float_scores(np.frombuffer(vectors, np.float32).reshape(_SLOTS, -1)[used])
                failed = scores < FLOAT_CUT
            else:
                failed = binary_scores(np.frombuffer(vectors, np.uint8).reshape(_SLOTS, -1)[used]) < BINARY_CUT
            total += int(used.sum())
            bad.extend(np.frombuffer(rowids, np.int64)[used][failed].tolist())
    return total, bad


def _pages(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _marks(items: Sequence[Any]) -> str:
    return ",".join("?" * len(items))


def _repairable(conn: Any, table: str, rowids: list[int]) -> list[str]:
    """Chunk ids behind `rowids` that have text to embed, minus doctor's probes."""
    ids: list[str] = []
    for page in _pages(rowids, 500):
        ids.extend(
            row[0]
            for row in conn.execute(
                f"SELECT c.id FROM {table}_rowids r JOIN chunks c ON c.id = r.id "
                f"WHERE r.rowid IN ({_marks(page)}) AND COALESCE(c.source, '') != ? "
                "AND COALESCE(c.content, '') != ''",
                (*page, _PROBE_SOURCE),
            )
        )
    return ids


def count_foreign_vectors(conn: Any) -> dict[str, int]:
    """Standing check: read the binary table only (1/32 of the float table) and count misfits."""
    total, bad = _foreign_rowids(conn, "chunk_vectors_binary", 200)
    return {"vectors": total, "foreign": len(_repairable(conn, "chunk_vectors_binary", bad))}


# ── Connections and the private repair file ─────────────────────────


def _open_store(db_path: Path, *, write: bool) -> apsw.Connection:
    """Plain connection on purpose: opening VectorStore for writing runs its schema setup."""
    import sqlite_vec

    if not db_path.is_file():
        raise VectorRepairError("store not found")
    flags = apsw.SQLITE_OPEN_READWRITE if write else apsw.SQLITE_OPEN_READONLY
    conn = apsw.Connection(str(db_path), flags=flags)
    conn.setbusytimeout(5000)
    conn.enableloadextension(True)
    conn.loadextension(sqlite_vec.loadable_path())
    conn.enableloadextension(False)
    return conn


def _create_repair_file(path: Path, db_path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        raise VectorRepairError("the repair file already exists; choose a new name") from None
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE listed(chunk_id TEXT PRIMARY KEY, content_sha BLOB, chars INTEGER);
        -- Written and synced BEFORE the store commits, so an entry may describe a write that never
        -- happened; new_sha tells the two apart.
        CREATE TABLE undo(chunk_id TEXT, new_sha BLOB, old_float BLOB, old_binary BLOB,
                          PRIMARY KEY(chunk_id, new_sha));
        """
    )
    conn.execute("INSERT INTO meta VALUES ('store', ?), ('complete', '0')", (str(db_path.resolve()),))
    conn.commit()
    return conn


def _open_repair_file(path: Path, db_path: Path) -> sqlite3.Connection:
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise VectorRepairError("repair file not found") from None
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077 or info.st_uid != os.getuid():
        raise VectorRepairError("the repair file must be a regular file of yours with mode 0600")
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA synchronous=FULL")
    meta = dict(conn.execute("SELECT key, value FROM meta"))
    if meta.get("store") != str(db_path.resolve()):
        conn.close()
        raise VectorRepairError("the repair file was made for another store")
    if meta.get("complete") != "1":
        conn.close()
        raise VectorRepairError("the census did not finish; make a new one")
    return conn


def _sha(data: bytes | str) -> bytes:
    return hashlib.sha256(data.encode("utf-8", "surrogatepass") if isinstance(data, str) else data).digest()


# ── Census and check (read-only) ────────────────────────────────────


def census(db_path: str | Path, repair_file: str | Path) -> dict[str, int]:
    """List every note whose vector fails the test. The store is only read."""
    store_path, out_path = Path(db_path), Path(repair_file)
    with closing(_open_store(store_path, write=False)) as store:
        total, bad = _foreign_rowids(store, "chunk_vectors", 32)
        ids = _repairable(store, "chunk_vectors", bad)
        with closing(_create_repair_file(out_path, store_path)) as out:
            listed = 0
            for page in _pages(ids, 500):
                rows = [
                    (chunk_id, _sha(content), len(content))
                    for chunk_id, content in store.execute(
                        f"SELECT id, content FROM chunks WHERE id IN ({_marks(page)})", tuple(page)
                    )
                    if content
                ]
                out.executemany("INSERT INTO listed VALUES (?, ?, ?)", rows)
                out.commit()
                listed += len(rows)
            out.execute("UPDATE meta SET value = '1' WHERE key = 'complete'")
            out.commit()
    return {"vectors": total, "foreign": len(bad), "listed": listed, "not_listed": len(bad) - listed}


def check(db_path: str | Path) -> dict[str, int]:
    """Count misfits in both vector tables, leaving out doctor's probes and notes without text."""
    with closing(_open_store(Path(db_path), write=False)) as store:
        total, bad = _foreign_rowids(store, "chunk_vectors", 32)
        foreign = len(_repairable(store, "chunk_vectors", bad))
        binary = count_foreign_vectors(store)["foreign"]
    return {"vectors": total, "foreign": foreign, "foreign_binary": binary}


# ── Writing ─────────────────────────────────────────────────────────


def _stored(cursor: Any, chunk_id: str) -> tuple[bytes, bytes] | None:
    row = cursor.execute("SELECT embedding FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)).fetchone()
    bits = cursor.execute("SELECT embedding FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,)).fetchone()
    return (bytes(row[0]), bytes(bits[0])) if row and bits else None


def _write_pair(cursor: Any, chunk_id: str, vector: bytes, bits: bytes | None = None) -> None:
    """Replace both vectors of one note. Caller holds the transaction.

    The float vector is updated in place, so 4 KB per note is not added to the file. sqlite-vec
    rejects an UPDATE of a bit column with a computed value, so that row is deleted and inserted.
    """
    cursor.execute("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", (vector, chunk_id))
    cursor.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,))
    expression, value = ("vec_quantize_binary(?)", vector) if bits is None else ("vec_bit(?)", bits)
    cursor.execute(
        f"INSERT INTO chunk_vectors_binary (chunk_id, embedding) VALUES (?, {expression})", (chunk_id, value)
    )


def _in_transaction(store: apsw.Connection, work: Callable[[Any], Counter], pause: float, held: list[float]) -> Counter:
    """Run `work` under the write lock, waiting out other writers, then leave them a gap."""
    cursor = store.cursor()
    for attempt in range(12):
        try:
            cursor.execute("BEGIN IMMEDIATE")
            break
        except _BUSY:
            time.sleep(min(0.25 * 2**attempt, 5.0))
    else:
        raise VectorRepairError("another writer kept the store busy; run the same command again to continue")
    started = time.monotonic()
    try:
        counts = work(cursor)
        cursor.execute("COMMIT")
    except BaseException:
        if store.in_transaction:
            cursor.execute("ROLLBACK")
        raise
    held.append(time.monotonic() - started)
    time.sleep(pause)
    return counts


def _summary(counts: Counter, held: list[float], started: float) -> dict[str, Any]:
    ordered = sorted(held)
    return {
        **counts,
        "seconds": round(time.monotonic() - started, 1),
        "write_median_ms": round(ordered[len(ordered) // 2] * 1000, 1) if ordered else 0.0,
        "write_max_ms": round(ordered[-1] * 1000, 1) if ordered else 0.0,
    }


def _finish(store: apsw.Connection, store_path: Path) -> None:
    from .search_repo import clear_hybrid_search_cache

    store.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
    clear_hybrid_search_cache(str(store_path))


def repair(
    db_path: str | Path,
    repair_file: str | Path,
    *,
    apply: bool = False,
    limit: int | None = None,
    embed: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
    encode_batch: int = 256,
    write_batch: int = 16,
    pause: float = 0.05,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Re-embed the listed notes. Without `apply`, only say what would happen.

    Safe to stop and run again: a note whose vector already passes the test is skipped.
    """
    import numpy as np

    store_path, started = Path(db_path), time.monotonic()
    counts: Counter = Counter(repaired=0, already_good=0, changed=0, gone=0)
    held: list[float] = []
    with (
        closing(_open_repair_file(Path(repair_file), store_path)) as book,
        closing(_open_store(store_path, write=apply)) as store,
    ):
        # Similar lengths together: a batch costs as much as its longest text.
        listed = book.execute("SELECT chunk_id, content_sha FROM listed ORDER BY chars, chunk_id").fetchall()
        if apply:
            # Old vectors in the undo file, plus the same again for the store's WAL.
            need = _FREE_FLOOR_BYTES + 2 * _FLOAT_BYTES * min(len(listed), limit or len(listed))
            if shutil.disk_usage(Path(repair_file).parent).free < need:
                raise VectorRepairError("not enough free disk space for the undo data")
        planned = 0
        for page in _pages(listed, encode_batch):
            if limit is not None and planned >= limit:
                break
            todo: list[tuple[str, str, tuple[bytes, bytes]]] = []
            for chunk_id, content_sha in page:
                if limit is not None and planned >= limit:
                    break
                row = store.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
                old = _stored(store, chunk_id)
                if row is None or old is None:
                    counts["gone"] += 1
                elif not _is_foreign(old[0]):
                    counts["already_good"] += 1
                elif not row[0] or _sha(row[0]) != content_sha:
                    counts["changed"] += 1
                else:
                    todo.append((chunk_id, row[0], old))
                    planned += 1
            if not todo or not apply:
                continue
            if embed is None:
                embed = _local_embedder()
            vectors = np.asarray(embed([embedding_input(text) for _, text, _ in todo]), dtype=np.float32)
            if vectors.shape != (len(todo), EMBEDDING_DIM) or (float_scores(vectors) < FLOAT_CUT).any():
                raise VectorRepairError("the new vectors fail the same test; nothing from this batch was written")
            for part in _pages([(*item, vectors[i].tobytes()) for i, item in enumerate(todo)], write_batch):
                with book:
                    book.executemany(
                        "INSERT OR IGNORE INTO undo VALUES (?, ?, ?, ?)",
                        [(chunk_id, _sha(new), *old) for chunk_id, _, old, new in part],
                    )

                def write(cursor: Any, part=part) -> Counter:
                    done: Counter = Counter()
                    for chunk_id, text, old, new in part:
                        row = cursor.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
                        if row is None or row[0] != text or _stored(cursor, chunk_id) != old:
                            done["changed"] += 1
                            continue
                        _write_pair(cursor, chunk_id, new)
                        done["repaired"] += 1
                    return done

                counts.update(_in_transaction(store, write, pause, held))
            if on_progress:
                on_progress(counts["repaired"], len(listed))
        if apply:
            _finish(store, store_path)
        else:
            counts["would_repair"] = planned
    return {"listed": len(listed), **_summary(counts, held, started)}


def _local_embedder() -> Callable[[list[str]], Sequence[Sequence[float]]]:
    """This process's own model. The shared embed service would queue live searches behind us."""
    from .embeddings import EmbeddingModel

    model = EmbeddingModel(DEFAULT_MODEL)
    return lambda texts: model.embed_texts(texts, batch_size=32)


def undo(
    db_path: str | Path,
    repair_file: str | Path,
    *,
    apply: bool = False,
    write_batch: int = 16,
    pause: float = 0.05,
) -> dict[str, Any]:
    """Put the old vectors back, byte for byte, where the repair's vector is still the stored one."""
    store_path, started = Path(db_path), time.monotonic()
    counts: Counter = Counter(restored=0, not_ours=0)
    held: list[float] = []
    with (
        closing(_open_repair_file(Path(repair_file), store_path)) as book,
        closing(_open_store(store_path, write=apply)) as store,
    ):
        ids = [row[0] for row in book.execute("SELECT DISTINCT chunk_id FROM undo ORDER BY chunk_id")]
        for page in _pages(ids, write_batch):
            entries: dict[tuple[str, bytes], tuple[bytes, bytes]] = {
                (chunk_id, bytes(new_sha)): (old_float, old_binary)
                for chunk_id, new_sha, old_float, old_binary in book.execute(
                    f"SELECT chunk_id, new_sha, old_float, old_binary FROM undo WHERE chunk_id IN ({_marks(page)})",
                    tuple(page),
                )
            }

            def restore(cursor: Any, page=page, entries=entries) -> Counter:
                done: Counter = Counter()
                for chunk_id in page:
                    now = _stored(cursor, chunk_id)
                    old = entries.get((chunk_id, _sha(now[0]))) if now else None
                    if old is None:
                        done["not_ours"] += 1
                        continue
                    if apply:
                        _write_pair(cursor, chunk_id, *old)
                    done["restored"] += 1
                return done

            counts.update(_in_transaction(store, restore, pause, held) if apply else restore(store.cursor()))
        if apply:
            _finish(store, store_path)
        else:
            counts["would_restore"] = counts.pop("restored")
    return {"saved": len(ids), **_summary(counts, held, started)}
