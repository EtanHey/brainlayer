"""Run from checkout root with PYTHONPATH=src. Uses only a disposable VectorStore."""

import inspect
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import apsw

import brainlayer
from brainlayer.observability_indexes import INDEXES
from brainlayer.store import embed_pending_chunks
from brainlayer.vector_store import VectorStore, skip_connection_hooks

INSERT = """
WITH RECURSIVE seq(i) AS (VALUES(?) UNION ALL SELECT i+1 FROM seq WHERE i<?)
INSERT INTO chunks(id,content,metadata,source_file,project,content_type,source,tags,importance,
                   created_at,archived_at,superseded_by,status,content_class,conversation_id)
SELECT 'note-'||i, CASE WHEN i%1000=2 THEN 'orchid' ELSE 'other' END,
'{}','fixture'||(i/400),CASE WHEN i%10<>0 THEN 'big' WHEN i%100<>0 THEN 'p'||(i%37) END,
CASE WHEN i%10<8 THEN 'assistant_text' WHEN i%10=8 THEN 'ai_code' ELSE 'user_message' END,
CASE WHEN i%40=0 THEN 'mcp' WHEN i%50=1 THEN 't3' ELSE 'test' END,'["sample"]',i%10,
strftime('%Y-%m-%dT%H:%M:%SZ',1735689600+i*100,'unixepoch'),
CASE WHEN i%5<2 THEN '2026-10-01' END, CASE WHEN i%50=3 THEN 'note-'||(i+1) END,
'active','knowledge','s'||(i/400) FROM seq
"""
COLUMNS = """c.rowid,c.id,c.content,c.source_file,c.project,c.content_type,c.importance,
c.created_at,c.summary,c.tags,c.conversation_id,c.source,f.rank,c.source_class"""
VISIBLE = """c.content IS NOT NULL AND c.content != '' AND c.superseded_by IS NULL
AND c.aggregated_into IS NULL AND c.archived_at IS NULL
AND (c.source_class IS NULL OR c.source_class NOT IN ('desktop','agent-thinking','brain-worker'))"""


def searches():
    for table in ("chunks_fts", "chunks_fts_trigram"):
        query = f"SELECT {COLUMNS} FROM {table} f JOIN chunks c ON c.id=f.chunk_id WHERE {table} MATCH ? AND {VISIBLE}"
        yield query + " ORDER BY f.rank LIMIT ?", ("orchid", 10)
        yield (
            query
            + " AND (c.project=? OR c.project IS NULL) AND c.source=? AND c.importance>=? ORDER BY f.rank LIMIT ?",
            ("orchid", "big", "test", 0, 10),
        )
        yield query + " AND (c.tags LIKE ?) AND c.rowid>? ORDER BY c.rowid ASC LIMIT ?", ("orchid", '%"sample"%', 0, 10)
        yield f"SELECT rowid FROM {table} WHERE {table} MATCH ? LIMIT ?", ("tags:sample", 10)
        yield (
            f"SELECT rowid,rank FROM {table} WHERE {table} MATCH ? AND +rowid IN (SELECT value FROM json_each(?))",
            ("orchid", "[1002,2002]"),
        )
        yield (
            f"SELECT {COLUMNS} FROM {table} f CROSS JOIN chunks c ON c.id=f.chunk_id WHERE f.rowid=? AND {VISIBLE}",
            (1002,),
        )


def snapshot(db):
    return [
        (list(db.execute("EXPLAIN QUERY PLAN " + sql, args)), list(db.execute(sql, args))) for sql, args in searches()
    ]


def measure(db, other, limit):
    blocked = False

    def compete():
        nonlocal blocked
        if not blocked:
            try:
                other.execute("BEGIN IMMEDIATE")
            except apsw.BusyError:
                blocked = True
            else:
                other.execute("ROLLBACK")
        return False

    previous = db.pragma("analysis_limit")
    db.pragma("analysis_limit", limit)
    db.pragma("shrink_memory")
    db.status(apsw.SQLITE_DBSTATUS_CACHE_MISS, True)
    db.set_progress_handler(compete, 1000)
    start = time.perf_counter()
    try:
        db.execute("ANALYZE chunks")
    finally:
        elapsed = time.perf_counter() - start
        db.set_progress_handler(None)
        misses = db.status(apsw.SQLITE_DBSTATUS_CACHE_MISS)[0]
        db.pragma("analysis_limit", previous)
    print(f"{limit=} {elapsed=} {misses=} {blocked=} load={os.getloadavg()}")
    assert blocked and db.pragma("analysis_limit") == previous
    other.execute("BEGIN IMMEDIATE")
    other.execute("ROLLBACK")
    return misses


def pending(db, label):
    # Read the actual selection statement without loading a model or publishing vectors.
    sql = inspect.getsource(embed_pending_chunks).split('"""')[3]
    plan = [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + sql, (10,))]
    steps = 0

    def count():
        nonlocal steps
        steps += 1
        return False

    db.set_progress_handler(count, 1)
    try:
        rows = list(db.execute(sql, (10,), can_cache=False))
    finally:
        db.set_progress_handler(None)
    stats = dict(db.execute("SELECT idx,stat FROM sqlite_stat1 WHERE tbl='chunks'"))
    print(label, stats.get("idx_chunks_status"), stats.get("idx_chunks_project"), plan, steps)
    assert len(rows) == 10
    return plan, steps, rows


if __name__ == "__main__":
    Path(".build.noindex").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=".build.noindex") as root:
        path = Path(root).resolve() / "notes.db"
        print(brainlayer.__file__, apsw.sqlitelibversion())
        store = VectorStore(path)
        db = store.conn
        other = apsw.Connection(str(path))
        other.set_busy_timeout(0)
        for start in range(1, 300001, 20000):
            db.execute(INSERT, (start, start + 19999))
        for statement in INDEXES:
            db.execute(statement)
        print(db.execute("SELECT count(*) FROM chunks").fetchone(), db.pragma("page_size"))
        store.close()
        store = VectorStore(path)
        db = store.conn
        initial = pending(db, "ordinary open, missing stats")
        old = measure(db, other, 0)
        assert initial == pending(db, "APSW full")
        store.close()
        other.close()
        # A pre-existing full sample made without APSW's STAT4 histograms.
        plain = sqlite3.connect(path)
        try:
            plain.execute("ANALYZE chunks")
        finally:
            plain.close()
        with skip_connection_hooks("connection_optimize"):
            db = apsw.Connection(str(path))
            other = apsw.Connection(str(path))
        other.set_busy_timeout(0)
        full = pending(db, "base full")
        db.close()
        store = VectorStore(path)
        db = store.conn
        assert full == pending(db, "preserved full")
        for table in ("chunks_fts", "chunks_fts_trigram"):
            db.execute("ANALYZE " + table)
        print(list(db.execute("SELECT tbl,count(*) FROM sqlite_stat1 WHERE tbl LIKE 'chunks%' GROUP BY tbl")))
        assert not list(db.execute("SELECT * FROM sqlite_stat1 WHERE tbl IN ('chunks_fts','chunks_fts_trigram')"))
        baseline = snapshot(db)
        for plan, rows in baseline:
            print([row[-1] for row in plan], len(rows))
            assert rows
        new = measure(db, other, 1000)
        assert new < old
        limited = pending(db, "limited")
        assert baseline == snapshot(db)
        store.close()
        store = VectorStore(path)
        db = store.conn
        reopened = pending(db, "ordinary open after limit")
        assert full[2] == limited[2] == reopened[2]
        assert limited[1] > full[1]
        db.execute(INSERT, (300001, 301000))
        assert [p for p, _ in baseline] == [p for p, _ in snapshot(db)]
        print("12 plans identical in all three states, old and new results identical")
        other.close()
        store.close()
