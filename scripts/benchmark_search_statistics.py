"""Run from checkout root with PYTHONPATH=src. Uses only a disposable VectorStore."""

import os
import tempfile
import time
from pathlib import Path

import apsw

import brainlayer
from brainlayer.vector_store import VectorStore

INSERT = """
WITH RECURSIVE seq(i) AS (VALUES(?) UNION ALL SELECT i+1 FROM seq WHERE i<?)
INSERT INTO chunks(id,content,metadata,source_file,project,content_type,source,tags,importance)
SELECT 'note-'||i, CASE WHEN i%1000=0 THEN 'orchid' ELSE 'other' END,
'{}','fixture','p'||(i%12),'user_message','test','["sample"]',i%10 FROM seq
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
            ("orchid", "p0", "test", 0, 10),
        )
        yield query + " AND (c.tags LIKE ?) AND c.rowid>? ORDER BY c.rowid ASC LIMIT ?", ("orchid", '%"sample"%', 0, 10)
        yield f"SELECT rowid FROM {table} WHERE {table} MATCH ? LIMIT ?", ("tags:sample", 10)
        yield (
            f"SELECT rowid,rank FROM {table} WHERE {table} MATCH ? AND +rowid IN (SELECT value FROM json_each(?))",
            ("orchid", "[1000,2000]"),
        )
        yield (
            f"SELECT {COLUMNS} FROM {table} f CROSS JOIN chunks c ON c.id=f.chunk_id WHERE f.rowid=? AND {VISIBLE}",
            (1000,),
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


if __name__ == "__main__":
    Path(".build.noindex").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=".build.noindex") as root:
        path = Path(root).resolve() / "notes.db"
        print(brainlayer.__file__, apsw.sqlitelibversion())
        store = VectorStore(path)
        db = store.conn
        other = apsw.Connection(str(path))
        other.set_busy_timeout(0)
        db.execute(INSERT, (1, 200000))
        print(db.execute("SELECT count(*) FROM chunks").fetchone(), db.pragma("page_size"))
        old = measure(db, other, 0)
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
        assert baseline == snapshot(db)
        db.execute(INSERT, (200001, 201000))
        assert [p for p, _ in baseline] == [p for p, _ in snapshot(db)]
        print("12 plans identical in all three states, old and new results identical")
        other.close()
        store.close()
