"""Statement-level startup checks on real, isolated SQLite stores."""

import json
import sqlite3
from contextlib import closing

import apsw
import pytest

from brainlayer.doctor import _roundtrip_probe
from brainlayer.maintenance import MaintenanceConfig, _doctor_roundtrip, _store_roundtrip
from brainlayer.runtime_store import open_writer_store
from brainlayer.vector_store import (
    VectorStore,
    _default_write_busy_timeout_ms,
    skip_connection_hooks,
    temporary_write_busy_timeout_ms,
)


@pytest.fixture
def populated(tmp_path):
    path = tmp_path / "startup.db"
    with VectorStore(path) as store:
        store.conn.executemany(
            "INSERT INTO chunks(id, content, metadata, source_file, tags, content_class) VALUES (?, 'text', '{}', 'f', ?, ?)",
            [
                ("a", '["x","y","x"]', "knowledge"),
                ("b", "[]", "operational"),
                ("c", "[null]", "knowledge"),
                ("d", '[""]', "knowledge"),
                ("e", '{"key":false,"other":null}', "knowledge"),
                ("f", "null", "knowledge"),
                ("g", "3", "knowledge"),
                ("h", "invalid", "knowledge"),
                ("i", "[{},[1],true,1.5]", "knowledge"),
            ],
        )
    return path


@pytest.fixture
def statements():
    sql = []

    def observe(event):
        if not event.get("trigger"):
            sql.append(" ".join(event["sql"].lower().split()))

    def attach(connection):
        connection.trace_v2(apsw.SQLITE_TRACE_STMT, observe, id=observe)

    apsw.connection_hooks.append(attach)
    try:
        yield sql
    finally:
        apsw.connection_hooks.remove(attach)


def refills(statements):
    return [
        sql
        for sql in statements
        if sql.startswith("insert") and ("into chunk_tags" in sql or "into chunk_fts_rowids" in sql) and "select" in sql
    ]


@pytest.fixture
def full_opens(monkeypatch, populated):
    monkeypatch.setenv("BRAINLAYER_RUNTIME_STORE", "runtime")
    opens = []
    original = VectorStore._init_db

    def record(store):
        opens.append(store.db_path)
        return original(store)

    monkeypatch.setattr(VectorStore, "_init_db", record)
    return opens


def nightly(path):
    receipt = path.with_suffix(".json")
    config = MaintenanceConfig(db_path=path, store_roundtrip_fn=_doctor_roundtrip, store_roundtrip_path=receipt)
    _store_roundtrip(config)
    return json.loads(receipt.read_text())


def test_roundtrip_skips_full_init(populated, statements, full_opens):
    recorded = nightly(populated)
    assert recorded["ok"], recorded
    assert (full_opens, refills(statements)) == ([], [])


def test_complete_open_skips_refills(populated, statements):
    with VectorStore(populated):
        pass
    assert not refills(statements)


def tool_rebuild(conn):
    # BrainDatabase.swift's legacy ensureTrigramFTSSchemaAndTriggers and triggerTrigramRebuild.
    columns = "content, summary, tags, resolved_query, key_facts, resolved_queries"
    values = ", ".join(f"new.{name}" for name in columns.split(", "))
    insert = f"INSERT INTO chunks_fts_trigram({columns}, chunk_id) VALUES ({values}, new.id);"
    delete = "DELETE FROM chunks_fts_trigram WHERE chunk_id = old.id;"
    for suffix, event, body in (
        ("insert", "INSERT", insert),
        ("delete", "DELETE", delete),
        ("update", f"UPDATE OF {columns}", delete + insert),
    ):
        conn.execute(f"DROP TRIGGER IF EXISTS chunks_fts_trigram_{suffix}")
        conn.execute(f"CREATE TRIGGER chunks_fts_trigram_{suffix} AFTER {event} ON chunks BEGIN {body} END")
    last = 0
    while upper := conn.execute(
        "SELECT max(rowid) FROM (SELECT rowid FROM chunks WHERE rowid>? ORDER BY rowid LIMIT 1000)", (last,)
    ).fetchone()[0]:
        with conn:
            conn.execute(
                "DELETE FROM chunks_fts_trigram WHERE chunk_id IN (SELECT id FROM chunks WHERE rowid>? AND rowid<=?)",
                (last, upper),
            )
            conn.execute(
                f"INSERT INTO chunks_fts_trigram({columns}, chunk_id) "
                f"SELECT {columns}, id FROM chunks WHERE rowid>? AND rowid<=? ORDER BY rowid ASC",
                (last, upper),
            )
        last = upper


def assert_trigram(conn):
    expected = list(conn.execute("SELECT id, content FROM chunks ORDER BY id"))
    assert list(conn.execute("SELECT chunk_id, content FROM chunks_fts_trigram ORDER BY chunk_id")) == expected
    assert list(
        conn.execute(
            "SELECT p.chunk_id, f.chunk_id FROM chunk_fts_rowids p LEFT JOIN chunks_fts_trigram f "
            "ON f.rowid=p.trigram_rowid WHERE p.trigram_rowid IS NOT NULL ORDER BY p.chunk_id"
        )
    ) == [(key, key) for key, _ in expected]


@pytest.mark.parametrize("count", [20, 1002])
def test_full_start_after_tool(tmp_path, count, statements):
    path = tmp_path / "renumbered.db"
    with VectorStore(path) as store:
        with store.conn:
            store.conn.executemany(
                "INSERT INTO chunks(id, content, metadata, source_file, content_class) VALUES (?, ?, '{}', 'f', 'knowledge')",
                [(f"n{i:04}", f"alpha {i}") for i in range(count)],
            )
            store.conn.execute("DELETE FROM chunks WHERE id='n0004'")
        tool_rebuild(store.conn)
    statements.clear()
    with VectorStore(path) as store:
        assert_trigram(store.conn)
    assert len(refills(statements)) == 3
    with open_writer_store(path) as writer:
        writer.update_chunk("n0010", content="replacement zebra")
        assert_trigram(writer.conn)


@pytest.mark.parametrize("damage", ["tool", "older", "missing", "pointers"])
def test_nightly_repairs_schema(populated, full_opens, damage):
    others = dict(VectorStore._PIDFILE_REFS)  # an earlier test may have left its own store open
    with apsw.Connection(str(populated)) as conn:
        if damage == "tool":
            tool_rebuild(conn)
        elif damage == "pointers":
            conn.execute("DROP TABLE chunk_fts_rowids")
        else:
            conn.execute("DROP TRIGGER chunks_fts_update")
            if damage == "older":
                conn.execute("CREATE TRIGGER chunks_fts_update AFTER UPDATE ON chunks BEGIN SELECT 1; END")
    recorded = nightly(populated)
    assert recorded["ok"] and "repair" in recorded["reason"] and "vector_retrieved" in recorded["reason"], recorded
    assert full_opens == [populated]
    with open_writer_store(populated) as writer:
        assert not writer.conn.in_transaction
        assert not list(writer.conn.execute("SELECT id FROM chunks WHERE id LIKE 'doctor-probe-%'"))
    assert VectorStore._PIDFILE_REFS == others


def test_recheck_failure_is_recorded_once(populated, full_opens, monkeypatch):
    with apsw.Connection(str(populated)) as conn:
        conn.execute("DROP TRIGGER chunks_fts_insert")
    original = VectorStore._init_db

    def still_old(store):
        original(store)
        store.conn.execute("DROP TRIGGER chunks_fts_insert")

    monkeypatch.setattr(VectorStore, "_init_db", still_old)
    recorded = nightly(populated)
    assert not recorded["ok"] and "repair" in recorded["reason"] and "chunks_fts_insert" in recorded["reason"]
    assert full_opens == [populated]


@pytest.mark.parametrize("state", ["missing", "empty", "busy", "unrelated"])
def test_no_repair_for_other_failures(populated, full_opens, state):
    path = populated if state in ("busy", "unrelated") else populated.with_name("other.db")
    if state == "empty":
        path.touch()
    if state == "unrelated":
        with apsw.Connection(str(populated)) as conn:
            conn.execute("DROP INDEX idx_chunks_content_hash")
    with apsw.Connection(str(populated)) as conn:
        if state == "busy":
            conn.execute("UPDATE chunks SET content='locked' WHERE id='a'")
        with temporary_write_busy_timeout_ms(5):
            ok, _, reason = _roundtrip_probe(path, 0)
        assert not ok and not full_opens, reason
        if state == "busy":
            assert "locked" in reason
        if state == "missing":
            assert not path.exists()


def test_rebuild_rolls_back_index_and_pointers(populated):
    with open_writer_store(populated) as store:
        conn = store.conn
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id='a'")

        def snapshot():
            return (
                list(conn.execute("SELECT rowid, chunk_id FROM chunks_fts ORDER BY rowid")),
                list(conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY chunk_id")),
            )

        before = snapshot()

        def interrupt(cursor, sql, bindings):
            if sql.strip().startswith("INSERT INTO chunk_fts_rowids"):
                raise RuntimeError("cut off")
            return True

        conn.exec_trace = interrupt
        with pytest.raises(RuntimeError, match="cut off"):
            store.rebuild_fts5()
        conn.exec_trace = None
        assert not conn.in_transaction
        assert snapshot() == before


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM chunk_tags WHERE chunk_id='d'",
        "DELETE FROM chunk_tags WHERE chunk_id='a' AND tag='y'",
        "DELETE FROM chunk_tags WHERE chunk_id<'g'",
        "DELETE FROM chunk_fts_rowids WHERE chunk_id='a'",
        "UPDATE chunk_fts_rowids SET fts_rowid=NULL WHERE chunk_id='a'",
        "UPDATE chunk_fts_rowids SET trigram_rowid=NULL WHERE chunk_id='a'",
        "UPDATE chunk_fts_rowids SET operational_rowid=NULL WHERE chunk_id='b'",
        "DELETE FROM chunk_fts_rowids WHERE chunk_id<'g'",
    ],
)
def test_incomplete_open(populated, damage):
    def snapshot(conn):
        return (
            list(conn.execute("SELECT * FROM chunk_tags ORDER BY 1,2")),
            list(conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY 1")),
        )

    with apsw.Connection(str(populated)) as conn:
        complete = snapshot(conn)
        conn.execute(damage)
        assert snapshot(conn) != complete
    with VectorStore(populated) as store:
        assert snapshot(store.conn) == complete


def test_explicit_repair_corrects_wrong_pointers(populated, monkeypatch):
    with apsw.Connection(str(populated)) as conn:
        conn.execute("UPDATE chunk_fts_rowids SET fts_rowid=2, trigram_rowid=2 WHERE chunk_id='a'")
        conn.execute("UPDATE chunk_fts_rowids SET operational_rowid=99 WHERE chunk_id='b'")
    monkeypatch.setenv("BRAINLAYER_REPAIR", "1")
    with VectorStore(populated) as store:
        for table, column in [
            ("chunks_fts", "fts_rowid"),
            ("chunks_fts_trigram", "trigram_rowid"),
            ("chunks_fts_operational", "operational_rowid"),
        ]:
            indexed = dict(store.conn.execute(f"SELECT chunk_id, rowid FROM {table}"))
            mapped = dict(
                store.conn.execute(f"SELECT chunk_id, {column} FROM chunk_fts_rowids WHERE {column} IS NOT NULL")
            )
            assert indexed and mapped == indexed


def test_healthy_checks_allow_another_writer(populated, statements, monkeypatch):
    monkeypatch.setattr(VectorStore, "_INIT_MAX_RETRIES", 1)
    other = apsw.Connection(str(populated))
    other.execute("INSERT INTO agent_profiles VALUES ('seed', '{}', 0, NULL)")
    other.execute("ANALYZE")
    other.set_busy_timeout(0)
    schema = other.pragma("schema_version")
    writes = []
    statements.clear()

    def write_during_check(cursor, sql, bindings):
        if "json_each(CASE WHEN json_valid(c.tags)" in sql or "COUNT(fts_rowid)" in sql:
            # The opener cannot advance until this independent write commits.
            try:
                other.execute("INSERT INTO agent_profiles VALUES (?, '{}', 0, NULL)", (str(len(writes)),))
            except apsw.BusyError as exc:
                raise apsw.BusyError("competitor INSERT INTO agent_profiles blocked") from exc
            writes.append(cursor.connection.txn_state("main"))
        return True

    def attach(conn):
        conn.set_exec_trace(write_during_check)

    apsw.connection_hooks.append(attach)
    try:
        with VectorStore(populated) as store:
            assert not store.conn.in_transaction
            assert not store.conn.pragma("query_only")
            assert store.conn.pragma("schema_version") == schema
            assert store.conn.total_changes() == 0
    finally:
        apsw.connection_hooks.remove(attach)
        other.close()
    assert writes == [apsw.SQLITE_TXN_READ, apsw.SQLITE_TXN_READ]
    assert "begin immediate" not in statements


def test_recheck_after_another_writer_repaired_tags(populated, statements):
    other = apsw.Connection(str(populated))
    other.execute("DELETE FROM chunk_tags WHERE chunk_id='a' AND tag='y'")
    repaired = []

    def repair_before_lock(cursor, sql, bindings):
        if sql == "BEGIN IMMEDIATE":
            other.execute("INSERT INTO chunk_tags VALUES ('a', 'y')")
            other.execute("UPDATE chunk_fts_rowids SET operational_rowid=NULL WHERE chunk_id='b'")
            repaired.append(True)
        return True

    def attach(conn):
        conn.set_exec_trace(repair_before_lock)

    apsw.connection_hooks.append(attach)
    try:
        with VectorStore(populated) as store:
            assert store.conn.execute("SELECT operational_rowid FROM chunk_fts_rowids WHERE chunk_id='b'").get
    finally:
        apsw.connection_hooks.remove(attach)
        other.close()
    assert repaired == [True]
    assert len(refills(statements)) == 1
    assert "operational_rowid" in refills(statements)[0]


def test_interrupted_open_rolls_back_partial_repair(populated):
    other = apsw.Connection(str(populated))
    other.execute("DELETE FROM chunk_tags WHERE chunk_id='a' AND tag='y'")
    other.execute("DELETE FROM chunk_fts_rowids WHERE chunk_id='a'")

    def interrupt(cursor, sql, bindings):
        if sql.strip().startswith("INSERT INTO chunk_fts_rowids"):
            raise KeyboardInterrupt
        return True

    def attach(conn):
        conn.set_exec_trace(interrupt)

    apsw.connection_hooks.append(attach)
    try:
        with pytest.raises(KeyboardInterrupt):
            VectorStore(populated)
    finally:
        apsw.connection_hooks.remove(attach)
        other.close()

    tag = "SELECT tag FROM chunk_tags WHERE chunk_id='a' AND tag='y'"
    with VectorStore(populated, readonly=True) as reader:
        assert reader.conn.execute(tag).fetchone() is None
    with VectorStore(populated) as store:
        assert store.conn.execute(tag).fetchone() == ("y",)
        pointer = (
            "SELECT f.chunk_id FROM chunk_fts_rowids p JOIN chunks_fts_trigram f "
            "ON f.rowid=p.trigram_rowid WHERE p.chunk_id='a'"
        )
        assert store.conn.execute(pointer).fetchone() == ("a",)


@pytest.mark.parametrize("repair", [False, True])
def test_full_open_collects_missing_statistics(tmp_path, repair):
    path = tmp_path / "statistics.db"
    with skip_connection_hooks("connection_optimize"), VectorStore(path) as seed:
        seed.conn.execute("""
            WITH RECURSIVE notes(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM notes WHERE i<5000)
            INSERT INTO chunks(id, content, metadata, source_file)
            SELECT CAST(i AS TEXT), 'sample', '{}', 'invented' FROM notes
        """)
        if repair:
            seed.conn.execute("DROP INDEX idx_chunk_tags_tag")
        assert not seed.conn.execute("SELECT 1 FROM sqlite_schema WHERE name='sqlite_stat1'").get
    with VectorStore(path) as reopened:
        assert reopened.conn.execute("SELECT count(*) FROM sqlite_stat1 WHERE tbl='chunks'").get > 0
        assert reopened.conn.pragma("busy_timeout") == _default_write_busy_timeout_ms()


def test_open_does_not_wait_for_statistics_writer(tmp_path, monkeypatch):
    original = apsw.bestpractice.connection_optimize
    attempts = []

    def observe(conn):
        attempts.append((conn.in_transaction, conn.pragma("busy_timeout")))
        original(conn)

    path = tmp_path / "busy.db"
    with skip_connection_hooks("connection_optimize"), VectorStore(path) as seed:
        seed.conn.execute("INSERT INTO chunks(id, content, metadata, source_file) VALUES ('a', 'text', '{}', 'f')")
    with skip_connection_hooks("connection_optimize"):
        other = apsw.Connection(str(path))
    with closing(other):
        other.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(apsw.bestpractice, "connection_optimize", observe)
        with VectorStore(path) as store:
            assert attempts == [(False, 0)]
            assert store.conn.pragma("busy_timeout") == _default_write_busy_timeout_ms()
            assert other.txn_state("main") == apsw.SQLITE_TXN_WRITE


def test_statistics_error_is_reported_without_failing_open(populated, monkeypatch, caplog):
    def fail(conn):
        raise apsw.SQLError("unexpected optimize failure")

    monkeypatch.setattr(apsw.bestpractice, "connection_optimize", fail)
    with VectorStore(populated) as store:
        assert store.conn.pragma("busy_timeout") == _default_write_busy_timeout_ms()
        assert "Could not refresh SQLite planner statistics" in caplog.text


def test_code_intelligence_view_survives_two_full_opens(populated, statements):
    from brainlayer.pipeline.code_intelligence import _ensure_reconciliation_schema

    with closing(sqlite3.connect(populated)) as conn:
        _ensure_reconciliation_schema(conn)
        conn.commit()
        version = conn.execute("PRAGMA schema_version").fetchone()[0]
    statements.clear()
    for _ in range(2):
        with skip_connection_hooks("connection_optimize"), VectorStore(populated) as store:
            assert store.conn.pragma("schema_version") == version
    assert "begin immediate" not in statements
