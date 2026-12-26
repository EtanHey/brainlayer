"""Statement-level startup checks on real, isolated SQLite stores."""

import json

import apsw
import pytest

from brainlayer.doctor import _roundtrip_probe
from brainlayer.maintenance import MaintenanceConfig, _doctor_roundtrip, _store_roundtrip
from brainlayer.vector_store import VectorStore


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


def test_roundtrip_skips_full_init(populated, statements, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_RUNTIME_STORE", "runtime")
    opens = []
    original = VectorStore._init_db

    def record(store):
        opens.append(store.db_path)
        return original(store)

    monkeypatch.setattr(VectorStore, "_init_db", record)
    ok, _, reason = _roundtrip_probe(populated, 2)
    assert ok, reason
    assert (opens, refills(statements)) == ([], [])


def test_complete_open_skips_refills(populated, statements):
    with VectorStore(populated):
        pass
    assert not refills(statements)


def test_probe_reports_drift_without_repair(populated, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_RUNTIME_STORE", "runtime")
    with apsw.Connection(str(populated)) as conn:
        conn.execute("DROP TRIGGER chunks_fts_insert")
    ok, _, reason = _roundtrip_probe(populated, 2)
    assert not ok and "fingerprint mismatch" in reason and "chunks_fts_insert" in reason
    receipt = populated.with_suffix(".json")
    config = MaintenanceConfig(db_path=populated, store_roundtrip_fn=_doctor_roundtrip, store_roundtrip_path=receipt)
    _store_roundtrip(config)
    recorded = json.loads(receipt.read_text())
    assert recorded["ok"] is False and recorded["reason"] == reason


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
