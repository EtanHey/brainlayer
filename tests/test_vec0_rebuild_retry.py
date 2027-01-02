"""A failed vec0 restore can leave the only complete vectors in a recovery table."""

import struct
import sys
from contextlib import closing

import pytest

from scripts import rebuild_vec0_tables as rebuild

FLOAT = "chunk_vectors"
BINARY = "chunk_vectors_binary"
VECTORS = {
    FLOAT: {"alpha": struct.pack("1024f", *([1.0] * 1024)), "beta": bytes(4096)},
    BINARY: {"alpha": b"\x55" * 128, "beta": b"\xaa" * 128},
}


def rows(conn, table):
    return dict(conn.execute(f"SELECT chunk_id, embedding FROM {table}"))


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "invented.db"
    with closing(rebuild.make_conn(path)) as conn:
        conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO chunks VALUES ('alpha'), ('beta')")
        for table, kind in [(FLOAT, "FLOAT"), (BINARY, "BIT")]:
            conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0(chunk_id TEXT PRIMARY KEY, embedding {kind}[1024])")
            value = "vec_bit(?)" if table == BINARY else "?"
            conn.executemany(f"INSERT INTO {table}(chunk_id, embedding) VALUES (?, {value})", VECTORS[table].items())
    return path


@pytest.mark.parametrize("entry", ["direct", "cli"])
@pytest.mark.parametrize(
    "table,backup,repair",
    [(FLOAT, "_tmp_vec_backup", rebuild.rebuild_float32), (BINARY, "_tmp_binvec_backup", rebuild.rebuild_binary)],
)
def test_retry_preserves_recovery(database, monkeypatch, table, backup, repair, entry):
    restored = []

    def fail_second_insert(cursor, sql, bindings):
        if sql.startswith(f"INSERT INTO {table} "):
            if restored:
                raise RuntimeError("simulated second insert failure")
            restored.append(bindings[0])
        return True

    with closing(rebuild.make_conn(database)) as conn:
        conn.set_exec_trace(fail_second_insert)
        with pytest.raises(RuntimeError, match=f"1 errors.*{backup}"):
            repair(conn)

    with closing(rebuild.make_conn(database)) as conn:
        partial = {restored[0]: VECTORS[table][restored[0]]}
        assert rows(conn, table) == partial
        assert rows(conn, backup) == VECTORS[table]
        version = conn.pragma("schema_version")

    refusal = None
    try:
        if entry == "cli":
            monkeypatch.setattr(sys, "argv", ["rebuild_vec0_tables.py", "--db-path", str(database)])
            rebuild.main()
        else:
            with closing(rebuild.make_conn(database)) as conn:
                repair(conn)
    except RuntimeError as exc:
        refusal = str(exc)

    with closing(rebuild.make_conn(database)) as conn:
        saved = rows(conn, backup) if conn.table_exists("main", backup) else {}
        assert saved == VECTORS[table], f"retry left {list(rows(conn, table))} and saved {list(saved)}"
        assert rows(conn, table) == partial
        other = BINARY if table == FLOAT else FLOAT
        assert rows(conn, other) == VECTORS[other]
        assert conn.pragma("schema_version") == version
    assert refusal and backup in refusal
    assert f"2 vectors, 1 of them not in {table}. Restore them" in refusal


def test_binary_retry_after_all_inserts_failed(database):
    def fail_insert(cursor, sql, bindings):
        if sql.startswith("INSERT INTO chunk_vectors_binary "):
            raise RuntimeError("simulated insert failure")
        return True

    with closing(rebuild.make_conn(database)) as conn:
        conn.set_exec_trace(fail_insert)
        with pytest.raises(RuntimeError, match="2 errors.*_tmp_binvec_backup"):
            rebuild.rebuild_binary(conn)

    with closing(rebuild.make_conn(database)) as conn:
        assert rows(conn, BINARY) == {}
        assert rows(conn, "_tmp_binvec_backup") == VECTORS[BINARY]
        with pytest.raises(RuntimeError, match="_tmp_binvec_backup"):
            rebuild.rebuild_binary(conn)
        assert rows(conn, "_tmp_binvec_backup") == VECTORS[BINARY]


def test_fresh_rebuild_preserves_bytes_and_cleans_up(database, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["rebuild_vec0_tables.py", "--db-path", str(database)])
    rebuild.main()
    with closing(rebuild.make_conn(database)) as conn:
        assert rows(conn, FLOAT) == VECTORS[FLOAT]
        assert rows(conn, BINARY) == VECTORS[BINARY]
        assert not conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('_tmp_vec_backup', '_tmp_binvec_backup')"
        ).fetchall()


@pytest.mark.parametrize("dropped", [False, True])
def test_refusal_says_which_side_is_complete(database, dropped):
    with closing(rebuild.make_conn(database)) as conn:
        conn.execute("CREATE TABLE _tmp_vec_backup (chunk_id TEXT PRIMARY KEY, embedding BLOB)")
        conn.execute("INSERT INTO _tmp_vec_backup SELECT chunk_id, embedding FROM chunk_vectors LIMIT 1")
        if dropped:
            conn.execute("DROP TABLE chunk_vectors")
        expected = (
            "1 of them not in chunk_vectors. Restore"
            if dropped
            else "0 of them not in chunk_vectors. The vectors can still differ, .* Compare them before you drop _tmp_vec_backup"
        )
        with pytest.raises(RuntimeError, match=expected):
            rebuild.rebuild_float32(conn)
