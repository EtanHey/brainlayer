import apsw
import pytest


@pytest.mark.parametrize(
    ("state", "replay"),
    [("missing", False)]  # Replay inserts a missing ID before checking retirement.
    + [
        (state, replay)
        for state in ("archived_at", "superseded_by", "archived", "superseded", "active", None)
        for replay in (False, True)
    ],
)
def test_retirement_requires_active_kept_note(tmp_path, state, replay):
    from brainlayer import drain
    from brainlayer.dedupe import ensure_dedupe_schema

    conn = apsw.Connection(str(tmp_path / "fixture.db"))
    try:
        conn.execute(
            "CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT, content_type TEXT, status TEXT DEFAULT 'active',"
            " tags TEXT, importance REAL, created_at TEXT, invalid_at TEXT)"
        )
        ensure_dedupe_schema(conn)
        conn.execute("INSERT INTO chunks(id,content,content_type) VALUES ('old','Use amber tiles','decision')")
        tables = ("chunk_vectors", "chunk_vectors_binary")
        for table in tables:
            conn.execute(f"CREATE TABLE {table}(chunk_id TEXT PRIMARY KEY, embedding BLOB)")
            conn.execute(f"INSERT INTO {table} VALUES ('old',x'1234'),('other',x'5678')")
        content = "Use cobalt tiles for the invented test grid."
        if state != "missing":
            conn.execute("INSERT INTO chunks(id,content,content_type) VALUES ('kept',?,'decision')", (content,))
            if state == "archived_at":
                conn.execute("UPDATE chunks SET archived_at='2026-01-01' WHERE id='kept'")
            elif state == "superseded_by":
                conn.execute("UPDATE chunks SET superseded_by='later' WHERE id='kept'")
            else:
                conn.execute("UPDATE chunks SET status=? WHERE id='kept'", (state,))

        def snapshot():
            row = conn.execute("SELECT * FROM chunks WHERE id='old'").fetchone()
            vectors = [list(conn.execute(f"SELECT * FROM {table} ORDER BY chunk_id")) for table in tables]
            return row, vectors

        before = snapshot()
        with conn:
            if replay:
                event = {"chunk_id": "kept", "content": content, "supersedes": "old", "memory_type": "decision"}
                assert drain._apply_store(conn, event).chunk_id == "kept"
            else:
                drain._apply_store_supersedes(conn, "old", "kept")
        if state in ("active", None):
            assert conn.execute("SELECT status,superseded_by FROM chunks WHERE id='old'").fetchone() == (
                "superseded",
                "kept",
            )
            assert snapshot()[1] == [[("other", bytes.fromhex("5678"))]] * 2
        else:
            assert snapshot() == before
    finally:
        conn.close()
