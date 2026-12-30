"""A split ranking must see exactly the text index seen by the search."""

import apsw
import pytest


@pytest.mark.parametrize(
    "change",
    ["insert", "delete", "update", "merge", "optimize", "rank", "secure-delete", "replace-index"],
)
def test_snapshot_witness_detects_text_writes(tmp_path, change):
    path = str(tmp_path / "index.db")
    writer = apsw.Connection(path)
    writer.pragma("journal_mode", "wal")
    create = "CREATE VIRTUAL TABLE chunks_fts USING fts5(content)"
    writer.execute(create)
    if change == "secure-delete":
        writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('secure-delete', 1)")
    for i in range(8):
        writer.execute("INSERT INTO chunks_fts VALUES (?)", (f"red item{i}",))
    observer = apsw.Connection(path, flags=apsw.SQLITE_OPEN_READONLY)
    try:
        def records():
            return list(observer.execute("SELECT id, block FROM chunks_fts_data WHERE id IN (1, 10) ORDER BY id"))

        version = observer.pragma("data_version")
        before = records()
        if change == "insert":
            writer.execute("INSERT INTO chunks_fts VALUES ('red')")
        elif change in ("delete", "secure-delete"):
            writer.execute("DELETE FROM chunks_fts WHERE rowid = 1")
        elif change == "update":
            writer.execute("UPDATE chunks_fts SET content = 'tan item0' WHERE rowid = 1")
        elif change == "merge":
            writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('merge', -100)")
        elif change == "optimize":
            writer.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        elif change == "rank":
            writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('rank', 'bm25(2.0)')")
        else:
            writer.execute("DROP TABLE chunks_fts")
            writer.execute(create)
            for i in range(8):
                writer.execute("INSERT INTO chunks_fts VALUES (?)", (f"tan item{i}",))
            assert observer.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'red'").get == 0
            # A different index can have identical structure and averages.
            assert before == records()
        assert version != observer.pragma("data_version")
    finally:
        observer.close()
        writer.close()
