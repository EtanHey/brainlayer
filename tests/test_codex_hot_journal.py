"""Codex folder imports after an interrupted rollback-mode transaction."""

import os
import subprocess
import sys

import apsw
import pytest


@pytest.mark.parametrize("readonly", [False, True])
def test_folder_recovers_hot_journal(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch, readonly):
    from brainlayer import runtime_store
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "claims"))
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / "invented.jsonl").write_text('{"type":"session_meta","payload":{"id":"invented"}}\n')
    db = tmp_path / "store.db"
    VectorStore(db).close()
    opens = []
    reader = runtime_store.ReadonlyStore
    acquire = VectorStore._acquire_writer_pidfile

    def counted_reader(path):
        opens.append("reader")
        return reader(path)

    def counted_writer(store):
        opens.append("writer")
        return acquire(store)

    monkeypatch.setattr(runtime_store, "ReadonlyStore", counted_reader)
    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", counted_writer)
    assert ingest_codex_dir(folder, db) == (1, 0)
    print("Healthy folder opens", opens)
    assert opens == ["reader"]
    opens.clear()

    # Spill dirty pages, then exit without SQLite's normal close and rollback.
    writer = """
import os
import sys
import apsw

conn = apsw.Connection(sys.argv[1], flags=apsw.SQLITE_OPEN_READWRITE)
assert conn.pragma("journal_mode", "delete") == "delete"
conn.pragma("synchronous", "full")
conn.pragma("cache_size", 4)
conn.execute("CREATE TABLE sentinel AS SELECT zeroblob(262144) AS value")
conn.execute("BEGIN IMMEDIATE")
conn.execute("UPDATE sentinel SET value=randomblob(262144)")
os._exit(17)
"""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run([sys.executable, "-B", "-c", writer, os.fspath(db)], timeout=8)
    assert result.returncode == 17
    assert db.with_name(db.name + "-journal").stat().st_size > 512
    with pytest.raises(apsw.ReadOnlyError) as failure:
        reader(db).close()
    assert failure.value.extendedresult == apsw.SQLITE_READONLY_ROLLBACK

    if readonly:
        mode = db.stat().st_mode
        try:
            db.chmod(0o400)
            if os.access(db, os.W_OK):
                pytest.skip("process can write read-only files")
            with pytest.raises(PermissionError, match="restore write access.*retry"):
                ingest_codex_dir(folder, db)
            assert opens == ["reader"]  # VectorStore detects a read-only file before claiming.
        finally:
            db.chmod(mode)
        opens.clear()

    assert ingest_codex_dir(folder, db) == (0, 0)
    assert opens == ["reader", "writer", "reader"]
    with reader(db) as recovered:
        assert recovered.conn.execute("SELECT value=zeroblob(262144) FROM sentinel").fetchone() == (1,)


def test_other_readonly_error_propagates(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    from brainlayer import runtime_store
    from brainlayer.ingest.codex import _open_directory_reader
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "existing.db"
    db.touch()

    def fail_reader(path):
        raise apsw.ReadOnlyError("unrelated read-only failure")

    def unexpected_writer(store):
        pytest.fail("unrelated read-only failure attempted a writer claim")

    monkeypatch.setattr(runtime_store, "ReadonlyStore", fail_reader)
    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", unexpected_writer)
    with pytest.raises(apsw.ReadOnlyError, match="unrelated read-only failure"):
        _open_directory_reader(db)
