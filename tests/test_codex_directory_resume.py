"""Persistence checks for invented Codex transcripts."""

import fcntl
import json
from pathlib import Path

import pytest

START = "2025-04-03T23:59:57Z"
LATER = "2025-04-04T00:00:03Z"
FIRST = "Describe how to grow rosemary in a small garden on a sheltered balcony."
SECOND = "Explain why the lighthouse lens focuses light into a narrow beam at sea."


def append_message(path, text, timestamp):
    record = {
        "type": "response_item",
        "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
    }
    if timestamp:
        record["timestamp"] = timestamp
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


@pytest.fixture
def transcript(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    import brainlayer
    from brainlayer import index_new
    from brainlayer.embeddings import EmbeddedChunk
    from brainlayer.vector_store import VectorStore

    assert Path(brainlayer.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src/brainlayer"
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "claims"))

    batches = []

    def embed(chunks, **kwargs):
        batches.append([chunk.content for chunk in chunks])
        return [EmbeddedChunk(chunk, [0.5] * 1024) for chunk in chunks]

    monkeypatch.setattr(index_new, "embed_chunks", embed)
    path = tmp_path / "inputs" / "invented.jsonl"
    path.parent.mkdir()
    meta = {"type": "session_meta", "timestamp": START, "payload": {"id": "invented", "timestamp": START}}
    path.write_text(json.dumps(meta) + "\n")
    append_message(path, FIRST, START)
    db = tmp_path / "test.db"
    VectorStore(db).close()
    return path, db, batches


def test_unchanged_with_peer_claim(transcript, monkeypatch):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore
    from brainlayer.vector_store import VectorStore, WriterInUseError

    path, db, batches = transcript
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    with ReadonlyStore(db) as reader:
        claim = reader._writer_pidfile_path()

    # Hold the real lock with an invented owner instead of probing another process.
    peer = 987654321
    monkeypatch.setattr(VectorStore, "_pid_is_alive", staticmethod(lambda pid: pid == peer))
    attempts = []
    acquire = VectorStore._acquire_writer_pidfile

    def counted(store):
        attempts.append(store.db_path)
        return acquire(store)

    with claim.open("x") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.write(f"{peer}\ndb_path={db.resolve()}\n")
        handle.flush()
        with pytest.raises(WriterInUseError, match="another writer"):
            VectorStore(db).close()
        monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", counted)
        assert ingest_codex_dir(path.parent, db, dry_run=True) == (1, 1)
        assert not attempts
        try:
            result = ingest_codex_dir(path.parent, db)
        except WriterInUseError as exc:
            pytest.fail(f"{len(attempts)} writer attempts on unchanged input: {exc}")
        assert result == (0, 0)
        assert not attempts
    assert batches == [[FIRST]]


@pytest.mark.parametrize("mismatch", [True, False])
def test_reader_failure_limits_migration(transcript, monkeypatch, mismatch):
    from brainlayer import runtime_store
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    events = []
    acquire = VectorStore._acquire_writer_pidfile

    def counted(store):
        events.append("writer")
        return acquire(store)

    def fail_reader(destination):
        assert destination == db
        events.append("reader")
        if not mismatch:
            raise OSError("invented read error")
        assert len(events) <= 3
        raise runtime_store.SchemaFingerprintMismatch(f"failure {len(events)}", actual_fingerprint="invented")

    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", counted)
    monkeypatch.setattr(runtime_store, "ReadonlyStore", fail_reader)
    if mismatch:
        with pytest.raises(runtime_store.SchemaFingerprintMismatch, match="failure 3"):
            ingest_codex_dir(path.parent, db)
        assert events == ["reader", "writer", "reader"]
    else:
        with pytest.raises(OSError, match="invented read error"):
            ingest_codex_dir(path.parent, db)
        assert events == ["reader"]
    assert not batches


def test_older_destination_without_alias_table(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    with VectorStore(db) as store:
        store.conn.execute("DROP TABLE chunk_id_alias")

    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert batches == [[FIRST]]
    assert len(snapshot(db)) == 1


def test_missing_destination_stays_absent(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import SchemaFingerprintMismatch

    path, db, batches = transcript
    missing = db.with_name("missing.db")
    with pytest.raises(SchemaFingerprintMismatch, match="readonly database does not exist"):
        ingest_codex_dir(path.parent, missing)
    assert not missing.exists()
    assert not receipt(missing).exists()
    assert not batches


def test_directory_append(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript

    def rows():
        with VectorStore(db) as store:
            sql = "SELECT content, source, source_file, seen_count FROM chunks ORDER BY position"
            return list(store._read_cursor().execute(sql))

    assert ingest_codex_dir(path.parent, db) == (1, 1)
    expected = [(FIRST, "codex_cli", str(path), 1)]
    assert rows() == expected
    original = snapshot(db)
    append_message(path, SECOND, LATER)
    result = ingest_codex_dir(path.parent, db)
    repeated = ingest_codex_dir(path.parent, db)
    assert rows() == expected + [(SECOND, "codex_cli", str(path), 1)]
    assert result == (1, 1)
    assert repeated == (0, 0)
    assert batches == [[FIRST], [SECOND]]
    assert snapshot(db)[:1] == original


def snapshot(db):
    from brainlayer.vector_store import VectorStore

    with VectorStore(db) as store:
        return list(store._read_cursor().execute("SELECT * FROM chunks ORDER BY position"))


def receipt(db):
    return db.with_name(db.name + ".codex-import.json")


@pytest.mark.parametrize("fail_again", [False, True])
def test_retry_missing_context(transcript, monkeypatch, fail_again):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import ReadonlyStore, WriterRuntimeStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript

    def context():
        with ReadonlyStore(db) as reader:
            return reader.get_session_context("invented")

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before context commit")

    with monkeypatch.context() as patch:
        patch.setattr(VectorStore, "store_session_context", interrupt)
        assert ingest_codex_dir(path.parent, db) == (0, 0)
        original = snapshot(db)
        assert len(original) == 1
        assert context() is None
        assert not receipt(db).exists()
        patch.setattr(WriterRuntimeStore, "upsert_chunks", lambda *a, **kw: pytest.fail("replayed committed chunks"))
        if fail_again:
            assert ingest_codex_dir(path.parent, db) == (0, 0)
            assert context() is None
            assert not receipt(db).exists()

    monkeypatch.setattr(WriterRuntimeStore, "upsert_chunks", lambda *a, **kw: pytest.fail("replayed committed chunks"))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    restored = context()
    assert restored is not None
    assert restored["started_at"] == START
    assert restored["project"] == "codex"
    assert json.loads(receipt(db).read_text())
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert snapshot(db) == original
    assert batches == [[FIRST]]


def test_existing_context_needs_no_writer(transcript, monkeypatch):
    from brainlayer.ingest.codex import ingest_codex_dir, ingest_codex_session
    from brainlayer.runtime_store import ReadonlyStore
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    assert ingest_codex_session(path, db) == 1
    with VectorStore(db) as store:
        store.store_session_context("invented", "garden", branch="herbs", pr_number=42)
        original = store.get_session_context("invented")

    monkeypatch.setattr(VectorStore, "_acquire_writer_pidfile", lambda self: pytest.fail("unexpected writer"))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    with ReadonlyStore(db) as reader:
        assert reader.get_session_context("invented") == original
    assert batches == [[FIRST]]


def test_legacy_and_direct_control(transcript, monkeypatch):
    from brainlayer.ingest import codex

    path, db, batches = transcript
    assert codex.ingest_codex_session(path, db) == 1
    assert codex.ingest_codex_session(path, db) == 1
    assert batches == [[FIRST], [FIRST]]
    original = snapshot(db)
    assert not receipt(db).exists()
    assert codex.ingest_codex_dir(path.parent, db) == (1, 0)
    assert snapshot(db) == original
    assert batches == [[FIRST], [FIRST]]
    assert receipt(db).stat().st_mode & 0o777 == 0o600
    assert str(path) not in receipt(db).read_text()
    monkeypatch.setattr(codex, "parse_codex_session", lambda _: pytest.fail("reparsed unchanged file"))
    assert codex.ingest_codex_dir(path.parent, db) == (0, 0)


@pytest.mark.parametrize("truncate", [False, True])
def test_changed_prefix(transcript, caplog, truncate):
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 2)
    original = snapshot(db)
    if truncate:
        path.write_text("")
    else:
        path.write_text(path.read_text().replace(FIRST, "An entirely different question about piano tuning."))
        append_message(path, "Describe a rare species of tropical butterfly in detail.", LATER)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert "stored Codex position" in caplog.text
    assert "piano" not in caplog.text and FIRST not in caplog.text
    assert snapshot(db) == original
    assert batches == [[FIRST, SECOND]]
    assert not json.loads(receipt(db).read_text())


def test_rejected_position_and_stale_receipt(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    append_message(path, '{"jsonrpc":"2.0","method":"invented"}', START)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    with VectorStore(db) as store:
        ids = list(store._read_cursor().execute("SELECT id FROM chunks ORDER BY position"))
    assert ids == [(f"{path}:0",), (f"{path}:2",)]
    data = json.loads(receipt(db).read_text())
    next(iter(data.values()))[2] = 99
    receipt(db).write_text(json.dumps(data))
    assert ingest_codex_dir(path.parent, db) == (1, 0)
    assert batches == [[FIRST], [SECOND]]


@pytest.mark.parametrize("saved", [0, 1])
def test_partial_then_resume(transcript, monkeypatch, saved):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.runtime_store import WriterRuntimeStore

    path, db, batches = transcript
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db, dry_run=True) == (1, 2)
    assert not receipt(db).exists()
    write = WriterRuntimeStore.upsert_chunks

    def partial(self, rows, vectors, **kwargs):
        write(self, [rows[saved]], [vectors[saved]], **kwargs)
        raise RuntimeError("invented partial failure")

    with monkeypatch.context() as patch:
        patch.setattr(WriterRuntimeStore, "upsert_chunks", partial)
        assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert not receipt(db).exists()
    original = snapshot(db)
    assert len(original) == 1
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert snapshot(db)[saved] == original[0]
    assert batches == [[FIRST, SECOND], [SECOND if saved == 0 else FIRST]]


def test_append_during_import(transcript, monkeypatch):
    from brainlayer import index_new
    from brainlayer.ingest.codex import ingest_codex_dir

    path, db, batches = transcript
    embed = index_new.embed_chunks

    def append_then_embed(*args, **kwargs):
        append_message(path, SECOND, LATER)
        return embed(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(index_new, "embed_chunks", append_then_embed)
        assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert not receipt(db).exists()
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert batches == [[FIRST], [SECOND]]


def test_merged_sighting_is_not_replayed(transcript):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db, batches = transcript
    append_message(path, FIRST, START)
    assert ingest_codex_dir(path.parent, db) == (1, 2)
    with VectorStore(db) as store:
        aliases = list(store._read_cursor().execute("SELECT old_chunk_id FROM chunk_id_alias"))
    assert aliases == [(f"{path}:1",)]
    original = snapshot(db)
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    append_message(path, SECOND, LATER)
    assert ingest_codex_dir(path.parent, db) == (1, 1)
    assert snapshot(db)[:1] == original
    assert batches == [[FIRST, FIRST], [SECOND]]
