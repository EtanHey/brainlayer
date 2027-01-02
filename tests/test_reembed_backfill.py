"""Tests for the one-time unvectored chunk re-embedding backfill."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from brainlayer._helpers import serialize_f32
from brainlayer.vector_store import VectorStore


def _embed(seed: float) -> list[float]:
    return [seed + (i / 10000.0) for i in range(1024)]


def _insert_chunk(
    store: VectorStore,
    *,
    chunk_id: str,
    source: str = "claude_code",
    content: str | None = None,
    created_at: str = "2026-06-14T00:00:00+00:00",
) -> None:
    text = content or f"Backfill content for {chunk_id}"
    store.conn.cursor().execute(
        """INSERT INTO chunks (
            id, content, metadata, source_file, project, content_type,
            value_type, char_count, source, created_at, enriched_at, enrich_status,
            summary, tags, importance, chunk_origin, seen_count, last_seen_at,
            content_class
        ) VALUES (?, ?, '{}', 'test.jsonl', 'test', 'note',
            'HIGH', ?, ?, ?, NULL, NULL,
            NULL, NULL, NULL, 'raw', 1, ?,
            'human-authored')""",
        (chunk_id, text, len(text), source, created_at, created_at),
    )


class FakeBatchModel:
    model_name = "BAAI/bge-large-en-v1.5"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int | None] = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        self.batch_sizes.append(kwargs.get("batch_size"))
        return [_embed(float(i + 1)) for i, _ in enumerate(texts)]


def test_count_unvectored_chunks_counts_all_active_sources(tmp_path):
    from brainlayer.reembed_backfill import count_unvectored_chunks

    store = VectorStore(tmp_path / "backfill.db")
    try:
        _insert_chunk(store, chunk_id="manual-missing", source="manual")
        _insert_chunk(store, chunk_id="claude-missing", source="claude_code")
        _insert_chunk(store, chunk_id="watcher-missing", source="realtime_watcher")
        _insert_chunk(store, chunk_id="already-vectored", source="youtube")
        store._upsert_chunk_vector(store.conn.cursor(), "already-vectored", _embed(0.5))

        assert count_unvectored_chunks(store) == 3
    finally:
        store.close()


def test_count_unvectored_chunks_excludes_inactive_by_default(tmp_path):
    from brainlayer.reembed_backfill import count_unvectored_chunks

    store = VectorStore(tmp_path / "backfill.db")
    try:
        _insert_chunk(store, chunk_id="active")
        _insert_chunk(store, chunk_id="archived")
        _insert_chunk(store, chunk_id="superseded")
        _insert_chunk(store, chunk_id="aggregated")
        cursor = store.conn.cursor()
        cursor.execute("UPDATE chunks SET archived_at = '2026-06-14T00:00:00+00:00' WHERE id = 'archived'")
        cursor.execute("UPDATE chunks SET superseded_by = 'replacement' WHERE id = 'superseded'")
        cursor.execute("UPDATE chunks SET aggregated_into = 'aggregate' WHERE id = 'aggregated'")

        assert count_unvectored_chunks(store) == 1
        assert count_unvectored_chunks(store, include_inactive=True) == 4
    finally:
        store.close()


def test_fetch_unvectored_batch_is_resumable_and_ordered(tmp_path):
    from brainlayer.reembed_backfill import fetch_unvectored_batch

    store = VectorStore(tmp_path / "backfill.db")
    try:
        _insert_chunk(store, chunk_id="later", created_at="2026-06-14T00:00:03+00:00")
        _insert_chunk(store, chunk_id="earlier", created_at="2026-06-14T00:00:01+00:00")
        _insert_chunk(store, chunk_id="middle", created_at="2026-06-14T00:00:02+00:00")
        store._upsert_chunk_vector(store.conn.cursor(), "earlier", _embed(0.5))

        rows = fetch_unvectored_batch(store, batch_size=10)

        assert [row.chunk_id for row in rows] == ["middle", "later"]
    finally:
        store.close()


def test_run_reembed_backfill_batches_and_writes_both_vector_tables(tmp_path):
    from brainlayer.reembed_backfill import run_reembed_backfill

    store = VectorStore(tmp_path / "backfill.db")
    try:
        _insert_chunk(store, chunk_id="missing-1", content="first")
        _insert_chunk(store, chunk_id="missing-2", content="second")
    finally:
        store.close()

    model = FakeBatchModel()
    result = run_reembed_backfill(
        db_path=tmp_path / "backfill.db",
        model=model,
        batch_size=64,
        progress_every=1,
    )

    assert result.processed == 2
    assert result.failed == 0
    assert len(model.calls) == 1
    assert model.calls[0] == ["first", "second"]

    check = VectorStore(tmp_path / "backfill.db")
    try:
        cursor = check.conn.cursor()
        assert cursor.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 2
        assert cursor.execute("SELECT COUNT(*) FROM chunk_vectors_binary").fetchone()[0] == 2
    finally:
        check.close()


def test_reembed_backfill_bounds_oversized_inputs_without_changing_content(tmp_path):
    from brainlayer.embeddings import MAX_PASSAGE_CHARS
    from brainlayer.reembed_backfill import run_reembed_backfill

    db_path = tmp_path / "oversized.db"
    content = "passage " * 38400
    store = VectorStore(db_path)
    _insert_chunk(store, chunk_id="oversized", content=content)
    store.close()
    model = FakeBatchModel()

    result = run_reembed_backfill(db_path=db_path, model=model)

    assert (result.processed, result.failed, result.after_count) == (1, 0, 0)
    assert model.calls == [[content[:MAX_PASSAGE_CHARS]]]
    store = VectorStore(db_path, readonly=True)
    try:
        assert store.conn.cursor().execute("SELECT content FROM chunks WHERE id='oversized'").fetchone() == (content,)
    finally:
        store.close()


def test_run_reembed_backfill_reuses_large_candidate_page_for_encode_batches(tmp_path, monkeypatch):
    from brainlayer import reembed_backfill
    from brainlayer.reembed_backfill import run_reembed_backfill

    store = VectorStore(tmp_path / "backfill.db")
    try:
        for index in range(5):
            _insert_chunk(store, chunk_id=f"missing-{index}", content=f"text {index}")
    finally:
        store.close()

    fetch_sizes: list[int] = []
    real_fetch = reembed_backfill.fetch_unvectored_batch

    def tracking_fetch(*args, **kwargs):
        fetch_sizes.append(kwargs["batch_size"])
        return real_fetch(*args, **kwargs)

    monkeypatch.setattr(reembed_backfill, "fetch_unvectored_batch", tracking_fetch)

    model = FakeBatchModel()
    result = run_reembed_backfill(
        db_path=tmp_path / "backfill.db",
        model=model,
        batch_size=2,
        candidate_page_size=5,
    )

    assert result.processed == 5
    assert [len(call) for call in model.calls] == [2, 2, 1]
    assert model.batch_sizes == [2, 2, 1]
    assert fetch_sizes == [5, 5]


def test_write_chunk_embeddings_wraps_batch_in_one_transaction(tmp_path):
    from brainlayer.reembed_backfill import PendingChunk, write_chunk_embeddings

    store = VectorStore(tmp_path / "transaction.db")
    try:
        chunks = [PendingChunk(chunk_id="a", content="first"), PendingChunk(chunk_id="b", content="second")]
        for chunk in chunks:
            _insert_chunk(store, chunk_id=chunk.chunk_id, content=chunk.content)
        statements = []
        store.conn.set_exec_trace(lambda _, sql, params: statements.append(sql.strip().upper()) or True)
        assert write_chunk_embeddings(store, chunks, [_embed(1.0), _embed(2.0)]) == 2
        assert statements[0] == "BEGIN IMMEDIATE"
        assert statements[-1] == "COMMIT"
        assert statements.count("BEGIN IMMEDIATE") == statements.count("COMMIT") == 1
    finally:
        store.close()


def test_run_reembed_backfill_is_idempotent(tmp_path):
    from brainlayer.reembed_backfill import run_reembed_backfill

    store = VectorStore(tmp_path / "backfill.db")
    try:
        _insert_chunk(store, chunk_id="already-vectored")
        store.conn.cursor().execute(
            "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
            ("already-vectored", serialize_f32(_embed(0.25))),
        )
    finally:
        store.close()

    model = FakeBatchModel()
    result = run_reembed_backfill(db_path=tmp_path / "backfill.db", model=model, batch_size=64)

    assert result.processed == 0
    assert model.calls == []


def test_reembed_backfill_cli_dry_run_reports_pending_count(tmp_path):
    from brainlayer.cli import app

    db_path = tmp_path / "backfill.db"
    store = VectorStore(db_path)
    try:
        _insert_chunk(store, chunk_id="missing")
    finally:
        store.close()

    result = CliRunner().invoke(app, ["reembed-backfill", "--db", str(db_path), "--dry-run"])

    assert result.exit_code == 0, result.stdout
    assert "Unvectored active chunks: 1" in result.stdout


def test_run_reembed_backfill_dry_run_opens_readonly_store(tmp_path, monkeypatch):
    from brainlayer import reembed_backfill
    from brainlayer.reembed_backfill import run_reembed_backfill

    opened_readonly: list[bool] = []
    closed = False

    class FakeCursor:
        def execute(self, sql, *_args, **_kwargs):
            self.sql = str(sql)
            return self

        def __iter__(self):
            return iter([])

        def fetchone(self):
            return [0]

    class FakeConn:
        def cursor(self):
            return FakeCursor()

    class FakeStore:
        def __init__(self, db_path, readonly=False):
            opened_readonly.append(readonly)
            if not readonly:
                raise AssertionError("dry-run must not acquire the writer pidfile")
            self.conn = FakeConn()

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(reembed_backfill, "VectorStore", FakeStore)

    result = run_reembed_backfill(db_path=tmp_path / "backfill.db", dry_run=True)

    assert opened_readonly == [True]
    assert closed is True
    assert result.before_count == 0
    assert result.after_count == 0


def test_heavy_ml_mutex_ignores_agent_prompt_text(monkeypatch):
    from brainlayer import reembed_backfill

    class Result:
        stdout = "\n".join(
            [
                "111 /usr/local/bin/claude claude --append-system-prompt mentions mlx ollama enrichment",
                "222 /opt/homebrew/bin/llama-server /opt/homebrew/bin/llama-server --model local.gguf",
                "333 /usr/bin/python3 python -m mlx_audio.tts.generate --model voice",
                "444 /usr/bin/python3 python scripts/embed_backfill.py",
                "555 /opt/homebrew/bi /opt/homebrew/bin/whisper-server -m ggml-large-v3-turbo.bin",
                "666 /Library/Framewo /Library/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python /Library/Frameworks/Python.framework/Versions/3.13/bin/mlx_lm.server --model local",
                "777 /usr/bin/python3 python -m pytest tests/test_deferred_embedding.py -q",
            ]
        )

    monkeypatch.setattr(reembed_backfill.os, "getpid", lambda: 999)
    monkeypatch.setattr(reembed_backfill.subprocess, "run", lambda *_args, **_kwargs: Result())

    matches = reembed_backfill.find_heavy_ml_processes()

    assert len(matches) == 5
    assert not any("claude --append-system-prompt" in match for match in matches)
    assert any("llama-server" in match for match in matches)
    assert any("mlx_audio.tts.generate" in match for match in matches)
    assert any("embed_backfill.py" in match for match in matches)
    assert any("whisper-server" in match for match in matches)
    assert any("mlx_lm.server" in match for match in matches)


def test_cli_preserves_vectors_committed_during_encode(tmp_path, monkeypatch):
    from brainlayer import reembed_backfill
    from brainlayer.cli import app

    db = tmp_path / "race.db"
    writer = VectorStore(db)
    try:
        _insert_chunk(writer, chunk_id="n", content="old")
        cursor = writer.conn.cursor()

        class EditingModel(FakeBatchModel):
            def encode(self, texts, **kwargs):
                assert texts == ["old"]
                with writer.conn:
                    cursor.execute("UPDATE chunks SET content='new' WHERE id='n'")
                    writer._upsert_chunk_vector(cursor, "n", _embed(-1.0))
                return super().encode(texts, **kwargs)

        monkeypatch.setattr(reembed_backfill, "load_embedding_model", lambda _: EditingModel())
        result = CliRunner().invoke(app, ["reembed-backfill", "--db", str(db), "--skip-heavy-ml-check"])
        assert result.exit_code == 0, result.exception
        assert cursor.execute("SELECT content FROM chunks WHERE id='n'").fetchone() == ("new",)
        assert cursor.execute("SELECT embedding FROM chunk_vectors WHERE chunk_id='n'").fetchone() == (
            serialize_f32(_embed(-1.0)),
        )
        assert cursor.execute("SELECT embedding FROM chunk_vectors_binary WHERE chunk_id='n'").fetchone() == (
            bytes(128),
        )
        assert "Processed: 0" in result.stdout
        assert "Failed: 0" in result.stdout
    finally:
        writer.close()


def test_backfill_skips_changed_inactive_and_filled_rows_until_next_run(tmp_path):
    from brainlayer.reembed_backfill import run_reembed_backfill

    db = tmp_path / "mixed.db"
    writer = VectorStore(db)
    try:
        for name in ("a-edited", "b-archived", "c-filled", "d-control"):
            _insert_chunk(writer, chunk_id=name, content=name)
        cursor = writer.conn.cursor()

        class RacingModel(FakeBatchModel):
            def encode(self, texts, **kwargs):
                if not self.calls:
                    with writer.conn:
                        cursor.execute("UPDATE chunks SET content='changed' WHERE id='a-edited'")
                        cursor.execute("UPDATE chunks SET archived_at='2026-06-14' WHERE id='b-archived'")
                        writer._upsert_chunk_vector(cursor, "c-filled", _embed(-1.0))
                return super().encode(texts, **kwargs)

        model = RacingModel()
        result = run_reembed_backfill(db_path=db, model=model, candidate_page_size=3)
        assert model.calls == [["a-edited", "b-archived", "c-filled"], ["d-control"]]
        assert (result.processed, result.skipped, result.failed, result.after_count) == (1, 3, 0, 1)
        assert cursor.execute("SELECT embedding FROM chunk_vectors WHERE chunk_id='c-filled'").fetchone() == (
            serialize_f32(_embed(-1.0)),
        )
        retry = FakeBatchModel()
        result = run_reembed_backfill(db_path=db, model=retry, include_inactive=True)
        assert retry.calls == [["changed", "b-archived"]]
        assert (result.processed, result.skipped, result.failed, result.after_count) == (2, 0, 0, 0)
    finally:
        writer.close()


@pytest.mark.parametrize(("options", "expected"), [([], ["a", "b", "c", "d"]), (["--limit", "2"], ["a", "b", "c"])])
def test_cli_attempts_failed_write_once_and_continues(tmp_path, monkeypatch, options, expected):
    from brainlayer import reembed_backfill
    from brainlayer.cli import app

    db = tmp_path / "failed.db"
    store = VectorStore(db)
    try:
        for name in "abcd":
            _insert_chunk(store, chunk_id=name, content=name)
    finally:
        store.close()

    class GuardedModel(FakeBatchModel):
        def encode(self, texts, **kwargs):
            if len(self.calls) >= 5:
                raise AssertionError(f"backfill did not end after {self.calls}")
            return super().encode(texts, **kwargs)

    model = GuardedModel()
    attempts = []
    upsert = VectorStore._upsert_chunk_vector

    def write(self, cursor, chunk_id, embedding):
        attempts.append(chunk_id)
        if chunk_id == "b":
            raise ValueError("cannot write b")
        upsert(self, cursor, chunk_id, embedding)

    monkeypatch.setattr(VectorStore, "_upsert_chunk_vector", write)
    monkeypatch.setattr(reembed_backfill, "load_embedding_model", lambda _: model)
    result = CliRunner().invoke(
        app,
        ["reembed-backfill", "--db", str(db), "--skip-heavy-ml-check", "--batch-size", "2", *options],
        catch_exceptions=False,
    )
    assert [text for batch in model.calls for text in batch] == expected
    assert attempts == expected
    assert result.exit_code == 1
    assert f"Processed: {len(expected) - 1}" in result.stdout
    assert f"After unvectored active chunks: {5 - len(expected)}" in result.stdout
    assert "Failed: 1" in result.stdout
    assert "rerun" in result.stdout.lower()


def test_failed_write_remains_pending_even_if_float_vector_was_inserted(tmp_path, monkeypatch):
    from brainlayer.reembed_backfill import run_reembed_backfill

    db = tmp_path / "partial.db"
    store = VectorStore(db)
    try:
        _insert_chunk(store, chunk_id="partial", content="retry me")
    finally:
        store.close()

    def partial_write(self, cursor, chunk_id, embedding):
        cursor.execute("INSERT INTO chunk_vectors VALUES (?, ?)", (chunk_id, serialize_f32(embedding)))
        raise ValueError("binary write failed")

    with monkeypatch.context() as patch:
        patch.setattr(VectorStore, "_upsert_chunk_vector", partial_write)
        result = run_reembed_backfill(db_path=db, model=FakeBatchModel())
    assert (result.failed, result.after_count) == (1, 1)
    retry = run_reembed_backfill(db_path=db, model=FakeBatchModel())
    assert (retry.processed, retry.after_count) == (1, 0)


def test_busy_begin_aborts_backfill_without_rolling_back(tmp_path):
    import apsw

    from brainlayer.reembed_backfill import PendingChunk, write_chunk_embeddings

    store = VectorStore(tmp_path / "busy.db")
    statements = []

    def busy(cursor, sql, bindings):
        statements.append(sql)
        raise apsw.BusyError("writer busy")

    try:
        store.conn.set_exec_trace(busy)
        with pytest.raises(apsw.BusyError, match="writer busy"):
            write_chunk_embeddings(store, [PendingChunk("a", "first")], [_embed(1.0)])
        assert statements == ["BEGIN IMMEDIATE"]
    finally:
        store.conn.set_exec_trace(None)
        store.close()


def test_a_full_store_keeps_its_own_error_and_no_half_batch(tmp_path):
    import apsw

    from brainlayer.reembed_backfill import PendingChunk, write_chunk_embeddings

    store = VectorStore(tmp_path / "full.db")
    try:
        for name in "ab":
            _insert_chunk(store, chunk_id=name, content=name)
        pages = store.conn.execute("PRAGMA page_count").fetchone()[0]
        store.conn.execute(f"PRAGMA max_page_count = {pages}").fetchall()
        failed: set[str] = set()
        # sqlite-vec words the full store its own way; a failed rollback must not replace that.
        with pytest.raises(apsw.Error, match="Could not insert a new vector chunk"):
            write_chunk_embeddings(
                store, [PendingChunk("a", "a"), PendingChunk("b", "b")], [_embed(1.0), _embed(2.0)], failed_ids=failed
            )
        assert failed == set()
        assert not store.conn.in_transaction
        assert store.conn.execute("SELECT count(*) FROM chunk_vectors_rowids").fetchone()[0] == 0
    finally:
        store.close()


def test_a_store_that_refuses_every_note_stops_the_run(tmp_path, monkeypatch):
    from brainlayer import reembed_backfill

    db = tmp_path / "refuses.db"
    store = VectorStore(db)
    try:
        for number in range(12):
            _insert_chunk(store, chunk_id=f"note-{number:02}")
    finally:
        store.close()

    def refuse(self, cursor, chunk_id, embedding):
        raise ValueError("no")

    monkeypatch.setattr(VectorStore, "_upsert_chunk_vector", refuse)
    monkeypatch.setattr(reembed_backfill, "MAX_FAILED_IN_A_ROW", 4)
    for limit in (None, 2):
        model = FakeBatchModel()
        result = reembed_backfill.run_reembed_backfill(db_path=db, model=model, batch_size=2, limit=limit)
        assert sum(len(batch) for batch in model.calls) == 4
        assert (result.processed, result.failed, result.after_count) == (0, 4, 12)


def test_failures_in_a_row_are_counted_across_batches_with_a_success(tmp_path, monkeypatch):
    from brainlayer import reembed_backfill

    db = tmp_path / "mixed.db"
    store = VectorStore(db)
    try:
        for number in range(8):
            _insert_chunk(store, chunk_id=f"note-{number}")
    finally:
        store.close()
    upsert = VectorStore._upsert_chunk_vector

    def refuse_four(self, cursor, chunk_id, embedding):
        if chunk_id in {"note-1", "note-2", "note-3", "note-4"}:
            raise ValueError("no")
        upsert(self, cursor, chunk_id, embedding)

    monkeypatch.setattr(VectorStore, "_upsert_chunk_vector", refuse_four)
    monkeypatch.setattr(reembed_backfill, "MAX_FAILED_IN_A_ROW", 4)
    model = FakeBatchModel()
    result = reembed_backfill.run_reembed_backfill(db_path=db, model=model, batch_size=2)
    # The batch that reaches the limit keeps its own good write; the next one is never tried.
    assert sum(len(batch) for batch in model.calls) == 6
    assert (result.processed, result.failed, result.after_count) == (2, 4, 6)


@pytest.mark.parametrize("returned", [1, 3])
def test_a_batch_with_the_wrong_number_of_vectors_writes_none(tmp_path, returned):
    from brainlayer.reembed_backfill import PendingChunk, write_chunk_embeddings

    store = VectorStore(tmp_path / "count.db")
    try:
        for name in "ab":
            _insert_chunk(store, chunk_id=name, content=name)
        failed: set[str] = set()
        vectors = [_embed(float(number + 1)) for number in range(returned)]
        written = write_chunk_embeddings(
            store, [PendingChunk("a", "a"), PendingChunk("b", "b")], vectors, failed_ids=failed
        )
        assert (written, failed) == (0, {"a", "b"})
    finally:
        store.close()


def test_a_failure_after_both_inserts_leaves_neither(tmp_path, monkeypatch):
    from brainlayer.reembed_backfill import PendingChunk, write_chunk_embeddings

    store = VectorStore(tmp_path / "both.db")
    upsert = VectorStore._upsert_chunk_vector

    def fail_late(self, cursor, chunk_id, embedding):
        upsert(self, cursor, chunk_id, embedding)
        if chunk_id == "a":
            raise ValueError("late")

    monkeypatch.setattr(VectorStore, "_upsert_chunk_vector", fail_late)
    try:
        for name in "ab":
            _insert_chunk(store, chunk_id=name, content=name)
        chunks = [PendingChunk("a", "a"), PendingChunk("b", "b")]
        assert write_chunk_embeddings(store, chunks, [_embed(1.0), _embed(2.0)]) == 1
        for table in ("chunk_vectors", "chunk_vectors_binary"):
            assert store.conn.execute(f"SELECT chunk_id FROM {table}").fetchall() == [("b",)]
    finally:
        store.close()
