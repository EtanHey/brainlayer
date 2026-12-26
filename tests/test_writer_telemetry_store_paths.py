from __future__ import annotations

import json
import time as stdlib_time
from pathlib import Path
from types import SimpleNamespace

import apsw
import pytest

import brainlayer.vector_store as vector_store
from brainlayer import writer_telemetry
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore


def _configure(monkeypatch, tmp_path: Path) -> Path:
    log_path = tmp_path / "writer-telemetry.jsonl"
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1")
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(log_path))
    monkeypatch.setenv("BRAINLAYER_WRITER_HEARTBEAT_DIR", str(tmp_path / "heartbeats"))
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "pidfiles"))
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_FTS_SAMPLE_TTL_SECONDS", "0")
    return log_path


def _finished(log_path: Path, operation: str) -> list[dict]:
    if not log_path.exists():
        return []
    return [
        event
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if (event := json.loads(line)).get("event") == "txn_finished" and event.get("operation") == operation
    ]


def _chunk(chunk_id: str) -> dict:
    content = f"Unique telemetry store path content {chunk_id}"
    return {
        "id": chunk_id,
        "content": content,
        "metadata": {"test": "writer-telemetry"},
        "source_file": "telemetry.jsonl",
        "project": "writer-telemetry",
        "content_type": "note",
        "char_count": len(content),
        "source": "test",
        "created_at": "2026-07-10T00:00:00Z",
    }


def _embedding(seed: int) -> list[float]:
    return [float(seed)] * 1024


def test_vector_store_init_emits_implicit_operation_span(tmp_path, monkeypatch):
    log_path = _configure(monkeypatch, tmp_path)
    observed_sql: list[str] = []
    original_trace = writer_telemetry._WriterSpan._trace

    def trace_with_slow_non_fts(self, event):
        if event.get("code") == apsw.SQLITE_TRACE_PROFILE:
            observed_sql.append(str(event.get("sql") or ""))
            event = {**event, "nanoseconds": 0}
            # Deterministically crowd FTS out of the timing-ranked 64-entry sample.
            for index in range(64):
                original_trace(
                    self,
                    {
                        "code": apsw.SQLITE_TRACE_PROFILE,
                        "sql": f"SELECT slow_column_{index} FROM slow_table_{index}",
                        "nanoseconds": 1_000_000_000,
                    },
                )
        original_trace(self, event)

    monkeypatch.setattr(writer_telemetry._WriterSpan, "_trace", trace_with_slow_non_fts)
    store = VectorStore(tmp_path / "brainlayer.db")
    store.close()

    events = _finished(log_path, "init")
    assert len(events) == 1
    event = events[0]
    assert event["producer"] == "vector_store"
    assert event["lane"] == "maintenance"
    assert event["span_kind"] == "writer_operation"
    assert event["transaction_mode"] == "explicit"
    assert event["outcome"] == "completed"
    assert any("chunks_fts" in sql for sql in observed_sql)
    assert len(event["statements"]) == 64
    assert all("slow_table_" in statement["normalized_sql"] for statement in event["statements"])


def test_upsert_chunks_emits_one_span_per_pr570_sub_batch(tmp_path, monkeypatch):
    log_path = _configure(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAINLAYER_INDEX_TXN_BATCH", "2")
    store = VectorStore(tmp_path / "brainlayer.db")
    log_path.unlink()

    assert (
        store.upsert_chunks(
            [_chunk(f"chunk-{index}") for index in range(3)],
            [_embedding(index) for index in range(3)],
        )
        == 3
    )
    store.close()

    events = _finished(log_path, "upsert_chunks")
    assert len(events) == 2
    assert [event["rows_planned"] for event in events] == [2, 1]
    assert all(event["producer"] == "index" for event in events)
    assert all(event["lane"] == "batch" for event in events)
    assert all(event["outcome"] == "commit" for event in events)
    assert all(event["duration_ms"] >= 0 for event in events)


def test_upsert_deadline_interrupt_records_rollback_telemetry(tmp_path, monkeypatch):
    log_path = _configure(monkeypatch, tmp_path)
    monkeypatch.setenv("BRAINLAYER_INDEX_TXN_BATCH", "1")
    monkeypatch.setattr(vector_store, "_INDEX_DEADLINE_PROGRESS_STEPS", 1, raising=False)
    store = VectorStore(tmp_path / "brainlayer.db")
    log_path.unlink()
    inside_insert = False

    def trace(_cursor, statement, bindings):
        nonlocal inside_insert
        normalized = " ".join(str(statement).upper().split())
        if "INSERT INTO CHUNKS" in normalized and bindings and bindings[0] == "deadline-chunk":
            inside_insert = True
        return True

    store.conn.setexectrace(trace)
    monkeypatch.setattr(
        vector_store,
        "time",
        SimpleNamespace(
            monotonic=lambda: 101.0 if inside_insert else 100.0,
            sleep=stdlib_time.sleep,
            time=stdlib_time.time,
        ),
    )

    with pytest.raises(RuntimeError, match="index deadline exceeded"):
        store.upsert_chunks(
            [_chunk("deadline-chunk")],
            [_embedding(1)],
            deadline_monotonic=100.5,
        )

    assert store.conn.in_transaction is False
    assert store.conn.cursor().execute("SELECT COUNT(*) FROM chunks").fetchone() == (0,)
    store.close()

    events = _finished(log_path, "upsert_chunks")
    assert len(events) == 1
    assert events[0]["outcome"] == "rollback"
    assert events[0]["error"] == "IndexDeadlineExceeded: index deadline exceeded"


def test_direct_store_memory_emits_interactive_transaction_span(tmp_path, monkeypatch):
    log_path = _configure(monkeypatch, tmp_path)
    store = VectorStore(tmp_path / "brainlayer.db")
    log_path.unlink()

    result = store_memory(
        store=store,
        embed_fn=None,
        content="A unique direct MCP telemetry store memory",
        memory_type="note",
        project="writer-telemetry",
        retry_on_busy=False,
    )
    store.close()

    assert result["id"]
    events = _finished(log_path, "store_memory")
    assert len(events) == 1
    assert events[0]["producer"] == "mcp"
    assert events[0]["lane"] == "interactive"
    assert events[0]["rows_planned"] == 1
    assert events[0]["outcome"] == "commit"


def test_one_note_normalizes_each_sql_text_once(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    store = VectorStore(tmp_path / "brainlayer.db")
    writer_telemetry._cached_fingerprint.cache_clear()
    reports = []
    replacements = []
    original = writer_telemetry.fingerprint_sql
    pattern = writer_telemetry._BLOCK_COMMENT_RE

    def observe(sql):
        reports.append(sql)
        return original(sql)

    def count_sub(replacement, sql):
        replacements.append(sql)
        return pattern.sub(replacement, sql)

    monkeypatch.setattr(writer_telemetry, "fingerprint_sql", observe)
    monkeypatch.setattr(writer_telemetry, "_BLOCK_COMMENT_RE", SimpleNamespace(sub=count_sub))
    try:
        assert store_memory(store=store, embed_fn=None, content="One invented timing note", memory_type="note")["id"]
    finally:
        store.close()
    assert len(reports) > len(set(reports)) > 1
    assert len(replacements) == len(set(reports))
    assert set(replacements) == set(reports)
