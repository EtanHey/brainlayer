"""Incremental projection work on private source and destination databases."""

import json
import sqlite3
from contextlib import closing

import pytest

from brainlayer.ingest import t3
from tests.test_t3_thread_tables import _brainlayer_db, _event, _rename, _rows, _t3_fixture

OLD = "2026-11-15T00:00:00Z"
NEW = "2026-11-20T00:00:00Z"


def change(source, mid, text, stamp=NEW, *, streaming=False, thread="th-none"):
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO orchestration_v2_projection_messages VALUES (?,?, 'user', ?, ?, ?, ?)",
            (mid, thread, OLD, json.dumps({"text": text}), streaming, stamp),
        )
        conn.execute(
            "INSERT INTO orchestration_events(event_type, stream_id, occurred_at, payload_json) "
            "VALUES ('message.updated', ?, ?, ?)",
            (thread, stamp, json.dumps({"id": mid, "threadId": thread})),
        )


@pytest.fixture
def lane(tmp_path):
    source = _t3_fixture(tmp_path / "statev2.sqlite")
    db = _brainlayer_db(tmp_path / "brain.db")

    def run():
        return t3.ingest_t3(source, db_path=db, health_path=tmp_path / "health.json")

    return run, source, db


def test_one_new_message_in_long_thread(lane, monkeypatch):
    run, source, _ = lane
    monkeypatch.setattr(t3, "DEFAULT_T3_MAX_CHANGED_CHUNKS", 3000)
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.executemany(
            "INSERT INTO orchestration_v2_projection_messages VALUES (?, 'th-none', 'user', ?, ?, 0, ?)",
            [
                (f"long-{i}", OLD, json.dumps({"text": f"Invented long thread turn number {i}."}), OLD)
                for i in range(2000)
            ],
        )
    assert run().chunks_deferred == 0
    parsed = []
    parse = t3._v2_payload

    def count(raw, row_id):
        if not row_id.startswith("pt-"):
            parsed.append(row_id)
        return parse(raw, row_id)

    monkeypatch.setattr(t3, "_v2_payload", count)
    change(source, "new", "A late arrival with an old creation date.")
    result = run()
    assert result.chunks_indexed == 1
    assert (result.chunks_planned, len(parsed)) == (1, 1)
    assert parsed == ["new"]


def test_edit_finalization_clock_rollback_and_rename(lane, monkeypatch):
    run, source, db = lane
    run()
    change(source, "late", "Created long ago", streaming=True)
    assert run().messages_seen == 0
    change(source, "late", "Now final", OLD)
    assert run().chunks_indexed == 1
    change(source, "late", "Edited without a timestamp change", OLD)
    with monkeypatch.context() as patch:
        patch.setattr(t3, "_index_chunks", lambda *a, **kw: pytest.fail("interrupted"))
        with pytest.raises(pytest.fail.Exception, match="interrupted"):
            run()
    assert run().chunks_indexed == 1
    assert _rows(db, "SELECT content FROM chunks WHERE id='t3:th-none:late:0'") == [
        ("Edited without a timestamp change",)
    ]
    _rename(source, "th-none", "After rename")
    _event(source, "th-none")
    result = run()
    assert result.messages_seen == 0 and result.side_tables["threads_written"] == 1
    assert _rows(db, "SELECT title FROM t3_threads WHERE thread_id='th-none'") == [("After rename",)]


@pytest.mark.parametrize("fault", ["invalid", "missing", "bad_event", "unknown", "empty"])
def test_uncertain_window_keeps_whole_thread(lane, fault):
    run, source, db = lane
    run()
    change(source, "late", "Created long ago")
    with closing(sqlite3.connect(source)) as conn, conn:
        if fault == "missing":
            conn.execute("ALTER TABLE orchestration_v2_projection_messages DROP COLUMN updated_at")
        elif fault == "invalid":
            conn.execute("UPDATE orchestration_v2_projection_messages SET updated_at='?' WHERE message_id='m-th-none'")
        elif fault == "bad_event":
            conn.execute("UPDATE orchestration_events SET payload_json='{' WHERE sequence=2")
        elif fault == "unknown":
            conn.execute("UPDATE orchestration_events SET event_type='unfamiliar.import-or-revert' WHERE sequence=2")
    if fault == "empty":
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("DELETE FROM t3_thread_sessions")
            conn.execute("DELETE FROM t3_threads")
    result = run()
    assert result.messages_seen == 2 and result.chunks_indexed == 1
    assert result.side_tables["full_threads"] == 1


def test_coverage_loss_at_unchanged_watermark(lane):
    run, source, db = lane
    text = "The session once contained this old message and no longer does."
    change(source, "covered", text, OLD, thread="th-claude")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE chunks SET content=? WHERE id='s-claude-1'", (text,))
    assert run().ownership["covered"] == 1
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE chunks SET content='different evidence' WHERE id='s-claude-1'")
    _event(source, "th-claude")
    result = run()
    assert result.ownership["session_late"] >= 1
    assert result.chunks_indexed == 1
    assert _rows(db, "SELECT content FROM chunks WHERE id='t3:th-claude:covered:0'") == [(text,)]
