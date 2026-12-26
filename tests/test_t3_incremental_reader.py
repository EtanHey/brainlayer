"""Incremental projection work on private source and destination databases."""

import json
import sqlite3
from contextlib import closing

import pytest

from brainlayer.ingest import t3
from tests.test_t3_thread_tables import (
    CODEX_CONVERSATION,
    _brainlayer_db,
    _event,
    _rename,
    _rows,
    _session_chunk,
    _t3_fixture,
)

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


TEXTS = [f"The session once held old sentence number {i} and lost it later." for i in range(3)]


@pytest.fixture
def covered(lane):
    run, source, db = lane
    run()
    with closing(sqlite3.connect(db)) as conn, conn:
        for i, text in enumerate(TEXTS):
            _session_chunk(conn, f"cov-{i}", "sess-claude", "2026-11-19T00:02:00Z")
            conn.execute("UPDATE chunks SET content=? WHERE id=?", (text, f"cov-{i}"))
    for i, text in enumerate(TEXTS):
        change(source, f"covered-{i}", text, OLD, thread="th-claude")
    assert run().ownership["covered"] == 3
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM chunks WHERE id LIKE 'cov-%'")
    return run, source, db


def stored(db):
    return _rows(db, "SELECT count(*) FROM chunks WHERE id LIKE 't3:th-claude:covered-%'")[0][0]


def test_deferred_full_read_is_finished(covered, monkeypatch):
    run, source, db = covered
    monkeypatch.setattr(t3, "DEFAULT_T3_MAX_CHANGED_CHUNKS", 1)
    _event(source, "th-claude")
    for _ in range(5):
        run()
        _event(source, "th-claude")
    assert stored(db) == 3


def test_bounded_run_does_not_certify_the_thread(covered):
    run, source, db = covered
    _event(source, "th-claude")
    with closing(sqlite3.connect(source)) as conn, conn:
        head = conn.execute("SELECT max(sequence) FROM orchestration_events").fetchone()[0]
        conn.execute("DELETE FROM orchestration_events WHERE sequence < ?", (head,))
        conn.execute(
            "UPDATE orchestration_v2_projection_metadata SET last_sequence=? WHERE projection_name='event-log-pruned-through'",
            (head,),
        )
        conn.execute("UPDATE orchestration_v2_projection_messages SET updated_at='2026-11-01T00:00:00Z'")
        conn.execute("UPDATE orchestration_events SET occurred_at='2026-11-20T00:00:00Z'")
        # One recent message brings the thread into the bounded read, without its old ones.
        conn.execute(
            "UPDATE orchestration_v2_projection_messages SET updated_at='2027-01-01T00:00:00Z' WHERE message_id='m-th-claude'"
        )
    result = run()
    assert (result.mode, result.messages_seen) == ("bounded", 1)
    _event(source, "th-claude")
    run()
    assert stored(db) == 3


@pytest.mark.parametrize(("thread", "conversation"), [("th-claude", "sess-claude"), ("th-codex", CODEX_CONVERSATION)])
def test_growing_session_matches_whole_thread(lane, tmp_path, monkeypatch, thread, conversation):
    run, source, db = lane
    reference = _brainlayer_db(tmp_path / "reference.db")
    for i in range(3):
        text = f"Session evidence for the next invented message {i}."
        for target in (db, reference):
            with closing(sqlite3.connect(target)) as conn, conn:
                _session_chunk(conn, f"new-{i}", conversation, f"2026-11-20T0{i}:00:00Z")
                conn.execute("UPDATE chunks SET content=? WHERE id=?", (text, f"new-{i}"))
        change(source, f"new-{i}", text if i != 2 else "An old message absent from the watcher.", thread=thread)
        with monkeypatch.context() as patch:
            patch.setattr(t3.T3Reader, "_incremental_selection", lambda self, conn, selection, touched: selection)
            whole = t3.ingest_t3(source, db_path=reference, health_path=tmp_path / "ref" / "health.json")
        actual = run()
        if i:
            assert (whole.messages_seen, actual.messages_seen) == (i + 2, 1)
            assert actual.ownership == ({"covered": 1} if i == 1 else {"session_late": 1})
        for query in (
            "SELECT id,content,metadata FROM chunks ORDER BY id",
            "SELECT thread_id,text_owner,session_high_water FROM t3_threads ORDER BY thread_id",
            "SELECT provider_thread_id,conversation_id FROM t3_thread_sessions ORDER BY provider_thread_id",
        ):
            assert _rows(db, query) == _rows(reference, query)


def test_policy_change_rechecks_each_thread_once(lane, monkeypatch, tmp_path):
    import brainlayer

    run, source, db = lane
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(tmp_path / "no-env"))
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "off")
    change(source, "id", "My ID number is 123456782 in this invented sentence.")
    run()
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "labelled")
    _event(source, "th-none")
    assert run().messages_seen == 2
    assert "123456782" not in _rows(db, "SELECT content FROM chunks WHERE id='t3:th-none:id:0'")[0][0]
    _event(source, "th-none")
    assert run().messages_seen == 0
    monkeypatch.setattr(brainlayer, "__version__", "future")
    _event(source, "th-none")
    assert run().messages_seen == 2
    _event(source, "th-none")
    assert run().messages_seen == 0


def test_destination_failure_names_brainlayer(lane, tmp_path, monkeypatch):
    run, source, db = lane
    run()
    _event(source, "th-claude")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE chunks RENAME TO missing_chunks")
    monkeypatch.setattr("brainlayer.alarm.emit_alarm", lambda alarm: False)
    with pytest.raises(t3.BrainLayerAlarm) as exc:
        run()
    assert exc.value.code == "t3_ownership_failure"
    health = json.loads((tmp_path / "health.json").read_text())
    assert health["failures"][0]["db_path"] == str(db)
    assert "schema_drift" not in health["alert_reasons"]


@pytest.mark.parametrize("change_kind", ["replace", "edit", "watermark", "session", "insert", "multiple", "mask"])
def test_non_append_evidence_reads_whole_thread(lane, change_kind):
    from brainlayer.number_mask import mask_labelled_numbers

    run, source, db = lane
    number = "My ID number is 123456782 in this invented sentence."
    with closing(sqlite3.connect(db)) as conn, conn:
        _session_chunk(conn, "third", "sess-claude", OLD)
        conn.execute("UPDATE chunks SET content=? WHERE id='s-claude-2'", (number,))
    run()
    with closing(sqlite3.connect(db)) as conn, conn:
        if change_kind == "replace":
            conn.execute("DELETE FROM chunks WHERE id='third'")
            _session_chunk(conn, "replacement", "sess-claude", OLD)
            conn.execute("UPDATE chunks SET content='session text third' WHERE id='replacement'")
        elif change_kind == "edit":
            conn.execute("UPDATE chunks SET content='changed middle row' WHERE id='s-claude-2'")
        elif change_kind == "watermark":
            conn.execute("UPDATE chunks SET last_seen_at=NULL WHERE id='s-claude-2'")
        elif change_kind == "session":
            conn.execute("UPDATE chunks SET conversation_id='another' WHERE conversation_id='sess-claude'")
        elif change_kind == "insert":
            _session_chunk(conn, "late", "sess-claude", OLD)
            conn.execute("UPDATE chunks SET rowid=-1,content='session text s-claude-1' WHERE id='late'")
        elif change_kind == "mask":
            masked = mask_labelled_numbers(number)
            assert masked != number
            conn.execute("UPDATE chunks SET content=? WHERE id='s-claude-2'", (masked,))
    with closing(sqlite3.connect(source)) as conn, conn:
        if change_kind == "session":
            conn.execute(
                "UPDATE orchestration_v2_projection_provider_threads SET payload_json=? WHERE provider_thread_id='pt-claude'",
                (json.dumps({"nativeThreadRef": {"nativeId": "another"}}),),
            )
        elif change_kind == "multiple":
            conn.execute(
                "UPDATE orchestration_v2_projection_provider_threads SET thread_id='th-claude' WHERE provider_thread_id='pt-codex'"
            )
    _event(source, "th-claude", "provider-thread.updated")
    assert run().messages_seen == 1
    if change_kind == "multiple":
        _event(source, "th-claude")
        assert run().messages_seen == 1


@pytest.mark.parametrize("kind", ["no_session_id", "driver_not_watched"])
def test_thread_that_loses_its_session_is_read_whole(covered, kind):
    run, source, db = covered
    column, value = {
        "no_session_id": ("payload_json", json.dumps({"nativeThreadRef": None})),
        "driver_not_watched": ("driver", "unwatched"),
    }[kind]
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute(
            f"UPDATE orchestration_v2_projection_provider_threads SET {column}=? WHERE provider_thread_id='pt-claude'",
            (value,),
        )
    _event(source, "th-claude", "provider-thread.updated")
    run()
    assert stored(db) == 3
