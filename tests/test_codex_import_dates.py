"""Persistence checks for invented Codex transcripts."""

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
    from brainlayer.vector_store import VectorStore

    assert Path(brainlayer.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src/brainlayer"
    index = index_new.index_chunks_to_sqlite

    def deferred(chunks, **kwargs):
        return index(chunks, defer_embedding=True, **kwargs)

    monkeypatch.setattr(index_new, "index_chunks_to_sqlite", deferred)
    path = tmp_path / "inputs" / "invented.jsonl"
    path.parent.mkdir()
    meta = {"type": "session_meta", "timestamp": START, "payload": {"id": "invented", "timestamp": START}}
    path.write_text(json.dumps(meta) + "\n")
    append_message(path, FIRST, START)
    db = tmp_path / "test.db"
    VectorStore(db).close()
    return path, db


def test_midnight(transcript):
    from brainlayer.ingest.codex import ingest_codex_session
    from brainlayer.vector_store import VectorStore

    path, db = transcript
    append_message(path, SECOND, LATER)
    assert ingest_codex_session(path, db) == 2
    with VectorStore(db) as store:
        dates = dict(store._read_cursor().execute("SELECT content, created_at FROM chunks"))
        hits = store.search(query_text="lighthouse", date_from="2025-04-04T00:00Z", date_to="2025-04-04T23:59Z")
        assert (dates[SECOND], hits["documents"][0]) == (LATER, [SECOND])
        assert dates[FIRST] == START


def test_missing_message_time_uses_session_time(transcript):
    from brainlayer.ingest.codex import ingest_codex_session
    from brainlayer.vector_store import VectorStore

    path, db = transcript
    append_message(path, SECOND, None)
    assert ingest_codex_session(path, db) == 2
    with VectorStore(db) as store:
        dates = dict(store._read_cursor().execute("SELECT content, created_at FROM chunks"))
        assert dates == {FIRST: START, SECOND: START}


@pytest.mark.parametrize("broken", ["invented-invalid-time", "2025-02-30T12:00:00Z"], ids=["text", "calendar"])
def test_broken_time_is_searchable_on_previous_message_day(transcript, broken):
    from brainlayer.ingest.codex import ingest_codex_session
    from brainlayer.vector_store import VectorStore

    path, db = transcript
    append_message(path, "Compare the migration routes of swallows and Arctic terns.", LATER)
    append_message(path, SECOND, broken)
    assert ingest_codex_session(path, db) == 3
    with VectorStore(db) as store:
        dates = dict(store._read_cursor().execute("SELECT content, created_at FROM chunks"))
        hits = store.search(query_text="lighthouse", date_from="2025-04-04T00:00Z", date_to="2025-04-04T23:59Z")
        assert (dates[SECOND], hits["documents"][0]) == (LATER, [SECOND])


def test_consecutive_bad_times_and_recovery(transcript, caplog):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db = transcript
    offset = "2025-04-04T02:00:03.123456+02:00"
    recovered = "2025-04-04T00:10:01.750Z"
    turns = [
        ("Explain how sedimentary rocks form in a shallow lake.", offset),
        (SECOND, "invented-bad-clock"),
        ("Describe the process of spinning wool into yarn.", "2025-02-30T12:00:00Z"),
        ("Why does a prism separate sunlight into different colors?", recovered),
        ("How do desert cacti retain water during long droughts?", "invented-bad-clock"),
    ]
    for text, timestamp in turns:
        append_message(path, text, timestamp)

    assert ingest_codex_dir(path.parent, db) == (1, 6)
    with VectorStore(db) as store:
        rows = list(store._read_cursor().execute("SELECT id, created_at FROM chunks ORDER BY position"))
        utc = "2025-04-04T00:00:03.123456Z"
        expected = [START, utc, utc, utc, recovered, recovered]
        assert rows == [(f"{path}:{i}", stamp) for i, stamp in enumerate(expected)]
        hits = store.search(query_text="lighthouse", date_from="2025-04-04T00:00Z", date_to="2025-04-04T00:00Z")
        assert hits["documents"][0] == [SECOND]

    notices = [r.getMessage() for r in caplog.records if r.name == "brainlayer.ingest.codex"]
    assert sum("timestamp_fallbacks=3" in message for message in notices) == 1
    assert "invented-bad-clock" not in caplog.text
    assert all(text not in caplog.text for text, _ in turns)
    caplog.clear()
    assert ingest_codex_dir(path.parent, db) == (0, 0)
    assert "timestamp_fallbacks=" not in caplog.text


def test_no_prior_time_is_not_borrowed_from_another_session(transcript, caplog):
    from brainlayer.ingest.codex import ingest_codex_dir
    from brainlayer.vector_store import VectorStore

    path, db = transcript
    other = path.with_name("next.jsonl")
    other.write_text(json.dumps({"type": "session_meta", "payload": {"id": "other"}}) + "\n")
    append_message(other, SECOND, "2025-02-30T12:00:00Z")
    append_message(other, "What makes a sourdough starter rise after feeding?", LATER)
    assert ingest_codex_dir(path.parent, db) == (2, 3)
    with VectorStore(db) as store:
        dates = dict(store._read_cursor().execute("SELECT content, created_at FROM chunks"))
        assert dates[FIRST] == START
        # Preserve the original value when there is no earlier time in this session.
        assert dates[SECOND] == "2025-02-30T12:00:00Z"
    assert "timestamp_unresolved=1" in caplog.text
    assert "timestamp_fallbacks=0" in caplog.text
    assert SECOND not in caplog.text


def test_new_session_header_resets_previous_time(transcript, caplog):
    from brainlayer.ingest.codex import parse_codex_session

    path, _ = transcript
    with path.open("a") as stream:
        stream.write(json.dumps({"type": "session_meta", "payload": {"id": "next"}}) + "\n")
    append_message(path, SECOND, "unknown-time")
    with path.open("a") as stream:
        meta = {"type": "session_meta", "payload": {"id": "third", "timestamp": LATER}}
        stream.write(json.dumps(meta) + "\n")
    append_message(path, "Explain how to estimate the age of an oak tree.", "broken-clock")
    assert [entry["timestamp"] for entry in parse_codex_session(path)] == [START, "unknown-time", LATER]
    assert "timestamp_fallbacks=1 timestamp_unresolved=1" in caplog.text
    assert "unknown-time" not in caplog.text
