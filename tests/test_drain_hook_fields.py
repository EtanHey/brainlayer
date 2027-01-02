"""Replay hand-written hook lines independently of the installed hook."""

import json
import os
import sqlite3


def test_hook_fields(tmp_path, monkeypatch):
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "notes.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    queue.mkdir()
    findings = dict(secret_scrub_redactions=["github"], secret_scrub_quarantine_count=2)
    event = dict(
        kind="hook_chunk",
        session_id="sample",
        content_hash="0123456789abcdef",
        content="  Assistant: A hand-written note with spaces.  \n",
        cwd="/work/demo",
        has_prompt=False,
        metadata={**findings, "session_id": "ignored"},
    )
    (queue / "note.jsonl").write_text(json.dumps(event) + "\n")
    assert drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "log") == 1
    with sqlite3.connect(db) as conn:
        ((content, metadata),) = conn.execute("SELECT content,metadata FROM chunks")
    assert content == event["content"]
    assert json.loads(metadata) == dict(
        session_id="sample", id_digest=event["content_hash"], cwd="/work/demo", has_prompt=False, **findings
    )


def test_legacy_replay_counts_repeats_and_only_retires_owned_temps(tmp_path, monkeypatch):
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "notes.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    queue.mkdir()
    stale = queue / ("stop-hook-123-" + "a" * 32 + ".tmp")
    fresh = queue / ("stop-hook-124-" + "b" * 32 + ".tmp")
    fresh.touch()
    unrelated = queue / "stop-hook-other.tmp"
    for path in (stale, unrelated):
        path.write_text("partial")
        os.utime(path, (1, 1))
    event = dict(
        session_id="first-one",
        chunk_id="rt-first-on-1234567890abcdef",
        content_hash="1234567890abcdef",
        project="demo",
        created_at="2023-11-14T22:13:20+00:00",
        metadata={},
        content="Assistant: A second look at a synthetic turn with identical text.",
        timestamp=1700000000,
    )
    (queue / "legacy.jsonl").write_text(
        json.dumps(event)
        + "\n"
        + json.dumps({**event, "session_id": "second-one", "chunk_id": "rt-second-o-1234567890abcdef"})
        + "\n"
    )
    assert drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "log") == 2
    assert not stale.exists() and unrelated.exists() and fresh.exists()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT content,seen_count FROM chunks").fetchall() == [(event["content"], 2)]
        metadata, source, project = conn.execute("SELECT metadata,source_file,project FROM chunks").fetchone()
        assert (source, project) == ("realtime-hook", "demo")
        assert json.loads(metadata)["session_id"] == "first-one"
        assert "has_prompt" not in json.loads(metadata)


def test_only_explicit_stop_turns_can_quote_mcp(tmp_path, monkeypatch):
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "notes.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    queue.mkdir()
    event = dict(
        kind="hook_chunk",
        session_id="other",
        cwd="/work/demo",
        has_prompt=False,
        metadata={"stop_turn": True},
        timestamp=1700000000,
    )
    lines = [
        dict(event, content='Assistant: Example {"jsonrpc": "2.0"}'),
        dict(event, content="Assistant: BrainLayer unavailable for this request", stop_turn="true"),
        dict(event, content="Assistant: This is a normal turn from another writer."),
    ]
    (queue / "other.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "log")
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT content FROM chunks").fetchall() == [(lines[-1]["content"],)]


def test_a_stop_turn_may_quote_what_other_hook_lines_may_not(tmp_path, monkeypatch):
    from brainlayer.drain import burn_drain_once, drain_once
    from brainlayer.vector_store import VectorStore

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    kept = [
        'Assistant: The server answers {"jsonrpc": "2.0"} on this socket',
        "Assistant: The log said MCP brainlayer memory: invalid JSON-RPC message twice today",
        "Assistant: BrainLayer unavailable for this request, so I read the files",
        "Assistant: The table lists qid=7 and its judge_reasoning column",
        'Assistant: The hook asks for content="[PreCompact checkpoint]" and nothing else',
    ]
    kept.append("User: Which marker is it?\n\n" + kept[-1])
    refused = [
        "┌─ brain_search: a pasted result box",
        "[PreCompact checkpoint]\ntimestamp: 2026-05-16",
        'User: Call brain_store exactly once with content="[PreCompact checkpoint]"\n\nAssistant: Stored.',
    ]
    for name, drain in (("drain", drain_once), ("burn", burn_drain_once)):
        db = tmp_path / f"{name}.db"
        VectorStore(db).close()
        queue = tmp_path / name
        queue.mkdir()
        lines = [
            dict(kind="hook_chunk", session_id=f"s-{i}", timestamp=1700000000 + i, content=text, stop_turn=stop)
            for i, (text, stop) in enumerate([(text, stop) for text in (*kept, *refused) for stop in (True, False)])
        ]
        (queue / "turns.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        for _ in lines:  # one round takes a few lines, the rest stays queued
            drain(db_path=db, queue_dir=queue, log_path=tmp_path / f"{name}.log")
        assert not list(queue.glob("*.jsonl")), name
        with sqlite3.connect(db) as conn:
            rows = conn.execute("SELECT content, json_extract(metadata, '$.session_id') FROM chunks").fetchall()
        assert sorted(rows) == sorted((text, f"s-{2 * i}") for i, text in enumerate(kept)), name
