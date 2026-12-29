"""Replacement policy across immediate writes, drain commits and interrupted cleanup."""

import subprocess
import sys
from unittest.mock import patch

import apsw
import pytest

from brainlayer import drain, pending_store
from brainlayer.mcp import store_handler
from brainlayer.queue_io import enqueue_store
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    writer = VectorStore(db)
    try:
        yield writer
    finally:
        writer.close()


def run_drain(root):
    return drain.drain_once(
        db_path=root / "test.db", queue_dir=root / "queue", log_path=root / "log", pause_sentinel_path=root / "pause"
    )


def snapshot(store):
    conn = store.conn
    row = conn.execute("SELECT * FROM chunks WHERE id='manual-old'").fetchone()
    vectors = [
        conn.execute(f"SELECT embedding FROM {table} WHERE chunk_id='manual-old'").fetchone()
        for table in ("chunk_vectors", "chunk_vectors_binary")
    ]
    assert all(vectors)
    return row, vectors


@pytest.mark.parametrize("kind,body", [("journal", "violet ink"), ("learning", "Family outing")])
def test_personal_replay_after_exit(store, tmp_path, caplog, monkeypatch, kind, body):
    store_memory(store, lambda _: [0.125] * 1024, body, kind, chunk_id="manual-old")
    before = snapshot(store)
    path = enqueue_store(
        content="fresh draft", chunk_id="manual-new", supersedes="manual-old", queue_dir=tmp_path / "queue"
    )
    original = path.read_bytes()
    # Terminate only the fixture child at the first instruction of post-commit cleanup.
    child = """
import os, sys
from pathlib import Path
from brainlayer import drain
root = Path(sys.argv[1])
drain._finish_queue_file = lambda *_: os._exit(43)
drain.drain_once(db_path=root/'test.db', queue_dir=root/'queue', log_path=root/'log', pause_sentinel_path=root/'pause')
"""
    assert subprocess.run([sys.executable, "-c", child, str(tmp_path)]).returncode == 43
    assert path.read_bytes() == original
    assert store.conn.execute("SELECT content FROM chunks WHERE id='manual-new'").fetchone() == ("fresh draft",)
    assert snapshot(store) == before
    states = []
    open_connection = drain._open_connection

    def capture(db):
        nonlocal writer
        writer = open_connection(db)
        return writer

    writer = None
    monkeypatch.setattr(drain, "_open_connection", capture)
    check = pending_store.is_personal_content

    def trace(chunk):
        states.append((chunk["content"], writer.txn_state("main")))
        return check(chunk)

    monkeypatch.setattr(pending_store, "is_personal_content", trace)
    assert run_drain(tmp_path) == 1
    assert states == [(body, apsw.SQLITE_TXN_WRITE)]
    assert not path.exists()
    assert snapshot(store) == before
    assert list(store.conn.execute("SELECT id FROM chunks ORDER BY id")) == [("manual-new",), ("manual-old",)]
    assert [r.message for r in caplog.records if "Personal note retained" in r.message] == [
        "Personal note retained old_id=manual-old new_id=manual-new"
    ]


@pytest.mark.parametrize("target", ["manual-new", "manual-missing", "manual-old"])
def test_no_retarget(store, tmp_path, target):
    store_memory(store, None, "old decision", "decision", chunk_id="manual-old")
    store.conn.execute("UPDATE chunks SET superseded_by='prior',status='superseded'")
    path = enqueue_store(
        content="changed decision",
        memory_type="decision",
        chunk_id="manual-new",
        supersedes=target,
        queue_dir=tmp_path / "queue",
    )
    assert run_drain(tmp_path) == 1
    assert not path.exists()
    assert list(store.conn.execute("SELECT id,superseded_by FROM chunks ORDER BY id")) == [
        ("manual-new", None),
        ("manual-old", "prior"),
    ]


@pytest.mark.parametrize("delivered", [True, False])
def test_refused_replacement_still_saves_the_queued_note(store, tmp_path, monkeypatch, caplog, delivered):
    import json

    store_memory(store, lambda _: [0.125] * 1024, "old decision", "decision", chunk_id="manual-old")
    if delivered:
        store_memory(store, None, "new decision", "decision", chunk_id="manual-new")
        # Lifecycle fields that disagree: no archive time, but a status that is not active.
        store.conn.execute("UPDATE chunks SET status='archived' WHERE id='manual-new'")
    else:
        monkeypatch.setattr(store, "supersede_chunk", lambda *_: False)
    before = snapshot(store)
    pending = tmp_path / "pending-stores.jsonl"
    lines = [
        {"content": "new decision", "memory_type": "decision", "chunk_id": "manual-new", "supersedes": "manual-old"},
        {"content": "later note", "chunk_id": "manual-later"},
    ]
    pending.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert store_handler._flush_pending_stores(store, None) == 2
    assert not pending.exists()
    assert list(store.conn.execute("SELECT id FROM chunks ORDER BY id")) == [
        ("manual-later",),
        ("manual-new",),
        ("manual-old",),
    ]
    assert snapshot(store) == before
    assert caplog.text.count("Queued replacement skipped old_id=manual-old new_id=manual-new") == 1


def test_failed_replacement_write_keeps_the_queued_note_waiting(store, tmp_path):
    import json

    store_memory(store, None, "old decision", "decision", chunk_id="manual-old")
    store.conn.execute(
        "CREATE TRIGGER fail_retirement BEFORE UPDATE OF superseded_by ON chunks BEGIN SELECT RAISE(ABORT, 'x'); END"
    )
    pending = tmp_path / "pending-stores.jsonl"
    line = {"content": "new decision", "memory_type": "decision", "chunk_id": "manual-new", "supersedes": "manual-old"}
    pending.write_text(json.dumps(line) + "\n")
    assert store_handler._flush_pending_stores(store, None) == 0
    assert json.loads(pending.read_text())["supersedes"] == "manual-old"
    assert list(store.conn.execute("SELECT id,superseded_by FROM chunks")) == [("manual-old", None)]


@pytest.mark.asyncio
async def test_immediate_personal_store(store, monkeypatch):
    store_memory(store, lambda _: [0.125] * 1024, "therapy appointment", "learning", chunk_id="manual-old")
    before = snapshot(store)
    monkeypatch.setattr(store_handler, "_get_vector_store", lambda: store)
    with patch.object(store_handler.threading.Thread, "start"):
        _, receipt = await store_handler._store_new(content="new decision", supersedes="manual-old")
    assert receipt["superseded"] is None
    assert store.get_chunk(receipt["chunk_id"])["content"] == "new decision"
    assert snapshot(store) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,words",
    [
        ("personal", "both notes stay visible"),
        ("not_found", "not found"),
        ("not_active", "no longer active"),
        ("same_note", "same note"),
        (None, "superseding manual-old"),
    ],
)
async def test_replacement_receipt(store, monkeypatch, reason, words):
    target = "manual-old"
    if reason != "not_found":
        store_memory(store, None, "original draft", "journal" if reason == "personal" else "decision", chunk_id=target)
    if reason == "not_active":
        store.conn.execute("UPDATE chunks SET superseded_by='prior',status='superseded'")
    if reason in (None, "personal"):
        pending_store.link_receipt(store.conn.cursor(), "key", "manual-receipt", target)
        target = "manual-receipt"
    monkeypatch.setattr(store_handler, "_get_vector_store", lambda: store)
    with patch.object(store_handler.threading.Thread, "start"):
        texts, receipt = await store_handler._store_new(
            content="original draft" if reason == "same_note" else "changed draft",
            memory_type="decision",
            supersedes=target,
        )
    answer = texts[0].text
    assert words in answer
    assert receipt["superseded"] == ("manual-old" if reason is None else None)
    if reason:
        assert receipt["supersede_reason"] == reason
        assert "Nothing further" not in answer
    else:
        assert store.conn.execute("SELECT superseded_by FROM chunks WHERE id='manual-old'").fetchone() == (
            receipt["chunk_id"],
        )
    if reason == "personal":
        assert "old_chunk_id='manual-old'" in answer
        assert all(word in answer for word in ("brain_supersede", "safety_check='confirm'", "confirm=true"))


QUOTE = 'The bridge failed because it sent {"jsonrpc":"2.0"} twice during the initial handshake.'
PURE = '{"jsonrpc":"2.0","id":23}'
REFUSAL = "recursive MCP output is not stored in BrainLayer: jsonrpc_message"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["python", "flush", "replay"])
@pytest.mark.parametrize("body", [QUOTE, PURE, "[PreCompact checkpoint]\n" + QUOTE])
async def test_protocol_save(store, tmp_path, monkeypatch, caplog, route, body):
    import json

    from brainlayer.cli import flush
    from brainlayer.held_queue import read_hold
    from brainlayer.watcher_bridge import should_skip_chunk_content

    assert should_skip_chunk_content(QUOTE) == "recursive_mcp_output"
    pending = tmp_path / "pending-stores.jsonl"
    if route == "python":
        monkeypatch.setattr(store_handler, "_get_vector_store", lambda: store)
        with patch.object(store_handler.threading.Thread, "start"):
            result = await store_handler._store_new(content=body)
        if body == PURE:
            assert REFUSAL in result.content[0].text
        else:
            assert result[1]["status"] == "STORED"
    else:
        pending.write_text(
            json.dumps({"content": body, "source": "mcp", "queue_id": "queued", "chunk_id": "manual-test"}) + "\n"
        )
        if route == "flush":
            flush(pending_only=True)
            assert not pending.exists()
            with patch.object(drain, "_unlink_processed_file", return_value=False):
                run_drain(tmp_path)
            if body == PURE:
                (held,) = (tmp_path / "queue").glob("*.jsonl.held")
                assert [event["content"] for _, event in read_hold(held)] == [PURE]
                log = (tmp_path / "log").read_text()
                assert log.count(REFUSAL) == 1 and PURE not in log
            else:
                assert list((tmp_path / "queue").glob("*.jsonl"))
                assert list(store.conn.execute("SELECT content FROM chunks")) == [(body,)]
                run_drain(tmp_path)
            assert not list((tmp_path / "queue").glob("*.jsonl"))
        else:
            assert store_handler._flush_pending_stores(store, None) == int(body != PURE)
            if body == PURE:
                assert not pending.exists()
                assert store_handler._flush_pending_stores(store, None) == 0
                (held,) = (tmp_path / "queue").glob("*.jsonl.held")
                assert [event["content"] for _, event in read_hold(held)] == [PURE]
                assert held.stat().st_mode & 0o777 == 0o600
                assert caplog.text.count(REFUSAL) == 1 and PURE not in caplog.text
    assert list(store.conn.execute("SELECT content FROM chunks")) == ([(body,)] if body != PURE else [])


def test_hook_shaped_like_store_stays_strict(store, tmp_path):
    enqueue_store(content=QUOTE, source="hook", queue_dir=tmp_path / "queue")
    run_drain(tmp_path)
    assert not list(store.conn.execute("SELECT content FROM chunks"))


@pytest.mark.parametrize(
    "prefix,context",
    [
        ("judge_agent_name ", {"source_file": "/subagents/agent-a771.jsonl"}),
        ("judge_agent_name ", {"chunk_id": "rt-agent-a71-example"}),
    ],
)
def test_quote_does_not_hide_another_refusal(store, tmp_path, prefix, context):
    path = enqueue_store(content=prefix + QUOTE, queue_dir=tmp_path / "queue", **context)
    run_drain(tmp_path)
    assert not path.exists()
    assert drain._read_events(path.with_suffix(".jsonl.held"))[0]["content"] == prefix + QUOTE
    assert not list(store.conn.execute("SELECT content FROM chunks"))


def test_replay_hold_publication_failure_preserves_pending(store, tmp_path, monkeypatch):
    import json

    from brainlayer import queue_io

    pending = tmp_path / "pending-stores.jsonl"
    original = json.dumps({"content": PURE, "queue_id": "key"}) + "\n"
    pending.write_text(original)
    publish = queue_io.durable_replace_queue_file

    def interrupted(path, text):
        publish(path, text)
        raise OSError("interrupted after publish")

    with monkeypatch.context() as patcher:
        patcher.setattr(queue_io, "durable_replace_queue_file", interrupted)
        assert store_handler._flush_pending_stores(store, None) == 0
    assert pending.read_text() == original
    (held,) = (tmp_path / "queue").glob("*.jsonl.held")
    assert store_handler._flush_pending_stores(store, None) == 0
    assert not pending.exists()
    assert list((tmp_path / "queue").glob("*.jsonl.held")) == [held]
    assert json.loads(held.read_text())["content"] == PURE


def test_flush_keeps_source_file_guard(store, tmp_path):
    import json
    from datetime import UTC, datetime

    from brainlayer.cli import flush
    from brainlayer.held_queue import held_queue_issue

    body = "judge_agent_name " + QUOTE
    item = {"content": body, "chunk_id": "manual-test", "metadata": {"source_file": "/subagents/agent-a771.jsonl"}}
    (tmp_path / "pending-stores.jsonl").write_text(json.dumps(item) + "\n")
    flush(pending_only=True)
    run_drain(tmp_path)
    issue, message = held_queue_issue(tmp_path / "queue", tmp_path / "test.db", datetime.now(UTC))
    assert issue == "held_queue" and "1 held note" in message and body not in message
    assert not list(store.conn.execute("SELECT content FROM chunks"))


@pytest.mark.parametrize("supersedes", [None, "manual-old"])
def test_flush_reports_held(store, tmp_path, capsys, supersedes):
    import json

    from brainlayer.cli import flush

    pending = tmp_path / "pending-stores.jsonl"
    pending.write_text(json.dumps({"content": PURE, "supersedes": supersedes}) + "\n")
    flush()
    assert not pending.exists()
    output = capsys.readouterr().out
    assert "held 1" in output and "skipped 1" not in output


@pytest.mark.parametrize("run", [drain.drain_once, drain.burn_drain_once])
def test_cleaning_failure_is_local(store, tmp_path, monkeypatch, run):
    queue = tmp_path / "queue"
    enqueue_store(content="private fixture", queue_dir=queue).rename(queue / "a.jsonl")
    enqueue_store(content="good note", queue_dir=queue).rename(queue / "b.jsonl")
    scrub = drain.scrub_for_storage

    def clean(content, *args, **kwargs):
        if content == "private fixture":
            raise RuntimeError(content)
        return scrub(content, *args, **kwargs)

    monkeypatch.setattr(drain, "scrub_for_storage", clean)
    run(
        queue_dir=queue, db_path=tmp_path / "test.db", log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause"
    )
    assert list(queue.glob("*.jsonl")) == [queue / "a.jsonl"]
    assert list(store.conn.execute("SELECT content FROM chunks")) == [("good note",)]
    log = (tmp_path / "log").read_text()
    assert log.count("could not clean") == 1 and "private fixture" not in log


def test_mixed_hold_log(store, tmp_path):
    import json

    queue = tmp_path / "queue"
    path = enqueue_store(content=PURE, queue_dir=queue)
    with path.open("a") as stream:
        stream.write(json.dumps({"fallback_source_path": str(tmp_path / "missing.md")}) + "\n")
    run_drain(tmp_path)
    log = (tmp_path / "log").read_text()
    assert REFUSAL in log and "source" in log and PURE not in log
