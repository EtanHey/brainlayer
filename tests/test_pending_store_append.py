"""The legacy store queue shares its process lock with replay and BrainBar."""

import asyncio
import fcntl
import json
import multiprocessing
from pathlib import Path
from unittest.mock import Mock, patch

import apsw
import pytest

from brainlayer import queue_io
from brainlayer.mcp import store_handler
from brainlayer.pipeline.secret_scrub import merge_scrub_metadata


def test_append_reads_no_backlog(tmp_path, monkeypatch, caplog):
    path = tmp_path / "pending-stores.jsonl"
    path.write_text('{"content":"old"}\n' * 10000)
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: path)
    reads = []
    original = Path.read_text

    def record_read(self, *args, **kwargs):
        if self == path:
            reads.append(self.stat().st_size)
        return original(self, *args, **kwargs)

    with patch.object(queue_io, "enqueue_store", side_effect=OSError), patch.object(Path, "read_text", record_read):
        store_handler._queue_store({"content": "late"})
    assert reads == []
    with patch("brainlayer.store.store_memory", return_value={"id": "ok"}):
        assert store_handler._flush_pending_stores(None, None) == 10001
    assert "depth 10001" in caplog.text


@pytest.mark.parametrize("fallback", [False, True])
def test_scrub_before_queue_publication(tmp_path, monkeypatch, fallback):
    monkeypatch.setattr(queue_io, "get_queue_dir", lambda: tmp_path)
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: tmp_path / "pending-stores.jsonl")
    if fallback:
        monkeypatch.setattr(queue_io, "enqueue_store", Mock(side_effect=OSError))
    marker = "ghp_" + "a" * 32
    path = store_handler._queue_store({"content": "note " + marker, "tags": [marker], "chunk_id": "stable"})
    event = json.loads(path.read_text())
    assert marker not in path.read_text()
    assert event["chunk_id"] == "stable"
    assert event["content"].startswith("note ")
    assert (event if fallback else event["metadata"])["secret_scrub_redactions"] == ["github"]


def test_a_queued_note_keeps_the_provider_names_it_brought(monkeypatch):
    """The names already there and the new ones, sorted, where the key stood: the line keeps its bytes."""
    marker = "ghp_" + "a" * 32
    brought = {"content": "note", "secret_scrub_redactions": ["supabase", "github"], "tags": [marker]}
    expected = {**brought, "tags": ["[REDACTED:github]"], "secret_scrub_redactions": ["github", "supabase"]}
    assert json.dumps(queue_io.prepare_store_item(brought)) == json.dumps(expected)

    monkeypatch.setattr("brainlayer.number_mask.enabled", lambda: True)
    event = {"tags": [marker], "metadata": {"secret_scrub_redactions": ["supabase"], "kept": 1}}
    masked = queue_io.mask_queue_tags(event)
    assert json.dumps(masked["metadata"]) == '{"secret_scrub_redactions": ["github", "supabase"], "kept": 1}'
    # Whatever shape the metadata has, the result is the one every other writer gets.
    names = {"secret_scrub_redactions": ["github"]}
    for metadata in (None, {}, [["kept", 1]], {"secret_scrub_redactions": None, "kept": 1}, event["metadata"]):
        masked = queue_io.mask_queue_tags({"tags": [marker], "metadata": metadata})
        assert json.dumps(masked["metadata"]) == json.dumps(merge_scrub_metadata(metadata, names))
    assert queue_io.mask_queue_tags({"tags": [marker]})["metadata"] == names
    assert "metadata" not in queue_io.mask_queue_tags({"tags": ["plain"]})


def _append_during_replay(path, name, blocked):
    flock = fcntl.flock

    def observe_lock(fd, operation):
        if operation == fcntl.LOCK_EX and not blocked.is_set():
            with pytest.raises(BlockingIOError):
                flock(fd, operation | fcntl.LOCK_NB)
            blocked.set()
        flock(fd, operation)

    with (
        patch.object(store_handler, "_get_pending_store_path", return_value=path),
        patch.object(queue_io, "enqueue_store", side_effect=OSError),
        patch.object(fcntl, "flock", observe_lock),
    ):
        for index in range(2):
            store_handler._queue_store({"chunk_id": f"{name}{index}", "content": "same note"})


def test_two_appenders_wait_for_replay_rewrite(tmp_path, monkeypatch):
    path = tmp_path / "pending-stores.jsonl"
    path.write_text('{"content":"done"}\n{"content":"retry","chunk_id":"old"}\n')
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: path)
    ctx = multiprocessing.get_context("spawn")
    gates = [ctx.Event(), ctx.Event()]
    writers = [ctx.Process(target=_append_during_replay, args=(path, name, gate)) for name, gate in zip("ab", gates)]

    def replay(**kwargs):
        if kwargs["content"] == "done":
            for writer in writers:
                writer.start()
            return {"id": "done"}
        raise OSError("retry later")

    rewrite = store_handler._atomic_rewrite_pending_store

    def before_replace(path, lines, snapshot):
        for gate in gates:
            assert gate.wait(30)
        rewrite(path, lines, snapshot)

    monkeypatch.setattr(store_handler, "_atomic_rewrite_pending_store", before_replace)
    monkeypatch.setattr("brainlayer.store.store_memory", replay)
    try:
        assert store_handler._flush_pending_stores(None, None) == 1
    finally:
        for writer in writers:
            if writer.pid:
                writer.join(15)
                if writer.is_alive():
                    writer.terminate()
                    writer.join()
    assert [writer.exitcode for writer in writers] == [0, 0]
    ids = [json.loads(line)["chunk_id"] for line in path.read_text().splitlines()]
    assert ids[0] == "old"
    assert sorted(ids[1:]) == ["a0", "a1", "b0", "b1"]
    for name in "ab":
        assert ids.index(name + "0") < ids.index(name + "1")


@pytest.mark.parametrize("field", ["chunk_id", "conversation_id", "entity_id", "supersedes"])
def test_redaction_cannot_change_a_reserved_identity(tmp_path, monkeypatch, field):
    monkeypatch.setattr(queue_io, "get_queue_dir", lambda: tmp_path)
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: tmp_path / "pending-stores.jsonl")
    with pytest.raises(ValueError, match="identifier requires redaction"):
        store_handler._queue_store({"content": "note", field: "ghp_" + "a" * 32})
    assert not list(tmp_path.iterdir())


def test_warn_at_first_note_over_soft_limit(tmp_path, monkeypatch, caplog):
    path = tmp_path / "pending-stores.jsonl"
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: path)
    monkeypatch.setattr("brainlayer.store.store_memory", Mock(return_value={"id": "ok"}))
    for count in (100, 101):
        path.write_text('{"content":"note"}\n' * count)
        assert store_handler._flush_pending_stores(None, None) == count
        assert ("queue depth" in caplog.text) == (count > 100)


@pytest.mark.parametrize("route", ["direct", "mcp", "fallback"])
def test_scrub_all_store_fields(tmp_path, monkeypatch, route):
    monkeypatch.setattr(queue_io, "get_queue_dir", lambda: tmp_path)
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: tmp_path / "pending-stores.jsonl")
    marker = "ghp_" + "a" * 32
    item = dict(
        content="note " + marker,
        tags=[marker],
        project=marker,
        file_path=marker,
        files_changed=[marker],
        function_name=marker,
        outcome=marker,
        extra={"values": [marker]},
    )
    if route == "fallback":
        monkeypatch.setattr(queue_io, "enqueue_store", Mock(side_effect=OSError))
    path = queue_io.enqueue_store(**item) if route == "direct" else store_handler._queue_store(item)
    assert marker not in path.read_text()


@pytest.mark.parametrize("cli", [False, True])
def test_replay_keeps_redaction_record(tmp_path, monkeypatch, cli):
    from brainlayer.cli import flush
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "private.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    with patch.object(queue_io, "enqueue_store", side_effect=OSError):
        path = store_handler._queue_store({"content": "note ghp_" + "a" * 32})
    store = VectorStore(db)
    try:
        if cli:
            flush()
        else:
            assert store_handler._flush_pending_stores(store, None) == 1
        assert not path.exists()
        (metadata,) = store.conn.execute("SELECT metadata FROM chunks").fetchone()
        assert json.loads(metadata)["secret_scrub_redactions"] == ["github"]
    finally:
        store.close()


def test_fallback_age_is_readable(tmp_path, monkeypatch):
    from brainlayer.health_facts import first_pending_store

    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: tmp_path / "pending-stores.jsonl")
    with patch.object(queue_io, "enqueue_store", side_effect=OSError):
        path = store_handler._queue_store({"content": "note"})
    assert first_pending_store(path) is not None


def test_identifier_refusal_matches_on_busy_and_queue_first(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_io, "get_queue_dir", lambda: tmp_path)
    monkeypatch.setattr(store_handler, "_get_store_vector_store", Mock(side_effect=apsw.BusyError("locked")))
    replies = []
    for reason in ("INTERACTIVE_PRIORITY", None):
        monkeypatch.setattr(store_handler, "_interactive_queue_reason", lambda: reason)
        result = asyncio.run(
            store_handler._store(content="note", memory_type="note", conversation_id="ghp_" + "a" * 32)
        )
        replies.append(result.content[0].text)
    assert replies[0] == replies[1]
    assert "REJECTED:" in replies[0] and "conversation_id" in replies[0] and "content" not in replies[0]
    assert not list(tmp_path.iterdir())
