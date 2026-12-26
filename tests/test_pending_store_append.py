"""The legacy store queue shares its process lock with replay and BrainBar."""

import fcntl
import json
import multiprocessing
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from brainlayer import queue_io
from brainlayer.mcp import store_handler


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
    assert event["metadata"]["secret_scrub_redactions"] == ["github"]


def _append_during_replay(path, name, blocked):
    flock = fcntl.flock

    def observe_lock(fd, operation):
        if operation == fcntl.LOCK_EX:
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

    def before_replace(path, lines):
        for gate in gates:
            assert gate.wait(30)
        rewrite(path, lines)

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


def test_redaction_cannot_change_a_reserved_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_io, "get_queue_dir", lambda: tmp_path)
    monkeypatch.setattr(store_handler, "_get_pending_store_path", lambda: tmp_path / "pending-stores.jsonl")
    with pytest.raises(ValueError, match="identifier requires redaction"):
        store_handler._queue_store({"content": "note", "supersedes": "ghp_" + "a" * 32})
    assert not list(tmp_path.iterdir())
