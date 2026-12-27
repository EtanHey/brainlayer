"""Tests for MCP-level write queue and DB lock resilience.

Tests that brain_store, brain_update, and brain_search handle DB lock
gracefully — retry with backoff, queue to JSONL on failure, flush on success.

All tests use tmp_path fixtures (no real DB contention).
"""

import builtins
import fcntl
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import apsw
import pytest

from brainlayer.drain import _open_connection, burn_drain_once, drain_once
from brainlayer.mcp.store_handler import (
    _flush_pending_stores,
    _queue_store,
)
from brainlayer.queue_io import enqueue_enrichment_updates, enqueue_hook_chunk, enqueue_store, enqueue_watcher_chunk


def _clean_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


@pytest.fixture
def fallback_repo(tmp_path):
    """Fallback provenance belongs to this repo even when tmp_path is inside a worktree."""
    repo = tmp_path / "systems"
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, env=_clean_git_env())
    return repo


# ---------------------------------------------------------------------------
# _queue_store / _flush_pending_stores unit tests
# ---------------------------------------------------------------------------


def test_enqueue_syncs_file_and_directory_before_return(tmp_path, monkeypatch):
    from brainlayer import queue_io

    calls = []
    real_fsync = os.fsync
    real_replace = Path.replace

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            if os.fstat(fd).st_ino != tmp_path.stat().st_ino:
                real_fsync(fd)
                return  # Ancestor barriers precede the file/rename/directory publication sequence.
            assert len(list(tmp_path.glob("*.jsonl"))) == 1
            calls.append("directory")
        else:
            assert not list(tmp_path.glob("*.jsonl"))
            assert json.loads(next(tmp_path.glob("*.tmp")).read_text())["content"] == "durable"
            calls.append("file")
        real_fsync(fd)

    def replace(path, target):
        assert calls == ["file"], "sync the flushed bytes before publishing the queue name"
        calls.append("rename")
        return real_replace(path, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(Path, "replace", replace)
    path = queue_io.enqueue_jsonl({"content": "durable"}, source="test", queue_dir=tmp_path)
    assert calls == ["file", "rename", "directory"]
    assert path.exists()


def test_enqueue_syncs_new_queue_directory_ancestors(tmp_path, monkeypatch):
    from brainlayer import queue_io

    synced = []
    real_fsync = os.fsync

    def sync(fd):
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode):
            synced.append("file")
        elif info.st_ino in {path.stat().st_ino for path in (tmp_path, directory.parent, directory) if path.exists()}:
            synced.append(info.st_ino)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    directory = tmp_path / "new-parent" / "queue"
    queue_io.enqueue_jsonl({"content": "new directory"}, source="test", queue_dir=directory)
    assert synced == [tmp_path.stat().st_ino, directory.parent.stat().st_ino, "file", directory.stat().st_ino]


def test_enqueue_syncs_ancestors_of_directory_created_by_another_writer(tmp_path, monkeypatch):
    from brainlayer import queue_io

    directory = tmp_path / "parent" / "queue"
    directory.mkdir(parents=True)  # Another writer has made the names visible, without syncing them.
    synced = []
    real_sync = queue_io._sync_directory
    real_write = queue_io._write_synced_queue_file

    def sync(path):
        real_sync(path)
        synced.append(path)

    def write(path, text):
        assert tmp_path in synced and directory.parent in synced, "ancestor sync must precede publication"
        real_write(path, text)

    monkeypatch.setattr(queue_io, "_sync_directory", sync)
    monkeypatch.setattr(queue_io, "_write_synced_queue_file", write)
    assert queue_io.enqueue_jsonl({"content": "concurrent creator"}, source="test", queue_dir=directory).exists()


def test_enqueue_retries_failed_parent_sync_before_publication(tmp_path, monkeypatch):
    from brainlayer import queue_io

    directory = tmp_path / "parent" / "queue"
    real_sync = queue_io._sync_directory
    failed_barriers = []
    fail_sync = True

    def sync(path):
        if path == directory.parent and fail_sync:
            failed_barriers.append(path)
            raise OSError("injected parent sync failure")
        real_sync(path)

    monkeypatch.setattr(queue_io, "_sync_directory", sync)
    for _ in range(2):
        with pytest.raises(OSError, match="injected parent sync failure"):
            queue_io.enqueue_jsonl({"content": "retry barrier"}, source="test", queue_dir=directory)
        assert not list(directory.glob("*.jsonl"))
    assert len(failed_barriers) == 2
    fail_sync = False
    assert queue_io.enqueue_jsonl({"content": "retry barrier"}, source="test", queue_dir=directory).exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin device-cache durability barrier")
def test_enqueue_syncs_drive_cache_before_return(tmp_path, monkeypatch):
    from brainlayer import queue_io

    synced = []
    real_fcntl = fcntl.fcntl

    def fullsync(fd, command, *args):
        if command == fcntl.F_FULLFSYNC:
            info = os.fstat(fd)
            if not stat.S_ISDIR(info.st_mode):
                synced.append("file")
            elif info.st_ino == tmp_path.stat().st_ino:
                synced.append("directory")
        return real_fcntl(fd, command, *args)

    monkeypatch.setattr(fcntl, "fcntl", fullsync)
    queue_io.enqueue_jsonl({"content": "power loss barrier"}, source="test", queue_dir=tmp_path)
    assert synced == ["file", "directory"]


@pytest.mark.parametrize("failure", ["file", "rename", "directory"])
def test_enqueue_sync_failure_never_returns_success(tmp_path, monkeypatch, failure):
    from brainlayer import queue_io

    real_fsync = os.fsync

    def sync(fd):
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if kind == failure and (kind == "file" or os.fstat(fd).st_ino == tmp_path.stat().st_ino):
            raise OSError("injected sync failure")
        real_fsync(fd)

    def replace(*_args):
        raise OSError("injected rename failure")

    monkeypatch.setattr(os, "fsync", sync)
    if failure == "rename":
        monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="injected"):
        queue_io.enqueue_jsonl({"content": "must fail closed"}, source="test", queue_dir=tmp_path)
    assert not list(tmp_path.glob("*.tmp")), "unpublished partial files must be cleaned up"


class TestQueueStore:
    """JSONL queue for buffering writes when DB is locked."""

    def test_drain_installs_busy_timeout_hook_first(self, monkeypatch):
        """Drain must set busy_timeout before APSW best-practice PRAGMAs run."""
        from brainlayer import drain

        def existing_hook(_conn):
            return None

        original_hooks = list(apsw.connection_hooks)
        try:
            apsw.connection_hooks[:] = [existing_hook, drain._set_drain_busy_timeout_hook]
            drain._install_drain_busy_timeout_hook()

            calls = []

            class FakeConnection:
                def setbusytimeout(self, timeout_ms):
                    calls.append(timeout_ms)

            monkeypatch.setenv("BRAINLAYER_DRAIN_BUSY_TIMEOUT_MS", "1234")
            apsw.connection_hooks[0](FakeConnection())

            assert apsw.connection_hooks == [drain._set_drain_busy_timeout_hook, existing_hook]
            assert calls == [1234]
        finally:
            apsw.connection_hooks[:] = original_hooks

    def test_drain_writer_defaults_to_synchronous_normal(self, tmp_path, monkeypatch):
        from brainlayer.vector_store import VectorStore

        monkeypatch.delenv("BRAINLAYER_WRITE_SYNCHRONOUS", raising=False)
        db_path = tmp_path / "drain-sync.db"
        VectorStore(db_path).close()

        conn = _open_connection(db_path)
        try:
            assert conn.cursor().execute("PRAGMA synchronous").fetchone()[0] == 1
        finally:
            conn.close()

    def test_drain_connection_opens_while_another_writer_holds_wal_lock(self, tmp_path, monkeypatch):
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "drain-contended-open.db"
        VectorStore(db_path).close()
        holder = apsw.Connection(str(db_path))
        holder.execute("BEGIN IMMEDIATE")
        monkeypatch.setenv("BRAINLAYER_DRAIN_BUSY_TIMEOUT_MS", "50")
        try:
            conn = _open_connection(db_path)
            assert conn.execute("SELECT 1").fetchone() == (1,)
            conn.close()
        finally:
            holder.execute("ROLLBACK")
            holder.close()

    def test_contended_drain_reports_blocker_then_resumes_with_watcher_priority(self, tmp_path, monkeypatch):
        from brainlayer import drain
        from brainlayer.queue_io import enqueue_jsonl
        from brainlayer.vector_store import VectorStore
        from brainlayer.writer_telemetry import _heartbeat_path

        db_path = tmp_path / "drain-contended.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        heartbeat_dir = tmp_path / "heartbeats"
        VectorStore(db_path).close()
        holder = apsw.Connection(str(db_path))
        holder.execute("BEGIN IMMEDIATE")
        monkeypatch.setenv("BRAINLAYER_DRAIN_BUSY_TIMEOUT_MS", "50")
        monkeypatch.setenv("BRAINLAYER_WRITER_HEARTBEAT_DIR", str(heartbeat_dir))
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        blocker_pid = 424242
        heartbeat_path = Path(str(_heartbeat_path(db_path)).rsplit("-", 1)[0] + f"-{blocker_pid}.json")
        heartbeat_path.parent.mkdir(parents=True)
        heartbeat_path.write_text(
            json.dumps(
                {
                    "executor_pid": blocker_pid,
                    "active_transactions": [
                        {
                            "producer": "index",
                            "txn_started_monotonic": time.monotonic() - 30,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        heartbeat_prefix = str(heartbeat_path).rsplit("-", 1)[0]
        for offset, content in enumerate(("null", "[]", json.dumps("x"), "{"), start=1):
            Path(f"{heartbeat_prefix}-{blocker_pid + offset}.json").write_text(content, encoding="utf-8")
        watcher_path = enqueue_jsonl(
            {
                "kind": "watcher_chunk",
                "chunk_id": "watcher-after-lock",
                "content": "Watcher work must resume ahead of held enrichment.",
            },
            source="watcher",
            queue_dir=queue_dir,
        )
        enrichment_path = enqueue_enrichment_updates(
            [{"chunk_id": "missing", "enrichment": {"summary": "must wait"}}],
            queue_dir=queue_dir,
        )
        blocked = []
        drain_args = {
            "db_path": db_path,
            "queue_dir": queue_dir,
            "batch_size": 1,
            "log_path": log_path,
            "blocked_reporter": blocked.append,
        }
        try:
            assert drain.drain_once(**drain_args) == 0
            assert drain.drain_once(**drain_args) == 0
            assert log_path.read_text(encoding="utf-8").count("drain_blocked") == 1
            assert blocked[-1]["state"] == "drain_blocked"
            assert blocked[-1]["blocking_writer_class"] == "index"
            assert blocked[-1]["blocking_writer_pid"] == blocker_pid
            assert watcher_path.exists()
            assert enrichment_path.exists()
        finally:
            holder.execute("ROLLBACK")
            holder.close()

        assert drain.drain_once(**drain_args) == 1
        assert blocked[-1]["state"] == "ok"
        assert not watcher_path.exists()
        assert enrichment_path.exists()
        conn = apsw.Connection(str(db_path))
        assert conn.execute("SELECT id FROM chunks WHERE id = ?", ("watcher-after-lock",)).fetchone() == (
            "watcher-after-lock",
        )
        conn.close()

    def test_reporter_oserror_is_rate_limited_and_does_not_replay_commit(self, tmp_path, monkeypatch):
        from brainlayer import drain
        from brainlayer.queue_io import enqueue_jsonl
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "reporter.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        monkeypatch.setenv("BRAINLAYER_DRAIN_BUSY_TIMEOUT_MS", "50")
        queued = enqueue_jsonl(
            {"kind": "watcher_chunk", "chunk_id": "reporter", "content": "preserve then commit"},
            source="watcher",
            queue_dir=queue_dir,
        )

        def fail_reporter(_state):
            raise OSError("health path unwritable")

        drain_args = {
            "db_path": db_path,
            "queue_dir": queue_dir,
            "log_path": log_path,
            "blocked_reporter": fail_reporter,
        }
        holder = apsw.Connection(str(db_path))
        holder.execute("BEGIN IMMEDIATE")
        try:
            for _attempt in range(2):
                assert drain.drain_once(**drain_args) == 0
            assert queued.exists()
            assert log_path.read_text(encoding="utf-8").count("drain state reporter failed") == 1
        finally:
            holder.execute("ROLLBACK")
            holder.close()

        assert drain.drain_once(**drain_args) == 1
        assert not queued.exists()
        conn = apsw.Connection(str(db_path))
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE id = 'reporter'").fetchone() == (1,)
        conn.close()
        assert log_path.read_text(encoding="utf-8").count("drain state reporter failed") == 2

    def test_queue_store_writes_jsonl(self, tmp_path):
        """_queue_store writes to the unified arbitration queue."""
        with patch("brainlayer.queue_io.get_queue_dir", return_value=tmp_path):
            _queue_store({"content": "test memory", "memory_type": "note"})

        files = list(tmp_path.glob("mcp-*.jsonl"))
        assert len(files) == 1
        lines = files[0].read_text().strip().splitlines()
        assert len(lines) == 1
        item = json.loads(lines[0])
        assert item["kind"] == "store_memory"
        assert item["content"] == "test memory"
        assert item["memory_type"] == "note"

    def test_queue_store_appends(self, tmp_path):
        """Multiple queue calls create independent durable files."""
        with patch("brainlayer.queue_io.get_queue_dir", return_value=tmp_path):
            _queue_store({"content": "first", "memory_type": "note"})
            _queue_store({"content": "second", "memory_type": "learning"})

        files = sorted(tmp_path.glob("mcp-*.jsonl"))
        assert len(files) == 2
        contents = {json.loads(path.read_text())["content"] for path in files}
        assert contents == {"first", "second"}

    def test_queue_store_keeps_burst_items(self, tmp_path):
        """Unified queue keeps burst items as separate files."""
        with patch("brainlayer.queue_io.get_queue_dir", return_value=tmp_path):
            for i in range(105):
                _queue_store({"content": f"item-{i}", "memory_type": "note"})

        assert len(list(tmp_path.glob("mcp-*.jsonl"))) == 105

    def test_enqueue_hook_chunk_preserves_zero_timestamp(self, tmp_path):
        path = enqueue_hook_chunk(
            session_id="session-zero",
            content="hook memory with explicit epoch timestamp",
            timestamp=0.0,
            queue_dir=tmp_path,
        )

        item = json.loads(path.read_text())

        assert item["timestamp"] == 0.0

    def test_single_enrichment_update_preserves_provenance_class(self, tmp_path):
        from brainlayer.queue_io import enqueue_enrichment_update

        path = enqueue_enrichment_update(
            chunk_id="chunk-1",
            enrichment={"summary": "summary"},
            provenance_class="RAW-ETAN-DIRECT",
            queue_dir=tmp_path,
        )

        item = json.loads(path.read_text())

        assert item["provenance_class"] == "RAW-ETAN-DIRECT"

    def test_enqueue_watcher_chunk_preserves_provenance_routing_fields(self, tmp_path):
        path = enqueue_watcher_chunk(
            chunk_id="rt-provenance-fields",
            content="queued watcher chunk should carry provenance routing fields",
            metadata={},
            source_file="/tmp/.cursor/projects/repo/agent-transcripts/session.jsonl",
            project="repo",
            content_type="assistant_text",
            value_type="medium",
            created_at="2026-07-08T12:00:00Z",
            conversation_id="session",
            provenance_class="cursor-gather",
            source_class="cli-agent",
            content_class="operational",
            queue_dir=tmp_path,
        )

        item = json.loads(path.read_text())

        assert item["provenance_class"] == "cursor-gather"
        assert item["source_class"] == "cli-agent"
        assert item["content_class"] == "operational"

    def test_enqueue_watcher_chunk_omits_empty_provenance_routing_fields(self, tmp_path):
        path = enqueue_watcher_chunk(
            chunk_id="rt-no-provenance-fields",
            content="queued watcher chunk without explicit provenance routing fields",
            metadata={},
            source_file="/tmp/session.jsonl",
            project="repo",
            content_type="assistant_text",
            value_type="medium",
            created_at="2026-07-08T12:00:00Z",
            conversation_id="session",
            queue_dir=tmp_path,
        )

        item = json.loads(path.read_text())

        assert "provenance_class" not in item
        assert "content_class" not in item

    def test_drain_preserves_hook_event_created_at_and_project(self, tmp_path, monkeypatch):
        """Hook/realtime queue events must replay reservation metadata, not flush time."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "hook-created-at.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        event = {
            "kind": "hook_chunk",
            "session_id": "session-created-at",
            "chunk_id": "rt-session-created-at",
            "content": "hook queue created_at reservation timestamp should survive drain",
            "content_hash": "created-at-hash",
            "project": "brainlayer",
            "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
            "created_at": "2026-06-06T20:04:14Z",
        }
        queue_dir.mkdir()
        (queue_dir / "hook-created-at.jsonl").write_text(json.dumps(event) + "\n")

        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT created_at, project, source FROM chunks WHERE id = ?", (event["chunk_id"],)
            ).fetchone()

        assert drained == 1
        assert row == ("2026-06-06T20:04:14Z", "brainlayer", "realtime")

    def test_drain_sets_ingested_at_for_arbitrated_watcher_chunk(self, tmp_path, monkeypatch):
        """Queued watcher chunks need drain-time liveness distinct from transcript time."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-ingested-at.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-session-watcher-ingested",
            "content": "queued watcher chunk should preserve old transcript created_at but record fresh ingestion time",
            "metadata": {"session_id": "session-watcher-ingested"},
            "project": "brainlayer",
            "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
            "content_type": "assistant_text",
            "value_type": "high",
            "created_at": "2026-06-06T20:04:14Z",
            "conversation_id": "session-watcher-ingested",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-created-at.jsonl").write_text(json.dumps(event) + "\n")

        before = int(time.time())
        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")
        after = int(time.time())

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT created_at, ingested_at, source FROM chunks WHERE id = ?", (event["chunk_id"],)
            ).fetchone()

        assert drained == 1
        assert row is not None
        assert row[0] == "2026-06-06T20:04:14Z"
        assert before - 5 <= row[1] <= after + 5
        assert row[2] == "realtime_watcher"

    def test_drain_persists_watcher_provenance_routing_fields(self, tmp_path, monkeypatch):
        """Arbitrated watcher chunks must keep provenance-derived routing fields."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-provenance-routing.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-session-provenance-routing",
            "content": "queued cursor gather transcript should route to operational FTS only",
            "metadata": {"session_id": "session-provenance-routing"},
            "project": "brainlayer",
            "source_file": "/tmp/.cursor/projects/brainlayer/agent-transcripts/session.jsonl",
            "content_type": "assistant_text",
            "value_type": "medium",
            "created_at": "2026-07-08T12:00:00Z",
            "conversation_id": "session-provenance-routing",
            "provenance_class": "cursor-gather",
            "source_class": "cli-agent",
            "content_class": "operational",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-provenance-routing.jsonl").write_text(json.dumps(event) + "\n")

        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                """
                SELECT content_class, provenance_class, source_class,
                       (SELECT COUNT(*) FROM chunks_fts WHERE chunk_id = chunks.id),
                       (SELECT COUNT(*) FROM chunks_fts_operational WHERE chunk_id = chunks.id)
                FROM chunks WHERE id = ?
                """,
                (event["chunk_id"],),
            ).fetchone()

        assert drained == 1
        assert row == ("operational", "cursor-gather", "cli-agent", 0, 1)

    @pytest.mark.parametrize("dead_value", ["AGENT-INFERENCE", "RAW-ETAN-DIRECT", "AGENT-PARAPHRASE"])
    def test_drain_refuses_dead_provenance_taxonomy_on_watcher_path(self, tmp_path, monkeypatch, caplog, dead_value):
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-dead-provenance.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-watcher-dead-provenance",
            "content": "queued watcher event must reject a dead provenance taxonomy value",
            "metadata": {"session_id": "watcher-dead-provenance"},
            "source_file": str(tmp_path / "session.jsonl"),
            "provenance_class": dead_value,
            "source_class": "cli-agent",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-dead-provenance.jsonl").write_text(json.dumps(event) + "\n")

        with caplog.at_level("WARNING", logger="brainlayer.drain"):
            drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT provenance_class, source_class FROM chunks WHERE id = ?",
                (event["chunk_id"],),
            ).fetchone()

        assert drained == 1
        assert row == (None, "cli-agent")
        assert f"refused invalid provenance_class={dead_value!r}" in caplog.text

    def test_drain_classifies_legacy_watcher_event_without_routing_fields(self, tmp_path, monkeypatch):
        """Legacy watcher queue files without explicit routing fields still use classifier fallback."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-legacy-classification.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-session-legacy-classification",
            "content": "smoke test query should remain hidden from default FTS after old queued watcher replay",
            "metadata": {"session_id": "session-legacy-classification"},
            "project": "brainlayer",
            "source_file": "/tmp/session.jsonl",
            "content_type": "assistant_text",
            "value_type": "medium",
            "created_at": "2026-07-08T12:00:00Z",
            "conversation_id": "session-legacy-classification",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-legacy-classification.jsonl").write_text(json.dumps(event) + "\n")

        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                """
                SELECT content_class,
                       (SELECT COUNT(*) FROM chunks_fts WHERE chunk_id = chunks.id),
                       (SELECT COUNT(*) FROM chunks_fts_operational WHERE chunk_id = chunks.id)
                FROM chunks WHERE id = ?
                """,
                (event["chunk_id"],),
            ).fetchone()

        assert drained == 1
        assert row == ("test", 0, 0)

    def test_drain_refreshes_ingested_at_for_duplicate_arbitrated_watcher_chunk(self, tmp_path, monkeypatch):
        """Duplicate watcher chunks still count as fresh durable watcher ingestion."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-duplicate-ingested-at.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        content = "duplicate queued watcher chunk should refresh ingestion liveness without changing event time"
        old_ingested_at = 123
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO chunks (id, content, metadata, source, source_file, created_at, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "rt-session-watcher-duplicate",
                    content,
                    "{}",
                    "realtime_watcher",
                    "/Users/test/Gits/brainlayer/session.jsonl",
                    "2026-06-06T20:04:14Z",
                    old_ingested_at,
                ),
            )
            conn.commit()
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-session-watcher-duplicate",
            "content": content,
            "metadata": {"session_id": "session-watcher-duplicate"},
            "project": "brainlayer",
            "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
            "content_type": "assistant_text",
            "value_type": "high",
            "created_at": "2026-06-06T20:04:14Z",
            "conversation_id": "session-watcher-duplicate",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-duplicate.jsonl").write_text(json.dumps(event) + "\n")

        monkeypatch.setattr("brainlayer.drain.time.time", lambda: 2000)
        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT created_at, ingested_at, seen_count, source FROM chunks WHERE id = ?",
                (event["chunk_id"],),
            ).fetchone()

        assert drained == 1
        assert row == ("2026-06-06T20:04:14Z", 2000, 2, "realtime_watcher")

    def test_drain_records_liveness_when_watcher_merges_non_realtime_canonical(self, tmp_path, monkeypatch):
        """Watcher merges into non-realtime rows still need a durable liveness signal."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "watcher-manual-canonical-liveness.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        content = "watcher duplicate into a manual canonical row should still count as durable watcher work"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO chunks (id, content, metadata, source, source_file, created_at, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "rt-session-manual-canonical",
                    content,
                    "{}",
                    "manual",
                    "brainlayer-store",
                    "2026-06-06T20:04:14Z",
                    123,
                ),
            )
            conn.commit()
        event = {
            "kind": "watcher_chunk",
            "chunk_id": "rt-session-manual-canonical",
            "content": content,
            "metadata": {"session_id": "session-manual-canonical"},
            "project": "brainlayer",
            "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
            "content_type": "assistant_text",
            "value_type": "high",
            "created_at": "2026-06-06T20:04:14Z",
            "conversation_id": "session-manual-canonical",
        }
        queue_dir.mkdir()
        (queue_dir / "watcher-manual-canonical.jsonl").write_text(json.dumps(event) + "\n")

        monkeypatch.setattr("brainlayer.drain.time.time", lambda: 2000)
        drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=tmp_path / "drain.log")

        with sqlite3.connect(db_path) as conn:
            chunk_row = conn.execute(
                "SELECT source, ingested_at, seen_count FROM chunks WHERE id = ?",
                (event["chunk_id"],),
            ).fetchone()
            liveness_row = conn.execute(
                "SELECT chunk_id, ingested_at FROM watcher_liveness_events WHERE chunk_id = ?",
                (event["chunk_id"],),
            ).fetchone()

        assert drained == 1
        assert chunk_row == ("manual", 123, 2)
        assert liveness_row == (event["chunk_id"], 2000)

    def test_record_watcher_liveness_requires_schema_initialized(self, tmp_path):
        """Per-event liveness recording must not run schema DDL on the write hot path."""
        from brainlayer import drain

        conn = apsw.Connection(str(tmp_path / "brainlayer.db"))
        try:
            with pytest.raises(apsw.SQLError, match="no such table: watcher_liveness_events"):
                drain._record_watcher_liveness(conn, "rt-watcher-liveness", 2000)

            drain._ensure_watcher_liveness_schema(conn)
            drain._record_watcher_liveness(conn, "rt-watcher-liveness", 2000)

            row = conn.execute(
                "SELECT chunk_id, ingested_at FROM watcher_liveness_events WHERE chunk_id = ?",
                ("rt-watcher-liveness",),
            ).fetchone()
        finally:
            conn.close()

        assert row == ("rt-watcher-liveness", 2000)

    def test_drain_embeds_hook_event_chunk(self, tmp_path, monkeypatch):
        """Hook queue events must return chunk IDs so drain can embed them."""
        from brainlayer.vector_store import VectorStore

        db_path = tmp_path / "hook-embedded.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "1")
        event = {
            "kind": "hook_chunk",
            "session_id": "session-embedded",
            "chunk_id": "rt-session-embedded",
            "content": "hook queue event should receive a vector row from drain",
            "content_hash": "embedded-hash",
            "project": "brainlayer",
            "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
            "created_at": "2026-06-06T20:04:14Z",
        }
        queue_dir.mkdir()
        (queue_dir / "hook-embedded.jsonl").write_text(json.dumps(event) + "\n")

        drained = drain_once(
            db_path=db_path,
            queue_dir=queue_dir,
            batch_size=1,
            log_path=tmp_path / "drain.log",
            embed_fn=lambda _content: [0.0] * 1024,
        )

        conn = _open_connection(db_path)
        try:
            row = conn.execute("SELECT chunk_id FROM chunk_vectors WHERE chunk_id = ?", (event["chunk_id"],)).fetchone()
        finally:
            conn.close()

        assert drained == 1
        assert row == (event["chunk_id"],)

    def test_apply_hook_returns_canonical_chunk_id_for_embedding(self, monkeypatch):
        """Merged hook events should embed the canonical row, not the duplicate ID."""
        from brainlayer import drain

        def fake_insert_or_merge(_conn, _row, _probe):
            return "rt-canonical"

        monkeypatch.setattr(drain, "_insert_or_merge_chunk", fake_insert_or_merge)

        result = drain._apply_hook(
            None,
            {
                "session_id": "session-duplicate",
                "chunk_id": "rt-duplicate",
                "content": "queued realtime duplicate should report canonical id",
                "content_hash": "duplicate-hash",
                "source_file": "/Users/test/Gits/brainlayer/session.jsonl",
                "created_at": "2026-06-06T20:04:14Z",
            },
        )

        assert result.chunk_id == "rt-canonical"

    def test_drain_once_uses_nonblocking_checkpoint_on_hot_path(self, tmp_path, monkeypatch):
        """The live drain loop must not wedge behind a large pinned WAL checkpoint."""
        from brainlayer import drain

        queue_dir = tmp_path / "queue"
        queue_dir.mkdir()
        (queue_dir / "noop.jsonl").write_text(json.dumps({"kind": "noop"}) + "\n", encoding="utf-8")
        checkpoint_sql: list[str] = []

        class FakeConnection:
            def execute(self, sql, *_args):
                if "wal_checkpoint" in sql:
                    checkpoint_sql.append(sql)
                return []

            def setbusytimeout(self, _timeout_ms):
                return None

            def close(self):
                return None

        monkeypatch.setattr(drain, "_open_connection", lambda _db_path: FakeConnection())
        monkeypatch.setattr(drain, "_ensure_enrichment_update_schema", lambda _conn: None)
        monkeypatch.setattr(drain, "_ensure_rewind_archive_schema", lambda _conn: None)
        monkeypatch.setattr(drain, "ensure_dedupe_schema", lambda _conn: None)
        monkeypatch.setattr(drain, "_apply_event", lambda _conn, _event: drain.ApplyResult())

        drained = drain_once(db_path=tmp_path / "db.sqlite", queue_dir=queue_dir, batch_size=1)

        assert drained == 1
        assert checkpoint_sql == ["PRAGMA wal_checkpoint(PASSIVE)"]

    def test_large_wal_escalates_to_rate_limited_restart_checkpoint(self, tmp_path, monkeypatch):
        """A large WAL gets a bounded reset attempt without RESTART on every commit."""
        from brainlayer import drain

        checkpoint_sql: list[str] = []

        class FakeResult:
            def fetchone(self):
                return (0, 100, 100)

        class FakeConnection:
            def execute(self, sql, *_args):
                if "wal_checkpoint" in sql:
                    checkpoint_sql.append(sql)
                return FakeResult()

            def setbusytimeout(self, _timeout_ms):
                return None

        monkeypatch.setenv("BRAINLAYER_WAL_RESTART_HIGH_WATER_BYTES", "1")
        monkeypatch.setenv("BRAINLAYER_WAL_RESTART_MIN_INTERVAL_SECONDS", "60")
        monkeypatch.setattr(drain, "_wal_size_bytes", lambda _path: 100)
        monkeypatch.setattr(drain.time, "monotonic", lambda: 1_000.0)
        drain._LAST_RESTART_ATTEMPT.clear()

        first = drain._post_commit_checkpoint(FakeConnection(), tmp_path / "brainlayer.db")
        second = drain._post_commit_checkpoint(FakeConnection(), tmp_path / "brainlayer.db")

        assert first == 2
        assert second == 1
        assert checkpoint_sql == [
            "PRAGMA wal_checkpoint(PASSIVE)",
            "PRAGMA wal_checkpoint(RESTART)",
            "PRAGMA wal_checkpoint(PASSIVE)",
        ]

    def test_post_commit_checkpoint_guard_failure_is_nonfatal(self, tmp_path, monkeypatch):
        """Checkpoint bookkeeping cannot turn a committed queue item into a replay."""
        from brainlayer import drain

        class BrokenGuard:
            def __enter__(self):
                raise OSError("checkpoint lock unavailable")

            def __exit__(self, *_args):
                return False

        monkeypatch.setattr(drain, "checkpoint_guard", lambda *_args, **_kwargs: BrokenGuard())

        assert drain._post_commit_checkpoint(MagicMock(), tmp_path / "brainlayer.db") == 0

    def test_drain_prepares_all_schema_before_acquiring_immediate_write_lock(self, tmp_path, monkeypatch):
        """Schema/FTS inspection must not hold the exclusive writer transaction."""
        from brainlayer import drain

        queue_dir = tmp_path / "queue"
        queue_dir.mkdir()
        (queue_dir / "noop.jsonl").write_text(json.dumps({"kind": "noop"}) + "\n", encoding="utf-8")
        events: list[str] = []

        class FakeConnection:
            def execute(self, sql, *_args):
                events.append(sql.strip())
                return []

            def setbusytimeout(self, _timeout_ms):
                return None

            def close(self):
                return None

        monkeypatch.setattr(drain, "_open_connection", lambda _db_path: FakeConnection())
        monkeypatch.setattr(drain, "_ensure_enrichment_update_schema", lambda _conn: events.append("enrichment-schema"))
        monkeypatch.setattr(drain, "_ensure_watcher_liveness_schema", lambda _conn: events.append("liveness-schema"))
        monkeypatch.setattr(drain, "_ensure_rewind_archive_schema", lambda _conn: events.append("rewind-schema"))
        monkeypatch.setattr(drain, "ensure_dedupe_schema", lambda _conn: events.append("dedupe-schema"))
        monkeypatch.setattr(drain, "_apply_event", lambda _conn, _event: drain.ApplyResult())

        assert drain_once(db_path=tmp_path / "db.sqlite", queue_dir=queue_dir, batch_size=1) == 1

        begin_index = events.index("BEGIN IMMEDIATE")
        assert events.index("enrichment-schema") < begin_index
        assert events.index("liveness-schema") < begin_index
        assert events.index("rewind-schema") < begin_index
        assert events.index("dedupe-schema") < begin_index


class TestSingleWriterQueue:
    def test_single_worker_serializes_writes(self):
        from brainlayer.pipeline.write_queue import WriteQueue

        write_queue = WriteQueue(maxsize=32)
        write_queue.start()

        submission_order = []
        persisted_order = []
        lock = threading.Lock()
        barrier = threading.Barrier(6)
        futures = [None] * 5

        def submit_value(index: int) -> None:
            barrier.wait()
            with lock:
                submission_order.append(index)
                futures[index] = write_queue.submit(
                    f"write-{index}",
                    lambda idx=index: persisted_order.append(idx),
                )

        threads = [threading.Thread(target=submit_value, args=(i,)) for i in range(5)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()
        for future in futures:
            future.result(timeout=2)

        write_queue.stop()

        assert persisted_order == submission_order

    def test_queue_durability_on_crash(self):
        from brainlayer.pipeline.write_queue import WriteQueue

        write_queue = WriteQueue(maxsize=32)
        write_queue.start()

        persisted = []

        def raise_error() -> None:
            raise RuntimeError("boom")

        crash_future = write_queue.submit(
            "crash-write",
            raise_error,
            crash_on_error=True,
        )
        futures = [write_queue.submit(f"write-{index}", lambda idx=index: persisted.append(idx)) for index in range(9)]

        with pytest.raises(RuntimeError, match="boom"):
            crash_future.result(timeout=2)

        write_queue.start()
        for future in futures:
            future.result(timeout=2)

        write_queue.stop()

        assert persisted == list(range(9))

    def test_submit_raises_when_queue_is_full(self):
        from brainlayer.pipeline.write_queue import WriteQueue, WriteQueueFullError

        write_queue = WriteQueue(maxsize=1)
        write_queue.start = lambda: None
        first_future = write_queue.submit("write-0", lambda: None)

        with pytest.raises(WriteQueueFullError, match="write queue is full"):
            write_queue.submit("write-1", lambda: None, timeout=0.01)
        assert not first_future.done()


class TestFlushPendingStores:
    """Flush pending JSONL queue back to DB."""

    def test_flush_drains_queue(self, tmp_path):
        """Successful flush empties the JSONL file."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(json.dumps({"content": "queued item", "memory_type": "note"}) + "\n")

        mock_store = MagicMock()
        mock_embed = MagicMock(return_value=[0.1] * 1024)

        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            # store_memory is imported inside _flush_pending_stores via `from ..store import store_memory`
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "test-123", "related": []}
                flushed = _flush_pending_stores(mock_store, mock_embed)

        assert flushed == 1
        assert not pending_path.exists()  # File deleted after full flush

    def test_drain_store_event_initializes_missing_schema(self, tmp_path, monkeypatch):
        """Queued store replay must recover if the first store deferred before schema init."""
        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        queue_dir.mkdir()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        queued = queue_dir / "store-fresh-schema.jsonl"
        queued.write_text(
            json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": "manual-fresh-schema",
                    "content": "fresh queued store should create schema before replay",
                    "memory_type": "note",
                    "project": "test",
                    "created_at": "2026-06-19T08:54:00Z",
                }
            )
            + "\n"
        )

        assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1
        assert not queued.exists()
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT id, content, project FROM chunks WHERE id = ?",
                ("manual-fresh-schema",),
            ).fetchone()
        assert row == (
            "manual-fresh-schema",
            "fresh queued store should create schema before replay",
            "test",
        )

    def test_drain_marks_fallback_source_after_store_commit(self, tmp_path, monkeypatch, fallback_repo):
        """Fallback replay debt clears only after the queued store lands in the DB."""
        from brainlayer.fallback_replay import _fallback_chunk_id, inventory_fallbacks, parse_fallback_file

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        repo = fallback_repo
        fallback_path = repo / "docs.local" / "decisions" / "pending.md"
        queue_dir.mkdir()
        fallback_path.parent.mkdir(parents=True)
        fallback_path.write_text(
            "---\n"
            "intended_brain_store: true\n"
            "importance: 8\n"
            "tags: [fallback-replay]\n"
            "timestamp: 2026-06-12T19:54:07+03:00\n"
            "retry_attempted: true\n"
            "chunk_id:\n"
            "---\n"
            "queued fallback body\n",
            encoding="utf-8",
        )
        fallback_chunk_id = _fallback_chunk_id(parse_fallback_file(fallback_path))
        fallback_path.write_text(
            fallback_path.read_text(encoding="utf-8").replace(
                "chunk_id:\n",
                f"queued_chunk_id: {fallback_chunk_id}\nchunk_id:\n",
            ),
            encoding="utf-8",
        )
        queued = queue_dir / "fallback-replay-1.jsonl"
        queued.write_text(
            json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": fallback_chunk_id,
                    "content": "queued fallback body\n",
                    "memory_type": "note",
                    "project": "systems",
                    "created_at": "2026-06-12T19:54:07+03:00",
                    "metadata": {
                        "fallback_source_path": str(fallback_path),
                        "origin_repo_path": str(repo),
                        "replayed_by": "phase-1-test",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1

        assert not queued.exists()
        updated_entry = parse_fallback_file(fallback_path)
        assert updated_entry.frontmatter["chunk_id"] == fallback_chunk_id
        assert inventory_fallbacks(tmp_path, scope_map={}).summary()["green"] is True

    def test_drain_deduplicates_duplicate_fallback_store_queue_files_by_chunk_id(
        self, tmp_path, monkeypatch, fallback_repo
    ):
        """Downstream ingestion is idempotent even if replay queued the same fallback twice."""
        from brainlayer.fallback_replay import _fallback_chunk_id, parse_fallback_file

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        repo = fallback_repo
        fallback_path = repo / "docs.local" / "decisions" / "pending.md"
        queue_dir.mkdir()
        fallback_path.parent.mkdir(parents=True)
        fallback_path.write_text(
            "---\n"
            "intended_brain_store: true\n"
            "importance: 8\n"
            "timestamp: 2026-06-12T19:54:07+03:00\n"
            "retry_attempted: true\n"
            "chunk_id:\n"
            "---\n"
            "queued fallback body\n",
            encoding="utf-8",
        )
        fallback_chunk_id = _fallback_chunk_id(parse_fallback_file(fallback_path))
        fallback_path.write_text(
            fallback_path.read_text(encoding="utf-8").replace(
                "chunk_id:\n",
                f"queued_chunk_id: {fallback_chunk_id}\nchunk_id:\n",
            ),
            encoding="utf-8",
        )
        payload = {
            "kind": "store_memory",
            "chunk_id": fallback_chunk_id,
            "content": "queued fallback body\n",
            "memory_type": "note",
            "project": "systems",
            "created_at": "2026-06-12T19:54:07+03:00",
            "metadata": {
                "fallback_source_path": str(fallback_path),
                "origin_repo_path": str(repo),
                "replayed_by": "phase-1-test",
            },
        }
        first = queue_dir / "fallback-replay-1.jsonl"
        second = queue_dir / "fallback-replay-2.jsonl"
        first.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        second.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=2, log_path=log_path) == 2

        assert not first.exists()
        assert not second.exists()
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT id, content, seen_count FROM chunks WHERE id = ?",
                (fallback_chunk_id,),
            ).fetchall()
        assert rows == [(fallback_chunk_id, "queued fallback body", 2)]
        updated_entry = parse_fallback_file(fallback_path)
        assert updated_entry.frontmatter["chunk_id"] == fallback_chunk_id
        assert "queued_chunk_id" not in updated_entry.frontmatter

    def test_drain_marks_fallback_source_with_queued_id_after_duplicate_merge(
        self, tmp_path, monkeypatch, fallback_repo
    ):
        """A duplicate merge returns the canonical DB id but the fallback file still clears by queued id."""
        from brainlayer import drain
        from brainlayer.fallback_replay import _fallback_chunk_id, parse_fallback_file

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        repo = fallback_repo
        fallback_path = repo / "docs.local" / "decisions" / "pending.md"
        queue_dir.mkdir()
        fallback_path.parent.mkdir(parents=True)
        fallback_path.write_text(
            "---\n"
            "intended_brain_store: true\n"
            "importance: 8\n"
            "timestamp: 2026-06-12T19:54:07+03:00\n"
            "retry_attempted: true\n"
            "chunk_id:\n"
            "---\n"
            "queued fallback body\n",
            encoding="utf-8",
        )
        fallback_chunk_id = _fallback_chunk_id(parse_fallback_file(fallback_path))
        fallback_path.write_text(
            fallback_path.read_text(encoding="utf-8").replace(
                "chunk_id:\n",
                f"queued_chunk_id: {fallback_chunk_id}\nchunk_id:\n",
            ),
            encoding="utf-8",
        )
        queued = queue_dir / "fallback-replay-duplicate.jsonl"
        queued.write_text(
            json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": fallback_chunk_id,
                    "content": "queued fallback body\n",
                    "memory_type": "note",
                    "project": "systems",
                    "created_at": "2026-06-12T19:54:07+03:00",
                    "metadata": {
                        "fallback_source_path": str(fallback_path),
                        "origin_repo_path": str(repo),
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        monkeypatch.setattr(drain, "_insert_or_merge_chunk", lambda _conn, _values, _probe: "canonical-existing")

        assert drain.drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1

        assert not queued.exists()
        updated_entry = parse_fallback_file(fallback_path)
        assert updated_entry.frontmatter["chunk_id"] == fallback_chunk_id
        assert "queued_chunk_id" not in updated_entry.frontmatter

    def test_drain_deletes_queue_after_post_commit_fallback_marker_failure(self, tmp_path, monkeypatch, fallback_repo):
        from brainlayer import drain

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        fallback_path = fallback_repo / "docs.local" / "decisions" / "pending.md"
        fallback_path.parent.mkdir(parents=True)
        fallback_path.write_text("---\nintended_brain_store: true\n---\nPending note.\n")
        queued = enqueue_store(
            content="fallback marker commit body",
            memory_type="note",
            project="systems",
            queue_dir=queue_dir,
            fallback_source_path=str(fallback_path),
        )
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        def fail_marker_update(*_args, **_kwargs):
            raise RuntimeError("marker write failed after commit")

        monkeypatch.setattr(drain, "_mark_fallback_replays", fail_marker_update)

        drained = drain.drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path)

        assert drained == 1
        assert not queued.exists()
        conn = apsw.Connection(str(db_path))
        try:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE content = ?", ("fallback marker commit body",)
                ).fetchone()[0]
                == 1
            )
        finally:
            conn.close()
        assert "post-commit fallback replay marker update failed" in log_path.read_text(encoding="utf-8")

    def test_drain_keeps_fallback_marker_pending_when_queue_cleanup_fails(self, tmp_path, monkeypatch, fallback_repo):
        from brainlayer import drain

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        fallback_path = fallback_repo / "docs.local" / "decisions" / "pending.md"
        fallback_path.parent.mkdir(parents=True)
        fallback_path.write_text(
            "---\n"
            "intended_brain_store: true\n"
            "importance: 8\n"
            "timestamp: 2026-06-12T19:54:07+03:00\n"
            "chunk_id:\n"
            "---\n"
            "cleanup failure body\n",
            encoding="utf-8",
        )
        queued = enqueue_store(
            content="cleanup failure body",
            memory_type="note",
            project="systems",
            queue_dir=queue_dir,
            fallback_source_path=str(fallback_path),
        )
        marker_calls = []

        def fail_unlink(_path, _log_path):
            raise OSError("disk full")

        def record_marker(*args, **kwargs):
            marker_calls.append((args, kwargs))

        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        monkeypatch.setattr(drain, "_unlink_processed_file", fail_unlink)
        monkeypatch.setattr(drain, "_mark_fallback_replays", record_marker)

        drained = drain.drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path)

        assert drained == 1
        assert queued.exists()
        assert marker_calls == []
        assert "chunk_id:\n" in fallback_path.read_text(encoding="utf-8")

    def test_drain_preserves_store_queue_when_schema_bootstrap_writer_in_use(self, tmp_path, monkeypatch):
        """Schema bootstrap contention must preserve queued store files for retry."""
        from brainlayer.vector_store import WriterInUseError

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        queue_dir.mkdir()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        queued = queue_dir / "store-schema-contended.jsonl"
        queued.write_text(
            json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": "manual-schema-contended",
                    "content": "store queue should survive contended schema bootstrap",
                    "memory_type": "note",
                    "project": "test",
                }
            )
            + "\n"
        )

        with patch(
            "brainlayer.drain._ensure_drain_db_schema",
            side_effect=WriterInUseError("another writer is using brainlayer.db (pid 123)"),
        ):
            drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path)

        assert drained == 0
        assert queued.exists()
        assert "batch preserved" in log_path.read_text()

    def test_drain_stops_after_forced_schema_bootstrap_writer_in_use(self, tmp_path, monkeypatch):
        """A schema-blocked store file must stop later queue files from draining."""
        from brainlayer.vector_store import WriterInUseError

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        queue_dir.mkdir()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE marker(id TEXT)")

        first = queue_dir / "a-store-schema-contended.jsonl"
        second = queue_dir / "b-store-must-wait.jsonl"
        first_payload = {
            "kind": "store_memory",
            "chunk_id": "manual-schema-contended-1",
            "content": "first store should preserve queue order",
            "memory_type": "note",
            "project": "test",
        }
        second_payload = {
            "kind": "store_memory",
            "chunk_id": "manual-schema-contended-2",
            "content": "second store must not be attempted after first schema block",
            "memory_type": "note",
            "project": "test",
        }
        first.write_text(json.dumps(first_payload) + "\n")
        second.write_text(json.dumps(second_payload) + "\n")
        first_before = first.read_text()
        second_before = second.read_text()

        with patch(
            "brainlayer.drain._ensure_drain_db_schema",
            side_effect=WriterInUseError("another writer is using brainlayer.db (pid 123)"),
        ) as ensure_schema:
            drained = drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=2, log_path=log_path)

        assert drained == 0
        assert ensure_schema.call_count == 1
        assert first.read_text() == first_before
        assert second.read_text() == second_before

    def test_burn_drain_preserves_store_queue_when_schema_bootstrap_writer_in_use(self, tmp_path, monkeypatch):
        """Burn drain must preserve store files if first-run schema init is contended."""
        from brainlayer.vector_store import WriterInUseError

        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        queue_dir.mkdir()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

        queued = queue_dir / "store-schema-contended.jsonl"
        queued.write_text(
            json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": "manual-schema-contended",
                    "content": "burn drain should preserve contended schema bootstrap",
                    "memory_type": "note",
                    "project": "test",
                }
            )
            + "\n"
        )

        with patch(
            "brainlayer.drain._ensure_drain_db_schema",
            side_effect=WriterInUseError("another writer is using brainlayer.db (pid 123)"),
        ):
            result = burn_drain_once(
                db_path=db_path,
                queue_dir=queue_dir,
                batch_size=1,
                log_path=log_path,
            )

        assert result.failed_files == 1
        assert result.files_deleted == 0
        assert queued.exists()
        assert "batch preserved" in log_path.read_text()

    def test_burn_drain_missing_chunks_retry_counts_events_once(self, tmp_path, monkeypatch):
        """A failed first schema attempt must not inflate committed event counts."""
        db_path = tmp_path / "brainlayer.db"
        queue_dir = tmp_path / "queue"
        log_path = tmp_path / "drain.log"
        queue_dir.mkdir()
        monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE marker(id TEXT)")

        queued = queue_dir / "store-missing-chunks-retry.jsonl"
        queued.write_text(
            json.dumps({"kind": "unknown", "content": "noop counted only after commit"})
            + "\n"
            + json.dumps(
                {
                    "kind": "store_memory",
                    "chunk_id": "manual-missing-chunks-retry",
                    "content": "burn drain retry should count committed events once",
                    "memory_type": "note",
                    "project": "test",
                }
            )
            + "\n"
        )

        result = burn_drain_once(
            db_path=db_path,
            queue_dir=queue_dir,
            batch_size=1,
            log_path=log_path,
        )

        assert result.applied_events == 2
        assert result.failed_files == 0
        assert result.files_deleted == 1
        assert not queued.exists()
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT id FROM chunks WHERE id = ?",
                ("manual-missing-chunks-retry",),
            ).fetchone()
        assert row == ("manual-missing-chunks-retry",)

    def test_flush_preserves_legacy_pending_chunk_id(self, tmp_path):
        """Legacy pending-stores flush must persist the caller-visible queued ID."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps(
                {
                    "chunk_id": "manual-promised1234",
                    "content": "queued item",
                    "memory_type": "note",
                }
            )
            + "\n"
        )

        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "manual-promised1234", "related": []}
                flushed = _flush_pending_stores(MagicMock(), MagicMock())

        assert flushed == 1
        assert mock_store_memory.call_args.kwargs["chunk_id"] == "manual-promised1234"

    def test_flush_defaults_brainbar_pending_line_without_memory_type_to_note(self, tmp_path):
        """BrainBar pending-store lines omit memory_type but must still replay through Python."""
        pending_path = tmp_path / "pending-stores.jsonl"
        content = "queued\u2028from\u2029BrainBar"
        pending_path.write_text(
            json.dumps(
                {
                    "chunk_id": "manual-brainbar1234",
                    "content": content,
                    "project": "brainlayer",
                    "source": "manual",
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "manual-brainbar1234", "related": []}
                flushed = _flush_pending_stores(MagicMock(), MagicMock())

        assert flushed == 1
        assert mock_store_memory.call_args.kwargs["memory_type"] == "note"
        assert mock_store_memory.call_args.kwargs["content"] == content
        assert not pending_path.exists()

    def test_flush_preserves_legacy_pending_created_at_and_project(self, tmp_path):
        """Legacy pending-stores flush must replay reservation metadata."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps(
                {
                    "chunk_id": "manual-promised5678",
                    "content": "queued item",
                    "memory_type": "note",
                    "project": "brainlayer",
                    "created_at": "2026-06-06T18:45:12Z",
                }
            )
            + "\n"
        )

        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "manual-promised5678", "related": []}
                flushed = _flush_pending_stores(MagicMock(), MagicMock())

        assert flushed == 1
        assert mock_store_memory.call_args.kwargs["chunk_id"] == "manual-promised5678"
        assert mock_store_memory.call_args.kwargs["project"] == "brainlayer"
        assert mock_store_memory.call_args.kwargs["created_at"] == "2026-06-06T18:45:12Z"

    def test_flush_preserves_legacy_pending_supersedes(self, tmp_path):
        """Legacy pending-stores flush must apply queued supersedes metadata."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps(
                {
                    "chunk_id": "manual-new1234",
                    "content": "replacement item",
                    "memory_type": "note",
                    "supersedes": "manual-old1234",
                }
            )
            + "\n"
        )

        mock_store = MagicMock()
        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "manual-new1234", "related": []}
                flushed = _flush_pending_stores(mock_store, MagicMock())

        assert flushed == 1
        mock_store.supersede_chunk.assert_called_once_with("manual-old1234", "manual-new1234")

    def test_flush_does_not_requeue_after_durable_store_when_legacy_supersedes_fails(self, tmp_path):
        """A failed supersede must not replay an already stored replacement."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps(
                {
                    "chunk_id": "manual-new1234",
                    "content": "replacement item",
                    "memory_type": "note",
                    "supersedes": "manual-old1234",
                }
            )
            + "\n"
        )

        mock_store = MagicMock()
        mock_store.supersede_chunk.return_value = False
        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory") as mock_store_memory:
                mock_store_memory.return_value = {"id": "manual-new1234", "related": []}
                flushed = _flush_pending_stores(mock_store, MagicMock())

        assert flushed == 1
        assert not pending_path.exists()
        mock_store.supersede_chunk.assert_called_once_with("manual-old1234", "manual-new1234")

    def test_flush_keeps_failed_items(self, tmp_path):
        """Items that fail to flush are kept in the queue."""
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps({"content": "good", "memory_type": "note"})
            + "\n"
            + json.dumps({"content": "bad", "memory_type": "note"})
            + "\n"
        )

        call_count = 0

        def side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise apsw.BusyError("still locked")
            return {"id": "test-123", "related": []}

        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=pending_path,
        ):
            with patch("brainlayer.store.store_memory", side_effect=side_effect):
                flushed = _flush_pending_stores(MagicMock(), MagicMock())

        assert flushed == 1
        remaining = pending_path.read_text().strip().splitlines()
        assert len(remaining) == 1
        assert json.loads(remaining[0])["content"] == "bad"

    def test_flush_noop_when_no_file(self, tmp_path):
        """Flush returns 0 when no pending file exists."""
        with patch(
            "brainlayer.mcp.store_handler._get_pending_store_path",
            return_value=tmp_path / "nonexistent.jsonl",
        ):
            flushed = _flush_pending_stores(MagicMock(), MagicMock())

        assert flushed == 0

    def test_legacy_pending_store_receipt_reports_replay_not_drain(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from brainlayer.mcp import store_handler

        pending_path = tmp_path / "pending-stores.jsonl"
        started = []
        schedule = MagicMock(return_value=None)
        monkeypatch.setattr(store_handler, "_schedule_pending_store_replay", schedule)
        monkeypatch.setattr(
            store_handler,
            "threading",
            SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: started.append(kw["target"].__name__))),
        )
        monkeypatch.setattr(store_handler, "_pending_replay_active", False)

        receipt = store_handler._deferred_store_receipt("manual-promised", pending_path)

        assert receipt["deferred"]["action"] == "queued_for_replay"
        schedule.assert_called_once_with()
        assert started == [], "receipt-only tests must not start an unowned replay"

    def test_legacy_pending_store_enqueue_and_flush_use_shared_file_lock(self, tmp_path):
        pending_path = tmp_path / "pending-stores.jsonl"
        fileno_to_path = {}
        real_open = builtins.open

        def tracking_open(file, *args, **kwargs):
            handle = real_open(file, *args, **kwargs)
            fileno_to_path[handle.fileno()] = str(file)
            return handle

        with (
            patch("brainlayer.queue_io.enqueue_store", side_effect=RuntimeError("queue unavailable")),
            patch("brainlayer.mcp.store_handler._get_pending_store_path", return_value=pending_path),
            patch("brainlayer.mcp.store_handler.open", side_effect=tracking_open),
            patch("brainlayer.mcp.store_handler.fcntl.flock") as flock,
        ):
            _queue_store({"content": "queued item", "memory_type": "note"})
            pending_path.write_text(json.dumps({"content": "queued item", "memory_type": "note"}) + "\n")
            with patch("brainlayer.store.store_memory", return_value={"id": "test-123", "related": []}):
                _flush_pending_stores(MagicMock(), MagicMock())

        exclusive_lock_paths = [
            fileno_to_path[call.args[0]] for call in flock.call_args_list if call.args[1] == fcntl.LOCK_EX
        ]
        assert exclusive_lock_paths == [str(tmp_path / ".pending-stores.jsonl.lock")] * 2

    def test_legacy_pending_store_lock_path_matches_brainbar_dotfile(self, tmp_path):
        from brainlayer.mcp.store_handler import _pending_store_lock_path

        pending_path = tmp_path / "pending-stores.jsonl"

        assert _pending_store_lock_path(pending_path) == tmp_path / ".pending-stores.jsonl.lock"

    def test_legacy_pending_store_path_follows_active_db_env(self, tmp_path, monkeypatch):
        from brainlayer.mcp.store_handler import _get_pending_store_path

        active_db = tmp_path / "active" / "brainlayer.db"
        monkeypatch.setenv("BRAINLAYER_DB", str(active_db))

        assert _get_pending_store_path() == active_db.parent / "pending-stores.jsonl"

    @pytest.mark.parametrize("interleave_heartbeat", [False, True])
    def test_flush_rewrites_remaining_legacy_queue_via_atomic_replace(
        self, tmp_path, monkeypatch, interleave_heartbeat
    ):
        pending_path = tmp_path / "pending-stores.jsonl"
        pending_path.write_text(
            json.dumps({"content": "good", "memory_type": "note"})
            + "\n"
            + json.dumps({"content": "bad", "memory_type": "note"})
            + "\n"
        )
        replaced = {}
        original_replace = type(pending_path).replace

        def track_replace(self, target):
            if target == pending_path:
                replaced["source"] = self
                replaced["target"] = target
            return original_replace(self, target)

        def side_effect(**kwargs):
            if kwargs["content"] == "bad":
                raise apsw.BusyError("still locked")
            return {"id": "test-123", "related": []}

        monkeypatch.setattr(type(pending_path), "replace", track_replace)
        with patch("brainlayer.mcp.store_handler._get_pending_store_path", return_value=pending_path):
            with patch("brainlayer.store.store_memory", side_effect=side_effect):
                flushed = _flush_pending_stores(MagicMock(), MagicMock())

        if interleave_heartbeat:
            from brainlayer.writer_telemetry import _atomic_write_json

            heartbeat_path = tmp_path / "writer-heartbeats" / "writer-txn-unrelated.json"
            assert _atomic_write_json(heartbeat_path, {"active_transactions": []})
            assert json.loads(heartbeat_path.read_text()) == {"active_transactions": []}

        assert flushed == 1
        assert replaced["source"] == pending_path.with_suffix(".jsonl.tmp")
        assert replaced["target"] == pending_path
        assert json.loads(pending_path.read_text().strip())["content"] == "bad"


# ---------------------------------------------------------------------------
# MCP handler resilience tests
# ---------------------------------------------------------------------------


def _frozen_monotonic(real_time_module):
    """The real `time` module with `monotonic()` pinned to one value.

    Everything else (`time.time`, `time.sleep`) delegates, so only the deadline arithmetic in
    store_handler is affected -- patching the global `time.monotonic` would also freeze asyncio's
    own clock.
    """
    pinned = real_time_module.monotonic()

    class _FrozenClock:
        def __getattr__(self, name):
            return getattr(real_time_module, name)

        @staticmethod
        def monotonic():
            return pinned

    return _FrozenClock()


class TestStoreRetryOnLock:
    """brain_store should queue to JSONL when DB is locked."""

    @pytest.mark.asyncio
    async def test_store_queues_on_busy_error(self, tmp_path):
        """When store_memory raises BusyError, the item is queued to JSONL."""
        from brainlayer.mcp.store_handler import _store

        queue_dir = tmp_path / "queue"

        with (
            patch("brainlayer.mcp.store_handler._get_vector_store") as mock_vs,
            patch("brainlayer.mcp.store_handler._get_embedding_model") as mock_em,
            patch("brainlayer.mcp.store_handler._normalize_project_name", return_value="test"),
            # store_memory is imported inside _store via `from ..store import store_memory`
            patch("brainlayer.store.store_memory", side_effect=apsw.BusyError("locked")),
            patch("brainlayer.queue_io.get_queue_dir", return_value=queue_dir),
        ):
            mock_em.return_value.embed_query.return_value = [0.1] * 1024

            result = await _store(
                content="test memory",
                memory_type="note",
                project="test",
            )

        # Should return queued response, not error
        texts, structured = result
        assert structured["chunk_id"].startswith("manual-")
        assert structured["queued"] is True
        assert any("queued" in t.text.lower() for t in texts)

        # Should have written to the unified queue
        files = list(queue_dir.glob("mcp-*.jsonl"))
        assert len(files) == 1
        item = json.loads(files[0].read_text().strip())
        assert item["kind"] == "store_memory"
        assert item["chunk_id"] == structured["chunk_id"]
        assert item["content"] == "test memory"

    @pytest.mark.asyncio
    async def test_store_retries_busy_error_before_queueing(self, tmp_path, monkeypatch):
        """brain_store should wait for short lock bursts instead of queueing immediately."""
        from brainlayer.mcp.store_handler import _store

        queue_dir = tmp_path / "queue"
        attempts = 0

        def flaky_store_memory(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise apsw.BusyError("database is locked")
            return {"id": "manual-landed", "related": []}

        with (
            patch("brainlayer.mcp.store_handler._get_vector_store", return_value=MagicMock()),
            patch("brainlayer.mcp.store_handler._normalize_project_name", return_value="test"),
            patch("brainlayer.store.store_memory", side_effect=flaky_store_memory),
            patch("brainlayer.queue_io.get_queue_dir", return_value=queue_dir),
        ):
            # _retry_delay alone does not make this test hermetic: `_store` also sets a
            # WALL-CLOCK deadline of now + BRAINLAYER_STORE_BUSY_BUDGET_MS (400ms by default).
            # On a loaded runner that budget expired after attempt 1 and the handler deferred
            # instead of retrying -- `assert 1 == 3` on ubuntu/py3.13, #762 attempt 1, with
            # "brain_store BusyError exceeded 400ms busy budget after attempt 1/4; deferring"
            # in the log. This test is about the RETRY LOOP, so take the clock out of it: a
            # 60s budget cannot expire across three mocked attempts on any runner.
            monkeypatch.setenv("BRAINLAYER_STORE_BUSY_BUDGET_MS", "60000")
            monkeypatch.setattr("brainlayer.mcp.store_handler._retry_delay", 0.001)
            texts, structured = await _store(
                content="test memory",
                memory_type="note",
                project="test",
            )

        assert attempts == 3
        # A landed write now names its outcome: STORED, and stored_new=True says
        # a new row was written rather than a duplicate being resolved (2026-08-19).
        assert structured == {
            "chunk_id": "manual-landed",
            "status": "STORED",
            "stored_new": True,
            "related": [],
        }
        assert any("manual-landed" in item.text for item in texts)
        assert not list(queue_dir.glob("mcp-*.jsonl"))

    @pytest.mark.asyncio
    async def test_store_busy_budget_governs_and_is_injectable(self, tmp_path, monkeypatch):
        """The wall-clock budget -- not the retry count -- decides when brain_store defers.

        The sibling retry test could patch `_retry_delay` but had no control over the
        deadline, so a slow runner silently turned "retry three times" into "defer after
        one". Pin the budget below the retry delay and the deferral becomes the asserted
        behaviour instead of the flake: attempt 1 raises, the remaining budget cannot
        cover the next backoff, the handler queues. With the 400ms default and this same
        delay it would retry instead -- which is exactly why the knob has to be reachable
        from a test.
        """
        from brainlayer.mcp.store_handler import _store

        queue_dir = tmp_path / "queue"
        attempts = 0

        def always_busy_store_memory(**kwargs):
            nonlocal attempts
            attempts += 1
            raise apsw.BusyError("database is locked")

        with (
            patch("brainlayer.mcp.store_handler._get_vector_store", return_value=MagicMock()),
            patch("brainlayer.mcp.store_handler._normalize_project_name", return_value="test"),
            patch("brainlayer.store.store_memory", side_effect=always_busy_store_memory),
            patch("brainlayer.queue_io.get_queue_dir", return_value=queue_dir),
        ):
            monkeypatch.setenv("BRAINLAYER_STORE_BUSY_BUDGET_MS", "100")
            monkeypatch.setattr("brainlayer.mcp.store_handler._retry_delay", 0.3)
            # A FROZEN monotonic clock. With a real one, a pathological stall between the
            # deadline stamp and the first budget read (store_handler.py:1029-1030) spends the
            # whole 100ms there, `_remaining_store_busy_budget_ms` raises before `store_memory` is
            # ever called, and the store defers with attempts == 0 -- passing for the wrong
            # reason. That is the same not-quite-hermetic timing the sibling test above was fixed
            # for (#773 round-1 review, low). Frozen, elapsed time cannot shrink the budget: every
            # read answers 100ms, so machine load is irrelevant and the branch under test is the
            # delay-vs-remaining one by construction -- int(0.3 * 1000) >= 100.
            #
            # 100ms is still the floor, freeze or no freeze: the remaining budget is computed as
            # `int((deadline - now) * 1000)`, and at a 1ms budget that float lands on 0 even with
            # a frozen clock. The freeze removes the CLOCK dependence, not the arithmetic.
            monkeypatch.setattr("brainlayer.mcp.store_handler.time", _frozen_monotonic(time))
            texts, structured = await _store(
                content="test memory",
                memory_type="note",
                project="test",
            )

        assert attempts == 1
        assert structured["queued"] is True
        assert structured["status"] == "DEFERRED"
        assert structured["deferred"]["reason"] == "DB_BUSY"
        assert any("queued" in item.text.lower() for item in texts)
        assert len(list(queue_dir.glob("mcp-*.jsonl"))) == 1

    @pytest.mark.asyncio
    async def test_arbitrated_store_validates_before_queueing(self, tmp_path, monkeypatch):
        """Arbitrated store should not report queued success for invalid content."""
        from brainlayer.mcp.store_handler import _store

        monkeypatch.setenv("BRAINLAYER_ARBITRATED", "1")
        with patch("brainlayer.queue_io.get_queue_dir", return_value=tmp_path):
            result = await _store(content="  ", memory_type="note", project="test")

        assert result.is_error is True
        assert "content must be non-empty" in result.content[0].text
        assert not list(tmp_path.glob("mcp-*.jsonl"))

    @pytest.mark.asyncio
    async def test_arbitrated_store_clears_search_cache(self, tmp_path, monkeypatch):
        """Queued stores invalidate local search cache even before the drain writes."""
        from brainlayer.mcp.store_handler import _store

        monkeypatch.setenv("BRAINLAYER_ARBITRATED", "1")
        with (
            patch("brainlayer.queue_io.get_queue_dir", return_value=tmp_path),
            patch("brainlayer.search_repo.clear_hybrid_search_cache") as clear_cache,
        ):
            texts, structured = await _store(content="queued cache invalidation", memory_type="note", project="test")

        assert structured["chunk_id"].startswith("manual-")
        assert structured["queued"] is True
        assert any("queued" in item.text.lower() for item in texts)
        clear_cache.assert_called_once_with()


def test_drain_limits_enrichment_events_per_transaction(tmp_path, monkeypatch):
    """Large enrichment queue files should be split so MCP store files can interleave."""
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"

    conn = apsw.Connection(str(db_path))
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    for idx in range(4):
        conn.execute(
            "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
            (f"c{idx}", f"content {idx}", f"h{idx}"),
        )
    conn.close()

    queue_file = enqueue_enrichment_updates(
        [{"chunk_id": f"c{idx}", "content_hash": f"h{idx}", "enrichment": {"summary": f"s{idx}"}} for idx in range(4)],
        queue_dir=queue_dir,
    )

    monkeypatch.setenv("BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION", "2")

    assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 2
    assert queue_file.exists()
    assert len(queue_file.read_text(encoding="utf-8").splitlines()) == 2

    conn = apsw.Connection(str(db_path))
    summaries = dict(conn.execute("SELECT id, summary FROM chunks ORDER BY id"))
    conn.close()

    assert summaries == {"c0": "s0", "c1": "s1", "c2": None, "c3": None}


def test_drain_yields_enrichment_cycle_when_interactive_file_appears(tmp_path, monkeypatch):
    """A new interactive store file must preempt the rest of a selected enrichment batch."""
    import brainlayer.drain as drain_module

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"

    conn = apsw.Connection(str(db_path))
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    for idx in range(2):
        conn.execute(
            "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
            (f"c{idx}", f"content {idx}", f"h{idx}"),
        )
    conn.close()

    first = enqueue_enrichment_updates(
        [{"chunk_id": "c0", "content_hash": "h0", "enrichment": {"summary": "s0"}}],
        queue_dir=queue_dir,
    )
    second = enqueue_enrichment_updates(
        [{"chunk_id": "c1", "content_hash": "h1", "enrichment": {"summary": "s1"}}],
        queue_dir=queue_dir,
    )

    real_unlink = drain_module._unlink_processed_file
    processed_enrichment_files = 0

    def create_interactive_after_first_unlink(path, log_path):
        nonlocal processed_enrichment_files
        real_unlink(path, log_path)
        if path.name.startswith("enrichment-"):
            processed_enrichment_files += 1
        if processed_enrichment_files == 1:
            (queue_dir / "mcp-interactive.jsonl").write_text(
                json.dumps(
                    {
                        "kind": "store_memory",
                        "chunk_id": "interactive-queued",
                        "content": "interactive queue file should preempt enrichment",
                        "memory_type": "note",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

    monkeypatch.setattr(drain_module, "_unlink_processed_file", create_interactive_after_first_unlink)

    assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path) == 1

    conn = apsw.Connection(str(db_path))
    summaries = dict(conn.execute("SELECT id, summary FROM chunks ORDER BY id"))
    conn.close()

    assert summaries in ({"c0": "s0", "c1": None}, {"c0": None, "c1": "s1"})
    assert sum(path.exists() for path in (first, second)) == 1
    assert (queue_dir / "mcp-interactive.jsonl").exists()


def test_drain_persists_enrichment_provenance_in_chunk_metadata(tmp_path):
    """Queued enrichment writes must stamp provenance fields onto chunk metadata."""
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"

    conn = apsw.Connection(str(db_path))
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            metadata TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO chunks (id, content, metadata, content_hash) VALUES (?, ?, ?, ?)",
        ("c-provenance", "content for provenance", json.dumps({"existing": True}), "h-prov"),
    )
    conn.close()

    enqueue_enrichment_updates(
        [
            {
                "chunk_id": "c-provenance",
                "content_hash": "h-prov",
                "enrichment": {"summary": "provenance summary"},
                "enrichment_model": "gemini-2.5-flash-lite",
                "enrichment_backend": "gemini-flex",
            }
        ],
        queue_dir=queue_dir,
    )

    assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1

    conn = apsw.Connection(str(db_path))
    try:
        summary, metadata_raw = conn.execute(
            "SELECT summary, metadata FROM chunks WHERE id = 'c-provenance'"
        ).fetchone()
    finally:
        conn.close()

    metadata = json.loads(metadata_raw)
    assert summary == "provenance summary"
    assert metadata["existing"] is True
    assert metadata["enrichment_model"] == "gemini-2.5-flash-lite"
    assert metadata["enrichment_backend"] == "gemini-flex"
    assert metadata["enriched_by"] == "gemini-2.5-flash-lite"


def _create_burn_drain_db(path):
    conn = apsw.Connection(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO chunks (id, content, summary, enriched_at, enrich_status, content_hash)
        VALUES
            ('already-done', 'content 1', 'old summary', '2026-05-30T00:00:00Z', 'success', 'h1'),
            ('needs-update', 'content 2', NULL, NULL, NULL, 'h2')
        """
    )
    conn.close()


def _create_provenance_drain_db(path, *, provenance_class="direct-session", source_class="cli-agent"):
    conn = apsw.Connection(str(path))
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            content_hash TEXT,
            provenance_class TEXT,
            source_class TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO chunks (id, content, content_hash, provenance_class, source_class)
        VALUES ('provenance-target', 'queued provenance boundary', 'provenance-hash', ?, ?)
        """,
        (provenance_class, source_class),
    )
    conn.close()


@pytest.mark.parametrize("dead_value", ["AGENT-INFERENCE", "RAW-ETAN-DIRECT", "AGENT-PARAPHRASE"])
def test_drain_refuses_dead_provenance_taxonomy_without_touching_source_class(tmp_path, caplog, dead_value):
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"
    _create_provenance_drain_db(db_path)
    enqueue_enrichment_updates(
        [
            {
                "chunk_id": "provenance-target",
                "content_hash": "provenance-hash",
                "enrichment": {"summary": "safe summary"},
                "provenance_class": dead_value,
            }
        ],
        queue_dir=queue_dir,
    )

    with caplog.at_level("WARNING", logger="brainlayer.drain"):
        assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1

    conn = apsw.Connection(str(db_path))
    try:
        row = conn.execute(
            "SELECT summary, provenance_class, source_class FROM chunks WHERE id = 'provenance-target'"
        ).fetchone()
    finally:
        conn.close()
    assert row == ("safe summary", "direct-session", "cli-agent")
    assert f"refused invalid provenance_class={dead_value!r}" in caplog.text


@pytest.mark.parametrize("event_value", ["codex-session", None])
def test_drain_preserves_valid_or_absent_provenance_class(tmp_path, event_value):
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"
    _create_provenance_drain_db(db_path)
    event = {
        "chunk_id": "provenance-target",
        "content_hash": "provenance-hash",
        "enrichment": {"summary": "safe summary"},
    }
    if event_value is not None:
        event["provenance_class"] = event_value
    enqueue_enrichment_updates([event], queue_dir=queue_dir)

    assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=1, log_path=log_path) == 1

    conn = apsw.Connection(str(db_path))
    try:
        row = conn.execute(
            "SELECT provenance_class, source_class FROM chunks WHERE id = 'provenance-target'"
        ).fetchone()
    finally:
        conn.close()
    assert row == (event_value or "direct-session", "cli-agent")


def test_burn_drain_skips_verified_stale_enrichment_and_applies_real_update(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)
    stale = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "already-done",
                "content_hash": "h1",
                "enrichment": {"summary": "redundant summary"},
            }
        ],
        queue_dir=queue_dir,
    )
    real = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "needs-update",
                "content_hash": "h2",
                "enrichment": {"summary": "real summary"},
            }
        ],
        queue_dir=queue_dir,
    )

    result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.applied_events == 1
    assert result.skipped_verified_stale == 1
    assert result.files_deleted == 2
    assert result.checkpoints == 1
    assert not stale.exists()
    assert not real.exists()
    conn = apsw.Connection(str(db_path))
    try:
        rows = dict(conn.execute("SELECT id, summary FROM chunks ORDER BY id"))
    finally:
        conn.close()
    assert rows == {"already-done": "old summary", "needs-update": "real summary"}


def test_burn_drain_precomputes_embeddings_before_begin_immediate(tmp_path, monkeypatch):
    from brainlayer import drain
    from brainlayer.vector_store import VectorStore

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    VectorStore(db_path).close()
    enqueue_store(
        content="burn embedding must not hold the SQLite write transaction",
        memory_type="note",
        project="brainlayer",
        queue_dir=queue_dir,
    )
    events: list[str] = []
    real_open = drain._open_connection

    class RecordingConnection:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, sql, *args, **kwargs):
            if sql.strip().upper() == "BEGIN IMMEDIATE":
                events.append("begin")
            return self._connection.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "1")
    monkeypatch.setattr(drain, "_open_connection", lambda path: RecordingConnection(real_open(path)))

    result = drain.burn_drain_once(
        db_path=db_path,
        queue_dir=queue_dir,
        batch_size=10,
        log_path=log_path,
        embed_fn=lambda _content: events.append("embed") or [0.0] * 1024,
    )

    assert result.applied_events == 1
    assert events.index("embed") < events.index("begin")


def test_burn_drain_adds_provenance_columns_on_fresh_schema_before_queued_update(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
        ("fresh-c1", "fresh DB queued provenance should persist", "fresh-hash"),
    )
    conn.close()

    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "fresh-c1",
                "content_hash": "fresh-hash",
                "enrichment": {"summary": "fresh summary"},
                "enrichment_model": "gemini-2.5-flash-lite",
                "enrichment_backend": "gemini-flex",
            }
        ],
        queue_dir=queue_dir,
    )

    result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.applied_events == 1
    assert not queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
        row = conn.execute(
            "SELECT summary, enrichment_model, enrichment_backend FROM chunks WHERE id = ?",
            ("fresh-c1",),
        ).fetchone()
    finally:
        conn.close()
    assert {"enrichment_model", "enrichment_backend"}.issubset(columns)
    assert row == ("fresh summary", "gemini-2.5-flash-lite", "gemini-flex")


def test_drain_once_adds_provenance_columns_on_fresh_schema_before_queued_update(tmp_path):
    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"
    conn = apsw.Connection(str(db_path))
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
        ("fresh-drain-c1", "plain drain queued provenance should persist", "fresh-drain-hash"),
    )
    conn.close()

    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "fresh-drain-c1",
                "content_hash": "fresh-drain-hash",
                "enrichment": {"summary": "plain drain summary"},
                "enrichment_model": "gemini-2.5-flash-lite",
                "enrichment_backend": "gemini-flex",
            }
        ],
        queue_dir=queue_dir,
    )

    assert drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path, embed_fn=None) == 1
    assert not queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
        row = conn.execute(
            "SELECT summary, enrichment_model, enrichment_backend FROM chunks WHERE id = ?",
            ("fresh-drain-c1",),
        ).fetchone()
    finally:
        conn.close()
    assert {"enrichment_model", "enrichment_backend"}.issubset(columns)
    assert row == ("plain drain summary", "gemini-2.5-flash-lite", "gemini-flex")


def test_burn_drain_duplicate_enrichment_event_is_idempotent(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)
    event = {
        "chunk_id": "needs-update",
        "content_hash": "h2",
        "enrichment": {"summary": "idempotent summary"},
        "provenance_class": "direct-session",
        "enrichment_model": "gemini-2.5-flash-lite",
        "enrichment_backend": "gemini-flex",
    }

    first = enqueue_enrichment_updates([event], queue_dir=queue_dir)
    first_result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)
    second = enqueue_enrichment_updates([event], queue_dir=queue_dir)
    second_result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert first_result.applied_events == 1
    assert first_result.skipped_verified_stale == 0
    assert not first.exists()
    assert second_result.applied_events == 0
    assert second_result.skipped_verified_stale == 1
    assert not second.exists()
    conn = apsw.Connection(str(db_path))
    try:
        rows = list(
            conn.execute(
                """
                SELECT summary, enrich_status, provenance_class, enrichment_model, enrichment_backend
                FROM chunks
                WHERE id = 'needs-update'
                """
            )
        )
        count = conn.execute("SELECT COUNT(*) FROM chunks WHERE id = 'needs-update'").fetchone()[0]
    finally:
        conn.close()
    assert count == 1
    assert rows == [("idempotent summary", "success", "direct-session", "gemini-2.5-flash-lite", "gemini-flex")]


def test_burn_drain_applies_same_hash_event_when_provenance_state_missing(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT,
            provenance_class TEXT,
            raw_entities_json TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO chunks (id, content, summary, enriched_at, enrich_status, content_hash, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("already-done", "content 1", "old summary", "2026-05-30T00:00:00Z", "success", "h1", None),
    )
    conn.close()
    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "already-done",
                "content_hash": "h1",
                "enrichment": {"summary": "redundant summary"},
                "entities": [{"name": "controlLayer"}],
                "provenance_class": "direct-session",
            }
        ],
        queue_dir=queue_dir,
    )

    result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.applied_events == 1
    assert result.skipped_verified_stale == 0
    assert not queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        row = conn.execute(
            "SELECT summary, provenance_class, raw_entities_json FROM chunks WHERE id = ?",
            ("already-done",),
        ).fetchone()
        queued_entity = conn.execute("SELECT entity, chunk_id, reason FROM provenance_resolve_queue").fetchone()
    finally:
        conn.close()
    assert row[0] == "redundant summary"
    assert row[1] == "direct-session"
    assert json.loads(row[2]) == [{"name": "controlLayer"}]
    assert queued_entity == ("controlLayer", "already-done", "enrichment")


def test_burn_drain_redundant_enrichment_preserves_provenance_enqueue(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    entities = [{"name": "controlLayer"}]
    conn = apsw.Connection(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT,
            summary TEXT,
            enriched_at TEXT,
            enrich_status TEXT,
            content_hash TEXT,
            provenance_class TEXT,
            raw_entities_json TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO chunks (
            id, content, summary, enriched_at, enrich_status,
            content_hash, provenance_class, raw_entities_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "already-done",
            "content 1",
            "redundant summary",
            "2026-05-30T00:00:00Z",
            "success",
            "h1",
            "direct-session",
            json.dumps(entities),
        ),
    )
    conn.close()
    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "already-done",
                "content_hash": "h1",
                "enrichment": {"summary": "redundant summary"},
                "entities": entities,
                "provenance_class": "direct-session",
            }
        ],
        queue_dir=queue_dir,
    )

    result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.applied_events == 0
    assert result.skipped_verified_stale == 1
    assert not queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        queued_entity = conn.execute("SELECT entity, chunk_id, reason FROM provenance_resolve_queue").fetchone()
    finally:
        conn.close()
    assert queued_entity == ("controlLayer", "already-done", "enrichment")


def test_burn_drain_default_write_batch_is_bounded(tmp_path):
    from brainlayer.drain import burn_drain_once

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)

    conn = apsw.Connection(str(db_path))
    try:
        with conn:
            for idx in range(150):
                conn.execute(
                    "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
                    (f"burst-{idx}", f"content {idx}", f"hash-{idx}"),
                )
    finally:
        conn.close()

    for idx in range(150):
        enqueue_enrichment_updates(
            [
                {
                    "chunk_id": f"burst-{idx}",
                    "content_hash": f"hash-{idx}",
                    "enrichment": {"summary": f"summary {idx}"},
                }
            ],
            queue_dir=queue_dir,
        )

    result = burn_drain_once(db_path=db_path, queue_dir=queue_dir, log_path=log_path)

    assert result.files_deleted <= 100
    assert result.applied_events <= 100
    assert len(list(queue_dir.glob("*.jsonl"))) >= 50


def test_readonly_vector_store_reads_during_burn_drain_writer_burst(tmp_path, monkeypatch):
    from brainlayer import drain
    from brainlayer.vector_store import VectorStore

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setenv("BRAINLAYER_READ_BUSY_TIMEOUT_MS", "250")

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)

    conn = apsw.Connection(str(db_path))
    try:
        with conn:
            for idx in range(25):
                conn.execute(
                    "INSERT INTO chunks (id, content, content_hash) VALUES (?, ?, ?)",
                    (f"burst-{idx}", f"content {idx}", f"hash-{idx}"),
                )
    finally:
        conn.close()

    for idx in range(25):
        enqueue_enrichment_updates(
            [
                {
                    "chunk_id": f"burst-{idx}",
                    "content_hash": f"hash-{idx}",
                    "enrichment": {"summary": f"summary {idx}"},
                }
            ],
            queue_dir=queue_dir,
        )

    entered_transaction = threading.Event()
    release_transaction = threading.Event()
    drain_result = []
    drain_errors = []
    real_apply_event = drain._apply_event

    def wait_inside_writer_transaction(conn, event):
        entered_transaction.set()
        release_transaction.wait(timeout=2)
        return real_apply_event(conn, event)

    monkeypatch.setattr(drain, "_apply_event", wait_inside_writer_transaction)

    def run_drain():
        try:
            drain_result.append(
                drain.burn_drain_once(
                    db_path=db_path,
                    queue_dir=queue_dir,
                    log_path=log_path,
                    max_events_per_transaction=25,
                )
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            drain_errors.append(exc)

    thread = threading.Thread(target=run_drain)
    thread.start()
    try:
        assert entered_transaction.wait(timeout=2), "drain did not enter its write transaction"

        started_at = time.monotonic()
        store = VectorStore(db_path, readonly=True)
        try:
            assert store.count() == 27
        finally:
            store.close()
        elapsed = time.monotonic() - started_at

        assert elapsed < 0.5
    finally:
        release_transaction.set()
        thread.join(timeout=3)

    assert not thread.is_alive()
    if drain_errors:
        raise drain_errors[0]
    assert drain_result[0].applied_events == 25


def test_burn_drain_preserves_queue_file_when_batch_rolls_back(tmp_path, monkeypatch):
    from brainlayer import drain

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)
    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "needs-update",
                "content_hash": "h2",
                "enrichment": {"summary": "must not commit"},
            }
        ],
        queue_dir=queue_dir,
    )

    def fail_apply(*_args, **_kwargs):
        raise RuntimeError("synthetic batch failure")

    monkeypatch.setattr(drain, "_apply_event", fail_apply)

    result = drain.burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.failed_files == 1
    assert result.files_deleted == 0
    assert queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        summary = conn.execute("SELECT summary FROM chunks WHERE id = 'needs-update'").fetchone()[0]
    finally:
        conn.close()
    assert summary is None


def test_burn_drain_deletes_queue_after_post_commit_fallback_marker_failure(tmp_path, monkeypatch, fallback_repo):
    from brainlayer import drain

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    fallback_path = fallback_repo / "docs.local" / "decisions" / "pending.md"
    fallback_path.parent.mkdir(parents=True)
    fallback_path.write_text("---\nintended_brain_store: true\n---\nPending note.\n")
    queued = enqueue_store(
        content="burn fallback marker commit body",
        memory_type="note",
        project="systems",
        queue_dir=queue_dir,
        fallback_source_path=str(fallback_path),
    )
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

    def fail_marker_update(*_args, **_kwargs):
        raise RuntimeError("marker write failed after commit")

    monkeypatch.setattr(drain, "_mark_fallback_replays", fail_marker_update)

    result = drain.burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.failed_files == 0
    assert result.applied_events == 1
    assert result.files_deleted == 1
    assert not queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE content = ?",
                ("burn fallback marker commit body",),
            ).fetchone()[0]
            == 1
        )
    finally:
        conn.close()
    assert "post-commit fallback replay marker update failed" in log_path.read_text(encoding="utf-8")


def test_drain_once_does_not_mark_fallback_when_queue_file_remains(tmp_path, monkeypatch, fallback_repo):
    from brainlayer import drain
    from brainlayer.fallback_replay import parse_fallback_file

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "drain.log"
    repo = fallback_repo
    fallback_path = repo / "docs.local" / "decisions" / "pending.md"
    fallback_path.parent.mkdir(parents=True)
    fallback_path.write_text(
        "---\nintended_brain_store: true\ntimestamp: 2026-06-27T10:00:00Z\nchunk_id:\n---\nplain drain fallback body\n",
        encoding="utf-8",
    )
    queued = enqueue_store(
        content="plain drain fallback body",
        memory_type="note",
        project="systems",
        queue_dir=queue_dir,
        fallback_source_path=str(fallback_path),
        origin_repo_path=str(repo),
    )
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")

    def leave_queue_file(path, log_path):
        assert path == queued
        log_path.write_text("synthetic unlink failure\n", encoding="utf-8")

    monkeypatch.setattr(drain, "_unlink_processed_file", leave_queue_file)

    drained = drain.drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert drained == 1
    assert queued.exists()
    updated = parse_fallback_file(fallback_path)
    assert updated.frontmatter["chunk_id"] is None
    assert updated.frontmatter.get("queued_chunk_id") is None


def test_fallback_replay_marker_anchors_relative_paths_to_origin_repo(tmp_path):
    from brainlayer.drain import _fallback_replay_marker

    repo = tmp_path / "repo"
    relative = "docs.local/decisions/pending.md"

    marker = _fallback_replay_marker(
        {
            "metadata": {
                "fallback_source_path": relative,
                "origin_repo_path": str(repo),
            },
            "project": "systems",
        },
        "manual-stored",
    )

    assert marker is not None
    assert marker.path == repo / relative
    assert marker.origin_repo_path == repo


def test_burn_drain_marks_fallbacks_for_queue_files_deleted_before_cleanup_failure(
    tmp_path, monkeypatch, fallback_repo
):
    from pathlib import Path

    from brainlayer import drain

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    first_fallback = fallback_repo / "docs.local" / "decisions" / "first.md"
    second_fallback = fallback_repo / "docs.local" / "decisions" / "second.md"
    first_fallback.parent.mkdir(parents=True)
    for path in (first_fallback, second_fallback):
        path.write_text("---\nintended_brain_store: true\n---\nPending note.\n")
    first = enqueue_store(
        content="first committed fallback body",
        memory_type="note",
        project="systems",
        source="aaa-fallback",
        queue_dir=queue_dir,
        fallback_source_path=str(first_fallback),
    )
    second = enqueue_store(
        content="second committed fallback body",
        memory_type="note",
        project="systems",
        source="zzz-fallback",
        queue_dir=queue_dir,
        fallback_source_path=str(second_fallback),
    )
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    marked_paths: list[Path] = []

    def record_markers(markers, _log_path, *, git_cache):
        marked_paths.extend(marker.path for marker in markers)

    real_unlink = Path.unlink

    def fail_second_unlink(self, *args, **kwargs):
        if self == second:
            raise OSError("synthetic second unlink failure")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(drain, "_mark_fallback_replays", record_markers)
    monkeypatch.setattr(Path, "unlink", fail_second_unlink)

    result = drain.burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.failed_files == 0
    assert result.applied_events == 2
    assert result.files_deleted == 1
    assert not first.exists()
    assert second.exists()
    assert marked_paths == [first_fallback]


def test_burn_drain_rolls_back_provenance_enqueue_with_batch(tmp_path, monkeypatch):
    from brainlayer import drain

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)
    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "needs-update",
                "content_hash": "h2",
                "enrichment": {"summary": "must roll back"},
                "entities": [{"name": "controlLayer"}],
            }
        ],
        queue_dir=queue_dir,
    )

    real_apply_event = drain._apply_event

    def fail_after_events(conn, event):
        real_apply_event(conn, event)
        raise RuntimeError("synthetic post-event batch failure")

    monkeypatch.setattr(drain, "_apply_event", fail_after_events)

    result = drain.burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.failed_files == 1
    assert result.files_deleted == 0
    assert queued.exists()
    conn = apsw.Connection(str(db_path))
    try:
        summary = conn.execute("SELECT summary FROM chunks WHERE id = 'needs-update'").fetchone()[0]
        has_queue_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'provenance_resolve_queue'"
        ).fetchone()
        queue_count = (
            conn.execute("SELECT COUNT(*) FROM provenance_resolve_queue").fetchone()[0] if has_queue_table else 0
        )
    finally:
        conn.close()
    assert summary is None
    assert queue_count == 0


def test_burn_drain_enqueues_provenance_without_helper_commit(tmp_path, monkeypatch):
    from brainlayer import drain

    db_path = tmp_path / "brainlayer.db"
    queue_dir = tmp_path / "queue"
    log_path = tmp_path / "burn.log"
    _create_burn_drain_db(db_path)
    queued = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "needs-update",
                "content_hash": "h2",
                "enrichment": {"summary": "committed by drain only"},
                "entities": [{"name": "controlLayer"}],
            }
        ],
        queue_dir=queue_dir,
    )
    calls = []

    def record_enqueue(*_args, **kwargs):
        calls.append(kwargs)
        return 1

    monkeypatch.setattr(drain, "enqueue_provenance_resolution_for_entities", record_enqueue)

    result = drain.burn_drain_once(db_path=db_path, queue_dir=queue_dir, batch_size=10, log_path=log_path)

    assert result.applied_events == 1
    assert not queued.exists()
    assert calls == [{"chunk_id": "needs-update", "commit": False}]


class TestBrainUpdateRetryOnLock:
    """brain_update should retry on BusyError before failing."""

    @pytest.mark.asyncio
    async def test_update_retries_before_failing(self):
        """brain_update retries up to 3 times with backoff on BusyError."""
        from brainlayer.mcp.store_handler import _brain_update

        call_count = 0

        def archive_side_effect(chunk_id):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise apsw.BusyError("database is locked")
            return True

        mock_store = MagicMock()
        mock_store.archive_chunk = archive_side_effect

        with (
            patch("brainlayer.mcp.store_handler._get_vector_store", return_value=mock_store),
            patch("brainlayer.mcp.store_handler._retry_delay", 0.001),  # fast tests
        ):
            result = await _brain_update(action="archive", chunk_id="test-chunk-123")

        # Should succeed after retries (2 BusyError + 1 success)
        assert call_count == 3
        # Result should be a list of TextContent (success), not a CallToolResult error
        assert isinstance(result, list)
        assert len(result) > 0
        text = result[0].text
        assert "archived" in text

    @pytest.mark.asyncio
    async def test_update_fails_after_max_retries(self):
        """brain_update returns error after exhausting retries."""
        from brainlayer.mcp.store_handler import _brain_update

        mock_store = MagicMock()
        mock_store.archive_chunk = MagicMock(side_effect=apsw.BusyError("locked"))

        with (
            patch("brainlayer.mcp.store_handler._get_vector_store", return_value=mock_store),
            patch("brainlayer.mcp.store_handler._retry_delay", 0.001),
        ):
            result = await _brain_update(action="archive", chunk_id="test-chunk-123")

        # Should be an error result after retries exhausted
        from mcp.types import CallToolResult

        assert isinstance(result, CallToolResult)
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_update_zero_retry_budget_returns_structured_error(self, monkeypatch):
        """A patched zero-attempt budget must not fall through with None."""
        from brainlayer.mcp import store_handler

        monkeypatch.setattr(store_handler, "_RETRY_MAX_ATTEMPTS", 0)

        result = await store_handler._brain_update(action="archive", chunk_id="test-chunk-123")

        assert result is not None
        assert result.is_error is True
        assert "failed after 0 retries" in result.content[0].text


class TestBrainSearchRetryOnLock:
    """brain_search (reads) should retry on BusyError in WAL mode."""

    @pytest.mark.asyncio
    async def test_search_retries_on_busy(self):
        """Search retries when DB is temporarily locked."""
        from brainlayer.mcp.search_handler import _search

        call_count = 0
        original_search_results = {
            "ids": [["c1"]],
            "documents": [["test doc"]],
            "metadatas": [[{"project": "test", "content_type": "note", "source_file": "s.jsonl"}]],
            "distances": [[0.1]],
        }

        def hybrid_search_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise apsw.BusyError("database is locked")
            return original_search_results

        mock_store = MagicMock()
        mock_store.count.return_value = 100
        mock_store.hybrid_search = hybrid_search_side_effect
        mock_store.enrich_results_with_session_context = lambda r: r

        mock_model = MagicMock()
        mock_model.embed_query.return_value = [0.1] * 1024

        with (
            patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
            patch("brainlayer.mcp.search_handler._get_embedding_model", return_value=mock_model),
            patch("brainlayer.mcp.search_handler._normalize_project_name", return_value=None),
            patch("brainlayer.mcp.search_handler._retry_delay", 0.001),
        ):
            result = await _search(query="test query")

        assert call_count == 3  # 2 failures + 1 success
        # Should return results, not error
        texts, structured = result
        assert structured["total"] > 0
