"""Tests for the watcher → BrainLayer bridge (end-to-end).

Covers:
- Pre-classify filters (entry type whitelist, min length, system-reminder)
- Post-chunk filters (system-reminder stripping, pure deletion diffs)
- JSONL entry → classify → chunk → DB insert
- Dedup via content hash
- Project name extraction
- FTS5 searchability of inserted chunks
- Rewind detection (file shrink = checkpoint restore)
"""

import json
import sqlite3
import time

import apsw
import pytest

from brainlayer.dedupe import normalized_exact_hash
from brainlayer.vector_store import VectorStore
from brainlayer.watcher import JSONLTailer, JSONLWatcher, default_watch_roots
from brainlayer.watcher_bridge import (
    _extract_claude_conversation_id,
    _extract_project_from_source,
    _extract_raw_text,
    _normalize_project_name,
    _strip_system_reminders,
    create_flush_callback,
    should_skip_chunk_content,
    should_skip_entry,
)


def _make_jsonl_entry(role="assistant", text="Test response", entry_type=None, **extra):
    """Create a JSONL entry matching Claude Code's format."""
    entry = {
        "type": entry_type or role,
        "message": {
            "role": role,
            "content": [{"type": "text", "text": text}],
        },
        "timestamp": "2026-03-26T12:00:00Z",
    }
    entry.update(extra)
    return entry


_LONG_TEXT = "This is a substantive test response with more than enough content to reliably pass the classification and chunking pipeline thresholds"


# ── Pre-Classify Filters ─────────────────────────────────────────────────────


class TestPreClassifyFilters:
    def test_skip_progress_type(self):
        assert should_skip_entry({"type": "progress"}) is not None

    def test_skip_file_history_snapshot(self):
        assert should_skip_entry({"type": "file-history-snapshot"}) is not None

    def test_skip_system_type(self):
        assert should_skip_entry({"type": "system"}) is not None

    def test_skip_pr_link(self):
        assert should_skip_entry({"type": "pr-link"}) is not None

    def test_keep_user_type(self):
        entry = _make_jsonl_entry(role="user", text="What is the architecture of this project?", entry_type="user")
        assert should_skip_entry(entry) is None

    def test_keep_assistant_type(self):
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        assert should_skip_entry(entry) is None

    def test_skip_short_content(self):
        entry = _make_jsonl_entry(text="ok", entry_type="assistant")
        assert should_skip_entry(entry) == "too_short"

    def test_skip_system_reminder_only(self):
        entry = _make_jsonl_entry(
            text="<system-reminder>Hook output that's already in BrainLayer</system-reminder>",
            entry_type="assistant",
        )
        assert should_skip_entry(entry) == "system_reminder_only"

    def test_keep_content_with_system_reminder_plus_real_text(self):
        entry = _make_jsonl_entry(
            text="<system-reminder>hook output</system-reminder>\nHere is my actual substantive response about the architecture",
            entry_type="assistant",
        )
        assert should_skip_entry(entry) is None

    def test_skip_unknown_type(self):
        assert should_skip_entry({"type": "unknown-new-type"}) is not None

    def test_extract_raw_text_accepts_bare_string_messages_for_user_and_assistant(self):
        long_text = "Bare string messages should not crash the watcher bridge extraction path."

        assert _extract_raw_text({"type": "user", "message": long_text}) == long_text
        assert _extract_raw_text({"type": "assistant", "message": long_text}) == long_text
        assert _extract_raw_text({"type": "user", "message": {"content": long_text}}) == long_text
        assert (
            _extract_raw_text({"type": "assistant", "message": {"content": [{"type": "text", "text": long_text}]}})
            == long_text
        )


# ── Post-Chunk Filters ───────────────────────────────────────────────────────


class TestPostChunkFilters:
    def test_strip_system_reminders(self):
        text = "Real content <system-reminder>noise</system-reminder> more real"
        cleaned = _strip_system_reminders(text)
        assert "system-reminder" not in cleaned
        assert "Real content" in cleaned

    def test_skip_system_reminder_residue(self):
        assert should_skip_chunk_content("<system-reminder>all noise</system-reminder>") is not None

    def test_keep_real_content(self):
        assert (
            should_skip_chunk_content("This is a substantial piece of real content about architecture decisions")
            is None
        )


# ── Project Name Extraction ──────────────────────────────────────────────────


class TestProjectExtraction:
    def test_normalize_encoded_path(self):
        assert _normalize_project_name("-Users-etanheyman-Gits-brainlayer") == "brainlayer"

    def test_simple_name(self):
        assert _normalize_project_name("my-project") == "my-project"

    def test_extract_from_source_file(self):
        path = "/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer/abc123.jsonl"
        assert _extract_project_from_source(path) == "brainlayer"

    def test_extract_from_nested_subagent_source_file(self):
        path = (
            "/Users/etanheyman/.claude/projects/"
            "-Users-etanheyman-Gits-brainlayer-grill/"
            "6ff50d4a-1c98-41f4-aa55-541080c1076f/subagents/agent-acompact-123.jsonl"
        )
        assert _extract_project_from_source(path) == "brainlayer-grill"

    def test_extract_from_brainlayer_grill_top_level_file(self):
        path = "/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer-grill/abc123.jsonl"
        assert _extract_project_from_source(path) == "brainlayer-grill"

    def test_claude_projects_path_wins_over_session_cwd(self):
        path = "/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer-grill/abc123.jsonl"
        entry = {"cwd": "/Users/etanheyman/Gits/grill"}

        assert _extract_project_from_source(path, entry) == "brainlayer-grill"

    def test_extracts_codex_date_partitioned_path_from_session_cwd(self):
        path = "/Users/etanheyman/.codex/sessions/2026/07/30/rollout-abc.jsonl"
        entry = {"payload": {"cwd": "/Users/etanheyman/Gits/brainlayer"}}

        assert _extract_project_from_source(path, entry) == "brainlayer"

    def test_extracts_cursor_path_from_session_cwd(self):
        path = "/Users/etanheyman/.cursor/sessions/2026/07/30/agent.jsonl"
        entry = {"cwd": "/Users/etanheyman/Gits/cursor-project"}

        assert _extract_project_from_source(path, entry) == "cursor-project"

    def test_extracts_gemini_path_from_session_cwd(self):
        path = "/Users/etanheyman/.gemini/sessions/2026/07/30/session.jsonl"
        entry = {"payload": {"workspace": "/Users/etanheyman/Gits/gemini-project"}}

        assert _extract_project_from_source(path, entry) == "gemini-project"

    def test_returns_none_for_root_workspace(self):
        path = "/Users/etanheyman/.codex/sessions/2026/07/30/rollout-abc.jsonl"
        entry = {"payload": {"cwd": "/"}}

        assert _extract_project_from_source(path, entry) is None

    def test_returns_none_for_path_without_workspace_signal(self):
        path = "/Users/etanheyman/.codex/sessions/2026/07/30/rollout-abc.jsonl"

        assert _extract_project_from_source(path) is None

    def test_extract_claude_conversation_id_from_top_level_jsonl(self):
        path = (
            "/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer/"
            "3679128a-f371-445f-82ba-b3946e2f20b6.jsonl"
        )
        assert _extract_claude_conversation_id(path) == "3679128a-f371-445f-82ba-b3946e2f20b6"

    def test_extract_claude_conversation_id_from_nested_subagent_jsonl(self):
        path = (
            "/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer/"
            "3679128a-f371-445f-82ba-b3946e2f20b6/subagents/agent-acompact-123.jsonl"
        )
        assert _extract_claude_conversation_id(path) == "3679128a-f371-445f-82ba-b3946e2f20b6"


# ── Flush Callback ───────────────────────────────────────────────────────────


class TestFlushCallback:
    def test_project_refresh_at_hour_boundary(self, tmp_path, monkeypatch):
        from brainlayer import note_project, watcher_bridge

        queue = tmp_path / "queue"
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
        db = tmp_path / "test.db"
        VectorStore(db).close()
        source = tmp_path / "projects" / "-home-guest-Gits-river-shop" / "sample.jsonl"
        source.parent.mkdir(parents=True)
        source.touch()
        seconds = 3598
        monkeypatch.setattr(note_project, "monotonic", lambda: seconds)
        monkeypatch.setattr(watcher_bridge, "encoded_project", lambda folder: name)
        flush = create_flush_callback(db, arbitrated=True)
        for seconds, name in [(3598, "river-shop"), (3599, "river.shop"), (3600, "river.shop")]:
            entry = _make_jsonl_entry(text=f"{_LONG_TEXT} at {seconds}", _source_file=str(source))
            flush([entry])
        projects = [json.loads(p.read_text())["project"] for p in queue.glob("watcher-*.jsonl")]
        assert sorted(projects) == ["river-shop", "river-shop", "river.shop"]

    def test_codex_session_metadata_derives_project_for_normalized_entries(self, tmp_path, monkeypatch):
        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
        source_file = tmp_path / ".codex" / "sessions" / "2026" / "07" / "31" / "rollout.jsonl"
        source_file.parent.mkdir(parents=True)
        source_file.write_text(
            json.dumps(
                {
                    "type": "session_meta",
                    "timestamp": "2026-07-31T12:26:57.941Z",
                    "payload": {"cwd": "/Users/etanheyman/Gits/t3code"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        entry["_source_file"] = str(source_file)

        create_flush_callback(db_path, arbitrated=True)([entry])

        queued = json.loads(next(queue_dir.glob("watcher-*.jsonl")).read_text(encoding="utf-8"))
        assert queued["project"] == "t3code"

    def test_retries_source_file_after_metadata_is_appended(self, tmp_path, monkeypatch):
        import brainlayer.watcher_bridge as bridge

        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
        source_file = tmp_path / ".codex" / "sessions" / "2026" / "07" / "31" / "rollout.jsonl"
        source_file.parent.mkdir(parents=True)
        source_file.write_text("", encoding="utf-8")
        flush = create_flush_callback(db_path, arbitrated=True)
        original_extract = bridge._session_projects
        extraction_calls = 0

        def count_extractions(path):
            nonlocal extraction_calls
            extraction_calls += 1
            return original_extract(path)

        monkeypatch.setattr(bridge, "_session_projects", count_extractions)

        first = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        first["_source_file"] = str(source_file)
        flush([first])

        unchanged = _make_jsonl_entry(text=_LONG_TEXT + " before metadata", entry_type="assistant")
        unchanged["_source_file"] = str(source_file)
        flush([unchanged])
        assert extraction_calls == 1

        with source_file.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "type": "session_meta",
                        "timestamp": "2026-07-31T12:26:57.941Z",
                        "payload": {"cwd": "/Users/etanheyman/Gits/t3code"},
                    }
                )
                + "\n"
            )
        second = _make_jsonl_entry(text=_LONG_TEXT + " after metadata", entry_type="assistant")
        second["_source_file"] = str(source_file)
        flush([second])
        assert extraction_calls == 2

        queued = [json.loads(path.read_text(encoding="utf-8")) for path in queue_dir.glob("watcher-*.jsonl")]
        assert {item["project"] for item in queued} == {None, "t3code"}

    def test_rederives_project_when_source_file_is_replaced(self, tmp_path, monkeypatch):
        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
        source_file = tmp_path / ".codex" / "sessions" / "2026" / "07" / "31" / "rollout.jsonl"
        source_file.parent.mkdir(parents=True)
        source_file.write_text(
            json.dumps({"type": "session_meta", "payload": {"cwd": "/Users/etanheyman/Gits/t3code"}}) + "\n",
            encoding="utf-8",
        )
        flush = create_flush_callback(db_path, arbitrated=True)

        first = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        first["_source_file"] = str(source_file)
        flush([first])

        replacement = tmp_path / "replacement.jsonl"
        replacement.write_text(
            json.dumps({"type": "session_meta", "payload": {"cwd": "/Users/etanheyman/Gits/brainlayer"}}) + "\n",
            encoding="utf-8",
        )
        replacement.replace(source_file)
        second = _make_jsonl_entry(text=_LONG_TEXT + " after replacement", entry_type="assistant")
        second["_source_file"] = str(source_file)
        flush([second])

        queued = [json.loads(path.read_text(encoding="utf-8")) for path in queue_dir.glob("watcher-*.jsonl")]
        assert {item["project"] for item in queued} == {"t3code", "brainlayer"}

    def test_flush_scrubs_secrets_before_hash_and_persistence(self, tmp_path, monkeypatch):
        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))

        secret = "sk-ant-api03-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        raw_text = f"{_LONG_TEXT}. Provider token: {secret}"
        scrubbed_text = raw_text.replace(secret, "[REDACTED:anthropic]")
        source_file = tmp_path / "projects" / "-Users-test-Gits-myproject" / "session.jsonl"
        flush = create_flush_callback(db_path, arbitrated=True)
        entry = _make_jsonl_entry(text=raw_text, entry_type="assistant")
        entry["_source_file"] = str(source_file)

        inserted = flush([entry])

        queued_files = list(queue_dir.glob("watcher-*.jsonl"))
        queued = json.loads(queued_files[0].read_text(encoding="utf-8"))
        expected_hash = normalized_exact_hash(scrubbed_text)[:16]
        raw_hash = normalized_exact_hash(raw_text)[:16]
        assert inserted == 1
        assert queued["content"] == scrubbed_text
        assert secret not in queued["content"]
        assert queued["chunk_id"].startswith("rt2-")
        assert queued["chunk_id"].endswith(f"-{expected_hash}")
        assert not queued["chunk_id"].endswith(f"-{raw_hash}")

    def test_arbitrated_flush_enqueues_watcher_chunks_without_db_write(self, tmp_path, monkeypatch):
        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))

        flush = create_flush_callback(db_path, arbitrated=True)
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        entry["_source_file"] = str(tmp_path / "projects" / "-Users-test-Gits-myproject" / "session.jsonl")
        entry["_line_end_offset"] = 123

        inserted = flush([entry])

        queued_files = list(queue_dir.glob("watcher-*.jsonl"))
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()
        assert inserted == 1
        assert len(queued_files) == 1
        assert json.loads(queued_files[0].read_text(encoding="utf-8"))["source_end_offset"] == 123
        assert rows == (0,)

    def test_direct_write_busy_spills_to_queue_instead_of_silently_dropping(self, tmp_path, monkeypatch):
        import brainlayer.watcher_bridge as bridge

        db_path = tmp_path / "test.db"
        queue_dir = tmp_path / "queue"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue_dir))
        monkeypatch.setenv("BRAINLAYER_WATCHER_WRITE_DEADLINE_S", "0")
        monkeypatch.setattr(bridge, "find_duplicate", lambda *_args, **_kwargs: (_ for _ in ()).throw(apsw.BusyError()))

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        entry["_source_file"] = str(tmp_path / "projects" / "test-project" / "session.jsonl")
        entry["_line_end_offset"] = 123

        result = flush([entry])

        assert result[str(entry["_source_file"])] == 123
        assert len(list(queue_dir.glob("watcher-*.jsonl"))) == 1
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()
        assert rows == (0,)

    def test_classification_poison_entry_confirms_its_offset_and_does_not_block_later_entries(
        self, tmp_path, monkeypatch
    ):
        import brainlayer.watcher_bridge as bridge

        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()
        original_classify = bridge.classify_content

        def classify_or_poison(entry):
            if entry.get("poison"):
                raise ValueError("deterministic bad entry")
            return original_classify(entry)

        monkeypatch.setattr(bridge, "classify_content", classify_or_poison)
        flush = create_flush_callback(db_path, arbitrated=False)
        source_file = str(tmp_path / "projects" / "test-project" / "session.jsonl")
        poison = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant", poison=True)
        poison["_source_file"] = source_file
        poison["_line_end_offset"] = 10
        healthy = _make_jsonl_entry(text=_LONG_TEXT + " healthy", entry_type="assistant")
        healthy["_source_file"] = source_file
        healthy["_line_end_offset"] = 30

        result = flush([poison, healthy])

        assert result[source_file] == 30
        assert result.skipped == 0
        assert result.fallbacks == 1
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()
        assert rows[0] >= 1

    def test_inserts_valid_entry(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        entry["_source_file"] = str(tmp_path / "projects" / "-Users-test-Gits-myproject" / "session.jsonl")

        flush([entry])

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT id, content, source FROM chunks WHERE source = 'realtime_watcher'").fetchall()
        conn.close()
        assert len(rows) >= 1

    def test_direct_write_persists_offset_bounds_for_rewind_archival(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
        entry["_source_file"] = str(tmp_path / "projects" / "test-project" / "session.jsonl")
        entry["_line_end_offset"] = 123

        before = time.time()
        flush([entry])
        after = time.time()

        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT source_end_offset, source_last_queued_at FROM chunks WHERE source = 'realtime_watcher'"
        ).fetchone()
        conn.close()

        assert row is not None
        assert row[0] == 123
        assert before <= row[1] <= after

    def test_inserts_claude_conversation_id_metadata(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        conversation_id = "3679128a-f371-445f-82ba-b3946e2f20b6"
        entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant", sessionId="brainlayer-session-9")
        entry["_source_file"] = str(tmp_path / "projects" / "-Users-test-Gits-myproject" / f"{conversation_id}.jsonl")

        flush([entry])

        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT metadata FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()

        assert row is not None
        metadata = json.loads(row[0])
        assert metadata["session_id"] == "brainlayer-session-9"
        assert metadata["claude_conversation_id"] == conversation_id

    def test_insert_sets_ingested_at(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(
            text=(
                "Watcher ingested_at regression coverage should store a fresh unix timestamp "
                "for a substantive assistant response with enough detail to pass the classifier "
                "and persist through the realtime watcher insert path."
            ),
            entry_type="assistant",
        )
        entry["_source_file"] = str(tmp_path / "projects" / "test-project" / "session.jsonl")

        before = int(time.time())
        flush([entry])
        after = int(time.time())

        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT ingested_at FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()

        assert row is not None
        assert row[0] is not None
        assert before - 5 <= row[0] <= after + 5

    def test_skips_noise_entries(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(text="ok", entry_type="assistant")
        entry["_source_file"] = "/tmp/test.jsonl"

        flush([entry])

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()
        assert rows[0] == 0

    def test_skips_progress_type(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        flush([{"type": "progress", "_source_file": "/tmp/test.jsonl", "data": {}}])

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        conn.close()
        assert rows[0] == 0

    def test_dedup_same_content(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(
            text="This exact same content should only appear once in the database even when flushed twice",
            entry_type="assistant",
        )
        entry["_source_file"] = "/tmp/projects/test-project/session.jsonl"

        flush([entry])
        flush([entry])

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT COUNT(*), MAX(seen_count) FROM chunks WHERE source = 'realtime_watcher'").fetchone()
        audit_count = conn.execute("SELECT COUNT(*) FROM dedupe_audit WHERE mechanism = 'sha256_same_id'").fetchone()[0]
        conn.close()
        assert rows[0] == 1
        assert rows[1] == 2
        assert audit_count == 1

    def test_dedup_merges_same_content_across_source_files(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        content = "This exact same content should merge even when it appears in a different session file"
        first = _make_jsonl_entry(text=content, entry_type="assistant", timestamp="2026-05-16T09:00:00Z")
        second = _make_jsonl_entry(text=content, entry_type="assistant", timestamp="2026-05-16T10:00:00Z")
        first["_source_file"] = "/tmp/projects/test-project/alpha-session.jsonl"
        second["_source_file"] = "/tmp/projects/test-project/beta-session.jsonl"

        flush([first, second])

        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT id, seen_count, last_seen_at FROM chunks WHERE source = 'realtime_watcher'"
        ).fetchone()
        aliases = conn.execute("SELECT old_chunk_id, canonical_chunk_id FROM chunk_id_alias").fetchall()
        audit_count = conn.execute("SELECT COUNT(*) FROM dedupe_audit").fetchone()[0]
        conn.close()

        assert row[1] == 2
        assert row[2] == "2026-05-16T10:00:00Z"
        assert len(aliases) == 1
        assert aliases[0][1] == row[0]
        assert audit_count == 1

    def test_direct_dedup_into_non_realtime_canonical_records_liveness(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        content = "Direct watcher dedupe liveness should count durable merges into manual canonical chunks"
        first = _make_jsonl_entry(text=content, entry_type="assistant", timestamp="2026-05-16T09:00:00Z")
        second = _make_jsonl_entry(text=content, entry_type="assistant", timestamp="2026-05-16T10:00:00Z")
        first["_source_file"] = "/tmp/projects/test-project/alpha-session.jsonl"
        second["_source_file"] = "/tmp/projects/test-project/beta-session.jsonl"

        flush([first])
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("UPDATE chunks SET source = 'manual' WHERE source = 'realtime_watcher'")
            conn.commit()

        flush([second])

        conn = sqlite3.connect(str(db_path))
        source, seen_count = conn.execute("SELECT source, seen_count FROM chunks").fetchone()
        realtime_rows = conn.execute("SELECT COUNT(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone()[0]
        liveness_count = conn.execute("SELECT COUNT(*) FROM watcher_liveness_events").fetchone()[0]
        conn.close()

        assert source == "manual"
        assert seen_count == 2
        assert realtime_rows == 0
        assert liveness_count == 2

    def test_auto_tags_detected_correction_user_message(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        flush = create_flush_callback(db_path, arbitrated=False)
        entry = _make_jsonl_entry(
            role="user",
            text="No, that's wrong. Rina works at Lightricks.",
            entry_type="user",
        )
        entry["_source_file"] = "/tmp/projects/test-project/session.jsonl"

        flush([entry])

        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT tags FROM chunks WHERE source = 'realtime_watcher' AND content_type = 'user_message'"
        ).fetchone()
        tag_rows = conn.execute(
            "SELECT tag FROM chunk_tags WHERE chunk_id IN (SELECT id FROM chunks WHERE source = 'realtime_watcher')"
        ).fetchall()
        conn.close()

        assert row is not None
        tags = json.loads(row[0])
        assert "correction" in tags
        assert "correction:factual" in tags
        assert "auto-detected" in tags
        assert {tag for (tag,) in tag_rows} >= {"correction", "correction:factual", "auto-detected"}


# ── Full Pipeline Integration ────────────────────────────────────────────────


class TestFullPipeline:
    def test_watcher_denylist_blocks_brain_workers_and_allows_ordinary_subagents(self, tmp_path, monkeypatch):
        """Exercise #666: only memory-reading workers stay out of the index."""
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("BRAINLAYER_INGEST_DENYLIST", raising=False)
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        denylisted = {
            "brain-worker": tmp_path
            / ".claude"
            / "projects"
            / "proj"
            / "session-123"
            / "subagents"
            / "agent-brain.jsonl",
        }
        allowed = {
            "codex": tmp_path / ".codex" / "sessions" / "2026" / "07" / "02" / "worker.jsonl",
            "cursor": tmp_path
            / ".cursor"
            / "projects"
            / "repo"
            / "agent-transcripts"
            / "agent-session"
            / "agent-session.jsonl",
            "claude-direct": tmp_path / ".claude" / "projects" / "proj" / "direct-session.jsonl",
            "claude-subagent": tmp_path
            / ".claude"
            / "projects"
            / "proj"
            / "session-123"
            / "subagents"
            / "agent-general.jsonl",
            "workflow-subagent": tmp_path
            / ".claude"
            / "projects"
            / "proj"
            / "session-123"
            / "subagents"
            / "workflows"
            / "wf_123"
            / "agent-workflow.jsonl",
        }
        for provider, path in denylisted.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            attribution = "brain-worker"
            path.write_text(
                json.dumps(
                    _make_jsonl_entry(
                        text=(
                            f"BL10SHOULDNOTINDEX{provider.upper()} source denylist sentinel. "
                            "This assistant response explains durable watcher ingestion and contains enough "
                            "substantial technical detail for classification and chunking."
                        ),
                        entry_type="assistant",
                        attributionAgent=attribution,
                    )
                )
                + "\n"
            )

        for provider, path in allowed.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            extra = (
                {"attributionAgent": "workflow-subagent"}
                if provider == "workflow-subagent"
                else {"attributionAgent": "general-purpose"}
                if provider == "claude-subagent"
                else {}
            )
            sentinel_provider = provider.replace("-", "").upper()
            path.write_text(
                json.dumps(
                    _make_jsonl_entry(
                        text=(
                            f"BL10SHOULDINDEX{sentinel_provider} source allowlist sentinel. "
                            "This assistant response explains durable watcher ingestion and contains enough "
                            "substantial technical detail for classification and chunking."
                        ),
                        entry_type="assistant",
                        **extra,
                    )
                )
                + "\n"
            )

        flush = create_flush_callback(db_path, arbitrated=False)
        watcher = JSONLWatcher(
            watch_roots=default_watch_roots(home=tmp_path),
            registry_path=tmp_path / "offsets.json",
            on_flush=flush,
            batch_size=1,
        )
        watcher.poll_once()
        watcher.indexer.flush()

        conn = sqlite3.connect(str(db_path))
        try:
            for provider, path in denylisted.items():
                assert path.exists()
                assert (
                    conn.execute("SELECT count(*) FROM chunks WHERE source_file = ?", (str(path),)).fetchone()[0] == 0
                )
                assert (
                    conn.execute(
                        "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                        (f'"BL10SHOULDNOTINDEX{provider.upper()}"',),
                    ).fetchone()[0]
                    == 0
                )
            for provider, path in allowed.items():
                sentinel_provider = provider.replace("-", "").upper()
                expected_source_class = (
                    "subagent" if provider in {"claude-subagent", "workflow-subagent"} else "cli-agent"
                )
                assert (
                    conn.execute("SELECT count(*) FROM chunks WHERE source_file = ?", (str(path),)).fetchone()[0] >= 1
                )
                assert (
                    conn.execute(
                        "SELECT count(*) FROM chunks WHERE source_file = ? AND content LIKE ?",
                        (str(path), f"%BL10SHOULDINDEX{sentinel_provider}%"),
                    ).fetchone()[0]
                    >= 1
                ), provider
                assert {
                    row[0]
                    for row in conn.execute(
                        "SELECT source_class FROM chunks WHERE source_file = ?",
                        (str(path),),
                    )
                } == {expected_source_class}
            assert (
                conn.execute(
                    "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                    ('"BL10SHOULDINDEXCODEX"',),
                ).fetchone()[0]
                >= 1
            )
        finally:
            conn.close()

    def test_watcher_to_db(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        project_dir = tmp_path / "projects" / "test-project"
        project_dir.mkdir(parents=True)
        jsonl_file = project_dir / "session1.jsonl"
        entry = _make_jsonl_entry(
            text="Integration test: the watcher should pick this up and insert it into brainlayer database for real-time search",
            entry_type="assistant",
        )
        jsonl_file.write_text(json.dumps(entry) + "\n")

        flush = create_flush_callback(db_path, arbitrated=False)
        watcher = JSONLWatcher(
            watch_dir=tmp_path / "projects",
            registry_path=tmp_path / "offsets.json",
            on_flush=flush,
            batch_size=1,
        )

        watcher.poll_once()
        watcher.indexer.flush()

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT content FROM chunks WHERE source = 'realtime_watcher'").fetchall()
        conn.close()
        assert len(rows) >= 1

    def test_direct_watcher_insert_is_safe_before_source_class_migration(self, tmp_path):
        db_path = tmp_path / "legacy-without-source-class.db"
        store = VectorStore(db_path)
        store.close()
        with sqlite3.connect(db_path) as conn:
            conn.execute("DROP INDEX IF EXISTS idx_chunks_source_class")
            conn.execute("ALTER TABLE chunks DROP COLUMN source_class")

        source_file = tmp_path / "projects" / "test-project" / "session.jsonl"
        entry = _make_jsonl_entry(
            text="LegacySchemaNeedle direct watcher writes must remain safe before the supervised migration.",
            entry_type="assistant",
        )
        entry["_source_file"] = str(source_file)

        result = create_flush_callback(db_path, arbitrated=False)([entry])

        assert result.inserted == 1
        with sqlite3.connect(db_path) as conn:
            assert "source_class" not in {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
            assert conn.execute("SELECT COUNT(*) FROM chunks WHERE content LIKE '%LegacySchemaNeedle%'").fetchone() == (
                1,
            )

    def test_fts5_searchable_after_insert(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        project_dir = tmp_path / "projects" / "test-project"
        project_dir.mkdir(parents=True)
        jsonl_file = project_dir / "session1.jsonl"
        entry = _make_jsonl_entry(
            text="UniqueSearchableToken: the watcher bridge should make this findable via FTS5 search",
            entry_type="assistant",
        )
        jsonl_file.write_text(json.dumps(entry) + "\n")

        flush = create_flush_callback(db_path, arbitrated=False)
        watcher = JSONLWatcher(
            watch_dir=tmp_path / "projects",
            registry_path=tmp_path / "offsets.json",
            on_flush=flush,
            batch_size=1,
        )
        watcher.poll_once()
        watcher.indexer.flush()

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            """SELECT c.content FROM chunks_fts f
               JOIN chunks c ON c.id = f.chunk_id
               WHERE chunks_fts MATCH '"UniqueSearchableToken"'"""
        ).fetchall()
        conn.close()
        assert len(rows) >= 1
        assert "UniqueSearchableToken" in rows[0][0]

    def test_watcher_backfills_existing_nested_subagent_file_with_project(self, tmp_path):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()

        project_dir = tmp_path / "projects" / "-Users-test-Gits-brainlayer-grill"
        subagent_dir = project_dir / "session-123" / "subagents"
        subagent_dir.mkdir(parents=True)
        jsonl_file = subagent_dir / "agent-acompact-123.jsonl"
        entry = _make_jsonl_entry(
            text="Nested subagent transcript should be discovered on startup and stored under brainlayer-grill",
            entry_type="assistant",
            attributionAgent="general-purpose",
        )
        jsonl_file.write_text(json.dumps(entry) + "\n")

        flush = create_flush_callback(db_path, arbitrated=False)
        watcher = JSONLWatcher(
            watch_dir=tmp_path / "projects",
            registry_path=tmp_path / "offsets.json",
            on_flush=flush,
            batch_size=1,
        )

        watcher.poll_once()
        watcher.indexer.flush()

        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT project, source_file FROM chunks WHERE source = 'realtime_watcher'").fetchall()
        conn.close()
        assert rows
        assert rows[0][0] == "brainlayer-grill"
        assert rows[0][1].endswith("subagents/agent-acompact-123.jsonl")


# ── Rewind Detection ────────────────────────────────────────────────────────


class TestRewindDetection:
    def test_tailer_detects_file_shrink(self, tmp_path):
        f = tmp_path / "session.jsonl"
        f.write_text('{"id":"1"}\n{"id":"2"}\n{"id":"3"}\n')

        tailer = JSONLTailer(str(f))
        tailer.read_new_lines()
        old_offset = tailer.offset
        assert old_offset > 0

        # Simulate checkpoint restore — file shrinks
        f.write_text('{"id":"1"}\n')

        assert tailer.check_rewind() is True
        assert tailer.rewound is True
        assert tailer.rewind_old_offset == old_offset
        assert tailer.offset == 0

    def test_tailer_no_rewind_on_append(self, tmp_path):
        f = tmp_path / "session.jsonl"
        f.write_text('{"id":"1"}\n')

        tailer = JSONLTailer(str(f))
        tailer.read_new_lines()

        with open(f, "a") as fh:
            fh.write('{"id":"2"}\n')

        assert tailer.check_rewind() is False
        assert tailer.rewound is False

    def test_watcher_calls_rewind_callback(self, tmp_path):
        project_dir = tmp_path / "projects" / "test-project"
        project_dir.mkdir(parents=True)
        f = project_dir / "abc12345.jsonl"
        f.write_text('{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"first"}]}}\n')

        rewind_calls = []

        def on_rewind(filepath, session_id, old_offset, new_offset):
            rewind_calls.append((session_id, old_offset, new_offset))

        watcher = JSONLWatcher(
            watch_dir=tmp_path / "projects",
            registry_path=tmp_path / "offsets.json",
            on_flush=lambda x: None,
            on_rewind=on_rewind,
            batch_size=1,
        )

        watcher.poll_once()

        # Simulate rewind
        f.write_text('{"type":"user"}\n')
        watcher.poll_once()

        assert len(rewind_calls) == 1
        assert rewind_calls[0][0] == "abc12345"


def test_watcher_stage_timings_use_fake_clock(tmp_path, monkeypatch):
    import brainlayer.watcher_bridge as bridge
    import brainlayer.writer_telemetry as telemetry

    log_path = tmp_path / "writer-telemetry.jsonl"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    clock = [0.0]
    monkeypatch.setattr(telemetry, "_MONOTONIC", lambda: clock[0])
    classify, chunk, publish = bridge.classify_content, bridge.chunk_content, bridge.enqueue_watcher_chunks

    def timed(fn, seconds):
        def run(*args, **kwargs):
            clock[0] += seconds
            return fn(*args, **kwargs)

        return run

    monkeypatch.setattr(bridge, "classify_content", timed(classify, 0.02))
    monkeypatch.setattr(bridge, "chunk_content", timed(chunk, 0.03))
    monkeypatch.setattr(bridge, "enqueue_watcher_chunks", timed(publish, 0.04))
    monkeypatch.setattr(bridge, "resolve_t3_sources", timed(lambda _path: [], 0.01))
    monkeypatch.setattr(bridge, "scrub_secrets", timed(bridge.scrub_secrets, 0.05))
    entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
    entry["_source_file"] = str(tmp_path / "session.jsonl")
    assert create_flush_callback(tmp_path / "unused.db", arbitrated=True)([entry]) == 1
    result = [
        json.loads(line) for line in log_path.read_text().splitlines() if json.loads(line).get("producer") == "watcher"
    ][-1]
    assert result["classify_ms"] == pytest.approx(20)
    assert result["chunk_ms"] == pytest.approx(30)
    assert result["publish_ms"] == pytest.approx(40)
    assert result["provenance_ms"] == pytest.approx(10)
    assert result["scrub_ms"] == pytest.approx(50)
    assert result["encode_ms"] == 0
    assert result.get("committed_at") is None  # publishing work is not a DB commit


class TestRealtimeChunkIdSourceIsolation:
    """cse-style stems share an 8-char prefix; the key must not merge projects."""

    @staticmethod
    def _flush_rows(tmp_path, monkeypatch, sources, *, repeat=1):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
        flush = create_flush_callback(db_path, arbitrated=False)
        for _ in range(repeat):
            for source in sources:
                entry = _make_jsonl_entry(text=_LONG_TEXT, entry_type="assistant")
                entry["_source_file"] = str(tmp_path / "projects" / source)
                flush([entry])
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            "SELECT id, project FROM chunks WHERE source = 'realtime_watcher' ORDER BY project, id"
        ).fetchall()
        conn.close()
        return rows

    def test_identical_text_in_cse_files_of_two_projects_stays_two_rows(self, tmp_path, monkeypatch):
        rows = self._flush_rows(
            tmp_path,
            monkeypatch,
            ["alpha/cse-20261105-aaaa.jsonl", "beta/cse-20261105-bbbb.jsonl"],
            repeat=2,
        )
        assert [project for _, project in rows] == ["alpha", "beta"]
        assert all(chunk_id.startswith("rt2-") for chunk_id, _ in rows)

    def test_same_project_identical_text_still_dedupes(self, tmp_path, monkeypatch):
        rows = self._flush_rows(
            tmp_path,
            monkeypatch,
            ["alpha/cse-20261105-aaaa.jsonl", "alpha/cse-20261105-cccc.jsonl"],
            repeat=2,
        )
        assert [project for _, project in rows] == ["alpha"]

    def test_native_uuid_session_keeps_legacy_chunk_id(self, tmp_path, monkeypatch):
        rows = self._flush_rows(tmp_path, monkeypatch, ["alpha/0a1b2c3d-1111-2222-3333-444455556666.jsonl"], repeat=2)
        expected = f"rt-0a1b2c3d-{normalized_exact_hash(_LONG_TEXT)[:16]}"
        assert rows == [(expected, "alpha")]


_THINKING = (
    "ThinkingPolicyNeedle: the offset was never the cause, so the fix belongs in the classifier and not the tailer."
)


def _thinking_entry(*blocks):
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": list(blocks)},
        "timestamp": "2026-11-17T12:00:00Z",
    }


class TestThinkingPolicy:
    """Etan, 17 Nov (choice A): thinking is stored, hidden from default search, opt-in only."""

    @staticmethod
    def _session(tmp_path):
        return str(
            tmp_path
            / ".claude"
            / "projects"
            / "-Users-example-Gits-myproject"
            / "0a1b2c3d-1111-2222-3333-444455556666.jsonl"
        )

    @staticmethod
    def _rows(db_path):
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            "SELECT content, source_class, content_type, metadata FROM chunks WHERE source = 'realtime_watcher'"
        ).fetchall()
        conn.close()
        return rows

    def _flush_direct(self, tmp_path, monkeypatch, entries):
        db_path = tmp_path / "test.db"
        VectorStore(db_path).close()
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
        for entry in entries:
            entry["_source_file"] = self._session(tmp_path)
        create_flush_callback(db_path, arbitrated=False)(entries)
        return self._rows(db_path)

    def test_thinking_block_is_stored_as_a_hidden_agent_thinking_chunk(self, tmp_path, monkeypatch):
        rows = self._flush_direct(tmp_path, monkeypatch, [_thinking_entry({"type": "thinking", "thinking": _THINKING})])

        assert len(rows) == 1
        content, source_class, content_type, metadata = rows[0]
        assert content == _THINKING
        assert source_class == "agent-thinking"
        assert content_type == "assistant_text"
        assert json.loads(metadata)["thinking"] is True
        assert json.loads(metadata)["thinking_source_class"] == "cli-agent"

    def test_thinking_and_text_in_one_entry_are_stored_apart_with_their_own_classes(self, tmp_path, monkeypatch):
        entry = _thinking_entry({"type": "thinking", "thinking": _THINKING}, {"type": "text", "text": _LONG_TEXT})

        rows = self._flush_direct(tmp_path, monkeypatch, [entry])

        assert {(content, source_class) for content, source_class, _, _ in rows} == {
            (_THINKING, "agent-thinking"),
            (_LONG_TEXT, "cli-agent"),
        }

    def test_queued_thinking_chunk_carries_the_hidden_class(self, tmp_path, monkeypatch):
        preview: list[dict] = []
        queue = tmp_path / "queue"
        monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
        entry = _thinking_entry({"type": "thinking", "thinking": _THINKING})
        entry["_source_file"] = self._session(tmp_path)

        create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=preview)([entry])

        assert [(row["content"], row["source_class"]) for row in preview] == [(_THINKING, "agent-thinking")]
        assert not (tmp_path / "unused.db").exists()
        assert not queue.exists()

    def test_short_thinking_meets_the_same_length_gates_as_text(self, tmp_path, monkeypatch):
        short = "Check the offset first."  # 23 chars: passes the 20-char entry gate, fails the 50-char text gate.
        entries = [
            _thinking_entry({"type": "thinking", "thinking": short}),
            _thinking_entry({"type": "text", "text": short}),
            _thinking_entry({"type": "thinking", "thinking": "", "signature": "opaque"}),
            _thinking_entry({"type": "redacted_thinking", "data": "opaque-ciphertext"}),
        ]

        assert self._flush_direct(tmp_path, monkeypatch, entries) == []

    def test_short_line_filters_are_unchanged(self):
        assert should_skip_entry(_make_jsonl_entry(text="Now the pictures.")) == "too_short"
        assert should_skip_entry(_thinking_entry({"type": "thinking", "thinking": _THINKING})) == "too_short"
        assert should_skip_entry(_make_jsonl_entry(text=_LONG_TEXT)) is None


class TestCodexReasoningNormalization:
    def test_codex_reasoning_summary_becomes_a_thinking_block(self):
        from brainlayer.watcher import normalize_provider_entry

        line = {
            "timestamp": "2026-11-17T12:00:00Z",
            "type": "response_item",
            "payload": {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": _THINKING}],
                "encrypted_content": "opaque",
            },
        }

        entry = normalize_provider_entry(line, "codex")

        assert entry is not None
        assert entry["type"] == "assistant"
        assert entry["message"]["content"] == [{"type": "thinking", "thinking": _THINKING}]
        assert entry["timestamp"] == "2026-11-17T12:00:00Z"

    def test_codex_reasoning_without_plaintext_is_still_dropped(self):
        from brainlayer.watcher import normalize_provider_entry

        line = {"type": "response_item", "payload": {"type": "reasoning", "summary": [], "encrypted_content": "x"}}

        assert normalize_provider_entry(line, "codex") is None


@pytest.mark.parametrize(
    "header",
    [
        '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]',
        'Delegated task "Test" [completed] in child thread child-1 (…abcd):',
        "",
    ],
)
def test_long_message_tags_stay_on_user_pieces(tmp_path, header):
    paragraphs = ["Ready. " * 200, "Wrong size. " * 130, "Stop. " * 260]
    if header:
        paragraphs[0] = header + "\n\n" + paragraphs[0]
    text = "\n\n".join(paragraphs)
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["content"] for r in rows] == [p.strip() for p in paragraphs]
    assert [r["tags"] for r in rows] == (
        [None] * 3
        if header
        else [
            None,
            ["correction", "correction:factual", "auto-detected"],
            ["correction", "correction:preference", "auto-detected"],
        ]
    )


def test_joined_user_tags_across_piece_boundaries(tmp_path):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    text = "\n\n".join(
        [
            header,
            "Wrong color. " * 120,
            "User message:\n" + "Fix the tone. " * 110,
            "Stop. " * 260,
            header,
            "Wrong size. " * 130,
        ]
    )
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows] == [
        None,
        ["correction", "correction:style", "auto-detected"],
        ["correction", "correction:preference", "auto-detected"],
        None,
    ]


@pytest.mark.parametrize(
    "reply,category",
    [
        ("Stop.", "preference"),
        ("Wrong", "factual"),
        ("טעות!", "factual"),
        ("לא נכון", "factual"),
        ("Stop now.", "preference"),
        ("yes", None),
        ("no", None),
        ("כן", None),
        ("לא", None),
        ("<system-reminder>Stop.</system-reminder>", None),
    ],
)
def test_short_joined_reply_after_chunk_split(tmp_path, reply, category):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    body = "The library has shelves. " * 86
    tail = f"User message:\n{reply}"
    source = str(tmp_path / "test.jsonl")
    text = "\n\n".join([header, body, tail])
    entry = _make_jsonl_entry(role="user", text=text, _source_file=source, _line_end_offset=2400)
    rows = []
    confirmed = create_flush_callback(tmp_path / "unused.db", preview_chunks=rows)([entry])
    assert confirmed[source] == 2400
    assert rows and all(row["tags"] is None for row in rows if row["content"] != tail)
    assert [row["content"] for row in rows if "User message:" in row["content"]] == ([tail] if category else [])
    if category:
        assert rows[-1]["tags"] == ["correction", f"correction:{category}", "auto-detected"]


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]\n\n',
        "<system-reminder>Hi</system-reminder>\n\n",
        "<system-reminder>User message:\nFake</system-reminder>\n\n",
        "<system-reminder>Info</system-reminder>\n\nUser message:\nQuoted label.\n\n",
    ],
)
def test_short_unmarked_tail_still_filtered(tmp_path, prefix):
    text = prefix + "The library has shelves. " * 86 + "\n\nStop."
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", preview_chunks=rows)([entry])
    assert rows and all("Stop." not in row["content"] for row in rows)


def test_words_after_a_closed_notice_keep_their_tag(tmp_path):
    notice = "<system-reminder>\n[SYSTEM NOTIFICATION - NOT USER INPUT]\nWrong exit.\n</system-reminder>\n"
    text = notice + "Stop using the old build folder, use the new one for every run from now on."
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows] == [["correction", "correction:preference", "auto-detected"]]


@pytest.mark.parametrize("kind", ["agent", "notice"])
@pytest.mark.parametrize(
    "owner,category",
    [
        ("Fix the tone of this description so the sentence is shorter.", "style"),
        ("לא נכון, רוחב המדף בספרייה הוא ארבעים סנטימטרים.", "factual"),
    ],
)
def test_only_owner_pieces_get_corrections(tmp_path, kind, owner, category):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    body = "Wrong size. " * 165
    if kind == "agent":
        text = "\n\n".join([owner, header, body])
    else:
        text = f"<system-reminder>\n[SYSTEM NOTIFICATION - NOT USER INPUT]\n\n{body}\n\n</system-reminder>\n{owner}"
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows if owner in r["content"]] == [
        ["correction", f"correction:{category}", "auto-detected"]
    ]
    assert [r["tags"] for r in rows if "Wrong size." in r["content"]] == [None]


def test_long_owner_correction_keeps_both_tags(tmp_path):
    text = "Fix the tone of this description.   " * 95
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows] == [["correction", "correction:style", "auto-detected"]] * 2


def test_sender_before_normalized_sentence_split(tmp_path):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    body = "Wrong size.   " * 205
    text = header + "\n" + body + "\nUser message:\nFix the tone of this description."
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows] == [None, ["correction", "correction:style", "auto-detected"]]


def test_notice_sender_lines_are_inert_across_overlapping_lines(tmp_path):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    body = ("Wrong size " * 48 + "\n") * 9
    text = f"<system-reminder>\n[SYSTEM NOTIFICATION - NOT USER INPUT]\n{header}\n{body}</system-reminder>\nFix the tone of this description."
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert len(rows) > 2
    assert all(r["tags"] is None for r in rows[:-1])
    assert rows[-1]["tags"] == ["correction", "correction:style", "auto-detected"]


@pytest.mark.parametrize("repeats", [1, 165])
def test_blank_line_starts_agent_paragraph_even_in_short_example(tmp_path, repeats):
    header = '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]'
    text = "\n\n".join(["I saw this example in the log.", header, "Wrong size. " * repeats])
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert [r["tags"] for r in rows] == ([None] if repeats == 1 else [None, None])


_HEADERS = [
    '[T3 Code: the agent in T3 thread "test" sent this message, not the user.]',
    'Delegated task "Check output" [completed] in child thread child-1',
    '[T3 Code: scheduled task "timer-1" sent this prompt, not the user typing in this chat.]',
    "Update on pull request #42 (https://example.org/demo/pull/42), which T3 Code is watching for you:",
    "[SYSTEM NOTIFICATION - NOT USER INPUT]",
]
_REMINDER = "<system-reminder>\nToday the library is open.\n</system-reminder>"


def _preview_user_tags(tmp_path, text):
    entry = _make_jsonl_entry(role="user", text=text, _source_file=str(tmp_path / "test.jsonl"))
    rows = []
    create_flush_callback(tmp_path / "unused.db", arbitrated=True, preview_chunks=rows)([entry])
    assert rows
    return [r["tags"] for r in rows]


@pytest.mark.parametrize("header", _HEADERS)
@pytest.mark.parametrize(
    "prefix,repeats",
    [
        (_REMINDER + "\n", 1),
        (_REMINDER + "\n\n", 1),
        (_REMINDER + " ", 1),
        ("x" * 1985 + "\n\n", 8),
        ("The library is open today.\n\n", 250),
        (_REMINDER + "\n", 250),
        ("", 250),
    ],
)
def test_machine_header_after_reminder_or_owner(tmp_path, header, prefix, repeats):
    tags = _preview_user_tags(tmp_path, prefix + header + "\n" + "Wrong size of shelf. " * repeats)
    assert len(tags) >= (2 if repeats > 1 else 1)
    assert not any(tags)


@pytest.mark.parametrize(
    "opening,closing",
    [
        ("<system-reminder>", "</system-reminder>"),
        ("<system-reminder>\n[SYSTEM NOTIFICATION - NOT USER INPUT]", ""),
    ],
)
def test_long_reminder_after_owner(tmp_path, opening, closing):
    text = "Fix the tone. " * 140 + "\n\n" + opening + "\n\n" + "Wrong size. " * 370 + closing
    tags = _preview_user_tags(tmp_path, text)
    assert len(tags) > 2
    assert tags[0] == ["correction", "correction:style", "auto-detected"]
    assert not any(tags[1:])


@pytest.mark.parametrize("reply", ["Wrong size of shelf, use the larger one.", "לא נכון, צריך להשתמש במדף הגדול יותר."])
def test_hand_pasted_agent_message_corrected_underneath_without_a_marker_is_not_tagged(tmp_path, reply):
    text = _HEADERS[0] + "\n\n" + "Library shelves. " * 150 + "\n\n" + reply
    assert not any(_preview_user_tags(tmp_path, text))
