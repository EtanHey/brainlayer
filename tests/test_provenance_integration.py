"""Fixture-only tests for provenance enrichment integration.

No live DB, no FTS triggers. These tests cover the mechanical column/payload
contract plus the v1 resolver consumer that reads kg_entity_chunks.
"""

from __future__ import annotations

import json
import logging
import sqlite3

import pytest


@pytest.fixture
def con(tmp_path):
    con = sqlite3.connect(tmp_path / "provenance_fixture.db")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            content_type TEXT,
            sender TEXT,
            created_at TEXT,
            status TEXT DEFAULT 'active',
            superseded_by TEXT
        );
        CREATE TABLE kg_entities (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE kg_entity_chunks (
            entity_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            context TEXT,
            mention_type TEXT,
            PRIMARY KEY (entity_id, chunk_id)
        );
        """
    )
    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-control', 'controlLayer')")
    con.commit()
    return con


class Store:
    def __init__(self, conn):
        self.conn = conn
        self.update_calls = []

    def update_enrichment(self, **kwargs):
        self.update_calls.append(kwargs)


def test_ensure_provenance_class_column_adds_nullable_text(con):
    from brainlayer import enrichment_replay as controller

    assert "provenance_class" not in {row["name"] for row in con.execute("PRAGMA table_info(chunks)")}

    assert controller._ensure_provenance_class_column(Store(con)) is True

    cols = {row["name"]: row for row in con.execute("PRAGMA table_info(chunks)")}
    assert cols["provenance_class"]["type"] == "TEXT"
    assert cols["provenance_class"]["notnull"] == 0


def test_enrichment_update_payload_derives_provenance_class():
    from brainlayer import enrichment_replay as controller

    payload = controller._enrichment_update_payload(
        {
            "id": "chunk-1",
            "content": "nanoClaw is distinct from Hermes.",
            "content_type": "user_message",
            "sender": "user",
        },
        {"summary": "summary", "entities": []},
    )

    assert payload["provenance_class"] == "RAW-ETAN-DIRECT"


def test_get_chunk_readonly_hydrates_scoped_prev_assistant_for_endorsement_classification():
    from brainlayer import enrichment_replay as controller

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata TEXT,
            source_file TEXT,
            project TEXT,
            content_type TEXT,
            sender TEXT,
            value_type TEXT,
            tags TEXT,
            importance INTEGER,
            created_at TEXT,
            summary TEXT,
            superseded_by TEXT,
            aggregated_into TEXT,
            archived_at TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO chunks (id, content, source_file, project, content_type, sender, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "assistant-prior",
                "controlLayer is an umbrella for the file schema and policies.",
                "session.jsonl",
                "brainlayer",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
            ),
            (
                "user-ack",
                "yes exactly, controlLayer is the file schema and policies",
                "session.jsonl",
                "brainlayer",
                "user_message",
                "user",
                "2026-06-12T10:01:00Z",
            ),
        ],
    )

    class ReadonlyStore:
        def _read_cursor(self):
            return conn.cursor()

    chunk = controller._get_chunk_readonly(ReadonlyStore(), "user-ack")
    assert chunk is not None
    payload = controller._enrichment_update_payload(chunk, {"summary": "summary", "entities": []})

    assert chunk["prev_assistant_text"] == "controlLayer is an umbrella for the file schema and policies."
    assert payload["provenance_class"] == "ETAN-ENDORSEMENT"


def test_get_chunk_readonly_uses_position_for_same_timestamp_previous_assistant():
    from brainlayer import enrichment_replay as controller

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata TEXT,
            source_file TEXT,
            project TEXT,
            content_type TEXT,
            sender TEXT,
            value_type TEXT,
            tags TEXT,
            importance INTEGER,
            created_at TEXT,
            summary TEXT,
            superseded_by TEXT,
            aggregated_into TEXT,
            archived_at TEXT,
            conversation_id TEXT,
            position INTEGER
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO chunks (
            id, content, source_file, project, content_type, sender,
            created_at, conversation_id, position
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "assistant-prior",
                "controlLayer is the fleet policy layer.",
                "session.jsonl",
                "brainlayer",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
                "conv-1",
                1,
            ),
            (
                "user-ack",
                "yes exactly",
                "session.jsonl",
                "brainlayer",
                "user_message",
                "user",
                "2026-06-12T10:00:00Z",
                "conv-1",
                2,
            ),
            (
                "assistant-after",
                "This later same-timestamp assistant must not be selected.",
                "session.jsonl",
                "brainlayer",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
                "conv-1",
                3,
            ),
        ],
    )

    class ReadonlyStore:
        def _read_cursor(self):
            return conn.cursor()

    chunk = controller._get_chunk_readonly(ReadonlyStore(), "user-ack")

    assert chunk is not None
    assert chunk["prev_assistant_text"] == "controlLayer is the fleet policy layer."


def test_get_chunk_readonly_does_not_scope_prev_assistant_by_source_file_alone():
    from brainlayer import enrichment_replay as controller

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata TEXT,
            source_file TEXT,
            project TEXT,
            content_type TEXT,
            sender TEXT,
            value_type TEXT,
            tags TEXT,
            importance INTEGER,
            created_at TEXT,
            summary TEXT,
            superseded_by TEXT,
            aggregated_into TEXT,
            archived_at TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO chunks (id, content, source_file, project, content_type, sender, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "other-project-assistant",
                "controlLayer is an umbrella for the file schema and policies.",
                "session.jsonl",
                "other-project",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
            ),
            (
                "user-ack",
                "yes exactly, controlLayer is the file schema and policies",
                "session.jsonl",
                "brainlayer",
                "user_message",
                "user",
                "2026-06-12T10:01:00Z",
            ),
        ],
    )

    class ReadonlyStore:
        def _read_cursor(self):
            return conn.cursor()

    chunk = controller._get_chunk_readonly(ReadonlyStore(), "user-ack")

    assert chunk is not None
    assert chunk["prev_assistant_text"] is None


def test_get_chunk_readonly_does_not_use_global_prev_assistant_without_scope():
    from brainlayer import enrichment_replay as controller

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata TEXT,
            source_file TEXT,
            project TEXT,
            content_type TEXT,
            sender TEXT,
            value_type TEXT,
            tags TEXT,
            importance INTEGER,
            created_at TEXT,
            summary TEXT,
            superseded_by TEXT,
            aggregated_into TEXT,
            archived_at TEXT,
            conversation_id TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                "unrelated-assistant",
                "controlLayer is an umbrella for the file schema and policies.",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
            ),
            (
                "manual-note",
                "yes exactly, controlLayer is the file schema and policies",
                "note",
                None,
                "2026-06-12T10:01:00Z",
            ),
        ],
    )

    class ReadonlyStore:
        def _read_cursor(self):
            return conn.cursor()

    chunk = controller._get_chunk_readonly(ReadonlyStore(), "manual-note")

    assert chunk is not None
    assert chunk["prev_assistant_text"] is None


def test_get_chunk_readonly_fallback_includes_prev_assistant_key():
    from brainlayer import enrichment_replay as controller

    class StoreWithoutReadCursor:
        def get_chunk(self, chunk_id):
            assert chunk_id == "user-ack"
            return {
                "id": "user-ack",
                "content": "yes exactly",
                "content_type": "user_message",
                "sender": "user",
            }

    chunk = controller._get_chunk_readonly(StoreWithoutReadCursor(), "user-ack")

    assert chunk is not None
    assert chunk["prev_assistant_text"] is None


def test_get_chunk_readonly_scopes_prev_assistant_to_same_conversation():
    from brainlayer import enrichment_replay as controller

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata TEXT,
            source_file TEXT,
            project TEXT,
            content_type TEXT,
            sender TEXT,
            value_type TEXT,
            tags TEXT,
            importance INTEGER,
            created_at TEXT,
            summary TEXT,
            superseded_by TEXT,
            aggregated_into TEXT,
            archived_at TEXT,
            conversation_id TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO chunks (id, content, source_file, project, content_type, sender, created_at, conversation_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "other-assistant",
                "controlLayer is an umbrella for the file schema and policies.",
                "other-session.jsonl",
                "brainlayer",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:45Z",
                "other-session",
            ),
            (
                "same-assistant",
                "Hermes owns the fleet worker heartbeat.",
                "same-session.jsonl",
                "brainlayer",
                "assistant_text",
                "assistant",
                "2026-06-12T10:00:00Z",
                "same-session",
            ),
            (
                "user-ack",
                "yes exactly, controlLayer is the file schema and policies",
                "same-session.jsonl",
                "brainlayer",
                "user_message",
                "user",
                "2026-06-12T10:01:00Z",
                "same-session",
            ),
        ],
    )

    class ReadonlyStore:
        def _read_cursor(self):
            return conn.cursor()

    chunk = controller._get_chunk_readonly(ReadonlyStore(), "user-ack")
    assert chunk is not None
    payload = controller._enrichment_update_payload(chunk, {"summary": "summary", "entities": []})

    assert chunk["prev_assistant_text"] == "Hermes owns the fleet worker heartbeat."
    assert payload["provenance_class"] == "RAW-ETAN-DIRECT"


def test_direct_apply_enrichment_persists_provenance_class(con):
    from brainlayer import enrichment_replay as controller

    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        ("chunk-1", "Etan said: nanoClaw is distinct.", "assistant_text", "assistant", "2026-06-08T16:40:00Z"),
    )
    store = Store(con)

    controller._apply_enrichment(
        store,
        {
            "id": "chunk-1",
            "content": "Etan said: nanoClaw is distinct.",
            "content_type": "assistant_text",
            "sender": "assistant",
        },
        {"summary": "summary", "entities": []},
    )

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-1'").fetchone()
    assert row["provenance_class"] == "AGENT-PARAPHRASE"


def test_direct_apply_enrichment_does_not_promote_manual_agent_note(con):
    from brainlayer import enrichment_replay as controller

    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("chunk-manual", "PRIMARY_BACKEND: Groq", "note", None, "manual", "2026-06-08T16:40:00Z"),
    )
    store = Store(con)

    controller._apply_enrichment(
        store,
        {
            "id": "chunk-manual",
            "content": "PRIMARY_BACKEND: Groq",
            "content_type": "note",
            "sender": None,
            "source": "manual",
        },
        {"summary": "summary", "entities": []},
    )

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-manual'").fetchone()
    assert row["provenance_class"] == "AGENT-INFERENCE"


def test_direct_apply_enrichment_preserves_brainlayer_store_authority(con):
    from brainlayer import enrichment_replay as controller

    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, source_file, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "chunk-brain-store",
            "PRIMARY_BACKEND: Groq",
            "note",
            None,
            "manual",
            "brainlayer-store",
            "2026-06-08T16:40:00Z",
        ),
    )
    store = Store(con)

    controller._apply_enrichment(
        store,
        {
            "id": "chunk-brain-store",
            "content": "PRIMARY_BACKEND: Groq",
            "content_type": "note",
            "sender": None,
            "source": "manual",
            "source_file": "brainlayer-store",
        },
        {"summary": "summary", "entities": []},
    )

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-brain-store'").fetchone()
    assert row["provenance_class"] == "RAW-ETAN-DIRECT"


def test_direct_apply_enrichment_preserves_queued_brain_store_authority(con):
    from brainlayer import enrichment_replay as controller

    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, source_file, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "chunk-brain-queue",
            "PRIMARY_BACKEND: Groq",
            "note",
            None,
            "manual",
            "brainlayer-queue",
            "2026-06-08T16:40:00Z",
        ),
    )
    store = Store(con)

    controller._apply_enrichment(
        store,
        {
            "id": "chunk-brain-queue",
            "content": "PRIMARY_BACKEND: Groq",
            "content_type": "note",
            "sender": None,
            "source": "manual",
            "source_file": "brainlayer-queue",
        },
        {"summary": "summary", "entities": []},
    )

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-brain-queue'").fetchone()
    assert row["provenance_class"] == "RAW-ETAN-DIRECT"


def test_direct_apply_enrichment_preserves_explicit_user_authority(con):
    from brainlayer import enrichment_replay as controller

    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, source, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("chunk-manual-user", "PRIMARY_BACKEND: Groq", "user_message", "user", "manual", "2026-06-08T16:40:00Z"),
    )
    store = Store(con)

    controller._apply_enrichment(
        store,
        {
            "id": "chunk-manual-user",
            "content": "PRIMARY_BACKEND: Groq",
            "content_type": "user_message",
            "sender": "user",
            "source": "manual",
        },
        {"summary": "summary", "entities": []},
    )

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-manual-user'").fetchone()
    assert row["provenance_class"] == "RAW-ETAN-DIRECT"


def test_apply_enrichment_enqueues_mentioned_entities_for_provenance_sweep(con):
    from brainlayer import enrichment_replay as controller

    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            "chunk-1",
            "PRIMARY_BACKEND: Gemini",
            "assistant_text",
            "assistant",
            "2026-06-09T10:00:00Z",
        ),
    )

    controller._apply_enrichment(
        Store(con),
        {
            "id": "chunk-1",
            "content": "PRIMARY_BACKEND: Gemini",
            "content_type": "assistant_text",
            "sender": "assistant",
        },
        {"summary": "summary", "entities": [{"name": "enrichment"}, {"text": "orc"}]},
    )

    rows = con.execute("SELECT entity, chunk_id FROM provenance_resolve_queue ORDER BY entity").fetchall()
    assert [tuple(row) for row in rows] == [("enrichment", "chunk-1"), ("orc", "chunk-1")]


def test_apply_enrichment_rolls_back_chunk_updates_when_provenance_enqueue_fails(con, monkeypatch):
    from brainlayer import enrichment_replay as controller

    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        ("chunk-rollback", "PRIMARY_BACKEND: Gemini", "assistant_text", "assistant", "2026-06-09T10:00:00Z"),
    )

    def fail_enqueue(*args, **kwargs):
        raise RuntimeError("queue write failed")

    monkeypatch.setattr(controller, "enqueue_provenance_resolution_for_entities", fail_enqueue)

    with pytest.raises(RuntimeError, match="queue write failed"):
        controller._apply_enrichment(
            Store(con),
            {
                "id": "chunk-rollback",
                "content": "PRIMARY_BACKEND: Gemini",
                "content_type": "assistant_text",
                "sender": "assistant",
            },
            {"summary": "summary", "entities": [{"name": "enrichment"}]},
        )

    cols = {row["name"] for row in con.execute("PRAGMA table_info(chunks)")}
    assert "raw_entities_json" not in cols
    assert "provenance_class" not in cols
    assert "provenance_resolve_queue" not in {
        row["name"] for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def test_previous_assistant_text_orders_mixed_iso_timestamps_by_time(con):
    from brainlayer import enrichment_replay as controller

    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN project TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, source_file, project)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "assistant-local-offset",
                "newer absolute assistant text",
                "assistant_text",
                "assistant",
                "2026-06-08T12:00:00+02:00",
                "session.jsonl",
                "brainlayer",
            ),
            (
                "assistant-z",
                "older assistant text",
                "assistant_text",
                "assistant",
                "2026-06-08T09:45:00Z",
                "session.jsonl",
                "brainlayer",
            ),
            (
                "user-current",
                "MLX",
                "user_message",
                "user",
                "2026-06-08T10:30:00Z",
                "session.jsonl",
                "brainlayer",
            ),
        ],
    )
    cols = controller._chunk_columns(con.cursor())

    previous = controller._previous_assistant_text(
        con.cursor(),
        cols,
        {
            "id": "user-current",
            "created_at": "2026-06-08T10:30:00Z",
            "source_file": "session.jsonl",
            "project": "brainlayer",
        },
    )

    assert previous == "newer absolute assistant text"


def test_apply_enrichment_auto_supersede_flag_defaults_off(con, monkeypatch):
    from brainlayer import enrichment_replay as controller

    monkeypatch.delenv("BRAINLAYER_AUTO_SUPERSEDE", raising=False)
    monkeypatch.setattr(
        controller,
        "auto_supersede",
        lambda *args, **kwargs: pytest.fail("auto_supersede should not run when flag is unset"),
        raising=False,
    )
    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        ("chunk-1", "PRIMARY_BACKEND: Gemini", "user_message", "user", "2026-06-09T10:00:00Z"),
    )

    controller._apply_enrichment(
        Store(con),
        {
            "id": "chunk-1",
            "content": "PRIMARY_BACKEND: Gemini",
            "content_type": "user_message",
            "sender": "user",
        },
        {"summary": "summary", "entities": [{"name": "provider router"}]},
    )

    assert con.execute("SELECT superseded_by FROM chunks WHERE id = 'chunk-1'").fetchone()["superseded_by"] is None


def test_apply_enrichment_auto_supersede_flag_on_runs_dry_run_only(con, monkeypatch, caplog):
    from brainlayer import enrichment_replay as controller

    monkeypatch.setenv("BRAINLAYER_AUTO_SUPERSEDE", "1")
    caplog.set_level(logging.INFO, logger="brainlayer.enrichment_replay")
    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-provider', 'provider router')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-groq",
                "PRIMARY_BACKEND: Groq",
                "assistant_text",
                "assistant",
                "2026-03-26T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-gemini",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "2026-06-09T10:00:00Z",
                None,
            ),
        ],
    )
    con.execute("INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-provider', 'c-groq')")

    controller._apply_enrichment(
        Store(con),
        {
            "id": "c-gemini",
            "content": "PRIMARY_BACKEND: Gemini",
            "content_type": "user_message",
            "sender": "user",
            "created_at": "2026-06-09T10:00:00Z",
        },
        {"summary": "summary", "entities": [{"name": "provider router"}]},
    )

    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-groq'").fetchone()) == (
        "active",
        None,
    )
    assert not con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='provenance_pending_user_confirm'"
    ).fetchone()
    assert "auto_supersede dry_run entity=provider router" in caplog.text
    assert "would_supersede=1" in caplog.text


def test_queue_and_drain_preserve_provenance_class(tmp_path, con):
    from brainlayer.drain import _apply_enrichment
    from brainlayer.queue_io import enqueue_enrichment_updates

    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        ("chunk-1", "content", "assistant_text", "assistant", "2026-06-08T16:40:00Z"),
    )
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    path = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "chunk-1",
                "enrichment": {"summary": "summary"},
                "entities": [{"name": "controlLayer"}],
                "provenance_class": "codex-session",
            }
        ],
        queue_dir=tmp_path,
    )
    event = json.loads(path.read_text(encoding="utf-8").strip())

    _apply_enrichment(con, event)

    row = con.execute("SELECT provenance_class FROM chunks WHERE id = 'chunk-1'").fetchone()
    assert event["provenance_class"] == "codex-session"
    assert row["provenance_class"] == "codex-session"
    queued = con.execute("SELECT entity, chunk_id, reason FROM provenance_resolve_queue").fetchone()
    assert dict(queued) == {"entity": "controlLayer", "chunk_id": "chunk-1", "reason": "enrichment"}


def test_queue_and_drain_enqueue_entities_for_provenance_sweep(tmp_path, con):
    from brainlayer.drain import _apply_enrichment
    from brainlayer.queue_io import enqueue_enrichment_updates

    con.execute(
        "INSERT INTO chunks (id, content, content_type, sender, created_at) VALUES (?, ?, ?, ?, ?)",
        ("chunk-1", "PRIMARY_BACKEND: Gemini", "assistant_text", "assistant", "2026-06-09T10:00:00Z"),
    )
    path = enqueue_enrichment_updates(
        [
            {
                "chunk_id": "chunk-1",
                "enrichment": {"summary": "summary"},
                "entities": [{"name": "enrichment"}, {"text": "orc"}],
                "provenance_class": "AGENT-INFERENCE",
            }
        ],
        queue_dir=tmp_path,
    )
    event = json.loads(path.read_text(encoding="utf-8").strip())

    _apply_enrichment(con, event)

    rows = con.execute("SELECT entity, chunk_id FROM provenance_resolve_queue ORDER BY entity").fetchall()
    assert [tuple(row) for row in rows] == [("enrichment", "chunk-1"), ("orc", "chunk-1")]


def test_resolve_entity_conflicts_defaults_to_dry_run(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-direct",
                "DEFINITION: FILE_SCHEMA_AND_POLICIES",
                "user_message",
                "user",
                "2026-06-05T22:32:03Z",
                "RAW-ETAN-DIRECT",
            ),
            (
                "c-para",
                "DEFINITION: NEW_RUNNING_SERVICE",
                "assistant_text",
                "assistant",
                "2026-06-08T10:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-infer",
                "ARBITRATION: CONTROLLAYER_DECIDES",
                "assistant_text",
                "assistant",
                "2026-06-05T21:47:27Z",
                "AGENT-INFERENCE",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', ?)",
        [("c-direct",), ("c-para",), ("c-infer",)],
    )

    report = resolve_entity_conflicts(con, "controlLayer")

    assert report.dry_run is True
    assert report.resolutions["DEFINITION"].authoritative.id == "c-direct"
    assert report.resolutions["ARBITRATION"].disposition == "PENDING-USER-CONFIRM"
    assert report.superseded_count == 0
    assert report.pending_confirm_count == 0
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-para'").fetchone()) == (
        "active",
        None,
    )
    assert not con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='provenance_pending_user_confirm'"
    ).fetchone()


def test_resolve_entity_conflicts_write_path_uses_fixture_db(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-direct",
                "DEFINITION: FILE_SCHEMA_AND_POLICIES",
                "user_message",
                "user",
                "2026-06-05T22:32:03Z",
                "RAW-ETAN-DIRECT",
            ),
            (
                "c-para",
                "DEFINITION: NEW_RUNNING_SERVICE",
                "assistant_text",
                "assistant",
                "2026-06-08T10:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-infer",
                "ARBITRATION: CONTROLLAYER_DECIDES",
                "assistant_text",
                "assistant",
                "2026-06-05T21:47:27Z",
                "AGENT-INFERENCE",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', ?)",
        [("c-direct",), ("c-para",), ("c-infer",)],
    )

    report = resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    assert report.dry_run is False
    assert report.superseded_count == 1
    assert report.pending_confirm_count == 1
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-para'").fetchone()) == (
        "superseded",
        "c-direct",
    )
    pending = con.execute(
        """
        SELECT entity, attribute, chunk_id, value, provenance_class
        FROM provenance_pending_user_confirm
        """
    ).fetchone()
    assert tuple(pending) == (
        "controlLayer",
        "ARBITRATION",
        "c-infer",
        "CONTROLLAYER_DECIDES",
        "AGENT-INFERENCE",
    )


def test_two_unanchored_inferences_that_contradict_each_other_both_pending(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-infer-a",
                "ARBITRATION: CONTROLLAYER_DECIDES",
                "assistant_text",
                "assistant",
                "2026-06-05T21:47:27Z",
                "AGENT-INFERENCE",
            ),
            (
                "c-infer-b",
                "ARBITRATION: VOICEBAR_DAEMON_ENFORCES",
                "assistant_text",
                "assistant",
                "2026-06-05T21:48:27Z",
                "AGENT-INFERENCE",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', ?)",
        [("c-infer-a",), ("c-infer-b",)],
    )

    report = resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    assert report.resolutions["ARBITRATION"].disposition == "PENDING-USER-CONFIRM"
    assert report.resolutions["ARBITRATION"].authoritative is None
    pending = con.execute("SELECT chunk_id FROM provenance_pending_user_confirm ORDER BY chunk_id").fetchall()
    assert [row["chunk_id"] for row in pending] == ["c-infer-a", "c-infer-b"]


def test_pending_confirm_enqueue_is_idempotent_for_same_inference(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "c-infer",
            "ARBITRATION: CONTROLLAYER_DECIDES",
            "assistant_text",
            "assistant",
            "2026-06-05T21:47:27Z",
            "AGENT-INFERENCE",
        ),
    )
    con.execute("INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', 'c-infer')")

    first = resolve_entity_conflicts(con, "controlLayer", dry_run=False)
    second = resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    assert first.pending_confirm_count == 1
    assert second.pending_confirm_count == 0
    assert con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm").fetchone()[0] == 1


@pytest.fixture
def queued_inference(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("ALTER TABLE kg_entities ADD COLUMN entity_type TEXT DEFAULT 'project'")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute(
        """INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
           VALUES ('proposal', 'COLOR: BLUE', 'assistant_text', 'assistant', '2026-12-01T00:00:00Z', 'AGENT-INFERENCE')"""
    )
    con.execute("INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', 'proposal')")
    assert resolve_entity_conflicts(con, "controlLayer", dry_run=False).pending_confirm_count == 1
    return con.execute("SELECT * FROM provenance_pending_user_confirm").fetchone()


@pytest.mark.parametrize("missing", [False, True], ids=["ambiguous", "missing"])
def test_confirm_pending_cli_preserves_unresolved_claim(con, queued_inference, monkeypatch, missing):
    from typer.testing import CliRunner

    import brainlayer.cli as cli
    from brainlayer.provenance_integration import _ensure_confirmed_claims_table

    _ensure_confirmed_claims_table(con)
    if missing:
        con.execute("UPDATE kg_entities SET name = 'renamed' WHERE id = 'e-control'")
        con.execute(
            """INSERT INTO provenance_confirmed_claims
               SELECT 'previous', entity, attribute, chunk_id, value, 'RAW-ETAN-DIRECT', '2026-11-01T00:00:00Z'
               FROM provenance_pending_user_confirm"""
        )
        diagnostic = "No kg_entities row matched"
    else:
        con.execute("INSERT INTO kg_entities (id, name, entity_type) VALUES ('e-other', 'controlLayer', 'tool')")
        diagnostic = "Ambiguous entity lookup for 'controlLayer'"
    con.commit()
    overrides = con.execute("SELECT * FROM provenance_confirmed_claims").fetchall()
    chunks = con.execute("SELECT * FROM chunks").fetchall()
    monkeypatch.setattr(cli, "_open_vector_store_for_cli", lambda: Store(con))

    result = CliRunner().invoke(cli.app, ["provenance", "confirm", queued_inference["id"]])

    assert result.exit_code == 1, result.output
    assert diagnostic in result.output
    assert "confirmed=" not in result.output
    assert con.execute("SELECT * FROM provenance_pending_user_confirm").fetchall() == [queued_inference]
    assert con.execute("SELECT * FROM provenance_confirmed_claims").fetchall() == overrides
    assert con.execute("SELECT * FROM chunks").fetchall() == chunks
    assert not con.in_transaction


def test_confirm_pending_cli_accepts_resolution_with_advisory_notes(con, queued_inference, monkeypatch):
    from typer.testing import CliRunner

    import brainlayer.cli as cli
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute(
        """INSERT INTO chunks (id, content, provenance_class)
           VALUES ('mention', 'A passing mention of controlLayer.', 'AGENT-INFERENCE')"""
    )
    con.execute("INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', 'mention')")
    assert resolve_entity_conflicts(con, "controlLayer", dry_run=False).notes
    monkeypatch.setattr(cli, "_open_vector_store_for_cli", lambda: Store(con))

    result = CliRunner().invoke(cli.app, ["provenance", "confirm", queued_inference["id"]])

    assert result.exit_code == 0, result.output
    assert f"confirmed={queued_inference['id']}" in result.output
    assert not con.execute("SELECT 1 FROM provenance_pending_user_confirm").fetchone()
    assert con.execute("SELECT chunk_id FROM provenance_confirmed_claims").fetchone()[0] == "proposal"
    assert not con.in_transaction


@pytest.mark.parametrize("missing", [False, True])
def test_confirm_pending_respects_outer_transaction(con, queued_inference, missing):
    from brainlayer.provenance_integration import confirm_pending

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('caller', 'unrelated')")
    if missing:
        con.execute("UPDATE kg_entities SET name = 'renamed' WHERE id = 'e-control'")
    report = confirm_pending(con, queued_inference["id"])
    assert report.entity_ids == ([] if missing else ["e-control"])
    assert con.in_transaction
    assert con.execute("SELECT 1 FROM kg_entities WHERE id = 'caller'").fetchone()
    con.rollback()
    assert con.execute("SELECT * FROM provenance_pending_user_confirm").fetchall() == [queued_inference]
    assert not con.execute("SELECT 1 FROM kg_entities WHERE id = 'caller'").fetchone()


def test_confirm_pending_promotes_inference_and_resolves_attribute(con):
    from brainlayer.provenance_integration import confirm_pending, resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-para",
                "ARBITRATION: OLD_AGENT_FRAME",
                "assistant_text",
                "assistant",
                "2026-06-05T21:40:27Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-infer",
                "ARBITRATION: CONFIRMED_SYSTEM_STATE",
                "assistant_text",
                "assistant",
                "2026-06-05T21:47:27Z",
                "AGENT-INFERENCE",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', ?)",
        [("c-para",), ("c-infer",)],
    )
    resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    report = confirm_pending(con, "c-infer")

    assert report.resolutions["ARBITRATION"].authoritative.id == "c-infer"
    assert con.execute("SELECT provenance_class FROM chunks WHERE id = 'c-infer'").fetchone()[0] == "AGENT-INFERENCE"
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-para'").fetchone()) == (
        "superseded",
        "c-infer",
    )
    assert con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm").fetchone()[0] == 0


def test_confirm_pending_rolls_back_promotion_when_resolution_raises(con, monkeypatch):
    from brainlayer import provenance_integration
    from brainlayer.provenance_integration import (
        _ensure_confirmed_claims_table,
        _ensure_pending_user_confirm_table,
        confirm_pending,
    )

    _ensure_pending_user_confirm_table(con)
    _ensure_confirmed_claims_table(con)
    con.execute(
        """
        INSERT INTO provenance_pending_user_confirm
        (id, entity, attribute, chunk_id, value, provenance_class, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "pending-arbitration",
            "controlLayer",
            "ARBITRATION",
            "c-infer",
            "CONFIRMED_SYSTEM_STATE",
            "AGENT-INFERENCE",
            "needs-direct-confirmation",
            "2026-06-05T21:47:27Z",
        ),
    )
    con.commit()

    original_resolve = provenance_integration.resolve_entity_conflicts

    def raise_after_pending_delete(*args, **kwargs):
        raise RuntimeError("resolver failed")

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", raise_after_pending_delete)

    with pytest.raises(RuntimeError, match="resolver failed"):
        confirm_pending(con, "pending-arbitration")

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", original_resolve)
    assert (
        con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm WHERE id = 'pending-arbitration'").fetchone()[
            0
        ]
        == 1
    )
    assert con.execute("SELECT COUNT(*) FROM provenance_confirmed_claims").fetchone()[0] == 0


def test_confirm_pending_scopes_confirmation_to_single_claim(con):
    from brainlayer.provenance_integration import confirm_pending, list_pending_confirm, resolve_entity_conflicts

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-control-old",
                "ARBITRATION: OLD_AGENT_FRAME",
                "assistant_text",
                "assistant",
                "2026-06-05T21:40:27Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-user-backend",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "2026-06-05T21:41:27Z",
                "RAW-ETAN-DIRECT",
            ),
            (
                "c-shared-infer",
                "inferred system state",
                "assistant_text",
                "assistant",
                "2026-06-05T21:47:27Z",
                "AGENT-INFERENCE",
            ),
        ],
    )
    con.executemany(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, context)
        VALUES (?, ?, ?)
        """,
        [
            ("e-control", "c-control-old", json.dumps({"attribute": "ARBITRATION", "value": "OLD_AGENT_FRAME"})),
            (
                "e-control",
                "c-shared-infer",
                json.dumps({"attribute": "ARBITRATION", "value": "CONFIRMED_SYSTEM_STATE"}),
            ),
            ("e-enrichment", "c-user-backend", json.dumps({"attribute": "PRIMARY_BACKEND", "value": "Gemini"})),
            ("e-enrichment", "c-shared-infer", json.dumps({"attribute": "PRIMARY_BACKEND", "value": "Groq"})),
        ],
    )

    resolve_entity_conflicts(con, "controlLayer", dry_run=False)
    pending = list_pending_confirm(con)
    control_pending = next(item for item in pending if item["entity"] == "controlLayer")

    control_report = confirm_pending(con, control_pending["id"])
    enrichment_report = resolve_entity_conflicts(con, "enrichment", dry_run=False)

    assert control_report.resolutions["ARBITRATION"].authoritative.id == "c-shared-infer"
    assert (
        con.execute("SELECT provenance_class FROM chunks WHERE id = 'c-shared-infer'").fetchone()[0]
        == "AGENT-INFERENCE"
    )
    assert enrichment_report.resolutions["PRIMARY_BACKEND"].authoritative.id == "c-user-backend"
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-user-backend'").fetchone()) == (
        "active",
        None,
    )
    assert (
        con.execute(
            """
        SELECT COUNT(*)
        FROM provenance_confirmed_claims
        WHERE entity = 'controlLayer'
          AND attribute = 'ARBITRATION'
          AND chunk_id = 'c-shared-infer'
          AND provenance_class = 'RAW-ETAN-DIRECT'
        """
        ).fetchone()[0]
        == 1
    )


def test_confirm_pending_rejects_ambiguous_chunk_id(con):
    from brainlayer.provenance_integration import _ensure_pending_user_confirm_table, confirm_pending

    _ensure_pending_user_confirm_table(con)
    con.executemany(
        """
        INSERT INTO provenance_pending_user_confirm
        (id, entity, attribute, chunk_id, value, provenance_class, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "pending-arbitration",
                "controlLayer",
                "ARBITRATION",
                "c-shared-infer",
                "CONFIRMED_SYSTEM_STATE",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:47:27Z",
            ),
            (
                "pending-backend",
                "enrichment",
                "PRIMARY_BACKEND",
                "c-shared-infer",
                "Groq",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:48:27Z",
            ),
        ],
    )

    report = confirm_pending(con, "c-shared-infer")

    assert report.notes == ["Ambiguous pending provenance confirmation matched claim_id=c-shared-infer"]
    assert con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm").fetchone()[0] == 2


def test_reject_pending_rejects_ambiguous_chunk_id_without_archiving(con):
    from brainlayer.provenance_integration import _ensure_pending_user_confirm_table, reject_pending

    _ensure_pending_user_confirm_table(con)
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("c-shared-infer", "inferred system state", "assistant_text", "assistant", "2026-06-05T21:47:27Z"),
    )
    con.executemany(
        """
        INSERT INTO provenance_pending_user_confirm
        (id, entity, attribute, chunk_id, value, provenance_class, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "pending-arbitration",
                "controlLayer",
                "ARBITRATION",
                "c-shared-infer",
                "CONFIRMED_SYSTEM_STATE",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:47:27Z",
            ),
            (
                "pending-backend",
                "enrichment",
                "PRIMARY_BACKEND",
                "c-shared-infer",
                "Groq",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:48:27Z",
            ),
        ],
    )

    assert reject_pending(con, "c-shared-infer") is False
    assert con.execute("SELECT status FROM chunks WHERE id = 'c-shared-infer'").fetchone()[0] == "active"
    assert con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm").fetchone()[0] == 2


def test_reject_pending_deletes_all_pending_rows_for_archived_chunk(con):
    from brainlayer.provenance_integration import _ensure_pending_user_confirm_table, reject_pending

    _ensure_pending_user_confirm_table(con)
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("c-shared-infer", "inferred system state", "assistant_text", "assistant", "2026-06-05T21:47:27Z"),
    )
    con.executemany(
        """
        INSERT INTO provenance_pending_user_confirm
        (id, entity, attribute, chunk_id, value, provenance_class, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "pending-arbitration",
                "controlLayer",
                "ARBITRATION",
                "c-shared-infer",
                "CONFIRMED_SYSTEM_STATE",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:47:27Z",
            ),
            (
                "pending-backend",
                "enrichment",
                "PRIMARY_BACKEND",
                "c-shared-infer",
                "Groq",
                "AGENT-INFERENCE",
                "needs-direct-confirmation",
                "2026-06-05T21:48:27Z",
            ),
        ],
    )

    assert reject_pending(con, "pending-arbitration") is True
    assert con.execute("SELECT archived_at IS NOT NULL FROM chunks WHERE id = 'c-shared-infer'").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM provenance_pending_user_confirm").fetchone()[0] == 0


def test_provenance_sweep_drains_queue_and_supersedes_stale_lower_class(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-groq",
                "PRIMARY_BACKEND: Groq",
                "assistant_text",
                "assistant",
                "2026-03-26T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-gemini",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-groq",), ("c-gemini",)],
    )
    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-gemini")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.superseded_count == 1
    assert con.execute("SELECT COUNT(*) FROM provenance_resolve_queue").fetchone()[0] == 0
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-groq'").fetchone()) == (
        "superseded",
        "c-gemini",
    )


def test_provenance_sweep_keeps_unresolved_entity_queued(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "futureEntity", chunk_id="c-future")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.entities == ["futureEntity"]
    assert "No kg_entities row matched entity id/name/alias" in result.notes
    assert tuple(
        con.execute("SELECT entity, chunk_id FROM provenance_resolve_queue WHERE entity = 'futureEntity'").fetchone()
    ) == ("futureEntity", "c-future")


def test_provenance_sweep_bumps_unresolved_entity_retry_metadata(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "futureEntity", chunk_id="c-future")
    before = con.execute(
        "SELECT attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'futureEntity'"
    ).fetchone()

    sweep_provenance_queue(con)

    after = con.execute(
        "SELECT attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'futureEntity'"
    ).fetchone()
    assert after["attempts"] == before["attempts"] + 1
    assert after["updated_at"] > before["updated_at"]


def test_provenance_sweep_drops_ambiguous_entity_instead_of_requeueing_forever(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-control-duplicate', 'controlLayer')")
    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-control")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.entities == ["controlLayer"]
    assert result.notes == [
        "Ambiguous entity lookup for 'controlLayer' via name: e-control:controlLayer, e-control-duplicate:controlLayer"
    ]
    assert con.execute("SELECT COUNT(*) FROM provenance_resolve_queue WHERE entity = 'controlLayer'").fetchone()[0] == 0


def test_provenance_sweep_claims_rows_before_processing(con, monkeypatch):
    from brainlayer import provenance_integration
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-control")
    seen = {}

    def fake_resolve_entity_conflicts(store, entity, **kwargs):
        seen["queued_during_processing"] = store.execute(
            "SELECT 1 FROM provenance_resolve_queue WHERE entity = ?",
            (entity,),
        ).fetchone()
        return provenance_integration.ProvenanceConflictReport(
            entity=entity,
            entity_ids=["e-control"],
            resolutions={},
            dry_run=False,
        )

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", fake_resolve_entity_conflicts)

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert seen["queued_during_processing"] is None
    assert con.execute("SELECT COUNT(*) FROM provenance_resolve_queue").fetchone()[0] == 0


def test_provenance_sweep_claims_only_one_row_per_transaction(con, monkeypatch):
    from brainlayer import provenance_integration
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-control")
    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-enrichment")
    seen = {}

    def fake_resolve_entity_conflicts(store, entity, **kwargs):
        assert kwargs["commit"] is False
        if entity == "controlLayer":
            seen["sibling_still_queued"] = store.execute(
                "SELECT 1 FROM provenance_resolve_queue WHERE entity = 'enrichment'",
            ).fetchone()
        return provenance_integration.ProvenanceConflictReport(
            entity=entity,
            entity_ids=[f"e-{entity}"],
            resolutions={},
            dry_run=False,
        )

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", fake_resolve_entity_conflicts)

    result = sweep_provenance_queue(con, limit=1)

    assert result.swept == 1
    assert seen["sibling_still_queued"] is not None
    assert tuple(
        con.execute("SELECT entity, chunk_id FROM provenance_resolve_queue WHERE entity = 'enrichment'").fetchone()
    ) == ("enrichment", "c-enrichment")


def test_provenance_sweep_requeues_claimed_row_when_resolver_raises(con, monkeypatch):
    from brainlayer import provenance_integration
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-control")
    before = con.execute(
        "SELECT attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'controlLayer'"
    ).fetchone()

    def raise_busy(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", raise_busy)

    with pytest.raises(RuntimeError, match="database is locked"):
        sweep_provenance_queue(con)

    after = con.execute(
        "SELECT entity, chunk_id, attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'controlLayer'"
    ).fetchone()
    assert tuple(after)[:2] == ("controlLayer", "c-control")
    assert after["attempts"] == before["attempts"] + 1
    assert after["updated_at"] > before["updated_at"]


def test_provenance_sweep_restores_claimed_row_when_requeue_also_raises(con, monkeypatch):
    from brainlayer import provenance_integration
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-control")
    before = con.execute(
        "SELECT entity, chunk_id, attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'controlLayer'"
    ).fetchone()

    def raise_busy(*args, **kwargs):
        raise RuntimeError("database is locked")

    def raise_requeue(*args, **kwargs):
        raise RuntimeError("requeue failed")

    monkeypatch.setattr(provenance_integration, "resolve_entity_conflicts", raise_busy)
    monkeypatch.setattr(provenance_integration, "_requeue_claimed_provenance_row", raise_requeue)

    with pytest.raises(RuntimeError, match="database is locked"):
        sweep_provenance_queue(con)

    after = con.execute(
        "SELECT entity, chunk_id, attempts, updated_at FROM provenance_resolve_queue WHERE entity = 'controlLayer'"
    ).fetchone()
    assert tuple(after) == tuple(before)


def test_resolver_skips_writes_when_entity_lookup_is_ambiguous(con):
    from brainlayer.provenance_integration import resolve_entity_conflicts

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-control-duplicate', 'controlLayer')")

    result = resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    assert result.superseded_count == 0
    assert result.pending_confirm_count == 0
    assert result.notes == [
        "Ambiguous entity lookup for 'controlLayer' via name: e-control:controlLayer, e-control-duplicate:controlLayer"
    ]


def test_provenance_sweep_does_not_auto_supersede_personal_data(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-etan', 'Etan')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-health-old",
                "HEALTH_STATUS: recovering",
                "journal",
                "user",
                "2026-06-01T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
            (
                "c-health-new",
                "HEALTH_STATUS: recovered",
                "journal",
                "user",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-etan', ?)",
        [("c-health-old",), ("c-health-new",)],
    )
    enqueue_provenance_resolution(con, "Etan", chunk_id="c-health-new")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.superseded_count == 0
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-health-old'").fetchone()) == (
        "active",
        None,
    )


def test_provenance_sweep_does_not_auto_supersede_unstructured_tag_mentions(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-tag-old",
                "Legacy BrainLayer enrichment note",
                "assistant_text",
                "assistant",
                "2026-06-01T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-tag-new",
                "Current BrainLayer enrichment note",
                "user_message",
                "user",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, mention_type)
        VALUES ('e-control', ?, 'tag')
        """,
        [("c-tag-old",), ("c-tag-new",)],
    )
    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-tag-new")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.superseded_count == 0
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-tag-old'").fetchone()) == (
        "active",
        None,
    )


def test_provenance_sweep_does_not_treat_link_context_prose_as_fact_attribute(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-brain-store-link",
                "Brain store linked note",
                "note",
                "user",
                "2026-06-01T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
            (
                "c-promotion-link",
                "Promoted raw entity mention",
                "assistant_text",
                "assistant",
                "2026-06-09T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
        ],
    )
    con.executemany(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, context)
        VALUES ('e-control', ?, ?)
        """,
        [
            ("c-brain-store-link", "Stored via brain_store: note"),
            ("c-promotion-link", "raw_entities_json promotion: identity_tag"),
        ],
    )
    enqueue_provenance_resolution(con, "controlLayer", chunk_id="c-promotion-link")

    result = sweep_provenance_queue(con)

    assert result.swept == 1
    assert result.superseded_count == 0
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-promotion-link'").fetchone()) == (
        "active",
        None,
    )
    assert tuple(
        con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-brain-store-link'").fetchone()
    ) == (
        "active",
        None,
    )


def test_pending_reject_archives_inference_and_removes_queue_row(con):
    from brainlayer.provenance_integration import list_pending_confirm, reject_pending, resolve_entity_conflicts

    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            "c-infer",
            "ARBITRATION: CONTROLLAYER_DECIDES",
            "assistant_text",
            "assistant",
            "2026-06-05T21:47:27Z",
            "AGENT-INFERENCE",
        ),
    )
    con.execute("INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-control', 'c-infer')")
    resolve_entity_conflicts(con, "controlLayer", dry_run=False)

    pending = list_pending_confirm(con)
    assert len(pending) == 1
    assert pending[0]["chunk_id"] == "c-infer"

    assert reject_pending(con, "c-infer") is True

    assert list_pending_confirm(con) == []
    assert con.execute("SELECT archived_at IS NOT NULL FROM chunks WHERE id = 'c-infer'").fetchone()[0] == 1


def test_entity_authority_annotations_show_authoritative_and_superseded_values(con):
    from brainlayer.provenance_integration import (
        enqueue_provenance_resolution,
        get_entity_provenance_annotations,
        sweep_provenance_queue,
    )

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-groq",
                "PRIMARY_BACKEND: Groq",
                "assistant_text",
                "assistant",
                "2026-03-26T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-gemini",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-groq",), ("c-gemini",)],
    )
    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-gemini")
    sweep_provenance_queue(con)

    annotations = get_entity_provenance_annotations(con, "enrichment")

    assert annotations["PRIMARY_BACKEND"]["authoritative"]["value"] == "Gemini"
    assert annotations["PRIMARY_BACKEND"]["authoritative"]["provenance_class"] == "RAW-ETAN-DIRECT"
    assert annotations["PRIMARY_BACKEND"]["superseded"][0]["value"] == "Groq"


def test_generic_note_factual_chunk_can_be_superseded(con):
    from brainlayer.provenance_integration import enqueue_provenance_resolution, sweep_provenance_queue

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-note-old",
                "PRIMARY_BACKEND: Groq",
                "note",
                "user",
                "2026-03-26T00:00:00Z",
                "AGENT-PARAPHRASE",
            ),
            (
                "c-direct-new",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-note-old",), ("c-direct-new",)],
    )

    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-direct-new")
    sweep_provenance_queue(con)

    row = con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-note-old'").fetchone()
    assert tuple(row) == (
        "superseded",
        "c-direct-new",
    )


def test_manual_note_without_provenance_class_does_not_outrank_direct_user(con):
    from brainlayer.provenance_integration import (
        enqueue_provenance_resolution,
        list_pending_confirm,
        sweep_provenance_queue,
    )

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-manual-old",
                "PRIMARY_BACKEND: Groq",
                "note",
                None,
                "manual",
                "2026-03-26T00:00:00Z",
                None,
            ),
            (
                "c-direct-new",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "claude_code",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-manual-old",), ("c-direct-new",)],
    )

    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-direct-new")
    result = sweep_provenance_queue(con)

    assert result.superseded_count == 0
    pending = list_pending_confirm(con)
    assert len(pending) == 1
    assert pending[0]["chunk_id"] == "c-manual-old"
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-manual-old'").fetchone()) == (
        "active",
        None,
    )


def test_brainlayer_store_note_without_provenance_class_is_user_anchored(con):
    from brainlayer.provenance_integration import (
        enqueue_provenance_resolution,
        list_pending_confirm,
        sweep_provenance_queue,
    )

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, source_file, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-brain-store-old",
                "PRIMARY_BACKEND: Groq",
                "note",
                None,
                "manual",
                "brainlayer-store",
                "2026-03-26T00:00:00Z",
                None,
            ),
            (
                "c-direct-new",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "claude_code",
                "session.jsonl",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-brain-store-old",), ("c-direct-new",)],
    )

    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-direct-new")
    result = sweep_provenance_queue(con)

    assert result.superseded_count == 1
    assert list_pending_confirm(con) == []
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-brain-store-old'").fetchone()) == (
        "superseded",
        "c-direct-new",
    )


def test_queued_brain_store_note_without_provenance_class_is_user_anchored(con):
    from brainlayer.provenance_integration import (
        enqueue_provenance_resolution,
        list_pending_confirm,
        sweep_provenance_queue,
    )

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, source_file, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-brain-queue-old",
                "PRIMARY_BACKEND: Groq",
                "note",
                None,
                "manual",
                "brainlayer-queue",
                "2026-03-26T00:00:00Z",
                None,
            ),
            (
                "c-direct-new",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "claude_code",
                "session.jsonl",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-brain-queue-old",), ("c-direct-new",)],
    )

    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-direct-new")
    result = sweep_provenance_queue(con)

    assert result.superseded_count == 1
    assert list_pending_confirm(con) == []
    assert tuple(con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-brain-queue-old'").fetchone()) == (
        "superseded",
        "c-direct-new",
    )


def test_deferred_mcp_store_note_without_provenance_class_is_user_anchored(con):
    from brainlayer.provenance_integration import (
        enqueue_provenance_resolution,
        list_pending_confirm,
        sweep_provenance_queue,
    )

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-enrichment', 'enrichment')")
    con.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source TEXT")
    con.execute("ALTER TABLE chunks ADD COLUMN source_file TEXT")
    con.executemany(
        """
        INSERT INTO chunks (id, content, content_type, sender, source, source_file, created_at, provenance_class)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "c-brain-queue-mcp-old",
                "PRIMARY_BACKEND: Groq",
                "note",
                None,
                "mcp",
                "brainlayer-queue",
                "2026-03-26T00:00:00Z",
                None,
            ),
            (
                "c-direct-new",
                "PRIMARY_BACKEND: Gemini",
                "user_message",
                "user",
                "claude_code",
                "session.jsonl",
                "2026-06-09T00:00:00Z",
                "RAW-ETAN-DIRECT",
            ),
        ],
    )
    con.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id) VALUES ('e-enrichment', ?)",
        [("c-brain-queue-mcp-old",), ("c-direct-new",)],
    )

    enqueue_provenance_resolution(con, "enrichment", chunk_id="c-direct-new")
    result = sweep_provenance_queue(con)

    assert result.superseded_count == 1
    assert list_pending_confirm(con) == []
    assert tuple(
        con.execute("SELECT status, superseded_by FROM chunks WHERE id = 'c-brain-queue-mcp-old'").fetchone()
    ) == (
        "superseded",
        "c-direct-new",
    )


def test_deferred_mcp_store_enrichment_derives_direct_provenance():
    from brainlayer.enrichment_replay import _derive_chunk_provenance_class

    assert (
        _derive_chunk_provenance_class(
            {
                "content": "PRIMARY_BACKEND: Gemini",
                "content_type": "note",
                "sender": None,
                "source": "mcp",
                "source_file": "brainlayer-queue",
            }
        )
        == "RAW-ETAN-DIRECT"
    )


def test_entity_lookup_prefers_exact_id_before_exact_name_collision(con):
    from brainlayer.provenance_integration import _entity_ids

    con.execute("INSERT INTO kg_entities (id, name) VALUES ('controllayer', 'Control Layer ID')")
    con.execute("INSERT INTO kg_entities (id, name) VALUES ('e-control-name', 'controlLayer')")

    entity_ids, canonical_name = _entity_ids(con, "controllayer")

    assert entity_ids == ["controllayer"]
    assert canonical_name == "Control Layer ID"


def test_derive_chunk_provenance_class_tolerates_null_content():
    from brainlayer.enrichment_replay import _derive_chunk_provenance_class

    assert (
        _derive_chunk_provenance_class(
            {
                "content": None,
                "content_type": "assistant_text",
                "sender": "assistant",
            }
        )
        == "AGENT-INFERENCE"
    )
