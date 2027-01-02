from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from brainlayer.chunk_origin import CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT
from brainlayer.mcp.search_handler import _brain_search, _exact_chunk_lookup_result


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_query_bypasses_hybrid_search(monkeypatch):
    """Free-text chunk IDs should short-circuit to an exact chunk lookup."""
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "orchestrator")
    chunk_id = "brainbar-ddf12232"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "VoiceBar follow-up note about search recall regression",
        "source_file": "docs/repro.md",
        "project": "brainlayer",
        "content_type": "note",
        "importance": 9,
        "created_at": "2026-04-30T09:15:00Z",
        "summary": "Search recall regression repro",
        "tags": '["fts", "regression"]',
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("exact chunk-id query should bypass hybrid search")),
        ),
    ):
        result = await _brain_search(query=chunk_id, detail="compact")

    _, structured = result
    assert structured["total"] == 1
    assert structured["results"][0]["chunk_id"] == chunk_id
    assert structured["results"][0]["project"] == "brainlayer"
    assert structured["results"][0]["summary"] == "Search recall regression repro"


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_default_worker_hides_missing_project(monkeypatch):
    """Default worker scope must not expose null-project exact chunk hits."""
    chunk_id = "brainbar-nullproj01"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "Chunk without project metadata",
        "source_file": "docs/repro.md",
        "project": None,
        "content_type": "note",
        "importance": 3,
        "created_at": "2026-04-30T09:15:00Z",
        "summary": "Null project repro",
        "tags": '["fts"]',
    }
    monkeypatch.delenv("BRAINLAYER_CONSUMER", raising=False)

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("exact chunk-id query should bypass hybrid search")),
        ),
    ):
        _, structured = await _brain_search(query=chunk_id, detail="compact")

    assert structured["results"] == []


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_orchestrator_defaults_missing_project_to_unknown(monkeypatch):
    """Orchestrator scope keeps compact results stable when project is null."""
    chunk_id = "brainbar-nullproj01"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "Chunk without project metadata",
        "source_file": "docs/repro.md",
        "project": None,
        "content_type": "note",
        "importance": 3,
        "created_at": "2026-04-30T09:15:00Z",
        "summary": "Null project repro",
        "tags": '["fts"]',
    }
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "orchestrator")

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("exact chunk-id query should bypass hybrid search")),
        ),
    ):
        _, structured = await _brain_search(query=chunk_id, detail="compact")

    assert structured["results"][0]["project"] == "unknown"


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_treats_source_all_as_unfiltered(monkeypatch):
    """BrainBar forwards source='all'; exact chunk-id lookup must still short-circuit."""
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "orchestrator")
    chunk_id = "brainbar-sourceall01"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "Exact chunk content reachable when source all is unfiltered",
        "source_file": "docs/repro.md",
        "project": "brainlayer",
        "content_type": "note",
        "importance": 8,
        "created_at": "2026-05-18T09:15:00Z",
        "summary": "Source all exact lookup repro",
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("source='all' exact chunk-id query should bypass hybrid search")),
        ),
    ):
        _, structured = await _brain_search(query=chunk_id, source="all", detail="compact")

    assert structured["total"] == 1
    assert structured["results"][0]["chunk_id"] == chunk_id


@pytest.mark.asyncio
async def test_brain_search_exact_checkpoint_chunk_id_returns_empty_without_fallback():
    """Default exact chunk-id lookup must not leak checkpoint chunks via fallback search."""
    chunk_id = "brainbar-checkpt01"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "[PreCompact checkpoint]\nCurrent task: hidden from default search",
        "source_file": "watcher.jsonl",
        "project": "brainlayer",
        "content_type": "assistant_text",
        "created_at": "2026-05-16T09:15:00Z",
        "chunk_origin": CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT,
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("excluded checkpoint chunk-id query should not fall back")),
        ),
    ):
        content, structured = await _brain_search(query=chunk_id, detail="compact")

    assert "No results found." in content[0].text
    assert structured == {"query": chunk_id, "total": 0, "results": []}


def test_exact_chunk_lookup_skips_lifecycle_managed_chunks():
    """Exact chunk lookup must respect default lifecycle filtering."""
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": "brainbar-archived01",
        "content": "Archived chunk",
        "project": "brainlayer",
        "archived_at": "2026-04-30T09:15:00Z",
    }

    _, structured = _exact_chunk_lookup_result("brainbar-archived01", mock_store, "compact")
    assert structured["total"] == 0


def test_exact_chunk_lookup_defers_when_unhandled_filters_are_active():
    """Exact lookup should fall through so the normal search path can evaluate filters."""
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": "brainbar-filter01",
        "content": "Filterable chunk",
        "project": "brainlayer",
        "source": "claude_code",
        "intent": "decision",
        "tags": '["correction:factual"]',
    }

    result = _exact_chunk_lookup_result("brainbar-filter01", mock_store, "compact", source="claude_code")

    assert result is None


def test_exact_chunk_lookup_skips_status_archived_chunks():
    """Exact chunk lookup must also respect status-only soft deletes."""
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": "brainbar-status01",
        "content": "Status archived chunk",
        "project": "brainlayer",
        "status": "archived",
    }

    assert _exact_chunk_lookup_result("brainbar-status01", mock_store, "compact") is None


@pytest.mark.asyncio
async def test_brain_search_chunk_id_context_routing_wins_over_exact_lookup(monkeypatch):
    """Explicit chunk_id context expansion should run before exact-id short-circuiting."""
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "worker")
    chunk_id = "brainbar-ddf12232"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "Exact chunk content",
        "source_file": "docs/repro.md",
        "project": "brainlayer",
        "created_at": "2026-04-30T09:15:00Z",
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch("brainlayer.mcp.search_handler._context", new=AsyncMock(return_value=["context window"])) as context_mock,
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("chunk_id routing should bypass hybrid search")),
        ),
    ):
        result = await _brain_search(query=chunk_id, chunk_id=chunk_id, project="brainlayer", detail="compact")

    assert result == ["context window"]
    context_mock.assert_awaited_once_with(
        chunk_id=chunk_id,
        before=3,
        after=3,
        include_checkpoints=False,
        include_audit=False,
        consumer_scope=ANY,
    )


@pytest.mark.asyncio
async def test_brain_search_chunk_id_context_blocks_audit_recursion_by_default(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "worker")
    chunk_id = "rt-33abe108-recursive"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": 'MCP BrainLayer Memory: Invalid JSON-RPC message: {"jsonrpc":"2.0"}',
        "source_file": "session.jsonl",
        "project": "brainlayer",
        "tags": '["correction:factual", "auto-detected"]',
        "created_at": "2026-05-16T09:15:00Z",
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._context",
            new=AsyncMock(side_effect=AssertionError("audit-recursive chunk_id must not route to context")),
        ),
    ):
        content, structured = await _brain_search(
            query="ignored", chunk_id=chunk_id, project="brainlayer", detail="compact"
        )

    assert "No results found." in content[0].text
    assert structured == {"query": "ignored", "total": 0, "results": []}


@pytest.mark.asyncio
async def test_brain_search_chunk_id_context_allows_audit_when_requested(monkeypatch):
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "worker")
    chunk_id = "rt-33abe108-recursive"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": 'MCP BrainLayer Memory: Invalid JSON-RPC message: {"jsonrpc":"2.0"}',
        "source_file": "session.jsonl",
        "project": "brainlayer",
        "tags": '["correction:factual", "auto-detected"]',
        "created_at": "2026-05-16T09:15:00Z",
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch("brainlayer.mcp.search_handler._context", new=AsyncMock(return_value=["context window"])) as context_mock,
    ):
        result = await _brain_search(
            query="ignored",
            chunk_id=chunk_id,
            project="brainlayer",
            detail="compact",
            include_audit=True,
        )

    assert result == ["context window"]
    context_mock.assert_awaited_once_with(
        chunk_id=chunk_id,
        before=3,
        after=3,
        include_checkpoints=False,
        include_audit=True,
        consumer_scope=ANY,
    )


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_respects_project_scope():
    """Exact chunk-id bypass must not leak chunks outside the active project scope."""
    chunk_id = "brainbar-ddf12232"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": chunk_id,
        "content": "VoiceBar follow-up note about search recall regression",
        "source_file": "docs/repro.md",
        "project": "voicelayer",
        "content_type": "note",
        "importance": 9,
        "created_at": "2026-04-30T09:15:00Z",
        "summary": "Search recall regression repro",
        "tags": '["fts", "regression"]',
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(return_value=(["fallback"], {"total": 0, "results": []})),
        ) as search_mock,
    ):
        result = await _brain_search(query=chunk_id, project="brainlayer", detail="compact")

    _, structured = result
    assert structured["total"] == 0
    search_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_brain_search_exact_chunk_id_resolves_recent_alias(monkeypatch):
    """Old duplicate chunk IDs should resolve through chunk_id_alias during grace period."""
    monkeypatch.setenv("BRAINLAYER_CONSUMER", "orchestrator")
    old_chunk_id = "brainbar-olddup01"
    canonical_id = "brainbar-canon01"
    mock_store = MagicMock()
    mock_store.get_chunk.return_value = {
        "id": canonical_id,
        "content": "Canonical duplicate cluster content",
        "source_file": "docs/repro.md",
        "project": "brainlayer",
        "content_type": "note",
        "importance": 8,
        "created_at": "2026-05-16T09:15:00Z",
        "summary": "Canonical duplicate",
        "tags": '["dedupe"]',
    }

    with (
        patch("brainlayer.mcp.search_handler._get_vector_store", return_value=mock_store),
        patch(
            "brainlayer.mcp.search_handler._search",
            new=AsyncMock(side_effect=AssertionError("alias chunk-id query should bypass hybrid search")),
        ),
    ):
        _, structured = await _brain_search(query=old_chunk_id, detail="compact")

    mock_store.get_chunk.assert_called_once_with(old_chunk_id)
    assert structured["total"] == 1
    assert structured["results"][0]["chunk_id"] == canonical_id


@pytest.fixture
def note_store(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    from brainlayer.vector_store import VectorStore

    model = MagicMock()
    model.embed_query.return_value = None  # Exercise ranked FTS without loading an embedding model.
    monkeypatch.setattr("brainlayer.mcp.search_handler._get_embedding_model", lambda: model)
    monkeypatch.setattr("brainlayer.mcp.search_handler._helper_route_enabled", lambda: False)
    with VectorStore(tmp_path / "notes.db") as store:
        monkeypatch.setattr("brainlayer.mcp.search_handler._get_vector_store", lambda: store)
        store.conn.executemany(
            """INSERT INTO chunks (id, content, metadata, source_file, project, content_type,
                                   char_count, source, tags, source_class, created_at)
               VALUES (?, 'private needle', '{}', 'fixture.jsonl', 'p', 'note', 14, 'mcp', ?, ?, '2025-12-20')""",
            [
                ("public-note", '["a_b"]', None),
                ("decoy-note", '["axb"]', "cli-agent"),
                ("desktop-note", '["a_b"]', "desktop"),
                ("thinking-note", '["a_b"]', "agent-thinking"),
                ("worker-note", '["a_b"]', "brain-worker"),
            ],
        )
        yield store


@pytest.mark.asyncio
@pytest.mark.parametrize("note", ["desktop-note", "thinking-note", "worker-note"])
async def test_exact_search_keeps_hidden_classes_out(note_store, note):
    text, answer = await _brain_search(query=note, consumer="orchestrator", detail="full", allow_helper_route=False)
    assert answer["results"] == []
    assert "private needle" not in text[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("path,expected", [("unrelated.py", 0), ("a_b_.py", 0), ("a%.py", 0), (r"DIR\a_b%", 1)])
async def test_dated_exact_search_filters_literal_file(note_store, path, expected):
    note_store.conn.execute("UPDATE chunks SET source_file = ? WHERE id = 'public-note'", (r"dir\a_b%.py",))
    _, answer = await _brain_search(
        query="public-note",
        consumer="orchestrator",
        file_path=path,
        date_from="2025-12-19",
        date_to="2025-12-21",
        allow_helper_route=False,
    )
    assert [item["chunk_id"] for item in answer["results"]] == ["public-note"] * expected


@pytest.mark.asyncio
async def test_exact_search_requires_literal_tag_membership(note_store):
    for note, count in [("public-note", 1), ("decoy-note", 0)]:
        _, answer = await _brain_search(query=note, consumer="orchestrator", tag="a_b", allow_helper_route=False)
        assert answer["total"] == count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters", [{"tag": "missing"}, {"date_from": "2026-12-20"}, {"importance_min": 10}, {"project": "other"}]
)
async def test_context_refuses_unsupported_search_filters(note_store, filters):
    answer = await _brain_search(
        query="", chunk_id="public-note", consumer="orchestrator", allow_helper_route=False, **filters
    )
    assert getattr(answer, "is_error", False), answer
    assert "chunk_id" in answer.content[0].text
    assert next(iter(filters)) in answer.content[0].text
    assert "private needle" not in answer.content[0].text


@pytest.mark.asyncio
async def test_explicit_context_still_opens_hidden_note(note_store):
    text = await _brain_search(query="", chunk_id="desktop-note", consumer="orchestrator", allow_helper_route=False)
    assert "private needle" in text[0].text


@pytest.mark.asyncio
async def test_retired_note_absent_from_id_and_word_search(note_store):
    note_store.conn.execute("UPDATE chunks SET invalid_at = '2026-01-01' WHERE id = 'public-note'")
    for query in ["public-note", "needle"]:
        _, answer = await _brain_search(query=query, consumer="orchestrator", detail="full", allow_helper_route=False)
        ids = {row["chunk_id"] for row in answer["results"]}
        assert "public-note" not in ids
        if query == "needle":
            assert ids == {"decoy-note"}


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["orchestrator", "coach"])
async def test_tool_context_preserves_caller_project_only(note_store, monkeypatch, role):
    from brainlayer.mcp.tools import call_tool

    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: "auto-project")
    note_store.conn.execute("UPDATE chunks SET project='personal' WHERE id='public-note'")
    args = {"query": "x", "chunk_id": "public-note", "consumer": role}
    result = await call_tool("brain_search", {**args, "project": "other"})
    assert result.is_error and "project" in result.content[0].text
    result = await call_tool("brain_search", args)
    assert "private needle" in result[0].text


@pytest.mark.asyncio
async def test_tool_context_accepts_only_filters_that_do_not_restrict_notes(note_store):
    from brainlayer.mcp.tools import call_tool

    args = {"query": "x", "chunk_id": "public-note", "consumer": "orchestrator"}
    for filters in ({"importance_min": 0}, {"source": "claude_code"}):
        result = await call_tool("brain_search", {**args, **filters})
        assert result.is_error and next(iter(filters)) in result.content[0].text
    result = await call_tool("brain_search", {**args, "source": "all", "tag": ""})
    assert "private needle" in result[0].text


@pytest.mark.asyncio
async def test_hidden_id_falls_through_to_visible_mentions(note_store):
    note_store.conn.execute("UPDATE chunks SET content='see desktop-note for the plan' WHERE id='public-note'")
    _, answer = await _brain_search(query="desktop-note", consumer="orchestrator")
    assert [row["chunk_id"] for row in answer["results"]] == ["public-note"]


@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["archived_at", "superseded_by", "aggregated_into", "invalid_at"])
async def test_entity_card_uses_search_visibility_before_limit(note_store, retirement):
    from brainlayer.mcp.search_handler import _kg_facts_sql

    note_store.conn.execute("UPDATE chunks SET content='Zephyrine public needle' WHERE id='public-note'")
    value = "2026-01-01" if retirement.endswith("_at") else "public-note"
    note_store.conn.execute(f"UPDATE chunks SET {retirement}=? WHERE id='decoy-note'", (value,))
    note_store.upsert_entity("e1", "project", "Zephyrine")
    note_store.upsert_entity("e2", "tool", "Quillon")
    note_store.link_entity_chunk("e1", "public-note")
    sources = ["desktop-note", "worker-note", "thinking-note", "decoy-note"] * 5 + ["public-note", None]
    for i, source in enumerate(sources):
        note_store.add_relation(
            f"r{i}",
            "e1",
            "e2",
            f"uses{i}",
            {"description": source or "unsourced"},
            confidence=1.0 if i < 20 else 0.5,
            source_chunk_id=source,
        )

    _, answer = await _brain_search(query="Zephyrine", consumer="orchestrator")
    assert {fact["description"] for fact in answer["facts"]} == {"public-note", "unsourced"}
    facts = _kg_facts_sql(
        note_store,
        "Zephyrine",
        include_hidden_source_classes=True,
        include_archived=True,
        include_checkpoints=True,
        include_audit=True,
    )
    expected = {"desktop-note", "thinking-note", "public-note", "unsourced"}
    if retirement != "invalid_at":
        expected.add("decoy-note")
    assert {fact["description"] for fact in facts} == expected


def test_entity_card_follows_visible_duplicate_only_while_kept_note_is_current(note_store):
    from brainlayer.dedupe import merge_duplicate_chunk
    from brainlayer.mcp.search_handler import _kg_facts_sql

    note_store.upsert_entity("e1", "project", "Zephyrine")
    note_store.upsert_entity("e2", "tool", "Quillon")
    for i, source in enumerate(["decoy-note", "desktop-note", "worker-note", "thinking-note"]):
        note_store.add_relation(
            f"r{i}", "e1", "e2", f"uses{i}", {"description": source}, confidence=1.0, source_chunk_id=source
        )
        merge_duplicate_chunk(
            note_store.conn,
            canonical_id="public-note",
            duplicate_id=source,
            incoming={"content": "private needle"},
            mechanism="sha256",
            hamming_distance_value=None,
            archive_existing_duplicate=True,
        )

    def descriptions(**options):
        return {fact["description"] for fact in _kg_facts_sql(note_store, "Zephyrine", **options)}

    assert descriptions() == {"decoy-note"}
    note_store.conn.execute("UPDATE chunks SET archived_at='2026-01-01' WHERE id='public-note'")
    assert descriptions() == set()
    assert descriptions(include_archived=True) == {"decoy-note"}
    note_store.conn.execute("UPDATE chunks SET archived_at=NULL WHERE id='public-note'")
    note_store.conn.execute("UPDATE chunks SET invalid_at='2026-01-01' WHERE id='decoy-note'")
    assert descriptions() == descriptions(include_archived=True) == set()

    # Older stores have no alias table. Direct evidence must still resolve.
    note_store.conn.execute("ALTER TABLE chunk_id_alias RENAME TO unused_aliases")
    note_store.add_relation("direct", "e1", "e2", "owns", {"description": "direct"}, source_chunk_id="public-note")
    assert descriptions() == {"direct"}


def test_native_fact_visibility_matches_default_card(note_store):
    from pathlib import Path

    from brainlayer.mcp.search_handler import _kg_facts_sql

    fixture = Path(__file__).resolve().parents[1] / "brain-bar/Tests/BrainBarTests/Fixtures/native-facts.sql"
    note_store.conn.execute(fixture.read_text())
    for count in (0, 25):
        for i in range(count):
            note_store.add_relation(f"crowd{i}", "p", "q", f"omit_{i}", confidence=1.0, source_chunk_id="private")
        facts = _kg_facts_sql(note_store, "Zephyrine", entity_id="p")
        assert {fact["relation"] for fact in facts} == {"show_direct", "show_kept", "show_none"}
