"""Phase 3: Brain Digest + Brain Entity tests."""

from typing import List
from unittest.mock import MagicMock

from brainlayer.vector_store import VectorStore
from tests.retirement_helpers import forbid_enrichment_controller


def _dummy_embed(text):  # noqa: ARG001
    """Dummy embedding function for tests."""
    return [0.1] * 1024


def _insert_chunks(
    store: VectorStore, ids: List[str], documents: List[str], metadatas: List[dict], embeddings: List[list]
) -> None:
    """Helper to insert test chunks using upsert_chunks API."""
    chunks = []
    for cid, doc, meta in zip(ids, documents, metadatas):
        chunks.append(
            {
                "id": cid,
                "content": doc,
                "metadata": meta,
                "source_file": meta.get("source_file", "test.jsonl"),
                "project": meta.get("project"),
                "content_type": meta.get("content_type", "user_message"),
                "char_count": len(doc),
                "source": meta.get("source", "claude_code"),
            }
        )
    store.upsert_chunks(chunks, embeddings)


# --- Task 1: Schema — user_verified column ---


def test_user_verified_column_on_kg_entities(tmp_path):
    """kg_entities has user_verified column."""
    store = VectorStore(tmp_path / "test.db")
    cursor = store.conn.cursor()
    cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_entities)")}
    assert "user_verified" in cols


def test_user_verified_column_on_kg_relations(tmp_path):
    """kg_relations has user_verified column."""
    store = VectorStore(tmp_path / "test.db")
    cursor = store.conn.cursor()
    cols = {row[1] for row in cursor.execute("PRAGMA table_info(kg_relations)")}
    assert "user_verified" in cols


def test_user_verified_defaults_to_false(tmp_path):
    """user_verified defaults to 0 (false) on new entities."""
    store = VectorStore(tmp_path / "test.db")
    eid = store.upsert_entity("test-ent-1", "person", "Test Person")
    cursor = store.conn.cursor()
    row = list(cursor.execute("SELECT user_verified FROM kg_entities WHERE id = ?", [eid]))[0]
    assert row[0] == 0


# --- Task 2: Digest pipeline ---


def test_digest_content_returns_structured_result(tmp_path):
    """digest_content returns DigestResult with entities and sentiment."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="Etan met with Person Alpha to discuss the Domica project. They decided to use React Native.",
        store=store,
        embed_fn=dummy_embed,
        title="Meeting notes",
        project="domica",
        participants=["Etan Heyman", "Person Alpha"],
    )

    assert result["digest_id"] is not None
    assert result["summary"] != ""
    assert isinstance(result["entities"], list)
    assert isinstance(result["relations"], list)
    assert isinstance(result["sentiment"], dict)
    assert "label" in result["sentiment"]
    assert isinstance(result["stats"], dict)
    assert result["stats"]["entities_found"] >= 0


def test_digest_content_creates_chunk(tmp_path):
    """digest_content stores a new chunk in the DB."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="Some meeting notes about testing.",
        store=store,
        embed_fn=dummy_embed,
    )

    # Verify chunk exists
    cursor = store.conn.cursor()
    row = list(cursor.execute("SELECT id, source, content_type FROM chunks WHERE id = ?", [result["digest_id"]]))
    assert len(row) == 1
    assert row[0][1] == "digest"
    assert row[0][2] == "user_message"


def test_digest_content_extracts_entities(tmp_path):
    """digest_content extracts entities from seed list."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="Etan Heyman discussed brainlayer architecture with Person Alpha at Cantaloupe AI.",
        store=store,
        embed_fn=dummy_embed,
        participants=["Etan Heyman", "Person Alpha"],
    )

    entity_names = [e["name"] for e in result["entities"]]
    # At least seed entities should be found
    assert any("Etan" in n for n in entity_names) or any("Dor" in n for n in entity_names)


def test_brain_digest_retired_ner_persists_seed_people_for_lookup(tmp_path, monkeypatch):
    """Local participant seeds persist with evidence and no implicit model call."""
    from brainlayer.pipeline.digest import digest_content, entity_lookup

    forbid_enrichment_controller(monkeypatch)

    store = VectorStore(tmp_path / "test.db")
    content = (
        "PEOPLE-ROLES: Person Alpha owns operations, Person Beta handles product strategy, "
        "and Person Gamma advises engineering."
    )

    result = digest_content(
        content=content,
        store=store,
        embed_fn=_dummy_embed,
        project="kg-regression",
        participants=["Person Alpha", "Person Beta", "Person Gamma"],
        faceted_enrich_fn=lambda **kw: {"status": "skipped"},
    )

    assert result["stats"]["entities_found"] >= 3
    found = entity_lookup("Person Alpha", store, _dummy_embed, entity_type="person")
    assert found is not None
    assert found["name"] == "Person Alpha"
    assert found["evidence"]


def test_digest_content_applies_sentiment(tmp_path):
    """digest_content includes sentiment analysis."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="This is amazing! Everything works perfectly!",
        store=store,
        embed_fn=dummy_embed,
    )

    assert result["sentiment"]["label"] == "positive"
    assert result["sentiment"]["score"] > 0


def test_digest_content_confidence_tiers(tmp_path):
    """Entities are categorized by confidence tier in stats."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="Etan Heyman works at Cantaloupe AI on the brainlayer project.",
        store=store,
        embed_fn=dummy_embed,
        participants=["Etan Heyman"],
    )

    stats = result["stats"]
    assert "high_confidence" in stats
    assert "needs_review" in stats


def test_digest_content_empty_raises(tmp_path):
    """Empty content raises ValueError."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    import pytest

    with pytest.raises(ValueError, match="content must be non-empty"):
        digest_content(content="", store=store, embed_fn=dummy_embed)


def test_digest_extracts_action_items(tmp_path):
    """digest_content extracts action items from content."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = digest_content(
        content="Action items: 1. Send the proposal to Rina by Friday. 2. Schedule a follow-up meeting with Dor.",
        store=store,
        embed_fn=dummy_embed,
    )

    assert isinstance(result["action_items"], list)
    assert isinstance(result["decisions"], list)
    assert isinstance(result["questions"], list)


def test_brain_digest_retired_callback_keeps_new_enrichment_fields_empty(tmp_path):
    """Digest compatibility callbacks cannot generate model metadata anymore."""
    from brainlayer.pipeline.digest import digest_content

    store = VectorStore(tmp_path / "test.db")

    fake_faceted_enrich = MagicMock(side_effect=AssertionError("retired callback was invoked"))

    result = digest_content(
        content="We decided BrainLayer digest should preserve local extraction.",
        store=store,
        embed_fn=_dummy_embed,
        project="brainlayer",
        faceted_enrich_fn=fake_faceted_enrich,
    )

    assert result["tags"] == []
    assert result["enrichment"]["status"] == "retired"
    fake_faceted_enrich.assert_not_called()

    cursor = store.conn.cursor()
    row = list(
        cursor.execute(
            "SELECT tags, intent, summary, enriched_at FROM chunks WHERE id = ?",
            [result["digest_id"]],
        )
    )[0]

    assert row == (None, None, None, None)


# --- Task 3: brain_digest MCP tool schema ---


def test_brain_digest_tool_exists():
    """brain_digest tool is registered in the full MCP profile."""

    from brainlayer.mcp import _full_tool_definitions

    tools = _full_tool_definitions()
    tool_names = [t.name for t in tools]
    assert "brain_digest" in tool_names


def test_brain_digest_schema_has_required_fields():
    """brain_digest tool exposes digest fields and local mode controls."""
    from brainlayer.mcp import _full_tool_definitions

    tools = _full_tool_definitions()
    digest = next(t for t in tools if t.name == "brain_digest")
    props = digest.input_schema.get("properties", {})
    assert "content" in props
    assert "title" in props
    assert "participants" in props
    assert "mode" in props
    assert props["mode"]["enum"] == ["digest", "connect"]
    assert "limit" not in props


def test_brain_digest_description_teaches_routing():
    """brain_digest description explains when to use it and how it differs from brain_store."""
    from brainlayer.mcp import _full_tool_definitions

    tools = _full_tool_definitions()
    digest = next(t for t in tools if t.name == "brain_digest")
    desc = digest.description.lower()

    assert "brain_store" in desc
    assert "large" in desc  # "large text content"
    assert "entities" in desc
    assert "knowledge graph" in desc
    assert "digest" in desc
    assert "connect" in desc
    assert "enrich" not in desc


# --- Task 4: brain_entity MCP tool ---


def test_brain_entity_tool_exists():
    """brain_entity tool is registered in the full MCP profile."""

    from brainlayer.mcp import _full_tool_definitions

    tools = _full_tool_definitions()
    tool_names = [t.name for t in tools]
    assert "brain_entity" in tool_names


def test_brain_entity_schema():
    """brain_entity keeps query in properties even when optional."""
    from brainlayer.mcp import _full_tool_definitions

    tools = _full_tool_definitions()
    entity_tool = next(t for t in tools if t.name == "brain_entity")
    props = entity_tool.input_schema.get("properties", {})
    assert "query" in props


def test_entity_lookup_returns_structured_data(tmp_path):
    """_entity_lookup returns entity with relations and evidence."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    # Create an entity with a chunk
    eid = store.upsert_entity("person-etan", "person", "Etan Heyman", embedding=dummy_embed("Etan Heyman"))
    _insert_chunks(
        store,
        ["c1"],
        ["Etan discussed brainlayer"],
        [{"source_file": "t.jsonl", "project": "test"}],
        [dummy_embed("test")],
    )
    store.link_entity_chunk(eid, "c1", relevance=0.9, context="discussed brainlayer")

    result = entity_lookup("Etan", store, dummy_embed)
    assert result is not None
    assert result["name"] == "Etan Heyman"
    assert result["entity_type"] == "person"
    assert isinstance(result["relations"], list)
    assert isinstance(result["evidence"], list)
    assert len(result["evidence"]) >= 1


def test_entity_lookup_returns_aggregated_facts_from_linked_chunks(tmp_path):
    """brain_entity includes deterministic fact frequencies from linked chunks."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    eid = store.upsert_entity("project-brainlayer", "project", "BrainLayer", embedding=dummy_embed("BrainLayer"))
    _insert_chunks(
        store,
        ["bl-fact-1", "bl-fact-2"],
        [
            "BrainLayer stores durable memory for the golems ecosystem.",
            "BrainLayer stores durable memory and indexes memories for recall.",
        ],
        [
            {"source_file": "t.jsonl", "project": "brainlayer"},
            {"source_file": "t.jsonl", "project": "brainlayer"},
        ],
        [dummy_embed("fact1"), dummy_embed("fact2")],
    )
    store.update_enrichment(
        "bl-fact-1",
        key_facts=["BrainLayer stores durable memory.", "BrainLayer uses SQLite."],
        summary="BrainLayer stores durable memory.",
    )
    store.update_enrichment(
        "bl-fact-2",
        key_facts=["BrainLayer stores durable memory."],
        summary="BrainLayer indexes memories for recall.",
    )
    store.link_entity_chunk(eid, "bl-fact-1", relevance=0.9, context="durable memory")
    store.link_entity_chunk(eid, "bl-fact-2", relevance=0.8, context="durable memory")

    result = entity_lookup("BrainLayer", store, dummy_embed, entity_type="project")

    assert result is not None
    facts = result["facts"]
    assert facts[0]["fact_text"] == "BrainLayer stores durable memory."
    assert facts[0]["frequency"] == 2
    assert set(facts[0]["provenance_chunk_ids"]) == {"bl-fact-1", "bl-fact-2"}


def test_entity_lookup_uses_summary_when_key_facts_normalize_empty(tmp_path):
    """Empty key_facts do not block summary fallback for entity facts."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    eid = store.upsert_entity("project-brainlayer", "project", "BrainLayer", embedding=dummy_embed("BrainLayer"))
    _insert_chunks(
        store,
        ["bl-summary-fallback"],
        ["BrainLayer summary should become the fact when key facts are empty."],
        [{"source_file": "t.jsonl", "project": "brainlayer"}],
        [dummy_embed("summary fallback")],
    )
    store.update_enrichment(
        "bl-summary-fallback",
        key_facts=["   "],
        summary="BrainLayer summarizes linked chunks into facts.",
    )
    store.link_entity_chunk(eid, "bl-summary-fallback", relevance=0.9, context="summary fallback")

    result = entity_lookup("BrainLayer", store, dummy_embed, entity_type="project")

    assert result is not None
    assert result["facts"][0]["fact_text"] == "BrainLayer summarizes linked chunks into facts."
    assert result["facts"][0]["frequency"] == 1


def test_brain_entity_handler_surfaces_persisted_entity_facts(tmp_path, monkeypatch):
    """brain_entity output includes persisted entity_facts with frequency."""
    import asyncio

    from brainlayer.mcp.entity_handler import _brain_entity
    from brainlayer.pipeline import digest as digest_module

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    eid = store.upsert_entity("project-brainlayer", "project", "BrainLayer", embedding=dummy_embed("BrainLayer"))
    _insert_chunks(
        store,
        ["bl-handler-1", "bl-handler-2"],
        [
            "BrainLayer stores durable memory for the golems ecosystem.",
            "BrainLayer stores durable memory and indexes memories for recall.",
        ],
        [
            {"source_file": "t.jsonl", "project": "brainlayer"},
            {"source_file": "t.jsonl", "project": "brainlayer"},
        ],
        [dummy_embed("handler fact 1"), dummy_embed("handler fact 2")],
    )
    store.update_enrichment(
        "bl-handler-1",
        key_facts=["BrainLayer stores durable memory."],
        summary="BrainLayer stores durable memory.",
    )
    store.update_enrichment(
        "bl-handler-2",
        key_facts=["BrainLayer stores durable memory."],
        summary="BrainLayer stores durable memory.",
    )
    store.link_entity_chunk(eid, "bl-handler-1", relevance=0.9, context="durable memory")
    store.link_entity_chunk(eid, "bl-handler-2", relevance=0.8, context="durable memory")
    store.refresh_entity_facts(eid)

    class DummyModel:
        def embed_query(self, text: str) -> list[float]:  # noqa: ARG002
            return dummy_embed(text)

    def entity_lookup_without_facts(*args, **kwargs):  # noqa: ARG001
        return {
            "id": eid,
            "name": "BrainLayer",
            "entity_type": "project",
            "description": "",
            "metadata": {},
            "relations": [],
            "evidence": [],
        }

    monkeypatch.setattr("brainlayer.mcp.entity_handler._get_vector_store", lambda: store)
    monkeypatch.setattr("brainlayer.mcp.entity_handler._get_embedding_model", lambda: DummyModel())
    monkeypatch.setattr(digest_module, "entity_lookup", entity_lookup_without_facts)

    result = asyncio.run(_brain_entity("BrainLayer", entity_type="project"))

    assert "- BrainLayer stores durable memory. (x2)" in result.content[0].text


def _entity_lines(store, monkeypatch, name, entity_type=None):
    import asyncio
    from types import SimpleNamespace

    from brainlayer.mcp import entity_handler

    monkeypatch.setattr(entity_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(entity_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=_dummy_embed))
    result = asyncio.run(entity_handler._brain_entity(name, entity_type=entity_type))
    assert not result.is_error
    return result.content[0].text.splitlines()


def test_entity_handler_relation_expiry_both_directions(tmp_path, monkeypatch):
    store = VectorStore(tmp_path / "edges.db")
    hub = store.upsert_entity("hub", "project", "Indigo Hub", embedding=_dummy_embed("hub"))
    for edge in ("Old Out", "Old In", "New Out", "New In"):
        peer = store.upsert_entity(edge, "project", edge, embedding=_dummy_embed(edge))
        source, target = (hub, peer) if edge.endswith("Out") else (peer, hub)
        store.add_relation(edge, source, target, "uses")
    store.conn.cursor().execute("UPDATE kg_relations SET expired_at = '2025-06-07T12:00:00Z' WHERE id LIKE 'Old %'")

    lines = _entity_lines(store, monkeypatch, "Indigo Hub")
    assert "- uses: New Out" in lines
    assert "- uses: New In" in lines
    assert "- uses: Old Out (expired 2025-06-07)" in lines
    assert "- uses: Old In (expired 2025-06-07)" in lines


def test_entity_handler_sibling_facts(tmp_path, monkeypatch):
    store = VectorStore(tmp_path / "facts.db")
    for name in ("Claude Code", "Indigo Hub"):
        for kind in ("technology", "project"):
            key = f"{name}-{kind}"
            eid = store.upsert_entity(key, kind, name, embedding=_dummy_embed(name))
            _insert_chunks(store, [key], [f"Notes about {key}"], [{}], [_dummy_embed(key)])
            store.update_enrichment(key, key_facts=[f"The {kind} uses indigo.", "Both use violet."])
            store.link_entity_chunk(eid, key, relevance=0.9)

    project = "- The project uses indigo."
    technology = "- The technology uses indigo."
    typed = _entity_lines(store, monkeypatch, "Claude Code", "project")
    assert project in typed and technology not in typed
    scoped = _entity_lines(store, monkeypatch, "Indigo Hub")
    assert (project in scoped) != (technology in scoped)
    merged = _entity_lines(store, monkeypatch, "Claude Code")
    assert project in merged and technology in merged
    assert [line for line in merged if line.startswith("- Both use")] == ["- Both use violet. (x2)"]
    assert merged.index("- Both use violet. (x2)") < merged.index(project) < merged.index(technology)


def test_entity_handler_keeps_judged_sibling_correction(tmp_path, monkeypatch):
    store = VectorStore(tmp_path / "correction.db")
    name = "Claude Code"
    for kind, facts in (("project", ["Uses violet."]), ("technology", ["Uses amber.", "Uses indigo."])):
        eid = store.upsert_entity(kind, kind, name, embedding=_dummy_embed(name))
        _insert_chunks(store, [kind], [f"Notes about {kind}"], [{}], [_dummy_embed(kind)])
        store.update_enrichment(kind, key_facts=facts)
        store.link_entity_chunk(eid, kind)
        store.refresh_entity_facts(eid)
    store.conn.cursor().execute(
        "UPDATE entity_facts SET status = 'superseded', superseded_by = 'Uses indigo.' WHERE fact_text = 'Uses amber.'"
    )

    lines = _entity_lines(store, monkeypatch, name)
    assert "- Uses violet." in lines and "- Uses indigo." in lines
    assert "- Uses amber." not in lines
    assert list(
        store.conn.cursor().execute("SELECT status, superseded_by FROM entity_facts WHERE fact_text = 'Uses amber.'")
    ) == [("superseded", "Uses indigo.")]


def test_entity_lookup_not_found(tmp_path):
    """entity_lookup returns None for unknown entities."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    result = entity_lookup("Nonexistent Person", store, dummy_embed)
    assert result is None


def test_entity_lookup_merges_case_duplicate_entities(tmp_path):
    """Lookup should collapse case-only dupes and return the entity with linked evidence."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    rich_id = store.upsert_entity("project-rich", "project", "brainlayer", embedding=dummy_embed("brainlayer"))
    sparse_id = "project-sparse"
    store.conn.cursor().execute(
        """
        INSERT INTO kg_entities (id, entity_type, name, metadata, canonical_name, created_at, updated_at)
        VALUES (?, 'project', 'BrainLayer', '{}', NULL, '2026-04-13T00:00:00Z', '2026-04-13T00:00:00Z')
        """,
        (sparse_id,),
    )
    sqlite_id = store.upsert_entity("tech-sqlite", "technology", "SQLite", embedding=dummy_embed("sqlite"))
    store.add_relation("rel-uses", rich_id, sqlite_id, "uses")
    _insert_chunks(
        store,
        ["c-rich"],
        ["brainlayer uses SQLite for local-first search"],
        [{"source_file": "t.jsonl", "project": "test"}],
        [dummy_embed("brainlayer uses sqlite")],
    )
    store.link_entity_chunk(rich_id, "c-rich", relevance=0.9, context="architecture note")

    result = entity_lookup("BrainLayer", store, dummy_embed, entity_type="project")

    assert result is not None
    assert len(result["evidence"]) == 1
    assert any(relation["target_name"] == "SQLite" for relation in result["relations"])
    remaining = list(
        store._read_cursor().execute(
            "SELECT id FROM kg_entities WHERE entity_type = 'project' AND LOWER(name) = 'brainlayer'"
        )
    )
    assert remaining == [(rich_id,)]


def test_entity_lookup_aggregates_exact_name_duplicates_across_types(tmp_path):
    """Exact-name duplicates should not hide linked chunks behind an empty shell."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    tool_id = store.upsert_entity("tool-claude-code", "tool", "Claude Code", embedding=dummy_embed("tool"))
    project_id = store.upsert_entity("project-claude-code", "project", "Claude Code", embedding=dummy_embed("project"))
    tech_id = store.upsert_entity("tech-anthropic", "company", "Anthropic", embedding=dummy_embed("anthropic"))
    store.add_relation("rel-created", tech_id, tool_id, "created")
    _insert_chunks(
        store,
        ["cc-1", "cc-2"],
        [
            "Claude Code watcher chunks should link to the real entity.",
            "Claude Code resume commands use the JSONL conversation UUID.",
        ],
        [
            {"source_file": "t.jsonl", "project": "test"},
            {"source_file": "t.jsonl", "project": "test"},
        ],
        [dummy_embed("cc1"), dummy_embed("cc2")],
    )
    store.link_entity_chunk(project_id, "cc-1", relevance=0.9, context="watcher")
    store.link_entity_chunk(project_id, "cc-2", relevance=0.8, context="resume")

    result = entity_lookup("Claude Code", store, dummy_embed)

    assert result is not None
    assert result["name"] == "Claude Code"
    assert len(result["evidence"]) == 2
    assert any(relation["relation_type"] == "created" for relation in result["relations"])


def test_entity_lookup_does_not_aggregate_unallowlisted_cross_type_duplicates(tmp_path):
    """Same-name entities in different domains should not inherit each other's evidence."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    project_id = store.upsert_entity("project-acme", "project", "Acme", embedding=dummy_embed("project acme"))
    company_id = store.upsert_entity("company-acme", "company", "Acme", embedding=dummy_embed("company acme"))
    api_id = store.upsert_entity("tool-api", "tool", "API", embedding=dummy_embed("api"))
    store.add_relation("rel-acme-api", project_id, api_id, "uses")
    _insert_chunks(
        store,
        ["acme-company"],
        ["Acme company sales notes should stay attached to the company entity."],
        [{"source_file": "t.jsonl", "project": "test"}],
        [dummy_embed("acme company")],
    )
    store.link_entity_chunk(company_id, "acme-company", relevance=0.95, context="company notes")

    result = entity_lookup("Acme", store, dummy_embed)

    assert result is not None
    assert result["entity_type"] == "project"
    assert result["evidence"] == []
    assert any(relation["relation_type"] == "uses" for relation in result["relations"])


def test_entity_lookup_prefers_exact_typed_match_when_name_resolves_to_other_type(tmp_path, monkeypatch):
    """A typed lookup should not let a cross-type exact-name row force partial FTS fallback."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    company_id = store.upsert_entity("company-domica", "company", "domica", embedding=dummy_embed("company domica"))
    project_id = store.upsert_entity("project-domica", "project", "domica", embedding=dummy_embed("project domica"))
    partial_id = store.upsert_entity(
        "project-etanhey-domica",
        "project",
        "EtanHey/domica",
        embedding=dummy_embed("partial domica"),
    )
    _insert_chunks(
        store,
        ["project-domica-rich", "partial-domica"],
        [
            "The domica repo is the high-support project hub.",
            "EtanHey/domica is a low-support partial repo label.",
        ],
        [
            {"source_file": "t.jsonl", "project": "test"},
            {"source_file": "t.jsonl", "project": "test"},
        ],
        [dummy_embed("project rich"), dummy_embed("partial")],
    )
    store.link_entity_chunk(project_id, "project-domica-rich", relevance=0.9, context="repo hub")
    store.link_entity_chunk(partial_id, "partial-domica", relevance=0.95, context="partial label")
    company = store.get_entity(company_id)
    partial = store.get_entity(partial_id)
    assert company is not None and partial is not None
    monkeypatch.setattr(store, "resolve_entity", lambda _query: company)
    monkeypatch.setattr(store, "search_entities", lambda *args, **kwargs: [partial])

    result = entity_lookup("Domica", store, dummy_embed, entity_type="project")

    assert company_id is not None
    assert result is not None
    assert result["id"] == project_id
    assert result["entity_type"] == "project"


def test_entity_lookup_selects_only_exact_siblings_when_fts_returns_partial_hits(tmp_path):
    """Partial FTS hits with more evidence should not replace the exact candidate."""
    from brainlayer.pipeline.digest import entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    claude_id = store.upsert_entity("agent-claude", "agent", "Claude", embedding=dummy_embed("claude"))
    code_id = store.upsert_entity("tool-vscode", "tool", "Visual Studio Code", embedding=dummy_embed("code"))
    _insert_chunks(
        store,
        ["code-1", "code-2"],
        [
            "Visual Studio Code has a mature extension ecosystem.",
            "Code editor setup notes unrelated to the Claude entity.",
        ],
        [
            {"source_file": "t.jsonl", "project": "test"},
            {"source_file": "t.jsonl", "project": "test"},
        ],
        [dummy_embed("code1"), dummy_embed("code2")],
    )
    store.link_entity_chunk(code_id, "code-1", relevance=0.95, context="editor")
    store.link_entity_chunk(code_id, "code-2", relevance=0.9, context="editor")

    result = entity_lookup("Claude", store, dummy_embed)

    assert result is not None
    assert result["id"] == claude_id
    assert result["name"] == "Claude"
    assert result["evidence"] == []


def test_entity_lookup_does_not_write_in_readonly_mode(tmp_path):
    """brain_entity runs against read-only DB handles and must not normalize by writing."""
    from brainlayer.pipeline.digest import entity_lookup

    db_path = tmp_path / "test.db"
    store = VectorStore(db_path)
    dummy_embed = _dummy_embed
    eid = store.upsert_entity("tool-claude-code", "tool", "Claude Code", embedding=dummy_embed("tool"))
    _insert_chunks(
        store,
        ["cc-readonly"],
        ["Claude Code read-only lookup should still return linked evidence."],
        [{"source_file": "t.jsonl", "project": "test"}],
        [dummy_embed("cc")],
    )
    store.link_entity_chunk(eid, "cc-readonly", relevance=0.9, context="readonly")
    store.close()

    readonly_store = VectorStore(db_path, readonly=True)
    try:
        result = entity_lookup("Claude Code", readonly_store, dummy_embed)
    finally:
        readonly_store.close()

    assert result is not None
    assert len(result["evidence"]) == 1


def test_upsert_entity_adds_flowbar_voicebar_rename_relation(tmp_path):
    """Project upserts should seed the FlowBar -> VoiceBar rename edge."""
    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    flowbar_id = store.upsert_entity("project-flowbar", "project", "FlowBar", embedding=dummy_embed("FlowBar"))
    voicebar_id = store.upsert_entity("project-voicebar", "project", "VoiceBar", embedding=dummy_embed("VoiceBar"))
    row = (
        store._read_cursor()
        .execute(
            """
        SELECT relation_type FROM kg_relations
        WHERE source_id = ? AND target_id = ? AND relation_type = 'RENAMED_FROM'
        """,
            (flowbar_id, voicebar_id),
        )
        .fetchone()
    )
    assert row == ("RENAMED_FROM",)


# --- Task 5: Integration test ---


def test_full_digest_pipeline(tmp_path):
    """End-to-end: digest content -> entities in KG -> entity lookup."""
    from brainlayer.pipeline.digest import digest_content, entity_lookup

    store = VectorStore(tmp_path / "test.db")
    dummy_embed = _dummy_embed

    # Digest some content
    result = digest_content(
        content="Etan Heyman and Person Alpha discussed the Domica project at Cantaloupe AI headquarters.",
        store=store,
        embed_fn=dummy_embed,
        title="Team meeting",
        project="domica",
        participants=["Etan Heyman", "Person Alpha"],
    )

    assert result["stats"]["entities_found"] >= 2

    # Now look up an entity
    entity = entity_lookup("Etan Heyman", store, dummy_embed)
    assert entity is not None
    assert entity["name"] == "Etan Heyman"
    # Should have evidence from the digest chunk
    assert len(entity["evidence"]) >= 1
