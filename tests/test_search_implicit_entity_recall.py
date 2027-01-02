"""An implicit entity card must preserve ordinary ranked notes."""

import asyncio
from unittest.mock import Mock

import apsw
import pytest

from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.mcp import search_handler
from brainlayer.vector_store import VectorStore

QUERY = "Zinnia Quill cobalt lantern calibration"
NOTE = "synthetic-exact-note"
OTHER = "synthetic-distractor"
VECTOR = [1.0] + [0.0] * 1023


class SyntheticModel:
    def embed_query(self, query):
        assert query == QUERY
        return VECTOR.copy()


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = VectorStore(tmp_path / "implicit.db")
    # Give the worker a real auto-scope. A worker without a project denies all chunks.
    monkeypatch.setattr(
        "brainlayer.scoping._load_scopes", lambda: {"scopes": {"/synthetic": "other"}, "default": "orchard"}
    )
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: db)
    monkeypatch.setattr(search_handler, "_get_embedding_model", SyntheticModel)
    try:
        yield db
    finally:
        db.close()


def chunk(cid, content):
    return {
        "id": cid,
        "content": content,
        "source_file": f"{cid}.md",
        "source": "manual",
        "project": "orchard",
        "content_type": "user_message",
        "metadata": {"role": "user"},
        "char_count": len(content),
    }


async def search(project=None):
    _, reply = await search_handler._brain_search(
        query=QUERY,
        project=project,
        consumer="worker",
        source="all",
        num_results=10,
        max_results=10,
        detail="compact",
        allow_helper_route=False,
        brainbar_helper_fast_profile=True,
    )
    assert not reply.get("kg_degraded")
    return reply, [row["chunk_id"] for row in reply["results"][:10]]


@pytest.mark.asyncio
@pytest.mark.parametrize("project", [None, "orchard"])
@pytest.mark.parametrize("card", ["bare", "facts", "linked"])
async def test_implicit_entity_recall(store, project, card):
    store.upsert_chunks(
        [
            chunk(NOTE, f"{QUERY} requires a blue glass prism on the lower shelf."),
            chunk(OTHER, "Zinnia Quill maintains the greenhouse irrigation schedule every spring."),
        ],
        [VECTOR, [0.8, 0.6] + [0.0] * 1022],
    )
    baseline, original_ids = await search(project)
    assert "entity" not in baseline
    assert baseline["search_mode"] == "hybrid"
    assert original_ids[0] == NOTE
    assert (await search("vacant"))[1] == []

    store.upsert_entity("person-z", "person", "Zinnia Quill")
    if card == "facts":
        store.upsert_entity("org-g", "organization", "Greenhouse Guild")
        store.add_relation("employment", "person-z", "org-g", "works_at")
    elif card == "linked":
        store.link_entity_chunk("person-z", OTHER)

    reply, ids = await search(project)
    outside, outside_ids = await search("vacant")
    assert outside_ids == []
    if card == "bare":
        assert "entity" not in reply
    else:
        assert reply["entity"] == "Zinnia Quill"
        if card == "facts":
            assert reply["facts"][0]["target"] == "Greenhouse Guild"
        else:
            assert not reply["facts"] and OTHER in ids
            assert "entity" not in outside
    assert ids[:1] == [NOTE]
    assert ids == original_ids
    assert reply["results"] == baseline["results"]


@pytest.mark.asyncio
async def test_implicit_facts_and_links_use_same_detected_id(store, monkeypatch):
    query = "syntheticviolet"
    model = Mock()
    model.embed_query.return_value = VECTOR.copy()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    store.upsert_chunks(
        [chunk(NOTE, "The syntheticviolet calibration guide."), chunk(OTHER, "Irrigation schedule for the garden.")],
        [VECTOR, [0.8, 0.6] + [0.0] * 1022],
    )
    args = dict(query=query, project="orchard", consumer="worker", detail="full", allow_helper_route=False)
    _, baseline = await search_handler._brain_search(**args)
    ranked_ids = [row["chunk_id"] for row in baseline["results"]]
    assert ranked_ids == [NOTE, OTHER]

    # Only the project's metadata matches the query. Its display name is shared.
    store.upsert_entity("person-a", "person", "Zinnia")
    store.upsert_entity("project-b", "project", "Zinnia", metadata={"keyword": query})
    store.upsert_entity("org-a", "organization", "Amber Guild")
    store.upsert_entity("org-b", "organization", "Violet Guild")
    store.add_relation("job", "person-a", "org-a", "works_at")
    store.add_relation("sponsor", "project-b", "org-b", "funded_by")
    store.link_entity_chunk("person-a", NOTE)
    store.link_entity_chunk("project-b", OTHER)
    assert search_handler._detect_entities(query, store)[0]["id"] == "project-b"

    model.reset_mock()
    content, data = await search_handler._brain_search(**args)
    model.embed_query.assert_called_once_with(query)
    assert data["entity"] == "Zinnia"
    assert [row["chunk_id"] for row in data["results"]] == ranked_ids
    assert [row.get("entity") for row in data["results"]] == [None, "Zinnia"]
    assert [fact["target"] for fact in data["facts"]] == ["Violet Guild"]
    assert "Violet Guild" in content[0].text and "Amber Guild" not in content[0].text


@pytest.mark.asyncio
async def test_empty_store_is_a_genuine_miss(store):
    reply, ids = await search()
    assert "entity" not in reply and ids == []


@pytest.mark.asyncio
async def test_worker_without_resolved_project_is_a_scope_miss(store, monkeypatch):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism on the lower shelf.")], [VECTOR])
    monkeypatch.setattr(
        "brainlayer.scoping._load_scopes", lambda: {"scopes": {"/synthetic": "other"}, "default": "all"}
    )
    assert (await search("orchard"))[1] == [NOTE]
    assert (await search())[1] == []


def seed_card(store):
    store.upsert_entity("person-z", "person", "Zinnia Quill")
    store.upsert_entity("org-g", "organization", "Greenhouse Guild")
    store.add_relation("employment", "person-z", "org-g", "works_at")


def fail_optional_read(store, monkeypatch, sql_fragment, *, after=0, error=None):
    """Fault only the selected SQL statement, leaving retrieval on the real store."""
    read_cursor = store._read_cursor
    calls = []

    def faulty_cursor():
        cursor = read_cursor()

        def execute(sql, *args, **kwargs):
            if sql_fragment in sql:
                calls.append(sql_fragment)
                if len(calls) > after:
                    raise error or apsw.SQLError("fixture-error-detail")
            return cursor.execute(sql, *args, **kwargs)

        return Mock(wraps=cursor, execute=execute)

    monkeypatch.setattr(store, "_read_cursor", faulty_cursor)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("card", [False, True])
@pytest.mark.parametrize("error", [None, UnicodeDecodeError("utf-8", b"\xff", 0, 1, "fixture-error-detail")])
async def test_session_read_failure_preserves_page(store, monkeypatch, detail, card, error):
    monkeypatch.delenv("AXIOM_TOKEN", raising=False)
    store.upsert_chunks(
        [
            chunk(NOTE, f"{QUERY} requires a blue glass prism."),
            chunk(OTHER, "Zinnia Quill maintains the irrigation schedule."),
            {**chunk("foreign", f"{QUERY} outside scope."), "project": "other"},
        ],
        [VECTOR, [0.8, 0.6] + [0.0] * 1022, VECTOR],
    )
    if card:
        seed_card(store)
        store.link_entity_chunk("person-z", OTHER)
    args = dict(query=QUERY, project="orchard", consumer="worker", detail=detail, allow_helper_route=False)
    original, baseline = await search_handler._brain_search(**args)
    assert [row["chunk_id"] for row in baseline["results"]] == [NOTE, OTHER]
    assert "session_enrichment_degraded" not in baseline
    store.upsert_session_enrichment({"session_id": NOTE, "session_summary": "partial enrichment"})
    if detail == "full":
        _, healthy = await search_handler._brain_search(**args)
        assert healthy["results"][0]["session_summary"] == "partial enrichment"
    calls = fail_optional_read(store, monkeypatch, "FROM session_enrichments WHERE", after=1, error=error)
    ranked = Mock(wraps=store.hybrid_search)
    monkeypatch.setattr(store, "hybrid_search", ranked)

    content, data = await search_handler._brain_search(**args)
    ranked.assert_called_once()
    assert len(calls) == 2
    assert data["total"] == 2 and data["results"] == baseline["results"]
    assert data["degraded"] and data["session_enrichment_degraded"]
    assert data["search_mode"] == "hybrid" and "fallback_reason" not in data and "kg_degraded" not in data
    assert content[0].text == original[0].text + "\n⚠ Session context unavailable."
    assert "fixture-error-detail" not in str(data)
    if card:
        assert data["facts"][0]["target"] == "Greenhouse Guild"
        if detail == "full":
            assert data["results"][1]["entity"] == "Zinnia Quill"


@pytest.mark.asyncio
async def test_session_enrichment_cancellation_propagates(store, monkeypatch):
    store.upsert_chunks([chunk(NOTE, QUERY)], [VECTOR])
    monkeypatch.setattr(store, "enrich_results_with_session_context", Mock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await search_handler._brain_search(query=QUERY, project="orchard", allow_helper_route=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
async def test_fact_read_failure_is_not_a_clean_miss(store, monkeypatch, linked, fallback):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism.")], [VECTOR])
    store.upsert_entity("person-z", "person", "Zinnia Quill")
    if linked:
        store.link_entity_chunk("person-z", NOTE)
    args = dict(query=QUERY, project="orchard", detail="full", allow_helper_route=False)
    report = Mock()
    monkeypatch.setattr(search_handler, "_report_kg_degrade", report)
    clean, baseline = await search_handler._brain_search(**args)
    assert ("entity" in baseline) == linked
    assert "kg_degraded" not in baseline and "kg_degrade_reason" not in baseline
    assert "KG search degraded" not in clean[0].text
    report.assert_not_called()

    calls = fail_optional_read(store, monkeypatch, "FROM kg_relations r")
    if fallback:
        monkeypatch.setattr(
            search_handler, "_get_embedding_model", lambda: Mock(embed_query=Mock(side_effect=TimeoutError))
        )
    ranked = Mock(wraps=store.hybrid_search)
    monkeypatch.setattr(store, "hybrid_search", ranked)
    content, data = await search_handler._brain_search(**args)
    ranked.assert_called_once()
    assert len(calls) == 1
    assert [row["chunk_id"] for row in data["results"]] == [NOTE]
    assert ("entity" in data) == linked
    assert data["kg_degraded"] and data["kg_degrade_reason"] == "facts_unavailable"
    assert content[0].text.count("KG search degraded") == 1 and "blue glass prism" in content[0].text
    assert "fixture-error-detail" not in content[0].text + str(data)
    report.assert_called_once_with("facts_unavailable")
    if linked:
        assert data["facts"] == [] and data["results"][0]["entity"] == "Zinnia Quill"
    if fallback:
        assert data["search_mode"] == "fts_fallback" and data["fallback_reason"] == "embed_timeout"
        assert content[0].text.count("FTS fallback") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("facts", [False, True])
async def test_link_read_failure_keeps_notes(store, monkeypatch, facts):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism.")], [VECTOR])
    if facts:
        seed_card(store)
    else:
        store.upsert_entity("person-z", "person", "Zinnia Quill")
    store.link_entity_chunk("person-z", NOTE)
    report = Mock()
    monkeypatch.setattr(search_handler, "_report_kg_degrade", report)
    calls = fail_optional_read(store, monkeypatch, "SELECT chunk_id FROM kg_entity_chunks WHERE entity_id")
    content, data = await search_handler._brain_search(
        query=QUERY, project="orchard", detail="full", allow_helper_route=False
    )
    assert len(calls) == 1 and [row["chunk_id"] for row in data["results"]] == [NOTE]
    assert ("entity" in data) == facts and "entity" not in data["results"][0]
    assert data["kg_degraded"] and data["kg_degrade_reason"] == "SQLError"
    assert content[0].text.count("KG search degraded") == 1 and "blue glass prism" in content[0].text
    assert "fixture-error-detail" not in content[0].text + str(data)
    report.assert_called_once()


def test_helper_preserves_simultaneous_optional_failures_and_fallback(store, tmp_path, monkeypatch):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism.")], [VECTOR])
    seed_card(store)
    model = Mock()
    model.embed_query.side_effect = TimeoutError()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    report = Mock()
    monkeypatch.setattr(search_handler, "_report_kg_degrade", report)
    fail_optional_read(store, monkeypatch, "FROM kg_relations r")
    fail_optional_read(store, monkeypatch, "SELECT chunk_id FROM kg_entity_chunks WHERE entity_id")
    fail_optional_read(store, monkeypatch, "FROM session_enrichments WHERE")
    helper = HybridSearchHelper(socket_path=tmp_path / "unused.sock", db_path=store.db_path)
    response = helper._handle_request({"method": "brain_search", "arguments": {"query": QUERY, "project": "orchard"}})
    assert response["ok"] and not response.get("isError")
    data = response["metadata"]["structuredContent"]
    assert [item["chunk_id"] for item in data["results"]] == [NOTE]
    assert data["search_mode"] == "fts_fallback" and data["fallback_reason"] == "embed_timeout"
    assert data["session_enrichment_degraded"] and data["kg_degraded"]
    assert data["kg_degrade_reason"] == "facts_and_links_unavailable"
    for warning in ("Session context unavailable", "KG search degraded", "FTS fallback"):
        assert response["text"].count(warning) == 1
    assert "fixture-error-detail" not in str(response)
    model.embed_query.assert_called_once_with(QUERY)
    report.assert_called_once()


@pytest.mark.parametrize("detail", ["compact", "full"])
def test_helper_renders_one_ranked_note_and_card(store, tmp_path, monkeypatch, detail):
    note = chunk(NOTE, f"{QUERY} requires a blue glass prism. " + "Calibration step. " * 20 + "Final reading.")
    note["provenance_class"] = "t3-app-session"
    store.upsert_chunks(
        [note, chunk(OTHER, "Zinnia Quill maintains the irrigation schedule in spring.")],
        [VECTOR, [0.8, 0.6] + [0.0] * 1022],
    )
    seed_card(store)
    store.link_entity_chunk("person-z", OTHER)
    model = Mock(wraps=SyntheticModel())
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    ranked = Mock(wraps=store.hybrid_search)
    monkeypatch.setattr(store, "hybrid_search", ranked)
    helper = HybridSearchHelper(socket_path=tmp_path / "unused.sock", db_path=store.db_path)
    response = helper._handle_request(
        {
            "method": "brain_search",
            "arguments": {"query": QUERY, "consumer": "worker", "num_results": 1, "detail": detail},
        }
    )
    model.embed_query.assert_called_once_with(QUERY)
    ranked.assert_called_once()
    assert ranked.call_args.kwargs["entity_id"] is None
    assert ranked.call_args.kwargs["warm_rrf"] is True
    assert response["ok"] and not response.get("isError")
    data = response["metadata"]["structuredContent"]
    assert data["total"] == 1 and data["entity"] == "Zinnia Quill"
    assert data["facts"][0]["target"] == "Greenhouse Guild"
    assert [item["chunk_id"] for item in data["results"]] == [NOTE]
    assert data["results"][0]["provenance_class"] == "t3-app-session"
    text = response["text"]
    assert text.index("### KG Facts for Zinnia Quill") < text.index("Greenhouse Guild") < text.index("### 1.")
    assert "blue glass prism" in text and "irrigation" not in text
    assert ("Final reading." in text) == (detail == "full")
    assert (f"- ID: {NOTE}" in text) == (detail == "full")


@pytest.mark.asyncio
async def test_explicit_entity_and_tag_still_filter_notes(store):
    store.upsert_chunks(
        [chunk(NOTE, f"{QUERY} requires a blue glass prism."), chunk(OTHER, "Zinnia Quill maintains irrigation.")],
        [VECTOR, VECTOR],
    )
    seed_card(store)
    store.link_entity_chunk("person-z", OTHER)
    args = dict(query=QUERY, project="orchard", consumer="worker", source="all", allow_helper_route=False)
    _, linked = await search_handler._brain_search(**args, entity_id="person-z")
    assert [item["chunk_id"] for item in linked["results"]] == [OTHER]
    _, miss = await search_handler._brain_search(**args, tag="absent-tag")
    assert miss["results"] == [] and "entity" not in miss


@pytest.mark.asyncio
async def test_full_card_labels_only_visible_linked_notes(store):
    foreign = {**chunk("foreign", f"{QUERY} foreign note."), "project": "other"}
    store.upsert_chunks(
        [
            chunk(NOTE, f"{QUERY} requires a blue glass prism."),
            chunk(OTHER, "Zinnia Quill maintains irrigation."),
            foreign,
        ],
        [VECTOR, VECTOR, VECTOR],
    )
    store.upsert_entity("person-z", "person", "Zinnia Quill")
    store.link_entity_chunk("person-z", "foreign")
    assert "entity" not in (await search("orchard"))[0]
    store.link_entity_chunk("person-z", OTHER)
    _, data = await search_handler._brain_search(
        query=QUERY, project="orchard", consumer="worker", detail="full", allow_helper_route=False
    )
    assert data["entity"] == "Zinnia Quill"
    assert {item["chunk_id"]: item.get("entity") for item in data["results"]} == {NOTE: None, OTHER: "Zinnia Quill"}


@pytest.mark.asyncio
async def test_entity_embedding_timeout_preserves_lexical_fallback_and_facts(store, monkeypatch):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism.")], [VECTOR])
    seed_card(store)
    monkeypatch.delenv("AXIOM_TOKEN", raising=False)
    model = Mock()
    model.embed_query.side_effect = TimeoutError()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    content, data = await search_handler._brain_search(
        query=QUERY, project="orchard", source="all", allow_helper_route=False, brainbar_helper_fast_profile=True
    )
    model.embed_query.assert_called_once_with(QUERY)
    assert data["degraded"] and data["kg_degraded"]
    assert data["search_mode"] == "fts_fallback" and data["fallback_reason"] == "embed_timeout"
    assert [row["chunk_id"] for row in data["results"]] == [NOTE]
    assert "Greenhouse Guild" in content[0].text and "blue glass prism" in content[0].text
    assert "FTS fallback (embed_timeout)" in content[0].text


@pytest.mark.asyncio
async def test_fact_only_without_indexed_notes(store):
    seed_card(store)
    data, ids = await search("orchard")
    assert data["entity"] == "Zinnia Quill" and data["facts"][0]["target"] == "Greenhouse Guild"
    assert data["total"] == 0 and ids == []


@pytest.mark.asyncio
async def test_fact_only_preserves_timeout_when_lexical_search_also_fails(store, monkeypatch):
    store.upsert_chunks([chunk(NOTE, f"{QUERY} requires a blue glass prism.")], [VECTOR])
    seed_card(store)
    monkeypatch.delenv("AXIOM_TOKEN", raising=False)
    model = Mock()
    model.embed_query.side_effect = TimeoutError()
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    ranked = Mock(side_effect=apsw.InterruptError("lexical search interrupted"))
    monkeypatch.setattr(store, "hybrid_search", ranked)
    content, data = await search_handler._brain_search(query=QUERY, project="orchard", allow_helper_route=False)
    model.embed_query.assert_called_once_with(QUERY)
    ranked.assert_called_once()
    assert data["facts"] and data["results"] == []
    assert data["kg_degraded"] and data["kg_degrade_reason"] == "InterruptError"
    assert data["degraded"] and data["fallback_reason"] == "embed_timeout"
    assert "embed_timeout" in content[0].text and "InterruptError" in content[0].text
