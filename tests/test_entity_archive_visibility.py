"""Only active notes contribute to entity context and derived facts."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import apsw
import pytest

from brainlayer import kg_repo
from brainlayer.mcp import entity_handler
from brainlayer.vector_store import VectorStore

SHARED = "The lantern has a lens."
OLD = "The lantern used amber glass."
CURRENT = "The lantern uses blue glass."


def _embed(_text):
    return [0.1] * 1024


def _facts(rows):
    return {row["fact_text"]: (row["frequency"], row["provenance_chunk_ids"]) for row in rows}


@pytest.fixture
def linked_notes(tmp_path, isolate_brainlayer_runtime_paths):
    assert Path(kg_repo.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/kg_repo.py"
    db = tmp_path / "lantern.db"
    with VectorStore(db) as store:
        eid = store.upsert_entity("lantern", "project", "Lantern", embedding=_embed("Lantern"))
        for cid, content, fact, relevance in [
            ("old", "Retired prism design", OLD, 0.99),
            ("current", "Working prism design", CURRENT, 0.8),
            ("audit", "Review prism design", "Check the lens.", 0.7),
        ]:
            chunk = {
                "id": cid,
                "content": content,
                "source_file": "lamp.jsonl",
                "content_type": "user_message",
                "char_count": len(content),
                "metadata": {},
            }
            store.upsert_chunks([chunk], [_embed(content)])
            store.update_enrichment(cid, key_facts=[fact, SHARED], tags=["audit"] if cid == "audit" else [])
            store.link_entity_chunk(eid, cid, relevance=relevance, context=content)
        assert [row["chunk_id"] for row in store.get_entity_chunks(eid)] == ["old", "current"]
        store.refresh_entity_facts(eid)
        assert _facts(store.get_entity_facts(eid)) == {
            OLD: (1, ["old"]),
            CURRENT: (1, ["current"]),
            SHARED: (2, ["current", "old"]),
        }
    return db, eid


@pytest.fixture
def archived(linked_notes):
    db, eid = linked_notes
    with VectorStore(db) as store:
        assert store.archive_chunk("old")
    return db, eid


@pytest.mark.parametrize("state", ["superseded", "legacy_merge"])
def test_inactive_lineage(linked_notes, state):
    db, eid = linked_notes
    with VectorStore(db) as store:
        if state == "superseded":
            assert store.supersede_chunk("old", "current")
        else:
            # Earlier lineage can lack the archive timestamp written by current merges.
            store.conn.execute("UPDATE chunks SET aggregated_into = 'current' WHERE id = 'old'")

    expected = {CURRENT: (1, ["current"]), SHARED: (1, ["current"])}
    with VectorStore(db, readonly=True) as store:
        assert OLD in _facts(store.get_entity_facts(eid))
        derived = _facts(store.aggregate_entity_facts(eid))
        if state == "superseded":
            assert OLD not in derived
        else:
            assert derived[SHARED] == (1, ["current"])
        assert derived == expected
        assert [row["chunk_id"] for row in store.get_entity_chunks(eid, limit=1)] == ["current"]
        assert [row["chunk_id"] for row in store.get_entity_chunks(eid, include_audit=True)] == ["current", "audit"]
    with VectorStore(db) as store:
        assert _facts(store.refresh_entity_facts(eid)) == expected
    with VectorStore(db, readonly=True) as store:
        assert _facts(store.get_entity_facts(eid)) == expected


def test_readonly_evidence_filters_before_limit(archived):
    db, eid = archived
    with VectorStore(db, readonly=True) as store:
        assert [row["chunk_id"] for row in store.get_entity_chunks(eid, limit=1)] == ["current"]
        assert [row["chunk_id"] for row in store.get_entity_chunks(eid, include_audit=True)] == ["current", "audit"]


def test_readonly_facts_keep_only_active_support(archived):
    db, eid = archived
    with VectorStore(db, readonly=True) as store:
        assert _facts(store.aggregate_entity_facts(eid)) == {CURRENT: (1, ["current"]), SHARED: (1, ["current"])}
        assert _facts(store.refresh_entity_facts(eid, include_audit=True))[SHARED] == (2, ["audit", "current"])
        assert OLD in _facts(store.get_entity_facts(eid))


def test_refresh_reconciles_persisted_facts(archived):
    db, eid = archived
    expected = {CURRENT: (1, ["current"]), SHARED: (1, ["current"])}
    with VectorStore(db) as store:
        assert _facts(store.refresh_entity_facts(eid)) == expected
    with VectorStore(db, readonly=True) as store:
        assert _facts(store.get_entity_facts(eid)) == expected
        assert list(
            store.conn.execute("SELECT status FROM entity_facts WHERE entity_id = ? AND fact_text = ?", (eid, OLD))
        ) == [("superseded",)]


def test_handler_omits_archived_context_and_fact(archived, monkeypatch):
    db, _ = archived
    with VectorStore(db) as store:
        monkeypatch.setattr(entity_handler, "_get_vector_store", lambda: store)
        monkeypatch.setattr(entity_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=_embed))
        text = asyncio.run(entity_handler._brain_entity("Lantern", entity_type="project")).content[0].text
        assert "Working prism design" in text and CURRENT in text
        assert "Retired prism design" not in text and OLD not in text


def test_legacy_evidence_without_archive_column(tmp_path, isolate_brainlayer_runtime_paths):
    db = tmp_path / "legacy.db"
    conn = apsw.Connection(str(db))
    try:
        conn.execute("""
            CREATE VIEW chunks AS SELECT 'lamp' AS id, 'A brass lamp.' AS content,
                NULL AS source_file, NULL AS project, NULL AS content_type, NULL AS created_at,
                NULL AS tags, NULL AS key_facts, NULL AS summary;
            CREATE VIEW kg_entity_chunks AS SELECT 'lantern' AS entity_id, 'lamp' AS chunk_id,
                1 AS relevance, NULL AS context, NULL AS mention_type;
        """)
    finally:
        conn.close()
    with VectorStore(db, readonly=True) as store:
        assert [row["chunk_id"] for row in store.get_entity_chunks("lantern")] == ["lamp"]
        assert _facts(store.aggregate_entity_facts("lantern")) == {"A brass lamp.": (1, ["lamp"])}
