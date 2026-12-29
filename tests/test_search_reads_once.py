"""A search reads each candidate once, and only the notes it needs. Counts work, never time."""

import apsw
import numpy as np
import pytest

from brainlayer import search_profile
from brainlayer.mcp import search_handler
from brainlayer.search_repo import clear_hybrid_search_cache
from brainlayer.vector_store import VectorStore
from tests.test_hybrid_search import _insert_chunk

NOTES = 450
VECTOR_READ = "SELECT chunk_id, embedding FROM chunk_vectors WHERE chunk_id = ?"


def _vector(seed):
    return np.random.default_rng(seed).standard_normal(1024).tolist()


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, tmp_path):
    with VectorStore(tmp_path / "once.db") as db:
        with db.conn:
            for i in range(NOTES):
                _insert_chunk(
                    db,
                    chunk_id=f"note-{i:03d}",
                    content=f"invented note {i}" + (" lantern" if i % 9 == 0 else ""),
                    embedding=_vector(i),
                    project="a" if i % 2 else "b",
                )
        db.build_binary_index()
        yield db
    clear_hybrid_search_cache()


def _search(store, **kwargs):
    clear_hybrid_search_cache()
    return store.hybrid_search(
        query_embedding=_vector(9000), n_results=5, brainbar_helper_fast_profile=True, warm_rrf=True, **kwargs
    )


def _read_notes(store, run):
    """How often the candidate statement looked a note up, counted by a function inside its own filter."""
    seen = []
    conn = store._get_read_conn()
    conn.create_scalar_function("seen", lambda chunk_id: seen.append(chunk_id) or 1, 1)
    clause = store._checkpoint_exclusion_clause

    def counting(alias=None):
        return f"({clause(alias)} AND seen({alias}.id))" if alias else clause(alias)

    store._checkpoint_exclusion_clause = counting
    try:
        result = run()
    finally:
        del store._checkpoint_exclusion_clause
    return result, seen


def test_only_the_notes_that_are_kept_are_read(store):
    result, seen = _read_notes(
        store, lambda: store._binary_search(_vector(9000), 50, brainbar_helper_fast_profile=True)
    )
    assert len(result["ids"][0]) == 50
    assert seen == result["ids"][0]


def test_rejected_notes_are_replaced_by_the_next_nearest(store):
    everything = store._binary_search(_vector(9000), 400, brainbar_helper_fast_profile=True)
    metas = everything["metadatas"][0]
    wanted = [i for i, meta in zip(everything["ids"][0], metas) if meta["project"] == "a"][:50]
    kept = store._binary_search(_vector(9000), 50, project_filter="a", brainbar_helper_fast_profile=True)
    assert kept["ids"][0] == wanted


def test_candidates_are_walked_in_order_without_sorting(store):
    statements = []
    conn = store._get_read_conn()
    conn.set_exec_trace(lambda _cursor, sql, params: statements.append((sql, params)) or True)
    try:
        with search_profile.collect() as stages:
            store._binary_search(_vector(9000), 50, project_filter="a", brainbar_helper_fast_profile=True)
    finally:
        conn.set_exec_trace(None)
    assert stages["flat"] in ("load", "reuse") and "flatFallback" not in stages
    (sql, params) = next(item for item in statements if "json_each" in item[0] and "c.content" in item[0])
    plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
    tables = [step.split()[1] for step in plan if step.split()[1] in ("j", "m", "c")]
    assert tables == ["j", "m", "c"], plan
    assert not any("ORDER BY" in step for step in plan), plan


@pytest.mark.parametrize("query", ["nothingmatches", "lantern"])
def test_each_vector_is_read_once(store, query):
    reads = []
    conn = store._get_read_conn()
    conn.set_exec_trace(lambda _cursor, sql, params: (reads.append(params[0]) if sql == VECTOR_READ else None) or True)
    try:
        result = _search(store, query_text=query)
    finally:
        conn.set_exec_trace(None)
    assert len(result["ids"][0]) == 5 and "vectors" not in result
    assert len(reads) >= 50
    assert len(reads) == len(set(reads))


def test_exact_distances_are_bit_identical_to_the_plain_sum(store):
    query = _vector(9000)
    expected = {f"note-{i:03d}": np.asarray(_vector(i), dtype=np.float32).tolist() for i in range(200)}
    ids = list(expected)
    ranked = store._rerank_binary_results_with_float(
        query, {"ids": [ids], "documents": [ids], "metadatas": [[{}] * 200], "distances": [[0.0] * 200]}
    )
    assert sorted(ranked["ids"][0]) == sorted(expected)
    for chunk_id, distance in zip(ranked["ids"][0], ranked["distances"][0], strict=True):
        assert distance == sum((a - b) ** 2 for a, b in zip(query, expected[chunk_id], strict=True))


class _Model:
    def embed_query(self, _query):
        return _vector(9000)


@pytest.fixture
def helper(store, monkeypatch):
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", _Model)
    clear_hybrid_search_cache()

    def search(query, consumer="orchestrator"):
        return search_handler._brain_search(
            query=query,
            source="all",
            consumer=consumer,
            allow_helper_route=False,
            brainbar_helper_fast_profile=True,
        )

    return search


@pytest.mark.asyncio
async def test_search_neither_counts_all_notes_nor_starts_git(store, helper, monkeypatch):
    looked_up = []
    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: looked_up.append(1))
    monkeypatch.setattr(store, "count", lambda: pytest.fail("a search counted every note"))
    with search_profile.collect() as stages:
        _, structured = await helper("lantern")
    assert structured["total"] == 5
    assert not looked_up
    assert stages.keys() >= {"q", "n"} and "s" not in stages
    with search_profile.collect() as stages:
        await helper("lantern", consumer="worker")
    assert looked_up == [1] and "s" in stages


@pytest.mark.asyncio
async def test_an_empty_store_is_still_named(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    with VectorStore(tmp_path / "empty.db") as empty:
        assert not empty.has_chunks()
        monkeypatch.setattr(search_handler, "_get_vector_store", lambda: empty)
        text, _ = await search_handler._search(query="lantern", brainbar_helper_fast_profile=True)
    assert "Knowledge base is empty" in text[0].text


def test_names_are_scanned_once_for_all_words(store, monkeypatch):
    conn = store.conn
    names = {"e1": "Lantern Works", "e2": "LanternWorks", "e3": "Kite-Labs", "e4": "Moss"}
    for entity_id, name in names.items():
        conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES (?, 'project', ?)", (entity_id, name))
    conn.execute("INSERT INTO kg_entity_aliases(alias, entity_id, alias_type) VALUES ('the moss_project', 'e4', 'x')")
    conn.execute("INSERT INTO kg_entity_aliases(alias, entity_id, alias_type) VALUES ('mosspit', 'e4', 'x')")
    words = "kitelabs lantern_works plain mosspit words that name nothing at all"
    scans = []
    reader = store._get_read_conn()
    reader.set_exec_trace(lambda _cursor, sql, _params: (scans.append(sql) if "kg_entities" in sql else None) or True)
    try:
        expanded = search_handler._expanded_fts_query(words, store)
    finally:
        reader.set_exec_trace(None)
    assert len(scans) == 4, "one pass for all words, then one for each word that is a name"
    every_word = {search_handler._normalize_surface(word) for word in words.split()}
    monkeypatch.setattr(search_handler, "_known_surfaces", lambda *_: every_word)
    assert search_handler._expanded_fts_query(words, store) == expanded
    assert "Kite-Labs" in expanded and "Moss" in expanded and "LanternWorks" in expanded


def test_a_failed_pass_over_the_names_costs_no_names(store, monkeypatch):
    store.conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('e1', 'project', 'Kite-Labs')")
    reader = store._get_read_conn()

    def busy(_cursor, sql, _params):
        if "WITH word" in sql:
            raise apsw.BusyError("invented")
        return True

    reader.set_exec_trace(busy)
    try:
        assert "Kite-Labs" in search_handler._expanded_fts_query("plain kitelabs", store)
    finally:
        reader.set_exec_trace(None)


@pytest.mark.asyncio
async def test_an_invalid_role_is_warned_about_once(helper, monkeypatch, caplog):
    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: "a")
    await helper("lantern", consumer="invented")
    assert sum("Invalid BRAINLAYER_CONSUMER" in record.message for record in caplog.records) == 1
