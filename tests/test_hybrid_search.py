"""Tests for binary-quantized RRF hybrid search."""

import json
import math
import threading
import uuid
from datetime import datetime, timezone

import apsw
import pytest

import brainlayer.search_repo as search_repo
from brainlayer._helpers import serialize_f32
from brainlayer.search_repo import (
    RRF_VECTOR_ALPHA,
    _contains_precompact_or_quarantined_meta,
    _has_recency_intent,
    _hybrid_cache,
)
from brainlayer.vector_store import VectorStore


@pytest.fixture(autouse=True)
def clear_hybrid_cache():
    """Keep module-level hybrid cache isolated across tests."""
    _hybrid_cache.clear()
    yield
    _hybrid_cache.clear()


@pytest.fixture
def store(tmp_path):
    """Create a fresh VectorStore on a temporary DB."""
    s = VectorStore(tmp_path / "hybrid.db")
    yield s
    s.close()


def _embed(text: str) -> list[float]:
    """Deterministic 1024-dim embedding for test data."""
    seed = (sum(ord(c) for c in text[:40]) % 97) / 1000.0
    return [seed + (i / 10000.0) for i in range(1024)]


def _insert_chunk(
    store: VectorStore,
    *,
    chunk_id: str,
    content: str,
    embedding: list[float],
    metadata_obj: dict | None = None,
    summary: str | None = None,
    tags: list[str] | None = None,
    resolved_query: str | None = None,
    importance: float | None = None,
    created_at: str | None = "2026-04-05T00:00:00Z",
    content_type: str = "assistant_text",
    project: str = "hybrid-test",
    sender: str | None = None,
    language: str | None = None,
):
    """Insert a chunk and its float vector directly."""
    cursor = store.conn.cursor()
    cursor.execute(
        """INSERT INTO chunks (
            id, content, metadata, source_file, project, content_type,
            char_count, source, sender, language, summary, tags, resolved_query, importance, created_at
        ) VALUES (?, ?, ?, 'test.jsonl', ?, ?, ?, 'claude_code', ?, ?, ?, ?, ?, ?, ?)""",
        (
            chunk_id,
            content,
            json.dumps(metadata_obj) if metadata_obj is not None else "{}",
            project,
            content_type,
            len(content),
            sender,
            language,
            summary,
            json.dumps(tags) if tags else None,
            resolved_query,
            importance,
            created_at,
        ),
    )
    cursor.execute(
        "INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
        (chunk_id, serialize_f32(embedding)),
    )


def _chunk_vector_count(store: VectorStore, table: str) -> int:
    cursor = store.conn.cursor()
    return cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


@pytest.fixture
def entity_search(store):
    for cid, content in [("plain", "AsterProject"), ("linked", "AsterProject project notes")]:
        _insert_chunk(store, chunk_id=cid, content=content, embedding=_embed(content))
    store.conn.execute(
        "INSERT INTO kg_entities (id, name, entity_type, canonical_name) VALUES ('e', 'AsterProject', 'project', 'asterproject')"
    )
    store.conn.execute(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id, mention_type) VALUES ('e', 'linked', 'direct')"
    )
    return dict(query_embedding=None, query_text="AsterProject", n_results=2, kg_boost=True)


@pytest.mark.parametrize("error", [apsw.BusyError, apsw.InterruptError, apsw.IOError, apsw.SQLError])
def test_hybrid_cache_retries_failed_entity_lookup(store, entity_search, monkeypatch, error, caplog):
    caplog.set_level("DEBUG", logger=search_repo.__name__)
    lookup = search_repo._kg_linked_chunk_ids_for_query

    def fail_once(*args):
        monkeypatch.setattr(search_repo, "_kg_linked_chunk_ids_for_query", lookup)
        raise error("AsterProject")

    monkeypatch.setattr(search_repo, "_kg_linked_chunk_ids_for_query", fail_once)
    with search_repo.search_profile.collect() as diagnostics:
        assert store.hybrid_search(**entity_search)["ids"] == [["plain", "linked"]]
    assert "primaryFtsIncomplete" not in diagnostics
    assert store.hybrid_search(**entity_search)["ids"] == [["linked", "plain"]]
    assert caplog.text.count("Skipping hybrid search cache") == 1
    assert "AsterProject" not in caplog.text


@pytest.mark.parametrize("missing", [False, True])
def test_hybrid_cache_entity_tables(store, entity_search, missing):
    if missing:
        store.conn.execute("DROP TABLE kg_entity_chunks")
    reader = store._read_cursor().get_connection()
    statements = []

    def record_statement(cursor, sql, bindings):
        statements.append(sql)
        return True

    reader.set_exec_trace(record_statement)
    try:
        first = store.hybrid_search(**entity_search)
        if not missing:
            assert len(statements) == 8  # Same reader statements as before the cache guard.
        assert first["ids"] == ([["plain", "linked"]] if missing else [["linked", "plain"]])
        statements.clear()
        assert store.hybrid_search(**entity_search) == first
        assert statements == ["PRAGMA data_version"]
    finally:
        reader.set_exec_trace(None)


@pytest.mark.parametrize("field", ["tags", "created_at", "profile_json", "profile_shape"])
def test_hybrid_cache_reuses_result_with_invalid_stored_value(store, entity_search, field):
    if field in ("tags", "created_at"):
        store.conn.execute(f"UPDATE chunks SET {field} = 'invalid' WHERE id = 'plain'")
    else:
        store.conn.execute(
            "INSERT INTO agent_profiles (agent_id, profile_json, updated_at) VALUES ('fixture', ?, 0)",
            ("invalid" if field == "profile_json" else "[]",),
        )
    args = dict(entity_search, recency_rerank=True, agent_id="fixture")
    first = store.hybrid_search(**args)
    assert "plain" in first["ids"][0]
    with search_repo.search_profile.collect() as cached:
        assert store.hybrid_search(**args) == first
    assert cached == {"c": 1}


def test_hybrid_cache_skips_interrupted_schema_check(store, entity_search):
    store.conn.execute("DROP TABLE kg_entity_chunks")
    reader = store._read_cursor().get_connection()

    def interrupt_schema_check(cursor, sql, bindings):
        if "FROM sqlite_schema" in sql:
            raise apsw.InterruptError()
        return True

    reader.set_exec_trace(interrupt_schema_check)
    try:
        first = store.hybrid_search(**entity_search)
    finally:
        reader.set_exec_trace(None)
    assert not _hybrid_cache
    assert store.hybrid_search(**entity_search) == first
    assert _hybrid_cache


@pytest.mark.parametrize("error", [apsw.IOError, apsw.InterruptError])
def test_hybrid_cache_retries_failed_profile_read(store, entity_search, error):
    reader = store._read_cursor().get_connection()

    def fail_profile(cursor, sql, bindings):
        if "FROM agent_profiles" in sql:
            raise error()
        return True

    reader.set_exec_trace(fail_profile)
    try:
        assert store.hybrid_search(**entity_search, agent_id="fixture")["ids"][0]
    finally:
        reader.set_exec_trace(None)
    assert not _hybrid_cache
    assert store.hybrid_search(**entity_search, agent_id="fixture")["ids"] == [["linked", "plain"]]
    assert _hybrid_cache


def _fill_binary_vectors(store):
    rows = list(store.conn.execute("SELECT chunk_id, embedding FROM chunk_vectors"))
    store.conn.executemany(
        "INSERT INTO chunk_vectors_binary (chunk_id, embedding) VALUES (?, vec_quantize_binary(?))", rows
    )


def test_hybrid_cache_zero_vector_count(store):
    args = dict(query_embedding=_embed("empty"), query_text="empty", warm_rrf=True)
    assert store.hybrid_search(**args)["ids"] == [[]]
    with search_repo.search_profile.collect() as cached:
        assert store.hybrid_search(**args)["ids"] == [[]]
    assert cached == {"c": 1}


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize(
    "count, error",
    [
        ("checkpoint", apsw.IOError),
        ("audit", apsw.BusyError),
        ("source", apsw.InterruptError),
    ],
)
def test_hybrid_cache_retries_failed_vector_count(store, monkeypatch, binary, count, error):
    monkeypatch.setattr(search_repo, "_sleep", lambda _: None)
    near = [0.5] * 1024
    with store.conn:
        for i in range(80):
            _insert_chunk(store, chunk_id=f"old{i}", content="retired", embedding=near)
        if count == "source":
            store.conn.execute("UPDATE chunks SET source_class = 'desktop'")
        else:
            store.conn.execute("UPDATE chunks SET archived_at = '2026-01-01'")
        for i in range(3):
            _insert_chunk(store, chunk_id=f"live{i}", content="live", embedding=[-0.5] * 1024)
        if binary:
            _fill_binary_vectors(store)
        else:
            store.conn.execute("DROP TABLE chunk_vectors_binary")
            store._binary_index_available = False

    args = dict(
        query_embedding=near,
        query_text="zzzz",
        n_results=5,
        warm_rrf=True,
        include_checkpoints=count != "checkpoint",
        include_audit=count != "audit",
    )
    target = "FROM chunks WHERE source_class IN" if count == "source" else "SELECT 1 FROM chunks LIMIT"
    reader = store._read_cursor().get_connection()

    def fail_count(cursor, sql, bindings):
        if target in sql:
            raise error()
        return True

    reader.set_exec_trace(fail_count)
    try:
        assert store.hybrid_search(**args)["ids"] == [[]]
    finally:
        reader.set_exec_trace(None)
    assert set(store.hybrid_search(**args)["ids"][0]) == {"live0", "live1", "live2"}
    with search_repo.search_profile.collect() as cached:
        store.hybrid_search(**args)
    assert cached == {"c": 1}


def test_hybrid_cache_vector_count_statement_budget(store, entity_search):
    _fill_binary_vectors(store)
    store.conn.execute("INSERT INTO agent_profiles (agent_id, profile_json, updated_at) VALUES ('fixture', '{}', 0)")
    args = dict(entity_search, query_embedding=_embed("AsterProject"), agent_id="fixture", warm_rrf=True)
    reader = store._read_cursor().get_connection()
    statements = []

    def record(cursor, sql, bindings):
        statements.append(sql)
        return True

    reader.set_exec_trace(record)
    try:
        first = store.hybrid_search(**args)
        assert len(statements) == 20
        statements.clear()
        assert store.hybrid_search(**args) == first
        assert statements == ["PRAGMA data_version"]
    finally:
        reader.set_exec_trace(None)


def test_hybrid_cache_rejects_result_after_cross_connection_source_class_change(store):
    embedding = _embed("cross connection source class cache")
    _insert_chunk(
        store,
        chunk_id="cache-source-class-row",
        content="CrossConnectionSourceClassCacheNeedle",
        embedding=embedding,
    )

    first = store.hybrid_search(
        query_embedding=embedding,
        query_text="CrossConnectionSourceClassCacheNeedle",
        n_results=5,
    )
    assert "cache-source-class-row" in first["ids"][0]

    writer = apsw.Connection(str(store.db_path))
    writer.execute("UPDATE chunks SET source_class = 'desktop' WHERE id = ?", ("cache-source-class-row",))
    writer.close()

    second = store.hybrid_search(
        query_embedding=embedding,
        query_text="CrossConnectionSourceClassCacheNeedle",
        n_results=5,
    )
    assert "cache-source-class-row" not in second["ids"][0]


def test_hybrid_search_hides_agent_thinking_by_default_and_opt_in_reveals_it(store):
    embedding = _embed("hybrid agent thinking visibility")
    _insert_chunk(store, chunk_id="hybrid-said", content="HybridThinkingNeedle said aloud", embedding=embedding)
    _insert_chunk(store, chunk_id="hybrid-thought", content="HybridThinkingNeedle thought quietly", embedding=embedding)
    store.conn.cursor().execute("UPDATE chunks SET source_class = 'agent-thinking' WHERE id = 'hybrid-thought'")

    default = store.hybrid_search(query_embedding=embedding, query_text="HybridThinkingNeedle", n_results=5)
    opt_in = store.hybrid_search(
        query_embedding=embedding,
        query_text="HybridThinkingNeedle",
        n_results=5,
        include_hidden_source_classes=True,
    )

    assert "hybrid-said" in default["ids"][0]
    assert "hybrid-thought" not in default["ids"][0]
    assert {"hybrid-said", "hybrid-thought"} <= set(opt_in["ids"][0])


def test_hybrid_cache_rejects_result_on_new_reader_with_same_data_version(store):
    embedding = _embed("cross thread source class cache")
    _insert_chunk(
        store,
        chunk_id="cache-cross-thread-source-class-row",
        content="CrossThreadSourceClassCacheNeedle",
        embedding=embedding,
    )

    results = []

    def search():
        results.append(
            store.hybrid_search(
                query_embedding=embedding,
                query_text="CrossThreadSourceClassCacheNeedle",
                n_results=5,
            )
        )

    first_reader = threading.Thread(target=search)
    first_reader.start()
    first_reader.join()
    assert "cache-cross-thread-source-class-row" in results[-1]["ids"][0]

    writer = apsw.Connection(str(store.db_path))
    writer.execute(
        "UPDATE chunks SET source_class = 'desktop' WHERE id = ?",
        ("cache-cross-thread-source-class-row",),
    )
    writer.close()

    second_reader = threading.Thread(target=search)
    second_reader.start()
    second_reader.join()
    assert "cache-cross-thread-source-class-row" not in results[-1]["ids"][0]


def test_source_class_knn_count_cache_is_scoped_to_reader_connection(store):
    embedding = _embed("cross thread hidden count")
    _insert_chunk(
        store,
        chunk_id="cross-thread-hidden-count-row",
        content="CrossThreadHiddenCountNeedle",
        embedding=embedding,
    )

    effective_k = []

    def calculate_k():
        effective_k.append(store._source_class_filtered_knn_k(5, False))

    first_reader = threading.Thread(target=calculate_k)
    first_reader.start()
    first_reader.join()
    assert effective_k[-1] == 5

    writer = apsw.Connection(str(store.db_path))
    writer.execute(
        "UPDATE chunks SET source_class = 'desktop' WHERE id = ?",
        ("cross-thread-hidden-count-row",),
    )
    writer.close()

    second_reader = threading.Thread(target=calculate_k)
    second_reader.start()
    second_reader.join()
    assert effective_k[-1] == 6


def test_hybrid_cache_does_not_stamp_precommit_result_with_postcommit_state(store, monkeypatch):
    embedding = _embed("cache commit between result and stamp")
    _insert_chunk(
        store,
        chunk_id="cache-interleaved-source-class-row",
        content="CacheInterleavedSourceClassNeedle",
        embedding=embedding,
    )

    committed = False

    def commit_source_class_change(_chunk_ids):
        nonlocal committed
        if committed:
            return
        writer = apsw.Connection(str(store.db_path))
        writer.execute(
            "UPDATE chunks SET source_class = 'desktop' WHERE id = ?",
            ("cache-interleaved-source-class-row",),
        )
        writer.close()
        committed = True

    monkeypatch.setattr(store, "_queue_retrieval_strengthening", commit_source_class_change)
    first = store.hybrid_search(
        query_embedding=embedding,
        query_text="CacheInterleavedSourceClassNeedle",
        n_results=5,
    )
    assert "cache-interleaved-source-class-row" in first["ids"][0]
    assert committed

    monkeypatch.setattr(store, "_queue_retrieval_strengthening", lambda _chunk_ids: None)
    second = store.hybrid_search(
        query_embedding=embedding,
        query_text="CacheInterleavedSourceClassNeedle",
        n_results=5,
    )
    assert "cache-interleaved-source-class-row" not in second["ids"][0]


def test_hybrid_cache_rejects_same_thread_replacement_reader_with_reset_data_version(store):
    embedding = _embed("same thread replacement reader cache")
    _insert_chunk(
        store,
        chunk_id="cache-replacement-reader-row",
        content="CacheReplacementReaderNeedle",
        embedding=embedding,
    )

    first = store.hybrid_search(
        query_embedding=embedding,
        query_text="CacheReplacementReaderNeedle",
        n_results=5,
    )
    assert "cache-replacement-reader-row" in first["ids"][0]

    store._local.read_conn.close()
    store._local.read_conn = None
    writer = apsw.Connection(str(store.db_path))
    writer.execute(
        "UPDATE chunks SET source_class = 'desktop' WHERE id = ?",
        ("cache-replacement-reader-row",),
    )
    writer.close()

    second = store.hybrid_search(
        query_embedding=embedding,
        query_text="CacheReplacementReaderNeedle",
        n_results=5,
    )
    assert "cache-replacement-reader-row" not in second["ids"][0]


def test_hybrid_cache_retains_entries_for_multiple_readers_on_same_database(store, monkeypatch):
    embedding = _embed("pooled reader cache")
    _insert_chunk(
        store,
        chunk_id="cache-pooled-reader-row",
        content="PooledReaderCacheNeedle",
        embedding=embedding,
    )
    second_reader = VectorStore(store.db_path)
    try:
        search_args = {
            "query_embedding": embedding,
            "query_text": "PooledReaderCacheNeedle",
            "n_results": 5,
        }
        assert "cache-pooled-reader-row" in store.hybrid_search(**search_args)["ids"][0]
        assert "cache-pooled-reader-row" in second_reader.hybrid_search(**search_args)["ids"][0]
        assert len(_hybrid_cache) == 2

        def fail_on_cache_miss(**_kwargs):
            raise AssertionError("first reader's cache entry was evicted by the second reader")

        monkeypatch.setattr(store, "search", fail_on_cache_miss)
        monkeypatch.setattr(store, "_binary_search", fail_on_cache_miss)
        assert "cache-pooled-reader-row" in store.hybrid_search(**search_args)["ids"][0]
    finally:
        second_reader.close()


class TestBinaryIndexLifecycle:
    def test_binary_table_created(self, store):
        cursor = store.conn.cursor()
        tables = {
            row[0]
            for row in cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table' OR type = 'virtual table'")
        }
        assert "chunk_vectors_binary" in tables

    def test_build_binary_index(self, store):
        _insert_chunk(store, chunk_id="chunk-a", content="alpha", embedding=_embed("alpha"))
        _insert_chunk(store, chunk_id="chunk-b", content="beta", embedding=_embed("beta"))

        store.build_binary_index()

        assert _chunk_vector_count(store, "chunk_vectors") == 2
        assert _chunk_vector_count(store, "chunk_vectors_binary") == 2

    def test_new_chunks_inserted_into_both_tables(self, store):
        chunk_id = f"chunk-{uuid.uuid4().hex[:8]}"
        store.upsert_chunks(
            [
                {
                    "id": chunk_id,
                    "content": "binary dual insert test",
                    "metadata": {},
                    "source_file": "test.jsonl",
                    "project": "hybrid-test",
                    "content_type": "assistant_text",
                    "char_count": 23,
                    "source": "claude_code",
                    "created_at": "2026-04-05T00:00:00Z",
                }
            ],
            [_embed("dual insert")],
        )

        cursor = store.conn.cursor()
        float_rows = cursor.execute("SELECT COUNT(*) FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)).fetchone()[0]
        binary_rows = cursor.execute(
            "SELECT COUNT(*) FROM chunk_vectors_binary WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()[0]
        assert float_rows == 1
        assert binary_rows == 1


class TestHybridSearch:
    def test_hybrid_search_returns_results(self, store):
        query_embedding = _embed("hybrid auth query")
        _insert_chunk(
            store,
            chunk_id="both-match",
            content="hybrid auth query with reciprocal rank fusion",
            summary="RRF search design",
            tags=["search", "rrf"],
            embedding=query_embedding,
            importance=5.0,
        )
        _insert_chunk(
            store,
            chunk_id="noise",
            content="unrelated gardening notes",
            embedding=_embed("gardening"),
        )
        store.build_binary_index()
        store.conn.cursor().execute("DELETE FROM chunk_vectors")

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="hybrid auth query",
            n_results=5,
        )

        assert results["ids"][0]
        assert results["ids"][0][0] == "both-match"

    def test_hybrid_search_rrf_scoring(self, store):
        query_embedding = _embed("search fusion")
        _insert_chunk(
            store,
            chunk_id="both",
            content="search fusion architecture and ranking details",
            embedding=query_embedding,
            importance=5.0,
        )
        _insert_chunk(
            store,
            chunk_id="fts-only",
            content="search fusion exact keywords but distant embedding",
            embedding=_embed("very distant vector"),
            importance=5.0,
        )
        _insert_chunk(
            store,
            chunk_id="vec-only",
            content="semantic neighbor without exact keywords present",
            embedding=[v + 0.00005 for v in query_embedding],
            importance=5.0,
        )
        store.build_binary_index()
        store.conn.cursor().execute("DELETE FROM chunk_vectors")

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="search fusion",
            n_results=3,
        )

        ids = results["ids"][0]
        assert ids[0] == "both", ids
        assert set(ids) == {"both", "fts-only", "vec-only"}

    def test_hybrid_search_weighted_rrf_uses_vector_alpha(self, store, monkeypatch):
        monkeypatch.delenv("BRAINLAYER_RRF_ALPHA", raising=False)
        query_embedding = _embed("weighted rrf alpha control")
        _insert_chunk(
            store,
            chunk_id="vector-only",
            content="semantic neighbor without lexical tokens",
            embedding=query_embedding,
        )
        _insert_chunk(
            store,
            chunk_id="lexical-only",
            content="weighted rrf alpha control exact keyword hit",
            embedding=_embed("distant lexical"),
        )
        store.build_binary_index()
        monkeypatch.setattr(store, "_trigram_fts_available", False)

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="weighted rrf alpha control",
            n_results=2,
            warm_rrf=True,
        )

        assert 0.0 < RRF_VECTOR_ALPHA < 0.5
        assert results["ids"][0] == ["lexical-only", "vector-only"]

        monkeypatch.setenv("BRAINLAYER_RRF_ALPHA", "1.0")
        overridden = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="weighted rrf alpha control",
            n_results=2,
            warm_rrf=True,
        )

        assert overridden["ids"][0] == ["vector-only", "lexical-only"]

    def test_weighted_rrf_two_leg_math_is_deterministic(self):
        score = search_repo._weighted_rrf_score(
            semantic_rank=2,
            fts_rank=5,
            k=60,
            alpha=0.25,
        )

        assert score == pytest.approx(0.25 / 62 + 0.75 / 65)

    def test_rrf_alpha_env_override(self, monkeypatch):
        monkeypatch.setenv("BRAINLAYER_RRF_ALPHA", "0.4")

        assert search_repo._rrf_vector_alpha() == pytest.approx(0.4)

    def test_rrf_alpha_nonfinite_override_uses_default(self, monkeypatch):
        monkeypatch.setenv("BRAINLAYER_RRF_ALPHA", "nan")

        assert search_repo._rrf_vector_alpha() == pytest.approx(RRF_VECTOR_ALPHA)

    def test_warm_weighted_rrf_drops_trigram_fusion_leg(self, store):
        _insert_chunk(
            store,
            chunk_id="trigram-only",
            content="stalker-golem queue note",
            embedding=_embed("distant vector"),
        )
        store.build_binary_index()
        cursor = store.conn.cursor()
        cursor.execute("DELETE FROM chunk_vectors")
        cursor.execute("DELETE FROM chunk_vectors_binary")

        results = store.hybrid_search(
            query_embedding=_embed("nothing close"),
            query_text="alker-go",
            n_results=5,
            warm_rrf=True,
        )

        assert results["ids"][0] == []

    def test_warm_fts_fallback_preserves_fts_rank_when_alpha_is_one(self, store, monkeypatch):
        monkeypatch.setenv("BRAINLAYER_RRF_ALPHA", "1.0")
        _insert_chunk(
            store,
            chunk_id="exact-fts",
            content="alpha fallback",
            embedding=_embed("distant exact"),
        )
        _insert_chunk(
            store,
            chunk_id="verbose-fts",
            content="alpha fallback with several unrelated padding words",
            embedding=_embed("distant verbose"),
        )
        captured: list[tuple] = []

        def capture_ranked(scored, **_kwargs):
            captured.extend(scored)
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_ranked)

        store.hybrid_search(
            query_embedding=None,
            query_text="alpha fallback",
            n_results=2,
            warm_rrf=True,
        )

        assert [item[1] for item in captured] == ["exact-fts", "verbose-fts"]
        assert captured[0][0] > captured[1][0] > 0.0

    def test_hybrid_search_default_does_not_apply_recency_or_importance_boost(self, store, monkeypatch):
        monkeypatch.delenv("BRAINLAYER_SCORE_IMPORTANCE_BOOST", raising=False)
        monkeypatch.delenv("BRAINLAYER_SCORE_RECENCY_DECAY", raising=False)
        monkeypatch.setattr(search_repo, "RRF_VECTOR_ALPHA", 0.5)
        query_embedding = _embed("neutral rerank evidence")
        _insert_chunk(
            store,
            chunk_id="old-important",
            content="neutral rerank evidence padded old important exact hit with extra words",
            embedding=query_embedding,
            importance=10.0,
            created_at="2020-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="fresh-low",
            content="neutral rerank evidence",
            embedding=[value + 0.00001 for value in query_embedding],
            importance=0.0,
            created_at="2999-01-01T00:00:00Z",
        )
        store.build_binary_index()
        monkeypatch.setattr(store, "_trigram_fts_available", False)
        captured_scores: dict[str, float] = {}

        def capture_scores(scored, **_kwargs):
            captured_scores.update({chunk_id: score for score, chunk_id, *_rest in scored})
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_scores)

        store.hybrid_search(
            query_embedding=query_embedding,
            query_text="neutral rerank evidence",
            n_results=2,
        )

        assert captured_scores["old-important"] == pytest.approx(captured_scores["fresh-low"])

    def test_hybrid_search_importance_score_boost_env_opt_in(self, store, monkeypatch):
        monkeypatch.setenv("BRAINLAYER_SCORE_IMPORTANCE_BOOST", "1")
        monkeypatch.delenv("BRAINLAYER_SCORE_RECENCY_DECAY", raising=False)
        monkeypatch.setattr(search_repo, "RRF_VECTOR_ALPHA", 0.5)
        query_embedding = _embed("importance env rerank evidence")
        _insert_chunk(
            store,
            chunk_id="high-importance",
            content="importance env rerank evidence padded exact hit with extra words",
            embedding=query_embedding,
            importance=10.0,
            created_at="2020-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="low-importance",
            content="importance env rerank evidence",
            embedding=[value + 0.00001 for value in query_embedding],
            importance=0.0,
            created_at="2020-01-01T00:00:00Z",
        )
        store.build_binary_index()
        monkeypatch.setattr(store, "_trigram_fts_available", False)
        captured_scores: dict[str, float] = {}

        def capture_scores(scored, **_kwargs):
            captured_scores.update({chunk_id: score for score, chunk_id, *_rest in scored})
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_scores)

        store.hybrid_search(
            query_embedding=query_embedding,
            query_text="importance env rerank evidence",
            n_results=2,
        )

        base_rrf = 0.5 / 60.0 + 0.5 / 61.0
        assert captured_scores["high-importance"] == pytest.approx(base_rrf * 1.5)
        assert captured_scores["low-importance"] == pytest.approx(base_rrf)

    def test_hybrid_search_recency_score_boost_env_opt_in(self, store, monkeypatch):
        monkeypatch.delenv("BRAINLAYER_SCORE_IMPORTANCE_BOOST", raising=False)
        monkeypatch.setenv("BRAINLAYER_SCORE_RECENCY_DECAY", "1")
        monkeypatch.setattr(search_repo, "RRF_VECTOR_ALPHA", 0.5)
        query_embedding = _embed("recency env rerank evidence")
        _insert_chunk(
            store,
            chunk_id="old-result",
            content="recency env rerank evidence padded exact hit with extra words",
            embedding=query_embedding,
            importance=5.0,
            created_at="2020-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="fresh-result",
            content="recency env rerank evidence",
            embedding=[value + 0.00001 for value in query_embedding],
            importance=5.0,
            created_at="2999-01-01T00:00:00Z",
        )
        store.build_binary_index()
        monkeypatch.setattr(store, "_trigram_fts_available", False)
        captured_scores: dict[str, float] = {}

        def capture_scores(scored, **_kwargs):
            captured_scores.update({chunk_id: score for score, chunk_id, *_rest in scored})
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_scores)

        store.hybrid_search(
            query_embedding=query_embedding,
            query_text="recency env rerank evidence",
            n_results=2,
        )

        base_rrf = 0.5 / 60.0 + 0.5 / 61.0
        old_age_days = (
            datetime.now(timezone.utc) - datetime.fromisoformat("2020-01-01T00:00:00+00:00")
        ).total_seconds() / 86400
        old_recency_boost = 0.7 + 0.3 * math.exp(-0.023 * old_age_days)
        assert captured_scores["old-result"] == pytest.approx(base_rrf * old_recency_boost)
        assert captured_scores["fresh-result"] == pytest.approx(base_rrf)

    def test_recency_decay_env_does_not_enable_recent_candidate_fallback(self, store, monkeypatch):
        monkeypatch.setenv("BRAINLAYER_SCORE_RECENCY_DECAY", "1")
        _insert_chunk(
            store,
            chunk_id="recent-unrelated",
            content="fresh notes without query overlap",
            embedding=_embed("unrelated recent content"),
            created_at="2999-01-01T00:00:00Z",
        )

        results = store.hybrid_search(
            query_embedding=None,
            query_text="latest deployment status",
            n_results=5,
        )

        assert results["ids"][0] == []

    def test_hybrid_search_opt_in_recency_and_importance_rerank_change_scores(self, store, monkeypatch):
        monkeypatch.delenv("BRAINLAYER_SCORE_IMPORTANCE_BOOST", raising=False)
        monkeypatch.delenv("BRAINLAYER_SCORE_RECENCY_DECAY", raising=False)
        monkeypatch.setattr(search_repo, "RRF_VECTOR_ALPHA", 0.5)
        query_embedding = _embed("opt in rerank evidence")
        _insert_chunk(
            store,
            chunk_id="old-important",
            content="opt in rerank evidence padded old important exact hit with extra words",
            embedding=query_embedding,
            importance=10.0,
            created_at="2020-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="fresh-low",
            content="opt in rerank evidence",
            embedding=[value + 0.00001 for value in query_embedding],
            importance=0.0,
            created_at="2999-01-01T00:00:00Z",
        )
        store.build_binary_index()
        monkeypatch.setattr(store, "_trigram_fts_available", False)
        captured_scores: dict[str, float] = {}

        def capture_scores(scored, **_kwargs):
            captured_scores.update({chunk_id: score for score, chunk_id, *_rest in scored})
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_scores)

        store.hybrid_search(
            query_embedding=query_embedding,
            query_text="opt in rerank evidence",
            n_results=2,
            recency_rerank=True,
            importance_rerank=True,
        )

        base_rrf = 0.5 / 60.0 + 0.5 / 61.0
        old_age_days = (
            datetime.now(timezone.utc) - datetime.fromisoformat("2020-01-01T00:00:00+00:00")
        ).total_seconds() / 86400
        old_recency_boost = 0.7 + 0.3 * math.exp(-0.023 * old_age_days)
        assert captured_scores["old-important"] == pytest.approx(base_rrf * 1.5 * old_recency_boost)
        assert captured_scores["fresh-low"] == pytest.approx(base_rrf)

    def test_hybrid_search_fts_only_fallback(self, store):
        _insert_chunk(
            store,
            chunk_id="fts-hit",
            content="exact keyword fallback for full text only",
            embedding=_embed("distant vector"),
        )
        store.build_binary_index()
        cursor = store.conn.cursor()
        cursor.execute("DELETE FROM chunk_vectors")
        cursor.execute("DELETE FROM chunk_vectors_binary")

        results = store.hybrid_search(
            query_embedding=_embed("nothing close"),
            query_text="keyword fallback",
            n_results=5,
        )

        assert "fts-hit" in results["ids"][0]

    def test_hybrid_search_accepts_none_embedding_for_fts_only_fallback(self, store):
        _insert_chunk(
            store,
            chunk_id="fts-none-embedding-hit",
            content="exact keyword fallback when embedding is unavailable",
            embedding=_embed("distant vector"),
        )
        store.build_binary_index()

        results = store.hybrid_search(
            query_embedding=None,
            query_text="embedding unavailable",
            n_results=5,
        )

        assert results["ids"][0] == ["fts-none-embedding-hit"]

    def test_hybrid_search_fts_only_returns_provenance_metadata(self, store):
        cursor = store.conn.cursor()
        columns = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
        if "provenance_class" not in columns:
            cursor.execute("ALTER TABLE chunks ADD COLUMN provenance_class TEXT")
        if "superseded_by" not in columns:
            cursor.execute("ALTER TABLE chunks ADD COLUMN superseded_by TEXT")
        store._has_provenance_class = True
        store._has_superseded_by = True
        _insert_chunk(
            store,
            chunk_id="fts-provenance",
            content="exact provenance keyword fallback for full text only",
            embedding=_embed("distant vector"),
        )
        cursor.execute(
            "UPDATE chunks SET provenance_class = ?, superseded_by = ? WHERE id = ?",
            ("RAW-ETAN-DIRECT", "replacement-chunk", "fts-provenance"),
        )
        store.build_binary_index()
        cursor.execute("DELETE FROM chunk_vectors")
        cursor.execute("DELETE FROM chunk_vectors_binary")

        results = store.hybrid_search(
            query_embedding=_embed("nothing close"),
            query_text="provenance keyword fallback",
            n_results=5,
            include_archived=True,
        )

        assert results["ids"][0] == ["fts-provenance"]
        assert results["metadatas"][0][0]["provenance_class"] == "RAW-ETAN-DIRECT"
        assert results["metadatas"][0][0]["superseded_by"] == "replacement-chunk"

    def test_hybrid_search_fts_only_respects_sender_and_language_filters(self, store):
        _insert_chunk(
            store,
            chunk_id="sender-lang-hit",
            content="keyword fallback sender language exact hit",
            embedding=_embed("distant vector"),
            sender="etan",
            language="he",
        )
        _insert_chunk(
            store,
            chunk_id="sender-lang-miss",
            content="keyword fallback sender language exact hit",
            embedding=_embed("another distant vector"),
            sender="other",
            language="en",
        )
        store.build_binary_index()
        cursor = store.conn.cursor()
        cursor.execute("DELETE FROM chunk_vectors")
        cursor.execute("DELETE FROM chunk_vectors_binary")

        results = store.hybrid_search(
            query_embedding=_embed("nothing close"),
            query_text="keyword fallback sender language",
            n_results=5,
            sender_filter="etan",
            language_filter="he",
        )

        assert results["ids"][0] == ["sender-lang-hit"]

    def test_hybrid_search_trigram_only_respects_project_filter(self, store):
        _insert_chunk(
            store,
            chunk_id="trigram-hit",
            content="stalker-golem queue note",
            embedding=_embed("distant vector"),
            project="other-project",
        )
        store.build_binary_index()
        cursor = store.conn.cursor()
        cursor.execute("DELETE FROM chunk_vectors")
        cursor.execute("DELETE FROM chunk_vectors_binary")

        results = store.hybrid_search(
            query_embedding=_embed("nothing close"),
            query_text="alker-go",
            n_results=5,
            project_filter="brainlayer",
        )

        assert results["ids"][0] == []

    def test_project_plus_tag_scoped(self, store):
        query = "configuration settings"
        embedding = _embed(query)
        for chunk_id, project, tag in (
            ("match", "atlas", "testing"),
            ("wrong-project", "beacon", "testing"),
            ("wrong-tag", "atlas", "testing-tools"),
        ):
            _insert_chunk(
                store,
                chunk_id=chunk_id,
                content=f"{query} {chunk_id}",
                embedding=embedding,
                project=project,
                tags=[tag],
            )
        store.build_binary_index()
        results = store.hybrid_search(
            query_embedding=embedding,
            query_text=query,
            n_results=10,
            project_filter="atlas",
            tag_filter="testing",
        )
        assert results["ids"][0] == ["match"]

    def test_hybrid_search_vec_only(self, store):
        query_embedding = _embed("vector only query")
        _insert_chunk(
            store,
            chunk_id="vec-hit",
            content="content without overlapping keywords",
            embedding=query_embedding,
        )
        store.build_binary_index()
        store.conn.cursor().execute("DELETE FROM chunk_vectors")

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="keywords not present anywhere",
            n_results=5,
        )

        assert "vec-hit" in results["ids"][0]

    def test_hybrid_search_filters_meta_noise_by_default(self, store):
        query_embedding = _embed("brain search prompt")
        _insert_chunk(
            store,
            chunk_id="meta-noise",
            content="brain_search(query='auth') returned a tool transcript block",
            embedding=query_embedding,
            importance=5.0,
        )
        _insert_chunk(
            store,
            chunk_id="real-hit",
            content="authentication decision: use sqlite session tokens with refresh rotation",
            embedding=[v + 0.00005 for v in query_embedding],
            importance=5.0,
        )
        store.build_binary_index()
        store.conn.cursor().execute("DELETE FROM chunk_vectors")

        filtered = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="brain search prompt",
            n_results=5,
        )
        unfiltered = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="brain search prompt",
            n_results=5,
            filter_meta_noise=False,
        )

        assert "meta-noise" not in filtered["ids"][0]
        assert "real-hit" in filtered["ids"][0]
        assert "meta-noise" in unfiltered["ids"][0]

    def test_hybrid_search_filters_meta_noise_case_insensitively(self, store):
        query_embedding = _embed("entity lookup prompt")
        _insert_chunk(
            store,
            chunk_id="meta-noise-upper",
            content="BRAIN_ENTITY(query='Rina') returned a tool transcript block",
            embedding=query_embedding,
            importance=5.0,
        )
        _insert_chunk(
            store,
            chunk_id="real-hit-lower",
            content="rina profile: whatsapp name is aviel and taba is inactive",
            embedding=[v + 0.00005 for v in query_embedding],
            importance=5.0,
        )
        store.build_binary_index()
        store.conn.cursor().execute("DELETE FROM chunk_vectors")

        filtered = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="entity lookup prompt",
            n_results=5,
        )

        assert "meta-noise-upper" not in filtered["ids"][0]
        assert "real-hit-lower" in filtered["ids"][0]

    def test_hybrid_search_demotes_precompact_and_quarantined_tagged_chunks(self, store):
        query_embedding = _embed("noise-aware rerank control")

        _insert_chunk(
            store,
            chunk_id="precompact-noise",
            content="noise-aware rerank control with direct match",
            embedding=query_embedding,
            tags=["precompact-checkpoint"],
            created_at="2026-05-16T00:00:00Z",
            importance=1.0,
        )
        _insert_chunk(
            store,
            chunk_id="quarantined-noise",
            content="noise-aware rerank control with direct match",
            embedding=query_embedding,
            tags=["quarantined"],
            created_at="2026-05-16T00:00:00Z",
            importance=1.0,
        )
        _insert_chunk(
            store,
            chunk_id="clean-hit",
            content="noise-aware rerank control semantic anchor phrase",
            embedding=[value + 0.0002 for value in query_embedding],
            created_at="2026-05-17T00:00:00Z",
            importance=10.0,
        )
        store.build_binary_index()

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="noise-aware rerank control",
            n_results=3,
            include_archived=False,
        )

        ids = results["ids"][0]
        assert ids[0] == "clean-hit", ids
        assert set(ids[1:]) == {"precompact-noise", "quarantined-noise"}, ids

    def test_hybrid_search_demotes_chunks_with_quarantine_metadata(self, store):
        query_embedding = _embed("metadata noise rerank")
        clean_content = "metadata noise rerank control anchor"
        noisy_content = "metadata noise rerank control anchor"

        _insert_chunk(
            store,
            chunk_id="meta-hit",
            content=clean_content,
            embedding=[value + 0.00002 for value in query_embedding],
            created_at="2026-05-17T00:00:00Z",
            importance=10.0,
        )
        _insert_chunk(
            store,
            chunk_id="meta-flag-noise",
            content=noisy_content,
            embedding=query_embedding,
            created_at="2026-05-16T00:00:00Z",
            importance=10.0,
            metadata_obj={"quarantine": True},
            tags=["search"],
        )
        store.build_binary_index()

        results = store.hybrid_search(
            query_embedding=query_embedding,
            query_text="metadata noise rerank",
            n_results=2,
            include_archived=False,
        )

        ids = results["ids"][0]
        assert ids[0] == "meta-hit", ids
        assert ids[1] == "meta-flag-noise", ids

    def test_noise_demoter_does_not_treat_arbitrary_true_metadata_as_quarantine(self):
        assert not _contains_precompact_or_quarantined_meta({"feature_enabled": "true"}, "ordinary content")

    def test_recency_intent_fallback_preserves_entity_filter(self, store):
        store.upsert_entity("person-a", "person", "Person A")
        store.upsert_entity("person-b", "person", "Person B")
        _insert_chunk(
            store,
            chunk_id="recent-a",
            content="fresh unrelated notes for person a",
            embedding=_embed("fresh a"),
            created_at="2999-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="recent-b",
            content="fresh unrelated notes for person b",
            embedding=_embed("fresh b"),
            created_at="2999-01-01T00:00:00Z",
        )
        store.link_entity_chunk("person-a", "recent-a")
        store.link_entity_chunk("person-b", "recent-b")

        results = store.hybrid_search(
            query_embedding=_embed("latest work"),
            query_text="latest work",
            n_results=5,
            entity_id="person-a",
            recency_rerank=True,
        )

        assert "recent-a" in results["ids"][0]
        assert "recent-b" not in results["ids"][0]

    def test_recency_intent_fallback_preserves_sentiment_filter(self, store):
        _insert_chunk(
            store,
            chunk_id="recent-positive",
            content="fresh unrelated positive notes",
            embedding=_embed("fresh positive"),
            created_at="2999-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="recent-negative",
            content="fresh unrelated negative notes",
            embedding=_embed("fresh negative"),
            created_at="2999-01-01T00:00:00Z",
        )
        cursor = store.conn.cursor()
        cursor.execute("UPDATE chunks SET sentiment_label = 'positive' WHERE id = 'recent-positive'")
        cursor.execute("UPDATE chunks SET sentiment_label = 'negative' WHERE id = 'recent-negative'")

        results = store.hybrid_search(
            query_embedding=_embed("latest work"),
            query_text="latest work",
            n_results=5,
            sentiment_filter="positive",
            recency_rerank=True,
        )

        assert "recent-positive" in results["ids"][0]
        assert "recent-negative" not in results["ids"][0]

    def test_recency_intent_fallback_preserves_content_type_filter(self, store, monkeypatch):
        _insert_chunk(
            store,
            chunk_id="recent-ai-code",
            content="fresh unrelated code notes",
            embedding=_embed("fresh code"),
            created_at="2999-01-01T00:00:00Z",
            content_type="ai_code",
        )
        _insert_chunk(
            store,
            chunk_id="recent-assistant",
            content="fresh unrelated assistant notes",
            embedding=_embed("fresh assistant"),
            created_at="2999-01-01T00:00:00Z",
            content_type="assistant_text",
        )
        monkeypatch.setattr(
            store,
            "search",
            lambda **_kwargs: {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        )

        results = store.hybrid_search(
            query_embedding=_embed("latest work"),
            query_text="latest work",
            n_results=5,
            content_type_filter="ai_code",
            recency_rerank=True,
        )

        assert "recent-ai-code" in results["ids"][0]
        assert "recent-assistant" not in results["ids"][0]

    def test_recency_intent_uses_term_boundaries(self):
        assert _has_recency_intent("latest work progress")
        assert _has_recency_intent("what changed this week")
        assert not _has_recency_intent("concurrent writer arbitration")
        assert not _has_recency_intent("recurrent pattern analysis")

    def test_recency_intent_fallback_compares_created_at_as_datetime(self, store, monkeypatch):
        cutoff_date = store.conn.cursor().execute("SELECT date('now', '-7 days')").fetchone()[0]
        _insert_chunk(
            store,
            chunk_id="stale-boundary",
            content="stale boundary payload",
            embedding=_embed("stale boundary"),
            created_at=f"{cutoff_date}T00:00:00Z",
        )
        monkeypatch.setattr(
            store,
            "search",
            lambda **_kwargs: {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        )

        results = store.hybrid_search(
            query_embedding=_embed("latest unrelated"),
            query_text="latest unrelated",
            n_results=5,
            recency_rerank=True,
        )

        assert "stale-boundary" not in results["ids"][0]

    def test_recency_intent_fallback_respects_date_to(self, store, monkeypatch):
        cursor = store.conn.cursor()
        before_date_to = cursor.execute("SELECT datetime('now', '-2 days')").fetchone()[0].replace(" ", "T") + "Z"
        date_to = cursor.execute("SELECT datetime('now', '-1 days')").fetchone()[0].replace(" ", "T") + "Z"
        after_date_to = cursor.execute("SELECT datetime('now')").fetchone()[0].replace(" ", "T") + "Z"
        _insert_chunk(
            store,
            chunk_id="recent-before-date-to",
            content="fresh before date_to payload",
            embedding=_embed("fresh before date to"),
            created_at=before_date_to,
        )
        _insert_chunk(
            store,
            chunk_id="recent-after-date-to",
            content="fresh after date_to payload",
            embedding=_embed("fresh after date to"),
            created_at=after_date_to,
        )
        monkeypatch.setattr(
            store,
            "search",
            lambda **_kwargs: {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        )

        results = store.hybrid_search(
            query_embedding=_embed("latest unrelated"),
            query_text="latest unrelated",
            n_results=5,
            date_to=date_to,
            recency_rerank=True,
        )

        assert "recent-before-date-to" in results["ids"][0]
        assert "recent-after-date-to" not in results["ids"][0]

    def test_recency_intent_fallback_retries_busy_query(self, store, monkeypatch):
        _insert_chunk(
            store,
            chunk_id="recent-after-busy",
            content="fresh after transient busy payload",
            embedding=_embed("fresh busy"),
            created_at="2999-01-01T00:00:00Z",
        )
        monkeypatch.setattr(
            store,
            "search",
            lambda **_kwargs: {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        )
        real_cursor = store.conn.cursor()

        class BusyOnceCursor:
            def __init__(self):
                self.busy_count = 0

            def execute(self, sql, params=()):
                if "WHERE datetime(created_at) >= datetime('now', '-7 days')" in str(sql) and self.busy_count == 0:
                    self.busy_count += 1
                    raise apsw.BusyError("database is locked")
                return real_cursor.execute(sql, params)

        busy_cursor = BusyOnceCursor()
        sleeps: list[float] = []
        monkeypatch.setattr(store, "_read_cursor", lambda: busy_cursor)
        monkeypatch.setattr("brainlayer.search_repo._sleep", sleeps.append)

        results = store.hybrid_search(
            query_embedding=_embed("latest unrelated"),
            query_text="latest unrelated",
            n_results=5,
            recency_rerank=True,
        )

        assert busy_cursor.busy_count == 1
        assert sleeps == [0.05]
        assert "recent-after-busy" in results["ids"][0]

    def test_recency_intent_fallback_appends_ranks_after_fts_hits(self, store, monkeypatch):
        _insert_chunk(
            store,
            chunk_id="exact-fts-hit",
            content="latest arbitration mutex exact lexical match",
            embedding=_embed("distant exact"),
            created_at="2999-01-01T00:00:00Z",
        )
        _insert_chunk(
            store,
            chunk_id="recent-only",
            content="fresh unrelated operational note",
            embedding=_embed("distant recent"),
            created_at="2999-01-02T00:00:00Z",
        )
        monkeypatch.setattr(
            store,
            "search",
            lambda **_kwargs: {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
        )
        monkeypatch.setattr(store, "_trigram_fts_available", False)
        captured_scores: dict[str, float] = {}

        def capture_scores(scored, **_kwargs):
            captured_scores.update({chunk_id: score for score, chunk_id, *_rest in scored})
            return scored

        monkeypatch.setattr(store, "_mmr_rerank_scored_results", capture_scores)

        store.hybrid_search(
            query_embedding=_embed("latest arbitration mutex"),
            query_text="latest arbitration mutex",
            n_results=5,
            recency_rerank=True,
        )

        assert captured_scores["exact-fts-hit"] > captured_scores["recent-only"]

    def test_mmr_rerank_dedupes_near_duplicates(self, store, monkeypatch):
        monkeypatch.setattr("brainlayer.search_repo._MMR_LAMBDA", 0.65)

        def embedding(primary: float, secondary: float = 0.0) -> list[float]:
            vector = [0.0] * 1024
            vector[0] = primary
            vector[1] = secondary
            return vector

        _insert_chunk(
            store,
            chunk_id="dup-primary",
            content="oauth token rotation incident rollback and session repair",
            embedding=embedding(1.0, 0.0),
            importance=6.0,
        )
        _insert_chunk(
            store,
            chunk_id="dup-secondary",
            content="oauth token rotation incident rollback and session repair duplicate notes",
            embedding=embedding(0.999, 0.001),
            importance=6.0,
        )
        _insert_chunk(
            store,
            chunk_id="distinct-relevant",
            content="oauth token rotation migration checklist and recovery guide",
            embedding=embedding(0.72, 0.69),
            importance=5.5,
        )
        _insert_chunk(
            store,
            chunk_id="distinct-supporting",
            content="oauth token rotation audit trail and operator runbook",
            embedding=embedding(0.65, 0.75),
            importance=5.0,
        )

        scored = [
            (0.99, "dup-primary", "oauth token rotation incident rollback and session repair", {}, 0.01),
            (
                0.98,
                "dup-secondary",
                "oauth token rotation incident rollback and session repair duplicate notes",
                {},
                0.02,
            ),
            (0.94, "distinct-relevant", "oauth token rotation migration checklist and recovery guide", {}, 0.12),
            (0.9, "distinct-supporting", "oauth token rotation audit trail and operator runbook", {}, 0.15),
        ]

        reranked = store._mmr_rerank_scored_results(scored, n_results=3)
        ids = [item[1] for item in reranked[:3]]

        assert ids[0] == "dup-primary", ids
        assert "distinct-relevant" in ids[:2], ids
        assert set(ids[:2]) != {"dup-primary", "dup-secondary"}, ids

    def test_mmr_rerank_keeps_nonvector_hits_in_original_score_slots(self, store, monkeypatch):
        monkeypatch.setattr("brainlayer.search_repo._MMR_LAMBDA", 0.65)

        def embedding(primary: float, secondary: float = 0.0) -> list[float]:
            vector = [0.0] * 1024
            vector[0] = primary
            vector[1] = secondary
            return vector

        cursor = store.conn.cursor()
        cursor.execute(
            """
            INSERT INTO chunks (
                id, content, metadata, source_file, project, content_type,
                char_count, source, created_at
            ) VALUES (?, ?, '{}', 'test.jsonl', 'hybrid-test', 'assistant_text', ?, 'claude_code', ?)
            """,
            (
                "lexical-only",
                "oauth token rotation troubleshooting transcript from a manual note",
                60,
                "2026-04-05T00:00:00Z",
            ),
        )
        _insert_chunk(
            store,
            chunk_id="dup-primary",
            content="oauth token rotation incident rollback and session repair",
            embedding=embedding(1.0, 0.0),
            importance=6.0,
        )
        _insert_chunk(
            store,
            chunk_id="dup-secondary",
            content="oauth token rotation incident rollback and session repair duplicate notes",
            embedding=embedding(0.999, 0.001),
            importance=6.0,
        )
        _insert_chunk(
            store,
            chunk_id="distinct-relevant",
            content="oauth token rotation migration checklist and recovery guide",
            embedding=embedding(0.72, 0.69),
            importance=5.5,
        )

        scored = [
            (1.0, "lexical-only", "oauth token rotation troubleshooting transcript from a manual note", {}, 0.0),
            (0.99, "dup-primary", "oauth token rotation incident rollback and session repair", {}, 0.01),
            (
                0.98,
                "dup-secondary",
                "oauth token rotation incident rollback and session repair duplicate notes",
                {},
                0.02,
            ),
            (0.94, "distinct-relevant", "oauth token rotation migration checklist and recovery guide", {}, 0.12),
        ]

        reranked = store._mmr_rerank_scored_results(scored, n_results=2)
        ids = [item[1] for item in reranked[:2]]

        assert ids[0] == "lexical-only", ids
        assert "dup-secondary" not in ids, ids


def test_profile_preserves_order_and_does_not_cache_timings(store):
    from brainlayer import search_profile

    embedding = _embed("fixture")
    for i in range(3):
        _insert_chunk(store, chunk_id=f"row-{i}", content=f"fixture {i}", embedding=embedding)
    args = dict(query_embedding=embedding, query_text="fixture", n_results=3)
    expected = store.hybrid_search(**args)
    assert len(expected["ids"][0]) == 3
    _hybrid_cache.clear()
    with search_profile.collect() as cold:
        assert store.hybrid_search(**args) == expected
    with search_profile.collect() as cached:
        assert store.hybrid_search(**args) == expected
    assert {"k", "f", "r"} <= cold.keys()
    assert cached == {"c": 1}
