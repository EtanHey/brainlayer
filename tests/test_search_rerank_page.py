"""Page boundaries with real FTS and float vectors, using controlled model scores."""

import apsw
import pytest

from brainlayer import rerank, search_repo
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, TieredEmbedder
from brainlayer.mcp import search_handler
from brainlayer.vector_store import VectorStore
from tests.test_hybrid_search import _insert_chunk
from tests.test_rerank import Words
from tests.test_search_handler import (
    FakeEmbeddingModel,
    OriginEmbeddingModel,
    RaisingEmbeddingModel,
    RecordingSearchStore,
)

WARNING = "No strong match: none of these notes looks like an answer, so it may not be in the memory."
QUESTION = "which orchard grows purple pears"


def check_answer(answer, weak):
    content, fields = answer
    assert content[0].text.splitlines().count(WARNING) == int(weak)
    assert fields.get("weak_match") is True if weak else "weak_match" not in fields


@pytest.fixture
def store(tmp_path):
    with VectorStore(tmp_path / "page.db") as db:
        db._binary_index_available = False
        yield db


def add(store, cid, text, axis, tag=None):
    vector = [0.0] * 1024
    vector[axis] = 1.0
    _insert_chunk(store, chunk_id=cid, content=text, embedding=vector, tags=[tag] if tag else None)


def page(store, scorer, n=5, query="orchard", **kwargs):
    return store.hybrid_search(
        query_text=query,
        query_embedding=[1.0] + [0.0] * 1023,
        n_results=n,
        warm_rrf=True,
        project_filter="hybrid-test",
        scorer=scorer,
        **kwargs,
    )["ids"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "score, query, weak",
    [
        (8.6, QUESTION, True),
        (8.61, QUESTION, False),
        (8.6, "which orchard grows pears", False),
        (None, QUESTION, False),
    ],
)
async def test_weak_match_page_and_cache(store, monkeypatch, score, query, weak):
    add(store, "a", "orchard in the valley", 0)
    add(store, "b", "pear trees uphill", 1)
    vector = [1.0] + [0.0] * 1023
    calls = []

    def fixed(q, texts):
        calls.append(q)
        if score is None:
            raise ValueError("scorer failed")
        return [score] * len(texts)

    kwargs = dict(query_text=query, query_embedding=vector, n_results=5, warm_rrf=True, project_filter="hybrid-test")
    baseline = store.hybrid_search(**kwargs)
    first = store.hybrid_search(**kwargs, scorer=fixed)
    assert store.hybrid_search(**kwargs, scorer=fixed) == first
    assert calls == [query] * (2 if score is None else 1)
    assert len(first["ids"][0]) == 2
    assert first == {**baseline, **({"weak_match": True} if weak else {})}
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: OriginEmbeddingModel(vector))
    token = search_handler.helper_scorer.set(fixed)
    try:
        answer = await search_handler._brain_search(
            query=query, project="hybrid-test", consumer="worker", allow_helper_route=False
        )
        check_answer(answer, weak)
        assert [item["chunk_id"] for item in answer[1]["results"]] == first["ids"][0]
    finally:
        search_handler.helper_scorer.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["plain", "empty", "fallback", "session", "incomplete", "facts"])
async def test_weak_match_guards(monkeypatch, case):
    store = RecordingSearchStore()
    page = store.hybrid_search()
    if case == "empty":
        page = {key: [[]] for key in page}
    page["weak_match"] = True
    if case == "incomplete":
        page["degraded"] = True
    if case == "session":

        def failed(results):
            raise apsw.Error("missing session")

        monkeypatch.setattr(store, "enrich_results_with_session_context", failed)
    monkeypatch.setattr(store, "hybrid_search", lambda **kwargs: page)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(
        search_handler, "_get_embedding_model", RaisingEmbeddingModel if case == "fallback" else FakeEmbeddingModel
    )
    card = search_handler._EntityCard("id", "Tree", [{"target": "pear"}]) if case == "facts" else None
    answer = await search_handler._search(query=QUESTION, tag="fruit", card=card)
    check_answer(answer, case == "plain")


def weak_scores(query, texts):
    return [8.6] * len(texts)


def test_weak_match_failed_count(store, monkeypatch):
    add(store, "a", f"guide to {QUESTION}", 0)
    add(store, "b", f"more about {QUESTION}", 1)
    kwargs = dict(
        query_text=QUESTION, query_embedding=[1.0] + [0.0] * 1023, project_filter="hybrid-test", scorer=weak_scores
    )

    def failed_count():
        raise apsw.SQLError("count unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_filtered_knn_population_bound", failed_count)
        failed = store.hybrid_search(**kwargs)
        chunks = store.kg_hybrid_search(**kwargs)["chunks"]
    assert len(chunks["ids"][0]) == len(failed["ids"][0]) == 2
    assert "_primary_incomplete" not in chunks
    assert "weak_match" not in failed
    assert failed.pop("_primary_incomplete") is True
    assert store.hybrid_search(**kwargs) == failed | {"weak_match": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["cut", "count"])
async def test_weak_match_empty_scope_requires_complete_search(store, monkeypatch, cause):
    with store.conn:
        for i in range(100):
            add(store, str(i), f"garden notes {i} about {QUESTION}", i)
    model = OriginEmbeddingModel([1.0] + [0.0] * 1023)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    hybrid = store.hybrid_search
    recent = []

    def failed_count():
        raise apsw.SQLError("count unavailable")

    def search(**kwargs):
        if kwargs["date_from"]:
            kwargs["date_from"] = "2999-01-01"
            with monkeypatch.context() as patch:
                patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0.0 if fail == "cut" else 60_000.0)
                if fail == "count":
                    patch.setattr(store, "_checkpoint_count_cache", None)
                    patch.setattr(store, "_filtered_knn_population_bound", failed_count)
                result = hybrid(**kwargs)
            recent.append((result["ids"][0], result.get("_primary_incomplete")))
            return result
        return hybrid(**kwargs)

    monkeypatch.setattr(store, "hybrid_search", search)
    token = search_handler.helper_scorer.set(weak_scores)
    try:
        kwargs = dict(
            query=QUESTION,
            project="hybrid-test",
            consumer="worker",
            fan_out=True,
            allow_helper_route=False,
            brainbar_helper_fast_profile=True,
        )
        fail = cause
        cut = await search_handler._brain_search(**kwargs)
        fail = None
        complete = await search_handler._brain_search(**kwargs)
    finally:
        search_handler.helper_scorer.reset(token)
    assert recent == [([], True), ([], None)]
    assert cut[1]["total"] == 5 and not cut[1]["degraded"]
    assert "_primary_incomplete" not in cut[1]
    check_answer(complete, True)
    check_answer(cut, False)
    assert complete[1] == cut[1] | {"weak_match": True}
    assert complete[0][0].text == cut[0][0].text + "\n" + WARNING


def test_weak_match_primary_cut_through_helper(store, tmp_path, monkeypatch):
    # Enough matches to cross the SQLite progress callback's 1,000-instruction interval.
    with store.conn:
        for i in range(100):
            add(store, str(i), f"garden notes {i} about {QUESTION}", i)
    model = OriginEmbeddingModel([1.0] + [0.0] * 1023)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: model)
    helper = HybridSearchHelper(tmp_path / "unused.sock", tmp_path / "page.db")
    helper._embedder = TieredEmbedder(60, active=model, idle=model)
    monkeypatch.setattr(helper._embedder, "search_scorer", lambda: weak_scores)
    arguments = {"query": QUESTION, "consumer": "worker", "project": "hybrid-test"}
    request = {"method": "brain_search", "arguments": arguments}
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0.0)
    cut = helper._handle_request(request)
    fields = cut["metadata"]["structuredContent"]
    assert cut["metadata"].get("fts_incomplete") is fields.get("fts_incomplete") is True, cut
    assert "_primary_incomplete" not in fields
    assert "weak_match" not in fields and WARNING not in cut["text"]
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000.0)
    complete = helper._handle_request(request)
    normal = complete["metadata"]["structuredContent"]
    assert normal["weak_match"] is True and complete["text"].splitlines().count(WARNING) == 1
    assert normal["total"] == fields["total"] == 5
    search_repo.clear_hybrid_search_cache()
    monkeypatch.setattr(helper._embedder, "search_scorer", lambda: lambda q, texts: [9.0] * len(texts))
    strong = helper._handle_request(request)
    assert normal == strong["metadata"]["structuredContent"] | {"weak_match": True}
    assert complete["text"] == strong["text"] + "\n" + WARNING


@pytest.mark.parametrize("size", [2, 5])
def test_weak_match_degraded_semantic_leg(store, monkeypatch, size):
    for i in range(size):
        add(store, str(i), f"guide {i} to {QUESTION}", i)
    store._binary_index_available = True
    empty = {key: [[]] for key in ("ids", "documents", "metadatas", "distances")}
    monkeypatch.setattr(store, "_binary_search", lambda **kwargs: {**empty, "degraded": True})
    kwargs = dict(query_text=QUESTION, query_embedding=[1.0] + [0.0] * 1023, n_results=5, scorer=weak_scores)
    result = store.hybrid_search(**kwargs)
    assert len(result["ids"][0]) == size
    assert result.get("degraded", False) == (size < 5)
    assert "weak_match" not in result
    monkeypatch.setattr(store, "_binary_search", lambda **kwargs: empty)
    assert store.hybrid_search(**kwargs)["weak_match"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_weak_match_failed_fact_read(monkeypatch, failed):
    store = RecordingSearchStore()
    result = store.hybrid_search() | {"weak_match": True}
    monkeypatch.setattr(store, "hybrid_search", lambda **kwargs: result)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", FakeEmbeddingModel)
    monkeypatch.setattr(search_handler._EntityCard, "visible_links", lambda self, results: set())
    card = search_handler._EntityCard("id", "Tree", None if failed else [])
    answer = await search_handler._search(query=QUESTION, card=card)
    assert answer[1].get("kg_degraded", False) == failed
    check_answer(answer, not failed)


def test_weak_match_unscored_tail(store):
    for i in range(31):
        add(store, str(i), f"garden notes {i}", i)
    kwargs = dict(query_text=QUESTION, query_embedding=[1.0] + [0.0] * 1023, scorer=weak_scores)
    full = store.hybrid_search(**kwargs, n_results=31)
    head = store.hybrid_search(**kwargs, n_results=30)
    assert len(full["ids"][0]) == 31
    assert head["ids"][0] == full["ids"][0][:30]
    assert head["weak_match"] is True
    assert "weak_match" not in full


@pytest.mark.parametrize("opening", [True, False])
def test_weak_match_ignores_strong_note_outside_page(store, opening):
    add(store, "first", ("" if opening else "guide to ") + QUESTION, 0)
    add(store, "other", "uphill trees", 1, "quarantined")

    def fixed(q, texts):
        return [8.6 if QUESTION in text else 9.0 for text in texts]

    kwargs = dict(query_text=QUESTION, query_embedding=[1.0] + [0.0] * 1023, warm_rrf=True, scorer=fixed)
    first = store.hybrid_search(**kwargs, n_results=1)
    both = store.hybrid_search(**kwargs, n_results=2)
    assert first["ids"] == [["first"]]
    assert both["ids"] == [["first", "other"]]
    assert first.get("weak_match", False) == (not opening)
    assert "weak_match" not in both


@pytest.mark.parametrize("fast", [True, False])
def test_only_opening_survives_semantic_competition(store, fast):
    add(store, "opening", "orchard runbook", 0)
    for i in range(5):
        add(store, f"meaning{i}", f"sunny groves {i}", i + 1)
    seen = []
    matches = []

    def prefer_semantic(q, texts):
        seen.extend(texts)
        return [int(t.startswith("sunny")) for t in texts]

    def record(cursor, sql, bindings):
        if "WHERE chunks_fts MATCH" in sql:
            matches.append(bindings[0])
        return True

    reader = store._get_read_conn()
    reader.set_exec_trace(record)
    try:
        ids = page(store, prefer_semantic, brainbar_helper_fast_profile=fast)
    finally:
        reader.set_exec_trace(None)
    assert len(seen) == 6 and seen[0] == "orchard runbook"
    assert matches and not any("content : ^" in match for match in matches)
    assert ids[0] == "opening", ids


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("—Café, orchard guide", "literal"),
        ("preface cafe orchard guide", "semantic"),
        (" " * 244 + "cafe orchardist cafe orchard", "semantic"),
    ],
)
def test_small_page_uses_complete_fts_tokens(store, text, expected):
    add(store, "literal", text, 0)
    add(store, "semantic", "sunny groves", 1)
    result = page(store, lambda q, texts: [int(t.startswith("sunny")) for t in texts], query='cafe "orchard"')
    assert result[0] == expected


@pytest.mark.parametrize("tag", ["quarantined", "precompact"])
def test_demoted_opening_cannot_defer_ordinary_copy(store, tag):
    add(store, "answer", "the orchard answer", 0)
    add(store, "other", "a different orchard unrelated", 1)
    add(store, "blocked", "orchard answer copy", 0, tag)

    def prefer_answer(q, texts):
        return [int("answer" in t) for t in texts]

    assert page(store, prefer_answer, n=1, brainbar_helper_fast_profile=True) == ["answer"]


def test_ordinary_copy_cannot_change_demoted_order(store):
    add(store, "answer", "the orchard answer", 0)
    add(store, "copy", "the orchard copy", 0, "quarantined")
    add(store, "other", "some other orchard", 1, "quarantined")
    assert page(store, lambda q, texts: [int("copy" in t) for t in texts]) == ["answer", "copy", "other"]


def test_hit_aligned_passage_keeps_both_words():
    note = "leaf " * 300 + "orange " + "leaf " * 220 + "פרדס " + "leaf " * 300
    passage = rerank.parts(Words(), "orange פרדס", [note])[0]
    assert {"orange", "פרדס"} <= set(passage.split()[:251])


def test_tied_passage_keeps_context_even_in_later_region():
    early = "leaf " * 300 + "orange " + "leaf " * 220 + "פרדס "
    late = "orange פרדס " + "leaf " * 300
    note = early + "leaf " * 8000 + late
    assert rerank.parts(Words(), "orange פרדס", [note]) == ["leaf " * 62 + late]


def test_tied_passage_keeps_context_in_same_region():
    late = "orange פרדס " + "leaf " * 300
    note = "leaf " * 300 + "orange " + "leaf " * 220 + "פרדס " + "leaf " * 300 + late
    assert rerank.parts(Words(), "orange פרדס", [note]) == ["leaf " * 62 + late]
