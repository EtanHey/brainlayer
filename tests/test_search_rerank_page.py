"""Page boundaries with real FTS and float vectors, using controlled model scores."""

import pytest

from brainlayer import rerank
from brainlayer.vector_store import VectorStore
from tests.test_hybrid_search import _insert_chunk
from tests.test_rerank import Words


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
