"""A file name, "history of", "how did i" and "where was i" search the helper's in-memory copy too.

Counts which scan ran and how often the copy was loaded, never time.
"""

import asyncio

import apsw
import numpy as np
import pytest

from brainlayer import flat_binary, search_profile
from brainlayer.mcp import search_handler
from brainlayer.search_repo import clear_hybrid_search_cache
from brainlayer.vector_store import VectorStore
from tests.test_hybrid_search import _insert_chunk

ROUTES = [
    "lantern.py",
    "src/lantern.py 42",
    "broken lantern.py",
    "history of lantern",
    "how did i lantern",
    "where was i",
]


def _vector(seed):
    return np.random.default_rng(seed).standard_normal(1024).tolist()


class _Model:
    def embed_query(self, _query):
        return _vector(9000)


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    with VectorStore(tmp_path / "routes.db") as db:
        with db.conn:
            for i in range(450):
                _insert_chunk(
                    db,
                    chunk_id=f"note-{i:03d}",
                    content=f"invented note {i}" + (" src/lantern.py" if i % 9 == 0 else ""),
                    embedding=_vector(i),
                    importance=5,
                )
            db.conn.execute(
                "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
                " VALUES ('src/lantern.py', '2026-01-01T00:00:00Z', 'session-1', 'edit', 'hybrid-test')"
            )
        db.build_binary_index()
        monkeypatch.setattr(search_handler, "_get_vector_store", lambda: db)
        monkeypatch.setattr(search_handler, "_get_embedding_model", _Model)
        monkeypatch.setattr(flat_binary, "_snapshot", None)
        clear_hybrid_search_cache()
        yield db
    clear_hybrid_search_cache()


def _ask(query, *, helper):
    """One request, with an event loop of its own as in the helper."""
    clear_hybrid_search_cache()
    with search_profile.collect() as stages:
        answer = asyncio.run(
            search_handler._brain_search(
                query=query,
                source="all",
                consumer="orchestrator",
                allow_helper_route=False,
                brainbar_helper_fast_profile=helper,
            )
        )
    assert not getattr(answer, "is_error", False), answer
    return answer, stages


def _count_loads(monkeypatch):
    loads, load = [], flat_binary._load
    monkeypatch.setattr(flat_binary, "_load", lambda conn: loads.append(1) or load(conn))
    return loads


def test_every_route_shares_one_copy_with_the_plain_search(store, monkeypatch):
    loads = _count_loads(monkeypatch)
    seen = []
    for query in ["plain lantern", *ROUTES, "plain lantern"]:
        _, stages = _ask(query, helper=True)
        seen.append((query, stages.get("flat"), stages.get("flatFallback")))
    assert [state for _, state, _ in seen] == ["load"] + ["reuse"] * (len(ROUTES) + 1), seen
    assert len(loads) == 1


@pytest.mark.parametrize("query", ROUTES)
def test_the_answer_is_the_one_of_the_plain_scan(store, monkeypatch, query):
    results, search = [], store.hybrid_search
    monkeypatch.setattr(
        store, "hybrid_search", lambda **kwargs: results.append((kwargs, search(**kwargs))) or results[-1][1]
    )
    expected, stages = _ask(query, helper=False)
    assert "flat" not in stages
    actual, stages = _ask(query, helper=True)
    assert stages["flat"] == "load"
    assert actual == expected
    (_, plain), (kwargs, flat) = results
    assert flat == plain and flat["ids"][0]
    # Only the scan changes. The helper's profile would also put a clock on the text ranking.
    assert kwargs["flat_scan"] is True
    assert not kwargs.get("brainbar_helper_fast_profile")


@pytest.mark.parametrize("query", ROUTES)
def test_a_process_without_the_copy_never_builds_one(store, monkeypatch, query):
    monkeypatch.setattr(flat_binary, "search", lambda *_: pytest.fail("only the helper keeps a copy"))
    _ask(query, helper=False)
    assert flat_binary._snapshot is None


@pytest.mark.parametrize(
    "error, calls",
    [
        (apsw.SchemaChangeError("vtable constructor failed: chunks_fts"), 2),
        (apsw.SchemaChangeError("schema changed elsewhere"), 1),
        (apsw.CorruptError("database disk image is malformed"), 1),
    ],
)
def test_only_a_schema_change_under_the_text_index_is_tried_again(store, monkeypatch, error, calls):
    tried, search = [], store.hybrid_search

    def fail_once(**kwargs):
        tried.append(1)
        if len(tried) == 1:
            raise error
        return search(**kwargs)

    monkeypatch.setattr(store, "hybrid_search", fail_once)
    answer = asyncio.run(search_handler._recall(file_path="lantern.py", flat_scan=True))
    assert len(tried) == calls
    assert bool(getattr(answer, "is_error", False)) == (calls == 1)
