"""A file name, "history of", "how did i" and "where was i" search the helper's in-memory copy too.

Counts which scan ran and how often the copy was loaded, never time.
"""

import asyncio

import apsw
import numpy as np
import pytest

from brainlayer import flat_binary, search_profile, search_repo
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
from brainlayer.mcp import search_handler
from brainlayer.search_repo import clear_hybrid_search_cache
from brainlayer.vector_store import VectorStore
from tests.test_hybrid_search import _insert_chunk
from tests.test_search_opening_recall import _trace_fts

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
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000.0)
    expected, stages = _ask(query, helper=False)
    assert "flat" not in stages
    actual, stages = _ask(query, helper=True)
    assert stages["flat"] == "load"
    assert actual == expected
    (_, plain), (kwargs, flat) = results
    assert flat == plain and flat["ids"][0]
    # The primary clock and flat scan leave the rest of the fast profile off.
    assert kwargs["flat_scan"] is True
    assert not kwargs.get("brainbar_helper_fast_profile")


@pytest.mark.parametrize("query", ROUTES)
def test_a_process_without_the_copy_never_builds_one(store, monkeypatch, query):
    monkeypatch.setattr(flat_binary, "search", lambda *_: pytest.fail("only the helper keeps a copy"))
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0.0)
    _, stages = _ask(query, helper=False)
    assert "ftsInterrupted" not in stages and "primaryFtsIncomplete" not in stages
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


@pytest.mark.parametrize("query", ["plain lantern", *ROUTES])
def test_primary_clock_reaches_helper_even_when_texts_merge(store, tmp_path, monkeypatch, query):
    helper = HybridSearchHelper(tmp_path / "unused.sock", tmp_path / "routes.db")
    request = {"method": "brain_search", "arguments": {"query": query, "consumer": "orchestrator"}}
    assert search_repo._BRAINBAR_HELPER_FTS_BUDGET_MS == 600.0
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0.0)
    text_only = query.endswith((".py", ".py 42")) or query == "where was i"
    for _ in range(2):
        reply = helper._handle_request(request)
        assert not reply.get("isError"), reply
        metadata = reply["metadata"]
        assert metadata["ms"].get("ftsInterrupted") == 1
        if text_only:
            assert "structuredContent" not in metadata
            assert reply["text"]
        else:
            assert metadata["structuredContent"]["fts_incomplete"] is True
        assert metadata["fts_incomplete"] is True
        assert "c" not in metadata["ms"]

    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000.0)
    # Compare the wire answer with the route's own output from the same call.
    route_answer = {}
    search = helper._search

    async def capture(arguments):
        text, structured, error = await search(arguments)
        route_answer["text"] = text
        if structured is not None:
            route_answer["structuredContent"] = structured.copy()
        return text, structured, error

    monkeypatch.setattr(helper, "_search", capture)
    whole = helper._handle_request(request)
    assert not whole.get("isError") and whole["text"]
    assert whole["text"] == route_answer.pop("text")
    assert ("structuredContent" not in whole["metadata"]) == text_only
    assert {key: value for key, value in whole["metadata"].items() if key != "ms"} == route_answer
    assert "ftsInterrupted" not in whole["metadata"]["ms"]
    assert "c" not in whole["metadata"]["ms"]


@pytest.mark.parametrize("stop", ["primary", "opening", "operational"])
def test_only_primary_read_interruption_warns(store, tmp_path, monkeypatch, stop):
    helper = HybridSearchHelper(tmp_path / "unused.sock", tmp_path / "routes.db")
    # Exercise SQLite's progress handler even on tiny statements. Keep this
    # wrapped reader on the single-statement path and skip vector retrieval.
    monkeypatch.setattr(_Model, "embed_query", lambda self, query: None)
    # A zero budget can interrupt SQLite during prepare, before the execution
    # trace sees the operational query. Expire it as the third statement starts.
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS", 1.0)
    trace = _trace_fts(
        store,
        monkeypatch,
        query_times=(0.6,) if stop == "primary" else (0.0, 0.0, 0.002),
        opening_error=apsw.InterruptError if stop == "opening" else None,
    )
    args = {"query": "invented note", "consumer": "orchestrator", "include_operational": stop == "operational"}
    reply = helper._handle_request({"method": "brain_search", "arguments": args})
    assert not reply.get("isError"), reply
    assert reply["metadata"]["ms"]["ftsInterrupted"] == 1
    structured = reply["metadata"]["structuredContent"]
    if stop == "primary":
        assert structured["fts_incomplete"] is True and structured["results"] == []
    else:
        assert "fts_incomplete" not in structured and structured["results"]
        if stop == "opening":
            assert trace.calls[-1] == ("primary", 1)
        else:
            assert trace.calls[-1][0] == "operational"
