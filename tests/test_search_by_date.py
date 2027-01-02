"""A search limited to dates, through the calls the BrainBar helper makes, on invented notes."""

import asyncio
import json
import random
import time
from pathlib import Path

import pytest

from brainlayer import search_profile, search_repo
from tests import test_flat_binary_search as flat_tests
from tests.test_flat_binary_search import QUERY, add, binary
from tests.test_fts_tagged import _add, _page_visits

store = flat_tests.store
CASES = json.loads((Path(__file__).parent / "fixtures/date_range/cases.json").read_text())
DAY = CASES["day"]
AWAY = [-x for x in QUERY]


@pytest.mark.parametrize(
    "filters", [{"tag_filter": "common"}, {"date_from": DAY}, {"tag_filter": "common", "date_to": DAY}]
)
def test_wide_scan_extends_only_short_filtered_pages(store, monkeypatch, filters):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    with store.conn:
        for i in range(6):
            add(store, f"far-{i}", AWAY, tags=["common"], created_at=DAY + "T09:00:00Z")
        store.conn.execute("UPDATE chunks SET source_class='desktop' WHERE id='far-5'")
        store.conn.execute("UPDATE chunks SET archived_at='2026-12-01' WHERE id='far-4'")
        store.conn.execute("UPDATE chunks SET superseded_by='far-2' WHERE id='far-3'")
        add(store, "outside", created_at="2026-12-21T09:00:00Z" if "date_to" in filters else "2026-12-01T09:00:00Z")
        add(store, "near", tags=["common"], created_at=DAY + "T09:00:00Z")
        store.build_binary_index()

    reader = store._get_read_conn()
    looks = []

    def trace(_cursor, sql, params):
        if "CROSS JOIN chunks c ON v.chunk_id" in sql:
            looks.append(len(json.loads(params[0])))
        return True

    reader.set_exec_trace(trace)
    try:
        assert binary(store, 3)["ids"] == [["near", "outside"]]
        assert binary(store, 1, **filters)["ids"] == [["near"]]
        assert looks == [2, 2]
        found = binary(store, 3, **filters)
        assert found["ids"] == [["near", "far-2", "far-1"]]
        assert not found.get("degraded")
        assert looks == [2, 2, 2, 7]
    finally:
        reader.set_exec_trace(None)
    _, calls = flat_tests.reference(store, 3, **filters)
    assert calls == [2]

    monkeypatch.setattr(flat_binary, "_WIDE_K", 6)
    monkeypatch.setattr(flat_binary, "_LAST_LIMIT", 3, raising=False)
    short = binary(store, 3, **filters)
    if filters == {"tag_filter": "common"}:
        assert short["ids"] == [["near"]] and short["degraded"]
        return
    assert short["ids"] == [["near", "far-2"]] and short["degraded"]
    full = binary(store, 2, **filters)
    assert full["ids"] == short["ids"] and not full.get("degraded")


@pytest.mark.parametrize(
    "size,expire,expected,stages",
    [
        (3, "overlap", ["near", "far-2", "far-1"], ["wide"]),
        (4, "wide", ["near"], ["wide"]),
        (4, "overlap", ["near", "far-2", "far-1"], ["wide", "overlap"]),
        (4, None, ["near", "far-2", "far-1", "far-0"], ["wide", "overlap"]),
    ],
)
def test_wide_before_sparse_overlap(store, monkeypatch, size, expire, expected, stages):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(flat_binary, "_LAST_LIMIT", 7)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 7)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    with store.conn:
        for i in range(9):
            add(store, f"tag-{i}", AWAY, tags=["common"], created_at="2026-12-01T09:00:00Z")
            add(store, f"day-{i}", AWAY, created_at=DAY + "T09:00:00Z")
        for i in range(6):
            add(store, f"far-{i}", AWAY, tags=["common"], created_at=DAY + "T09:00:00Z")
        store.conn.execute("UPDATE chunks SET source_class='desktop' WHERE id='far-5'")
        store.conn.execute("UPDATE chunks SET archived_at='2026-12-01' WHERE id='far-4'")
        store.conn.execute("UPDATE chunks SET superseded_by='far-2' WHERE id='far-3'")
        add(store, "outside", created_at="2026-12-01T09:00:00Z")
        add(store, "near", tags=["common"], created_at=DAY + "T09:00:00Z")
        store.build_binary_index()

    seen = []
    now = 0.0
    nearest = flat_binary._Matrix.nearest
    probe = flat_binary._probe_tag_date_rows

    def scan(matrix, query, k, skip=0):
        nonlocal now
        if skip:
            seen.append("wide")
            now = 0.26 if expire == "wide" else 0.20
        return nearest(matrix, query, k, skip)

    def overlap(conn, tag, created, limit=None):
        nonlocal now
        if limit is not None:
            seen.append("overlap")
            if expire == "overlap":
                now = 0.26  # Within a fresh budget, past the shared deadline.
        return probe(conn, tag, created, limit)

    monkeypatch.setattr(flat_binary, "monotonic", lambda: now)
    monkeypatch.setattr(flat_binary._Matrix, "nearest", scan)
    monkeypatch.setattr(flat_binary, "_probe_tag_date_rows", overlap)
    result = binary(store, size, tag_filter="common", date_from=DAY)
    assert result["ids"] == [expected]
    assert bool(result.get("degraded")) == (len(expected) < size)
    assert seen == stages


def test_last_selection_skips_oversized_tag(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_LAST_LIMIT", 3, raising=False)
    with store.conn:
        for i in range(3):
            add(store, str(i), AWAY, tags=["common"])
        add(store, "outside")
        add(store, "near", tags=["common"])
        store.build_binary_index()
    result = binary(store, 3, tag_filter="common")
    assert result["ids"] == [["near"]] and result["degraded"]


@pytest.mark.parametrize(
    "filters", [{"tag_filter": "common"}, {"date_from": DAY}, {"tag_filter": "common", "date_from": DAY}]
)
def test_last_selection_matches_exhaustive_even_beyond_wide_prefix(store, monkeypatch, filters):
    from brainlayer import flat_binary

    with store.conn:
        for i in range(6):
            add(store, f"far-{i}", AWAY, tags=["common"], created_at=DAY + "T09:00:00Z")
        store.conn.execute("UPDATE chunks SET source_class='desktop' WHERE id='far-5'")
        store.conn.execute("UPDATE chunks SET archived_at='2026-12-01' WHERE id='far-4'")
        store.conn.execute("UPDATE chunks SET superseded_by='far-2' WHERE id='far-3'")
        for i in range(5):
            add(store, f"outside-{i}", created_at="2026-12-01T09:00:00Z")
        if len(filters) == 2:
            # Both sides exceed even twice the final limit. Only their overlap fits.
            for i in range(9):
                add(store, f"tag-{i}", tags=["common"], created_at="2026-12-01T09:00:00Z")
                add(store, f"day-{i}", created_at=DAY + "T09:00:00Z")
        add(store, "near", tags=["common"], created_at=DAY + "T09:00:00Z")
        store.build_binary_index()
    expected = binary(store, 5, **filters)
    assert expected["ids"] == [["near", "far-2", "far-1", "far-0"]]
    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 4)
    monkeypatch.setattr(flat_binary, "_LAST_LIMIT", 7, raising=False)
    assert binary(store, 5, **filters) == expected
    assert not expected.get("degraded")


@pytest.mark.parametrize("phase", ["count", "select", "rank"])
def test_last_selection_timeout_preserves_reader_and_matrix(store, monkeypatch, phase):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_LAST_LIMIT", 501, raising=False)
    with store.conn:
        for i in range(500):
            add(store, str(i), AWAY, tags=["common"])
        add(store, "outside")
        add(store, "near", tags=["common"])
        store.build_binary_index()
    binary(store, 1)
    matrix = flat_binary._snapshot.matrix
    reader = store._get_read_conn()
    expired = False
    nearest = flat_binary._Matrix.nearest_in

    def rank(*args):
        nonlocal expired
        expired |= phase == "rank"
        return nearest(*args)

    def trace(_cursor, sql, params):
        nonlocal expired
        if phase == "count" and "LIMIT 1 OFFSET" in sql and params[-1] == 501:
            expired = True
        if phase == "select" and "SELECT m.rowid, m.chunk_id" in sql:
            expired = True
        return True

    with monkeypatch.context() as patch:
        patch.setattr(flat_binary, "monotonic", lambda: 1.0 if expired else 0.0)
        patch.setattr(flat_binary._Matrix, "nearest_in", rank)
        reader.set_exec_trace(trace)
        try:
            result = binary(store, 3, tag_filter="common")
            assert expired and result["ids"] == [["near"]] and result["degraded"]
        finally:
            reader.set_exec_trace(None)
    assert binary(store, 3, tag_filter="common")["ids"] == [["near", "499", "498"]]
    assert flat_binary._snapshot.matrix is matrix


def test_wide_tag_search_caches_the_recovered_page(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    with store.conn:
        for i in range(5):
            add(store, str(i), AWAY, tags=["common"])
        add(store, "outside")
        add(store, "near", tags=["common"])
        store.build_binary_index()

    def search():
        return store.hybrid_search(
            QUERY, "absentword", n_results=3, tag_filter="common", brainbar_helper_fast_profile=True
        )

    found = search()
    assert len(found["ids"][0]) == 3 and not found.get("degraded")
    with search_profile.collect() as repeat:
        assert search() == found
    assert repeat["c"] == 1


@pytest.mark.parametrize("external", [False, True])
def test_wide_scan_interrupt_keeps_the_previous_page_and_reader(store, monkeypatch, external):
    import apsw

    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    with store.conn:
        for i in range(150):
            add(store, str(i), AWAY, tags=["common"])
        add(store, "outside")
        add(store, "near", tags=["common"])
        store.build_binary_index()
    reader = store._get_read_conn()
    wide = False
    ticks = []

    def trace(_cursor, sql, params):
        nonlocal wide
        if "CROSS JOIN chunks c ON v.chunk_id" in sql and len(json.loads(params[0])) > 2:
            wide = True
        return True

    def caller():
        ticks.append(wide)
        return external and wide

    monkeypatch.setattr(flat_binary, "monotonic", lambda: 10.0 if wide and not external else 0.0)
    reader.set_exec_trace(trace)
    reader.set_progress_handler(caller, 100)
    try:
        if external:
            with pytest.raises(apsw.InterruptError):
                binary(store, 100, tag_filter="common")
        else:
            found = binary(store, 100, tag_filter="common")
            assert found["ids"] == [["near"]] and found["degraded"]
        assert wide and any(ticks)
        wide = False
        ticks.clear()
        assert reader.execute("SELECT count(*) FROM chunks WHERE length(id)>0").fetchone() == (152,)
        assert ticks
    finally:
        reader.set_progress_handler(None)
        reader.set_exec_trace(None)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setenv("TZ", CASES["zone"])
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def ask(store, monkeypatch):
    """One brain_search as the helper asks it. Gives the ids, or the text of an error."""
    from brainlayer.mcp import search_handler

    class Model:
        def embed_query(self, _text):
            return QUERY

    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", Model)

    def ask(query, **arguments):
        found = asyncio.run(
            search_handler._brain_search(
                query=query,
                consumer="orchestrator",
                allow_helper_route=False,
                brainbar_helper_fast_profile=True,
                **{"source": "all", "num_results": 50, **arguments},
            )
        )
        if isinstance(found, tuple):
            return {item["chunk_id"] for item in found[1].get("results", [])}
        return found.content[0].text if hasattr(found, "content") else [item.text for item in found]

    return ask


@pytest.fixture
def midnight(store):
    """One note for each way a time has been stored, around both ends of one day."""
    with store.conn:
        for i, case in enumerate(CASES["stored"]):
            add(store, f"note-{i}", created_at=case["value"])
        store.build_binary_index()
    return {f"note-{i}" for i, case in enumerate(CASES["stored"]) if case["inside"]}


def test_words_and_meaning_find_exactly_the_notes_of_the_day(store, midnight, ask):
    dates = {"date_from": DAY, "date_to": DAY}
    assert ask("synthetic", **dates) == midnight  # both together
    assert set(binary(store, 50, **dates)["ids"][0]) == midnight
    by_words = store.hybrid_search(None, "synthetic", n_results=50, brainbar_helper_fast_profile=True, **dates)
    assert set(by_words["ids"][0]) == midnight
    assert set(store.search(QUERY, n_results=50, **dates)["ids"][0]) == midnight
    assert set(store.search(query_text="synthetic", n_results=50, **dates)["ids"][0]) == midnight


def test_a_note_asked_for_by_id_obeys_the_dates(store, midnight, ask):
    for i, case in enumerate(CASES["stored"]):
        assert (ask(f"note-{i}", date_from=DAY, date_to=DAY) == {f"note-{i}"}) == case["inside"], case


@pytest.mark.parametrize("start", ["2026-11-29T01:30", "2026-11-28T22:00:00.000000001Z"])
def test_fan_out_does_not_widen_start_at_local_midnight(store, ask, monkeypatch, start):
    from datetime import UTC, datetime
    from functools import partial

    from brainlayer.mcp import search_handler

    now = datetime(2026, 12, 29, 12, tzinfo=UTC)
    monkeypatch.setattr(search_handler, "run_fan_out", partial(search_handler.run_fan_out, now=now))
    with store.conn:
        # The recent scope starts at Nov 29 midnight in Jerusalem (22:00 UTC).
        add(store, "early", created_at="2026-11-28T22:00:00Z")
        add(store, "inside", created_at="2026-11-28T23:30:00Z")
        store.build_binary_index()
    assert ask("synthetic", project="hybrid-test", date_from=start, fan_out=True) == {"inside"}


def test_one_end_only_and_no_date(store, midnight, ask):
    assert ask("synthetic", date_from="2026-12-21") | ask("synthetic", date_to="2026-12-19") | midnight == ask(
        "synthetic"
    ) - {f"note-{i}" for i, case in enumerate(CASES["stored"]) if case["value"] in ("", "unknown", "now", None)}


@pytest.mark.parametrize("dates", [{"date_from": "last week"}, {"date_to": ""}, {"date_to": "2026-13-01"}])
def test_a_wrong_date_is_an_error_and_not_an_empty_answer(store, midnight, ask, dates):
    for query in ("synthetic", "how did i do this", "note-1", "search_repo.py"):
        assert "must be a day (2026-12-20) or a time (2026-12-20T14:30)" in ask(query, **dates)
    assert "is after date_to" in ask("synthetic", date_from="2026-12-21", date_to=DAY)


ROUTES = ["search_repo.py", "search_repo.py broken", "where was i", "how did i do this", "history of this"]


@pytest.mark.parametrize("query", ROUTES)
@pytest.mark.parametrize(
    "limit",
    [{"date_from": DAY}, {"date_to": DAY}, {"tag": "wanted"}, {"importance_min": 7}, {"source": "claude_code"}],
    ids=lambda limit: next(iter(limit)),
)
def test_a_special_route_never_drops_a_filter(store, monkeypatch, ask, query, limit):
    from brainlayer.mcp import search_handler

    async def special(*args, **kwargs):
        return ["special route"]

    for route in ("_think", "_recall", "_current_context", "_file_timeline", "_regression"):
        monkeypatch.setattr(search_handler, route, special)
    monkeypatch.setattr(search_handler, "_current_context", special)
    with store.conn:
        add(store, "inside", created_at="2026-12-20T09:00:00Z", tags=["wanted"], importance=9)
        add(store, "early", created_at="2026-12-01T09:00:00Z", tags=["other"], importance=1)
        add(store, "late", created_at="2026-12-24T09:00:00Z", tags=["other"], importance=1)
        store.conn.execute("UPDATE chunks SET source = 'youtube' WHERE id <> 'inside'")
        store.build_binary_index()
    outside = {"date_from": {"early"}, "date_to": {"late"}}.get(next(iter(limit)), {"early", "late"})
    assert ask(query, **limit) == {"inside", "early", "late"} - outside


@pytest.mark.parametrize("query", ROUTES)
def test_without_a_filter_the_special_routes_answer_as_before(store, monkeypatch, query):
    from brainlayer.mcp import search_handler

    taken = []

    def route(name):
        async def special(*args, **kwargs):
            taken.append(name)
            return []

        return special

    for name in ("_think", "_recall", "_current_context", "_file_timeline", "_regression", "_search"):
        monkeypatch.setattr(search_handler, name, route(name))
    for source in ("all", None):
        asyncio.run(search_handler._brain_search(query=query, source=source, allow_helper_route=False))
    assert taken and "_search" not in taken


@pytest.mark.parametrize("key", ["sentiment_filter", "sentiment"])
def test_topic_search_respects_sentiment(store, ask, monkeypatch, key):
    from brainlayer.mcp import search_handler, tools

    # Use ask's temporary store and fixed embedding, but enter through the public alias.
    monkeypatch.setattr(search_handler, "_helper_route_enabled", lambda: False)
    with store.conn:
        for label in ("negative", "positive"):
            add(store, f"migration {label}")
            store.conn.execute("UPDATE chunks SET sentiment_label = ? WHERE id = ?", (label, f"migration {label}"))
        store.build_binary_index()

    def topic(**filters):
        args = {
            "query": "history of migration",
            "project": "hybrid-test",
            "consumer": "orchestrator",
            "detail": "full",
            **filters,
        }
        return asyncio.run(tools.call_tool("brain_search", args))[1]

    unfiltered = topic()
    assert {row["content"] for row in unfiltered["related_chunks"]} == {
        "synthetic migration negative",
        "synthetic migration positive",
    }
    filtered = topic(**{key: "negative"})
    notes = filtered.get("results", filtered.get("related_chunks"))
    assert [row["content"] for row in notes] == ["synthetic migration negative"]


@pytest.mark.parametrize(
    "filters",
    [
        {"content_type_filter": "user_message"},
        {"intent": "debugging"},
        {"source_filter": "claude%"},
        {"correction_category": "routing"},
        {"content_class": "decision"},
    ],
    ids=lambda filters: next(iter(filters)),
)
@pytest.mark.parametrize(
    "query",
    ["history of migration", "how did i handle migration", "where was i with migration"],
    ids=["recall", "think", "current-context"],
)
def test_topic_search_keeps_note_filters(store, ask, monkeypatch, query, filters):
    from brainlayer.mcp import search_handler, tools

    # The ask fixture supplies an isolated store and identical vectors for both notes.
    monkeypatch.setattr(search_handler, "_helper_route_enabled", lambda: False)
    with store.conn:
        add(store, "migration-alpha", importance=8, content_type="user_message", tags=["correction:routing"])
        add(store, "migration-beta", importance=8, content_type="assistant_text", tags=["correction:format"])
        store.conn.executemany(
            "UPDATE chunks SET intent = ?, source = ?, content_class = ? WHERE id = ?",
            [
                ("debugging", "claude_code", "decision", "migration-alpha"),
                ("planning", "youtube", "knowledge", "migration-beta"),
            ],
        )
        store.build_binary_index()

    def search(text, **limits):
        args = {"query": text, "project": "hybrid-test", "consumer": "orchestrator", "detail": "full", **limits}
        return asyncio.run(tools.call_tool("brain_search", args))

    def ids(answer):
        if isinstance(answer, tuple) and "results" in answer[1]:
            return sorted(row["chunk_id"] for row in answer[1]["results"])
        # Recall and think omit IDs. Each synthetic note embeds its own ID in the text.
        blocks = answer[0] if isinstance(answer, tuple) else answer
        text = "\n".join(block.text for block in blocks)
        return [key for key in ("migration-alpha", "migration-beta") if f"synthetic {key}" in text]

    both = ["migration-alpha", "migration-beta"]
    assert ids(search("migration")) == both
    assert ids(search("migration", **filters)) == ["migration-alpha"]
    unfiltered = search(query)
    assert isinstance(unfiltered, list) or "results" not in unfiltered[1]
    assert ids(unfiltered) == both
    filtered = search(query, **filters)
    assert ids(filtered) == ["migration-alpha"]
    assert [row["chunk_id"] for row in filtered[1]["results"]] == ["migration-alpha"]


def test_a_narrow_range_is_ranked_whole_behind_thousands_of_nearer_notes(store):
    from brainlayer._helpers import serialize_f32

    with store.conn:
        for i in range(5):
            add(store, f"wanted-{i}", AWAY, created_at="2026-12-20T09:00:00Z")
        store.build_binary_index()
        nearer = serialize_f32(QUERY)
        store.conn.executemany(
            "INSERT INTO chunk_vectors_binary VALUES (?, vec_quantize_binary(?))",
            ((f"nearer-{i}", nearer) for i in range(4096)),
        )
    with search_profile.collect() as stages:
        found = binary(store, 5, date_from=DAY, date_to=DAY)
    assert set(found["ids"][0]) == {f"wanted-{i}" for i in range(5)}
    assert "flatFallback" not in stages and stages["retry"] == 0
    assert binary(store, 5, date_from="2026-12-21")["ids"] == [[]]


def test_a_wide_range_is_not_looked_up_note_by_note(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    for i in range(3):
        add(store, str(i), created_at="2026-12-20T09:00:00Z")
    store.build_binary_index()
    reader = store._get_read_conn()
    assert flat_binary._date_rows(reader, (DAY, DAY)) is None
    assert binary(store, 2, date_from=DAY, date_to=DAY)["ids"] == [["2", "1"]]


def test_a_common_tag_with_a_narrow_range_ranks_the_range(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    with store.conn:
        for i in range(500):
            add(store, f"nearer-{i}", tags=["common"], created_at="2026-12-01T09:00:00Z")
        add(store, "wanted", AWAY, tags=["common"], created_at="2026-12-20T09:00:00Z")
        add(store, "untagged", AWAY, created_at="2026-12-20T09:00:00Z")
        store.build_binary_index()
    assert binary(store, 5, tag_filter="common", date_from=DAY)["ids"] == [["wanted"]]


def test_common_tag_and_day_find_distant_intersection(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    with store.conn:
        for i in range(4100):
            add(store, f"outside-{i}", tags=["common"], created_at="2026-12-01T09:00:00Z")
        for i in range(2):
            add(store, f"untagged-{i}", created_at="2026-12-20T09:00:00Z")
        add(store, "wanted", AWAY, tags=["common"], created_at="2026-12-20T09:00:00Z")
        store.build_binary_index()

    reader = store._get_read_conn()
    assert flat_binary._tag_rows(reader, "common") is None
    assert flat_binary._date_rows(reader, (DAY, DAY)) is None
    with flat_tests.matches(store) as native, search_profile.collect() as stages:
        found = binary(store, 1, tag_filter="common", date_from=DAY, date_to=DAY)
    assert stages["flatRows"] == 4103
    assert not native and "flatFallback" not in stages
    assert not found.get("degraded")
    assert found["ids"] == [["wanted"]]


@pytest.mark.parametrize("outside,inside,shared", [(2, 5, 2), (5, 3, 0), (5, 5, 1), (1, 1, 3)])
def test_tag_and_day_probe_limits(store, monkeypatch, outside, inside, shared):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    with store.conn:
        for i in range(outside):
            add(store, f"outside-{i}", tags=["common"], created_at="2026-12-01T09:00:00Z")
        for i in range(inside):
            add(store, f"inside-{i}", created_at="2026-12-20T09:00:00Z")
        for i in range(shared):
            add(store, f"both-{i}", AWAY, tags=["common"], created_at="2026-12-19T23:30:00Z")
        store.build_binary_index()

    found = binary(store, 2, tag_filter="common", date_from=DAY, date_to=DAY)
    if shared == 2:  # The tag fits the probe budget, the day does not. Keep vec0 tie order.
        assert found["ids"] == [["both-1", "both-0"]]
        assert not found.get("degraded")
    else:
        assert found["ids"] == [[]]
        assert bool(found.get("degraded")) == (shared != 0)


@pytest.mark.parametrize("limit", [{"tag_filter": "common"}, {"date_from": DAY}, {"date_to": DAY}])
def test_single_filter_uncached_when_global_prefix_misses_notes(store, monkeypatch, limit):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    outside = "2026-12-21" if "date_to" in limit else "2026-12-19"
    with store.conn:
        for i in range(2):
            add(store, f"near-{i}", created_at=outside + "T09:00:00Z")
        for i in range(3):
            add(store, f"far-{i}", AWAY, tags=["common"], created_at=DAY + "T09:00:00Z")
        store.build_binary_index()

    def search():
        return store.hybrid_search(QUERY, "absentword", n_results=1, brainbar_helper_fast_profile=True, **limit)

    assert search()["ids"] == [[]]
    with search_profile.collect() as repeat:
        assert search()["ids"] == [[]]
    assert (binary(store, 1, **limit).get("degraded"), repeat.get("c")) == (True, None)
    assert repeat["flat"] == "reuse"

    # With the whole index in reach, even a short list is complete and reusable.
    monkeypatch.setattr(flat_binary, "_WIDE_K", 5)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 5)
    assert not binary(store, 5, **limit).get("degraded")
    assert search()["ids"] == [["far-2"]]
    with search_profile.collect() as whole:
        assert search()["ids"] == [["far-2"]]
    assert whole["c"] == 1


def test_single_filter_keeps_the_same_reranking_pool(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 24)
    with store.conn:
        for i in range(25):
            add(store, f"row-{i}", tags=["common"])
        store.build_binary_index()

    seen = []

    def score(query, texts):
        seen.extend(texts)
        return [int(text == "synthetic row-1") for text in texts]

    # The requested page is full, but fewer than 50 candidates are available for reranking.
    found = store.hybrid_search(
        QUERY,
        "where do citrus trees grow",
        n_results=3,
        scorer=score,
        tag_filter="common",
        brainbar_helper_fast_profile=True,
    )
    assert len(seen) == 24
    assert found["ids"][0][0] == "row-1"
    assert not found.get("degraded")


def test_full_global_tag_day_answer_is_cached(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 50)
    filters = dict(tag_filter="common", date_from=DAY, date_to=DAY)
    with store.conn:
        for i in range(50):
            add(store, f"both-{i}", tags=["common"], created_at="2026-12-20T09:00:00Z")
        add(store, "outside", AWAY, tags=["common"], created_at="2026-12-01T09:00:00Z")
        store.build_binary_index()
    found = binary(store, 2, **filters)
    assert found["ids"] == [["both-49", "both-48"]]
    with flat_binary._scan_lock:
        native = binary(store, 2, **filters)
    assert native["ids"] == found["ids"] and native["degraded"]

    def search():
        return store.hybrid_search(QUERY, "absentword", n_results=2, brainbar_helper_fast_profile=True, **filters)

    with search_profile.collect() as first:
        answer = search()
    with search_profile.collect() as second:
        assert search() == answer
    assert len(answer["ids"][0]) == 2 and "c" not in first
    assert (bool(found.get("degraded")), second.get("c")) == (False, 1)


@pytest.mark.parametrize("phase", ["probe", "join", "external"])
def test_tag_day_deadline_keeps_reader_usable(store, monkeypatch, phase):
    import apsw

    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 100)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    filters = dict(tag_filter="common", date_from=DAY, date_to=DAY)
    with store.conn:
        for i in range(150):
            add(store, f"outside-{i}", tags=["common"], created_at="2026-12-01T09:00:00Z")
            add(store, f"inside-{i}", created_at="2026-12-20T09:00:00Z")
        add(store, "wanted", AWAY, tags=["common"], created_at="2026-12-20T09:00:00Z")
        store.build_binary_index()
    assert binary(store, 1, **filters)["ids"] == [["wanted"]]
    reader = store._get_read_conn()
    now = 0.0
    calls = []
    joins = []

    def clock():
        calls.append(now)
        return now

    def trace(_cursor, sql, params):
        nonlocal now
        if "LIMIT 1 OFFSET" in sql and params[-1] == 200:
            now = 0.101 if phase == "probe" else 0.060
        if "CROSS JOIN chunk_tags" in sql:
            joins.append(sql)
            now = 0.101
        return True

    monkeypatch.setattr(flat_binary, "monotonic", clock)
    reader.set_exec_trace(trace)
    reader.set_progress_handler(lambda: phase == "external" and now > 0, 100)
    try:
        with search_profile.collect() as stages:
            if phase == "external":
                with pytest.raises(apsw.InterruptError):
                    binary(store, 1, **filters)
                assert "tagDateTimeout" not in stages
            else:
                found = binary(store, 1, **filters)
                assert found["ids"] == [[]] and found["degraded"]
                assert stages["tagDateTimeout"] == 1 and stages["flat"] == "reuse"
                assert "flatFallback" not in stages and calls[0] == 0 and calls[-1] == 0.101
                # Interrupt the statement itself, before the next probe or mapping begins.
                assert len(joins) == (1 if phase == "join" else 0)
    finally:
        reader.set_exec_trace(None)
        reader.set_progress_handler(None)
    assert reader.txn_state("main") == apsw.SQLITE_TXN_NONE
    calls.clear()
    assert reader.execute("SELECT count(*) FROM chunks WHERE length(id)>0").fetchone() == (301,)
    assert not calls
    with search_profile.collect() as again:
        assert binary(store, 1, **filters)["ids"] == [["wanted"]]
    assert again["flat"] == "reuse" and "tagDateTimeout" not in again


def test_a_second_filter_loses_nothing_past_the_old_stop(store):
    """Attempt 18 ranked every note of a tag but read only the first 4,096."""
    with store.conn:
        for i in range(5):
            add(store, f"wanted-{i}", AWAY, tags=["Rare"], project="keep")
        for i in range(4100):
            add(store, f"nearer-{i}", tags=["Rare"], project="drop")
        store.build_binary_index()
    with search_profile.collect() as stages:
        found = binary(store, 5, tag_filter="Rare", project_filter="keep")
    assert set(found["ids"][0]) == {f"wanted-{i}" for i in range(5)}
    assert "flatFallback" not in stages


def test_a_bad_memory_copy_is_dropped_by_the_selected_path_too(store):
    from brainlayer import flat_binary

    add(store, "needle", tags=["Rare"])
    store.build_binary_index()
    assert binary(store, tag_filter="Rare")["ids"] == [["needle"]]
    flat_binary._snapshot.matrix.rowids[0] += 1
    with search_profile.collect() as stages:
        assert binary(store, tag_filter="Rare")["ids"] == [["needle"]]
    assert stages["flatFallback"] == "mapping"
    with search_profile.collect() as stages:
        assert binary(store, tag_filter="Rare")["ids"] == [["needle"]]
    assert stages["flat"] == "load" and "flatFallback" not in stages


def _by_words(store, query, *, whole=False, **filters):
    """The word search alone. ``whole`` ranks every note with the words and then drops those of other days."""
    search_repo.clear_hybrid_search_cache()
    with pytest.MonkeyPatch.context() as patch, search_profile.collect() as stages:
        patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
        if whole:
            patch.setattr(search_repo, "_DATED_FTS_MAX_ROWS", -1)
        found = store.hybrid_search(None, query, n_results=5, brainbar_helper_fast_profile=True, **filters)
    assert "ftsInterrupted" not in stages
    return found["ids"][0]


def test_a_common_word_in_a_short_range_reads_few_pages(store):
    """Counts work, not time: in a large store the whole ranking runs into the time limit and loses notes."""
    _add(
        store,
        [
            {
                "id": f"note-{i:04d}",
                "content": f"timeout entry{i} " + "padding " * (i % 40),
                "created_at": "2026-12-20T09:00:00Z" if i in (100, 300, 500) else "2026-12-01T09:00:00Z",
            }
            for i in range(600)
        ],
    )
    _by_words(store, "warm", date_from=DAY)
    found, visits = _page_visits(store, lambda: _by_words(store, "timeout", date_from=DAY))
    slow, all_visits = _page_visits(store, lambda: _by_words(store, "timeout", date_from=DAY, whole=True))
    assert found == slow and set(found) == {"note-0100", "note-0300", "note-0500"}
    assert 3 * visits < all_visits, (visits, all_visits)


def test_starting_from_the_dates_gives_the_answer_of_the_whole_ranking(store):
    rng = random.Random(26)
    words = ["alpha", "beta", "gamma", "delta", "rare"]
    formats = [
        "{day}T{hour:02d}:30:00Z",
        "{day} {hour:02d}:30:00",
        "{day}T{hour:02d}:30:00",
        "{day}T{hour:02d}:30:00.5+02:00",
    ]
    _add(
        store,
        [
            {
                "id": f"note-{i:03d}",
                "content": " ".join(rng.choices(words, [40, 30, 20, 10, 1], k=rng.randint(1, 30))),
                "tags": json.dumps(rng.sample(["office", "rare", "home"], 2)),
                "project": rng.choice(["a", "b"]),
                "importance": rng.randint(1, 9),
                "created_at": rng.choice(formats).format(
                    day=f"2026-12-{rng.randint(1, 28):02d}", hour=rng.randint(0, 23)
                ),
            }
            for i in range(400)
        ],
    )
    answered = 0
    for _ in range(60):
        first = rng.randint(1, 28)
        filters = {"date_from": f"2026-12-{first:02d}", "date_to": f"2026-12-{rng.randint(first, 28):02d}"}
        filters.pop(rng.choice(["date_from", "date_to", "none"]), None)
        for name, values in {"tag_filter": ["rare"], "project_filter": ["a"], "importance_min": [6]}.items():
            if rng.random() < 0.3:
                filters[name] = rng.choice(values)
        query = " ".join(rng.sample(words, rng.randint(1, 3)))
        found = _by_words(store, query, **filters)
        assert found == _by_words(store, query, whole=True, **filters), (query, filters)
        answered += bool(found)
    assert answered > 40


def test_a_dated_note_without_its_pointer_is_still_found(store):
    _add(store, [{"id": i, "content": "timeout", "created_at": "2026-12-20T09:00:00Z"} for i in ("one", "two")])
    store.conn.execute("DELETE FROM chunk_fts_rowids WHERE chunk_id = 'two'")
    assert set(_by_words(store, "timeout", date_from=DAY)) == {"one", "two"}


def test_without_a_date_no_dated_code_runs(store, monkeypatch, ask):
    from brainlayer import flat_binary

    def unexpected(*args):
        pytest.fail("a search without a date looked for dated notes")

    monkeypatch.setattr(flat_binary, "_date_rows", unexpected)
    add(store, "needle")
    store.build_binary_index()
    traced = []
    reader = store._get_read_conn()
    reader.set_exec_trace(lambda _cursor, sql, _params: traced.append(sql) or True)
    try:
        assert ask("synthetic") == {"needle"}
    finally:
        reader.set_exec_trace(None)
    assert traced and not any("julianday" in sql for sql in traced)


@pytest.fixture
def helper(store, ask):
    """What the helper sends to BrainBar for one brain_search."""
    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper

    process = HybridSearchHelper(socket_path=Path("/nonexistent/helper.sock"), db_path=store.db_path)

    def send(query, **arguments):
        arguments = {"query": query, "consumer": "orchestrator", **arguments}
        return process._handle_request({"method": "brain_search", "arguments": arguments})

    return send


@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("nearby", [False, True])
def test_partial_tag_day_reply_after_deadline(store, helper, monkeypatch, detail, nearby):
    from brainlayer import flat_binary, question_record

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    inside = DAY + "T09:00:00Z"
    outside = "2026-12-01T09:00:00Z"
    with store.conn:
        add(store, "outside", created_at=outside)
        add(store, "near", created_at=inside if nearby else outside, tags=["common"] if nearby else None)
        for i in range(2):
            add(store, f"tag-{i}", AWAY, created_at=outside, tags=["common"])
            add(store, f"day-{i}", AWAY, created_at=inside)
        add(store, "wanted", AWAY, created_at=inside, tags=["common"])
        store.build_binary_index()

    filters = dict(tag="common", date_from=DAY, date_to=DAY, detail=detail, num_results=3)
    clock = iter([0.0])
    monkeypatch.setattr(flat_binary, "monotonic", lambda: next(clock, 0.101))
    with question_record.lookups_of_one_answer() as lookups:
        reply = helper("absentword", **filters)
    assert reply["metadata"]["ms"]["tagDateTimeout"] == 1
    fields = reply["metadata"]["structuredContent"]
    ids = ["near"] if nearby else []
    assert [row["chunk_id"] for row in fields["results"]] == ids
    assert fields["search_mode"] == "hybrid" and "fallback_reason" not in fields
    assert fields.get("degraded") is True
    assert reply["text"].endswith(fields["notice"]) and reply["text"].count("incomplete") == 1
    outcome = question_record._outcome(reply, lookups)
    assert outcome["degraded"] and outcome["ids"] == ids

    # Same question in budget: the overlap fits and the old reply shape has no notice.
    again = helper("absentword", **filters)
    complete = again["metadata"]["structuredContent"]
    assert [row["chunk_id"] for row in complete["results"]] == [*ids, "wanted"]
    assert set(complete) == {"query", "results", "total", "search_mode"}
    assert "incomplete" not in again["text"]


@pytest.mark.parametrize("limit", [{"tag": "common"}, {"date_from": DAY}, {}])
def test_partial_notice_only_for_short_filtered_pages(store, helper, monkeypatch, limit):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    with store.conn:
        for i in range(3):
            add(store, f"row-{i}", tags=["common"], created_at=DAY + "T09:00:00Z")
        store.build_binary_index()
    for size in (1, 3):
        reply = helper("absentword", num_results=size, **limit)
        fields = reply["metadata"]["structuredContent"]
        assert [row["chunk_id"] for row in fields["results"]] == ["row-2", "row-1"][:size]
        partial = bool(limit) and size == 3
        assert bool(fields.get("degraded")) == partial
        assert ("incomplete" in reply["text"]) == partial
        assert fields["search_mode"] == "hybrid" and "fallback_reason" not in fields


def test_partial_fan_out_counts_each_scope_but_warns_once(store, ask, monkeypatch):
    from brainlayer import flat_binary
    from brainlayer.mcp import search_handler

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    monkeypatch.setattr(flat_binary, "_WIDE_K", 2)
    with store.conn:
        for i in range(3):
            add(store, f"row-{i}", tags=["common"])
        store.build_binary_index()
    content, fields = asyncio.run(
        search_handler._brain_search(
            query="absentword",
            tag="common",
            project="hybrid-test",
            consumer="orchestrator",
            num_results=3,
            fan_out=True,
            allow_helper_route=False,
            brainbar_helper_fast_profile=True,
        )
    )
    assert fields["degraded"] and fields["total"] == 2
    assert {"raw", "project"} <= {item["scope"] for item in fields["degraded_scopes"]}
    assert content[0].text.endswith(fields["notice"]) and content[0].text.count("incomplete") == 1


def test_hybrid_reply_without_coverage_field_stays_unchanged(store, helper, monkeypatch):
    add(store, "outside")
    legacy = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    monkeypatch.setattr(store, "hybrid_search", lambda **kwargs: legacy)
    reply = helper("absentword", tag="common")
    assert reply["text"] == "No results found."
    assert reply["metadata"]["structuredContent"] == {
        "query": "absentword",
        "total": 0,
        "results": [],
        "search_mode": "hybrid",
    }


@pytest.mark.parametrize("limit", [{"date_from": DAY}, {"tag": "wanted"}], ids=lambda limit: next(iter(limit)))
@pytest.mark.parametrize("detail", ["compact", "full"])
@pytest.mark.parametrize("nearby", [False, True], ids=["nothing by meaning", "one note by meaning"])
def test_a_limited_search_that_was_cut_says_so(store, helper, monkeypatch, limit, detail, nearby):
    with store.conn:
        for i in range(3):
            add(store, f"word-{i}", created_at="2026-12-20T09:00:00Z", tags=["wanted"])
        store.build_binary_index()
        keep = "'word-0'" if nearby else "''"
        store.conn.execute(f"DELETE FROM chunk_vectors_binary WHERE chunk_id <> {keep}")
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0)
    metadata = helper("synthetic", detail=detail, **limit)["metadata"]
    # BrainBar writes the notice from this, and searches itself if there is no note.
    assert metadata["fts_incomplete"] is metadata["structuredContent"]["fts_incomplete"] is True
    assert metadata["structuredContent"]["total"] == nearby

    # The cut answer is not kept, and a whole one carries no notice.
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
    metadata = helper("synthetic", detail=detail, **limit)["metadata"]
    assert metadata["structuredContent"]["total"] == 3
    assert "fts_incomplete" not in metadata and "fts_incomplete" not in metadata["structuredContent"]


@pytest.mark.parametrize("limit", [{"date_from": DAY}, {"tag_filter": "wanted"}], ids=lambda limit: next(iter(limit)))
def test_an_answer_of_the_fallback_scan_is_not_remembered(store, limit):
    """A busy scan slot sends the search to MATCH, which looks at the nearest 4,096 notes of all days."""
    from brainlayer import flat_binary
    from brainlayer._helpers import serialize_f32

    with store.conn:
        add(store, "wanted", AWAY, created_at="2026-12-20T09:00:00Z", tags=["wanted"])
        for i in range(5):
            add(store, f"any-{i}", created_at="2026-12-01T09:00:00Z")
        store.build_binary_index()
        nearer = serialize_f32(QUERY)
        store.conn.executemany(
            "INSERT INTO chunk_vectors_binary VALUES (?, vec_quantize_binary(?))",
            ((f"nearer-{i}", nearer) for i in range(4096)),
        )

    def search(**filters):
        with search_profile.collect() as stages:
            found = store.hybrid_search(QUERY, "absentword", n_results=5, brainbar_helper_fast_profile=True, **filters)
        return found["ids"][0], stages

    with flat_binary._scan_lock:
        ids, stages = search(**limit)
        assert ids == [] and stages["flatFallback"] == "busy"
        whole, _ = search()
    ids, stages = search(**limit)
    assert ids == ["wanted"] and "c" not in stages
    ids, stages = search(**limit)
    assert ids == ["wanted"] and stages["c"] == 1
    # Without a filter MATCH gives the same notes, so that answer is still remembered.
    again, stages = search()
    assert again == whole and "c" in stages


@pytest.mark.parametrize("limit", [{}, {"tag": "wanted"}, {"importance_min": 7}], ids=["none", "tag", "importance"])
def test_a_file_asked_for_by_path_keeps_its_timeline(store, ask, limit):
    """An edit is known only from file_interactions: no note names the file, so a word search cannot find it."""
    add(store, "note", tags=["wanted"], importance=9)
    store.build_binary_index()
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', '2026-12-20T09:00:00Z', 'session-1', 'edit', 'hybrid-test')"
    )
    from brainlayer.mcp import search_handler

    found = asyncio.run(
        search_handler._brain_search(
            query="lantern", file_path="src/lantern.py", consumer="orchestrator", allow_helper_route=False, **limit
        )
    )
    parts = found[0] if isinstance(found, tuple) else found
    assert "**edit** `src/lantern.py`" in "\n".join(part.text for part in parts)
    # The timeline knows no dates, so with a date the question is an ordinary search.
    assert ask("synthetic", file_path="src/lantern.py", date_from=DAY, **limit) == set()


@pytest.mark.parametrize(
    "limit, used",
    [
        ({}, None),
        ({"source": "all"}, None),
        ({"source": "claude_code"}, [None, None, None, "claude_code", None]),
        ({"importance_min": 0}, [None, None, None, None, 0]),
        (
            {"tag": "wanted", "date_from": DAY, "date_to": DAY, "source": "claude_code", "importance_min": 7},
            ["wanted", "2026-12-19T22:00:00Z", "2026-12-20T21:59:59Z", "claude_code", 7],
        ),
        ({"tag": "wanted"}, ["wanted", None, None]),
        (
            {"date_from": "2026-12-19T22:00:00Z", "date_to": "2999-12-31T23:59:59-05:00"},
            [None, "2026-12-19T22:00:00Z", "3000-01-01T04:59:59Z"],
        ),
        ({"tag": "wanted", "date_to": "2026-12-20"}, ["wanted", None, "2026-12-20T21:59:59Z"]),
    ],
)
def test_the_helper_says_which_limits_it_used(store, helper, limit, used):
    add(store, "needle", created_at="2026-12-20T09:00:00Z", tags=["wanted"], importance=8)
    store.build_binary_index()
    metadata = helper("synthetic", **limit)["metadata"]
    assert metadata["structuredContent"]["total"] == 1
    # BrainBar trusts the answer to such a question only with this. An older helper cannot send it.
    assert metadata.get("limits") == used
    wrong = helper("synthetic", **{**limit, "date_from": "monday"})
    assert wrong["isError"] and "limits" not in wrong["metadata"]


@pytest.mark.parametrize("limit", [{"date_from": DAY}, {"tag": "wanted"}, {}], ids=str)
def test_a_cut_among_the_operational_notes_counts_for_a_limited_search(store, helper, monkeypatch, limit):
    with store.conn:
        add(store, "word", created_at="2026-12-20T09:00:00Z", tags=["wanted"])
        store.conn.executemany(
            """INSERT INTO chunks (id, content, metadata, source_file, content_type, char_count, source, created_at,
               tags, content_class) VALUES (?, 'synthetic job', '{}', 'jobs.jsonl', 'assistant_text', 13,
               'claude_code', '2026-12-20T09:00:00Z', '["wanted"]', 'operational')""",
            ((f"job-{i}",) for i in range(300)),
        )
        store.build_binary_index()
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS", 0)
    metadata = helper("synthetic", include_operational=True, **limit)["metadata"]
    assert metadata["ms"]["ftsInterrupted"] == 1 and metadata["structuredContent"]["total"]
    # Without a limit such a cut has never been told.
    assert metadata.get("fts_incomplete", False) == bool(limit)
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS", 60_000)
    assert "fts_incomplete" not in helper("synthetic", include_operational=True, **limit)["metadata"]


@pytest.mark.parametrize("query", ["lantern", "what broke in lantern?"])
def test_file_notes_include_edit_session(store, ask, query):
    add(store, "orchid")
    store.build_binary_index()
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', '2026-12-20T09:00:00Z', 'session-1', 'edit', 'hybrid-test')"
    )
    store.conn.execute(
        "INSERT INTO session_context(session_id, project, branch, plan_name, started_at)"
        " VALUES ('session-1', 'hybrid-test', 'fix/lantern-glow', 'glow-plan', '2026-12-20T08:00:00Z')"
    )
    text = "\n".join(ask(query, file_path="src/lantern.py"))
    assert text.count("**edit**") == 1 and "orchid" in text
    assert text.count("### Sessions That Touched This") == 1
    assert "- session- | fix/lantern-glow | plan: glow-plan | 2026-12-20T08:00:00" in text


@pytest.mark.parametrize("with_context", [False, True])
def test_file_notes_empty_with_edit_history(store, ask, with_context):
    from scripts.search_latency_bench import answer_count

    store.build_binary_index()
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', '2026-12-20T09:00:00Z', 'session-1', 'edit', 'hybrid-test')"
    )
    if with_context:
        store.conn.execute(
            "INSERT INTO session_context(session_id, project, branch) VALUES ('session-1', 'hybrid-test', 'fix/glow')"
        )
    text = "\n".join(ask("lantern", file_path="src/lantern.py"))
    assert "**edit**" in text and ("fix/glow" in text) == with_context
    assert "No related notes found" in text and "No recall data found" not in text
    result = {"_meta": {"s": "h"}, "content": [{"type": "text", "text": text}]}
    assert answer_count(result, "c07") == 0


def test_file_notes_survive_broken_session_and_bound_lookups(store, ask, monkeypatch):
    add(store, "orchid")
    store.build_binary_index()
    store.conn.executemany(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', ?, ?, 'edit', 'hybrid-test')",
        [(f"2026-12-20T09:00:{i:02d}Z", f"session-{i // 2}") for i in range(12)],
    )
    calls = []

    def context(sid):
        calls.append(sid)
        if sid == "session-0":
            raise RuntimeError("broken session")
        return {"session_id": sid, "branch": f"fix/{sid}", "project": "hybrid-test"}

    monkeypatch.setattr(store, "get_session_context", context)
    text = "\n".join(ask("lantern", file_path="src/lantern.py"))
    assert calls == [f"session-{i}" for i in range(5)]
    assert "orchid" in text and text.count("fix/session-") == 4
    assert text.count("**edit**") == 12


def test_file_notes_survive_missing_history(store, helper, monkeypatch):
    from brainlayer.mcp import search_handler

    add(store, "orchid")
    add(store, "amber", AWAY)
    store.build_binary_index()
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', '2026-12-20T09:00:00Z', 'session-1', 'edit', 'hybrid-test')"
    )
    full = helper("lantern.py")["text"]
    assert "**edit**" in full and "orchid" in full and "amber" in full
    store.conn.execute("ALTER TABLE file_interactions RENAME TO missing_history")
    search_repo.clear_hybrid_search_cache()
    partial = helper("lantern.py")
    assert not partial.get("isError")
    assert "Could not read the file's full history." in partial["text"]
    assert partial["text"].split("### Related Knowledge")[1].startswith(full.split("### Related Knowledge")[1])
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: None)
    assert helper("lantern.py")["isError"]


@pytest.mark.parametrize(
    "limits",
    [
        {"tag": "wanted"},
        {"importance_min": 7},
        {"content_type": "user_message"},
        {"tag": "wanted", "importance_min": 7},
    ],
)
@pytest.mark.parametrize("query", ["lantern", "what broke in lantern?"])
def test_file_notes_obey_filters(store, ask, query, limits):
    from brainlayer.mcp import search_handler

    add(store, "orchid", tags=["wanted"], importance=9, content_type="user_message")
    add(store, "amber", tags=["other"], importance=1)
    store.build_binary_index()
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project)"
        " VALUES ('src/lantern.py', '2026-12-20T09:00:00Z', 'session-1', 'edit', 'hybrid-test')"
    )
    store.store_session_context(
        "session-1", "hybrid-test", branch="fix/glow", plan_name="lantern", started_at="2026-12-20T08:00:00Z"
    )
    result = asyncio.run(
        search_handler._brain_search(
            query=query, file_path="src/lantern.py", consumer="orchestrator", allow_helper_route=False, **limits
        )
    )
    text = "\n".join(part.text for part in result)
    assert "- session- | fix/glow | plan: lantern | 2026-12-20T08:00:00" in text
    assert "**edit**" in text
    assert "orchid" in text
    assert "amber" not in text


@pytest.mark.parametrize("extra", [False, True])
def test_native_tag_notice_requires_an_unseen_note(store, helper, monkeypatch, extra):
    from brainlayer import flat_binary

    monkeypatch.setattr(search_repo, "_SQLITE_VEC_MAX_K", 2)
    add(store, "one", tags=["wanted"])
    add(store, "two", tags=["wanted"])
    if extra:
        add(store, "far", AWAY, tags=["wanted"])
    store.build_binary_index()
    with flat_binary._scan_lock:
        reply = helper("absentword", tag="wanted", num_results=5)
    assert reply["metadata"]["ms"]["flatFallback"] == "busy"
    fields = reply["metadata"]["structuredContent"]
    assert {row["chunk_id"] for row in fields["results"]} == {"one", "two"}
    assert bool(fields.get("degraded")) == extra
    assert ("incomplete" in reply["text"]) == extra
    assert "stopped early" not in reply["text"]


def test_failed_population_count_prevents_cache_hit(store, monkeypatch):
    import apsw

    add(store, "orchid")
    store.build_binary_index()

    def search():
        with search_profile.collect() as stages:
            found = store.hybrid_search(QUERY, "absentword", n_results=5, brainbar_helper_fast_profile=True)
        assert found["ids"][0] == ["orchid"]
        return stages.get("c", 0)

    def fail_count():
        raise apsw.SQLError("population unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_filtered_knn_population_bound", fail_count)
        before = search_repo._last_knn_count_failure.get()
        assert not search()
        assert search_repo._last_knn_count_failure.get() is not before
    assert not search()
    assert search() == 1
