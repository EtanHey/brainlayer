"""Opening-word recall on the interactive helper's bounded hybrid path."""

from types import SimpleNamespace

import apsw
import pytest

from brainlayer import search_profile, search_repo
from brainlayer._helpers import _escape_fts5_query
from brainlayer.mcp import search_handler
from brainlayer.scoping import ConsumerScope
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore

OPENING = "amber lantern twilight orchard kestrel cobalt harbor meadow silver granite willow compass"
VECTOR = [1.0] + [0.0] * 1023


@pytest.fixture
def store(tmp_path):
    db = VectorStore(tmp_path / "opening.db")
    try:
        yield db
    finally:
        db.close()


def _ranked(store, query=OPENING, embedding=None, **kwargs):
    return store.hybrid_search(
        query_embedding=embedding,
        query_text=query,
        n_results=10,
        brainbar_helper_fast_profile=True,
        warm_rrf=True,
        **kwargs,
    )["ids"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("embedded", [False, True])
async def test_saved_opening_survives_shorter_partial_matches(store, embedded, monkeypatch):
    def embed(text):
        return VECTOR if text.startswith(OPENING) else [0.0, 1.0] + [0.0] * 1022

    embed_fn = embed if embedded else None
    target = store_memory(
        store, embed_fn, OPENING + " common background" * 150, "note", project="garden", tags=["field"]
    )["id"]
    words = OPENING.split()
    partials = set()
    for i in range(55):
        skip = i % len(words)
        partial = " ".join(words[:skip] + words[skip + 1 :])
        text = f"{partial} plot{i} sector{i} sample{i} marker{i} label{i}"
        partials.add(store_memory(store, embed_fn, text, "note", project="plots")["id"])
    assert len(partials) == 55
    vector = VECTOR if embedded else None
    assert _ranked(store, embedding=vector, project_filter="garden") == [target]
    assert _ranked(store, embedding=vector, tag_filter="field") == [target]
    assert _ranked(store, embedding=vector, tag_filter="absent") == []
    scoped = _ranked(store, embedding=vector, consumer_scope=ConsumerScope(role="worker", project_filter="plots"))
    assert len(scoped) == 10 and set(scoped) <= partials
    assert _ranked(store, fts_query_override=_escape_fts5_query(OPENING, match_mode="and")) == [target]
    assert target not in _ranked(store, fts_query_override=_escape_fts5_query(OPENING))

    def embed_query(_query):
        if not embedded:
            raise RuntimeError("deferred")
        return vector

    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=embed_query))
    _, result = await search_handler._search(query=OPENING, num_results=10, brainbar_helper_fast_profile=True)
    assert result["search_mode"] == ("hybrid" if embedded else "fts_fallback")
    if not embedded:
        assert result["fallback_reason"] == "embed_error:RuntimeError"
    ids = [row["chunk_id"] for row in result["results"]]
    assert target in ids[:10]
    assert len(ids) == len(set(ids)) == 10


def test_opening_respects_exclusions_and_keeps_partial_order(store):
    visible = {
        store_memory(store, None, f"harbor meadow willow row{i} type{i} series{i}", "note", tags=["field"])["id"]
        for i in range(16)
    }
    archived = store_memory(store, None, OPENING + " archived record", "note", tags=["field"])["id"]
    store.archive_chunk(archived)
    store_memory(
        store, None, OPENING + " checkpoint record", "note", chunk_origin="precompact_checkpoint", tags=["field"]
    )
    store_memory(store, None, OPENING + " audit record", "note", tags=["field", "audit"])
    untagged = store_memory(store, None, OPENING + " outside this tag", "note")["id"]
    ordinary = _ranked(store, tag_filter="field", fts_query_override=_escape_fts5_query(OPENING))
    assert len(ordinary) == 10 and set(ordinary) <= visible
    assert _ranked(store, tag_filter="field") == ordinary
    assert _ranked(store, tag_filter="field", include_archived=True)[0] == archived
    assert _ranked(store)[0] == untagged
    assert _ranked(store, "unknown glacier absent polar") == []


def test_opening_is_a_literal_content_prefix_not_an_interior_phrase(store):
    query = 'bronze "delta" ridge creek'
    for i in range(15):
        store_memory(store, None, f"ridge creek bronze delta row{i} lot{i} group{i}", "note")
    interior = store_memory(store, None, "preface bronze delta ridge creek" + " filler" * 200, "note")["id"]
    target = store_memory(store, None, "bronze delta ridge creek" + " background" * 260, "note")["id"]
    original = _ranked(store, query, fts_query_override=_escape_fts5_query(query))
    assert target not in original and interior not in original
    assert _ranked(store, query) == [target, *original[:9]]


def test_interrupted_opening_keeps_primary_results_and_reports_fallback(store):
    for i in range(12):
        store_memory(store, None, f"lantern orchard meadow row{i} plot{i} sample{i}", "note")
    limits = []

    def interrupt_second_lookup(_cursor, sql, bindings):
        if "WHERE chunks_fts MATCH" in sql:
            limits.append(bindings[-1])
            if len(limits) == 2:
                raise apsw.InterruptError("interrupted")
        return True

    original = _ranked(store, fts_query_override=_escape_fts5_query(OPENING))
    reader = store._get_read_conn()
    reader.setexectrace(interrupt_second_lookup)
    try:
        with search_profile.collect() as stages:
            assert _ranked(store) == original
        assert stages["ftsInterrupted"] == 1
        with search_profile.collect() as cached:
            assert _ranked(store) == original
        assert cached["c"] == 1
        assert limits == [50, 1]
    finally:
        reader.setexectrace(None)


def _crowded_opening(store, count):
    words = OPENING.split()
    for i in range(count):
        missing = i % len(words)
        partial = " ".join(words[:missing] + words[missing + 1 :])
        store_memory(store, None, f"{partial} row{i} lot{i} group{i} plot{i} marker{i}", "decision")
    return store_memory(store, None, OPENING + " background" * 300, "note")["id"]


def test_wrong_opening_type_cannot_evict_last_eligible_candidate(store):
    target = _crowded_opening(store, 49)
    eligible = store_memory(store, None, "compass willow granite silver meadow harbor" + " field" * 15, "idea")["id"]
    query = _escape_fts5_query(OPENING)
    sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 51"
    ids = [row[0] for row in store.conn.execute(sql, (query,))]
    assert ids[49:] == [eligible, target]
    assert _ranked(store, content_type_filter="note") == [target]
    assert _ranked(store, content_type_filter="idea") == [eligible]


def _trace_fts(store, monkeypatch, *, primary_seconds=0.0, interrupt_or=False):
    """Advance a fake clock when the primary handler clears. Keep real SQLite searches."""
    reader = store._get_read_conn()
    trace = SimpleNamespace(now=0.0, calls=[], checks=[])
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: trace.now, time=search_repo.time.time))

    def register(check, interval):
        if check is not None:
            trace.checks.append(check)
        elif len(trace.checks) == 1:
            trace.now = primary_seconds
        reader.set_progress_handler(check, interval)

    def record_query(_cursor, sql, bindings):
        if "WHERE chunks_fts" in sql:
            trace.calls.append(("operational" if "chunks_fts_operational" in sql else "primary", bindings[-1]))
            if interrupt_or and " OR " in bindings[0]:
                raise apsw.InterruptError("interrupted")
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(record_query)
        return SimpleNamespace(
            execute=cursor.execute, get_connection=lambda: SimpleNamespace(set_progress_handler=register)
        )

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    return trace


@pytest.mark.parametrize("count", [9, 10])
def test_no_opening_lookup_when_primary_fits(store, monkeypatch, count):
    target = _crowded_opening(store, count - 1)
    original = _ranked(store, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == count and original[-1] == target
    trace = _trace_fts(store, monkeypatch)
    assert _ranked(store) == original
    assert trace.calls == [("primary", 50)]


def test_exhausted_primary_budget_skips_opening_without_losing_hits(store, monkeypatch):
    target = _crowded_opening(store, 11)
    original = _ranked(store, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == 10 and target not in original
    trace = _trace_fts(store, monkeypatch, primary_seconds=0.050)
    with search_profile.collect() as stages:
        assert _ranked(store) == original
    assert trace.calls == [("primary", 50)]
    assert "ftsInterrupted" not in stages


def test_interrupted_primary_has_no_automatic_recovery_but_all_words_match(store, monkeypatch):
    target = _crowded_opening(store, 11)
    trace = _trace_fts(store, monkeypatch, interrupt_or=True)
    with search_profile.collect() as stages:
        assert _ranked(store) == []
    assert stages["ftsInterrupted"] == 1
    assert trace.calls == [("primary", 50)]
    with search_profile.collect() as control:
        assert _ranked(store, fts_query_override=_escape_fts5_query(OPENING, match_mode="and")) == [target]
    assert "ftsInterrupted" not in control
    assert trace.calls == [("primary", 50), ("primary", 50)]


def test_operational_hits_follow_opening_with_independent_deadline(store, monkeypatch):
    target = _crowded_opening(store, 11)
    partial = store_memory(store, None, "compass willow granite silver meadow harbor", "note")["id"]
    operational = store_memory(store, None, "heartbeat amber lantern", "note")["id"]
    assert _ranked(store, content_type_filter="note", fts_query_override=_escape_fts5_query(OPENING)) == [
        partial,
        target,
    ]
    assert _ranked(store, content_type_filter="note") == [target, partial]
    trace = _trace_fts(store, monkeypatch, primary_seconds=0.040)
    assert _ranked(store, content_type_filter="note", include_operational=True) == [target, partial, operational]
    assert trace.calls == [("primary", 50), ("primary", 1), ("operational", 50)]
    # Primary and opening expire together at 50 ms. Operational gets 40 + 50 ms.
    trace.now = 0.049
    assert [check() for check in trace.checks] == [0, 0, 0]
    trace.now = 0.050
    assert [check() for check in trace.checks] == [1, 1, 0]
    trace.now = 0.089
    assert trace.checks[-1]() == 0
    trace.now = 0.091
    assert trace.checks[-1]() == 1
