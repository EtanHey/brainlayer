"""Opening-word recall on the helper and in-process interactive search paths."""

import shutil
from contextlib import nullcontext
from functools import cache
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


def _ranked(store, query=OPENING, embedding=None, *, fast=True, **kwargs):
    return store.hybrid_search(
        query_embedding=embedding,
        query_text=query,
        n_results=10,
        brainbar_helper_fast_profile=fast,
        warm_rrf=True,
        **kwargs,
    )["ids"][0]


def _fts_ids(store, match):
    sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 60"
    return [row[0] for row in store.conn.execute(sql, (match,))]


@pytest.fixture(scope="module", params=[False, True])
def opening_seed(tmp_path_factory, request):
    return tmp_path_factory.mktemp("seed") / "opening.db", request.param


@cache
def _seed(path, shared):
    store = VectorStore(path)
    try:
        target = store_memory(store, None, "red blue green" + " background" * 300, "note")["id"]
        for i in range(55):
            prefix = "red blue green" if shared else ("preface red blue green" if i % 2 else "green blue red")
            store_memory(store, None, f"{prefix} row{i} lot{i} plot{i} marker{i}", "note")
    finally:
        store.close()
    assert not path.with_suffix(".db-wal").exists()
    return target


@pytest.fixture
def crowded_store(tmp_path, opening_seed):
    path, shared = opening_seed
    # Write the seed under the same per-test isolation as a normal store.
    target = _seed(path, shared)
    db = VectorStore(shutil.copyfile(path, tmp_path / "opening.db"))
    try:
        yield db, target, shared
    finally:
        db.close()


@pytest.mark.parametrize("query", ["red", "red blue", "red blue green"])
@pytest.mark.parametrize("fast", [True, False])
def test_short_opening_beyond_candidate_limit(crowded_store, query, fast):
    store, target, shared = crowded_store
    match = _escape_fts5_query(query)
    primary = _fts_ids(store, match)
    assert len(primary) == 56 and primary[55] == target
    openings = _fts_ids(store, f'content : ^"{query}"')
    if shared:
        # All 56 notes have the requested opening. Only the best phrase hit gets a slot.
        assert len(openings) == 56 and openings[0] != target
    else:
        assert openings == [target]
    ordinary = _ranked(store, query, fast=fast, fts_query_override=match)
    assert ordinary == primary[:10]
    remaining = [cid for cid in ordinary if cid != openings[0]]
    assert _ranked(store, query, fast=fast) == [openings[0], *remaining[:9]]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["in_process", "content_type", "helper_unavailable"])
async def test_dispatch_recovers_eligible_opening_in_process(store, monkeypatch, route):
    target = _crowded_opening(store, 55)
    content_type = "note" if route == "content_type" else None
    if content_type:
        wrong = store_memory(store, None, OPENING + " short alternative", "idea")["id"]
        assert _fts_ids(store, f'content : ^"{OPENING}"') == [wrong, target]
    assert _fts_ids(store, _escape_fts5_query(OPENING)).index(target) >= 50
    assert store._trigram_fts_available
    attempts = []
    calls = []
    hybrid = store.hybrid_search

    def unavailable(sock, *_args, **_kwargs):
        attempts.append(sock)
        raise ConnectionRefusedError

    def deferred(_query):
        raise RuntimeError("deferred")

    def record_search(**kwargs):
        calls.append((kwargs["brainbar_helper_fast_profile"], kwargs["warm_rrf"], kwargs["content_type_filter"]))
        return hybrid(**kwargs)

    monkeypatch.setattr(store, "hybrid_search", record_search)
    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: None)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=deferred))
    monkeypatch.setattr(search_handler, "_helper_route_enabled", lambda: True)
    monkeypatch.setattr(search_handler, "_warm_helper_socket_candidates", lambda: ["synthetic"])
    monkeypatch.setattr(search_handler, "_forward_to_helper", unavailable)
    _, result = await search_handler._brain_search(
        query=OPENING,
        consumer="orchestrator",
        num_results=10,
        content_type=content_type,
        allow_helper_route=route != "in_process",
    )
    assert attempts == (["synthetic"] if route == "helper_unavailable" else [])
    assert calls == [(False, True, content_type)]
    assert result["search_mode"] == "fts_fallback"
    ids = [row["chunk_id"] for row in result["results"]]
    if content_type:
        assert ids == [target]
    else:
        assert len(ids) == len(set(ids)) == 10 and target in ids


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


def test_opening_filters_type_before_selecting_one_shared_prefix(store):
    target = _crowded_opening(store, 50)
    wrong_type = store_memory(store, None, OPENING + " short alternative", "idea")["id"]
    sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 52"
    ids = [row[0] for row in store.conn.execute(sql, (_escape_fts5_query(OPENING),))]
    assert len(ids) == 52 and ids.index(target) >= 50
    phrase = f'content : ^"{OPENING}"'
    assert [row[0] for row in store.conn.execute(sql, (phrase,))] == [wrong_type, target]
    assert _ranked(store, source_filter="manual", content_type_filter="note") == [target]


@pytest.fixture
def crowded_types(store):
    for i in range(55):
        store_memory(store, None, f"preface quartz row{i} lot{i} plot{i} marker{i}", "idea", tags=["field"])
    target = store_memory(store, None, "context " * 100 + "quartz closing", "note", tags=["field"])["id"]
    primary = _fts_ids(store, '"quartz"')
    assert len(primary) == 56 and primary[-1] == target
    assert not _fts_ids(store, 'content : ^"quartz"')
    return primary


def test_typed_lexical_plan_starts_with_text_index(store, crowded_types, monkeypatch):
    target = crowded_types[-1]
    store.conn.execute("INSERT INTO kg_entity_chunks(entity_id, chunk_id) VALUES ('mineral', ?)", (target,))
    store.conn.execute("ANALYZE idx_chunks_content_type")
    assert store.conn.execute("SELECT stat FROM sqlite_stat1 WHERE idx='idx_chunks_content_type'").fetchone()
    plans = {}
    reader = store._get_read_conn()

    def record_plan(_cursor, sql, bindings):
        if "ORDER BY f.rank" in sql:
            table = sql.split("FROM ")[1].split()[0]
            plans[table] = [row[3] for row in reader.execute("EXPLAIN QUERY PLAN " + sql, bindings)]
        return True

    def traced_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(record_plan)
        return cursor

    monkeypatch.setattr(store, "_read_cursor", traced_cursor)
    for entity in (None, "mineral"):
        plans.clear()
        result = store.hybrid_search(
            None, "quartz", n_results=1, content_type_filter="note", entity_id=entity, include_operational=True
        )
        assert result["ids"][0] == [target]
        assert set(plans) == {"chunks_fts", "chunks_fts_trigram", "chunks_fts_operational"}
        for table, plan in plans.items():
            assert plan[0].startswith("SCAN f VIRTUAL TABLE"), (table, plan)


@pytest.mark.asyncio
async def test_typed_interior_dispatch_before_candidate_limit(store, crowded_types, monkeypatch):
    hybrid = store.hybrid_search
    read_cursor = store._read_cursor
    calls, limits = [], []

    def record_query(_cursor, sql, bindings):
        if "WHERE chunks_fts MATCH" in sql and "ORDER BY f.rank" in sql:
            limits.append(bindings[-1])
        return True

    def traced_cursor():
        cursor = read_cursor()
        cursor.setexectrace(record_query)
        return cursor

    def record_search(**kwargs):
        calls.append((kwargs["n_results"], kwargs["brainbar_helper_fast_profile"], kwargs["warm_rrf"]))
        assert kwargs["query_embedding"] is None
        return hybrid(**kwargs)

    monkeypatch.setattr(store, "_read_cursor", traced_cursor)
    monkeypatch.setattr(store, "hybrid_search", record_search)
    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: None)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_EMBED_IN_FLIGHT", SimpleNamespace(acquire=lambda blocking: False))

    async def ids(kind):
        limits.clear()
        _, result = await search_handler._brain_search(
            query="quartz", consumer="orchestrator", num_results=1, content_type=kind, allow_helper_route=False
        )
        assert result["search_mode"] == "fts_fallback"
        assert calls.pop() == (1, False, True)
        assert limits[0] == 50
        return [row["chunk_id"] for row in result["results"]]

    assert await ids(None) == crowded_types[:1]
    assert await ids("decision") == []
    assert await ids("note") == crowded_types[-1:]


@pytest.mark.parametrize("tag", [None, "field"])
def test_typed_interior_fast_search(store, crowded_types, tag):
    assert _ranked(store, "quartz", content_type_filter="note", tag_filter=tag) == crowded_types[-1:]


def test_typed_interior_interrupted_search_can_retry(store, crowded_types, monkeypatch):
    with monkeypatch.context() as patch, search_profile.collect() as stages:
        patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0)
        assert _ranked(store, "quartz feldspar mica granite", content_type_filter="note") == []
    assert stages["ftsInterrupted"] == 1
    with search_profile.collect() as retry:
        assert _ranked(store, "quartz feldspar mica granite", content_type_filter="note") == crowded_types[-1:]
    assert "c" not in retry


def _trace_fts(
    store, monkeypatch, *, primary_seconds=None, query_times=(), interrupt_or=False, opening_error=None, can_bound=True
):
    """Advance a fake clock at SQL execution or after primary completion. Keep real SQLite searches."""
    reader = store._get_read_conn()
    trace = SimpleNamespace(now=0.0, calls=[], checks=[])
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: trace.now, time=search_repo.time.time))

    def register(check, interval):
        if check is not None:
            trace.checks.append(check)
            if query_times:
                interval = 1  # Even a tiny synthetic opening query must reach SQLite's progress check.
        elif len(trace.checks) == 1 and primary_seconds is not None:
            trace.now = primary_seconds
        reader.set_progress_handler(check, interval)

    def record_query(_cursor, sql, bindings):
        if "WHERE chunks_fts" in sql:
            if len(trace.calls) < len(query_times):
                trace.now = query_times[len(trace.calls)]
            trace.calls.append(("operational" if "chunks_fts_operational" in sql else "primary", bindings[-1]))
            if interrupt_or and " OR " in bindings[0]:
                raise apsw.InterruptError("interrupted")
            if opening_error and len(trace.calls) == 2 and bindings[-1] == 1:
                raise opening_error("interrupted")
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(record_query)
        return SimpleNamespace(
            execute=cursor.execute,
            get_connection=lambda: SimpleNamespace(set_progress_handler=register if can_bound else None),
        )

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    return trace


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(
    ("error", "profiled"), [(apsw.InterruptError, True), (apsw.SQLError, True), (apsw.InterruptError, False)]
)
def test_interrupted_opening_keeps_order_but_does_not_cache_fallback(store, monkeypatch, error, profiled, fast):
    target = _crowded_opening(store, 11)
    original = _ranked(store, fast=fast, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == 10 and target not in original
    trace = _trace_fts(store, monkeypatch, opening_error=error)
    attempt = [("primary", 50), ("primary", 1)]
    with search_profile.collect() if profiled else nullcontext() as first:
        assert _ranked(store, fast=fast) == original
    if profiled:
        assert first["ftsInterrupted"] == 1
    assert trace.calls == attempt

    promoted = [target, *original[:9]]
    with search_profile.collect() as second:
        assert _ranked(store, fast=fast) == promoted
    assert "ftsInterrupted" not in second and "c" not in second
    assert trace.calls == attempt * 2
    with search_profile.collect() as third:
        assert _ranked(store, fast=fast) == promoted
    assert third["c"] == 1 and trace.calls == attempt * 2


def test_only_optional_lookup_has_a_deadline_in_process(store, monkeypatch):
    target = _crowded_opening(store, 11)
    trace = _trace_fts(store, monkeypatch)
    assert _ranked(store, fast=False, include_operational=True)[0] == target
    assert trace.calls == [("primary", 50), ("primary", 1), ("operational", 50)]
    assert len(trace.checks) == 1
    trace.now = 0.049
    assert trace.checks[0]() == 0
    trace.now = 0.050
    assert trace.checks[0]() == 1


@pytest.mark.parametrize("fast", [True, False])
def test_missing_progress_handler_never_starts_unbounded_opening(store, monkeypatch, fast):
    target = _crowded_opening(store, 11)
    original = _ranked(store, fast=fast, fts_query_override=_escape_fts5_query(OPENING))
    assert target not in original
    trace = _trace_fts(store, monkeypatch, can_bound=False)
    assert _ranked(store, fast=fast) == original
    assert trace.calls == [("primary", 50)]


def test_completed_empty_opening_lookup_is_cacheable(store, monkeypatch):
    _crowded_opening(store, 11)
    query = " ".join(reversed(OPENING.split()))
    original = _ranked(store, query, fts_query_override=_escape_fts5_query(query))
    trace = _trace_fts(store, monkeypatch)
    with search_profile.collect() as first:
        assert _ranked(store, query) == original
    assert "ftsInterrupted" not in first
    with search_profile.collect() as second:
        assert _ranked(store, query) == original
    assert second["c"] == 1 and trace.calls == [("primary", 50), ("primary", 1)]


@pytest.mark.parametrize("count", [9, 10])
@pytest.mark.parametrize("fast", [True, False])
def test_no_opening_lookup_when_primary_fits(store, monkeypatch, count, fast):
    target = _crowded_opening(store, count - 1)
    original = _ranked(store, fast=fast, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == count and original[-1] == target
    trace = _trace_fts(store, monkeypatch, primary_seconds=0.600)
    assert _ranked(store, fast=fast) == original
    with search_profile.collect() as retry:
        assert _ranked(store, fast=fast) == original
    assert retry["c"] == 1  # No eligible opening was skipped, even at the helper deadline.
    assert trace.calls == [("primary", 50)]


@pytest.mark.parametrize(
    ("fast", "primary", "opening", "interrupted"),
    [
        (True, 0.500, 0.599, False),
        (True, 0.500, 0.600, True),
        (False, 1.000, 1.049, False),
        (False, 1.000, 1.050, True),
    ],
)
def test_opening_uses_remaining_helper_time_or_own_warm_budget(store, monkeypatch, fast, primary, opening, interrupted):
    target = _crowded_opening(store, 11)
    original = _ranked(store, fast=fast, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == 10 and target not in original
    trace = _trace_fts(store, monkeypatch, query_times=(primary, opening))
    promoted = [target, *original[:9]]
    with search_profile.collect() as stages:
        assert _ranked(store, fast=fast) == (original if interrupted else promoted)
    assert trace.calls == [("primary", 50), ("primary", 1)]
    assert stages.get("ftsInterrupted", 0) == int(interrupted)
    if interrupted:
        # The incomplete ranking must not stick. Retry with the clock held still.
        with search_profile.collect() as retry:
            assert _ranked(store, fast=fast) == promoted
        assert "c" not in retry and "ftsInterrupted" not in retry


@pytest.mark.parametrize("override_ms", [None, 125])
def test_primary_interrupt_at_helper_deadline_clears_reader_handler(store, monkeypatch, override_ms):
    target = store_memory(store, None, OPENING, "note")["id"]
    if override_ms is not None:
        monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", override_ms)
    deadline = 0.600 if override_ms is None else override_ms / 1000
    trace = _trace_fts(store, monkeypatch, query_times=(deadline,))
    with search_profile.collect() as stages:
        assert _ranked(store) == []
    assert stages["ftsInterrupted"] == 1
    assert trace.calls == [("primary", 50)]
    # The same reader must still work with the clock at the expired deadline.
    assert store._get_read_conn().execute("SELECT id FROM chunks").fetchall() == [(target,)]


def test_exhausted_primary_budget_skips_opening_without_losing_hits(store, monkeypatch):
    target = _crowded_opening(store, 11)
    original = _ranked(store, fts_query_override=_escape_fts5_query(OPENING))
    assert len(original) == 10 and target not in original
    trace = _trace_fts(store, monkeypatch, primary_seconds=0.600)
    with search_profile.collect() as stages:
        assert _ranked(store) == original
    assert trace.calls == [("primary", 50)]
    assert "ftsInterrupted" not in stages
    with search_profile.collect() as retry:
        assert _ranked(store) == [target, *original[:9]]
    assert "c" not in retry and "ftsInterrupted" not in retry
    assert trace.calls == [("primary", 50), ("primary", 50), ("primary", 1)]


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


def test_uncrowded_typed_search_keeps_bm25_order(store):
    target = _crowded_opening(store, 8)
    partial = store_memory(store, None, "compass willow granite silver meadow harbor", "note")["id"]
    assert _ranked(store, content_type_filter="note", fts_query_override=_escape_fts5_query(OPENING)) == [
        partial,
        target,
    ]
    assert _ranked(store, content_type_filter="note") == [partial, target]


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
    assert trace.calls == [("primary", 50), ("primary", 10), ("primary", 1), ("operational", 50)]
    # Operational gets its own 50 ms starting at 40 ms.
    trace.now = 0.089
    assert [check() for check in trace.checks] == [0, 0, 0, 0]
    trace.now = 0.091
    assert [check() for check in trace.checks] == [0, 0, 0, 1]
    trace.now = 0.599
    assert [check() for check in trace.checks] == [0, 0, 0, 1]
    trace.now = 0.600
    assert [check() for check in trace.checks] == [1, 1, 1, 1]


@pytest.fixture
def helper_search(store, monkeypatch, tmp_path):
    """Send brain_search to the helper with the model deferred and a real WAL reader."""
    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper

    def deferred(_query):
        raise RuntimeError("deferred")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr("brainlayer.scoping.resolve_project_scope", lambda: None)
    monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
    monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=deferred))
    helper = HybridSearchHelper(tmp_path / "helper.sock", store.db_path)
    insert = """
        INSERT INTO chunks(id, content, metadata, source_file, content_type, source)
        VALUES (?, ?, '{}', 'manual', 'note', 'manual')
    """
    with store.conn:
        store.conn.executemany(insert, [(f"old{i}", f"preface red blue green marker{i}") for i in range(55)])

    def search():
        args = {"query": "red blue green", "num_results": 10, "consumer": "orchestrator"}
        response = helper._handle_request({"method": "brain_search", "arguments": args})
        metadata = response["metadata"]
        result = metadata["structuredContent"]
        assert result["search_mode"] == "fts_fallback"
        return [hit["chunk_id"] for hit in result["results"]], metadata["ms"]

    def add_opening():
        store.conn.execute(insert, ("new", "red blue green" + " background" * 300))

    return search, add_opening


def test_helper_retries_opening_skipped_at_primary_deadline(store, helper_search, monkeypatch):
    search, add_opening = helper_search
    add_opening()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: clock.now, time=search_repo.time.time))

    def last_primary_read(_cursor, sql, _bindings):
        if "CROSS JOIN chunks_fts f" in sql:
            clock.now = 0.600
        return True

    store._get_read_conn().setexectrace(last_primary_read)
    first, stages = search()
    assert clock.now == 0.600 and "ftsInterrupted" not in stages
    assert first == [f"old{i}" for i in range(10)]
    retry, stages = search()
    assert retry == ["new", *first[:9]]
    assert "c" not in stages
    assert search()[1]["c"] == 1


def test_helper_opening_cannot_mix_two_commits(store, helper_search):
    search, add_opening = helper_search
    reader = store._get_read_conn()
    committed = False

    def replace_notes(_cursor, sql, _bindings):
        nonlocal committed
        if not committed and "CROSS JOIN chunks_fts f" in sql:
            with store.conn:
                store.conn.execute("UPDATE chunks SET archived_at = '2026-01-01'")
                add_opening()
            committed = True
        return True

    reader.setexectrace(replace_notes)
    during, _ = search()
    assert committed and not reader.in_transaction
    assert during == [f"old{i}" for i in range(10)]
    assert search()[0] == ["new"]
    assert store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()[0][0] == 0


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("caller_owns", [False, True])
def test_warm_opening_shares_the_single_statement_primary_snapshot(
    store, helper_search, monkeypatch, wrapped, caller_owns
):
    monkeypatch.setattr(search_repo, "_WARM_OPENING_FTS_BUDGET_MS", 5000.0)
    _, add_opening = helper_search
    reader = store._get_read_conn()
    if wrapped:
        _trace_fts(store, monkeypatch)  # Exposes a progress handler but no getautocommit.
    if caller_owns:
        reader.execute("BEGIN")
    inserted = False

    def insert_while_reading(_cursor, row):
        nonlocal inserted
        if not inserted and row[0] == "old0":
            add_opening()
            inserted = True
        return row

    reader.setrowtrace(insert_while_reading)
    ids = _ranked(store, "red blue green", fast=False)
    assert inserted and ids == [f"old{i}" for i in range(10)]
    assert reader.in_transaction is caller_owns
    if caller_owns:
        reader.execute("ROLLBACK")
    assert _ranked(store, "red blue green", fast=False)[0] == "new"


def test_failed_begin_releases_snapshot(store, monkeypatch):
    reader = store._get_read_conn()
    cursor = reader.cursor()

    def execute(sql, *args, **kwargs):
        result = cursor.execute(sql, *args, **kwargs)
        if sql == "BEGIN":
            raise RuntimeError("interrupted after BEGIN")
        return result

    monkeypatch.setattr(store, "_read_cursor", lambda: SimpleNamespace(execute=execute, get_connection=lambda: reader))
    with pytest.raises(RuntimeError, match="interrupted after BEGIN"):
        _ranked(store, fast=False)
    assert not reader.in_transaction
