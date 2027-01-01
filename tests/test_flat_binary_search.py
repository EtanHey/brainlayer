"""BrainBar's binary candidates against the real sqlite-vec reference, on temporary stores."""

from contextlib import contextmanager

import pytest

QUERY = [1.0, -1.0] * 512


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, tmp_path):
    from brainlayer.search_repo import clear_hybrid_search_cache
    from brainlayer.vector_store import VectorStore

    with VectorStore(tmp_path / "flat.db") as db:
        yield db
    clear_hybrid_search_cache()


def add(store, name, embedding=QUERY, **kwargs):
    from tests.test_hybrid_search import _insert_chunk

    _insert_chunk(store, chunk_id=name, content=f"synthetic {name}", embedding=embedding, **kwargs)


@contextmanager
def matches(store):
    calls = []

    def trace(_cursor, sql, params):
        if "v.embedding MATCH vec_quantize_binary" in sql:
            calls.append(params[1])
        return True

    reader = store._get_read_conn()
    reader.set_exec_trace(trace)
    try:
        yield calls
    finally:
        reader.set_exec_trace(None)


def test_helper_uses_flat_candidates_and_keeps_binary_timer(store):
    from brainlayer import search_profile

    add(store, "needle")
    store.build_binary_index()
    with matches(store) as calls, search_profile.collect() as stages:
        result = store.hybrid_search(
            query_embedding=QUERY, query_text="synthetic", n_results=1, brainbar_helper_fast_profile=True, warm_rrf=True
        )
    assert result["ids"] == [["needle"]]
    assert stages["k"] >= 0
    assert calls == []
    assert stages["flat"] == "load"
    with matches(store) as calls:
        regular = store.hybrid_search(query_embedding=QUERY, query_text="synthetic", n_results=1, warm_rrf=True)
    assert calls
    assert regular == result


def test_filtered_hybrid_preserves_ranked_ids_scores_and_metadata(store):
    from brainlayer import search_profile
    from brainlayer.search_repo import clear_hybrid_search_cache

    with store.conn:
        for i in range(40):
            vector = [x * (i + 1 if j % 3 else 1) for j, x in enumerate(QUERY)]
            add(store, f"rank-{i}", vector, tags=["wanted" if i % 2 else "other"], metadata_obj={"slot": i})
        store.build_binary_index()
    params = dict(
        query_embedding=QUERY,
        query_text="synthetic",
        n_results=8,
        tag_filter="wanted",
        project_filter="hybrid-test",
        brainbar_helper_fast_profile=True,
        warm_rrf=True,
    )
    with store._get_read_conn(), matches(store) as calls:
        expected = store.hybrid_search(**params)
    assert calls == [400] and len(expected["ids"][0]) == 8
    clear_hybrid_search_cache(store.db_path)
    with matches(store) as calls, search_profile.collect() as stages:
        assert store.hybrid_search(**params) == expected
    assert not calls and stages["flat"] == "load" and "flatFallback" not in stages


def binary(db, count=1, query=QUERY, **filters):
    return db._binary_search(query, count, brainbar_helper_fast_profile=True, **filters)


def reference(db, *args, **kwargs):
    """Caller-owned transaction forces the original MATCH at the same fast-profile K."""
    with db._get_read_conn(), matches(db) as calls:
        expected = binary(db, *args, **kwargs)
        assert db._get_read_conn().in_transaction
    assert calls
    return expected, calls


def accelerated(db, *args, state="load", **kwargs):
    from brainlayer import search_profile

    with matches(db) as calls, search_profile.collect() as stages:
        actual = binary(db, *args, **kwargs)
    assert not calls and "flatFallback" not in stages
    assert stages["flat"] == state
    return actual


@pytest.fixture
def tied(store):
    # Four full vec0 chunks, a partial chunk, and holes before the K cut.
    with store.conn:
        for i in range(4120):
            add(store, f"tie-{i}", project="excluded" if i >= 1024 else "included")
        store.build_binary_index()
        store.conn.executemany(
            "DELETE FROM chunk_vectors_binary WHERE chunk_id=?",
            [("tie-1022",), ("tie-33",), ("tie-1800",), ("tie-4098",)],
        )
    return store


def test_cutoff_ties_across_chunks_with_holes_and_unused_slots(tied, monkeypatch):
    from brainlayer import flat_binary

    # Also cross many scratch blocks in a single cutoff tie.
    monkeypatch.setattr(flat_binary, "_BLOCK", 128)
    for k in (400, 1021, 1022, 1023, 4096):
        expected, calls = reference(tied, k)
        assert calls == [k] and len(expected["ids"][0]) == k
        assert accelerated(tied, k, state="load" if k == 400 else "reuse") == expected
    # A strictly better candidate from the last chunk must displace the
    # final member of the cutoff tie, even if that tie starts in chunk one.
    query = [-x for x in QUERY]
    tied._upsert_chunk_vector(tied.conn.cursor(), "tie-4119", query)
    expected, _ = reference(tied, 1023, query)
    assert expected["ids"][0][0] == "tie-4119"
    assert accelerated(tied, 1023, query) == expected


def test_wide_tag_after_retry_never_raises_the_match_limit(tied, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    tied.conn.execute("""UPDATE chunks SET tags='["tail"]' WHERE id IN ('tie-4096','tie-4097','tie-4099')""")
    native, calls = reference(tied, 3, tag_filter="tail")
    assert calls == [400, 4096] and native["ids"] == [[]]
    with matches(tied) as calls:
        found = binary(tied, 3, tag_filter="tail")
    assert calls == [] and not found.get("degraded")
    assert found["ids"] == [["tie-4099", "tie-4097", "tie-4096"]]


def test_filter_after_cutoff_retries_at_exact_limit(tied, monkeypatch):
    from brainlayer import flat_binary, search_profile

    expected, calls = reference(tied, 10, project_filter="excluded")
    assert calls == [400, 4096] and len(expected["ids"][0]) == 10
    seen = []
    nearest = flat_binary._Matrix.nearest

    def observe(self, query, k):
        seen.append(k)
        return nearest(self, query, k)

    monkeypatch.setattr(flat_binary._Matrix, "nearest", observe)
    with search_profile.collect() as stages:
        assert binary(tied, 10, project_filter="excluded") == expected
    assert stages["retry"] == 1 and stages["flat"] == "load"
    assert seen == calls


@pytest.mark.parametrize("legacy", [False, True])
def test_mixed_distances_and_visibility(store, monkeypatch, legacy):
    import numpy as np

    if legacy:
        if not hasattr(np, "bitwise_count"):
            pytest.skip("Default NumPy already uses legacy popcount. The extra comparison requires NumPy 2.")
        monkeypatch.delattr(np, "bitwise_count")
    rng = np.random.default_rng(44)
    with store.conn:
        for i in range(163):
            add(store, f"mixed-{i}", rng.standard_normal(1024).tolist(), metadata_obj={"n": i}, importance=6)
        add(store, "near", QUERY, importance=9)
        add(store, "far", [-x for x in QUERY], importance=7)
        store.build_binary_index()
        store.conn.execute("UPDATE chunks SET source_class='desktop' WHERE id='mixed-0'")
        store.conn.execute("UPDATE chunks SET source_class='brain-worker' WHERE id='mixed-1'")
        store.conn.execute("UPDATE chunks SET archived_at='2026-01-01' WHERE id='mixed-2'")
        store.conn.execute("UPDATE chunks SET chunk_origin='precompact_checkpoint' WHERE id='mixed-3'")
        store.conn.execute("UPDATE chunks SET content_class='operational' WHERE id='mixed-4'")
    for i, filters in enumerate(
        (
            {},
            dict(include_hidden_source_classes=True, include_archived=True, include_checkpoints=True),
            dict(importance_min=8),
            dict(project_filter="x' OR 1=1 --"),
        )
    ):
        expected, _ = reference(store, 200, **filters)
        result = accelerated(store, 200, state="load" if i == 0 else "reuse", **filters)
        assert result == expected
        if i == 0:
            assert not {f"mixed-{j}" for j in range(5)}.intersection(result["ids"][0])
            assert result["distances"][0][0] == 0 and result["distances"][0][-1] == 1024
        if i == 3:
            assert result["ids"] == [[]]


def test_reader_rotation_and_replacement_after_update_delete(store, monkeypatch):
    from brainlayer import flat_binary
    from brainlayer.vector_store import VectorStore

    add(store, "first")
    add(store, "second", [-x for x in QUERY])
    store.build_binary_index()
    assert accelerated(store)["ids"] == [["first"]]
    with VectorStore(store.db_path, readonly=True) as other:
        with monkeypatch.context() as patch:
            patch.setattr(flat_binary, "_load", lambda _conn: pytest.fail("reloaded unchanged pool snapshot"))
            assert accelerated(other, state="reuse")["ids"] == [["first"]]
        with store.conn:
            store._upsert_chunk_vector(store.conn.cursor(), "first", [-x for x in QUERY])
            store._upsert_chunk_vector(store.conn.cursor(), "second", QUERY)
        assert accelerated(store)["ids"] == [["second"]]
        store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='second'")
        store._get_read_conn().close()
        store._local.read_conn = None
        assert accelerated(store)["ids"] == [["first"]]
        assert accelerated(other, state="reuse")["distances"] == [[1024.0]]


def test_replaced_reader_path_cannot_fall_back_to_old_native_match(tmp_path, monkeypatch):
    from brainlayer.mcp import _shared
    from brainlayer.vector_store import VectorStore

    path = tmp_path / "flat.db"
    replacement = tmp_path / "replacement.db"
    for target, name in ((path, "original"), (replacement, "restored")):
        with VectorStore(target) as db:
            add(db, name)
            db.build_binary_index()
    monkeypatch.setenv("BRAINLAYER_DB", str(path))
    monkeypatch.setenv("BRAINLAYER_READ_POOL_SIZE", "1")
    _shared._close_search_vector_store()
    try:
        with _shared._search_store_checkout() as reader:
            assert accelerated(reader)["ids"] == [["original"]]
        for suffix in ("-wal", "-shm"):
            sidecar = tmp_path / f"flat.db{suffix}"
            if sidecar.exists():
                sidecar.rename(tmp_path / f"old.db{suffix}")
        replacement.replace(path)
        with _shared._search_store_checkout() as reader:
            assert accelerated(reader)["ids"] == [["restored"]]
    finally:
        _shared._close_search_vector_store()


def test_same_inode_symlink_falls_back_to_native_match(store, tmp_path):
    import apsw

    from brainlayer import search_profile

    add(store, "original")
    store.build_binary_index()
    expected, native = reference(store)
    assert accelerated(store) == expected
    reader = store._get_read_conn()
    path = tmp_path / "flat.db"
    assert path.samefile(reader.filename)
    original = path.rename(path.with_suffix(".original"))
    try:
        # SQLite's HAS_MOVED alone sees the same device and inode here.
        path.symlink_to(original)
        with matches(store) as calls, search_profile.collect() as stages:
            assert binary(store) == expected
        assert calls == native
        assert stages["flatFallback"] == "file" and "flat" not in stages
        assert reader.txn_state("main") == apsw.SQLITE_TXN_NONE
    finally:
        original.replace(path)


@pytest.mark.parametrize("failure", ["moved", "missing", "busy", "closed"])
def test_unavailable_previous_reader_reloads_then_reuses(store, monkeypatch, failure):
    import apsw

    from brainlayer import flat_binary
    from brainlayer.vector_store import VectorStore

    add(store, "old")
    add(store, "current", [-x for x in QUERY])
    store.build_binary_index()
    assert accelerated(store)["ids"] == [["old"]]
    previous = store._get_read_conn()
    store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='old'")
    identity = flat_binary._identity

    def check(conn):
        if conn is previous:
            if failure == "moved":
                raise flat_binary._Unavailable("file")
            if failure == "missing":
                raise FileNotFoundError
            raise apsw.BusyError
        return identity(conn)

    if failure == "closed":
        previous.close()
    monkeypatch.setattr(flat_binary, "_identity", check)
    with VectorStore(store.db_path, readonly=True) as current:
        assert accelerated(current)["ids"] == [["current"]]
        assert accelerated(current, state="reuse")["ids"] == [["current"]]


@pytest.mark.parametrize("interrupt_previous", [True, False])
def test_previous_interrupt_and_current_busy_propagate(store, monkeypatch, interrupt_previous):
    import apsw

    from brainlayer import flat_binary
    from brainlayer.vector_store import VectorStore

    add(store, "item")
    store.build_binary_index()
    accelerated(store)
    previous = store._get_read_conn()
    identity = flat_binary._identity
    error = apsw.InterruptError if interrupt_previous else apsw.BusyError

    def check(conn):
        if (conn is previous) == interrupt_previous:
            raise error
        return identity(conn)

    monkeypatch.setattr(flat_binary, "_identity", check)
    with VectorStore(store.db_path, readonly=True) as current:
        with pytest.raises(error):
            binary(current)
        assert current._get_read_conn().txn_state("main") == apsw.SQLITE_TXN_NONE


def test_fresh_readers_on_separate_files_never_share_candidates(store, tmp_path):
    from brainlayer.vector_store import VectorStore

    with VectorStore(tmp_path / "other.db") as other:
        for db, winner in ((store, "a"), (other, "b")):
            add(db, "a", QUERY if winner == "a" else [-x for x in QUERY])
            add(db, "b", QUERY if winner == "b" else [-x for x in QUERY])
            db.build_binary_index()
            assert accelerated(db)["ids"] == [[winner]]
        assert accelerated(store)["ids"] == [["a"]]


@pytest.mark.parametrize("during", ["load", "lookup"])
def test_writer_commit_during_scan_sees_one_view_then_refreshes(store, monkeypatch, during):
    from brainlayer import flat_binary

    add(store, "old")
    add(store, "new", [-x for x in QUERY])
    store.build_binary_index()
    original = flat_binary.np.unpackbits if during == "load" else flat_binary._Matrix.nearest
    committed = False

    def interleave(*args, **kwargs):
        nonlocal committed
        result = original(*args, **kwargs)
        if not committed:
            with store.conn:
                store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='old'")
                store.conn.execute("UPDATE chunks SET content='after commit' WHERE id='old'")
            committed = True
        return result

    if during == "load":
        monkeypatch.setattr(flat_binary.np, "unpackbits", interleave)
    else:
        monkeypatch.setattr(flat_binary._Matrix, "nearest", interleave)
    before = accelerated(store)
    assert committed and before["ids"] == [["old"]] and before["documents"] == [["synthetic old"]]
    assert accelerated(store)["ids"] == [["new"]]
    assert accelerated(store, state="reuse")["ids"] == [["new"]]


@pytest.mark.parametrize("failure", ["capacity", "version", "schema", "memory", "mapping", "snapshot"])
def test_fallback_is_observable_and_does_not_publish_failed_builds(store, monkeypatch, failure):
    from brainlayer import flat_binary, search_profile

    add(store, "match")
    store.build_binary_index()
    expected, native = reference(store)

    def out_of_memory(*_args):
        raise MemoryError

    with monkeypatch.context() as patch:
        if failure == "capacity":
            patch.setattr(flat_binary, "_MAX_ROWS", 0)
            patch.setattr(flat_binary.np, "empty", lambda *_a, **_k: pytest.fail("allocated oversized matrix"))
        elif failure == "version":
            patch.setattr(flat_binary, "_SUPPORTED", set())
        elif failure == "schema":
            patch.setattr(flat_binary, "_SCHEMA", "incompatible")
        elif failure == "mapping":
            patch.setattr(flat_binary._Matrix, "nearest", lambda *_: "[[-9999,0]]")
        elif failure == "snapshot":
            # Simulate a file switch at the final identity check.
            identities = iter([("db", 1, 2), ("db", 1, 3)])
            patch.setattr(flat_binary, "_identity", lambda _conn: next(identities))
        else:
            patch.setattr(flat_binary, "_hamming", out_of_memory)
        with matches(store) as calls, search_profile.collect() as stages:
            assert binary(store) == expected
        assert calls == native
        assert stages["flatFallback"] == ("MemoryError" if failure == "memory" else failure)
        assert "flat" not in stages
    assert accelerated(store) == expected


def test_native_dimension_errors_and_caller_snapshot_survive(store):
    import apsw

    from brainlayer import search_profile

    add(store, "before")
    store.build_binary_index()
    reader = store._get_read_conn()
    with pytest.raises(apsw.SQLError), matches(store) as calls:
        binary(store, query=QUERY[:512])
    assert calls == [400]
    assert reader.txn_state("main") == apsw.SQLITE_TXN_NONE
    assert accelerated(store)["ids"] == [["before"]]
    with reader, search_profile.collect() as stages:
        assert binary(store)["ids"] == [["before"]]
        store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='before'")
        assert binary(store)["ids"] == [["before"]]
        assert reader.in_transaction and stages["flatFallback"] == "reader"
    assert accelerated(store)["ids"] == [[]]


def test_concurrent_reader_has_no_wait_or_second_matrix(store, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from brainlayer import flat_binary, search_profile
    from brainlayer.vector_store import VectorStore

    add(store, "concurrent")
    store.build_binary_index()
    entered, release = Event(), Event()
    original = flat_binary._load

    def paused(conn):
        matrix = original(conn)
        entered.set()
        assert release.wait(5)
        return matrix

    def first_reader():
        with VectorStore(store.db_path, readonly=True) as db:
            return accelerated(db)

    monkeypatch.setattr(flat_binary, "_load", paused)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(first_reader)
        try:
            assert entered.wait(5)
            with search_profile.collect() as stages, matches(store) as calls:
                second = binary(store)
            assert stages["flatFallback"] == "busy" and calls == [400]
        finally:
            release.set()
        assert pending.result() == second


def test_scan_interruption_propagates_and_releases_snapshot(store, monkeypatch):
    import apsw

    from brainlayer import flat_binary

    add(store, "interrupt")
    store.build_binary_index()

    def interrupt(*_args):
        raise apsw.InterruptError

    with monkeypatch.context() as patch:
        patch.setattr(flat_binary, "_hamming", interrupt)
        with matches(store) as calls, pytest.raises(apsw.InterruptError):
            binary(store)
        assert calls == []
        assert store._get_read_conn().txn_state("main") == apsw.SQLITE_TXN_NONE
    assert accelerated(store)["ids"] == [["interrupt"]]
