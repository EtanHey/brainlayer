"""A split ranking must see exactly the text index seen by the search."""

import threading
from types import SimpleNamespace

import apsw
import pytest

from brainlayer import fts_parts, search_profile, search_repo
from brainlayer.vector_store import VectorStore


@pytest.mark.parametrize(("cores", "width"), [(4, 2), (7, 2), (8, 4), (12, 4)])
def test_reader_default_uses_mac_performance_cores(monkeypatch, cores, width):
    from brainlayer import fts_readers

    monkeypatch.setattr(fts_readers, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(fts_readers, "_performance_cores", lambda: cores)
    monkeypatch.delenv("BRAINLAYER_FTS_READERS", raising=False)
    fts_readers._default_width.cache_clear()
    try:
        group = fts_readers.Readers()
        assert group.width() == width
        monkeypatch.setenv("BRAINLAYER_FTS_READERS", "invalid")
        assert group.width() == width
        monkeypatch.setenv("BRAINLAYER_FTS_READERS", "1")
        assert group.width() == 1
        monkeypatch.setenv("BRAINLAYER_FTS_READERS", "9")
        assert group.width() == 4
    finally:
        fts_readers._default_width.cache_clear()


@pytest.mark.parametrize(
    "change",
    ["insert", "delete", "update", "merge", "optimize", "rank", "secure-delete", "replace-index"],
)
def test_snapshot_witness_detects_text_writes(tmp_path, change):
    path = str(tmp_path / "index.db")
    writer = apsw.Connection(path)
    writer.pragma("journal_mode", "wal")
    create = "CREATE VIRTUAL TABLE chunks_fts USING fts5(content)"
    writer.execute(create)
    if change == "secure-delete":
        writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('secure-delete', 1)")
    for i in range(8):
        writer.execute("INSERT INTO chunks_fts VALUES (?)", (f"red item{i}",))
    observer = apsw.Connection(path, flags=apsw.SQLITE_OPEN_READONLY)
    try:

        def records():
            return list(observer.execute("SELECT id, block FROM chunks_fts_data WHERE id IN (1, 10) ORDER BY id"))

        version = observer.pragma("data_version")
        before = records()
        if change == "insert":
            writer.execute("INSERT INTO chunks_fts VALUES ('red')")
        elif change in ("delete", "secure-delete"):
            writer.execute("DELETE FROM chunks_fts WHERE rowid = 1")
        elif change == "update":
            writer.execute("UPDATE chunks_fts SET content = 'tan item0' WHERE rowid = 1")
        elif change == "merge":
            writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('merge', -100)")
        elif change == "optimize":
            writer.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        elif change == "rank":
            writer.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('rank', 'bm25(2.0)')")
        else:
            writer.execute("DROP TABLE chunks_fts")
            writer.execute(create)
            for i in range(8):
                writer.execute("INSERT INTO chunks_fts VALUES (?)", (f"tan item{i}",))
            assert observer.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'red'").get == 0
            # A different index can have identical structure and averages.
            assert before == records()
        assert version != observer.pragma("data_version")
    finally:
        observer.close()
        writer.close()


@pytest.fixture
def readers(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_FTS_READERS", "4")
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_PART_ROWS", 100)
    path = tmp_path / "notes.db"
    with VectorStore(path) as writer, VectorStore(path, readonly=True) as store:
        with writer.conn:
            writer.conn.executemany(
                """INSERT INTO chunks(id, content, metadata, source_file, project, content_type, source)
                   VALUES (?, ?, '{}', 'manual', 'desk', 'note', 'manual')""",
                ((f"note{i}", "blue water" if i else "rare water") for i in range(2400)),
            )
        primary = store._get_read_conn()
        opened, calls = [], []
        state = SimpleNamespace(
            store=store, primary=primary, writer=writer.conn, opened=opened, calls=calls, on_sql=None
        )

        def trace(cursor, sql, bindings):
            conn = cursor.get_connection()
            calls.append((conn, sql, bindings))
            if state.on_sql:
                state.on_sql(conn, sql)
            return True

        def watch(conn):
            if conn.filename == str(path.resolve()) and conn.readonly("main"):
                opened.append(conn)
                conn.set_exec_trace(trace)

        primary.set_exec_trace(trace)
        apsw.connection_hooks.append(watch)
        try:
            yield state
        finally:
            apsw.connection_hooks.remove(watch)
            search_repo.clear_hybrid_search_cache()


def _search(readers, word="blue"):
    with search_profile.collect() as stages:
        result = readers.store.hybrid_search(
            None, word, fts_query_override=f'"{word}"', brainbar_helper_fast_profile=True, warm_rrf=True
        )
    return result["ids"][0], stages


def _assert_released(readers):
    for conn in [readers.primary, readers.store.conn, *readers.opened]:
        try:
            assert conn.get_autocommit() and conn.txn_state("main") == apsw.SQLITE_TXN_NONE
        except apsw.ConnectionClosedError:
            pass
    assert readers.writer.pragma("wal_checkpoint", "truncate")[0] == 0


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_ties_counts_and_rescore_across_ranges(readers, monkeypatch, width):
    monkeypatch.setenv("BRAINLAYER_FTS_READERS", str(width))
    expected = list(
        readers.writer.execute(
            """SELECT rank, rowid FROM chunks_fts WHERE chunks_fts MATCH 'blue' ORDER BY +rank, rowid"""
        )
    )
    assert len(expected) == 2399 and len({rank for rank, _ in expected}) == 1
    seen = []

    def exercise(terms, limit, part_rows, index, **kwargs):
        match = terms[0]
        assert index.first(match, part_rows + 1)[0] == part_rows + 1
        assert index.count(match, 99, 1811) == 1712
        assert index.count(match, 1811, None) == 589
        assert index.rank(match, None, 1801) == expected[:1801]
        assert index.rank(match, 1201, 1000) == expected[1199:2199]
        selected = expected[::7]
        assert index.rescore(match, [i for _, i in selected]) == {i: rank for rank, i in selected}
        seen.append(True)
        return [], True

    monkeypatch.setattr(fts_parts, "rank_in_parts", exercise)
    _search(readers)
    assert seen and len(readers.opened) == width - 1
    for conn in readers.opened:
        assert conn.pragma("cache_size") == -8192
        scans = [sql for c, sql, _ in readers.calls if c is conn and "MATCH ?" in sql]
        assert len(scans) == 5 and all("BETWEEN" in sql and "JOIN chunks" not in sql for sql in scans)
    _assert_released(readers)


def test_small_query_opens_nothing_then_large_query_reuses_and_closes(readers):
    assert _search(readers, "rare")[0] == ["note0"]
    assert not readers.opened
    first = _search(readers)[0]
    assert first and len(readers.opened) == 3
    search_repo.clear_hybrid_search_cache()
    assert _search(readers)[0] == first and len(readers.opened) == 3
    _assert_released(readers)
    readers.store.close()
    for conn in readers.opened:
        with pytest.raises(apsw.ConnectionClosedError):
            conn.cursor()


@pytest.mark.parametrize("when", ["between-opens", "before-last-read"])
def test_commit_between_readers_falls_back_to_original_snapshot(readers, when):
    committed = []

    def commit():
        committed.append(True)
        readers.writer.execute("UPDATE chunks SET content = 'red water' WHERE id = 'note1'")

    def between_opens(conn):
        if len(readers.opened) == 2 and conn is readers.opened[1]:
            commit()

    def write(conn, sql):
        if "sqlite_schema" in sql and len(readers.opened) == 3 and conn is readers.opened[2]:
            assert conn.in_transaction and conn.txn_state("main") == apsw.SQLITE_TXN_NONE
            commit()

    if when == "between-opens":
        apsw.connection_hooks.append(between_opens)
    else:
        readers.on_sql = write
    try:
        ids, stages = _search(readers)
    finally:
        if when == "between-opens":
            apsw.connection_hooks.remove(between_opens)
    assert committed and ids[0] == "note1" and "ftsInterrupted" not in stages
    assert not any("MATCH ?" in sql for c, sql, _ in readers.calls if c in readers.opened)
    assert sum("ORDER BY +rank" in sql for _, sql, _ in readers.calls) == 1
    _assert_released(readers)


def test_commit_after_snapshot_check_does_not_change_a_later_range(readers):
    # Make the winner in the last range disappear after the first split count.
    readers.writer.execute("UPDATE chunks SET content = 'blue' WHERE id = 'note2399'")
    committed = []

    def write(conn, sql):
        if conn is readers.primary and "BETWEEN" in sql and "count(*)" in sql and not committed:
            committed.append(True)
            readers.writer.execute("UPDATE chunks SET content = 'red water' WHERE id = 'note2399'")

    readers.on_sql = write
    ids, stages = _search(readers)
    assert committed and ids[0] == "note2399" and "ftsInterrupted" not in stages
    assert all(any(c is conn and "ORDER BY +rank" in sql for c, sql, _ in readers.calls) for conn in readers.opened)
    _assert_released(readers)
    assert "note2399" not in _search(readers)[0]


def test_interrupted_range_takes_precedence_over_a_failed_range(readers):
    # Two workers finish with different errors. The first future in submission order
    # cannot turn an interrupted statement into a successful retry.
    failures = []
    both = threading.Barrier(2, timeout=5)

    def fail(conn, sql):
        if "ORDER BY +rank" in sql and conn in readers.opened[:2]:
            failures.append(conn)
            both.wait()
            if conn is readers.opened[0]:
                raise apsw.IOError("read failed")
            raise apsw.InterruptError("interrupted")

    readers.on_sql = fail
    ids, stages = _search(readers)
    assert len(failures) == 2
    assert not ids and stages["ftsInterrupted"] == 1
    _assert_released(readers)


@pytest.mark.parametrize("stop", [True, False], ids=["clock", "io-error"])
def test_stopped_reader_discards_the_entire_statement(readers, monkeypatch, stop):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: clock.now, time=search_repo.time.time))
    failed = []

    def fail(conn, sql):
        if "ORDER BY +rank" in sql and readers.opened and conn is readers.opened[0]:
            failed.append(True)
            if stop:
                clock.now = 1.0
            else:
                raise apsw.IOError("read failed")

    readers.on_sql = fail
    ids, stages = _search(readers)
    assert failed == [True]
    retries = [
        sql for c, sql, _ in readers.calls if c is readers.primary and "ORDER BY +rank" in sql and "BETWEEN" not in sql
    ]
    if stop:
        assert not retries and not ids and stages["ftsInterrupted"] == 1
    else:
        assert len(retries) == 1 and ids[0] == "note1" and "ftsInterrupted" not in stages
    _assert_released(readers)


def test_existing_transaction_stays_on_its_reader(readers):
    readers.primary.execute("BEGIN")
    try:
        readers.primary.execute("SELECT count(*) FROM chunks").fetchall()
        readers.writer.execute("UPDATE chunks SET content = 'red water' WHERE id = 'note1'")
        assert _search(readers)[0][0] == "note1"
        assert not readers.opened and readers.primary.in_transaction
    finally:
        readers.primary.execute("ROLLBACK")


@pytest.mark.parametrize("remaining", [0, 8192, 3 * 8192])
def test_helper_pool_shares_one_set_within_ram_limit_and_releases_it_on_idle(readers, monkeypatch, tmp_path, remaining):
    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
    from brainlayer.mcp import _shared

    monkeypatch.setenv("BRAINLAYER_DB", str(readers.store.db_path))
    monkeypatch.setenv("BRAINLAYER_READ_CACHE_KB", "64000")
    monkeypatch.setenv("BRAINLAYER_READ_POOL_SIZE", "2")
    monkeypatch.setattr(_shared, "_READ_POOL_RAM_CLAMP_KB", 128000 + remaining)
    monkeypatch.setattr(_shared, "_search_vector_store_pool", None)
    monkeypatch.setattr(_shared, "_search_vector_store_pool_handles", [])
    monkeypatch.setattr(_shared, "_search_vector_store", None)
    try:
        first = _shared._get_search_vector_store()
        helper = HybridSearchHelper(socket_path=tmp_path / "unused.sock", db_path=first.db_path)
        helper._ready = True
        monkeypatch.setattr(helper, "_keep_warm_if_due", lambda: None)
        group = first._fts_readers
        for store in _shared._search_vector_store_pool_handles:
            assert store._fts_readers is group
            assert _search(SimpleNamespace(store=store))[0][0] == "note1"
            assert len(group.connections) == remaining // 8192
        extra = group.connections.copy()
        samples = []
        monkeypatch.setattr(group, "sample_idle", lambda: samples.append(True))
        helper._idle_tick()
        assert samples == [True]
        assert group.connections == extra
        group.last_used -= helper.idle_unload_seconds + 1
        helper._idle_tick()
        assert not group.connections
        for conn in extra:
            with pytest.raises(apsw.ConnectionClosedError):
                conn.cursor()
    finally:
        _shared._close_search_vector_store()


@pytest.fixture
def cpu_sample(monkeypatch):
    from brainlayer import fts_readers

    monkeypatch.delenv("BRAINLAYER_FTS_READERS", raising=False)
    state = SimpleNamespace(now=100.0, ticks=(0, 0, 0, 0), calls=0)

    def ticks():
        state.calls += 1
        if state.ticks is None:
            raise OSError("host statistics unavailable")
        return state.ticks

    monkeypatch.setattr(fts_readers, "time", SimpleNamespace(monotonic=lambda: state.now))
    monkeypatch.setattr(fts_readers, "_cpu_ticks", ticks, raising=False)
    monkeypatch.setattr(fts_readers, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(fts_readers, "_default_width", lambda: 4)
    return state


def test_idle_guard_search(readers, cpu_sample, monkeypatch):
    group = readers.store._fts_readers
    group.default_width = 4
    group._cores = 14
    group.sample_idle()
    cpu_sample.ticks = (100, 0, 0, 0)

    def search():
        search_repo.clear_hybrid_search_cache()
        return readers.store.hybrid_search(
            None, "blue", fts_query_override='"blue"', brainbar_helper_fast_profile=True, warm_rrf=True
        )

    with monkeypatch.context() as patch:
        patch.setattr(group, "lock", SimpleNamespace(acquire=lambda **kw: pytest.fail("busy search took lock")))
        busy = search()
    assert busy["ids"][0] and not readers.opened and cpu_sample.calls == 2
    cpu_sample.ticks = (100, 0, 100, 0)
    assert search() == busy
    assert len(readers.opened) == 3 and cpu_sample.calls == 3


def test_empty_reader_setting_preserves_idle_guard(cpu_sample, monkeypatch):
    from brainlayer import fts_readers

    group = fts_readers.Readers()
    assert group.width() == 4
    cpu_sample.ticks = (100, 0, 0, 0)
    assert group.width() == 1
    monkeypatch.setenv("BRAINLAYER_FTS_READERS", "invalid")
    assert group.width() == 4
    monkeypatch.setenv("BRAINLAYER_FTS_READERS", "")
    assert group.width() == 1


def test_idle_guard_freshness(cpu_sample, monkeypatch):
    from brainlayer import fts_readers

    group = fts_readers.Readers()
    assert group.width() == 4
    cpu_sample.ticks = (100, 0, 0, 0)
    assert group.width() == 1
    cpu_sample.now += 1
    assert group.width() == 1
    with monkeypatch.context() as patch:
        patch.setenv("BRAINLAYER_FTS_READERS", "3")
        assert group.width() == 3
    cpu_sample.now += 5
    assert group.width() == 4
    cpu_sample.ticks = (200, 0, 0, 0)
    assert group.width() == 4  # stale baseline
    cpu_sample.ticks = (300, 0, 0, 0)
    assert group.width() == 1
    cpu_sample.ticks = None
    assert group.width() == 4
    cpu_sample.ticks = (400, 0, 0, 0)
    assert group.width() == 4
    monkeypatch.setattr(fts_readers.sys, "platform", "linux")
    cpu_sample.ticks = (500, 0, 0, 0)
    assert group.width() == 4


def test_idle_guard_boundary_and_counter_wrap(cpu_sample):
    from brainlayer import fts_readers

    group = fts_readers.Readers()
    group._cores = 14
    cpu_sample.ticks = (0xFFFFFFFE, 0, 0, 0)
    assert group.width() == 4
    cpu_sample.ticks = (8, 0, 4, 0)  # ten busy ticks, four idle
    assert group.width() == 4
    cpu_sample.ticks = (19, 0, 7, 0)
    assert group.width() == 1
