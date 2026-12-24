"""A text search that runs out of time keeps what it ranked, and a finished one is unchanged."""

import random
from types import SimpleNamespace

import apsw
import pytest

from brainlayer import search_profile, search_repo
from brainlayer._helpers import _escape_fts5_query
from brainlayer.store import store_memory
from brainlayer.vector_store import VectorStore

COMMON = "plan session review"
HEBREW_COMMON = "תוכנית פגישה סיכום"
PART_ROWS = 6


@pytest.fixture
def store(tmp_path, monkeypatch):
    # raising=False lets these tests run, and fail on behaviour, on code that ranks in one piece.
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_PART_ROWS", PART_ROWS, raising=False)
    db = VectorStore(tmp_path / "parts.db")
    try:
        yield db
    finally:
        db.close()


def _note(store, text, kind="note", **kwargs):
    return store_memory(store, None, text, kind, **kwargs)["id"]


def _search(store, query, **kwargs):
    with search_profile.collect() as stages:
        ids = store.hybrid_search(
            query_embedding=None,
            query_text=query,
            n_results=5,
            brainbar_helper_fast_profile=True,
            warm_rrf=True,
            **kwargs,
        )["ids"][0]
    return ids, stages


def _clock_by_ranked_rows(store, monkeypatch, rows_per_budget):
    """A clock that only moves when FTS5 ranks: the 600 ms budget pays for ``rows_per_budget`` rows.

    SQLite itself does the interrupting, through the library's own progress handler.
    """
    reader = store._get_read_conn()
    side = store.conn.cursor()
    clock = SimpleNamespace(now=0.0, ranked=[], cost=0.6 / rows_per_budget)
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: clock.now, time=search_repo.time.time))

    def charge(_cursor, sql, bindings):
        if "ORDER BY f.rank" in sql:
            limits = [op for op in (">=", "<") if f"f.rowid {op} ?" in sql]
            where = "".join(f" AND rowid {op} ?" for op in limits)
            matches = side.execute(
                f"SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?{where}", bindings[: 1 + len(limits)]
            ).fetchone()[0]
            clock.ranked.append(matches)
            clock.now += matches * clock.cost
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(charge)
        handler = SimpleNamespace(set_progress_handler=lambda check, _interval: reader.set_progress_handler(check, 1))
        return SimpleNamespace(execute=cursor.execute, get_connection=lambda: handler)

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    return clock


def _whole_ranking(store, query, **kwargs):
    """The same search as one FTS5 statement with no clock."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_PART_ROWS", 10**9, raising=False)
        patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
        ids, stages = _search(store, query, **kwargs)
    assert "ftsInterrupted" not in stages
    search_repo.clear_hybrid_search_cache()
    return ids


@pytest.mark.parametrize(
    ("rare", "common"),
    [("kestrel", COMMON), ("tide-table", COMMON), ("שחף", HEBREW_COMMON)],
    ids=["word", "phrase", "hebrew"],
)
def test_stopped_clock_keeps_the_notes_with_the_rare_word(store, monkeypatch, rare, common):
    targets = {_note(store, f"{rare} sighting {i}") for i in range(2)}
    if rare == "tide-table":
        _note(store, "table tide words in the wrong order")
    crowd = {_note(store, f"{common} entry{i}") for i in range(40)}
    query = f"{rare} {common}"
    # The two rare notes cost little. Every note together costs four budgets.
    clock = _clock_by_ranked_rows(store, monkeypatch, 10)

    ids, stages = _search(store, query)

    assert set(ids) == targets
    assert stages["ftsInterrupted"] == 1
    # An incomplete answer is not cached: with time to spare the next search ranks everything.
    clock.cost = 0.0
    again, stages = _search(store, query)
    assert "ftsInterrupted" not in stages and "c" not in stages
    assert set(again[:2]) == targets and set(again[2:]) < crowd


@pytest.mark.parametrize(
    ("query", "override"),
    [("plan review", None), ("plan", None), ("plan review", '("plan" OR "planning") AND "review"')],
    ids=["all-words", "one-word", "expanded"],
)
def test_stopped_clock_keeps_the_newest_rows_of_a_query_that_cannot_be_split(store, monkeypatch, query, override):
    ids_by_age = [_note(store, f"plan review entry{i}") for i in range(40)]
    _note(store, "review without the other word")
    _clock_by_ranked_rows(store, monkeypatch, 10)

    ids, stages = _search(store, query, fts_query_override=override)

    assert len(ids) == 5 and set(ids) <= set(ids_by_age[-PART_ROWS:])
    assert stages["ftsInterrupted"] == 1


def test_stopped_operational_lookup_is_not_cached(store, monkeypatch):
    note = _note(store, "kestrel plan")
    _note(store, "heartbeat kestrel plan")
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS", 0.0)
    _clock_by_ranked_rows(store, monkeypatch, 1000)

    for _ in range(2):
        ids, stages = _search(store, "kestrel plan", include_operational=True)
        assert ids == [note]
        assert stages["ftsInterrupted"] == 1 and "c" not in stages


def _add_common_notes(store, words, count):
    """Straight into the table, because saving hundreds of notes one by one is slow."""
    store.conn.cursor().executemany(
        """
        INSERT INTO chunks (id, content, metadata, source_file, project, content_type, source, tags, importance)
        VALUES (?, ?, '{}', 'manual', 'desk', 'note', 'manual', '["office"]', 2)
        """,
        [(f"common-{i}", f"{words} filler{i} padding{i % 7}") for i in range(count)],
    )


@pytest.mark.parametrize(
    ("words", "filtered"),
    [(COMMON, name) for name in ("none", "tag", "project", "importance", "archived")]
    + [("plan plan session review", "none"), (HEBREW_COMMON, "none")],
    ids=["plain", "tag", "project", "importance", "archived", "repeated-word", "hebrew"],
)
def test_whole_ranking_fits_a_clock_that_one_statement_would_not(store, monkeypatch, words, filtered):
    """Once the leftover words cannot lift a note into the list, ranking stops early with the full answer."""
    monkeypatch.setattr(search_repo, "_MMR_CANDIDATE_LIMIT", 3)
    rare = "kestrel cobalt"
    marked = [
        _note(store, f"{rare} {words if i % 3 else ''} entry{i}", tags=["birds"], project="aviary", importance=9)
        for i in range(18)
    ]
    _add_common_notes(store, words, 400)
    kwargs = {
        "none": {},
        "tag": {"tag_filter": "birds"},
        "project": {"project_filter": "aviary"},
        "importance": {"importance_min": 8},
        "archived": {},
    }[filtered]
    if filtered == "archived":
        for chunk_id in marked[:2]:
            store.archive_chunk(chunk_id)
    query = f"{rare} {words}"
    expected = _whole_ranking(store, query, **kwargs)
    clock = _clock_by_ranked_rows(store, monkeypatch, 200)

    ids, stages = _search(store, query, **kwargs)

    assert "ftsInterrupted" not in stages
    assert ids == expected and set(ids) <= set(marked)
    assert sum(clock.ranked) < 200
    if filtered == "archived":
        assert not set(ids) & set(marked[:2])


def _random_index(rng):
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, note, chunk_id UNINDEXED)")
    words = [f"w{i}" for i in range(9)]
    weights = [2**i for i in range(9)]
    for i in range(rng.randint(20, 220)):
        body, note = (" ".join(rng.choices(words, weights, k=rng.randint(1, n))) for n in (30, 4))
        db.execute("INSERT INTO t VALUES (?, ?, ?)", (body, note, f"c{i}"))
    return db, words


def test_parts_equal_one_ranking_and_every_stop_keeps_true_matches():
    from brainlayer import fts_parts

    rng = random.Random(20261224)
    early = 0
    for _ in range(150):
        db, words = _random_index(rng)
        terms = [f'"{word}"' for word in rng.choices([*words, "absent", "w8 w7", "w8-w8"], k=rng.randint(1, 7))]
        limit, part_rows = rng.randint(1, 30), rng.randint(1, 60)
        top = db.execute("SELECT max(id) FROM t_docsize").fetchone()[0]
        whole = db.execute(
            "SELECT chunk_id, rank, rowid FROM t WHERE t MATCH ? ORDER BY rank, rowid", (" OR ".join(terms),)
        ).fetchall()
        ranked = []

        def run(stop_after):
            calls = 0
            ranked.clear()

            def tick():
                nonlocal calls
                calls += 1
                if calls > stop_after:
                    raise fts_parts.ClockStopped

            def count(match, cap):
                tick()
                sql = "SELECT count(*) FROM (SELECT 1 FROM t WHERE t MATCH ? LIMIT ?)"
                return db.execute(sql, (match, -1 if cap is None else cap)).fetchone()[0]

            def edge(match, below, n):
                tick()
                sql = "SELECT rowid FROM t WHERE t MATCH ? AND rowid < ? ORDER BY rowid DESC LIMIT 1 OFFSET ?"
                row = db.execute(sql, (match, below or top + 1, n - 1)).fetchone()
                return row[0] if row else None

            def fetch(match, low, high):
                tick()
                ranked.append(match)
                sql = "SELECT chunk_id, rank, rowid FROM t WHERE t MATCH ? AND rowid >= ? AND rowid < ? ORDER BY rank"
                return db.execute(sql + " LIMIT ?", (match, low or 0, high or top + 1, limit)).fetchall()

            rows, complete = fts_parts.rank_in_parts(terms, limit, top, part_rows, count=count, edge=edge, fetch=fetch)
            return rows, complete, calls

        rows, complete, calls = run(10**9)
        assert complete
        # Compare scores place by place: rows with equal scores may trade places through float noise.
        assert [round(row[1], 7) for row in rows] == [round(row[1], 7) for row in whole[:limit]]
        true_score = {row[0]: row[1] for row in whole}
        assert all(abs(row[1] - true_score[row[0]]) < 1e-7 for row in rows)
        assert len({row[0] for row in rows}) == len(rows)
        early += any(" AND " in match for match in ranked[-1:])
        for stop_after in range(calls):
            partial, complete, _ = run(stop_after)
            assert not complete
            assert bool(partial) or not ranked
            assert all(row[1] >= true_score[row[0]] - 1e-7 for row in partial)
    assert early > 10


def test_ceiling_is_never_below_a_real_score():
    from brainlayer import fts_parts

    rng = random.Random(7)
    for _ in range(40):
        db, words = _random_index(rng)
        terms = [f'"{word}"' for word in rng.choices(words, k=3)]
        sizes = {t: db.execute("SELECT count(*) FROM t WHERE t MATCH ?", (t,)).fetchone()[0] for t in terms}
        top = db.execute("SELECT max(id) FROM t_docsize").fetchone()[0]
        best = db.execute("SELECT -min(rank) FROM (SELECT rank FROM t WHERE t MATCH ?)", (" OR ".join(terms),))
        assert (best.fetchone()[0] or 0) < fts_parts._score_ceiling(terms, sizes, top)


def test_escaped_words_are_what_the_split_relies_on():
    """The split only applies when joining the escaped words rebuilds the shipped query."""
    words = 'one "two" three-four five'.split()
    assert _escape_fts5_query(" ".join(words)) == " OR ".join(map(_escape_fts5_query, words))
