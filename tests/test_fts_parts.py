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
            ).fetchall()[0][0]
            clock.ranked.append(matches)
            clock.now += matches * clock.cost
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(charge)
        handler = SimpleNamespace(
            set_progress_handler=lambda check, _interval: reader.set_progress_handler(check, 1),
            getautocommit=reader.getautocommit,
        )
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


@pytest.mark.parametrize("budget", [10, 25], ids=["first-step", "one-statement"])
def test_stopped_clock_keeps_the_rare_note_of_a_short_query(store, monkeypatch, budget):
    """Few enough matches for one statement, but the clock may still stop it."""
    note = _note(store, "kestrel")
    for word in COMMON.split():
        _add_common_notes(store, word, PART_ROWS - 1, name=word)
    clock = _clock_by_ranked_rows(store, monkeypatch, budget)

    ids, stages = _search(store, f"{COMMON} kestrel")

    assert ids[0] == note
    assert clock.ranked[:2] == [1, 3 * (PART_ROWS - 1) + 1]  # The first step costs one note.
    assert ("ftsInterrupted" in stages) is (budget == 10)


def test_stopped_clock_keeps_the_rare_notes_when_ranking_them_in_full_is_too_dear(store, monkeypatch):
    """Scoring the rare notes on every word has to read the common words, which can take all the time."""
    note = _note(store, f"kestrel {COMMON}")
    _add_common_notes(store, COMMON, 40)
    clock = _clock_by_ranked_rows(store, monkeypatch, 10)
    charged = store._read_cursor

    def read_cursor():
        cursor = charged()

        def execute(sql, *bindings):
            if "ORDER BY f.rank" in sql and " AND " in bindings[0][0]:
                clock.now += 1  # Longer than the whole budget.
            return cursor.execute(sql, *bindings)

        return SimpleNamespace(execute=execute, get_connection=cursor.get_connection)

    monkeypatch.setattr(store, "_read_cursor", read_cursor)

    ids, stages = _search(store, f"kestrel {COMMON}")

    assert ids == [note]
    assert stages["ftsInterrupted"] == 1


@pytest.mark.parametrize(
    ("query", "override"),
    [("plan review", None), ("plan", None), ("plan review", '("plan" OR "planning") AND "review"')],
    ids=["all-words", "one-word", "expanded"],
)
def test_stopped_clock_keeps_the_newest_rows_of_a_query_that_cannot_be_split(store, monkeypatch, query, override):
    _add_common_notes(store, "plan review", 200)
    _note(store, "review without the other word")
    _clock_by_ranked_rows(store, monkeypatch, 10)

    ids, stages = _search(store, query, fts_query_override=override)

    assert len(ids) == 5 and set(ids) <= {f"common-{i}" for i in range(200 - PART_ROWS, 200)}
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


def _add_common_notes(store, words, count, name="common"):
    """Straight into the table, because saving hundreds of notes one by one is slow."""
    store.conn.cursor().executemany(
        """
        INSERT INTO chunks (id, content, metadata, source_file, project, content_type, source, tags, importance)
        VALUES (?, ?, '{}', 'manual', 'desk', 'note', 'manual', '["office"]', 2)
        """,
        [(f"{name}-{i}", f"{words} filler{i} padding{i % 7}") for i in range(count)],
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
    # A tag on too many of the matching notes is ranked like any other filter.
    monkeypatch.setattr(search_repo, "_TAGGED_FTS_MAX_ROWS", 1, raising=False)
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


@pytest.mark.parametrize("filtered", [{}, {"tag_filter": "office"}], ids=["no-filter", "tag"])
def test_only_common_words_finish_when_one_statement_would(store, monkeypatch, filtered):
    """Nothing is rare enough to settle the list early, so parts would only cost the time to finish."""
    monkeypatch.setattr(search_repo, "_TAGGED_FTS_MAX_ROWS", 1, raising=False)
    words = "plan session review budget"
    _add_common_notes(store, "budget review session plan", 30)
    _note(store, "unrelated words")
    expected = _whole_ranking(store, words, **filtered)
    clock = _clock_by_ranked_rows(store, monkeypatch, 35)

    ids, stages = _search(store, words, **filtered)

    assert "ftsInterrupted" not in stages
    assert ids == expected and len(ids) == 5
    assert sum(clock.ranked) == 30


def test_a_word_on_most_notes_keeps_its_order(store, monkeypatch):
    """Such a word scores near 0.000002, where rounding the scores let a weaker, older note displace a better one."""
    from brainlayer import fts_parts

    monkeypatch.setattr(search_repo, "_MMR_CANDIDATE_LIMIT", 3)
    _add_common_notes(store, "plan " * 199 + "other", 1, name="weaker")
    _add_common_notes(store, "plan " * 200, 20)
    sql = """SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH '"plan"' ORDER BY rank LIMIT 15"""
    expected = [row[0] for row in store._get_read_conn().execute(sql)]
    lists, rank = [], fts_parts.rank_in_parts
    monkeypatch.setattr(fts_parts, "rank_in_parts", lambda *a, **k: lists.append(rank(*a, **k)) or lists[-1])

    _search(store, "plan")

    assert "weaker-0" not in expected
    assert [([row[0] for row in rows], complete) for rows, complete in lists] == [(expected, True)]


def _snapshot_store(store, monkeypatch):
    """One note says blue. A second connection changes it to red between the two words' counts.

    The green notes settle the list without it if both counts miss it.
    """
    monkeypatch.setattr(search_repo, "_MMR_CANDIDATE_LIMIT", 3)
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_PART_ROWS", 50)
    note = _note(store, "blue")
    _add_common_notes(store, "green", 16, name="green")
    _add_common_notes(store, "pink", 100, name="pink")
    return note, store._get_read_conn()


def _checkpoint_is_free(store):
    other = apsw.Connection(str(store.db_path))
    try:
        return other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()[0][0] == 0
    finally:
        other.close()


@pytest.mark.parametrize("caller_owns", [False, True], ids=["own-snapshot", "caller-snapshot"])
def test_a_commit_between_two_statements_does_not_hide_a_note(store, monkeypatch, caller_owns):
    note, reader = _snapshot_store(store, monkeypatch)
    committed = []

    def commit_before_blue_is_counted(_cursor, sql, bindings):
        if "count(*)" in sql and "MATCH" in sql and bindings[0] == '"blue"' and not committed:
            committed.append(1)
            store.conn.cursor().execute("UPDATE chunks SET content = 'red', summary = 'red' WHERE id = ?", (note,))
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(commit_before_blue_is_counted)
        return cursor

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    if caller_owns:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM chunks").fetchall()

    ids, _stages = _search(store, "red blue green pink")

    assert committed and ids[0] == note
    assert reader.in_transaction is caller_owns  # A caller's transaction is not ours to end.
    if caller_owns:
        reader.execute("ROLLBACK")
    assert _checkpoint_is_free(store)


@pytest.mark.parametrize("stopped", [False, True], ids=["finished", "stopped"])
def test_a_reader_that_cannot_report_its_transaction_runs_one_statement(store, monkeypatch, stopped):
    """Without that report no snapshot can be opened safely, and parts without one could hide a note."""
    note, reader = _snapshot_store(store, monkeypatch)
    committed, statements = [], []

    def commit_before_blue_is_read(_cursor, sql, bindings):
        if "chunks_fts" in sql or sql == "BEGIN":
            statements.append(sql)
            if bindings and '"blue"' in bindings[0] and not committed:
                committed.append(1)
                store.conn.cursor().execute("UPDATE chunks SET content = 'red', summary = 'red' WHERE id = ?", (note,))
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(commit_before_blue_is_read)
        handler = SimpleNamespace(set_progress_handler=lambda check, _interval: reader.set_progress_handler(check, 1))
        return SimpleNamespace(execute=cursor.execute, get_connection=lambda: handler)

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    if stopped:
        monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0.0)

    ids, stages = _search(store, "red blue green pink")

    assert ("ftsInterrupted" in stages) is stopped
    if stopped:  # An incomplete answer is not cached.
        assert ids == [] and "c" not in _search(store, "red blue green pink")[1]
    else:  # The ranking and the lookup of an exact opening.
        assert committed and ids[0] == note
        assert len(statements) == 2 and all("ORDER BY f.rank" in sql for sql in statements)
    assert not reader.in_transaction
    assert _checkpoint_is_free(store)


@pytest.mark.parametrize("failure", ["clock", "error"])
def test_the_snapshot_is_released_when_a_statement_does_not_finish(store, monkeypatch, failure):
    """An open transaction on a pooled reader would hold back every WAL checkpoint."""
    _note(store, "kestrel")
    _add_common_notes(store, COMMON, 40)
    reader, seen = store._get_read_conn(), []
    if failure == "clock":
        _clock_by_ranked_rows(store, monkeypatch, 10)
    ranked_cursor = store._read_cursor

    def read_cursor():
        cursor = ranked_cursor()
        execute = cursor.execute

        def watched(sql, *bindings):
            if "ORDER BY f.rank" in sql:
                seen.append(reader.in_transaction)
                if failure == "error":
                    raise apsw.CorruptError("damaged page")
            return execute(sql, *bindings)

        return SimpleNamespace(execute=watched, get_connection=cursor.get_connection)

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    if failure == "error":
        with pytest.raises(apsw.CorruptError):
            _search(store, f"kestrel {COMMON}")
    else:
        assert _search(store, f"kestrel {COMMON}")[1]["ftsInterrupted"] == 1

    assert seen[0] is True
    assert not reader.in_transaction
    _note(store, "written after the search")
    assert _checkpoint_is_free(store)


def _random_index(rng):
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, note, chunk_id UNINDEXED)")
    words = [f"w{i}" for i in range(9)]
    # Doubling weights give rare and common words. Even weights give words that score alike.
    weights = [2**i for i in range(9)] if rng.random() < 0.6 else [1] * 9
    longest = rng.choice([3, 30])
    for i in range(rng.randint(20, 220)):
        body, note = (" ".join(rng.choices(words, weights, k=rng.randint(1, n))) for n in (longest, 4))
        db.execute("INSERT INTO t VALUES (?, ?, ?)", (body, note, f"c{i}"))
    db.execute("DELETE FROM t WHERE rowid % 17 = 3")
    return db, words


def test_a_finished_list_is_one_ranking_and_every_stop_keeps_true_matches():
    """The same notes in the same order, except among notes whose scores are equal to within float noise."""
    from brainlayer import fts_parts

    rng = random.Random(20261224)
    seen = {"settled in parts": 0, "scored again": 0}
    for trial in range(400):
        db, words = _random_index(rng)
        terms = [f'"{word}"' for word in rng.choices([*words, "absent", "w8 w7", "w8-w8"], k=rng.randint(1, 9))]
        limit, part_rows = rng.randint(1, 30), rng.randint(1, 60)
        _check_ranking(fts_parts, db, terms, limit, part_rows, seen, check_stops=trial < 100)
    assert seen["settled in parts"] > 20 and seen["scored again"] > 2
    _check_ranking(fts_parts, _unseen_tie_index(), ['"a"', '"x"', '"b"'], 150, 20_000, seen, check_stops=False)


def _unseen_tie_index():
    """Row 152 ties with the 151 rows before it, up to float noise that a ranking without x does not show."""
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, note, chunk_id UNINDEXED)")
    notes = ["a b b b b"] * 151 + ["b a a a a"]
    rows = (("x", notes[i] if i < len(notes) else None, f"c{i}") for i in range(20_001))
    db.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)
    return db


def _check_ranking(fts_parts, db, terms, limit, part_rows, seen, *, check_stops):
    top = db.execute("SELECT max(id) FROM t_docsize").fetchone()[0]
    whole = " OR ".join(terms)
    true_score = dict(db.execute("SELECT chunk_id, rank FROM t WHERE t MATCH ?", (whole,)))
    expected = [
        row[0] for row in db.execute("SELECT rank FROM t WHERE t MATCH ? ORDER BY rank LIMIT ?", (whole, limit))
    ]
    ranked, counted = [], []

    def run(stop_after):
        calls = 0
        ranked.clear()
        counted.clear()

        def tick():
            nonlocal calls
            calls += 1
            if calls > stop_after:
                raise fts_parts.ClockStopped

        def count(match, above, cap):
            tick()
            sql = "SELECT rowid FROM t WHERE t MATCH ? AND rowid > ? ORDER BY rowid LIMIT ?"
            rowids = [row[0] for row in db.execute(sql, (match, above, -1 if cap is None else cap))]
            counted.extend((match, rowid) for rowid in rowids)
            return len(rowids), max(rowids, default=None)

        def edge(match, n):
            tick()
            sql = "SELECT rowid FROM t WHERE t MATCH ? ORDER BY rowid DESC LIMIT 1 OFFSET ?"
            row = db.execute(sql, (match, n - 1)).fetchone()
            return row[0] if row else None

        def fetch(match, low, high, n):
            tick()
            ranked.append((match, low))
            sql = "SELECT chunk_id, rank, body, rowid FROM t WHERE t MATCH ?"
            sql += " AND rowid >= ? AND rowid < ? ORDER BY rank LIMIT ?"
            return db.execute(sql, (match, low or 0, high or top + 1, n)).fetchall()

        rows, complete = fts_parts.rank_in_parts(terms, limit, top, part_rows, count=count, edge=edge, fetch=fetch)
        return rows, complete, calls

    rows, complete, calls = run(10**9)
    assert complete
    # Place by place, the note there scores what the one ranking's note there scores.
    assert len({row[0] for row in rows}) == len(rows) == len(expected)
    assert [true_score[row[0]] for row in rows] == pytest.approx(expected, rel=1e-12, abs=0)
    assert len(set(counted)) == len(counted)  # No match of a word is counted twice.
    if ranked[-1] != (whole, None):
        seen["settled in parts"] += 1
        seen["scored again"] += any(match == whole for match, _low in ranked)
    for stop_after in range(calls if check_stops else 0):
        partial, complete, _ = run(stop_after)
        assert not complete
        assert len({row[0] for row in partial}) == len(partial) <= limit
        assert all(row[1] >= true_score[row[0]] - 1e-7 for row in partial)


@pytest.mark.parametrize("padding, places", [(10, [0, 1]), (600_000, [])])
def test_ties_between_very_long_notes_are_not_told_apart(padding, places):
    """Reading 151 long notes with one score took seconds past the clock."""
    from brainlayer import fts_parts

    rows = [(word, -1.0, f"{word} " + "x" * padding, rowid) for rowid, word in enumerate(["blue", "green"])]

    assert fts_parts._unsure(rows, ["blue", "green"], {"blue": 900, "green": 900}, 20_000) == places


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
