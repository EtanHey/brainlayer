"""A text search that runs out of time keeps what it ranked, and a finished one is unchanged."""

import json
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


def _search(store, query, n_results=5, **kwargs):
    with search_profile.collect() as stages:
        ids = store.hybrid_search(
            query_embedding=None,
            query_text=query,
            n_results=n_results,
            brainbar_helper_fast_profile=True,
            warm_rrf=True,
            **kwargs,
        )["ids"][0]
    return ids, stages


def _ranks_rows(sql):
    return "ORDER BY f.rank" in sql or "ORDER BY +rank" in sql


def _clock_by_ranked_rows(store, monkeypatch, rows_per_budget):
    """A clock that only moves when FTS5 ranks: the 600 ms budget pays for ``rows_per_budget`` rows.

    SQLite itself does the interrupting, through the library's own progress handler.
    """
    reader = store._get_read_conn()
    side = store.conn.cursor()
    clock = SimpleNamespace(now=0.0, ranked=[], cost=0.6 / rows_per_budget)
    monkeypatch.setattr(search_repo, "time", SimpleNamespace(monotonic=lambda: clock.now, time=search_repo.time.time))

    def charge(_cursor, sql, bindings):
        if _ranks_rows(sql):
            low = bindings[1] if "rowid >= ?" in sql else 0
            matches = side.execute(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid >= ?", (bindings[0], low)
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
    from brainlayer import fts_parts

    def one_statement(terms, limit, _part_rows, index, **_kwargs):
        return index.stream(" OR ".join(terms), limit), True

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fts_parts, "rank_in_parts", one_statement)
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
    assert clock.ranked[:2] == [PART_ROWS, 3 * (PART_ROWS - 1) + 1]  # The first step costs one part.
    assert ("ftsInterrupted" in stages) is (budget == 10)


def test_stopped_clock_keeps_the_rare_notes_when_ranking_them_in_full_is_too_dear(store, monkeypatch):
    """Scoring the rare notes on every word has to read the common words, which can take all the time."""
    note = _note(store, f"kestrel {COMMON}")
    _add_common_notes(store, COMMON, 40)
    _add_common_notes(store, "other", 60, name="other")  # So that the common words still count for something.
    clock = _clock_by_ranked_rows(store, monkeypatch, 10)
    charged = store._read_cursor

    def read_cursor():
        cursor = charged()

        def execute(sql, *bindings):
            if _ranks_rows(sql) and " AND " in bindings[0][0]:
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
    rows, complete = lists[0]  # The second is the lookup of an exact opening.
    assert complete and [row[0] for row in rows] == expected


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
            with store.conn:
                store.conn.cursor().execute("UPDATE chunks SET content = 'red', summary = 'red' WHERE id = ?", (note,))
                _add_common_notes(store, "red blue green pink", 1, name="later")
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
    assert "later-0" not in ids  # The opening lookup must still see the original snapshot.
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
            if _ranks_rows(sql):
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


def test_a_finished_list_is_one_ranking_and_every_stop_keeps_true_matches(monkeypatch):
    """The same notes in the same order as one FTS5 statement, whatever the filters drop."""
    from brainlayer import fts_parts

    monkeypatch.setattr(fts_parts, "_DEPTHS", (40, 90))
    overlaps = []
    shared = fts_parts._Ranking.keep_shared_rows

    def record_overlap(ranking):
        overlaps.append(ranking.by_size[0])
        return shared(ranking)

    monkeypatch.setattr(fts_parts._Ranking, "keep_shared_rows", record_overlap)
    rng = random.Random(20261225)
    seen = dict.fromkeys(["fewer rows scored", "exact scores", "looked up", "walked", "streamed"], 0)
    for trial in range(400):
        db, words = _random_index(rng)
        terms = [f'"{word}"' for word in rng.choices([*words, "absent", "w8 w7", "w8-w8"], k=rng.randint(1, 9))]
        limit, part_rows = rng.randint(1, 30), rng.randint(1, 60)
        dropped = {rowid for rowid in range(1, 250) if rng.random() < rng.choice([0, 0, 0.2, 0.9])}
        can_look_up = rng.random() < 0.7
        _check_ranking(fts_parts, db, terms, limit, part_rows, dropped, can_look_up, seen, check_stops=trial < 100)
    assert overlaps
    print(seen)
    assert seen["fewer rows scored"] > 30 and seen["exact scores"] > 50 and seen["walked"] > 10
    assert seen["streamed"] > 2


def _check_ranking(fts_parts, db, terms, limit, part_rows, dropped, can_look_up, seen, *, check_stops):
    whole = " OR ".join(terms)
    everything = db.execute("SELECT rank, chunk_id, rowid FROM t WHERE t MATCH ? ORDER BY +rank, rowid", (whole,))
    everything = everything.fetchall()
    true_score = {chunk_id: rank for rank, chunk_id, _ in everything}
    expected = [chunk_id for _, chunk_id, rowid in everything if rowid not in dropped][:limit]
    scored, counted, used = [], [], []
    if can_look_up and hasattr(db, "register_fts5_function"):
        db.register_fts5_function("hits", fts_parts.read_hits)

    def run(stop_after):
        calls = 0
        for log in (scored, counted, used):
            log.clear()

        def execute(sql, *bindings):
            nonlocal calls
            calls += 1
            if calls > stop_after:
                raise fts_parts.ClockStopped
            return db.execute(sql, bindings).fetchall()

        def first(match, cap):
            rowids = [
                row[0] for row in execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY rowid LIMIT ?", match, cap)
            ]
            counted.extend((match, rowid) for rowid in rowids)
            return len(rowids), max(rowids, default=None)

        def count(match, above, to):
            sql = "SELECT rowid FROM t WHERE t MATCH ? AND rowid > ? AND rowid <= ?"
            rowids = [row[0] for row in execute(sql, match, above, 10**9 if to is None else to)]
            counted.extend((match, rowid) for rowid in rowids)
            return len(rowids)

        def edge(match, n):
            rows = execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY rowid DESC LIMIT 1 OFFSET ?", match, n - 1)
            return rows[0][0] if rows else None

        def rank(match, low, n):
            sql = "SELECT rank, rowid FROM t WHERE t MATCH ? AND rowid >= ? ORDER BY +rank, rowid"
            rows = execute(sql, match, low or 0)
            scored.append((match, low, len(rows)))
            return rows[:n]

        def notes(rowids, late):
            assert len(set(rowids)) == len(rowids)
            sql = "SELECT rowid, chunk_id, body FROM t WHERE rowid IN (SELECT value FROM json_each(?))"
            rows = db.execute(sql, (json.dumps(rowids),)).fetchall() if late else execute(sql, json.dumps(rowids))
            return {rowid: (chunk_id, None, body) for rowid, chunk_id, body in rows if rowid not in dropped}

        def hits(match, rowids):
            if not can_look_up:
                return None
            used.append("looked up")
            sql = "SELECT rowid, hits(t) FROM t WHERE t MATCH ? AND rowid IN (SELECT value FROM json_each(?))"
            rows = execute(sql, match, json.dumps(rowids))
            return [fts_parts.Hits(rowid, *json.loads(found)) for rowid, found in rows]

        def rescore(match, rowids):
            used.append("walked")
            return {rowid: score for score, rowid in rank(match, None, None) if rowid in set(rowids)}

        def stream(match, n):
            used.append("streamed")
            rows = execute("SELECT rank, chunk_id, rowid FROM t WHERE t MATCH ? ORDER BY +rank, rowid", match)
            return [(chunk_id, score, "") for score, chunk_id, rowid in rows if rowid not in dropped][:n]

        def rows():
            return execute("SELECT count(*) FROM t_docsize")[0][0]

        index = fts_parts.Index(rows, first, count, edge, rank, notes, hits, rescore, stream)
        ranked, complete = fts_parts.rank_in_parts(terms, limit, part_rows, index)
        return ranked, complete, calls

    ranked, complete, calls = run(10**9)
    assert complete
    assert [row[0] for row in ranked] == expected
    assert len(set(counted)) == len(counted)  # No match of a word is counted twice.
    seen["fewer rows scored"] += sum(n for _, _, n in scored) < len(everything) and "streamed" not in used
    seen["exact scores"] += "looked up" in used or "walked" in used
    for way in set(used):
        seen[way] += 1
    for stop_after in range(calls if check_stops else 0):
        partial, complete, _ = run(stop_after)
        assert not complete
        assert len({row[0] for row in partial}) == len(partial) <= limit
        assert all(row[1] >= true_score[row[0]] - 1e-7 for row in partial)


def test_a_word_that_could_still_win_is_ranked_before_the_list_is_accepted():
    """The rare word fills the list, but notes full of the other word, asked for twice, score higher."""
    from brainlayer import fts_parts

    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, chunk_id UNINDEXED)")
    bodies = ["rare" + " pad" * 30] * 5 + ["mid mid mid mid"] * 40 + ["pad pad pad pad"] * 105
    db.executemany("INSERT INTO t VALUES (?, ?)", [(body, f"c{i}") for i, body in enumerate(bodies)])
    seen = dict.fromkeys(["fewer rows scored", "exact scores", "looked up", "walked", "streamed"], 0)

    _check_ranking(fts_parts, db, ['"mid"', '"rare"', '"mid"'], 4, 5, set(), False, seen, check_stops=True)


def test_many_notes_with_one_score_need_no_deep_statement(monkeypatch):
    """Hundreds of notes that say just "done" score alike. Only one of them holds the common word too."""
    from brainlayer import fts_parts

    monkeypatch.setattr(fts_parts, "_DEPTHS", (20, 40))
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, chunk_id UNINDEXED)")
    bodies = ["done pad"] * 100 + ["done plan"] + ["plan pad"] * 200
    db.executemany("INSERT INTO t VALUES (?, ?)", [(body, f"c{i}") for i, body in enumerate(bodies)])
    seen = dict.fromkeys(["fewer rows scored", "exact scores", "looked up", "walked", "streamed"], 0)

    _check_ranking(fts_parts, db, ['"done"', '"plan"'], 5, 50, set(), False, seen, check_stops=True)

    assert seen["streamed"] == 0


def _question_of_common_words(store):
    """100 notes. Three words are on most of them, one on ten, and only two are left out of each question."""
    _add_common_notes(store, COMMON, 55)
    _add_common_notes(store, f"{COMMON} cobalt", 10, name="cobalt")
    _add_common_notes(store, "other", 35, name="other")
    return f"{COMMON} cobalt"


def test_a_question_scores_only_the_notes_that_can_reach_the_list(store, monkeypatch):
    """Scoring is what costs time. A word on most notes weighs next to nothing, so its notes need no score."""
    monkeypatch.setattr(search_repo, "_MMR_CANDIDATE_LIMIT", 3)
    query = _question_of_common_words(store)
    clock = _clock_by_ranked_rows(store, monkeypatch, 10_000)

    ids, stages = _search(store, query.replace("cobalt", "cobalt filler3"), n_results=2)

    assert "ftsInterrupted" not in stages and "cobalt-3" in ids
    assert sum(clock.ranked) < 40  # One FTS5 statement scores 65.


def test_notes_with_only_common_words_fill_a_list_that_would_be_short(store):
    query = _question_of_common_words(store)
    expected = _whole_ranking(store, query, n_results=30)

    ids, _stages = _search(store, query, n_results=30)

    assert ids == expected and len(ids) == 30


def test_filters_that_drop_nearly_every_note_still_find_the_rest(store, monkeypatch):
    from brainlayer import fts_parts

    monkeypatch.setattr(fts_parts, "_DEPTHS", (5, 20))
    query = _question_of_common_words(store)
    _add_common_notes(store, "cobalt " * 9, 60, name="noise")
    wanted = [_note(store, f"cobalt plan aviary {'x ' * i}", project="aviary") for i in range(3)]
    expected = _whole_ranking(store, query, project_filter="aviary")

    ids, _stages = _search(store, query, project_filter="aviary")

    assert ids == expected and set(ids) == set(wanted)


@pytest.mark.parametrize("answer", ["none", "other sizes", "a row missing"])
def test_scores_come_from_fts5_when_a_lookup_cannot_be_trusted(store, monkeypatch, answer):
    from brainlayer import fts_parts

    monkeypatch.setattr(fts_parts, "_bm25_rounding", lambda terms: (terms, 0))
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    db.executemany(
        "INSERT INTO t VALUES (?)", [("plan " * (i % 7 + 1) + "kestrel",) for i in range(9)] + [("plan",)] * 9
    )
    walked = []

    def hits(_match, rowids):
        found = [fts_parts.Hits(rowid, 18 + (answer == "other sizes"), 60, 4, [1, 1]) for rowid in rowids]
        return {"none": None, "other sizes": found, "a row missing": found[1:]}[answer]

    def rescore(match, rowids):
        walked.append(rowids)
        return dict(db.execute("SELECT rowid, rank FROM t WHERE t MATCH ? ORDER BY rowid", (match,)))

    ranking = fts_parts._Ranking(['"plan"', '"kestrel"'], 5, 20, SimpleNamespace(hits=hits, rescore=rescore), True)
    ranking.index_rows, ranking.margin, ranking.sizes = 18, 2.2e-6, {'"plan"': 18, '"kestrel"': 9}
    ranks = dict(db.execute("SELECT rowid, rank FROM t WHERE t MATCH 'kestrel'"))

    ranking.exact_ranks(ranks)
    assert walked == [list(ranks)]


HALF = 1_250_000


@pytest.fixture(scope="module")
def word_on_almost_half():
    """2,500,001 tiny rows: "mid" is on one row less than half, so its weight is above zero and below 1e-6.

    No text is kept, so this takes about two seconds.
    """
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body, content='')")
    db.execute(
        """
        WITH RECURSIVE c(i) AS (VALUES (1) UNION ALL SELECT i + 1 FROM c WHERE i < 2 * :half + 1)
        INSERT INTO t(rowid, body) SELECT i, CASE
            WHEN i = 1 THEN 'gate mid mid' WHEN i = 2 THEN 'gate mid low' WHEN i <= :half THEN 'mid low pad'
            WHEN i <= :half + 49 THEN 'gate gate gate' ELSE 'low pad pad' END FROM c
        """,
        {"half": HALF},
    )
    return db


def _weight_in_sqlite(db, word):
    """What FTS5 multiplies this word with: the score of a row that holds it once, without the length part."""
    from brainlayer import fts_parts

    if not hasattr(db, "register_fts5_function"):
        pytest.skip("APSW lacks FTS5 auxiliary functions")
    db.register_fts5_function("hits", fts_parts.read_hits)
    rank, found = db.execute("SELECT rank, hits(t) FROM t WHERE t MATCH ? LIMIT 1", (word,)).fetchone()
    hits = fts_parts.Hits(0, *json.loads(found))
    return rank / fts_parts._bm25([1.0], hits, 1, 0)


@pytest.mark.parametrize(("rows", "held"), [(10, 4), (10, 5), (10, 6), (11, 5), (11, 6), (11, 11), (11, 1)])
def test_a_word_weighs_what_it_weighs_in_sqlite(rows, held):
    from brainlayer import fts_parts

    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    db.executemany("INSERT INTO t VALUES (?)", [("word",)] * held + [("other",)] * (rows - held))
    assert fts_parts._idf(held, rows) == pytest.approx(_weight_in_sqlite(db, "word"), rel=1e-9)


def test_a_word_on_almost_half_of_two_million_rows_weighs_what_it_weighs_in_sqlite(word_on_almost_half):
    """FTS5 raises only weights of zero and less to 1e-6. This one is 8e-7 and stays so."""
    from brainlayer import fts_parts

    weight = _weight_in_sqlite(word_on_almost_half, "mid")
    assert 0 < weight < 1e-6
    assert fts_parts._idf(HALF, 2 * HALF + 1) == pytest.approx(weight, rel=1e-9)
    assert fts_parts._idf(HALF + 1, 2 * HALF + 1) == 1e-6


def test_the_last_place_goes_to_the_right_note_with_a_word_on_almost_half(word_on_almost_half, monkeypatch):
    """Rows 1 and 2 are 1e-7 apart, for the 50th place. With 1e-6 for "mid" the wrong one gets it."""
    from brainlayer import fts_parts

    # Scores are summed here on every platform, also where FTS5 rounds in another way than Python can.
    # The last bit does not matter: the two rows are a hundred million times further apart.
    monkeypatch.setattr(fts_parts, "_bm25_rounding", lambda terms: (terms, 0))
    db, looked_up = word_on_almost_half, []
    if not hasattr(db, "register_fts5_function"):
        pytest.skip("APSW lacks FTS5 auxiliary functions")
    db.register_fts5_function("hits", fts_parts.read_hits)

    def ask(sql, *bindings):
        return db.execute(sql, bindings).fetchall()

    def rank(match, low, n):
        sql = "SELECT rank, rowid FROM t WHERE t MATCH ? AND rowid >= ? ORDER BY +rank, rowid LIMIT ?"
        return ask(sql, match, low or 0, n)

    def first(match, cap):
        sql = "SELECT count(*), max(rowid) FROM (SELECT rowid FROM t WHERE t MATCH ? ORDER BY rowid LIMIT ?)"
        return ask(sql, match, cap)[0]

    def count(match, above, to):
        sql = "SELECT count(*) FROM t WHERE t MATCH ? AND rowid > ? AND rowid <= ?"
        return ask(sql, match, above, to or 10**9)[0][0]

    def hits(match, rowids):
        looked_up.extend(rowids)
        sql = "SELECT rowid, hits(t) FROM t WHERE t MATCH ? AND rowid IN (SELECT value FROM json_each(?))"
        rows = ask(sql, match, json.dumps(rowids))
        return [fts_parts.Hits(rowid, *json.loads(found)) for rowid, found in rows]

    index = SimpleNamespace(
        rows=lambda: 2 * HALF + 1,
        first=first,
        count=count,
        rank=rank,
        notes=lambda rowids, late: {rowid: (rowid, None) for rowid in rowids},
        hits=hits,
    )
    terms = ["gate", "mid", "mid", "mid", "low"]
    ranked, complete = fts_parts.rank_in_parts(terms, 50, 20_000, index)

    assert complete and {1, 2} <= set(looked_up)
    assert [row[0] for row in ranked] == [rowid for _, rowid in rank(" OR ".join(terms), 0, 50)]


def test_ceiling_is_never_below_a_real_score():
    from brainlayer import fts_parts

    rng = random.Random(7)
    for _ in range(40):
        db, words = _random_index(rng)
        terms = [f'"{word}"' for word in rng.choices(words, k=3)]
        sizes = {t: db.execute("SELECT count(*) FROM t WHERE t MATCH ?", (t,)).fetchone()[0] for t in terms}
        top = db.execute("SELECT count(*) FROM t_docsize").fetchone()[0]
        best = db.execute("SELECT -min(rank) FROM (SELECT rank FROM t WHERE t MATCH ?)", (" OR ".join(terms),))
        assert (best.fetchone()[0] or 0) < fts_parts._score_ceiling(terms, sizes, top)


def test_escaped_words_are_what_the_split_relies_on():
    """The split only applies when joining the escaped words rebuilds the shipped query."""
    words = 'one "two" three-four five'.split()
    assert _escape_fts5_query(" ".join(words)) == " OR ".join(map(_escape_fts5_query, words))


def test_stopped_common_question_keeps_old_notes_with_the_rarest_and_another_word(store, monkeypatch):
    _add_common_notes(store, "version release tests", 5, "best")
    _add_common_notes(store, "version", 48, "version")
    _add_common_notes(store, "release", 65, "release")
    _add_common_notes(store, "tests", 75, "tests")
    query = "which tests release version"
    expected = _whole_ranking(store, query)
    assert set(expected) == {f"best-{i}" for i in range(5)}
    clock = _clock_by_ranked_rows(store, monkeypatch, 10)

    ids, stages = _search(store, query)

    assert stages["ftsInterrupted"] == 1
    assert ids == expected
    assert clock.ranked[0] == 5


def test_stop_on_second_note_read_keeps_filtered_first_batch():
    from brainlayer import fts_parts

    calls = []

    def notes(ids, late):
        calls.append(ids)
        if len(calls) == 2:
            raise fts_parts.ClockStopped
        return {i: (str(i), None) for i in ids if i % 2}

    index = fts_parts.Index(
        None, lambda *_: (9, 9), None, None, lambda *_: [(i - 10.0, i) for i in range(1, 10)], notes, None, None, None
    )
    rows, complete = fts_parts.rank_in_parts(["word"], 3, 6, index, splits=False)
    assert not complete and len(calls) == 2
    assert [row[0] for row in rows] == ["1", "3"]


@pytest.mark.parametrize("prior", [[(-1, 6), (-1, 7), (-1, 8)], [(-20, 6), (-19, 7)]])
def test_second_read_does_not_replace_a_longer_or_better_list(prior):
    from brainlayer import fts_parts

    def notes(ids, late):
        if 5 in ids:
            raise fts_parts.ClockStopped
        return {i: (str(i), None) for i in ids if i % 2}

    index = fts_parts.Index(None, None, None, None, None, notes, None, None, None)
    ranking = fts_parts._Ranking(["word"], 3, 6, index, True)
    ranking.ranks = {i: i - 10.0 for i in range(1, 10)}
    earlier = [(str(i), rank, i) for rank, i in prior]
    ranking.best = earlier.copy()
    with pytest.raises(fts_parts.ClockStopped):
        ranking.keep_best()
    assert ranking.best == earlier


def test_overlap_can_settle_the_list_without_another_ranking(store, monkeypatch):
    monkeypatch.setattr(search_repo, "_MMR_CANDIDATE_LIMIT", 3)
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_PART_ROWS", 5)
    _add_common_notes(store, "release version " * 10, 4, "best")
    _add_common_notes(store, "version", 40, "version")
    _add_common_notes(store, "release", 84, "release")
    _add_common_notes(store, "unrelated padding " * 20, 200, "other")
    query = "which tests release version"
    expected = _whole_ranking(store, query, n_results=1)
    clock = _clock_by_ranked_rows(store, monkeypatch, 1000)
    ids, stages = _search(store, query, n_results=1)
    assert ids == expected and "ftsInterrupted" not in stages
    assert clock.ranked[0] == 4 and max(clock.ranked) == 4
