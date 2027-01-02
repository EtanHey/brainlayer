"""A search inside a tag starts from the notes that hold both, and still gives the whole ranking's answer."""

import itertools
import json
import random

import apsw
import pytest

from brainlayer import fts_tagged, search_profile, search_repo
from brainlayer.vector_store import VectorStore

NOTES = 600


@pytest.fixture
def store(tmp_path):
    db = VectorStore(tmp_path / "tagged.db")
    try:
        yield db
    finally:
        db.close()


def _add(store, rows):
    """Straight into the table: (id, content, tags as JSON text, and any other columns)."""
    for row in rows:
        row = {"metadata": "{}", "source_file": "manual", "content_type": "note", "source": "manual", **row}
        store.conn.cursor().execute(
            f"INSERT INTO chunks ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values())
        )


def _search(store, query, tag, *, helper=True, n_results=5, **kwargs):
    search_repo.clear_hybrid_search_cache()
    with search_profile.collect() as stages:
        ids = store.hybrid_search(
            None,
            query,
            tag_filter=tag,
            n_results=n_results,
            brainbar_helper_fast_profile=helper,
            warm_rrf=True,
            **kwargs,
        )["ids"][0]
    return ids, stages


def _whole_ranking(store, query, tag, **kwargs):
    """The answer without the tagged path: every note with a word is ranked, then filtered by tag."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fts_tagged, "tag_match", lambda tag: None)
        patch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
        return _search(store, query, tag, **kwargs)[0]


def _crowd(store):
    """A word on every note, and a tag on three of them."""
    _add(
        store,
        [
            {
                "id": f"note-{i:04d}",
                "content": f"timeout entry{i} " + "padding " * (i % 40),
                "tags": json.dumps(["rare"] if i in (100, 300, 500) else ["office"]),
            }
            for i in range(NOTES)
        ],
    )


def _page_visits(store, search):
    reader = store._get_read_conn()

    def visits():
        return sum(reader.status(op)[0] for op in (apsw.SQLITE_DBSTATUS_CACHE_HIT, apsw.SQLITE_DBSTATUS_CACHE_MISS))

    before = visits()
    result = search()
    return result, visits() - before


def test_a_rare_tag_with_a_common_word_reads_few_pages(store):
    """Counts work, not time. Ranking every note with the word first took 794 page visits here; this takes 118."""
    _crowd(store)
    _search(store, "warm", "rare")

    (ids, stages), visits = _page_visits(store, lambda: _search(store, "timeout", "rare"))

    assert set(ids) == {"note-0100", "note-0300", "note-0500"}
    assert "ftsInterrupted" not in stages
    assert visits < NOTES / 2


def test_a_tag_nobody_uses_reads_no_note(store):
    """763 page visits when every note with the word was ranked first, 53 now."""
    _crowd(store)
    _search(store, "warm", "rare")

    (ids, stages), visits = _page_visits(store, lambda: _search(store, "timeout", "absent"))

    assert ids == [] and "ftsInterrupted" not in stages
    assert visits < NOTES / 4


def test_a_common_word_in_a_short_date_range_is_not_walked_outside_it(store):
    """Counts work, not time: the same ten notes cost about the same however many older notes hold the word."""

    def steps(query):
        count = 0

        def tick():
            nonlocal count
            count += 1
            return False

        reader = store._get_read_conn()
        reader.set_progress_handler(tick, 1, id="test-steps")
        try:
            ids, stages = _search(store, query, None, n_results=20, date_from="2026-12-20", date_to="2026-12-21")
        finally:
            reader.set_progress_handler(None, id="test-steps")
        assert "ftsInterrupted" not in stages
        return ids, count

    inside = range(300, 310)
    rows = [
        {
            "id": f"note-{i:04d}",
            "content": "timeout inside" if i in inside else "timeout before",
            "created_at": "2026-12-20T10:00:00Z" if i in inside else "2026-01-05T10:00:00Z",
            "tags": "[]",
        }
        for i in range(NOTES)
    ]
    _add(store, rows)
    steps("warm")

    ids, common = steps("timeout")
    same, rare = steps("inside")

    assert sorted(ids) == sorted(same) == [f"note-{i:04d}" for i in inside]
    assert common - rare < NOTES


def test_listed_notes_get_the_scores_of_the_whole_index(store, monkeypatch):
    """Rank and row of every listed note, exactly, against one plain ranking of all matches; and the same order."""
    rng = random.Random(11)
    words = [f"w{i}" for i in range(12)]
    days = [f"2026-12-{day:02d}" for day in range(1, 21)]
    rows = [
        {
            "id": f"note-{i:04d}",
            "content": " ".join(rng.choices(words, [1 / (n + 1) for n in range(12)], k=rng.choice([1, 1, 4, 40]))),
            "tags": json.dumps(rng.sample(["rare", "desk"], rng.randint(0, 2))),
            "created_at": f"{days[i * 20 // NOTES]}T10:00:00Z",
        }
        for i in range(NOTES)
    ]
    _add(store, [{"id": "alone", "content": "w0", "tags": "[]", "created_at": "2026-11-30T10:00:00Z"}, *rows])
    # Edited notes move to the end of the text index, so a day's rows are no longer in one piece.
    for row in rng.sample(rows, 60):
        edited = (row["content"] + " w0", row["id"])
        store.conn.cursor().execute("UPDATE chunks SET content = ? WHERE id = ?", edited)
    for row in rng.sample(rows, 60):
        store.conn.cursor().execute("DELETE FROM chunks WHERE id = ?", (row["id"],))

    reader = store._get_read_conn()
    asked, scored = [], []

    def remember(_cursor, sql, bindings):
        if "+rowid IN" in sql:
            asked.append(bindings[0])
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(remember)
        return cursor

    original = fts_tagged.rank_tagged

    def rank_tagged(*args, scores, **kwargs):
        def kept(rowids):
            result = scores(rowids)
            scored.append((asked[-1], rowids, list(result)))  # The caller empties its list.
            return result

        return original(*args, scores=kept, **kwargs)

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    sizes, unordered, tied = set(), 0, 0
    for trial in range(80):
        first = rng.randrange(20)
        dates = {"date_from": days[first], "date_to": days[min(19, first + rng.choice([0, 0, 2, 9]))]}
        if trial == 0:  # The day of one note.
            dates = {"date_from": "2026-11-30", "date_to": "2026-11-30"}
        tag = rng.choice([None, None, "rare", "absent"])
        query = " ".join(rng.sample(words, rng.choice([1, 1, 2, 4])))
        with monkeypatch.context() as patch:
            patch.setattr(fts_tagged, "rank_tagged", rank_tagged)
            ids, stages = _search(store, query, tag, n_results=20, **dates)
        assert "ftsInterrupted" not in stages
        with monkeypatch.context() as patch:
            patch.setattr(search_repo, "_DATED_FTS_MAX_ROWS", -1)
            assert ids == _whole_ranking(store, query, tag, n_results=20, **dates), (query, tag, dates)
    for match, rowids, result in scored:
        every = reader.cursor().execute("SELECT rank, rowid FROM chunks_fts WHERE chunks_fts MATCH ?", (match,))
        listed = set(rowids)
        assert sorted(result) == sorted(pair for pair in every if pair[1] in listed), (match, rowids)
        sizes.add(min(len(rowids), 2))
        unordered += rowids != sorted(rowids)
        tied += len({rank for rank, _ in result}) < len(result)
    assert len(scored) > 60 and sizes == {1, 2} and unordered and tied


def _spellings(char):
    """Every way JSON may write this character."""
    pairs = char.encode("utf-16-be")
    escaped = "".join(f"\\u{pairs[i] * 256 + pairs[i + 1]:04x}" for i in range(0, len(pairs), 2))
    short = {'"': '\\"', "\\": "\\\\", "/": "\\/", "\n": "\\n", "\t": "\\t"}
    itself = [char] if char not in '"\\\n\t' else []
    return [*itself, escaped, escaped.upper().replace("U", "u"), *([short[char]] if char in short else [])]


def _spelled(rng, tags):
    """A JSON list as some writer may have left it."""
    return "[" + ", ".join('"' + "".join(rng.choice(_spellings(c)) for c in tag) + '"' for tag in tags) + "]"


TAGS = ["rare", "two words", "area/api", "C++", "Rare", "תגית", "ענף-צד", "naïve", 'say "x"', "x_1", "🔥", "a\\b", "7"]


@pytest.mark.parametrize("helper", [True, False], ids=["helper", "in-process"])
def test_random_searches_equal_the_whole_ranking(store, helper, monkeypatch):
    """Words, tags and filters at random, with archived, superseded and hidden notes among them."""
    rng = random.Random(7)
    words = ["timeout", "cache", "plan", "rare", "area", "words", "naïve", "תגית"] + [f"w{i}" for i in range(30)]
    _add(
        store,
        [
            {
                "id": f"note-{rng.getrandbits(48):012x}",
                "content": " ".join(rng.choices(words, k=rng.randint(3, 30))),
                "tags": rng.choice(
                    [json.dumps, lambda tags: json.dumps(tags, ensure_ascii=False), lambda tags: _spelled(rng, tags)]
                )(rng.sample(TAGS, rng.randint(0, 3))),
                "project": rng.choice([None, "desk", "aviary"]),
                "source": rng.choice(["manual", "claude_code"]),
                "importance": rng.choice([None, 2, 5, 9]),
                "archived_at": rng.choice([None] * 9 + ["2026-01-01T00:00:00Z"]),
                "superseded_by": rng.choice([None] * 9 + ["another"]),
                "source_class": rng.choice([None] * 9 + ["subagent-thinking"]),
                "content_class": rng.choice(["knowledge"] * 9 + ["operational"]),
            }
            for _ in range(400)
        ],
    )
    # An edit moves a note's row in the text index, so its order there is no longer the table's.
    for (chunk_id,) in store.conn.cursor().execute("SELECT id FROM chunks LIMIT 40").fetchall():
        store.conn.cursor().execute("UPDATE chunks SET tags = ? WHERE id = ?", (json.dumps(["rare", "7"]), chunk_id))
    found = 0
    for trial in range(150):
        monkeypatch.setattr(search_repo, "_EXACT_TAG_ROWS", 1 if trial % 2 else 1000)
        query = " ".join(rng.choices(words, k=rng.choice([1, 1, 2, 3, 5, 7])))
        kwargs = {"tag": rng.choice([*TAGS, "absent"]), "helper": helper}
        kwargs |= {"project_filter": "desk"} if rng.random() < 0.2 else {}
        kwargs |= {"source_filter": "manual"} if rng.random() < 0.2 else {}
        kwargs |= {"importance_min": 5} if rng.random() < 0.2 else {}
        kwargs |= {"include_archived": True} if rng.random() < 0.2 else {}
        kwargs |= {"content_type_filter": "note"} if rng.random() < 0.2 else {}
        kwargs |= {"include_hidden_source_classes": True} if rng.random() < 0.2 else {}
        ids, stages = _search(store, query, **kwargs)
        assert "ftsInterrupted" not in stages
        assert ids == _whole_ranking(store, query, **kwargs), (query, kwargs)
        found += bool(ids)
    assert found > 60


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("ascii_only", [True, False], ids=["escaped", "as-is"])
def test_every_tag_form_is_found_by_its_expression(tag, ascii_only):
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE f USING fts5(content, tags)")
    db.execute("INSERT INTO f VALUES ('x', ?)", (json.dumps(["other", tag], ensure_ascii=ascii_only),))
    match = fts_tagged.tag_match(tag)
    if tag == "🔥":
        assert match is None  # No word in the index: the caller ranks as before.
    else:
        assert db.execute("SELECT count(*) FROM f WHERE f MATCH ?", (match,)).fetchall() == [(1,)]


@pytest.mark.parametrize(
    "tag",
    [
        "abc",
        "תגית",
        "éß",
        "a/b",
        'q"x',
        "a\\b",
        "x ת",
        "ת x ג",
        "a\tb",
        "🔥תג",
        "ג🔥b",
        "1.6.37",
        "אבגדהוזחטיכ",
        "é\x7fz",
    ],
)
def test_every_spelling_of_a_tag_is_found(tag):
    """JSON lets a writer use an escape for any character. SQLite's own decoder says that each is the tag."""
    ways = [_spellings(char) for char in tag]
    if len(tag) < 6:
        texts = ["".join(way) for way in itertools.product(*ways)]
    else:  # Up to some character one way, from there on the other, and a few hundred at random.
        rng = random.Random(3)
        texts = ["".join(rng.choice(way) for way in ways) for _ in range(300)]
        for change, first in itertools.product(range(len(tag)), (0, 1)):
            texts.append("".join(way[first if place < change else 1 - first] for place, way in enumerate(ways)))
    db = apsw.Connection(":memory:")
    db.execute("CREATE VIRTUAL TABLE f USING fts5(content, tags)")
    db.executemany("INSERT INTO f VALUES ('x', ?)", [(f'["other", "{text}"]',) for text in texts])
    decoded = db.execute("SELECT count(*) FROM f, json_each(f.tags) WHERE value = ?", (tag,)).fetchone()[0]
    assert decoded == len(texts)

    found = db.execute("SELECT count(*) FROM f WHERE f MATCH ?", (fts_tagged.tag_match(tag),)).fetchone()[0]
    assert found == len(texts)


@pytest.mark.parametrize(
    ("tags", "tag"),
    [
        (r'["a\u0062c"]', "abc"),
        (r'["\u0061\u0062\u0063"]', "abc"),
        (r'["\u05EAגית"]', "תגית"),
        ("[true]", "1"),
        ("[1.50]", "1.5"),
        ("[1e2]", "100.0"),
        (r'[["a\u0062"]]', r'["a\u0062"]'),
    ],
)
def test_a_note_is_found_by_its_tag_however_the_store_spells_it(store, tags, tag):
    _add(
        store, [{"id": "spelled", "content": "timeout", "tags": tags}, {"id": "o", "content": "timeout", "tags": "[]"}]
    )
    assert store.conn.cursor().execute("SELECT tag FROM chunk_tags").fetchall() == [(tag,)]

    ids, stages = _search(store, "timeout", tag)

    assert ids == ["spelled"] and "ftsInterrupted" not in stages


@pytest.mark.parametrize("stop_at", ["matches", "scores", "notes", "later notes"])
def test_a_stopped_clock_is_reported_and_keeps_the_top_of_the_ranking(stop_at):
    rowids = list(range(1, 101))
    calls = []

    def step(name, value):
        calls.append(name)
        if name == stop_at or (stop_at == "later notes" and calls.count("notes") == 2):
            raise fts_tagged.ClockStopped
        return value

    rows, complete = fts_tagged.rank_tagged(
        5,
        1000,
        matches=lambda n: step("matches", rowids),
        scores=lambda ids: step("scores", [(float(-rowid), rowid) for rowid in ids]),
        notes=lambda ids: step("notes", {rowid: (rowid,) for rowid in ids if rowid % 10 == 0}),
    )

    assert not complete
    assert rows == ([(100,), (90,)] if stop_at == "later notes" else [])


def test_an_empty_answer_that_was_cut_says_so_and_is_not_kept(store, monkeypatch):
    _crowd(store)
    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 0)
    ids, stages = _search(store, "timeout", "rare")
    assert ids == [] and stages["ftsInterrupted"] == 1

    monkeypatch.setattr(search_repo, "_BRAINBAR_HELPER_FTS_BUDGET_MS", 60_000)
    with search_profile.collect() as stages:
        again = store.hybrid_search(
            None, "timeout", tag_filter="rare", n_results=5, brainbar_helper_fast_profile=True, warm_rrf=True
        )
    assert len(again["ids"][0]) == 3 and "c" not in stages


@pytest.mark.parametrize("limit", [5, 2], ids=["primary", "primary-and-opening"])
def test_a_note_edited_during_the_search_is_judged_on_one_state(store, monkeypatch, limit):
    """Without one snapshot the edit gives the note's row number to another note, or loses the note."""
    _crowd(store)
    reader = store._get_read_conn()
    done = []

    def edit_before_scoring(_cursor, sql, _bindings):
        if "SELECT rank, rowid" in sql and not done:
            with store.conn:
                done.append(store.conn.cursor().execute("DELETE FROM chunks WHERE id = 'note-0300'"))
                _add(store, [{"id": "later", "content": "timeout", "tags": '["rare"]'}])
        return True

    def read_cursor():
        cursor = reader.cursor()
        cursor.setexectrace(edit_before_scoring)
        return cursor

    monkeypatch.setattr(store, "_read_cursor", read_cursor)
    ids, _stages = _search(store, "timeout", "rare", n_results=limit)

    assert done and ids == ["note-0100", "note-0300", "note-0500"][:limit]
    assert reader.getautocommit()  # The snapshot is released.


def test_a_trigram_text_index_is_not_asked_for_tags():
    assert fts_tagged.index_supports_tags("CREATE VIRTUAL TABLE chunks_fts USING fts5(content, tags)")
    assert not fts_tagged.index_supports_tags("CREATE VIRTUAL TABLE c USING fts5(content, tags, tokenize='trigram')")
    assert not fts_tagged.index_supports_tags("CREATE VIRTUAL TABLE chunks_fts USING fts5(content)")
    assert not fts_tagged.index_supports_tags(None)


def test_tag_word_in_many_other_tags_scores_only_exact_candidates(store, monkeypatch):
    _add(store, [{"id": str(i), "content": "test", "tags": '["bug-report"]'} for i in range(NOTES)])
    _add(
        store,
        [
            {"id": "yes", "content": "test", "tags": '["bug"]'},
            {"id": "other", "content": "else", "tags": '["bug"]'},
            {"id": "excluded", "content": "test", "tags": '["bug"]', "content_class": "operational"},
            {"id": "broken", "content": "test", "tags": "bug"},
        ],
    )
    sizes = []
    original = fts_tagged.rank_tagged

    def traced(*args, scores, **kwargs):
        def count(rowids):
            sizes.append(len(rowids))
            return scores(rowids)

        return original(*args, scores=count, **kwargs)

    monkeypatch.setattr(fts_tagged, "rank_tagged", traced)
    ids, stages = _search(store, "test", "bug")
    assert ids == ["yes"] and "ftsInterrupted" not in stages
    assert sizes and max(sizes) <= 2


@pytest.mark.parametrize("missing", ["pointer", "table"])
def test_missing_pointer_uses_tag_words_instead_of_losing_a_match(store, missing):
    _crowd(store)
    sql = (
        "DROP TABLE chunk_fts_rowids"
        if missing == "table"
        else "DELETE FROM chunk_fts_rowids WHERE chunk_id='note-0100'"
    )
    store.conn.cursor().execute(sql)
    assert set(_search(store, "timeout", "rare")[0]) == {"note-0100", "note-0300", "note-0500"}
