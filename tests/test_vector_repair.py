"""Stored vectors from another model are found, repaired and restorable; everything else is left alone."""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from collections import namedtuple
from contextlib import closing
from pathlib import Path

import apsw
import numpy as np
import pytest
import sqlite_vec
from typer.testing import CliRunner

from brainlayer import vector_repair
from brainlayer.vector_repair import VectorRepairError, census, check, refuse_foreign_model, repair, undo
from brainlayer.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]

# The made-up sentences behind the reference direction.
_SUBJECTS = (
    "The database migration|A small bakery|The search index|My neighbour's dog|The deploy script|"
    "A quarterly invoice|The login page|A mountain trail|The unit test|A chicken recipe|The background worker|"
    "A train timetable|The config file|A guitar lesson|The error handler|A rental contract"
).split("|")
_PREDICATES = (
    "finished without errors this morning.|needs a second look before Friday.|"
    "was rewritten to be faster and simpler.|failed because a required value was missing."
).split("|")
REFERENCE_SENTENCES = [f"{subject} {predicate}" for subject in _SUBJECTS for predicate in _PREDICATES]


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _noise(seed) -> np.ndarray:
    """Orthogonal to the reference, like a vector of another model."""
    vector = np.random.default_rng(seed).normal(size=1024)
    reference = vector_repair.reference_direction()
    return _unit(vector - (vector * reference).sum() * reference)


def model_vector(text: str) -> np.ndarray:
    return _unit(0.7 * vector_repair.reference_direction() + 0.7 * _noise(list(text.encode())))


def sign_bits(vector: np.ndarray) -> bytes:
    return np.packbits(vector > 0, bitorder="little").tobytes()


def embed(texts: list[str]) -> list[np.ndarray]:
    return [model_vector(text) for text in texts]


def _add(store: VectorStore, chunk_id: str, vector: np.ndarray, *, source: str = "claude_code") -> None:
    text = f"note {chunk_id}"
    cursor = store.conn.cursor()
    cursor.execute(
        "INSERT INTO chunks (id, content, metadata, source_file, project, content_type, source, created_at) "
        "VALUES (?, ?, '{}', 'test.jsonl', 'test', 'note', ?, '2026-01-01T00:00:00+00:00')",
        (chunk_id, text, source),
    )
    store._upsert_chunk_vector(cursor, chunk_id, vector.tolist())


FOREIGN = [f"foreign-{i}" for i in range(6)]
GOOD = [f"good-{i}" for i in range(4)]


def make_store(path: Path) -> Path:
    store = VectorStore(path)
    try:
        for i, chunk_id in enumerate(FOREIGN):
            _add(store, chunk_id, _noise(i))
        for chunk_id in GOOD:
            _add(store, chunk_id, model_vector(f"note {chunk_id}"))
        _add(store, "probe", _noise(99), source="doctor")
        _add(store, "empty", _noise(98))
        store.conn.cursor().execute("UPDATE chunks SET content = '' WHERE id = 'empty'")
    finally:
        store.close()
    return path


@pytest.fixture
def db(tmp_path):
    return make_store(tmp_path / "store.db")


@pytest.fixture
def listed(db, tmp_path):
    path = tmp_path / "private" / "repair.db"
    census(db, path)
    return path


def connect(path) -> apsw.Connection:
    """Another process's connection, as far as SQLite is concerned."""
    conn = apsw.Connection(str(path))
    conn.setbusytimeout(5000)
    conn.enableloadextension(True)
    conn.loadextension(sqlite_vec.loadable_path())
    return conn


def execute(path, *statements) -> None:
    """Each statement is SQL, or a tuple of SQL and its values. One transaction."""
    with closing(connect(path)) as conn, conn:
        for statement in statements:
            sql, *values = (statement,) if isinstance(statement, str) else statement
            conn.execute(sql, values)


def snapshot(path) -> dict[str, tuple]:
    """Text, float vector and bits of every note; None = no row."""

    def one(conn, table, chunk_id):
        row = conn.execute(f"SELECT embedding FROM {table} WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return bytes(row[0]) if row else None

    with closing(connect(path)) as conn:
        return {
            chunk_id: (content, one(conn, "chunk_vectors", chunk_id), one(conn, "chunk_vectors_binary", chunk_id))
            for chunk_id, content in conn.execute("SELECT id, content FROM chunks").fetchall()
        }


def index_again(path, chunk_id: str, vector: np.ndarray) -> None:
    """What every other writer does: delete and insert both rows."""
    execute(
        path,
        ("DELETE FROM chunk_vectors WHERE chunk_id = ?", chunk_id),
        ("INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)", chunk_id, vector.tobytes()),
        *_set_bits(chunk_id, sign_bits(vector)),
    )


def _set_bits(chunk_id: str, bits: bytes) -> list[tuple]:
    return [
        ("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", chunk_id),
        ("INSERT INTO chunk_vectors_binary (chunk_id, embedding) VALUES (?, vec_bit(?))", chunk_id, bits),
    ]


def run(db, listed, **kwargs):
    # Half of these tiny stores is damaged, so every run needs the flag.
    return repair(db, listed, **{"apply": True, "embed": embed, "pause": 0, "allow_mass_change": True, **kwargs})


def put_back(db, listed, **kwargs):
    return undo(db, listed, **{"apply": True, "pause": 0, **kwargs})


def during_embedding(action):
    """An embedder that lets another writer in first, once: read, their write, our write."""
    calls = []

    def embedder(texts):
        if not calls:
            calls.append(1)
            action()
        return embed(texts)

    return embedder


def bad(db) -> int:
    return check(db)["bad"]


# ── Finding ─────────────────────────────────────────────────────────


def test_census_lists_only_foreign_notes_in_a_private_file_and_reads_the_store_only(db, tmp_path):
    before = snapshot(db)
    path = tmp_path / "new" / "repair.db"

    result = census(db, path)

    assert (result["vectors"], result["listed"], result["foreign_float"], result["not_listed"]) == (12, 6, 6, 2)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert {row[0] for row in sqlite3.connect(path).execute("SELECT chunk_id FROM listed")} == set(FOREIGN)
    assert snapshot(db) == before
    with pytest.raises(VectorRepairError, match="already exists"):
        census(db, path)


def test_the_old_backfill_does_not_see_foreign_vectors(db):
    """The gap this repair fills: a vector exists, so nothing is 'missing'."""
    from brainlayer.reembed_backfill import count_unvectored_chunks

    store = VectorStore(db, readonly=True)
    try:
        assert count_unvectored_chunks(store) == 0
    finally:
        store.close()
    assert bad(db) == 6


def _damage(db, kind: str) -> str:
    """Break one good note in one way and return its id."""
    chunk_id = GOOD[0]
    float_only = ("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", _noise(7).tobytes(), chunk_id)
    execute(
        db,
        *{
            "foreign_float": [float_only],  # what scripts/reembed_bge_m3.py did
            "wrong_binary": _set_bits(chunk_id, sign_bits(_noise(8))),
            "stale_binary": _set_bits(chunk_id, sign_bits(model_vector("another text of the same model"))),
            "missing_float": [("DELETE FROM chunk_vectors WHERE chunk_id = ?", chunk_id)],
            "missing_binary": [("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", chunk_id)],
        }[kind],
    )
    return chunk_id


@pytest.mark.parametrize("kind", ["foreign_float", "wrong_binary", "stale_binary", "missing_float", "missing_binary"])
def test_every_kind_of_damage_is_found_repaired_and_undone(db, tmp_path, kind):
    healthy = snapshot(db)
    chunk_id = _damage(db, kind)
    damaged = snapshot(db)
    path = tmp_path / "repair.db"

    assert census(db, path)["listed"] == 7
    assert bad(db) == 7
    assert run(db, path)["repaired"] == 7
    assert bad(db) == 0
    assert snapshot(db)[chunk_id] == healthy[chunk_id]
    assert put_back(db, path)["restored"] == 7
    assert snapshot(db) == damaged


@pytest.mark.parametrize("column", ["archived_at", "superseded_by", "aggregated_into", "source"])
@pytest.mark.parametrize("when", ["before the census", "before the run", "during the run"])
def test_inactive_notes_are_never_repaired(db, tmp_path, column, when):
    before, path = snapshot(db), tmp_path / "repair.db"

    def retire():
        execute(db, (f"UPDATE chunks SET {column} = 'doctor' WHERE id = ?", FOREIGN[0]))

    if when == "before the census":
        retire()
    census(db, path)
    if when == "before the run":
        retire()
    embedder = during_embedding(retire) if when == "during the run" else embed
    assert run(db, path, embed=embedder)["repaired"] == 5
    assert snapshot(db)[FOREIGN[0]] == before[FOREIGN[0]]
    assert bad(db) == 0


# ── Writing ─────────────────────────────────────────────────────────


def test_repair_is_a_dry_run_by_default(db, listed):
    before = snapshot(db)
    result = repair(db, listed, embed=lambda texts: pytest.fail("a dry run must not embed"))
    assert (result["would_repair"], result["repaired"]) == (6, 0)
    assert snapshot(db) == before


def test_repair_writes_both_vectors_and_touches_nothing_else(db, listed):
    before = snapshot(db)
    assert run(db, listed)["repaired"] == 6
    after = snapshot(db)

    for chunk_id in FOREIGN:
        vector = model_vector(f"note {chunk_id}")
        assert after[chunk_id] == (before[chunk_id][0], vector.tobytes(), sign_bits(vector))
    for chunk_id in [*GOOD, "probe", "empty"]:
        assert after[chunk_id] == before[chunk_id]
    assert bad(db) == 0


def test_run_and_undo_report_rows_per_table_and_bad_vectors_before_and_after(db, listed):
    keys = ("chunk_vectors_rows", "chunk_vectors_binary_rows", "bad_before", "bad_after")
    first = run(db, listed, limit=2)
    assert [first[key] for key in keys] == [2, 2, 6, 4]
    second = put_back(db, listed)
    assert [second[key] for key in keys] == [2, 2, 4, 6]


def test_a_note_whose_text_changed_since_the_census_is_skipped(db, listed):
    execute(db, ("UPDATE chunks SET content = 'edited' WHERE id = ?", FOREIGN[0]))
    before = snapshot(db)
    result = run(db, listed)
    assert (result["repaired"], result["changed"]) == (5, 1)
    assert snapshot(db)[FOREIGN[0]] == before[FOREIGN[0]]


def test_a_note_whose_vector_changed_since_the_census_is_skipped(db, listed):
    """Still foreign, but not what the census saw: it needs a new look."""
    index_again(db, FOREIGN[0], _noise(80))
    before = snapshot(db)
    result = run(db, listed)
    assert (result["repaired"], result["changed"]) == (5, 1)
    assert snapshot(db)[FOREIGN[0]] == before[FOREIGN[0]]


def test_a_note_that_changes_while_it_is_being_embedded_is_skipped(db, listed):
    before = snapshot(db)
    edit = ("UPDATE chunks SET content = 'edited meanwhile' WHERE id = ?", FOREIGN[2])
    result = run(db, listed, embed=during_embedding(lambda: execute(db, edit)))
    assert (result["repaired"], result["changed"]) == (5, 1)
    assert snapshot(db)[FOREIGN[2]][1:] == before[FOREIGN[2]][1:]


def test_long_text_is_cut_the_way_indexing_cuts_it(db, tmp_path):
    from brainlayer.embeddings import MAX_PASSAGE_CHARS

    execute(db, ("UPDATE chunks SET content = ? WHERE id = ?", "word " * MAX_PASSAGE_CHARS, FOREIGN[0]))
    path, seen = tmp_path / "repair.db", []
    census(db, path)

    def recording(texts):
        seen.extend(texts)
        return embed(texts)

    assert run(db, path, embed=recording)["repaired"] == 6
    assert max(len(text) for text in seen) == MAX_PASSAGE_CHARS


def test_limit_and_resume_cover_every_note_once(db, listed):
    assert run(db, listed, limit=2)["repaired"] == 2
    assert bad(db) == 4
    result = run(db, listed)
    assert (result["repaired"], result["already_good"]) == (4, 2)


def test_other_writers_get_in_between_batches(db, listed):
    """No write lock is held while a batch is being embedded."""

    def embed_while_another_writer_commits(texts):
        with closing(sqlite3.connect(db, timeout=0)) as other, other:
            other.execute("CREATE TABLE IF NOT EXISTS other_writer(x)")
        return embed(texts)

    assert run(db, listed, embed=embed_while_another_writer_commits, encode_batch=2)["repaired"] == 6


# ── Texts and models that do not work ───────────────────────────────


@pytest.mark.parametrize("failure", ["zero vector", "exception"])
def test_one_bad_text_is_skipped_and_counted(db, listed, failure):
    before = snapshot(db)

    def picky(texts):
        if failure == "exception" and f"note {FOREIGN[3]}" in texts:
            raise RuntimeError("cannot tokenize this")
        return [np.zeros(1024) if text == f"note {FOREIGN[3]}" else model_vector(text) for text in texts]

    result = run(db, listed, embed=picky)
    assert (result["repaired"], result["rejected"], result["bad_after"]) == (5, 1, 1)
    assert snapshot(db)[FOREIGN[3]] == before[FOREIGN[3]]


@pytest.mark.parametrize("model", ["foreign", "wrong length", "broken"])
def test_the_wrong_model_writes_nothing_and_stops(db, tmp_path, monkeypatch, model):
    monkeypatch.setattr(vector_repair, "MAX_REJECTED_IN_A_ROW", 4, raising=False)
    path, seen = tmp_path / "repair.db", []
    census(db, path)
    before = snapshot(db)

    def wrong(texts):
        seen.extend(texts)
        if model == "broken":
            raise RuntimeError("no such device")
        return [np.ones(3) if model == "wrong length" else _noise(i) for i, _ in enumerate(texts)]

    with pytest.raises(VectorRepairError, match="4 notes in a row"):
        run(db, path, embed=wrong)
    assert set(seen) == {f"note {chunk_id}" for chunk_id in FOREIGN[:4]}
    assert snapshot(db) == before


def test_a_run_that_would_rewrite_much_of_the_store_is_refused(db, listed):
    before = snapshot(db)
    with pytest.raises(VectorRepairError, match="50% of the store.*--allow-mass-change"):
        run(db, listed, allow_mass_change=False, embed=lambda texts: pytest.fail("refuse before embedding"))
    assert snapshot(db) == before


# ── Crashes: every boundary between the repair file and the store ───


def _die(db: str, listed: str, where: str) -> None:
    """Child process: write batches of two and exit without cleanup in the second batch."""
    command, _, moment = where.partition(" ")
    calls = []

    def second_time(real, *, before: bool):
        def wrapped(*args, **kwargs):
            calls.append(1)
            if before and len(calls) == 2:
                os._exit(42)
            result = real(*args, **kwargs)
            if not before and len(calls) == 2:
                os._exit(42)
            return result

        return wrapped

    store = vector_repair._Store
    if moment == "before the store transaction":
        store.in_transaction = second_time(store.in_transaction, before=True)
    elif moment == "after the store commit":
        store.in_transaction = second_time(store.in_transaction, before=False)
    elif moment == "after the outcome is recorded":
        vector_repair._record = second_time(vector_repair._record, before=False)
    else:
        real = store.replace_pair

        class Dying:
            def __init__(self, conn):
                self.conn = conn

            def __getattr__(self, name):
                return getattr(self.conn, name)

            def execute(self, sql, *args):
                result = self.conn.execute(sql, *args)
                if sql.startswith(moment):
                    os._exit(42)
                return result

        def replace_pair(self, *args):
            calls.append(1)
            if len(calls) == 3:
                self.conn = Dying(self.conn)
            return real(self, *args)

        store.replace_pair = replace_pair
    (run if command == "run" else put_back)(Path(db), Path(listed), write_batch=2)


def crash(db, listed, where: str) -> None:
    call = (
        "import sys; sys.path[:0] = sys.argv[1:3]; from tests.test_vector_repair import _die as die; die(*sys.argv[3:])"
    )
    paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
    child = subprocess.run([sys.executable, "-c", call, *paths, str(db), str(listed), where], timeout=120, check=False)
    assert child.returncode == 42


BOUNDARIES = {
    "before the store transaction": 2,
    "UPDATE": 2,
    "DELETE": 2,
    "INSERT": 2,
    "after the store commit": 4,
    "after the outcome is recorded": 4,
}


@pytest.mark.parametrize("moment", BOUNDARIES)
def test_a_killed_run_leaves_whole_pairs_resumes_and_undoes_exactly(db, listed, moment):
    before = snapshot(db)
    crash(db, listed, f"run {moment}")

    halfway, repaired = snapshot(db), BOUNDARIES[moment]
    assert sum(halfway[i] != before[i] for i in FOREIGN) == repaired  # whole transactions only
    for _, vector, bits in halfway.values():
        assert sign_bits(np.frombuffer(vector, np.float32)) == bits
    assert undo(db, listed)["would_restore"] == repaired
    assert run(db, listed)["repaired"] == 6 - repaired
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == before


@pytest.mark.parametrize("moment", BOUNDARIES)
def test_a_killed_run_can_be_undone_right_away(db, listed, moment):
    before = snapshot(db)
    crash(db, listed, f"run {moment}")
    result = put_back(db, listed)
    assert (result["restored"], result["uncertain"]) == (BOUNDARIES[moment], 0)
    assert snapshot(db) == before


@pytest.mark.parametrize("moment", ["before the store transaction", "UPDATE", "INSERT", "after the store commit"])
def test_a_killed_undo_is_finished_by_the_next_one(db, listed, moment):
    before = snapshot(db)
    run(db, listed)
    crash(db, listed, f"undo {moment}")
    result = put_back(db, listed)
    done = BOUNDARIES[moment]
    assert (result["restored"], result["already_restored"]) == (6 - done, done)
    assert snapshot(db) == before


def test_after_a_kill_another_writers_identical_vector_is_not_ours(db, listed):
    """The batch never committed. Another writer then stored the very same vectors."""
    crash(db, listed, "run before the store transaction")
    for chunk_id in FOREIGN[2:4]:
        index_again(db, chunk_id, model_vector(f"note {chunk_id}"))
    theirs = snapshot(db)
    result = put_back(db, listed)
    assert (result["restored"], result["uncertain"]) == (2, 2)
    after = snapshot(db)
    assert [after[i] for i in FOREIGN[2:4]] == [theirs[i] for i in FOREIGN[2:4]]


def test_after_a_kill_another_repairs_identical_write_is_not_ours(db, listed, tmp_path):
    """Both repairs replace in place, so only the lock file tells whose write it was."""
    other = tmp_path / "other.db"
    census(db, other)
    crash(db, listed, "run before the store transaction")
    assert run(db, other)["repaired"] == 4
    repaired = snapshot(db)

    # The second undo finds its own name in the lock file; the doubt must have been written down.
    for restored in (2, 0):
        result = put_back(db, listed)
        assert (result["restored"], result["uncertain"]) == (restored, 2)
    after = snapshot(db)
    assert [after[i] for i in FOREIGN[2:]] == [repaired[i] for i in FOREIGN[2:]]
    assert put_back(db, other)["restored"] == 4


def test_after_a_kill_a_vector_that_was_missing_before_is_left_alone_and_counted(db, tmp_path):
    """There was no old row to recognise, so our insert looks like anyone's."""
    execute(db, ("DELETE FROM chunk_vectors WHERE chunk_id = ?", FOREIGN[2]))
    path = tmp_path / "repair.db"
    census(db, path)
    crash(db, path, "run after the store commit")
    repaired = snapshot(db)
    result = put_back(db, path)
    assert (result["restored"], result["uncertain"]) == (3, 1)
    assert snapshot(db)[FOREIGN[2]] == repaired[FOREIGN[2]]


# ── Undo ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("how", ["index again", "in place"])
def test_undo_leaves_an_identical_write_this_run_did_not_make(db, listed, how):
    vector = model_vector(f"note {FOREIGN[0]}")

    def other_writer():
        if how == "index again":
            index_again(db, FOREIGN[0], vector)
        else:
            in_place = ("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", vector.tobytes(), FOREIGN[0])
            execute(db, in_place, *_set_bits(FOREIGN[0], sign_bits(vector)))

    result = run(db, listed, embed=during_embedding(other_writer))
    assert (result["repaired"], result["changed"]) == (5, 1)
    theirs = snapshot(db)[FOREIGN[0]]
    assert put_back(db, listed)["restored"] == 5
    assert snapshot(db)[FOREIGN[0]] == theirs


def test_undo_restores_the_vector_from_just_before_the_write(db, listed, tmp_path):
    """A first attempt that was skipped must not leave its older vector behind for undo."""
    replace = during_embedding(lambda: index_again(db, FOREIGN[0], _noise(80)))
    assert run(db, listed, embed=replace)["changed"] == 1
    before = snapshot(db)[FOREIGN[0]]
    assert run(db, listed)["repaired"] == 0  # not what the census saw
    assert put_back(db, listed)["restored"] == 5

    again = tmp_path / "again.db"
    census(db, again)
    assert run(db, again)["repaired"] == 6
    assert put_back(db, again)["restored"] == 6
    assert snapshot(db)[FOREIGN[0]] == before
    assert before[1] == _noise(80).tobytes()


def test_run_undo_run_undo_is_exact(db, listed):
    before = snapshot(db)
    for _ in range(2):
        assert run(db, listed)["repaired"] == 6
        assert put_back(db, listed)["restored"] == 6
        assert snapshot(db) == before
    again = put_back(db, listed)
    assert (again["restored"], again["already_restored"]) == (0, 6)
    assert snapshot(db) == before


@pytest.mark.parametrize(
    "change", ["text", "bits", "float in place", "new vector", "same vector again", "superseded", "deleted"]
)
def test_undo_leaves_later_changes_alone(db, listed, change):
    before, chunk_id = snapshot(db), FOREIGN[1]
    run(db, listed)
    if change == "text":
        execute(db, ("UPDATE chunks SET content = 'edited later' WHERE id = ?", chunk_id))
    elif change == "bits":
        execute(db, *_set_bits(chunk_id, bytes(128)))
    elif change == "float in place":
        newer = model_vector("replaced later").tobytes()
        execute(db, ("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", newer, chunk_id))
    elif change == "new vector":
        index_again(db, chunk_id, model_vector("indexed again later"))
    elif change == "same vector again":
        index_again(db, chunk_id, model_vector(f"note {chunk_id}"))
    elif change == "superseded":
        execute(db, ("UPDATE chunks SET superseded_by = 'newer' WHERE id = ?", chunk_id))
    else:
        execute(db, ("DELETE FROM chunks WHERE id = ?", chunk_id))

    later = snapshot(db)
    assert undo(db, listed)["would_restore"] == 5
    assert snapshot(db) == later
    result = put_back(db, listed)
    assert (result["restored"], result["changed"] + result["gone"]) == (5, 1)
    after = snapshot(db)
    assert after.pop(chunk_id, None) == later.pop(chunk_id, None)
    before.pop(chunk_id)
    assert after == before


@pytest.mark.parametrize("change", ["nothing", "text", "float", "bits", "row ids", "archived"])
def test_the_one_place_that_deletes_vectors_checks_the_note_in_its_own_transaction(db, change):
    """Both run and undo go through it, so neither can skip the check."""
    chunk_id = FOREIGN[0]
    old = _noise(0)
    changes = {
        "nothing": [],
        "text": [("UPDATE chunks SET content = 'edited' WHERE id = ?", chunk_id)],
        "float": [("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", _noise(5).tobytes(), chunk_id)],
        "bits": _set_bits(chunk_id, bytes(128)),
        "row ids": _set_bits(chunk_id, sign_bits(old)),
        "archived": [("UPDATE chunks SET archived_at = 'now' WHERE id = ?", chunk_id)],
    }
    with closing(vector_repair._Store(db, write=True)) as store:
        seen = store.look(chunk_id)
        with pytest.raises(RuntimeError, match="write transaction"):
            store.replace_pair(chunk_id, seen, None, None)
        if changes[change]:
            execute(db, *changes[change])
        before = snapshot(db)
        touched = store.in_transaction(lambda: store.replace_pair(chunk_id, seen, None, None), 0, [])
    assert bool(touched) == (change == "nothing")
    assert (snapshot(db) == before) == (change != "nothing")


# ── One at a time, one store ────────────────────────────────────────


def test_only_one_run_or_undo_works_on_a_store(db, listed, tmp_path):
    other = tmp_path / "other.db"
    census(db, other)
    refused = []

    def second_repair():
        for attempt in (lambda: run(db, other), lambda: put_back(db, other), lambda: put_back(db, listed)):
            with pytest.raises(VectorRepairError, match="another repair or undo"):
                attempt()
            refused.append(1)

    assert run(db, listed, embed=during_embedding(second_repair))["repaired"] == 6
    assert len(refused) == 3
    assert run(db, other)["already_good"] == 6


def _replace_store(db, tmp_path, how: str) -> None:
    if how == "another store":
        shutil.copyfile(make_store(tmp_path / "second.db"), tmp_path / "incoming.db")
        os.replace(tmp_path / "incoming.db", db)
    elif how == "older copy, new file":
        shutil.copyfile(tmp_path / "backup.db", tmp_path / "incoming.db")
        os.replace(tmp_path / "incoming.db", db)
    else:
        db.write_bytes((tmp_path / "backup.db").read_bytes())


@pytest.mark.parametrize("how", ["another store", "older copy, new file", "older copy, same file"])
def test_a_store_swapped_at_the_same_path_needs_the_flag(db, listed, tmp_path, how):
    shutil.copyfile(db, tmp_path / "backup.db")
    run(db, listed, limit=1)
    assert not Path(f"{db}-wal").exists()
    _replace_store(db, tmp_path, how)
    before = snapshot(db)

    for attempt in (lambda: run(db, listed), lambda: put_back(db, listed), lambda: repair(db, listed)):
        with pytest.raises(VectorRepairError, match="--accept-replaced-store"):
            attempt()
    assert snapshot(db) == before

    # With the flag the file is bound to the new store, and the write the copy never saw is not undone.
    assert run(db, listed, accept_replaced=True)["repaired"] == 6
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == before


def test_a_backup_taken_after_the_repair_can_be_undone_with_the_flag(db, listed, tmp_path):
    before = snapshot(db)
    run(db, listed)
    shutil.copyfile(db, tmp_path / "incoming.db")
    os.replace(tmp_path / "incoming.db", db)
    with pytest.raises(VectorRepairError, match="--accept-replaced-store"):
        put_back(db, listed)
    assert put_back(db, listed, accept_replaced=True)["restored"] == 6
    assert snapshot(db) == before


def test_a_store_swapped_during_the_run_stops_it(db, listed, tmp_path):
    second = make_store(tmp_path / "second.db")
    untouched = snapshot(second)
    with pytest.raises(VectorRepairError, match="replaced"):
        run(db, listed, embed=during_embedding(lambda: os.replace(second, db)))
    assert snapshot(db) == untouched


def test_a_repair_file_for_another_store_or_readable_by_others_is_refused(db, listed, tmp_path):
    other = make_store(tmp_path / "other.db")
    with pytest.raises(VectorRepairError, match="another store"):
        run(other, listed)
    listed.chmod(0o644)
    with pytest.raises(VectorRepairError, match="0600"):
        run(db, listed)


# ── Refusals ────────────────────────────────────────────────────────


@pytest.mark.parametrize("content", [b"", b"not a database " * 99], ids=["empty", "damaged"])
def test_an_empty_or_damaged_repair_file_is_a_clean_refusal(db, tmp_path, content):
    from brainlayer.cli import app

    path = tmp_path / "repair.db"
    path.write_bytes(content)
    path.chmod(0o600)
    for step in ("run", "undo"):
        result = CliRunner().invoke(app, ["repair-vectors", step, "--file", str(path), "--db", str(db)])
        assert result.exit_code == 2
        assert "Refused: the repair file is empty or damaged" in result.output


def test_a_full_disk_is_a_clean_refusal_and_changes_nothing(db, listed, monkeypatch):
    before = snapshot(db)

    def full(*args):
        raise apsw.FullError("database or disk is full")

    monkeypatch.setattr(vector_repair._Store, "replace_pair", full)
    with pytest.raises(VectorRepairError, match="disk is full"):
        run(db, listed)
    monkeypatch.undo()
    assert snapshot(db) == before
    assert run(db, listed)["repaired"] == 6


@pytest.mark.parametrize("full", ["private", "store"])
def test_free_space_is_checked_on_both_disks(db, tmp_path, monkeypatch, full):
    """The repair file and the store may live on different disks."""
    folder = tmp_path / "private"
    census(db, folder / "repair.db")
    usage, real_stat = namedtuple("usage", "total used free"), Path.stat
    tight = folder if full == "private" else tmp_path

    def fake_stat(self, **kwargs):
        info = real_stat(self, **kwargs)
        if self.resolve() != folder.resolve():
            return info
        return os.stat_result([*info[:2], info.st_dev + 1, *info[3:]])

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: usage(0, 0, 2**20 if Path(path).resolve() == tight.resolve() else 2**40)
    )
    before = snapshot(db)
    with pytest.raises(VectorRepairError, match="free disk space"):
        run(db, folder / "repair.db")
    assert snapshot(db) == before


def test_the_undo_file_reaches_the_drive_itself(db, listed):
    with closing(vector_repair._Store(db, write=False)) as store:
        with closing(vector_repair._open_repair_file(listed, store)) as book:
            assert book.execute("PRAGMA fullfsync").fetchone() == (1,)
            assert book.execute("PRAGMA synchronous").fetchone() == (2,)


# ── Doctor, CLI and the other doors ─────────────────────────────────


def _doctor(db):
    from brainlayer.doctor import DoctorConfig, DoctorResult, _check_vector_model

    result = DoctorResult(checked_at="now", ok=True, exit_code=0)
    _check_vector_model(DoctorConfig(db_path=db), result, None)
    return result.foreign_vectors, [(issue.code, issue.severity) for issue in result.issues]


def test_doctor_warns_until_the_store_is_repaired(db, listed):
    assert _doctor(db) == (6, [("foreign_vectors", "warning")])
    run(db, listed)
    assert _doctor(db) == (0, [])


def test_doctors_warning_about_a_wrong_binary_vector_can_be_cleared(db, tmp_path):
    _damage(db, "wrong_binary")
    path = tmp_path / "repair.db"
    census(db, path)
    assert _doctor(db)[0] == 7
    run(db, path)
    assert _doctor(db) == (0, [])


def test_a_store_without_a_binary_table_is_repaired_and_does_not_warn_forever(db, tmp_path):
    execute(db, "DROP TABLE chunk_vectors_binary")
    path = tmp_path / "repair.db"
    assert _doctor(db) == (None, [])
    assert census(db, path)["listed"] == 6
    result = run(db, path)
    assert (result["repaired"], result["chunk_vectors_binary_rows"], result["bad_after"]) == (6, 0, 0)
    assert put_back(db, path)["bad_after"] == 6


def test_cli_prints_counts_only(db, tmp_path):
    from brainlayer.cli import app

    path = tmp_path / "cli" / "repair.db"
    runner = CliRunner()
    for args in (["census", "--file", str(path)], ["run", "--file", str(path)], ["check"]):
        result = runner.invoke(app, ["repair-vectors", *args, "--db", str(db)])
        assert result.exit_code == 0, result.output
        assert "foreign-" not in result.output and "note " not in result.output
    assert "bad: 6" in result.output
    again = runner.invoke(app, ["repair-vectors", "census", "--file", str(path), "--db", str(db)])
    assert again.exit_code == 2
    assert app.pretty_exceptions_show_locals is False


def test_no_command_writes_another_models_vectors_into_a_store(db):
    from brainlayer.cli import app
    from brainlayer.reembed_backfill import run_reembed_backfill

    with pytest.raises(VectorRepairError, match="bge-m3"):
        run_reembed_backfill(db_path=db, model_name="BAAI/bge-m3")
    result = CliRunner().invoke(app, ["reembed-backfill", "--model", "BAAI/bge-m3", "--db", str(db)])
    assert result.exit_code == 2
    store = VectorStore(db, readonly=True)
    try:
        with pytest.raises(VectorRepairError):
            refuse_foreign_model("BAAI/bge-m3", store.conn)
        refuse_foreign_model(vector_repair.DEFAULT_MODEL, store.conn)
    finally:
        store.close()


@pytest.mark.parametrize("name", ["BAAI/bge-m3", None])
def test_the_backfill_checks_the_model_it_is_handed(db, name):
    from brainlayer.reembed_backfill import run_reembed_backfill

    execute(
        db,
        ("DELETE FROM chunk_vectors WHERE chunk_id = ?", GOOD[0]),
        ("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", GOOD[0]),
    )
    before = snapshot(db)

    class Injected:
        def encode(self, texts, **kwargs):
            return [_noise(51) for _ in texts]

    if name:
        Injected.model_name = name
    with pytest.raises(VectorRepairError, match="refusing to write"):
        run_reembed_backfill(db_path=db, model=Injected(), limit=1)
    assert snapshot(db) == before


def _run_old_script(script: str, target: Path, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    db_flag, extra = "--db-path", []
    if script == "reembed_bgem3.py":
        db_flag, extra = "--db", ["--checkpoint-file", str(tmp_path / "checkpoint.json")]
    command = [sys.executable, str(REPO_ROOT / "scripts" / script), db_flag, str(target), *extra]
    return subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)


@pytest.mark.parametrize("mode", ["DELETE", "WAL"])
@pytest.mark.parametrize("script", ["reembed_bgem3.py", "reembed_bge_m3.py"])
def test_the_old_scripts_refuse_a_real_store_and_leave_no_trace(db, tmp_path, script, mode):
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(f"PRAGMA journal_mode={mode}").fetchone() == (mode.lower(),)
    before = (db.read_bytes(), sorted(tmp_path.iterdir()))
    result = _run_old_script(script, db, tmp_path)
    assert result.returncode != 0
    assert "refusing to write BAAI/bge-m3 vectors" in result.stderr
    assert (db.read_bytes(), sorted(tmp_path.iterdir())) == before


@pytest.mark.parametrize("script", ["reembed_bgem3.py", "reembed_bge_m3.py"])
def test_the_old_scripts_create_nothing_at_a_mistyped_path(tmp_path, script):
    result = _run_old_script(script, tmp_path / "typo.db", tmp_path)
    assert result.returncode != 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.embedding_model
def test_the_reference_direction_belongs_to_the_indexing_model():
    from brainlayer.embeddings import EmbeddingModel

    vectors = np.array(EmbeddingModel(device="cpu").embed_texts(REFERENCE_SENTENCES), np.float32)
    assert _unit(vectors.mean(axis=0)) @ vector_repair.reference_direction() > 0.99
    assert vector_repair.float_scores(vectors).min() > 2 * vector_repair.FLOAT_CUT
