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


def schema(path) -> dict[str, str]:
    with closing(connect(path)) as conn:
        return dict(conn.execute("SELECT name, sql FROM sqlite_master").fetchall())


def build_binary_index(db) -> None:
    store = VectorStore(db)
    try:
        store.build_binary_index()
    finally:
        store.close()


def undo_or_refusal(db, listed) -> int | str:
    try:
        return put_back(db, listed)["restored"]
    except VectorRepairError:
        return "refused"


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


def test_two_flipped_bits_are_found(db, tmp_path):
    """A 64-bit hash of the 1024 bits lets this pair cancel out."""
    bits = bytearray(snapshot(db)[GOOD[0]][2])
    bits[7] ^= 128
    bits[15] ^= 128
    execute(db, *_set_bits(GOOD[0], bytes(bits)))
    assert (check(db)["bad"], check(db)["wrong_binary"]) == (7, 1)
    assert census(db, tmp_path / "repair.db")["wrong_binary"] == 1


@pytest.mark.parametrize("window", [1, 2, 256])
def test_a_scan_over_several_windows_finds_exactly_the_damaged_pairs(tmp_path, monkeypatch, window):
    """The two tables are filled in different orders, so partners sit in different vec0 chunks."""
    monkeypatch.setattr(vector_repair, "_WINDOW", window, raising=False)
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(2500, 1024)) * 0.02 + vector_repair.reference_direction()
    vectors = vectors.astype(np.float32)
    bits = np.packbits(vectors > 0, axis=1, bitorder="little")
    expected = {f"n{i}" for i in (3, 1500, 2499, 40, 41, 42, 43)}
    bits[3, 0] ^= 1  # one bit
    bits[1500, [7, 15]] ^= 128
    bits[2499, 127] ^= 128
    vectors[40] = _noise(1)
    bits[40] = np.packbits(vectors[40] > 0, bitorder="little")
    # A few large components carry this float over its cut, while its signs look like another model's.
    reference = vector_repair.reference_direction()
    large = np.where(np.abs(reference) >= np.sort(np.abs(reference))[-50], reference, 0)
    vectors[43] = 0.85 * _noise(2) + 0.5 * _unit(large)
    bits[43] = np.packbits(vectors[43] > 0, bitorder="little")
    assert not vector_repair._is_foreign(vectors[43].tobytes()) and vector_repair._bits_foreign(bits[43].tobytes())
    floats, binaries = rng.permutation(2500), rng.permutation(2500)
    path = tmp_path / "scan.db"
    with closing(connect(path)) as conn, conn:
        conn.execute("CREATE VIRTUAL TABLE chunk_vectors USING vec0(chunk_id TEXT PRIMARY KEY, embedding FLOAT[1024])")
        conn.execute(
            "CREATE VIRTUAL TABLE chunk_vectors_binary USING vec0(chunk_id TEXT PRIMARY KEY, embedding BIT[1024])"
        )
        conn.executemany(
            "INSERT INTO chunk_vectors VALUES (?, ?)", [(f"n{i}", vectors[i].tobytes()) for i in floats if i != 41]
        )
        conn.executemany(
            "INSERT INTO chunk_vectors_binary VALUES (?, vec_bit(?))",
            [(f"n{i}", bits[i].tobytes()) for i in binaries if i != 42],
        )
    with closing(connect(path)) as conn:
        total, suspects = vector_repair._suspects(conn, True)
    assert (total, sorted(suspects)) == (2499, sorted(expected))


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
    with pytest.raises(VectorRepairError, match="60% of the active notes.*--allow-mass-change"):
        run(db, listed, allow_mass_change=False, embed=lambda texts: pytest.fail("refuse before embedding"))
    assert snapshot(db) == before


def test_the_mass_change_limit_counts_active_notes_only(db, tmp_path):
    """One damaged note among nine archived ones is all of the store that a run can touch."""
    others = [*FOREIGN[1:], *GOOD]
    execute(db, *[("UPDATE chunks SET archived_at = 'now' WHERE id = ?", chunk_id) for chunk_id in others])
    before, path = snapshot(db), tmp_path / "repair.db"
    result = census(db, path)
    assert (result["listed"], result.get("active_notes")) == (1, 1)
    with pytest.raises(VectorRepairError, match="100% of the active notes"):
        run(db, path, allow_mass_change=False)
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


THE_MARKER = "INSERT OR REPLACE INTO vector_repair_marks"
BOUNDARIES = {
    "before the store transaction": 2,
    "UPDATE": 2,
    "DELETE": 2,
    "INSERT INTO chunk_vectors_binary": 2,  # just before the marker
    THE_MARKER: 2,  # marked, not committed
    "after the store commit": 4,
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
    assert (result["restored"], result["not_ours"]) == (BOUNDARIES[moment], 0)
    assert snapshot(db) == before


def test_a_resumed_run_that_is_killed_too_can_still_be_undone(db, listed):
    before = snapshot(db)
    crash(db, listed, "run before the store transaction")  # two notes written, two announced
    crash(db, listed, f"run {THE_MARKER}")  # two more written, the last two rolled back
    result = put_back(db, listed)
    assert (result["restored"], result["already_restored"]) == (4, 2)
    assert snapshot(db) == before


@pytest.mark.parametrize(
    "moment, done",
    {
        "before the store transaction": 2,
        "UPDATE": 2,
        "INSERT": 2,
        "DELETE FROM vector_repair_marks": 2,
        "after the store commit": 4,
        "DROP": 4,  # the last batch: its last marker takes the table with it
    }.items(),
)
def test_a_killed_undo_is_finished_by_the_next_one(db, listed, moment, done):
    before, tables = snapshot(db), schema(db)
    run(db, listed)
    crash(db, listed, f"undo {moment}")
    result = put_back(db, listed)
    assert (result["restored"], result["already_restored"]) == (6 - done, done)
    assert snapshot(db) == before
    assert schema(db) == tables


def test_after_a_kill_another_writers_identical_vector_is_not_ours(db, listed):
    """The batch never committed. Another writer then stored the very same vectors."""
    crash(db, listed, "run before the store transaction")
    for chunk_id in FOREIGN[2:4]:
        index_again(db, chunk_id, model_vector(f"note {chunk_id}"))
    theirs = snapshot(db)
    result = put_back(db, listed)
    assert (result["restored"], result["not_ours"]) == (2, 2)
    after = snapshot(db)
    assert [after[i] for i in FOREIGN[2:4]] == [theirs[i] for i in FOREIGN[2:4]]


@pytest.mark.parametrize("lock_file", ["as it is", "emptied", "gone"])
def test_after_a_kill_another_repairs_identical_write_is_not_ours(db, listed, tmp_path, lock_file):
    """Both repairs replace in place, so only the marker tells whose write it was."""
    other = tmp_path / "other.db"
    census(db, other)
    crash(db, listed, "run before the store transaction")
    assert run(db, other)["repaired"] == 4
    repaired = snapshot(db)
    lock = Path(f"{db}.repair-vectors.lock")
    if lock_file == "emptied":
        lock.write_text("")
    elif lock_file == "gone":
        lock.unlink()

    result = put_back(db, listed)
    assert (result["restored"], result["not_ours"]) == (2, 2)
    with pytest.raises(VectorRepairError, match="no record of a write by this repair file"):
        put_back(db, listed)
    after = snapshot(db)
    assert [after[i] for i in FOREIGN[2:]] == [repaired[i] for i in FOREIGN[2:]]
    assert put_back(db, other)["restored"] == 4


def test_after_a_kill_a_vector_that_was_missing_before_is_undone_too(db, tmp_path):
    """There is no old row to recognise, but the marker names the one our write made."""
    execute(db, ("DELETE FROM chunk_vectors WHERE chunk_id = ?", FOREIGN[2]))
    before, path = snapshot(db), tmp_path / "repair.db"
    census(db, path)
    crash(db, path, "run after the store commit")
    assert put_back(db, path)["restored"] == 4
    assert snapshot(db) == before


@pytest.mark.parametrize("moment", ["before the store transaction", "after the store commit"])
def test_after_a_kill_a_binary_row_built_by_the_indexer_is_not_ours(db, tmp_path, moment):
    """The float vector was right all along, so only the bits tell that someone else wrote them."""
    execute(
        db,
        *[
            ("UPDATE chunk_vectors SET embedding = ? WHERE chunk_id = ?", model_vector(f"note {i}").tobytes(), i)
            for i in FOREIGN
        ],
        "DELETE FROM chunk_vectors_binary",
    )
    path = tmp_path / "repair.db"
    census(db, path)
    crash(db, path, f"run {moment}")
    execute(db, "DELETE FROM chunk_vectors_binary")
    build_binary_index(db)
    theirs, damaged = snapshot(db), bad(db)

    assert undo_or_refusal(db, path) in ("refused", 0)
    assert (snapshot(db), bad(db)) == (theirs, damaged)


# ── The marker table ────────────────────────────────────────────────


def test_only_a_run_makes_the_marker_table_and_a_full_undo_removes_it(db, tmp_path):
    tables, path, other = schema(db), tmp_path / "repair.db", tmp_path / "other.db"
    census(db, path)
    census(db, other)
    check(db)
    repair(db, path)
    undo(db, path)
    run(db, path, embed=lambda texts: [np.zeros(1024)] * len(texts))  # writes nothing
    assert schema(db) == tables

    run(db, path, limit=2)
    run(db, other)
    assert set(schema(db)) - set(tables) == {"vector_repair_marks"}
    assert put_back(db, path)["restored"] == 2
    assert "vector_repair_marks" in schema(db)  # the other repair still needs it
    assert put_back(db, other)["restored"] == 4
    assert schema(db) == tables


def test_opening_the_store_for_writing_changes_nothing_in_it(tmp_path):
    db = make_store(tmp_path / "store.db")
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    before = db.read_bytes()
    vector_repair._Store(db, write=True).close()
    assert db.read_bytes() == before


def test_a_note_changed_after_the_repair_does_not_keep_the_table_alive(db, listed):
    tables = schema(db)
    run(db, listed)
    index_again(db, FOREIGN[0], model_vector("indexed again later"))
    theirs = snapshot(db)[FOREIGN[0]]
    assert put_back(db, listed)["changed"] == 1
    assert schema(db) == tables
    with pytest.raises(VectorRepairError, match="undo is already complete"):
        put_back(db, listed)
    assert snapshot(db)[FOREIGN[0]] == theirs


def test_the_rest_of_brainlayer_does_not_mind_the_marker_table(db, listed):
    """Opening for writing runs the schema setup; readers validate the schema."""
    from brainlayer.runtime_store import ReadonlyStore

    before = snapshot(db)
    run(db, listed)
    marked = schema(db)
    for open_store in (VectorStore, ReadonlyStore):
        store = open_store(db)
        try:
            assert store.count() == len(before)
        finally:
            store.close()
    assert schema(db) == marked
    assert _doctor(db) == (0, [])
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == before


# ── The vector tables change while a command runs ───────────────────


@pytest.mark.parametrize("command", ["run", "undo"])
def test_a_binary_table_that_appears_meanwhile_stops_the_command_before_it_writes(db, tmp_path, monkeypatch, command):
    execute(db, "DROP TABLE chunk_vectors_binary")
    path = tmp_path / "repair.db"
    census(db, path)
    if command == "undo":
        run(db, path)
    real = vector_repair._Store.in_transaction

    def index_first(self, *args):
        build_binary_index(db)
        return real(self, *args)

    with closing(connect(db)) as conn:
        floats = dict(conn.execute("SELECT chunk_id, embedding FROM chunk_vectors").fetchall())
    monkeypatch.setattr(vector_repair._Store, "in_transaction", index_first)
    with pytest.raises(VectorRepairError, match="changed the vector tables"):
        (run if command == "run" else put_back)(db, path)
    for chunk_id, (_, vector, bits) in snapshot(db).items():
        assert vector == floats[chunk_id]
        assert bits == sign_bits(np.frombuffer(vector, np.float32))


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
def test_a_store_swapped_at_the_same_path_needs_no_flag(db, listed, tmp_path, how):
    """No marker, no undo. Every note is still compared with the census before a run writes to it."""
    shutil.copyfile(db, tmp_path / "backup.db")
    run(db, listed, limit=1)
    assert not Path(f"{db}-wal").exists()
    _replace_store(db, tmp_path, how)
    before = snapshot(db)

    result = put_back(db, listed)
    assert (result["restored"], result["already_restored"]) == (0, 1)
    assert snapshot(db) == before
    assert run(db, listed)["repaired"] == 6
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == before


def test_undo_refuses_a_store_that_another_file_repaired(db, listed, tmp_path):
    """Copied over in place: same inode, same path, the same number of vectors ever written."""
    second, second_file = make_store(tmp_path / "second.db"), tmp_path / "second-repair.db"
    census(second, second_file)
    run(db, listed, limit=1)
    run(second, second_file, limit=1)
    shutil.copyfile(second, db)
    theirs = snapshot(db)
    for attempt in (undo, put_back):
        with pytest.raises(VectorRepairError, match="no record of a write by this repair file"):
            attempt(db, listed)
    assert snapshot(db) == theirs


@pytest.mark.parametrize("how", ["file copy", "VACUUM INTO"])
def test_a_backup_taken_after_the_repair_can_be_undone(db, listed, tmp_path, how):
    before, tables = snapshot(db), schema(db)
    run(db, listed)
    incoming = tmp_path / "incoming.db"
    if how == "file copy":
        shutil.copyfile(db, incoming)
    else:
        with closing(connect(db)) as conn:
            conn.execute("VACUUM INTO ?", (str(incoming),))
    os.replace(incoming, db)
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == before
    assert schema(db) == tables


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


def test_a_repair_file_of_another_version_is_refused(db, listed):
    with closing(sqlite3.connect(listed)) as book, book:
        book.execute("UPDATE meta SET value = '2' WHERE key = 'format'")
    for command in (run, put_back):
        with pytest.raises(VectorRepairError, match="another version"):
            command(db, listed)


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


def _apply_cli(db, path, step, *options):
    from brainlayer.cli import app

    args = ["repair-vectors", step, "--file", str(path), "--db", str(db), "--apply"]
    if step == "run":
        args.extend(["--allow-mass-change", "--skip-heavy-ml-check", "--pause-ms", "0"])
    return CliRunner().invoke(app, [*args, *options])


def test_retry_undo_with_intact_text_hash(db, listed, tmp_path):
    original = snapshot(db)
    run(db, listed)
    repaired = snapshot(db)
    copy = tmp_path / "copy.db"
    shutil.copy(listed, copy)
    with closing(sqlite3.connect(copy)) as book, book:
        blob = book.execute("SELECT content_sha FROM listed WHERE chunk_id='foreign-5'").fetchone()[0]
        damaged = bytes([blob[0] ^ 1]) + blob[1:]
        book.execute("UPDATE listed SET content_sha=? WHERE chunk_id='foreign-5'", (damaged,))
        assert book.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    result = _apply_cli(db, copy, "undo")
    assert result.exit_code == 0, result.output
    assert "changed: 1" in result.output
    assert "markers_kept: 1" in result.output
    assert "intact repair file" in result.output
    assert snapshot(db) == {**original, "foreign-5": repaired["foreign-5"]}
    assert put_back(db, listed)["restored"] == 1
    assert snapshot(db) == original


@pytest.mark.parametrize("needle, bit", [(b"foreign-5", 0x40), (b"foreign-4", 0x01)])
def test_retry_undo_refuses_damaged_index_before_writing(db, listed, tmp_path, needle, bit):
    original = snapshot(db)
    run(db, listed)
    repaired = snapshot(db)
    with closing(sqlite3.connect(listed)) as book:
        page = book.execute("SELECT rootpage FROM sqlite_master WHERE name='sqlite_autoindex_undo_1'").fetchone()[0]
        size = book.execute("PRAGMA page_size").fetchone()[0]
    data = bytearray(listed.read_bytes())
    start = (page - 1) * size
    # Change only the index key to a missing id or a neighbour's id.
    data[data.index(needle, start, start + size) + len(needle) - 1] ^= bit
    copy = tmp_path / "copy.db"
    copy.write_bytes(data)
    copy.chmod(0o600)
    assert undo(db, copy, write_batch=1)["would_restore"] == 6
    result = _apply_cli(db, copy, "undo")
    assert result.exit_code == 2, result.output
    assert "Checking repair file integrity" in result.output
    assert snapshot(db) == repaired
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == original


def test_retry_undo_after_run_refuses_stale_copy(db, listed, tmp_path):
    original = snapshot(db)
    copy = tmp_path / "copy.db"
    shutil.copy(listed, copy)
    run(db, listed, limit=2)
    with pytest.raises(VectorRepairError, match="newest copy"):
        run(db, copy)
    assert put_back(db, listed)["restored"] == 2
    assert snapshot(db) == original


def test_retry_undo_dry_run_releases_snapshot_before_paging(db, listed, monkeypatch):
    run(db, listed)
    pages = vector_repair._saved_pages

    def concurrent_writer(book, size):
        with closing(sqlite3.connect(listed, timeout=0)) as writer:
            writer.execute("BEGIN EXCLUSIVE")
        yield from pages(book, size)

    monkeypatch.setattr(vector_repair, "_saved_pages", concurrent_writer)
    assert undo(db, listed)["would_restore"] == 6


@pytest.mark.parametrize("key, value", [("repair_id", "zz"), ("active", "x")])
def test_retry_undo_refuses_bad_metadata(db, listed, key, value):
    run(db, listed)
    with closing(sqlite3.connect(listed)) as book, book:
        book.execute("UPDATE meta SET value=? WHERE key=?", (value, key))
    with pytest.raises(VectorRepairError):
        undo(db, listed)


def test_retry_undo_rechecks_pairs_on_each_page(db, listed, monkeypatch):
    run(db, listed)
    pages = vector_repair._saved_pages

    def change_after_check(book, size):
        with closing(sqlite3.connect(listed, timeout=0)) as writer, writer:
            writer.execute("UPDATE undo SET old_float=NULL WHERE chunk_id='foreign-5'")
        yield from pages(book, size)

    monkeypatch.setattr(vector_repair, "_saved_pages", change_after_check)
    with pytest.raises(VectorRepairError, match="1 damaged"):
        undo(db, listed, write_batch=1)


def test_retry_undo_counts_all_damaged_pairs(db, listed):
    run(db, listed)
    repaired = snapshot(db)
    with closing(sqlite3.connect(listed)) as book, book:
        book.execute("UPDATE listed SET pair_sha=NULL WHERE chunk_id IN ('foreign-1', 'foreign-5')")
    with pytest.raises(VectorRepairError, match="2 damaged"):
        put_back(db, listed, write_batch=1)
    assert snapshot(db) == repaired


@pytest.mark.parametrize("fault", ["damaged pair", "older copy", "missing listing"])
def test_cli_refuses_incomplete_undo_before_any_write(db, listed, tmp_path, fault):
    original = snapshot(db)
    run(db, listed, limit=2)
    copy = tmp_path / "copy.db"
    if fault == "older copy":
        shutil.copy(listed, copy)
    run(db, listed)
    repaired = snapshot(db)
    if fault != "older copy":
        shutil.copy(listed, copy)
        with closing(sqlite3.connect(copy)) as book, book:
            if fault == "damaged pair":
                blob = book.execute("SELECT old_float FROM undo WHERE chunk_id='foreign-5'").fetchone()[0]
                damaged = bytes([blob[0] ^ 1]) + blob[1:]
                book.execute("UPDATE undo SET old_float=? WHERE chunk_id='foreign-5'", (damaged,))
            else:
                book.execute("DELETE FROM listed WHERE chunk_id='foreign-5'")
            assert book.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    result = _apply_cli(db, copy, "undo")
    assert result.exit_code == 2, result.output
    assert "Refused:" in result.output
    assert snapshot(db) == repaired
    # The bad row is in the last batch. Checking only as we restore would consume earlier markers.
    with pytest.raises(VectorRepairError):
        put_back(db, copy, write_batch=2)
    assert snapshot(db) == repaired
    assert put_back(db, listed)["restored"] == 6
    assert snapshot(db) == original


def test_cli_rechecks_disk_after_encoding(db, listed, monkeypatch):
    usage = namedtuple("usage", "total used free")
    free = 2**40

    def filling_disk(texts):
        nonlocal free
        free = 2**20
        return embed(texts)

    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(0, 0, free))
    monkeypatch.setattr(vector_repair, "_local_embedder", lambda: filling_disk)
    result = _apply_cli(db, listed, "run", "--write-batch", "2")
    assert result.exit_code == 2, result.output
    assert "free disk space" in result.output
    assert bad(db) == 6
    with closing(sqlite3.connect(listed)) as book:
        assert book.execute("SELECT count(*) FROM undo").fetchone() == (0,)


def test_cli_limit_skips_rejected_note_on_every_retry(db, listed, monkeypatch):
    def picky(texts):
        return [np.zeros(1024) if text == "note foreign-0" else model_vector(text) for text in texts]

    monkeypatch.setattr(vector_repair, "_local_embedder", lambda: picky)
    for remaining in (5, 4):
        result = _apply_cli(db, listed, "run", "--limit", "1")
        assert result.exit_code == 0, result.output
        assert "rejected: 1" in result.output
        assert "repaired: 1" in result.output
        assert bad(db) == remaining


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
    private = os.path.realpath(folder)
    tight = private if full == "private" else os.path.realpath(tmp_path)

    def fake_stat(self, **kwargs):
        info = real_stat(self, **kwargs)
        if os.path.realpath(self) != private:  # Path.resolve() calls stat() on Python 3.11
            return info
        return os.stat_result([*info[:2], info.st_dev + 1, *info[3:]])

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: usage(0, 0, 2**20 if os.path.realpath(path) == tight else 2**40)
    )
    before = snapshot(db)
    with pytest.raises(VectorRepairError, match="free disk space"):
        run(db, folder / "repair.db")
    assert snapshot(db) == before


@pytest.mark.parametrize("command", ["run", "undo"])
def test_a_disk_that_fills_up_on_the_way_stops_run_and_undo(db, listed, monkeypatch, command):
    before = snapshot(db)
    if command == "undo":
        run(db, listed)
    act = run if command == "run" else put_back
    usage, asked = namedtuple("usage", "total used free"), []

    def filling_up(path):
        asked.append(path)
        return usage(0, 0, 2**40 if len(asked) <= 2 else 2**20)

    monkeypatch.setattr(shutil, "disk_usage", filling_up)
    with pytest.raises(VectorRepairError, match="free disk space"):
        act(db, listed, write_batch=2)
    monkeypatch.undo()
    assert 0 < bad(db) < 6
    act(db, listed)
    assert bad(db) == (0 if command == "run" else 6)
    if command == "undo":
        assert snapshot(db) == before


def test_the_undo_file_reaches_the_drive_itself(db, listed):
    with closing(vector_repair._Store(db, write=False)) as store:
        with closing(vector_repair._open_repair_file(listed, store)) as book:
            assert book.execute("PRAGMA fullfsync").fetchone() == (1,)
            assert book.execute("PRAGMA synchronous").fetchone() == (3,)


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


def test_the_backfill_uses_the_model_it_checked(db, monkeypatch):
    """A model that counts as false in Python must not be swapped for one loaded by name."""
    from brainlayer import reembed_backfill

    execute(
        db,
        ("DELETE FROM chunk_vectors WHERE chunk_id = ?", GOOD[0]),
        ("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", GOOD[0]),
    )

    class Falsy:
        model_name = vector_repair.DEFAULT_MODEL

        def __bool__(self):
            return False

        def encode(self, texts, **kwargs):
            return embed(texts)

    monkeypatch.setattr(reembed_backfill, "load_embedding_model", lambda name: pytest.fail(f"loaded {name}"))
    result = reembed_backfill.run_reembed_backfill(db_path=db, model=Falsy(), model_name="BAAI/bge-m3")
    assert result.processed == 1
    assert snapshot(db)[GOOD[0]][1] == model_vector(f"note {GOOD[0]}").tobytes()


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
