"""Stored vectors from another model are found, repaired and restorable; everything else is left alone."""

from __future__ import annotations

import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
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


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "store.db"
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
def listed(db, tmp_path):
    path = tmp_path / "private" / "repair.db"
    census(db, path)
    return path


def snapshot(path) -> dict[str, tuple]:
    with vector_repair._open_store(path, write=False) as conn:
        return {
            chunk_id: (content, *vector_repair._stored(conn, chunk_id))
            for chunk_id, content in conn.execute("SELECT id, content FROM chunks")
        }


def execute(path, sql: str, *args) -> None:
    conn = vector_repair._open_store(path, write=True)
    try:
        conn.execute(sql, args)
    finally:
        conn.close()


def run(db, listed, **kwargs):
    return repair(db, listed, apply=True, embed=embed, pause=0, **kwargs)


def test_census_lists_only_foreign_notes_in_a_private_file_and_reads_the_store_only(db, tmp_path):
    before = snapshot(db)
    path = tmp_path / "new" / "repair.db"

    assert census(db, path) == {"vectors": 12, "foreign": 8, "listed": 6, "not_listed": 2}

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
    assert check(db)["foreign"] == 6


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
        bits = np.packbits(vector > 0, bitorder="little").tobytes()
        assert after[chunk_id] == (before[chunk_id][0], vector.tobytes(), bits)
    for chunk_id in [*GOOD, "probe", "empty"]:
        assert after[chunk_id] == before[chunk_id]
    assert check(db) == {"vectors": 12, "foreign": 0, "foreign_binary": 0}


def test_a_note_whose_text_changed_since_the_census_is_skipped(db, listed):
    execute(db, "UPDATE chunks SET content = 'edited' WHERE id = ?", FOREIGN[0])
    before = snapshot(db)
    result = run(db, listed)
    assert (result["repaired"], result["changed"]) == (5, 1)
    assert snapshot(db)[FOREIGN[0]] == before[FOREIGN[0]]


def test_a_note_that_changes_while_it_is_being_embedded_is_skipped(db, listed):
    """Order of events: read, edit by another writer, write."""

    def edit_then_embed(texts):
        execute(db, "UPDATE chunks SET content = 'edited meanwhile' WHERE id = ?", FOREIGN[2])
        return embed(texts)

    before = snapshot(db)
    result = repair(db, listed, apply=True, embed=edit_then_embed, pause=0)
    assert (result["repaired"], result["changed"]) == (5, 1)
    assert snapshot(db)[FOREIGN[2]][1:] == before[FOREIGN[2]][1:]


def test_limit_and_resume_cover_every_note_once(db, listed):
    assert run(db, listed, limit=2)["repaired"] == 2
    assert check(db)["foreign"] == 4
    result = run(db, listed)
    assert (result["repaired"], result["already_good"]) == (4, 2)


def _die_inside_the_third_note(db: str, listed: str, stop_after: str) -> None:
    """Child process: exit without cleanup right after one statement of the third note."""
    real, seen = vector_repair._write_pair, []

    class Dying:
        def __init__(self, cursor):
            self.cursor = cursor

        def execute(self, sql, *args):
            self.cursor.execute(sql, *args)
            if sql.startswith(stop_after):
                os._exit(42)

    def write(cursor, *args):
        seen.append(1)
        real(Dying(cursor) if len(seen) == 3 else cursor, *args)

    vector_repair._write_pair = write
    run(Path(db), Path(listed), write_batch=2)


@pytest.mark.parametrize("stop_after", ["UPDATE", "DELETE", "INSERT"])
def test_a_crash_inside_a_write_leaves_consistent_rows_and_the_run_resumes(db, listed, stop_after):
    before = snapshot(db)
    call = (
        "import sys; sys.path[:0] = sys.argv[1:3]; "
        "from tests.test_vector_repair import _die_inside_the_third_note as die; die(*sys.argv[3:])"
    )
    paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
    child = subprocess.run(
        [sys.executable, "-c", call, *paths, str(db), str(listed), stop_after], timeout=120, check=False
    )
    assert child.returncode == 42

    halfway = snapshot(db)
    assert sum(halfway[i] != before[i] for i in FOREIGN) == 2  # the first transaction, whole
    for _, vector, bits in halfway.values():
        assert np.packbits(np.frombuffer(vector, np.float32) > 0, bitorder="little").tobytes() == bits
    assert run(db, listed)["repaired"] == 4
    assert undo(db, listed, apply=True, pause=0)["restored"] == 6
    assert snapshot(db) == before


def test_undo_is_exact_and_leaves_later_changes_alone(db, listed):
    before = snapshot(db)
    run(db, listed)
    newer = model_vector("indexed again later")
    store = VectorStore(db)
    try:
        store._upsert_chunk_vector(store.conn.cursor(), FOREIGN[1], newer.tolist())
    finally:
        store.close()

    repaired = snapshot(db)
    assert undo(db, listed)["would_restore"] == 5
    assert snapshot(db) == repaired

    result = undo(db, listed, apply=True, pause=0)
    assert (result["restored"], result["not_ours"]) == (5, 1)
    after = snapshot(db)
    assert after.pop(FOREIGN[1])[1] == newer.tobytes()
    before.pop(FOREIGN[1])
    assert after == before


def test_the_wrong_model_writes_nothing(db, listed):
    before = snapshot(db)
    with pytest.raises(VectorRepairError, match="fail the same test"):
        repair(db, listed, apply=True, embed=lambda texts: [_noise(i) for i, _ in enumerate(texts)])
    assert snapshot(db) == before


def test_a_repair_file_for_another_store_or_readable_by_others_is_refused(db, listed, tmp_path):
    other = tmp_path / "other.db"
    VectorStore(other).close()
    with pytest.raises(VectorRepairError, match="another store"):
        run(other, listed)
    listed.chmod(0o644)
    with pytest.raises(VectorRepairError, match="0600"):
        run(db, listed)


def test_other_writers_get_in_between_batches(db, listed):
    """No write lock is held while a batch is being embedded."""

    def embed_while_another_writer_commits(texts):
        other = sqlite3.connect(db, timeout=0)
        try:
            other.execute("CREATE TABLE IF NOT EXISTS other_writer(x)")
            other.commit()
        finally:
            other.close()
        return embed(texts)

    result = repair(db, listed, apply=True, embed=embed_while_another_writer_commits, encode_batch=2, pause=0)
    assert result["repaired"] == 6


def test_doctor_warns_until_the_store_is_repaired(db, listed):
    from brainlayer.doctor import DoctorConfig, DoctorResult, _check_vector_model

    def issues():
        result = DoctorResult(checked_at="now", ok=True, exit_code=0)
        _check_vector_model(DoctorConfig(db_path=db), result, None)
        return result.foreign_vectors, [(issue.code, issue.severity) for issue in result.issues]

    assert issues() == (6, [("foreign_vectors", "warning")])
    run(db, listed)
    assert issues() == (0, [])


def test_cli_prints_counts_only(db, tmp_path):
    from brainlayer.cli import app

    path = tmp_path / "cli" / "repair.db"
    runner = CliRunner()
    for args in (["census", "--file", str(path)], ["run", "--file", str(path)], ["check"]):
        result = runner.invoke(app, ["repair-vectors", *args, "--db", str(db)])
        assert result.exit_code == 0, result.output
        assert "foreign-" not in result.output and "note " not in result.output
    assert "foreign: 6" in result.output
    again = runner.invoke(app, ["repair-vectors", "census", "--file", str(path), "--db", str(db)])
    assert again.exit_code == 2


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


@pytest.mark.parametrize(("script", "db_flag"), [("reembed_bgem3.py", "--db"), ("reembed_bge_m3.py", "--db-path")])
def test_the_old_scripts_refuse_a_real_store(db, tmp_path, script, db_flag):
    before = snapshot(db)
    path = REPO_ROOT / "scripts" / script
    extra = ["--checkpoint-file", str(tmp_path / "checkpoint.json")] if script == "reembed_bgem3.py" else []
    result = subprocess.run(
        [sys.executable, str(path), db_flag, str(db), *extra], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode != 0
    assert "refusing to write BAAI/bge-m3 vectors" in result.stderr
    assert snapshot(db) == before


@pytest.mark.embedding_model
def test_the_reference_direction_belongs_to_the_indexing_model():
    from brainlayer.embeddings import EmbeddingModel

    vectors = np.array(EmbeddingModel(device="cpu").embed_texts(REFERENCE_SENTENCES), np.float32)
    assert _unit(vectors.mean(axis=0)) @ vector_repair.reference_direction() > 0.99
    assert vector_repair.float_scores(vectors).min() > 2 * vector_repair.FLOAT_CUT
