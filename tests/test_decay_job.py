"""Decay must respect archives committed after batch selection."""

import pytest

from brainlayer import decay_job
from brainlayer.dedupe import merge_duplicate_chunk
from brainlayer.vector_store import VectorStore


@pytest.mark.parametrize("dry_run", [False, True])
def test_decay_skips_notes_archived_between_selection_and_scoring(tmp_path, monkeypatch, dry_run):
    store = VectorStore(tmp_path / "decay.db")
    try:
        created = "2026-01-01T00:00:00+00:00"
        store.conn.executemany(
            """INSERT INTO chunks(id, content, metadata, source_file, created_at, decay_score)
               VALUES (?, 'Garden notes', '{}', 'fixture', ?, 1.0)""",
            [(key, created) for key in ("archived", "duplicate", "ordinary")],
        )
        configure = decay_job.configure_writer_wal_policy
        saved = []

        def archived_notes():
            return list(
                store.conn.execute(
                    """SELECT id, archived_at, superseded_by, decay_score FROM chunks
                   WHERE id IN ('archived', 'duplicate') ORDER BY id"""
                )
            )

        def before_statement(cursor, sql, bindings):
            if "WITH batch AS" in sql and not saved:
                assert store.archive_chunk("archived")
                merge_duplicate_chunk(
                    store.conn,
                    canonical_id="ordinary",
                    duplicate_id="duplicate",
                    incoming={"id": "duplicate", "content": "Garden notes", "created_at": created},
                    mechanism="sha256",
                    hamming_distance_value=0,
                    archive_existing_duplicate=True,
                )
                saved.extend(archived_notes())
            return True

        def install_trace(connection):
            configure(connection)
            connection.exec_trace = before_statement

        monkeypatch.setattr(decay_job, "configure_writer_wal_policy", install_trace)
        stats = decay_job.run_decay_job(store.db_path, now=1769817600, dry_run=dry_run)

        assert len(saved) == 2 and all(row[1] for row in saved)
        assert saved[1][2] == "ordinary"
        assert archived_notes() == saved
        assert stats["rows_processed"] == 1
        assert stats["archived_rows"] == 0
        assert 0 < stats["average_decay"] < 1
        score = store.conn.execute("SELECT decay_score FROM chunks WHERE id = 'ordinary'").fetchone()[0]
        assert score == (1.0 if dry_run else stats["average_decay"])
    finally:
        store.close()


@pytest.mark.parametrize("batch_size", [0, -1])
@pytest.mark.parametrize("entry", ["direct", "script", "cli"])
def test_invalid_batch_size_fails_before_opening_database(tmp_path, monkeypatch, capsys, batch_size, entry):
    import runpy
    import sys
    from pathlib import Path

    from typer.testing import CliRunner

    from brainlayer.cli import app

    path = tmp_path / "unopened.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(path))
    message = "batch size must be at least 1"
    if entry == "direct":
        with pytest.raises(ValueError, match=message):
            decay_job.run_decay_job(path, batch_size=batch_size)
    elif entry == "script":
        script = Path(__file__).resolve().parents[1] / "scripts" / "run_decay_job.py"
        monkeypatch.setattr(sys, "argv", [str(script), "--batch-size", str(batch_size)])
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(script), run_name="__main__")
        assert error.value.code == 1
        assert message in capsys.readouterr().err
    else:
        result = CliRunner().invoke(app, ["decay", "--batch-size", str(batch_size)])
        assert result.exit_code == 1
        assert message in result.output
    assert not path.exists()


def test_single_row_batches_process_every_note(tmp_path):
    store = VectorStore(tmp_path / "decay.db")
    try:
        store.conn.executemany(
            "INSERT INTO chunks(id, content, metadata, source_file) VALUES (?, 'Garden notes', '{}', 'fixture')",
            [("one",), ("two",)],
        )
        assert decay_job.run_decay_job(store.db_path, batch_size=1)["rows_processed"] == 2
    finally:
        store.close()
