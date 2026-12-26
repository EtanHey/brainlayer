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
