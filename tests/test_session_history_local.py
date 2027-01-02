"""Retained session readers live outside the retired model pipeline."""

import os
import subprocess
import sys
from pathlib import Path


def test_literal_plan_session_prefix(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from brainlayer import cli
    from brainlayer.vector_store import VectorStore

    path = tmp_path / "sessions.db"
    store = VectorStore(path)
    store.conn.execute("INSERT INTO session_context(session_id) VALUES ('ab1')")
    store.close()
    monkeypatch.setattr(cli, "get_db_path", lambda: path)
    result = CliRunner().invoke(cli.app, ["plan-linking", "--session", "a_"])
    assert result.exit_code == 0
    assert "No context" in result.output


def test_literal_session_filename(tmp_path):
    from brainlayer.pipeline.operation_grouping import run_operation_grouping
    from brainlayer.pipeline.session_history import list_sessions_for_enrichment, reconstruct_session
    from brainlayer.vector_store import VectorStore

    store = VectorStore(tmp_path / "sessions.db")
    try:
        store.conn.execute("INSERT INTO session_context(session_id) VALUES ('run_1')")
        store.conn.execute(
            """INSERT INTO chunks(id, content, content_type, source_file, created_at, char_count, metadata)
               VALUES ('other', 'unrelated', 'user_message', 'runX1.jsonl', '2024', 9, '{}')"""
        )
        actual = (
            reconstruct_session(store, "run_1")["message_count"],
            run_operation_grouping(store)["sessions_processed"],
            list_sessions_for_enrichment(store),
        )
        assert actual == (0, 0, [])
        store.conn.execute(
            """INSERT INTO chunks(id, content, content_type, source_file, created_at, char_count, metadata)
               VALUES ('match', 'matching', 'user_message', 'run_1.jsonl', '2026', 8, '{}')"""
        )
        assert list_sessions_for_enrichment(store, since="2025") == [("run_1", "", 1)]
    finally:
        store.close()


def test_session_reconstruction_is_a_local_history_reader():
    from brainlayer.pipeline.session_history import reconstruct_session

    assert reconstruct_session.__module__ == "brainlayer.pipeline.session_history"


def test_session_history_import_does_not_load_a_model_transport(tmp_path):
    root = Path(__file__).resolve().parents[1]
    code = r"""
import builtins, pathlib, sys
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def local_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.startswith(('requests', 'google.genai', 'brainlayer.pipeline.enrichment', 'brainlayer.enrichment_controller')):
        raise AssertionError(f'Historical reader imported transport: {name}')
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = local_import
from brainlayer.pipeline import session_history
assert session_history.reconstruct_session is not None
assert pathlib.Path(session_history.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(root / "src")],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_saved_session_parser_is_a_local_history_helper():
    from brainlayer.pipeline.session_history import parse_session_enrichment

    assert parse_session_enrichment.__module__ == "brainlayer.pipeline.session_history"


def test_saved_session_candidates_are_local_history_reads():
    from brainlayer.pipeline.session_history import list_sessions_for_enrichment

    assert list_sessions_for_enrichment.__module__ == "brainlayer.pipeline.session_history"
