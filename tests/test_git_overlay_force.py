"""Synthetic forced replay and interaction ownership checks."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def overlay(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    import brainlayer
    from brainlayer.pipeline import git_overlay
    from brainlayer.vector_store import VectorStore

    source = Path(__file__).resolve().parents[1] / "src" / "brainlayer"
    assert Path(brainlayer.__file__).resolve().parent == source
    assert Path(git_overlay.__file__).resolve().parent == source / "pipeline"
    monkeypatch.setattr(git_overlay, "slug_to_path", lambda slug: None)
    project = Path.home() / ".claude" / "projects" / "invented"
    project.mkdir(parents=True)
    path = project / "sample.jsonl"

    def write_actions(count):
        edit = {"type": "tool_use", "name": "Edit", "input": {"file_path": "toy.py"}}
        record = {"type": "assistant", "timestamp": "2026-01-01T00:00:00Z", "message": {"content": [edit] * count}}
        path.write_text(json.dumps(record) + "\n")

    store = VectorStore(tmp_path / "overlay.db")
    try:
        yield store, write_actions, git_overlay.run_git_overlay
    finally:
        store.close()


def test_force_preserves_repeated_edits_and_adds_only_new_actions(overlay):
    store, write_actions, run = overlay
    write_actions(2)
    assert run(store) == {"sessions_processed": 1, "file_interactions_added": 2}
    assert store.get_git_overlay_stats()["file_interactions"] == 2
    assert run(store)["sessions_processed"] == 0
    first = run(store, force=True)
    assert store.get_git_overlay_stats()["file_interactions"] == 2
    assert first["file_interactions_added"] == 0
    assert run(store, force=True)["file_interactions_added"] == 0
    write_actions(3)
    assert run(store, force=True)["file_interactions_added"] == 1
    assert store.get_git_overlay_stats()["file_interactions"] == 3


def test_identical_unlinked_edit_counts_as_coverage_even_after_project_rename(overlay):
    store, write_actions, run = overlay
    write_actions(1)
    assert run(store)["file_interactions_added"] == 1
    original = list(store.conn.execute("SELECT * FROM file_interactions"))
    action = dict(zip(("file_path", "timestamp", "session_id", "action", "chunk_id", "project"), original[0][1:]))
    assert store.store_file_interactions([action]) == 1
    rows = list(store.conn.execute("SELECT * FROM file_interactions ORDER BY id"))
    assert rows[0][1:] == rows[1][1:]
    # Historical surplus stays intact. There is no origin field, so both rows count.
    assert run(store, force=True)["file_interactions_added"] == 0
    write_actions(2)
    projects = Path.home() / ".claude" / "projects"
    (projects / "invented").rename(projects / "renamed")
    assert run(store, force=True)["file_interactions_added"] == 0
    assert list(store.conn.execute("SELECT * FROM file_interactions ORDER BY id")) == rows
    assert store.store_file_interactions([dict(action, session_id="other", chunk_id="linked")]) == 1
    before = list(store.conn.execute("SELECT * FROM file_interactions ORDER BY id"))
    transcript = projects / "renamed" / "sample.jsonl"
    with transcript.open("a") as stream:
        stream.write(transcript.read_text())
    assert run(store, force=True)["file_interactions_added"] == 2
    after = list(store.conn.execute("SELECT * FROM file_interactions ORDER BY id"))
    assert after[:3] == before
    assert [row[-1] for row in after[3:]] == ["renamed", "renamed"]
    assert run(store, force=True)["file_interactions_added"] == 0


def test_force_busy_retries_and_continues(overlay, monkeypatch):
    import apsw
    from typer.testing import CliRunner

    from brainlayer import vector_store
    from brainlayer.cli import app
    from brainlayer.pipeline import git_overlay

    store, write_actions, run = overlay
    write_actions(2)
    project = Path.home() / ".claude" / "projects" / "invented"
    (project / "z.jsonl").write_bytes((project / "sample.jsonl").read_bytes())
    context = store.store_session_context
    insert = store.store_file_interactions
    waits = []
    attempts = []

    def sleep(delay):
        assert store.conn.getautocommit()
        waits.append(delay)
        assert len(waits) < 10

    def busy_context(**kwargs):
        context(**kwargs)
        if not waits:
            raise apsw.BusyError("context busy")

    def busy_insert(actions):
        if actions:
            attempts.append(actions[0]["session_id"])
        if actions and (attempts[-1] == "sample" or attempts.count("z") == 1):
            assert len(actions) == 2
            assert insert(actions[:1]) == 1
            raise apsw.exception_for(apsw.SQLITE_BUSY_SNAPSHOT)
        return insert(actions)

    with monkeypatch.context() as patch:
        patch.setattr(git_overlay, "sleep", sleep, raising=False)
        patch.setattr(store, "store_session_context", busy_context)
        patch.setattr(store, "store_file_interactions", busy_insert)
        patch.setattr(vector_store, "VectorStore", lambda path: store)
        patch.setattr(store, "close", lambda: None)
        result = CliRunner().invoke(app, ["git-overlay", "--force"])
        assert result.exit_code == 1
        assert "Unfinished sessions: 1" in result.output
        assert "Sessions: 1" in result.output
        assert "File interactions: 2" in result.output
        assert len(waits) > 1
        assert attempts.count("sample") > 1
        assert attempts.count("z") == 2
    assert store.get_session_context("z")
    assert not store.get_session_context("sample")
    assert store.get_git_overlay_stats()["file_interactions"] == 2
    assert run(store, force=True)["file_interactions_added"] == 2
    assert run(store, force=True)["file_interactions_added"] == 0
    assert store.get_git_overlay_stats()["file_interactions"] == 4


def test_force_rolls_back_partial_additions(overlay, monkeypatch):
    store, write_actions, run = overlay
    write_actions(1)
    assert run(store)["file_interactions_added"] == 1
    write_actions(3)
    insert = store.store_file_interactions

    def fail_after_first(actions):
        assert len(actions) == 2
        assert insert(actions[:1]) == 1
        raise RuntimeError("interrupted import")

    with monkeypatch.context() as patch:
        patch.setattr(store, "store_file_interactions", fail_after_first)
        with pytest.raises(RuntimeError, match="interrupted import"):
            run(store, force=True)
    assert store.get_git_overlay_stats()["file_interactions"] == 1
    assert run(store, force=True)["file_interactions_added"] == 2
