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
