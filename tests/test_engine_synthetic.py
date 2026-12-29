"""Exercise engine queries with known rows, independent of the operator's history."""

from datetime import datetime, timedelta

import pytest

from brainlayer.engine import recall, sessions
from brainlayer.vector_store import VectorStore


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    # A private writer directory needs no process-table lookup for its sole writer.
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "writers"))
    monkeypatch.setattr(VectorStore, "_pid_start_time", staticmethod(lambda pid: "12345"))
    monkeypatch.setattr(VectorStore, "_pid_is_alive", staticmethod(lambda pid: True))
    with VectorStore(tmp_path / "engine.db") as db:
        yield db


@pytest.fixture
def recent_sessions(store):
    now = datetime.now()
    rows = [("third", "fern", 3), ("first", "pine", 1), ("fourth", "pine", 4), ("second", "fern", 2)]
    store.conn.executemany(
        "INSERT INTO session_context(session_id, project, started_at) VALUES (?, ?, ?)",
        [(sid, project, (now - timedelta(hours=hours)).isoformat()) for sid, project, hours in rows],
    )
    return store


def test_sessions_full_order(recent_sessions):
    result = sessions(recent_sessions)
    assert [session.session_id for session in result] == ["first", "second", "third", "fourth"]


def test_sessions_exact_project(recent_sessions):
    result = sessions(recent_sessions, project="pine")
    assert {(session.session_id, session.project) for session in result} == {("first", "pine"), ("fourth", "pine")}


def test_recall_known_interaction(store):
    path = "src/fern.py"
    store.conn.execute(
        "INSERT INTO file_interactions(file_path, timestamp, session_id, action, project) VALUES (?, ?, ?, ?, ?)",
        (path, "2026-01-01T12:00:00Z", "fern-edit", "edit", "fern"),
    )
    result = recall(store, file_path=path)
    assert result.target == path
    assert [(row["file_path"], row["session_id"], row["action"]) for row in result.file_history] == [
        (path, "fern-edit", "edit")
    ]
