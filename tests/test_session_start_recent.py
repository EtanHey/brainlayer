"""SessionStart against an invented, FTS-enabled store."""

import importlib.util
import io
import json
import sqlite3
import sys
from pathlib import Path

import pytest


@pytest.fixture
def card(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "start", Path(__file__).parents[1] / "hooks/brainlayer-session-start.py"
    )
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    db = tmp_path / "store.db"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE chunks(id TEXT, content TEXT, importance REAL, created_at TEXT, project TEXT,
                source TEXT, content_type TEXT, tags TEXT, source_class TEXT, archived_at TEXT, superseded_by TEXT,
                metadata TEXT);
            CREATE INDEX idx_chunks_source ON chunks(source);
            CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, content, tags);
        """)
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setattr(hook, "load_scoped_projects", lambda: {})
    monkeypatch.setattr(hook, "canonical_workspace_path", lambda cwd, **kw: cwd)
    monkeypatch.setitem(sys.modules, "dedup_coordination", None)

    def add(content, age=1, source="mcp", project="orchard", kind="user_message", tags=(), **extra):
        with sqlite3.connect(db) as conn:
            key = str(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
            conn.execute(
                """INSERT INTO chunks(id, content, created_at, project, source, content_type, tags)
                VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%SZ','now',?), ?, ?, ?, ?)""",
                (key, content, f"-{age} days", project, source, kind, json.dumps(tags)),
            )
            for column, value in extra.items():
                conn.execute(f"UPDATE chunks SET {column}=? WHERE id=?", (value, key))
            conn.execute("INSERT INTO chunks_fts VALUES (?, ?, '')", (key, content))

    def render(light=False):
        monkeypatch.setenv("BRAINLAYER_HOOKS_LIGHT", str(int(light)))
        monkeypatch.setattr(sys, "stdin", io.StringIO('{"cwd":"/orchard","session_id":"fake"}'))
        with pytest.raises(SystemExit) as exc:
            hook.main()
        assert exc.value.code == 0
        return capsys.readouterr().out

    return add, render


def test_saved_notes_beat_old_keyword_hits(card):
    add, render = card
    add("orchard merged", 100, "realtime_watcher")
    add("orchard decision", 0, "claude_code")
    add("orchard milestone", project="other")
    add("Keep the gate closed.", tags=["decision"])
    add("  KEEP  the gate closed. ", 2, "manual")
    add("לשמור על הסדר", 3, "manual", kind="correction")
    out = render()
    assert "Keep the gate closed." in out and "1 day ago" in out
    assert "לשמור על הסדר" in out and "3 days ago" in out
    assert out.count("- [") == 2


def test_no_recent_context(card):
    add, render = card
    add("orchard decision", 15)
    add("orchard merged", superseded_by="next")
    add("orchard milestone", archived_at="yesterday")
    add("orchard shipped", source_class="desktop")
    add("orchard decided", metadata='{"benchmark_label":"fake"}')
    assert render() == ""


def test_light_prefers_same_day_decisions(card):
    add, render = card
    add("First ruling", tags=["ruling"])
    add("Second correction", source="manual", kind="correction")
    for i in range(6):
        add(f"Progress {i}")
    out = render(light=True)
    assert "First ruling" in out and "Second correction" in out and "Progress" not in out
    assert render().count("- [") == 5


def test_word_boundary(card):
    add, render = card
    add("Use the short name " + "z" * 300)
    out = render()
    assert "Use the short name" in out and "zzz" not in out


def test_newer_days_win_and_replays_count(card):
    add, render = card
    add("Previous ruling", age=5, tags=["ruling"])
    add("Next step", age=2, source="pending")
    add("Latest finding", age=0, source="fallback-replay")
    out = render(light=True)
    assert out.index("Latest finding") < out.index("Next step")
    assert "Previous ruling" not in out


def test_replay_does_not_hide_recent_decision(card):
    add, render = card
    add("Let the write finish before the next read starts so a retry sees the new data.")
    add("Backdated replay", age=90)
    assert "a retry sees the new data." in render()


def test_shared_card_budget(card):
    add, render = card
    for i in range(5):
        add(f"Rule {i} " + "keep all files in one place " * 15)
    out = render()
    assert out.count("- [") == 3
    assert all(len(line.split()) > 40 for line in out.splitlines()[1:])
