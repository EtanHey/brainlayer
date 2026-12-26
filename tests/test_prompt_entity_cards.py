"""Process tests for the prompt hook's entity-card switch."""

import json
import os
import sqlite3
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "hooks/brainlayer-prompt-search.py"
LOOKUP = "Tell me about Marigold?"
QUESTION = "No, that's wrong. Marigold uses evergreen indexing."


@pytest.fixture
def home(tmp_path):
    with sqlite3.connect(tmp_path / "fixture.db") as conn:
        conn.executescript("""
            CREATE TABLE kg_entities(id, name, entity_type);
            INSERT INTO kg_entities VALUES ('e1', 'Marigold', 'project');
            CREATE TABLE kg_entity_chunks(entity_id, chunk_id, relevance);
            INSERT INTO kg_entity_chunks VALUES ('e1', 'c1', 1);
            CREATE TABLE chunks(id, content, created_at, project, tags, importance);
            INSERT INTO chunks VALUES ('c1', 'Private card', '2026-01-01', NULL, NULL, 1),
                                      ('c2', 'evergreen snippet', '2026-01-02', NULL, NULL, 1);
            CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, content);
            INSERT INTO chunks_fts VALUES ('c2', 'evergreen snippet');
        """)
    (tmp_path / ".config/brainlayer").mkdir(parents=True)
    return tmp_path


def run_hook(home, prompt=LOOKUP, *, knowledge=False, session_id="card-test", **overrides):
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "BRAINLAYER_HOOKS_DISABLED",
            "CLAUDE_NON_INTERACTIVE",
            "BRAINLAYER_HOOKS_LIGHT",
            "BRAINLAYER_ENTITY_CARDS",
            "BRAINLAYER_ENTITY_CARD_LOG",
            "BRAINLAYER_PROMPT_CLASSIFICATION_LOG",
        }
    }
    env.update(HOME=str(home), BRAINLAYER_DB=str(home / "fixture.db"))
    env.update(overrides)
    cmd = [sys.executable]
    if knowledge:
        # Today's classifier always promotes any match to entity_lookup. Exercise
        # the other card site without changing detection, SQLite, or rendering.
        cmd.extend(
            [
                "-c",
                """
import runpy, sys, brainlayer.classify
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
brainlayer.classify.classify_prompt = lambda *args, **kwargs: 'knowledge_question'
runpy.run_path(sys.argv[1], run_name='__main__')
""",
            ]
        )
    # No session dedup file for repeated keyword searches.
    payload = json.dumps({"prompt": prompt, "session_id": "" if knowledge else session_id})
    return subprocess.run([*cmd, str(HOOK)], env=env, input=payload.encode(), capture_output=True, check=True).stdout


def events(home):
    path = home / ".local/share/brainlayer/entity-card-events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("column", ["archived_at", "superseded_by", "aggregated_into"])
def test_card_skips_retired_link_before_limit(home, column):
    with sqlite3.connect(home / "fixture.db") as conn:
        conn.execute(f"ALTER TABLE chunks ADD COLUMN {column} TEXT")
        conn.execute(
            f"UPDATE chunks SET {column} = ? WHERE id = 'c1'", ("2026-01-03" if column == "archived_at" else "c2",)
        )
        conn.execute("INSERT INTO kg_entity_chunks VALUES ('e1', 'c2', 0.8)")

    output = run_hook(home)
    assert b"Private card" not in output
    assert b"evergreen snippet" in output
    assert events(home)[0]["chunk_ids"] == ["c2"]


@pytest.mark.parametrize("prompt", [LOOKUP, "How does evergreen indexing work?"])
def test_missing_override_leaves_default_store_untouched(home, prompt):
    default = home / ".local/share/brainlayer/brainlayer.db"
    default.parent.mkdir(parents=True)
    (home / "fixture.db").rename(default)
    with sqlite3.connect(default) as conn:
        conn.execute(
            "CREATE TABLE injection_events(session_id, query, chunk_ids, token_count, latency_ms, mode, entities_detected)"
        )
    before = default.read_bytes()
    output = run_hook(home, prompt, session_id=sha256(str(home).encode()).hexdigest())
    with sqlite3.connect(default) as conn:
        assert conn.execute("SELECT count(*) FROM injection_events").fetchone() == (0,)
    assert default.read_bytes() == before
    assert not (home / "fixture.db").exists()
    assert b"DB not found" in output and b"Private card" not in output


def test_file_switch_and_override(home):
    flag = home / ".config/brainlayer/entity-cards-off"
    baseline = run_hook(home)
    assert b"[Entity: Marigold" in baseline and b"Private card" in baseline
    flag.write_bytes(b"ignored")
    assert run_hook(home) == b""
    assert run_hook(home, BRAINLAYER_ENTITY_CARDS="unknown") == b""
    assert run_hook(home, BRAINLAYER_ENTITY_CARDS="on") == baseline
    flag.unlink()
    assert run_hook(home) == baseline
    assert run_hook(home, BRAINLAYER_ENTITY_CARDS="off") == b""
    assert [row["state"] for row in events(home)] == ["on", "off", "off", "on", "on", "off"]


def test_record_contains_only_ids_and_metadata(home):
    run_hook(home)
    run_hook(home, "How does evergreen indexing work?", knowledge=True)
    (row,) = events(home)
    assert row.pop("timestamp")
    assert row == dict(
        session_id="card-test",
        prompt_hash=sha256(LOOKUP.encode()).hexdigest(),
        state="on",
        entity_ids=["e1"],
        chunk_ids=["c1"],
    )


def test_failed_flag_check_and_failed_log_write(home):
    flag = home / ".config/brainlayer/entity-cards-off"
    flag.symlink_to(flag)
    assert b"Private card" in run_hook(home, BRAINLAYER_ENTITY_CARD_LOG=str(home))


def test_keyword_and_correction_bytes_unchanged(home):
    shown = run_hook(home, QUESTION, knowledge=True)
    hidden = run_hook(home, QUESTION, knowledge=True, BRAINLAYER_ENTITY_CARDS="off")
    assert shown.startswith(b"[Correction detected:") and b"evergreen snippet" in shown
    assert b"Private card" in shown
    assert hidden == b"".join(
        line for line in shown.splitlines(True) if b"[Entity:" not in line and b"Private card" not in line
    )
    assert [row["chunk_ids"] for row in events(home)] == [["c1"], ["c1"]]


def test_cap_excludes_unshown_chunk_and_leaves_no_placeholder(home):
    with sqlite3.connect(home / "fixture.db") as conn:
        conn.execute("UPDATE chunks SET project = ? WHERE id = 'c1'", ("p" * 620,))
    assert b"[+1 more" in run_hook(home)
    assert run_hook(home, BRAINLAYER_ENTITY_CARDS="off") == b""
    assert [row["chunk_ids"] for row in events(home)] == [[], []]


def test_tilde_override_uses_home(home):
    assert b"Private card" in run_hook(home, BRAINLAYER_DB="~/fixture.db")
