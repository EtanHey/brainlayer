"""Exercise the cleanup entry point only against a disposable graph."""

import runpy
import sys
from contextlib import closing
from pathlib import Path

import apsw
import pytest

import brainlayer
from brainlayer.paths import get_db_path
from brainlayer.vector_store import VectorStore
from scripts.kg_dedup import cleanup_kg

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/kg_dedup.py"


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.account_home", lambda: tmp_path / "account")
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.live_canonical_db_path", lambda: tmp_path / "canonical.db")
    assert Path(brainlayer.__file__).resolve().parent == ROOT / "src/brainlayer"
    path = tmp_path / "invented.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(path))
    assert get_db_path() == path
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with closing(VectorStore(path)) as store:
        conn = store.conn
        conn.executemany(
            "INSERT INTO kg_entities(id, entity_type, name, canonical_name, updated_at) VALUES (?, ?, ?, 'original', 'old')",
            [("a", "technology", "iOS"), ("b", "technology", "ios"), ("c", "topic", "Example")],
        )
        conn.execute("INSERT INTO kg_entity_chunks(entity_id, chunk_id) VALUES ('b', 'chunk')")
        conn.execute("INSERT INTO kg_relations(id, source_id, target_id, relation_type) VALUES ('r','b','c','uses')")
        store.add_entity_alias("sample", "b")
        conn.execute("INSERT INTO kg_vec_entities(entity_id, embedding) VALUES ('b', ?)", (bytes(4096),))
    return path


def snapshot(path):
    with closing(VectorStore(path, readonly=True)) as store:
        tables = store.conn.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND (name GLOB 'kg_*' OR name='entity_facts')"
        )
        return {name: sorted(store.conn.execute(f'SELECT * FROM "{name}"'), key=repr) for (name,) in tables}


def test_default_preview(graph, capsys):
    before = snapshot(graph)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before
    output = capsys.readouterr().out
    assert "NOT DELETED, needs --delete technology:iOS" in output
    assert "ios" in output and "Current KG (unchanged)" in output
    assert "DELETE (false positive)" not in output


def test_named_preview(graph, capsys):
    before = snapshot(graph)
    sys.argv.extend(["--delete", "technology:iOS"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before
    output = capsys.readouterr().out
    assert "iOS → ios" in output
    assert "DELETE (false positive)" in output


def test_missing_preview(graph, monkeypatch):
    missing = graph.with_name("missing.db")
    monkeypatch.setenv("BRAINLAYER_DB", str(missing))
    with pytest.raises(apsw.CantOpenError):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert not missing.exists()


def test_invalid_choices(graph, monkeypatch, capsys):
    before = snapshot(graph)
    monkeypatch.setattr(brainlayer.vector_store, "VectorStore", lambda *a, **kw: pytest.fail("opened store"))
    for bad in ("technology:*", "iOS", "topic:Example", "technology:ios", ""):
        sys.argv[:] = [str(SCRIPT), "--execute", "--delete", "technology:iOS", "--delete", bad]
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        assert error.value.code == 2
        assert "invalid choice" in capsys.readouterr().err
    assert snapshot(graph) == before


def test_single_match(graph):
    with closing(VectorStore(graph)) as store:
        store.conn.execute("DELETE FROM kg_entities WHERE id='a'")
    before = snapshot(graph)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before


def test_direct_preview(graph):
    before = snapshot(graph)
    with closing(VectorStore(graph)) as store:
        changes = store.conn.total_changes()
        cleanup_kg(store)
        assert store.conn.total_changes() == changes
    assert snapshot(graph) == before


def test_execute_skips_unselected(graph, capsys):
    before = snapshot(graph)
    sys.argv.append("--execute")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before
    assert "NOT DELETED, needs --delete technology:iOS" in capsys.readouterr().out


def test_execute(graph):
    with closing(VectorStore(graph)) as store:
        store.conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('d','company','Claude')")
    sys.argv.extend(["--execute", "--delete", "technology:iOS", "--delete", "company:Claude"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    after = snapshot(graph)
    assert [row[0] for row in after["kg_entities"]] == ["c"]
    for table in ("kg_entity_chunks", "kg_entity_aliases", "kg_relations", "kg_vec_entities"):
        assert not after[table]


def test_execute_rolls_back(graph):
    with closing(VectorStore(graph)) as store:
        store.conn.execute("""
            CREATE TRIGGER stop_cleanup BEFORE DELETE ON kg_entities
            WHEN OLD.id='b' AND NOT EXISTS (SELECT 1 FROM kg_entities WHERE id='a')
            BEGIN SELECT RAISE(ABORT, 'after merge'); END
        """)
    before = snapshot(graph)
    sys.argv.extend(["--execute", "--delete", "technology:iOS"])
    with pytest.raises(apsw.ConstraintError, match="after merge"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before


def test_facts_block_named_delete(graph):
    with closing(VectorStore(graph)) as store:
        store.conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('a', 'protected')")
    before = snapshot(graph)
    sys.argv.extend(["--execute", "--delete", "technology:iOS"])
    with pytest.raises(ValueError, match="entity_facts"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert snapshot(graph) == before


@pytest.mark.parametrize("collision", [False, True])
def test_merge_facts(graph, collision, capsys):
    with closing(VectorStore(graph)) as store:
        store.conn.executemany(
            "INSERT INTO kg_entities(id, entity_type, name) VALUES (?,?,?)",
            [("k", "person", "Etan Heyman"), ("m", "person", "etanheyman"), ("g", "person", "ClaudeGolem")],
        )
        store.conn.execute("""
            INSERT INTO entity_facts(entity_id, fact_text, status, superseded_by, provenance_chunk_ids)
            VALUES ('m','old','superseded','new','["source"]'), ('m','new','active',NULL,'[]')
        """)
        if collision:
            store.conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('k','old')")
    before = snapshot(graph)
    sys.argv.append("--execute")
    if collision:
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        assert exit_info.value.code == 1
        output = capsys.readouterr()
        assert output.err == "Cannot merge 'm' into 'k'. Shared facts: 1\n"
        assert "old" not in output.out
        assert snapshot(graph) == before
        return
    sys.argv.pop()
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "ALIAS: etanheyman →" not in capsys.readouterr().out
    sys.argv.append("--execute")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    after = snapshot(graph)
    assert after["entity_facts"] == [("k", *row[1:]) for row in before["entity_facts"]]
    assert {row[0]: row[1] for row in after["kg_entities"]} == {
        "a": "technology",
        "b": "technology",
        "c": "topic",
        "k": "person",
        "g": "golem",
    }
    assert any(row[:2] == ("Etan", "k") for row in after["kg_entity_aliases"])


def test_case_merge_moves_facts(graph):
    with closing(VectorStore(graph)) as store:
        store.conn.execute("""
            INSERT INTO kg_entities(id, entity_type, name)
            VALUES ('winner','technology','Bun'), ('loser','technology','bun')
        """)
        store.conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('loser','kept')")
    sys.argv.append("--execute")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    after = snapshot(graph)
    assert after["entity_facts"][0][:2] == ("winner", "kept")
    assert {row[0] for row in after["kg_entities"]} == {"a", "b", "c", "winner"}
