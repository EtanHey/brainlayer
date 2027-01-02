"""Shared merge behavior on a disposable graph."""

import json
import runpy
import sys
from contextlib import closing
from pathlib import Path

import apsw
import pytest

from brainlayer.pipeline.entity_resolution import EntityFactCollision, merge_entities, merge_entities_preserving_links
from brainlayer.vector_store import VectorStore


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.account_home", lambda: tmp_path / "account")
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.live_canonical_db_path", lambda: tmp_path / "canonical.db")
    monkeypatch.setenv("BRAINLAYER_DB", str(tmp_path / "graph.db"))
    with closing(VectorStore(tmp_path / "graph.db")) as store:
        conn = store.conn
        conn.execute("""
            INSERT INTO kg_entities(id, entity_type, name)
            VALUES ('k','topic','Quartz'), ('m','topic','quartz'), ('p','topic','Rock')
        """)
        conn.execute("INSERT INTO kg_entity_chunks(entity_id, chunk_id) VALUES ('m','rejected'), ('m','shared')")
        conn.execute("INSERT INTO kg_relations(id, source_id, target_id, relation_type) VALUES ('r','m','p','uses')")
        store.add_entity_alias("crystal", "m")
        conn.execute("INSERT INTO kg_vec_entities(entity_id, embedding) VALUES ('m', ?)", (bytes(4096),))
        conn.execute("""
            INSERT INTO entity_facts VALUES
            ('m','old',3,'a','b','superseded','new','["rejected","shared"]'),
            ('m','new',2,'c','d','active',NULL,'["shared"]'),
            ('k','other',1,'e','f','active',NULL,'["other"]')
        """)
        yield store


def snapshot(conn):
    return {
        table: sorted(conn.execute(f"SELECT * FROM {table}"), key=repr)
        for table in (
            "kg_entities",
            "kg_entity_chunks",
            "kg_relations",
            "kg_entity_aliases",
            "kg_vec_entities",
            "entity_facts",
        )
    }


def test_transfer(graph):
    conn = graph.conn
    assert conn.getautocommit()
    before = snapshot(conn)["entity_facts"]
    merge_entities(graph, "k", "m")
    assert graph.get_superseded_entity_fact_chunk_ids("k") == {"rejected"}
    assert set(conn.execute("SELECT * FROM entity_facts")) == {("k", *row[1:]) for row in before}
    assert not list(
        conn.execute("SELECT 1 FROM entity_facts f LEFT JOIN kg_entities e ON e.id=f.entity_id WHERE e.id IS NULL")
    )
    assert set(conn.execute("SELECT entity_id, chunk_id FROM kg_entity_chunks")) == {("k", "rejected"), ("k", "shared")}
    assert conn.getautocommit()


def test_repeated_lookup(graph, caplog):
    conn = graph.conn
    conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('k','private claim'), ('m','private claim')")
    before = snapshot(conn)
    changes = conn.total_changes()
    for spelling in ("Quartz", "quartz"):
        assert graph.get_entity_by_name("topic", spelling)["id"] == "m"
        assert snapshot(conn) == before
        assert conn.total_changes() == changes
    assert caplog.messages == ["Skipping entity merge 'm' <- 'k'"] * 2
    conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('t','topic','QUARTZ')")
    assert graph.get_entity_by_name("topic", "Quartz")["id"] == "m"
    assert snapshot(conn)["kg_entities"] == before["kg_entities"]
    assert snapshot(conn)["entity_facts"] == before["entity_facts"]
    assert conn.execute("SELECT entity_id FROM kg_entity_aliases WHERE alias='QUARTZ'").fetchone() == ("m",)


@pytest.mark.parametrize("failure", ["identical", "conflicting", "late"])
def test_atomic_failure(graph, failure):
    conn = graph.conn
    if failure == "late":
        conn.execute("""
            CREATE TRIGGER fail_last BEFORE DELETE ON kg_entities
            WHEN OLD.id = 'm' AND EXISTS (SELECT 1 FROM entity_facts WHERE entity_id='k' AND fact_text='old')
            BEGIN SELECT RAISE(ABORT, 'late failure'); END
        """)
    elif failure == "identical":
        conn.execute("""INSERT INTO entity_facts
            SELECT 'k', fact_text, frequency, first_seen, last_seen, status, superseded_by, provenance_chunk_ids
            FROM entity_facts WHERE entity_id='m' AND fact_text='old'""")
    else:
        conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('k','old')")
    before = snapshot(conn)
    error = apsw.ConstraintError if failure == "late" else EntityFactCollision
    with pytest.raises(
        error, match="late failure" if failure == "late" else "Cannot merge 'm' into 'k'. Shared facts: 1"
    ):
        merge_entities(graph, "k", "m")
    assert conn.getautocommit()
    assert snapshot(conn) == before


def test_merge_keeps_the_cause_when_sqlite_ended_the_transaction(graph):
    before = snapshot(graph.conn)
    graph.conn.execute(
        "CREATE TEMP TRIGGER stop BEFORE DELETE ON main.kg_entities BEGIN SELECT RAISE(ROLLBACK, 'stopped here'); END"
    )
    with pytest.raises(apsw.ConstraintError, match="stopped here"):
        merge_entities(graph, "k", "m")
    assert snapshot(graph.conn) == before
    assert graph.conn.getautocommit()


def test_failed_rollback_is_raised_while_the_half_merge_is_open(graph):
    conn = graph.conn
    before = snapshot(conn)
    conn.execute(
        "CREATE TEMP TRIGGER stop BEFORE DELETE ON main.kg_entities BEGIN SELECT RAISE(ABORT, 'stopped here'); END"
    )
    conn.execute("BEGIN")
    conn.authorizer = lambda action, first, *_: (
        apsw.SQLITE_DENY if action == apsw.SQLITE_SAVEPOINT and first == "ROLLBACK" else apsw.SQLITE_OK
    )
    with pytest.raises(apsw.AuthError) as caught:
        merge_entities(graph, "k", "m")
    conn.authorizer = None
    assert "stopped here" in str(caught.value.__context__)
    assert conn.in_transaction and snapshot(conn) != before
    conn.execute("ROLLBACK")
    assert snapshot(conn) == before


def test_nested_merge_leaves_caller_in_control(graph):
    conn = graph.conn
    original = snapshot(conn)
    conn.execute("BEGIN")
    try:
        conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('k','new')")
        before = snapshot(conn)
        with pytest.raises(EntityFactCollision):
            merge_entities(graph, "k", "m")
        assert snapshot(conn) == before
        conn.execute("DELETE FROM entity_facts WHERE entity_id='k' AND fact_text='new'")
        conn.execute("UPDATE kg_entities SET name='fresh' WHERE id='m'")
        merge_entities(graph, "k", "m")
        assert conn.execute("SELECT entity_id FROM kg_entity_aliases WHERE alias='fresh'").fetchone() == ("k",)
        assert not conn.getautocommit()
    finally:
        conn.execute("ROLLBACK")
    assert snapshot(conn) == original


def test_no_op_and_missing_survivor(graph):
    before = snapshot(graph.conn)
    assert not any(merge_entities_preserving_links(graph, "k", "k").values())
    assert not any(merge_entities_preserving_links(graph, "k", "missing").values())
    with pytest.raises(ValueError, match="Missing merge survivor"):
        merge_entities(graph, "missing", "m")
    assert snapshot(graph.conn) == before


def test_lookup_propagates_unrelated_constraint(graph):
    graph.conn.execute("""
        CREATE TRIGGER refuse BEFORE DELETE ON kg_entities
        BEGIN SELECT RAISE(ABORT, 'unrelated'); END
    """)
    before = snapshot(graph.conn)
    with pytest.raises(apsw.ConstraintError, match="unrelated"):
        graph.get_entity_by_name("topic", "Quartz")
    assert snapshot(graph.conn) == before


def test_dedup_cli_keeps_prior_merge(graph, tmp_path, monkeypatch, capsys):
    conn = graph.conn
    conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('t','topic','QUARTZ')")
    conn.execute("INSERT INTO kg_entity_chunks(entity_id, chunk_id) VALUES ('t','first')")
    conn.execute("""
        INSERT INTO entity_facts(entity_id, fact_text)
        VALUES ('m','private claim'), ('k','private claim'), ('m','second claim'), ('k','second claim')
    """)
    before = snapshot(conn)["entity_facts"]
    script = Path(__file__).resolve().parents[1] / "scripts/dedup_entities.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--db", str(tmp_path / "graph.db"), "--no-backup"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert output.err == "Cannot merge 'k' into 'm'. Shared facts: 2\n"
    assert "claim" not in output.out
    report = json.loads(output.out.split("REPORT:\n")[1])
    assert report["entities_removed"] == 1
    assert report["after"]["entities"] == 3
    assert [pair["orphan_id"] for pair in report["merges"]] == ["t"]
    assert report["refusal"] == output.err.strip()
    assert snapshot(conn)["entity_facts"] == before
    assert set(conn.execute("SELECT id FROM kg_entities")) == {("m",), ("k",), ("p",)}
    assert conn.execute("SELECT entity_id FROM kg_entity_chunks WHERE chunk_id='first'").fetchone() == ("m",)


@pytest.mark.parametrize("apply", [False, True])
def test_mapping_cli_refuses_in_preview(graph, tmp_path, monkeypatch, capsys, apply):
    graph.conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('k','old')")
    before = snapshot(graph.conn)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps([{"canonical": {"id": "k"}, "sources": ["m"]}]))
    script = Path(__file__).resolve().parents[1] / "scripts/kg_entity_dedup.py"
    args = [str(script), "--db", str(tmp_path / "graph.db"), "--mapping", str(mapping), "--skip-path-purge"]
    monkeypatch.setattr(sys, "argv", args + (["--apply"] if apply else []))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 1
    output = capsys.readouterr()
    assert output.err == "Cannot merge 'm' into 'k'. Shared facts: 1\n"
    assert "old" not in output.out
    assert snapshot(graph.conn) == before
