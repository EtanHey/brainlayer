"""Persistent graph invariants for scripts/kg_cleanup.py."""

import sys
from pathlib import Path

import apsw
import pytest


@pytest.fixture
def graph(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    import brainlayer
    from scripts import kg_cleanup

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve() == root / "src/brainlayer/__init__.py"
    assert Path(kg_cleanup.__file__).resolve() == root / "scripts/kg_cleanup.py"
    db = tmp_path / "graph.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    assert kg_cleanup.get_db_path() == db
    with kg_cleanup.VectorStore(db) as store:
        store.conn.execute("""
            INSERT INTO kg_entities(id, entity_type, name) VALUES
                ('old', 'company', 'Figma'), ('new', 'technology', 'Figma'), ('p', 'project', 'Pebble');
            INSERT INTO chunks(id, content, metadata, source_file) VALUES
                ('a', 'first', '{}', 'sample'), ('b', 'second', '{}', 'sample');
            INSERT INTO kg_entity_chunks(entity_id, chunk_id, context) VALUES
                ('old', 'a', 'unique'), ('old', 'b', 'shared'), ('new', 'b', 'existing');
            INSERT INTO kg_relations(id, source_id, target_id, relation_type, fact) VALUES
                ('out', 'old', 'p', 'related_to', 'first fact'),
                ('in', 'p', 'old', 'related_to', 'second fact'),
                ('collision', 'new', 'p', 'related_to', 'third fact');
        """)
    return kg_cleanup, db


def snapshot(conn):
    return {
        table: list(conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2"))
        for table in ("kg_entities", "chunks", "kg_entity_chunks", "kg_relations")
    }


def test_distinct_relation_facts_preserve_graph(graph, caplog):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        before = snapshot(store.conn)
        assert cleanup.fix_entity_types(store, dry_run=False) == 0
    assert any("Figma" in message and "fact" in message.lower() and "--apply" in message for message in caplog.messages)
    with cleanup.VectorStore(db, readonly=True) as reopened:
        assert snapshot(reopened.conn) == before


def test_dry_run_then_apply_without_conflict(graph, monkeypatch):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        store.conn.execute("UPDATE kg_entity_chunks SET relevance = 0.5 WHERE entity_id = 'old' AND chunk_id = 'b'")
        before = snapshot(store.conn)
    monkeypatch.setattr(sys, "argv", ["kg_cleanup.py"])
    cleanup.main()
    with cleanup.VectorStore(db, readonly=True) as reopened:
        assert snapshot(reopened.conn) == before

    monkeypatch.setattr(sys, "argv", ["kg_cleanup.py", "--apply"])
    cleanup.main()
    with cleanup.VectorStore(db, readonly=True) as reopened:
        conn = reopened.conn
        assert list(conn.execute("SELECT id FROM kg_entities ORDER BY id")) == [("new",), ("p",)]
        assert list(conn.execute("SELECT entity_id, chunk_id, context FROM kg_entity_chunks ORDER BY chunk_id")) == [
            ("new", "a", "unique"),
            ("new", "b", "existing"),
        ]
        assert list(conn.execute("SELECT source_id, target_id, fact FROM kg_relations ORDER BY id")) == [
            ("p", "new", "second fact"),
            ("new", "p", "first fact"),
        ]


def test_incoming_conflict_and_retry_respect_caller_transaction(graph):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        conn = store.conn
        original = snapshot(conn)
        conn.execute("BEGIN")
        conn.execute("UPDATE kg_relations SET source_id = 'p', target_id = 'new' WHERE id = 'collision'")
        pending = snapshot(conn)
        assert cleanup.fix_entity_types(store, dry_run=False) == 0
        assert conn.in_transaction
        assert snapshot(conn) == pending
        conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        assert cleanup.fix_entity_types(store, dry_run=False) == 1
        assert conn.in_transaction
        assert not list(conn.execute("SELECT id FROM kg_entities WHERE id = 'old'"))
        conn.execute("ROLLBACK")
        assert snapshot(conn) == original


@pytest.fixture
def evidence_graph(graph):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("""
            INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('Design board', 'old');
            INSERT INTO entity_facts(entity_id, fact_text, frequency) VALUES ('old', 'Has layers', 7);
            INSERT INTO kg_vec_entities(entity_id, embedding) VALUES
                ('old', zeroblob(4096)), ('new', zeroblob(4096));
            UPDATE kg_entity_chunks SET relevance = 0.2 WHERE entity_id = 'new';
            UPDATE kg_entity_chunks SET mention_type = 'explicit' WHERE entity_id = 'old';
            UPDATE kg_relations SET user_verified = 1 WHERE id IN ('in', 'out');
        """)
    return graph


def evidence_snapshot(conn):
    return snapshot(conn) | {
        table: list(conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2"))
        for table in ("kg_entity_aliases", "entity_facts", "kg_vec_entities")
    }


def test_apply_propagates_late_failure_and_restores_graph(evidence_graph, monkeypatch):
    cleanup, db = evidence_graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("""
            UPDATE kg_relations SET fact = NULL WHERE id = 'collision';
            CREATE TRIGGER fail_after_transfer BEFORE DELETE ON kg_entities
            WHEN OLD.id = 'old' AND EXISTS (SELECT 1 FROM entity_facts WHERE entity_id = 'new')
            BEGIN
                SELECT RAISE(ABORT, 'failed after transfer');
            END;
        """)
        before = evidence_snapshot(store.conn)
    monkeypatch.setattr(sys, "argv", ["kg_cleanup.py", "--apply"])
    with pytest.raises(apsw.ConstraintError, match="failed after transfer"):
        cleanup.main()
    with cleanup.VectorStore(db, readonly=True) as reopened:
        assert evidence_snapshot(reopened.conn) == before


def test_apply_merges_duplicate_edges_and_reaches_next_entity(evidence_graph, monkeypatch):
    cleanup, db = evidence_graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("""
            UPDATE kg_relations SET fact = NULL WHERE id = 'collision';
            INSERT INTO kg_relations(id, source_id, target_id, relation_type)
                VALUES ('reverse', 'p', 'new', 'related_to');
            INSERT INTO kg_entities(id, entity_type, name) VALUES ('later', 'company', 'Linear');
        """)
    monkeypatch.setattr(sys, "argv", ["kg_cleanup.py", "--apply"])
    cleanup.main()
    with cleanup.VectorStore(db, readonly=True) as reopened:
        conn = reopened.conn
        assert list(conn.execute("SELECT id, entity_type FROM kg_entities ORDER BY id")) == [
            ("later", "technology"),
            ("new", "technology"),
            ("p", "project"),
        ]
        assert list(conn.execute("SELECT source_id, target_id, fact, user_verified FROM kg_relations ORDER BY 1")) == [
            ("new", "p", "first fact", 1),
            ("p", "new", "second fact", 1),
        ]


def test_merge_moves_owned_evidence_without_relation_conflict(evidence_graph):
    cleanup, db = evidence_graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        assert cleanup.fix_entity_types(store, dry_run=False) == 1
    with cleanup.VectorStore(db, readonly=True) as reopened:
        conn = reopened.conn
        ownership = {
            "aliases": list(conn.execute("SELECT entity_id FROM kg_entity_aliases WHERE alias = 'Design board'")),
            "facts": list(conn.execute("SELECT entity_id, fact_text, frequency FROM entity_facts")),
            "vectors": list(conn.execute("SELECT entity_id FROM kg_vec_entities")),
        }
        assert ownership == {"aliases": [("new",)], "facts": [("new", "Has layers", 7)], "vectors": [("new",)]}
        assert list(
            conn.execute(
                "SELECT entity_id, chunk_id, context, relevance, mention_type FROM kg_entity_chunks ORDER BY 2"
            )
        ) == [("new", "a", "unique", 1.0, "explicit"), ("new", "b", "shared", 1.0, "explicit")]


def test_shared_fact_skips_only_affected_merge(evidence_graph, caplog):
    cleanup, db = evidence_graph
    with cleanup.VectorStore(db) as store:
        conn = store.conn
        conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        conn.execute("INSERT INTO entity_facts(entity_id, fact_text, frequency) VALUES ('new', 'Has layers', 2)")
        before = evidence_snapshot(conn)
        conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('later', 'company', 'Linear')")
        caplog.set_level("INFO", logger=cleanup.logger.name)
        assert cleanup.fix_entity_types(store, dry_run=False) == 1
    with cleanup.VectorStore(db, readonly=True) as reopened:
        after = evidence_snapshot(reopened.conn)
        assert [row[:2] for row in after["kg_entities"] if row[0] == "later"] == [("later", "technology")]
        after["kg_entities"] = [row for row in after["kg_entities"] if row[0] != "later"]
        assert after == before
    assert any("Figma" in message and "fact" in message.lower() for message in caplog.messages)
    assert not any("Merged Figma" in message for message in caplog.messages)


@pytest.mark.parametrize("caller_transaction", [False, True])
def test_late_database_error_rolls_back_all_evidence(evidence_graph, caller_transaction):
    cleanup, db = evidence_graph
    with cleanup.VectorStore(db) as store:
        conn = store.conn
        conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        conn.execute("""
            CREATE TEMP TRIGGER fail_final_delete BEFORE DELETE ON kg_entities
            WHEN OLD.id = 'old' AND EXISTS (SELECT 1 FROM kg_entity_chunks WHERE entity_id = 'new' AND chunk_id = 'a')
            BEGIN
                SELECT RAISE(ABORT, 'synthetic late failure');
            END;
        """)
        original = evidence_snapshot(conn)
        if caller_transaction:
            conn.execute("BEGIN")
            conn.execute("UPDATE entity_facts SET frequency = 9 WHERE entity_id = 'old'")
        pending = evidence_snapshot(conn)
        with pytest.raises(apsw.ConstraintError, match="synthetic late failure"):
            cleanup.fix_entity_types(store, dry_run=False)
        assert conn.in_transaction == caller_transaction
        assert evidence_snapshot(conn) == pending
        if caller_transaction:
            conn.execute("ROLLBACK")
    with cleanup.VectorStore(db, readonly=True) as reopened:
        assert evidence_snapshot(reopened.conn) == original


@pytest.mark.parametrize(("cleanup_mode", "expected"), [(True, "existing"), (False, "shared")])
def test_context_tie_is_specific_to_cleanup(graph, cleanup_mode, expected):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        store.conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
        if cleanup_mode:
            assert cleanup.fix_entity_types(store, dry_run=False) == 1
        else:
            from brainlayer.pipeline.entity_resolution import merge_entities_preserving_links

            merge_entities_preserving_links(store, "new", "old")
    with cleanup.VectorStore(db, readonly=True) as reopened:
        assert list(reopened.conn.execute("SELECT entity_id, context FROM kg_entity_chunks WHERE chunk_id = 'b'")) == [
            ("new", expected)
        ]


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("conflict", ["relation", "entity"])
def test_conflict_summary_matches_actual_fixes(graph, monkeypatch, caplog, apply, conflict):
    cleanup, db = graph
    with cleanup.VectorStore(db) as store:
        if conflict == "entity":
            store.conn.execute("DELETE FROM kg_relations WHERE id = 'collision'")
            store.conn.execute("INSERT INTO entity_facts(entity_id, fact_text) VALUES ('old', 'A'), ('new', 'A')")
        store.conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('later', 'company', 'Linear')")
        before = evidence_snapshot(store.conn)
    caplog.set_level("INFO", logger=cleanup.logger.name)
    monkeypatch.setattr(sys, "argv", ["kg_cleanup.py", "--apply"] if apply else ["kg_cleanup.py"])
    cleanup.main()
    assert not any("Would merge Figma" in message for message in caplog.messages)
    assert any("Skipped Figma" in message and "fact" in message.lower() for message in caplog.messages)
    assert "Entity type fixes: 1, skipped: 1" in caplog.messages
    with cleanup.VectorStore(db, readonly=True) as reopened:
        if not apply:
            assert evidence_snapshot(reopened.conn) == before
        else:
            assert list(reopened.conn.execute("SELECT id, entity_type FROM kg_entities ORDER BY id")) == [
                ("later", "technology"),
                ("new", "technology"),
                ("old", "company"),
                ("p", "project"),
            ]


def _seed_converging_fixes(cleanup, path, name, existing_target, conflict):
    with cleanup.VectorStore(path) as store:
        conn = store.conn
        conn.execute(
            """INSERT INTO kg_entities(id, entity_type, name) VALUES
               ('person', 'person', ?1), ('golem', 'golem', ?1), ('project', 'project', 'Pebble')""",
            (name,),
        )
        if existing_target:
            conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('target', 'agent', ?)", (name,))
        if conflict == "judgment":
            conn.execute("""
                INSERT INTO entity_facts(entity_id, fact_text, frequency) VALUES
                    ('person', 'Builds widgets', 3), ('golem', 'Builds widgets', 7)
            """)
        else:
            conn.execute(
                """INSERT INTO kg_relations(id, source_id, target_id, relation_type, fact) VALUES
                   ('first', 'person', 'project', 'related_to', 'Designs widgets'),
                   ('second', 'golem', 'project', 'related_to', ?)""",
                ("Tests widgets" if conflict == "relation" else "Designs widgets",),
            )


@pytest.mark.parametrize("name", ["Ralph", "ClaudeGolem"])
@pytest.mark.parametrize("existing_target", [False, True], ids=["first-retypes", "first-merges"])
@pytest.mark.parametrize("conflict", ["relation", "judgment", None], ids=["relation", "judgment", "clean"])
def test_converging_fixes_preview_matches_apply(
    tmp_path, isolate_brainlayer_runtime_paths, caplog, name, existing_target, conflict
):
    import brainlayer
    from scripts import kg_cleanup

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve() == root / "src/brainlayer/__init__.py"
    assert Path(kg_cleanup.__file__).resolve() == root / "scripts/kg_cleanup.py"
    preview_db = tmp_path / "preview.db"
    apply_db = tmp_path / "apply.db"
    _seed_converging_fixes(kg_cleanup, preview_db, name, existing_target, conflict)
    _seed_converging_fixes(kg_cleanup, apply_db, name, existing_target, conflict)
    caplog.set_level("INFO", logger=kg_cleanup.logger.name)
    caplog.clear()
    with kg_cleanup.VectorStore(preview_db, readonly=True) as preview:
        before = evidence_snapshot(preview.conn)
        changes = preview.conn.total_changes()
        predicted = kg_cleanup.fix_entity_types(preview, dry_run=True)
        assert preview.conn.total_changes() == changes
        assert evidence_snapshot(preview.conn) == before
    preview_messages = caplog.messages
    with kg_cleanup.VectorStore(preview_db, readonly=True) as reopened:
        assert evidence_snapshot(reopened.conn) == before

    caplog.clear()
    with kg_cleanup.VectorStore(apply_db) as actual:
        fixed = kg_cleanup.fix_entity_types(actual, dry_run=False)
    applied_messages = caplog.messages
    survivor = "target" if existing_target else "person"
    expected = [(survivor, "agent")]
    if conflict:
        expected.append(("golem", "golem"))
    with kg_cleanup.VectorStore(apply_db, readonly=True) as reopened:
        assert list(
            reopened.conn.execute("SELECT id, entity_type FROM kg_entities WHERE name = ? ORDER BY id", (name,))
        ) == sorted(expected)
    assert fixed == (1 if conflict else 2)
    assert predicted == fixed
    summary = f"Entity type fixes: {fixed}, skipped: {2 - fixed}"
    assert summary in preview_messages
    assert summary in applied_messages
    if conflict:
        prefix = f"Skipped {name} (golem → {survivor}):"
        skips = [message for message in applied_messages if message.startswith(prefix)]
        assert len(skips) == 1
        assert skips[0] in preview_messages
    else:
        assert f"[DRY-RUN] Would merge {name} (golem/golem → agent/{survivor})" in preview_messages
        assert f"Merged {name} (golem/golem → agent/{survivor})" in applied_messages
