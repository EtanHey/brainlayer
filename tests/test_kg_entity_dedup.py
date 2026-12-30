import importlib.util
import sqlite3
from pathlib import Path

import apsw
import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "kg_entity_dedup.py"
    spec = importlib.util.spec_from_file_location("kg_entity_dedup_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _connect_fixture(tmp_path):
    conn = sqlite3.connect(tmp_path / "kg.db")
    conn.executescript(
        """
        CREATE TABLE kg_entities (
            id TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            metadata TEXT DEFAULT '{}',
            canonical_name TEXT,
            status TEXT DEFAULT 'active',
            created_at TEXT,
            updated_at TEXT,
            expired_at TEXT,
            UNIQUE(entity_type, name)
        );
        CREATE TABLE kg_relations (
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            properties TEXT DEFAULT '{}',
            confidence REAL DEFAULT 1.0,
            user_verified INTEGER DEFAULT 0,
            fact TEXT,
            importance REAL DEFAULT 0.5,
            valid_from TEXT,
            valid_until TEXT,
            expired_at TEXT,
            source_chunk_id TEXT,
            UNIQUE(source_id, target_id, relation_type)
        );
        CREATE TABLE kg_entity_chunks (
            entity_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            relevance REAL DEFAULT 1.0,
            context TEXT,
            mention_type TEXT,
            relation_tier INTEGER DEFAULT 4,
            weight REAL DEFAULT 0.25,
            PRIMARY KEY (entity_id, chunk_id)
        );
        CREATE TABLE kg_entity_aliases (
            alias TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            alias_type TEXT DEFAULT 'name',
            created_at TEXT,
            valid_from TEXT,
            valid_to TEXT,
            PRIMARY KEY (alias, entity_id)
        );
        CREATE TABLE kg_vec_entities (
            entity_id TEXT PRIMARY KEY,
            embedding BLOB
        );
        """
    )
    return conn


def _connect_apsw_fixture(tmp_path):
    conn = apsw.Connection(str(tmp_path / "kg-apsw.db"))
    for sql in [
        """
        CREATE TABLE kg_entities (
            id TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            metadata TEXT DEFAULT '{}',
            canonical_name TEXT,
            status TEXT DEFAULT 'active',
            created_at TEXT,
            updated_at TEXT,
            expired_at TEXT,
            UNIQUE(entity_type, name)
        )
        """,
        """
        CREATE TABLE kg_relations (
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            properties TEXT DEFAULT '{}',
            confidence REAL DEFAULT 1.0,
            user_verified INTEGER DEFAULT 0,
            fact TEXT,
            importance REAL DEFAULT 0.5,
            valid_from TEXT,
            valid_until TEXT,
            expired_at TEXT,
            source_chunk_id TEXT,
            UNIQUE(source_id, target_id, relation_type)
        )
        """,
        """
        CREATE TABLE kg_entity_chunks (
            entity_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            relevance REAL DEFAULT 1.0,
            context TEXT,
            mention_type TEXT,
            relation_tier INTEGER DEFAULT 4,
            weight REAL DEFAULT 0.25,
            PRIMARY KEY (entity_id, chunk_id)
        )
        """,
        """
        CREATE TABLE kg_entity_aliases (
            alias TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            alias_type TEXT DEFAULT 'name',
            created_at TEXT,
            valid_from TEXT,
            valid_to TEXT,
            PRIMARY KEY (alias, entity_id)
        )
        """,
        """
        CREATE TABLE kg_vec_entities (
            entity_id TEXT PRIMARY KEY,
            embedding BLOB
        )
        """,
    ]:
        conn.execute(sql)
    return conn


def _entity(conn, entity_id, entity_type, name):
    conn.execute(
        "INSERT INTO kg_entities (id, entity_type, name, canonical_name) VALUES (?, ?, ?, ?)",
        (entity_id, entity_type, name, name.casefold()),
    )


def _scalar(conn, sql, params=()):
    return conn.execute(sql, params).fetchone()[0]


@pytest.mark.parametrize("connect", [_connect_fixture, _connect_apsw_fixture])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_adapter_savepoint(tmp_path, connect, late, nested):
    dedup = _load_script()
    conn = connect(tmp_path)
    conn.execute("CREATE TABLE entity_facts(entity_id TEXT, fact_text TEXT, PRIMARY KEY(entity_id, fact_text))")
    _entity(conn, "k", "topic", "Stone")
    _entity(conn, "m", "topic", "stone")
    conn.execute("INSERT INTO entity_facts VALUES ('m','claim')")
    conn.execute("INSERT INTO kg_entity_chunks(entity_id, chunk_id) VALUES ('m','c')")
    if late:
        conn.execute("CREATE TRIGGER fail BEFORE DELETE ON kg_entities BEGIN SELECT RAISE(ABORT,'late'); END")
    if conn.in_transaction:
        conn.execute("COMMIT")

    def snapshot():
        return [
            list(conn.execute(f"SELECT * FROM {table} ORDER BY 1"))
            for table in ("kg_entities", "kg_entity_chunks", "kg_entity_aliases", "entity_facts")
        ]

    original = snapshot()
    if nested:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("SAVEPOINT caller")
    adapter = dedup.MergeStoreAdapter(conn)
    if late:
        with pytest.raises((sqlite3.IntegrityError, apsw.ConstraintError), match="late"):
            dedup.merge_entities_preserving_links(adapter, "k", "m")
        assert snapshot() == original
    else:
        dedup.merge_entities_preserving_links(adapter, "k", "m")
        assert _scalar(conn, "SELECT entity_id FROM entity_facts") == "k"
    assert conn.in_transaction == nested
    if nested:
        conn.execute("ROLLBACK TO caller")
        conn.execute("RELEASE caller")
        assert snapshot() == original
        conn.execute("ROLLBACK")
    conn.close()


def test_collision_rolls_back_only_current_group(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    conn.execute("CREATE TABLE entity_facts(entity_id TEXT, fact_text TEXT, PRIMARY KEY(entity_id, fact_text))")
    for key in ("a", "b", "k", "m", "n"):
        _entity(conn, key, "topic", key)
    conn.execute("INSERT INTO entity_facts VALUES ('b','prior'), ('m','private'), ('n','private')")
    conn.commit()
    groups = [{"canonical": {"id": "a"}, "sources": ["b"]}, {"canonical": {"id": "k"}, "sources": ["m", "n"]}]
    with pytest.raises(dedup.EntityFactCollision):
        dedup.apply_with_safety(conn, groups, batch_size=10, checkpoint_every=0, skip_path_purge=True)
    assert not conn.in_transaction
    assert list(conn.execute("SELECT id FROM kg_entities ORDER BY id")) == [("a",), ("k",), ("m",), ("n",)]
    assert list(conn.execute("SELECT * FROM entity_facts ORDER BY 1")) == [
        ("a", "prior"),
        ("m", "private"),
        ("n", "private"),
    ]
    assert not list(conn.execute("SELECT 1 FROM kg_entity_aliases WHERE entity_id='k'"))
    conn.close()


def test_approved_merge_repoints_relations_and_chunks(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "person-etan", "person", "Etan Heyman")
    _entity(conn, "person-etan-fragment", "person", "Etan H.")
    _entity(conn, "project-brainlayer", "project", "BrainLayer")
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type, fact)
        VALUES ('rel-source', 'person-etan-fragment', 'project-brainlayer', 'maintains', 'fragment maintains project')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type, fact)
        VALUES ('rel-target', 'project-brainlayer', 'person-etan-fragment', 'mentions', 'project mentions fragment')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context, mention_type)
        VALUES ('person-etan-fragment', 'chunk-a', 0.8, 'fragment context', 'explicit')
        """
    )

    stats = dedup.apply_approved_mapping(
        conn,
        [
            {
                "label": "Etan canonical",
                "canonical": {"id": "person-etan", "entity_type": "person", "name": "Etan Heyman"},
                "sources": ["person-etan-fragment"],
                "aliases": ["Etan"],
            }
        ],
    )

    assert stats["merge_groups"] == 1
    assert stats["merge_entities_deleted"] == 1
    assert conn.execute("SELECT name FROM kg_entities WHERE id = 'person-etan'").fetchone()[0] == "Etan Heyman"
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'person-etan-fragment'").fetchone() is None
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'person-etan-fragment'") == 0
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'person-etan'") == 1
    assert conn.execute("SELECT source_id FROM kg_relations WHERE id = 'rel-source'").fetchone()[0] == "person-etan"
    assert conn.execute("SELECT target_id FROM kg_relations WHERE id = 'rel-target'").fetchone()[0] == "person-etan"
    aliases = {row[0] for row in conn.execute("SELECT alias FROM kg_entity_aliases WHERE entity_id = 'person-etan'")}
    assert {"Etan", "Etan H."}.issubset(aliases)


def test_mapping_driven_merge_does_not_fuzzy_merge_david_heyman(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "person-etan", "person", "Etan Heyman")
    _entity(conn, "person-etan-fragment", "person", "Etan")
    _entity(conn, "person-david", "person", "David Heyman")
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context)
        VALUES ('person-david', 'family-chunk', 0.9, 'David context')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context)
        VALUES ('person-etan-fragment', 'family-chunk', 0.7, 'Etan context')
        """
    )

    dedup.apply_approved_mapping(
        conn,
        [
            {
                "label": "Etan only",
                "canonical": {"id": "person-etan", "entity_type": "person", "name": "Etan Heyman"},
                "sources": ["person-etan-fragment"],
            }
        ],
    )

    assert conn.execute("SELECT name FROM kg_entities WHERE id = 'person-david'").fetchone()[0] == "David Heyman"
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'person-david'") == 1


def test_reviewed_name_mapping_merges_exact_etan_fragments_without_company_or_david(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "person-etan", "person", "Etan Heyman")
    _entity(conn, "person-etan-short", "person", "Etan")
    _entity(conn, "person-eitan", "person", "Eitan")
    _entity(conn, "person-typo", "person", "Eitan Heysman")
    _entity(conn, "person-david", "person", "David Heyman")
    _entity(conn, "company-eitan", "company", "Eitan Heyman Development")
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context)
        VALUES ('person-eitan', 'chunk-person', 0.9, 'Eitan context')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type)
        VALUES ('rel-person', 'person-typo', 'company-eitan', 'mentions')
        """
    )

    stats = dedup.apply_reviewed_name_mapping(
        conn,
        [
            {
                "label": "Etan exact reviewed fragments",
                "canonical": {"entity_type": "person", "name": "Etan Heyman"},
                "source_names": [
                    {"entity_type": "person", "name": "Etan"},
                    {"entity_type": "person", "name": "Eitan"},
                    {"entity_type": "person", "name": "Eitan Heysman"},
                ],
                "aliases": ["EHeyman", "ETAN HEYMAN"],
            }
        ],
    )

    assert stats["name_merge_groups"] == 1
    assert stats["merge_sources"] == 3
    assert (
        _scalar(
            conn, "SELECT count(*) FROM kg_entities WHERE id IN ('person-etan-short', 'person-eitan', 'person-typo')"
        )
        == 0
    )
    assert conn.execute("SELECT name FROM kg_entities WHERE id = 'person-david'").fetchone()[0] == "David Heyman"
    assert (
        conn.execute("SELECT name FROM kg_entities WHERE id = 'company-eitan'").fetchone()[0]
        == "Eitan Heyman Development"
    )
    assert conn.execute("SELECT source_id FROM kg_relations WHERE id = 'rel-person'").fetchone()[0] == "person-etan"
    aliases = {row[0] for row in conn.execute("SELECT alias FROM kg_entity_aliases WHERE entity_id = 'person-etan'")}
    assert {"Etan", "Eitan", "Eitan Heysman", "EHeyman", "ETAN HEYMAN"}.issubset(aliases)


def test_reviewed_name_mapping_rejects_david_heyman_even_if_requested(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "person-etan", "person", "Etan Heyman")
    _entity(conn, "person-david", "person", "David Heyman")

    with pytest.raises(RuntimeError, match="blocked never-merge name"):
        dedup.apply_reviewed_name_mapping(
            conn,
            [
                {
                    "label": "bad person merge",
                    "canonical": {"entity_type": "person", "name": "Etan Heyman"},
                    "source_names": [{"entity_type": "person", "name": "David Heyman"}],
                }
            ],
        )


def test_suggest_lists_candidates_without_applying_them(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "project-brainlayer", "project", "BrainLayer")
    _entity(conn, "project-brain-layer", "project", "brain layer")

    suggestions = dedup.suggest_candidate_clusters(conn)

    normalized_clusters = [cluster for cluster in suggestions if cluster["reason"] == "normalized-name"]
    assert normalized_clusters
    assert {row["id"] for row in normalized_clusters[0]["entities"]} == {"project-brainlayer", "project-brain-layer"}
    assert _scalar(conn, "SELECT count(*) FROM kg_entities") == 2


def test_suggest_lists_cross_type_domain_fragments_without_applying_them(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "domain-project", "project", "brainlayer.etanheyman.com")
    _entity(conn, "domain-tool", "tool", "brainlayer.etanheyman.com")
    _entity(conn, "domain-concept", "concept", "brainlayer.etanheyman.com")

    suggestions = dedup.suggest_candidate_clusters(conn)

    cross_type = [cluster for cluster in suggestions if cluster["reason"] == "normalized-name-cross-type"]
    assert cross_type
    assert {row["id"] for row in cross_type[0]["entities"]} == {"domain-project", "domain-tool", "domain-concept"}
    assert _scalar(conn, "SELECT count(*) FROM kg_entities") == 3


def test_apsw_fetch_dicts_handles_completed_zero_row_selects(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    assert dedup.fetch_dicts(conn, "SELECT id, name FROM kg_entities WHERE name = ?", ("missing",)) == []
    assert dedup.suggest_candidate_clusters(conn) == []


def test_cursor_description_only_swallows_apsw_completed_execution():
    dedup = _load_script()

    class ExecutionCompleteError(Exception):
        pass

    class FakeCursor:
        @property
        def description(self):
            raise ExecutionCompleteError("not APSW")

    with pytest.raises(ExecutionCompleteError, match="not APSW"):
        dedup._cursor_description(FakeCursor())


def _assert_path_detector_spares_slash_commands(dedup, conn):
    _entity(conn, "cmd-code-review", "concept", "/code-review")
    _entity(conn, "cmd-batch-subagents", "project", "/batch sub-agents")
    _entity(conn, "path-absolute", "concept", "/Users/etanheyman/Gits/brainlayer/README.md")
    _entity(conn, "path-dotdir", "concept", ".claude/settings.json")
    _entity(conn, "path-relative-dot", "concept", "./rel")
    _entity(conn, "path-repo", "concept", "src/brainlayer/vector_store.py")
    _entity(conn, "normal", "concept", "AC/DC")

    candidates = dedup.find_path_pseudo_entities(conn)

    assert {row["id"] for row in candidates} == {
        "path-absolute",
        "path-dotdir",
        "path-relative-dot",
        "path-repo",
    }
    assert dedup.path_pseudo_entity_reason("/agent-routing") is None
    assert dedup.path_pseudo_entity_reason("/batch sub-agents") is None
    assert dedup.path_pseudo_entity_reason("/Users/etanheyman/file.md") == "absolute-path"
    assert dedup.path_pseudo_entity_reason(".claude/settings.json") == "file-path"


def test_path_detector_spares_single_segment_slash_commands_sqlite(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)

    _assert_path_detector_spares_slash_commands(dedup, conn)


def test_path_detector_spares_single_segment_slash_commands_apsw(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    _assert_path_detector_spares_slash_commands(dedup, conn)


def _assert_reclassify_slash_commands(dedup, conn):
    _entity(conn, "cmd-code-review", "concept", "/code-review")
    _entity(conn, "cmd-batch-subagents", "project", "/batch sub-agents")
    _entity(conn, "path-absolute", "concept", "/Users/etanheyman/Gits/brainlayer/README.md")
    _entity(conn, "normal", "concept", "AC/DC")

    stats = dedup.reclassify_slash_commands(conn)

    assert stats["reclassified_commands"] == 2
    assert stats["reclassified_via_update"] == 2
    assert stats["reclassified_via_merge"] == 0
    assert conn.execute("SELECT entity_type FROM kg_entities WHERE id = 'cmd-code-review'").fetchone()[0] == "tool"
    assert conn.execute("SELECT entity_type FROM kg_entities WHERE id = 'cmd-batch-subagents'").fetchone()[0] == "tool"
    assert conn.execute("SELECT entity_type FROM kg_entities WHERE id = 'path-absolute'").fetchone()[0] == "concept"
    assert conn.execute("SELECT entity_type FROM kg_entities WHERE id = 'normal'").fetchone()[0] == "concept"


def _assert_reclassify_slash_command_merges_into_existing_tool(dedup, conn):
    _entity(conn, "tool-yash", "tool", "/yash")
    _entity(conn, "concept-yash", "concept", "/yash")
    _entity(conn, "other-target", "concept", "Target")
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context, mention_type, relation_tier, weight)
        VALUES ('tool-yash', 'shared-chunk', 0.3, 'tool context', 'implicit', 4, 0.25)
        """
    )
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context, mention_type, relation_tier, weight)
        VALUES ('concept-yash', 'shared-chunk', 0.9, 'concept context', 'explicit', 2, 0.8)
        """
    )
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context, mention_type)
        VALUES ('concept-yash', 'concept-only-chunk', 0.7, 'concept only', 'explicit')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type, fact, importance)
        VALUES ('rel-tool-target', 'tool-yash', 'other-target', 'invoked_by', 'tool fact', 0.2)
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type, fact, importance)
        VALUES ('rel-concept-target', 'concept-yash', 'other-target', 'invoked_by', 'concept fact', 0.9)
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type, fact)
        VALUES ('rel-target-concept', 'other-target', 'concept-yash', 'mentions', 'target mentions command')
        """
    )
    conn.execute(
        "INSERT INTO kg_entity_aliases (alias, entity_id, alias_type) VALUES ('old-yash', 'concept-yash', 'name')"
    )
    conn.execute("INSERT INTO kg_vec_entities (entity_id, embedding) VALUES ('concept-yash', x'0102')")

    stats = dedup.reclassify_slash_commands(conn)

    assert stats["reclassified_commands"] == 1
    assert stats["reclassified_via_merge"] == 1
    assert stats["entities_deleted"] == 1
    assert stats["chunk_links_moved"] == 1
    assert stats["chunk_conflicts_merged"] == 1
    assert stats["relations_moved"] == 1
    assert stats["relation_conflicts_merged"] == 1
    assert conn.execute("SELECT id, entity_type FROM kg_entities WHERE name = '/yash'").fetchall() == [
        ("tool-yash", "tool")
    ]
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'concept-yash'").fetchone() is None
    assert _scalar(conn, "SELECT count(*) FROM kg_vec_entities WHERE entity_id = 'concept-yash'") == 0
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'concept-yash'") == 0
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'tool-yash'") == 2
    merged_chunk = conn.execute(
        """
        SELECT relevance, context, mention_type, relation_tier, weight
        FROM kg_entity_chunks
        WHERE entity_id = 'tool-yash' AND chunk_id = 'shared-chunk'
        """
    ).fetchone()
    assert merged_chunk == (0.9, "concept context", "explicit", 2, 0.8)
    assert (
        conn.execute("SELECT target_id FROM kg_relations WHERE id = 'rel-target-concept'").fetchone()[0] == "tool-yash"
    )
    assert _scalar(conn, "SELECT count(*) FROM kg_relations WHERE relation_type = 'invoked_by'") == 1
    assert conn.execute("SELECT importance FROM kg_relations WHERE id = 'rel-tool-target'").fetchone()[0] == 0.9
    aliases = {row[0] for row in conn.execute("SELECT alias FROM kg_entity_aliases WHERE entity_id = 'tool-yash'")}
    assert {"old-yash", "/yash"}.issubset(aliases)


def test_reclassify_slash_command_merges_into_existing_tool_sqlite(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)

    _assert_reclassify_slash_command_merges_into_existing_tool(dedup, conn)


def test_reclassify_slash_command_merges_into_existing_tool_apsw(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    _assert_reclassify_slash_command_merges_into_existing_tool(dedup, conn)


def _assert_reclassify_slash_command_merges_multiple_types(dedup, conn):
    _entity(conn, "tool-loop", "tool", "/loop")
    _entity(conn, "concept-loop", "concept", "/loop")
    _entity(conn, "person-loop", "person", "/loop")
    _entity(conn, "project-loop", "project", "/loop")
    for entity_id in ("concept-loop", "person-loop", "project-loop"):
        conn.execute(
            "INSERT INTO kg_entity_chunks (entity_id, chunk_id, context) VALUES (?, ?, ?)",
            (entity_id, f"chunk-{entity_id}", f"context {entity_id}"),
        )

    stats = dedup.reclassify_slash_commands(conn)

    assert stats["reclassified_commands"] == 3
    assert stats["reclassified_via_merge"] == 3
    assert stats["entities_deleted"] == 3
    assert conn.execute("SELECT id, entity_type FROM kg_entities WHERE name = '/loop'").fetchall() == [
        ("tool-loop", "tool")
    ]
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'tool-loop'") == 3
    assert (
        _scalar(
            conn,
            "SELECT count(*) FROM kg_entities WHERE id IN ('concept-loop', 'person-loop', 'project-loop')",
        )
        == 0
    )


def test_reclassify_slash_command_merges_multiple_types_sqlite(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)

    _assert_reclassify_slash_command_merges_multiple_types(dedup, conn)


def test_reclassify_slash_command_merges_multiple_types_apsw(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    _assert_reclassify_slash_command_merges_multiple_types(dedup, conn)


def _assert_reclassify_commands_dry_run_merges_collision_without_mutating(dedup, conn):
    _entity(conn, "tool-orc", "tool", "/orc")
    _entity(conn, "concept-orc", "concept", "/orc")
    _entity(conn, "target", "concept", "Target")
    conn.execute(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id, context) VALUES ('concept-orc', 'chunk-orc', 'orc')"
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type)
        VALUES ('rel-orc', 'concept-orc', 'target', 'mentions')
        """
    )

    diff = dedup.build_dry_run_diff(conn, [], reclassify_commands=True, skip_path_purge=True)

    assert diff["before"]["kg_entities"] == 3
    assert diff["after"]["kg_entities"] == 2
    assert diff["merge_stats"]["reclassified_via_merge"] == 1
    assert diff["merge_stats"]["entities_deleted"] == 1
    assert diff["merge_stats"]["chunk_links_moved"] == 1
    assert diff["merge_stats"]["relations_moved"] == 1
    assert _scalar(conn, "SELECT count(*) FROM kg_entities WHERE name = '/orc'") == 2
    assert conn.execute("SELECT source_id FROM kg_relations WHERE id = 'rel-orc'").fetchone()[0] == "concept-orc"
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id = 'concept-orc'") == 1


def test_reclassify_commands_dry_run_merges_collision_without_mutating_sqlite(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)

    _assert_reclassify_commands_dry_run_merges_collision_without_mutating(dedup, conn)


def test_reclassify_commands_dry_run_merges_collision_without_mutating_apsw(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    _assert_reclassify_commands_dry_run_merges_collision_without_mutating(dedup, conn)


def test_reclassify_slash_commands_sets_tool_only_for_commands_sqlite(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)

    _assert_reclassify_slash_commands(dedup, conn)


def test_reclassify_slash_commands_sets_tool_only_for_commands_apsw(tmp_path):
    dedup = _load_script()
    conn = _connect_apsw_fixture(tmp_path)

    _assert_reclassify_slash_commands(dedup, conn)


def test_reclassify_commands_dry_run_previews_without_mutating(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "cmd-code-review", "concept", "/code-review")
    _entity(conn, "path-absolute", "concept", "/Users/etanheyman/Gits/brainlayer/README.md")

    diff = dedup.build_dry_run_diff(conn, [], reclassify_commands=True)

    assert diff["command_reclassifications"] == [
        {"id": "cmd-code-review", "name": "/code-review", "old_type": "concept", "new_type": "tool"}
    ]
    assert conn.execute("SELECT entity_type FROM kg_entities WHERE id = 'cmd-code-review'").fetchone()[0] == "concept"


def test_apply_with_safety_skip_path_purge_keeps_paths_but_applies_merges(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "person-etan", "person", "Etan Heyman")
    _entity(conn, "person-fragment", "person", "Etan")
    _entity(conn, "path-absolute", "concept", "/Users/etanheyman/Gits/brainlayer/README.md")
    conn.execute(
        """
        INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context)
        VALUES ('person-fragment', 'chunk-person', 0.9, 'Etan context')
        """
    )
    conn.commit()

    stats = dedup.apply_with_safety(
        conn,
        [
            {
                "label": "Etan only",
                "canonical": {"id": "person-etan", "entity_type": "person", "name": "Etan Heyman"},
                "sources": ["person-fragment"],
            }
        ],
        batch_size=5000,
        checkpoint_every=0,
        skip_path_purge=True,
    )

    assert stats["merge_sources"] == 1
    assert stats["purged_entities"] == 0
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'person-fragment'").fetchone() is None
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'path-absolute'").fetchone()[0] == "path-absolute"


def test_path_purge_keeps_existing_and_transferred_fact_owners(tmp_path, capsys):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    conn.executescript("""
        CREATE TABLE entity_facts(entity_id TEXT, fact_text TEXT, status TEXT, PRIMARY KEY(entity_id, fact_text));
        INSERT INTO kg_entities(id,entity_type,name) VALUES
            ('old','tool','Driver'), ('target','tool','scripts/driver.py'),
            ('existing','tool','scripts/existing.py'), ('empty','tool','scripts/empty.py');
        INSERT INTO entity_facts VALUES
            ('old','recent','active'), ('existing','first','superseded'), ('existing','second','superseded');
        INSERT INTO kg_entity_chunks(entity_id,chunk_id) VALUES ('old','chunk'), ('existing','prior');
    """)
    mapping = [{"canonical": {"id": "target"}, "sources": ["old"]}]
    preview = dedup.build_dry_run_diff(conn, mapping, [])
    dedup.print_diff(preview)
    output = capsys.readouterr().out
    stats = dedup.apply_with_safety(conn, mapping, batch_size=1, checkpoint_every=0)
    assert set(conn.execute("SELECT id FROM kg_entities")) == {("target",), ("existing",)}
    assert set(conn.execute("SELECT entity_id, chunk_id FROM kg_entity_chunks")) == {
        ("target", "chunk"),
        ("existing", "prior"),
    }
    assert sorted(conn.execute("SELECT entity_id FROM entity_facts")) == [("existing",), ("existing",), ("target",)]
    assert stats["purged_entities"] == preview["purge_stats"]["purged_entities"] == 1
    assert stats["kept_fact_owners"] == preview["purge_stats"]["kept_fact_owners"] == 2
    assert preview["after"]["kg_entities"] == 2
    assert "purge empty " in output and "purge existing " not in output and "purge target " not in output
    assert "kept_fact_owners: 2" in output
    conn.close()


def test_path_purge_deletes_only_path_shaped_entities(tmp_path):
    dedup = _load_script()
    conn = _connect_fixture(tmp_path)
    _entity(conn, "path-abs", "topic", "/Users/etanheyman/Gits/brainlayer/src/brainlayer/store.py")
    _entity(conn, "path-rel", "topic", "src/brainlayer/vector_store.py")
    _entity(conn, "nodejs", "technology", "Node.js")
    _entity(conn, "acdc", "concept", "AC/DC")
    conn.execute(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id, context) VALUES ('path-abs', 'chunk-path', 'path context')"
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type)
        VALUES ('rel-path', 'path-abs', 'nodejs', 'mentions')
        """
    )
    conn.execute(
        """
        INSERT INTO kg_relations (id, source_id, target_id, relation_type)
        VALUES ('rel-normal', 'nodejs', 'acdc', 'related_to')
        """
    )
    conn.execute("INSERT INTO kg_entity_aliases (alias, entity_id, alias_type) VALUES ('store.py', 'path-abs', 'path')")

    candidates = dedup.find_path_pseudo_entities(conn)
    assert {row["id"] for row in candidates} == {"path-abs", "path-rel"}

    stats = dedup.purge_entities(conn, candidates)

    assert stats["purged_entities"] == 2
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'path-abs'").fetchone() is None
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'path-rel'").fetchone() is None
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'nodejs'").fetchone()[0] == "nodejs"
    assert conn.execute("SELECT id FROM kg_entities WHERE id = 'acdc'").fetchone()[0] == "acdc"
    assert _scalar(conn, "SELECT count(*) FROM kg_relations WHERE id = 'rel-path'") == 0
    assert _scalar(conn, "SELECT count(*) FROM kg_relations WHERE id = 'rel-normal'") == 1
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_chunks WHERE entity_id LIKE 'path-%'") == 0
    assert _scalar(conn, "SELECT count(*) FROM kg_entity_aliases WHERE entity_id LIKE 'path-%'") == 0
