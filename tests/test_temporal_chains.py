"""Project and global topic chains share the same file history."""

from pathlib import Path

import pytest

import brainlayer
from brainlayer.pipeline.temporal_chains import run_temporal_chains
from brainlayer.vector_store import VectorStore


@pytest.fixture
def store(isolate_brainlayer_runtime_paths, tmp_path):
    assert Path(brainlayer.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src" / "brainlayer"
    db = VectorStore(tmp_path / "chains.db")
    try:
        yield db
    finally:
        db.close()


def touch(store, project, path, *sessions):
    store.store_file_interactions(
        [
            dict(
                file_path=path, session_id=sid, project=project, action="Edit", timestamp=f"2026-01-01T0{sid[1]}:00:00Z"
            )
            for sid in sessions
        ]
    )


def links(store):
    return list(store.conn.execute("SELECT file_path, session_a, session_b, project FROM topic_chains ORDER BY id"))


@pytest.mark.parametrize("force", [False, True])
def test_failed_build_preserves_previous_chains_and_can_retry(store, force):
    import apsw

    touch(store, "A", "one.py", "a1", "a2", "a3")
    if force:
        store.store_topic_chains([dict(file_path="old.py", session_a="a1", session_b="a2", project="A")])
    before = links(store)
    store.conn.execute("""
        CREATE TEMP TRIGGER fail_second BEFORE INSERT ON topic_chains WHEN NEW.session_a = 'a2'
        BEGIN SELECT RAISE(ABORT, 'second link failed'); END
    """)
    with pytest.raises(apsw.ConstraintError, match="second link failed"):
        run_temporal_chains(store, "A", force=force)
    assert not store.conn.in_transaction
    assert links(store) == before

    store.conn.execute("DROP TRIGGER fail_second")
    assert run_temporal_chains(store, "A", force=force)["chains_created"] == 2
    assert links(store) == [("one.py", "a1", "a2", "A"), ("one.py", "a2", "a3", "A")]


def test_project_does_not_block_another(store):
    touch(store, "A", "one.py", "a1", "a2")
    touch(store, "B", "two.py", "b1", "b2")
    assert run_temporal_chains(store, "A") == {"files_analyzed": 1, "chains_created": 1}
    assert run_temporal_chains(store, "B") == {"files_analyzed": 1, "chains_created": 1}
    assert run_temporal_chains(store, "B") == {"files_analyzed": 0, "chains_created": 0}
    assert links(store) == [("one.py", "a1", "a2", "A"), ("two.py", "b1", "b2", "B")]


def test_force_project_keeps_one_global_pair(store):
    touch(store, "A", "one.py", "a1", "a2")
    assert run_temporal_chains(store) == {"files_analyzed": 1, "chains_created": 1}
    result = run_temporal_chains(store, "A", force=True)
    assert links(store) == [("one.py", "a1", "a2", None)]
    assert result == {"files_analyzed": 1, "chains_created": 0}


def test_global_after_project_preserves_order_and_cross_project_links(store):
    touch(store, "A", "common", "a1", "a3", "a4")
    touch(store, "B", "common", "b2", "b5")
    assert run_temporal_chains(store, "A")["chains_created"] == 2
    assert run_temporal_chains(store) == {"files_analyzed": 1, "chains_created": 3}
    assert run_temporal_chains(store) == {"files_analyzed": 0, "chains_created": 0}
    cross = [("common", "a1", "b2", None), ("common", "b2", "a3", None), ("common", "a4", "b5", None)]
    assert links(store) == [("common", "a1", "a3", "A"), ("common", "a3", "a4", "A"), *cross]
    assert run_temporal_chains(store, "B")["chains_created"] == 1
    assert run_temporal_chains(store, "A", force=True)["chains_created"] == 2
    assert links(store) == [
        *cross,
        ("common", "b2", "b5", "B"),
        ("common", "a1", "a3", "A"),
        ("common", "a3", "a4", "A"),
    ]
    assert run_temporal_chains(store, force=True)["chains_created"] == 4
    assert links(store) == [*cross[:2], ("common", "a3", "a4", None), cross[2]]


def test_legacy_rows_and_different_paths_are_independent(store):
    store.store_topic_chains(
        [
            dict(file_path="one", session_a="a1", session_b="a2"),
            dict(file_path="two", session_a="a2", session_b="a1"),
            dict(file_path="two", session_a="b1", session_b="b2", project="B"),
        ]
    )
    before = list(store.conn.execute("SELECT * FROM topic_chains ORDER BY id"))
    touch(store, "A", "one", "a1", "a2")
    touch(store, "A", "two", "a1", "a2")
    assert run_temporal_chains(store, "A", force=True) == {"files_analyzed": 2, "chains_created": 1}
    assert list(store.conn.execute("SELECT * FROM topic_chains ORDER BY id"))[:3] == before
    assert links(store)[3:] == [("two", "a1", "a2", "A")]
    assert store.get_topic_chain_stats() == {"total_chains": 4, "unique_files": 2}


def test_disjoint_sessions_on_shared_path_and_fully_covered_rerun(store):
    touch(store, "A", "shared", "a1", "a2")
    touch(store, "B", "shared", "b3", "b4")
    assert run_temporal_chains(store, "A")["chains_created"] == 1
    assert run_temporal_chains(store, "B")["chains_created"] == 1
    assert links(store) == [("shared", "a1", "a2", "A"), ("shared", "b3", "b4", "B")]
    assert run_temporal_chains(store, force=True)["chains_created"] == 3
    assert run_temporal_chains(store, "A") == {"files_analyzed": 0, "chains_created": 0}
    assert store.get_topic_chain_stats() == {"total_chains": 3, "unique_files": 1}


def test_empty_project_then_a_matches_global_then_a(store, tmp_path):
    def build(db, project):
        touch(db, "A", "f.py", "a1", "a2", "a3")
        touch(db, "B", "g.py", "b1", "b2", "b3")
        run_temporal_chains(db, project)
        run_temporal_chains(db, "A")
        return links(db)

    global_rows = build(store, None)
    assert global_rows == [
        ("f.py", "a1", "a2", None),
        ("f.py", "a2", "a3", None),
        ("g.py", "b1", "b2", None),
        ("g.py", "b2", "b3", None),
    ]
    other = VectorStore(tmp_path / "empty.db")
    try:
        assert build(other, "") == global_rows
    finally:
        other.close()
