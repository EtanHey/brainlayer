"""A filename in a history query is a literal substring."""

import pytest

from brainlayer.vector_store import VectorStore


@pytest.fixture
def store(tmp_path, isolate_brainlayer_runtime_paths):
    db = VectorStore(tmp_path / "history.db")
    try:
        db.store_file_interactions(
            [
                {
                    "file_path": "src/foo-bar.py",
                    "session_id": "dash",
                    "action": "edit",
                    "project": "demo",
                    "timestamp": "01",
                }
            ]
        )
        db.store_operations([{"id": "op-dash", "session_id": "dash", "operation_type": "edit", "outcome": "success"}])
        yield db
    finally:
        db.close()


def test_timeline_underscore_does_not_match_dash(store):
    assert store.get_file_timeline("foo_bar.py", project="demo") == []


def test_regression_underscore_does_not_credit_dash(store):
    assert store.get_file_regression("foo_bar.py", project="demo") == {
        "file_path": "foo_bar.py",
        "timeline": [],
        "last_success": None,
        "changes_after": [],
    }


@pytest.mark.parametrize(
    ("query", "other"),
    [("foo_bar.py", "fooXbar.py"), ("foo%bar.py", "fooXYZbar.py"), (r"foo\bar.py", "foobar.py")],
)
def test_literal_substring_history(store, query, other):
    path = f"src/{query.upper()}.bak"
    store.store_file_interactions(
        [
            {"file_path": name, "session_id": sid, "timestamp": stamp, "project": project, "action": "edit"}
            for name, sid, stamp, project in [
                (path, "later", "04", "demo"),
                (other, "dash", "03", "demo"),
                (path, "first", "02", "demo"),
                (path, "outside", "01", "elsewhere"),
            ]
        ]
    )
    store.store_operations([{"id": "op-first", "session_id": "first", "operation_type": "edit", "outcome": "success"}])

    timeline = store.get_file_timeline(query, project="demo")
    assert [row["session_id"] for row in timeline] == ["first", "later"]
    assert store.get_file_timeline(query, limit=1)[0]["session_id"] == "outside"
    result = store.get_file_regression(query, project="demo")
    assert result["timeline"] == timeline
    assert result["last_success"] == timeline[0]
    assert result["changes_after"] == timeline[1:]


@pytest.mark.parametrize(
    ("query", "other"),
    [
        ("foo_bar.py", "foo-bar.py"),
        ("foo%bar.py", "fooXYZbar.py"),
        (r"foo\bar.py", "foobar.py"),
        ("foobar.py", "foo-bar.py"),
    ],
)
def test_file_chains_match_literal_substring_before_limit(store, query, other):
    near = f"src/{query.upper()}.bak"
    far = f"lib/{query}"
    store.store_topic_chains(
        [
            {"file_path": path, "session_a": "start", "session_b": sid, "time_delta_hours": hours}
            for path, sid, hours in [(far, "far", 8), (other, "unrelated", 1), (near, "near", 3)]
        ]
    )

    assert [row["file_path"] for row in store.get_file_chains(query, limit=1)] == [near]
    assert [row["file_path"] for row in store.get_file_chains(query)] == [near, far]
