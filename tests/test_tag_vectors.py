"""Tag-scoped semantic search on invented vec0 rows."""

import subprocess
import sys

import pytest

from tests import test_flat_binary_search as flat_tests
from tests.test_flat_binary_search import QUERY, add, binary

store = flat_tests.store


def tagged(db, tag="Rare"):
    return db.hybrid_search(
        query_embedding=QUERY,
        query_text="absentword",
        n_results=5,
        tag_filter=tag,
        brainbar_helper_fast_profile=True,
        warm_rrf=True,
    )["ids"][0]


def test_rare_tag_beyond_even_the_global_retry(store):
    from brainlayer._helpers import serialize_f32

    with store.conn:
        for i in range(5):
            add(store, f"wanted-{i}", [-x for x in QUERY], tags=["Rare"])
        store.build_binary_index()
        # Every distractor outranks the five notes, even at the 4096 retry.
        blob = serialize_f32(QUERY)
        store.conn.executemany(
            "INSERT INTO chunk_vectors_binary VALUES (?, vec_quantize_binary(?))",
            ((f"other-{i}", blob) for i in range(4096)),
        )
    assert set(tagged(store)) == {f"wanted-{i}" for i in range(5)}
    assert tagged(store, "rare") == []


def test_tag_membership_after_external_commit(store):
    add(store, "before", tags=["Rare"])
    add(store, "after")
    store.build_binary_index()
    add(store, "pending", tags=["Rare"])
    assert tagged(store) == ["before"]
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    db.execute("UPDATE chunks SET tags = NULL WHERE id = 'before'")
    db.execute('''UPDATE chunks SET tags = '["Rare"]' WHERE id = 'after' ''')
""",
            str(store.db_path),
        ],
        check=True,
    )
    assert tagged(store) == ["after"]
    add(store, "new", tags=["Rare"])
    store._upsert_chunk_vector(store.conn.cursor(), "new", QUERY)
    assert set(tagged(store)) == {"new", "after"}


def test_untagged_search_skips_tag_selection(store, monkeypatch):
    from brainlayer import flat_binary, search_profile

    def unexpected(*args):
        pytest.fail("untagged search entered tag selection")

    monkeypatch.setattr(flat_binary, "_tag_rows", unexpected)
    monkeypatch.setattr(flat_binary._Matrix, "nearest_in", unexpected)
    add(store, "needle")
    store.build_binary_index()
    with search_profile.collect() as stages:
        assert tagged(store, None) == ["needle"]
    assert stages["flat"] == "load"


def test_tag_spans_chunks_with_holes_at_load_and_after_refresh(store):
    from brainlayer import flat_binary, search_profile

    with store.conn:
        for i in range(1030):
            add(store, str(i), tags=["Rare"])
        store.build_binary_index()
        store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id IN ('8', '1022', '1024')")
    with search_profile.collect() as stages:
        result = binary(store, 1030, tag_filter="Rare")
    order = [*reversed(range(1024)), *reversed(range(1024, 1030))]
    expected = [str(i) for i in order if i not in (8, 1022, 1024)]
    assert result["ids"] == [expected]
    assert stages["flat"] == "load"
    rows = flat_binary._tag_rows(store._get_read_conn(), "Rare")
    assert rows is not None and len(rows) == len(expected)
    store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='1023'")
    with search_profile.collect() as stages:
        assert binary(store, 1030, tag_filter="Rare")["ids"] == [expected[1:]]
    assert stages["flatRows"] == 0


def test_second_filter_reaches_the_whole_tag_and_ties_keep_their_order_after_deletion(store):
    from brainlayer import search_profile

    with store.conn:
        for i in range(405):
            add(store, str(i), tags=["Rare"], project="keep" if i < 5 else "drop")
        store.build_binary_index()
    assert binary(store, 1, tag_filter="Rare")["ids"] == [["404"]]
    store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id='403'")
    with search_profile.collect() as stages:
        result = binary(store, 5, tag_filter="Rare", project_filter="keep")
    assert result["ids"] == [["4", "3", "2", "1", "0"]]
    assert stages["retry"] == 0 and "flatFallback" not in stages


def test_common_tag_stops_before_vector_lookups(store, monkeypatch):
    from brainlayer import flat_binary

    monkeypatch.setattr(flat_binary, "_SELECTED_LIMIT", 2)
    for i in range(3):
        add(store, str(i), tags=["common"])
    store.build_binary_index()
    assert flat_binary._tag_rows(store._get_read_conn(), "common") is None
    assert binary(store, 2, tag_filter="common")["ids"] == [["2", "1"]]


def test_bad_tag_mapping_falls_back_to_native(store, monkeypatch):
    from brainlayer import flat_binary, search_profile

    add(store, "needle", tags=["Rare"])
    store.build_binary_index()
    rowid, chunk, slot = flat_binary._tag_rows(store._get_read_conn(), "Rare")[0]
    for bad in [(rowid + 1, chunk, slot), (rowid, chunk + 1, slot), (rowid, chunk, -1), (rowid, chunk, 1)]:
        monkeypatch.setattr(flat_binary, "_tag_rows", lambda *args, row=bad: [row])
        with search_profile.collect() as stages:
            assert binary(store, tag_filter="Rare")["ids"] == [["needle"]]
        assert stages["flatFallback"] == "mapping"
