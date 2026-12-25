"""The fast scan's limit: room for a year, told before it is reached, and never another answer."""

import json
import sqlite3
import weakref

import pytest

from brainlayer import flat_binary
from tests.test_badge_state import _run_minimal_health_check
from tests.test_doctor import NOW, _build_db, _doctor_config, _hotlane_ps, _loaded_launchctl
from tests.test_flat_binary_refresh import Store
from tests.test_flat_binary_search import QUERY, accelerated, add, binary, matches, reference, store  # noqa: F401


def test_both_stores_merged_have_room_for_a_year():
    # 25 Dec 2026: 2,092,387 rows, 2.51 million with the other Mac's, about 12,000 more a day.
    assert flat_binary._MAX_ROWS > 2_510_000 + 365 * 12_000


def test_same_answers_below_at_and_above_the_limit_and_on_the_way_back(store, monkeypatch):  # noqa: F811
    from brainlayer import search_profile

    with store.conn:
        for i in range(599):
            # Every second one is the opposite of the question, so each distance is shared.
            add(store, f"n{i}", [-x for x in QUERY] if i % 2 else QUERY)
    store.build_binary_index()
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", 600)

    def check(on):
        expected, native = reference(store, 4096)
        if on:
            assert accelerated(store, 4096) == expected
            return expected
        with matches(store) as calls, search_profile.collect() as stages:
            assert binary(store, 4096) == expected
        assert calls == native and stages["flatFallback"] == "capacity"
        assert flat_binary._snapshot is None  # switched off, it holds no memory
        return expected

    assert len(check(on=True)["ids"][0]) == 599
    for name, on in (("n599", True), ("n600", False), ("n601", False)):
        add(store, name)
        store._upsert_chunk_vector(store.conn.cursor(), name, QUERY)
        assert name in check(on)["ids"][0]
    for name, on in (("n601", False), ("n0", True), ("n599", True)):
        store.conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id=?", (name,))
        assert name not in check(on)["ids"][0]


def test_reading_everything_again_never_holds_two_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(flat_binary, "_snapshot", None)
    table = Store(tmp_path / "store.db", 1500)
    table.check()
    old, load, alive = weakref.ref(flat_binary._snapshot.matrix), flat_binary._load, []
    monkeypatch.setattr(flat_binary, "_load", lambda conn: (alive.append(old() is not None), load(conn))[1])
    table.writer.execute("VACUUM")
    assert table.check() == 1500
    assert alive == [False]
    table.reader.close()
    table.writer.close()


def fill(path, rows, holes=0):
    """``rows`` fingerprints, then ``holes`` of them deleted again from the front of each chunk."""
    table = Store(path, rows)
    if holes:
        table.drop([name for i, name in enumerate(table.names) if i % 1024 < holes])
    table.reader.close()
    table.writer.close()


# Rows, rows deleted in each chunk, the limit, and what the owner reads. None: nothing to say.
CASES = [
    (849, 0, 1000, None),
    (850, 0, 1000, "Fast search is 85% full: 850 of at most 1,000 notes."),
    (1000, 0, 1000, "Fast search is 100% full: 1,000 of at most 1,000 notes."),
    (1001, 0, 1000, "Fast search is off: 1,001 of at most 1,000 notes."),
    # Deleted notes leave empty places behind: 300 notes are left here, far below the limit.
    (3072, 924, 1700, "Fast search is 90% full: 3,072 of at most 3,400 places in its table, more than half of them"),
    (3072, 924, 1500, "Fast search is off: 3,072 of at most 3,000 places in its table, more than half of them empty."),
]


@pytest.mark.parametrize("rows, holes, limit, told", CASES)
def test_the_health_check_tells_before_the_limit_without_calling_it_a_fault(
    tmp_path, monkeypatch, rows, holes, limit, told
):
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", limit)
    fill(tmp_path / "brainlayer.db", rows, holes)
    badge = tmp_path / "badge-state.json"
    result = _run_minimal_health_check(tmp_path, badge)
    notes = json.loads(badge.read_text())["verdict"]["notes"]
    assert [note["message"].startswith(told or "") for note in notes if note["code"] == "fast_search_limit"] == (
        [True] if told else []
    )
    # An issue would keep a tripped heal from being tried again for as long as it stands.
    assert not [issue for issue in result.issues if "fast" in issue.code]


def test_what_is_told_is_what_the_scan_does(tmp_path, monkeypatch):
    for i, (rows, holes, limit, told) in enumerate(CASES):
        monkeypatch.setattr(flat_binary, "_MAX_ROWS", limit)
        monkeypatch.setattr(flat_binary, "_snapshot", None)
        table = Store(tmp_path / f"{i}.db", rows)
        if holes:
            table.drop([name for j, name in enumerate(table.names) if j % 1024 < holes])
        off = "Fast search is off" in (told or "")
        assert table.flat(50)[2] == ("capacity" if off else None)
        table.reader.close()
        table.writer.close()


def test_a_health_check_that_cannot_read_the_table_says_so(tmp_path):
    with sqlite3.connect(tmp_path / "brainlayer.db") as conn:
        conn.execute("CREATE TABLE chunk_vectors_binary_chunks(chunk_id INTEGER PRIMARY KEY)")
    result = _run_minimal_health_check(tmp_path, tmp_path / "badge-state.json")
    assert result.fast_search_note.startswith("Could not check how full fast search is: no such column")


@pytest.mark.parametrize("limit, told", [(1000, None), (600, "Fast search is 85% full"), (500, "Fast search is off")])
def test_doctor_warns_and_still_passes(tmp_path, monkeypatch, limit, told):
    from brainlayer.doctor import run_doctor

    _build_db(tmp_path / "doctor.db")
    # Two notes in one chunk of 1,024 places, so here the places decide.
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", limit)
    result = run_doctor(
        _doctor_config(tmp_path, tmp_path / "doctor.db"),
        ps_output_fn=_hotlane_ps,
        command_runner=_loaded_launchctl,
        now_fn=lambda: NOW,
    )
    found = [(i.severity, i.message) for i in result.issues if i.code == "fast_search_limit"]
    assert [severity for severity, _ in found] == (["warning"] if told else [])
    assert all(message.startswith(told) for _, message in found)
    assert result.ok
