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
    (1001, 0, 1000, "Fast search is off: more than 1,000 notes."),
    # Deleted notes leave empty places behind: 300 notes are left here, far below the limit.
    (3072, 924, 1700, "Fast search is 90% full: 3,072 of at most 3,400 places in its table, more than half of them"),
    (3072, 924, 1500, "Fast search is off: more than 3,000 places in its table, many of them empty."),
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


def chunk_table(path, bitmaps):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE chunk_vectors_binary_chunks(chunk_id INTEGER PRIMARY KEY, validity)")
    conn.executemany("INSERT INTO chunk_vectors_binary_chunks(validity) VALUES(?)", ((b,) for b in bitmaps))
    conn.commit()
    return conn


BAD = {"huge": b"\xff" * 917_505, "short": bytes(64), "text": "x" * 128, "none": None}


@pytest.mark.parametrize("bad", BAD)
def test_a_damaged_table_is_never_called_full_or_fine(tmp_path, bad):
    from brainlayer.doctor import DoctorConfig, DoctorResult, _check_fast_search_limit

    path = tmp_path / "brainlayer.db"
    chunk_table(path, [b"\xff" * 128, BAD[bad]]).close()
    said = "ould not check how full fast search is: its table is damaged or has another layout"
    assert _run_minimal_health_check(tmp_path, tmp_path / "badge-state.json").fast_search_note == f"C{said}"
    result = DoctorResult(checked_at="", ok=True, exit_code=0)
    _check_fast_search_limit(DoctorConfig(db_path=path), result, None)
    assert [(i.code, i.message) for i in result.issues] == [("fast_search_limit_check_failed", f"c{said}")]


@pytest.mark.parametrize("bad", ["x" * 128 + "\0" + "x" * 100_000, "x" * 128, b"\xff" * 100_000])
def test_only_a_bitmap_ever_crosses_into_python(tmp_path, bad):
    # SQLite's length() stops at a zero character in a text, so length alone lets the first one through.
    conn, crossed = chunk_table(tmp_path / "chunks.db", [bytes(128), bad]), []
    conn.row_factory = lambda _cursor, row: (crossed.append(row), row)[1]
    with pytest.raises(ValueError, match="damaged"):
        flat_binary.limit_note(conn)
    assert [row for row in crossed if len(row) == 2] == [(1, bytes(128)), (2, None)]
    conn.close()


@pytest.mark.parametrize("bitmap, needed", [(b"\xff" * 128, 3), (bytes(128), 5)])
def test_reading_stops_once_the_limit_is_proven_passed(tmp_path, monkeypatch, bitmap, needed):
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", 2048)
    conn, seen = chunk_table(tmp_path / "chunks.db", [bitmap] * 5000), []
    conn.row_factory = lambda _cursor, row: (seen.append(row), row)[1]
    assert flat_binary.limit_note(conn).startswith("Fast search is off: more than ")
    assert len([row for row in seen if len(row) == 2]) == needed
    conn.close()


def test_a_slow_read_leaves_the_canary_its_time(tmp_path, monkeypatch):
    monkeypatch.setattr(flat_binary, "_MAX_ROWS", 1 << 40)
    with sqlite3.connect(tmp_path / "brainlayer.db") as conn:
        conn.execute("""CREATE VIEW chunk_vectors_binary_chunks AS
            WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5000000)
            SELECT i AS chunk_id, zeroblob(128) AS validity FROM n""")
    result = _run_minimal_health_check(tmp_path, tmp_path / "badge-state.json")
    assert result.fast_search_note == "Could not check how full fast search is: no time left in this check."
    assert result.canary_ok and not result.slow_check
    assert not [issue for issue in result.issues if "fast" in issue.code]


def test_a_used_up_tick_does_not_open_the_store(tmp_path):
    from brainlayer.health_check import _fast_search_note

    note = _fast_search_note(tmp_path / "missing.db", deadline_at=5.0, monotonic_fn=lambda: 5.0)
    assert note == "Could not check how full fast search is: no time left in this check."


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
