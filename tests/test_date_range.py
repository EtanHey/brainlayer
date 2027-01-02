"""What a date in a search means, against the cases BrainBar's own search is tested with too."""

import json
import sqlite3
import time
from pathlib import Path

import apsw
import pytest

from brainlayer import date_range

CASES = json.loads((Path(__file__).parent / "fixtures/date_range/cases.json").read_text())


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setenv("TZ", CASES["zone"])
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("case", CASES["ends"], ids=lambda case: f"{case['from']}..{case['to']}")
def test_ends(case):
    if case["last"] is None:  # The two ends are the wrong way round.
        with pytest.raises(ValueError, match="is after date_to"):
            date_range.resolve(case["from"], case["to"])
        return
    ends = date_range.resolve(case["from"], case["to"])
    assert ends == (case["first"], case["last"])
    assert date_range.resolve(*ends) == ends


@pytest.mark.parametrize("text", [*CASES["wrong"], 20261220], ids=repr)
def test_a_wrong_date_is_named(text):
    with pytest.raises(ValueError, match=r"^date_from must be a day \(2026-12-20\) or a time"):
        date_range.resolve(text, None)
    with pytest.raises(ValueError, match="^date_to must be a day"):
        date_range.resolve(None, text)


def _found(connect, stored, first, last, indexed):
    db = connect(":memory:")
    db.execute("CREATE TABLE notes (created_at TEXT, inside)")
    for case in stored:
        db.execute("INSERT INTO notes VALUES (?, ?)", (case["value"], case["inside"]))
    clauses, params = date_range.created_between("created_at", first, last, indexed=indexed)
    return {row[0] for row in db.execute(f"SELECT created_at FROM notes WHERE {' AND '.join(clauses)}", params)}


@pytest.mark.parametrize("connect", [sqlite3.connect, apsw.Connection])
@pytest.mark.parametrize("indexed", [False, True])
def test_every_stored_format_falls_on_the_right_side_of_midnight(connect, indexed):
    found = _found(connect, CASES["stored"], CASES["day"], CASES["day"], indexed)
    assert found == {case["value"] for case in CASES["stored"] if case["inside"]}


@pytest.mark.parametrize("connect", [sqlite3.connect, apsw.Connection])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("case", CASES["exact"], ids=lambda case: f"{case['from']}..{case['to']}")
def test_fractions_and_impossible_days(connect, indexed, case):
    wanted = {note["value"] for note in case["stored"] if note["inside"]}
    assert _found(connect, case["stored"], case["from"], case["to"], indexed) == wanted
    # BrainBar sends the ends it has already read. They must mean the same, and never be refused.
    ends = date_range.resolve(case["from"], case["to"])
    assert _found(connect, case["stored"], *ends, indexed) == wanted


@pytest.mark.parametrize("zone", ["Asia/Jerusalem", "America/New_York", "Pacific/Kiritimati", "UTC"])
def test_an_end_that_was_read_once_is_never_refused(monkeypatch, zone):
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    for ends in (("1900-01-01", "1900-01-01"), ("2999-12-31", "2999-12-31"), ("1900-01-01T00:00", "2999-12-31T23:59")):
        read = date_range.resolve(*ends)
        assert date_range.resolve(*read) == read


def test_no_date_adds_nothing():
    assert date_range.resolve(None, None) == (None, None)
    assert date_range.created_between("created_at", None, None) == ([], [])
