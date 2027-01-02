import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import pytest

from scripts import relabel_project_names as repair
from tests.test_relabel_project_names import OLD, database, run, snapshot

DAY = 86400
ROW = ["private-id", "private-old", "private-new"]
DATA = (json.dumps(ROW) + "\n" + json.dumps([*ROW, "v2:" + "a" * 64]) + "\n").encode()


def age(path, seconds=7 * DAY):
    stamp = int(time.time()) - seconds
    os.utime(path, (stamp, stamp))
    return stamp


@pytest.fixture
def undo(tmp_path, monkeypatch):
    path = tmp_path / "private-parent" / "undo"
    path.parent.mkdir()
    path.write_bytes(DATA)
    path.chmod(0o600)
    age(path)
    monkeypatch.setattr(repair, "resolve_db_path", lambda: pytest.fail("resolved store"))
    return path


def private(text):
    for value in [*ROW, "private-parent", "private-damage"]:
        assert value not in text


def forget(path, capsys, *extra):
    try:
        code = repair.main(["--forget-undo", "--rollback-artifact", str(path), *extra])
    except SystemExit as exc:
        code = exc.code
    out, err = capsys.readouterr()
    private(out + err)
    return code, out + err


def test_preview_then_remove(undo, capsys):
    before = undo.stat()
    code, text = forget(undo, capsys)
    assert code == 0
    assert "2 records" in text and f"{len(DATA)} bytes" in text
    assert datetime.fromtimestamp(before.st_mtime, timezone.utc).date().isoformat() in text
    assert undo.read_bytes() == DATA and undo.stat().st_mtime_ns == before.st_mtime_ns
    code, text = forget(undo, capsys, "--yes")
    assert code == 0 and len(text.splitlines()) == 1 and "2 records" in text
    assert not undo.exists()


@pytest.mark.parametrize("elapsed", [7 * DAY - 3600, -DAY])
def test_too_young(undo, capsys, elapsed):
    stamp = age(undo, elapsed)
    code, text = forget(undo, capsys)
    assert code != 0
    assert datetime.fromtimestamp(stamp + 7 * DAY, timezone.utc).date().isoformat() in text
    assert forget(undo, capsys, "--yes")[0] != 0
    assert undo.read_bytes() == DATA and undo.stat().st_mtime == stamp


@pytest.mark.parametrize("data", [b"", b"private-damage\n", b"[", DATA + b"[private-damage\n" + DATA])
def test_foreign_or_damaged(undo, capsys, data):
    undo.write_bytes(data)
    age(undo)
    assert forget(undo, capsys, "--yes")[0] != 0
    assert undo.read_bytes() == data


def test_cut_tail(undo, capsys):
    data = DATA + b'["private-id",'
    undo.write_bytes(data)
    stamp = age(undo)
    code, text = forget(undo, capsys)
    assert code == 0 and "incomplete" in text.lower() and "2 records" in text
    assert undo.read_bytes() == data and undo.stat().st_mtime == stamp
    assert forget(undo, capsys, "--yes")[0] == 0 and not undo.exists()


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_links(undo, capsys, link):
    alias = undo.with_name("alias")
    getattr(alias, link)(undo)
    assert forget(alias, capsys, "--yes")[0] != 0
    assert alias.read_bytes() == undo.read_bytes() == DATA


def test_wrong_owner(undo, capsys, monkeypatch):
    uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: uid + 1)
    assert forget(undo, capsys, "--yes")[0] != 0 and undo.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--db", "private-parent"],
        ["--limit-rows", "2"],
        ["--limit-rows", "private-id"],
        ["--y"],
        ["--allow-history"],
        ["--apply"],
        ["--rollback"],
    ],
)
def test_conflicting_modes(undo, capsys, args):
    assert forget(undo, capsys, *args, "--yes")[0] != 0 and undo.exists()


def test_busy(undo):
    with repair.open_journal(undo, apply=True):
        result = subprocess.run(
            [sys.executable, repair.__file__, "--forget-undo", "--rollback-artifact", str(undo), "--yes"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    text = result.stdout + result.stderr
    private(text)
    assert result.returncode != 0 and len(text.splitlines()) == 1 and "in use" in text
    assert undo.read_bytes() == DATA


def test_swapped(undo, capsys, monkeypatch):
    original = undo.with_name("original")
    loads = json.loads

    def swap(line):
        row = loads(line)
        if len(row) == 4:
            undo.rename(original)
            undo.write_bytes(DATA)
            undo.chmod(0o600)
            stamp = original.stat().st_mtime_ns
            os.utime(undo, ns=(stamp, stamp))
        return row

    monkeypatch.setattr(json, "loads", swap)
    assert forget(undo, capsys, "--yes")[0] != 0
    assert original.read_bytes() == undo.read_bytes() == DATA


def test_readable_by_others(undo, capsys):
    undo.chmod(0o644)
    assert forget(undo, capsys, "--yes")[0] != 0 and undo.exists()


def test_touched_while_reading(undo, capsys, monkeypatch):
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda line: (os.utime(undo), loads(line))[1])
    assert forget(undo, capsys, "--yes")[0] != 0 and undo.exists()


def test_rollback_before_forget(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    db = database(tmp_path, [(OLD, "gone", "2026")])
    before = snapshot(db)
    assert run(db, "--apply") == 0 and snapshot(db) != before
    undo = tmp_path / "undo"
    age(undo)
    assert run(db, "--rollback") == 0 and snapshot(db) == before
    capsys.readouterr()
    assert forget(undo, capsys, "--yes")[0] == 0 and not undo.exists()
    assert snapshot(db) == before
