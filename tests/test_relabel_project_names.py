import io
import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

from brainlayer.note_project import encode_folder
from brainlayer.vector_store import VectorStore

GUEST_HOME = Path("/home/guest")
GUEST = encode_folder(str(GUEST_HOME))
OLD = f"{GUEST}--t3-worktrees-brainlayer-t3-12345678"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_search(home):
    db = home / "notes.db"
    old = OLD
    store = VectorStore(db)
    store.conn.execute(
        "INSERT INTO chunks(id, content, metadata, source_file, project) VALUES ('a','crocodile habitat observations','{}','gone',?)",
        (old,),
    )
    store.close()

    def search():
        reader = VectorStore(db, readonly=True)
        try:
            return reader.hybrid_search(None, "crocodile", project_filter="brainlayer")["ids"][0]
        finally:
            reader.close()

    assert search() == []
    from scripts import relabel_project_names as repair

    assert repair.main(["--db", str(db), "--apply", "--rollback-artifact", str(home / "undo")]) == 0
    assert search() == ["a"]


BARE = "t3-01234567-0123456789abcdef"


def session(path, *entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("invalid\n" + "".join(json.dumps(entry) + "\n" for entry in entries))
    return str(path)


def database(home, rows):
    db = home / "test.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE chunks(id TEXT PRIMARY KEY, project TEXT, source_file TEXT, created_at TEXT, content TEXT);
        CREATE INDEX idx_chunks_project ON chunks(project);
    """)
    conn.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?)",
        ((str(i), old, str(source), day, "x" * 1024) for i, (old, source, day) in enumerate(rows)),
    )
    conn.commit()
    conn.close()
    return db


def snapshot(db):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT * FROM chunks ORDER BY rowid").fetchall()
    finally:
        conn.close()


def run(db, *args):
    from scripts import relabel_project_names as repair

    return repair.main(["--db", str(db), "--rollback-artifact", str(db.parent / "undo"), *args])


def test_classes(home, monkeypatch, capsys):
    from scripts import relabel_project_names as repair

    cwd = str(GUEST_HOME / ".t3/worktrees/unknown.repo/t3-abc12345")
    folder = encode_folder(cwd)
    claude = session(home / ".claude/projects" / folder / "secret.jsonl", {"cwd": "/elsewhere"}, {"cwd": cwd + "/src"})
    codex = session(home / ".codex/sessions/a.jsonl", {"payload": {"cwd": "/home/guest/.t3/worktrees/widget/" + BARE}})
    cursor = session(home / ".cursor/sessions/b.jsonl", {"metadata": {"workspace": "/home/guest/Gits/engine"}})
    gemini = session(
        home / ".gemini/antigravity-cli/brain/test/.system_generated/logs/transcript_full.jsonl",
        {"workdir": "/home/guest/Gits/spark"},
    )
    other = session(home / ".codex/sessions/c.jsonl", {"cwd": "/tmp/random"})
    empty = session(home / ".codex/sessions/d.jsonl", {"text": "secret" * 12000}, {"cwd": "/home/guest/Gits/spark"})
    pairs = [
        (OLD, "gone"),
        (folder, claude),
        ("t3-abc12345", claude),
        (BARE, codex),
        ("t3-11111111", cursor),
        ("t3-22222222", gemini),
        ("t3-33333333", other),
        ("t3-44444444", "gone"),
        ("t3-55555555", empty),
        (f"{GUEST}-Gits-unlisted", "gone"),
        ("t3-66666666", cursor),
        ("t3-66666666", gemini),
        ("src", codex),
        ("r42", cursor),
        ("2026-10-01", cursor),
        ("real", gemini),
        ("t3-123", cursor),
    ]
    db = database(home, [(old, src, "2026-11-01") for old, src in pairs])
    initial = snapshot(db)
    before = db.read_bytes()
    calls = []
    read = repair.read_head

    def track(home, path):
        calls.append(path)
        return read(home, path)

    monkeypatch.setattr(repair, "read_head", track)
    assert run(db) == 0
    assert len(calls) == len(set(calls)) == 6
    assert db.read_bytes() == before and not (home / "undo").exists()
    out = capsys.readouterr().out
    assert "other: different session name 5" in out and "bare: left (conflict) 2" in out
    assert "secret" not in out and str(home) not in out
    assert run(db, "--apply") == 0
    assert [r[1] for r in snapshot(db)] == [
        "brainlayer",
        "unknown.repo",
        "unknown.repo",
        "widget",
        "engine",
        "spark",
        *[p[0] for p in pairs[6:]],
    ]
    assert (home / "undo").stat().st_mode & 0o777 == 0o600
    assert run(db, "--rollback") == 0
    assert snapshot(db) == initial


def test_no_escape(home):
    outside = home / "outside"
    target = session(outside / "session.jsonl", {"cwd": "/home/guest/Gits/unsafe"})
    root = home / ".codex/sessions"
    root.mkdir(parents=True)
    (root / "linked").symlink_to(outside)
    (root / "alias.jsonl").symlink_to(target)
    (home / ".cursor").symlink_to(home / ".codex")
    paths = [
        target,
        root / "linked/session.jsonl",
        root / "alias.jsonl",
        root / "../../outside/session.jsonl",
        home / ".cursor/sessions/alias.jsonl",
    ]
    db = database(home, [(BARE, p, "2026") for p in paths])
    assert run(db, "--apply") == 0
    assert not (home / "undo").read_bytes()


def test_resume_race_and_undo(home, monkeypatch):
    from scripts import relabel_project_names as repair

    db = database(home, [(OLD, "gone", "2026-12-01")] * 5)
    initial = snapshot(db)
    publish = repair.artifact

    def race(path, changes):
        publish(path, changes)
        assert len(path.read_text().splitlines()) == 5
        conn = sqlite3.connect(db, isolation_level=None)
        conn.execute("UPDATE chunks SET project='manual' WHERE id='1'")
        conn.close()

    def stop(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(repair, "artifact", race)
        m.setattr(repair, "TURN_ROWS", 2)
        m.setattr(repair, "sleep", stop)
        assert run(db, "--apply") == 130
    assert [r[1] for r in snapshot(db)] == ["brainlayer", "manual", OLD, OLD, OLD]
    first = (home / "undo").read_bytes()
    assert run(db, "--apply") == 0
    assert (home / "undo").read_bytes().startswith(first)
    assert [r[1] for r in snapshot(db)] == ["brainlayer", "manual", *(["brainlayer"] * 3)]
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("UPDATE chunks SET project='later' WHERE id='3'")
    conn.close()
    assert run(db, "--rollback") == 0
    assert [r[1] for r in snapshot(db)] == [OLD, "manual", OLD, "later", OLD]
    assert snapshot(db)[0] == initial[0]


def test_history_dates_limit_and_private_artifact(home, capsys):
    db = database(home, [(OLD, "gone", day) for day in ["2026-09-30", "2026-10-01", "2026-11-01"]])
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("CREATE TRIGGER chunks_bitemporal_update AFTER UPDATE ON chunks BEGIN SELECT 1; END")
    conn.close()
    assert run(db, "--apply") == 1
    assert "--allow-history" in capsys.readouterr().err
    args = ["--apply", "--allow-history", "--since", "2026-10-01", "--limit-rows", "1"]
    (home / "undo").touch()
    (home / "undo").chmod(0o644)
    assert run(db, *args) == 1
    (home / "undo").chmod(0o600)
    assert run(db, *args) == 0
    assert [r[1] for r in snapshot(db)] == [OLD, "brainlayer", OLD]


def test_write_turns(home, monkeypatch):
    from scripts import relabel_project_names as repair

    db = database(home, [(OLD, "gone", "2026")] * 20000)
    peer = sqlite3.connect(db, isolation_level=None, timeout=0)
    peer.execute("PRAGMA journal_mode=WAL")
    peer.execute("CREATE TABLE visits(t REAL)")
    peer.execute("BEGIN IMMEDIATE")
    pause = time.sleep
    visits = []

    def other_writer(seconds):
        if peer.in_transaction:
            peer.commit()
        else:
            peer.execute("INSERT INTO visits VALUES (?)", (time.monotonic(),))
            visits.append(Path(str(db) + "-wal").stat().st_size)
        pause(seconds)

    monkeypatch.setattr(repair, "sleep", other_writer)
    load = os.getloadavg()
    start = time.monotonic()
    try:
        assert run(db, "--apply") == 0
        print(
            "20k seconds",
            time.monotonic() - start,
            "load",
            load,
            "peak sampled WAL",
            max(visits),
            "final WAL",
            Path(str(db) + "-wal").stat().st_size,
            "peer writes",
            len(visits),
        )
        assert len(visits) >= 19
        assert peer.execute("SELECT count(*) FROM chunks WHERE project='brainlayer'").fetchone()[0] == 20000
    finally:
        peer.close()


def test_resume_matches_uninterrupted(home, monkeypatch):
    from scripts import relabel_project_names as repair

    second = home / "second"
    second.mkdir()
    rows = [(OLD, "gone", "2026")] * 7
    db = database(home, rows)
    control = database(second, rows)
    initial = snapshot(db)
    assert run(control, "--apply") == 0

    def stop(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(repair, "TURN_ROWS", 2)
        m.setattr(repair, "sleep", stop)
        assert run(db, "--apply") == 130
    assert snapshot(db) != initial and snapshot(db) != snapshot(control)
    assert run(db, "--apply") == 0
    assert snapshot(db) == snapshot(control)
    assert run(db, "--rollback") == 0
    assert snapshot(db) == initial


def test_unsafe_or_corrupt_undo_never_writes(home):
    db = database(home, [(OLD, "gone", "2026")])
    initial = snapshot(db)
    undo = home / "undo"
    undo.symlink_to(db)
    assert run(db, "--apply") == 1
    assert snapshot(db) == initial
    undo.unlink()
    undo.touch(mode=0o600)
    undo.write_text('["id","old","new"]\n[')
    assert run(db, "--apply") == 1
    assert run(db, "--rollback") == 1
    assert snapshot(db) == initial
    assert undo.read_text() == '["id","old","new"]\n['


@pytest.mark.parametrize("unlink_fails", [False, True])
@pytest.mark.parametrize("step", ["fchmod", "damaged", "read", "write", "fsync", "replace"])
def test_failed_undo_file_keeps_the_old_one_and_the_first_error(tmp_path, monkeypatch, step, unlink_fails):
    from scripts import relabel_project_names as repair

    undo = tmp_path / "undo.jsonl"
    undo.write_text('["a", "b", "c"]\n' + ("[" if step == "damaged" else ""))
    undo.chmod(0o600)
    before = undo.read_bytes()
    temporary, open_path = repair.tempfile.NamedTemporaryFile, Path.open

    def fail(*args, **kwargs):
        raise OSError(step)

    def unwritable(*args, **kwargs):
        out = temporary(*args, **kwargs)
        out.write = fail
        return out

    class Unreadable(io.BytesIO):
        __next__ = fail

    with monkeypatch.context() as patch:
        if step == "write":
            patch.setattr(repair.tempfile, "NamedTemporaryFile", unwritable)
        elif step == "read":
            patch.setattr(Path, "open", lambda p, *a, **k: Unreadable() if p == undo else open_path(p, *a, **k))
        elif step != "damaged":
            patch.setattr(repair.os, step, fail)
        if unlink_fails:
            patch.setattr(repair.os, "unlink", lambda *a, **k: fail_unlink())
        with pytest.raises(ValueError if step == "damaged" else OSError) as stop:
            repair.artifact(undo, [("id", "old", "new")])
    assert step == "damaged" or str(stop.value) == step
    assert undo.read_bytes() == before
    assert len(list(tmp_path.iterdir())) == (2 if unlink_fails else 1)


def fail_unlink():
    raise PermissionError("unlink")


def test_undo_file_is_whole_when_only_the_folder_sync_fails(tmp_path, monkeypatch):
    from scripts import relabel_project_names as repair

    undo = tmp_path / "undo.jsonl"
    undo.write_text('["a", "b", "c"]\n')
    undo.chmod(0o600)
    sync, calls = os.fsync, []

    def second_fails(handle):
        calls.append(handle)
        if len(calls) == 2:
            raise OSError("folder")
        sync(handle)

    with monkeypatch.context() as patch:
        patch.setattr(repair.os, "fsync", second_fails)
        with pytest.raises(OSError, match="folder"):
            repair.artifact(undo, [("id", "old", "new")])
    assert repair.artifact(undo) == [("id", "new", "old"), ("a", "c", "b")]
    assert list(tmp_path.iterdir()) == [undo]
