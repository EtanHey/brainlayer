import io
import json
import os
import shlex
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from brainlayer.note_project import encode_folder
from brainlayer.vector_store import VectorStore
from tests._clock import patch_clock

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


@pytest.fixture
def busy_store(home, monkeypatch):
    import brainlayer
    from scripts import relabel_project_names as repair

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve().is_relative_to(root / "src")
    assert Path(repair.__file__).resolve() == root / "scripts/relabel_project_names.py"
    db = database(home, [("old", "invented", "2026")] * 2)
    changes = [("0", "old", "new"), ("1", "old", "new")]
    monkeypatch.setattr(repair, "plan", lambda *_: changes)
    monkeypatch.setattr(repair, "TURN_ROWS", 1)
    peer = sqlite3.connect(db, isolation_level=None, timeout=0)
    try:
        yield repair, db, peer
    finally:
        peer.close()


def busy_clock(monkeypatch, repair, pause):
    elapsed = 0

    def advance(seconds):
        nonlocal elapsed
        elapsed += pause(seconds)
        assert elapsed <= 360, "busy retry exceeded safety escape"

    # The script imports both clock functions directly. Bind only its local aliases.
    monkeypatch.setattr(repair, "time", time, raising=False)
    patch_clock(monkeypatch, repair, monotonic=lambda: elapsed, sleep=advance)
    monkeypatch.setattr(repair, "monotonic", repair.time.monotonic)
    monkeypatch.setattr(repair, "sleep", repair.time.sleep)


@pytest.mark.parametrize("mode", ["--apply", "--rollback"])
def test_busy_default_partial_resume(busy_store, monkeypatch, capsys, mode):
    repair, db, peer = busy_store
    undo = db.parent / "undo file"
    args = ["--db", str(db), "--rollback-artifact", str(undo), mode, "--allow-history"]
    if mode == "--rollback":
        assert repair.main([*args[:-2], "--apply"]) == 0
    else:
        args.extend(["--since", "2026-01-01", "--limit-rows", "2"])
    waits = []

    def pause(seconds):
        if not peer.in_transaction:
            peer.execute("BEGIN IMMEDIATE")
            return 0
        waits.append(seconds)
        if len(waits) == 3:  # Let the unbounded original finish.
            peer.rollback()
        return 60

    with monkeypatch.context() as m:
        busy_clock(m, repair, pause)
        assert repair.main(args) == 3
    assert len(waits) == 2
    error = capsys.readouterr().err
    assert "updated 1, skipped 0" in error
    assert shlex.split(error.split("Retry: ")[1])[2:] == args
    peer.rollback()
    assert [r[1] for r in snapshot(db)] == ["new", "old"]
    history = undo.read_bytes()
    assert len(repair.artifact(undo)) == 2
    assert repair.main(args) == 0
    assert undo.read_bytes().startswith(history)
    assert [r[1] for r in snapshot(db)] == ["new" if mode == "--apply" else "old"] * 2
    assert repair.main([*args[:4], "--rollback"]) == 0
    assert [r[1] for r in snapshot(db)] == ["old", "old"]


def test_busy_limit_resets_after_each_commit(busy_store, monkeypatch):
    repair, db, peer = busy_store
    peer.execute("BEGIN IMMEDIATE")
    waits = []

    def pause(seconds):
        if peer.in_transaction:
            waits.append(seconds)
            peer.rollback()
            return 0.75
        peer.execute("BEGIN IMMEDIATE")
        return seconds

    busy_clock(monkeypatch, repair, pause)
    assert run(db, "--apply", "--busy-limit-seconds", "1") == 0
    assert len(waits) == 2
    assert [r[1] for r in snapshot(db)] == ["new", "new"]


def test_busy_short_limit_clips_sleep(busy_store, monkeypatch, capsys):
    repair, db, peer = busy_store
    peer.execute("BEGIN IMMEDIATE")
    waits = []

    def pause(seconds):
        waits.append(seconds)
        assert len(waits) == 1
        return seconds

    busy_clock(monkeypatch, repair, pause)
    assert run(db, "--apply", "--busy-limit-seconds", "0.003") == 3
    assert waits == [0.003]
    assert "updated 0, skipped 0" in capsys.readouterr().err
    assert [r[1] for r in snapshot(db)] == ["old", "old"]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_busy_invalid_limit(busy_store, value, capsys):
    _, db, _ = busy_store
    with pytest.raises(SystemExit) as exc:
        run(db, "--apply", f"--busy-limit-seconds={value}")
    assert exc.value.code == 2
    assert "finite positive" in capsys.readouterr().err
    assert not (db.parent / "undo").exists()


def test_busy_does_not_retry_other_errors(busy_store, monkeypatch, capsys):
    repair, db, peer = busy_store
    peer.execute("DROP TABLE chunks")
    monkeypatch.setattr(repair, "sleep", lambda _: pytest.fail("retried a missing table"))
    assert run(db, "--apply") == 1
    assert capsys.readouterr().err == "Repair failed (OperationalError).\n"


@pytest.mark.parametrize("writer", [False, True], ids=["alone", "writer"])
def test_cli_kill_reapply_rollback(tmp_path, writer):
    import brainlayer

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve().is_relative_to(root / "src")
    assert Path.home().parent == tmp_path.parent
    assert os.environ["BRAINLAYER_TEST_PATH_PROVENANCE"] == "pytest"
    assert os.environ["BRAINLAYER_FORBID_BRAINBAR_SOCKET"] == "1"
    assert os.environ["BRAINLAYER_FORBID_EMBEDDING_MODEL"] == "1"
    db = tmp_path / "labels.db"
    undo = tmp_path / "undo.jsonl"
    cli = [sys.executable, "-B", str(root / "scripts/relabel_project_names.py"), "--db", str(db)]
    cli.extend(["--rollback-artifact", str(undo)])
    total = 8000
    expected = {}

    def insert(first, count, project):
        for key in range(first, first + count):
            expected[key] = (project, f"river habitat survey {key}", f"survey-{key}", "2026-12-28")
            peer.execute("INSERT INTO chunks VALUES (?,?,?,?,?)", (str(key), *expected[key]))
            peer.execute("INSERT INTO notes(rowid,content) VALUES (?,?)", (key, expected[key][1]))
            peer.execute("INSERT INTO tags VALUES (?,?)", (key, f"zone-{key % 7}"))

    def verify(stage):
        rows = peer.execute("SELECT * FROM chunks ORDER BY rowid").fetchall()
        assert [row[0] for row in rows] == [str(key) for key in expected]
        for chunk_id, project, *other in rows:
            key = int(chunk_id)
            original, *fields = expected[key]
            assert other == fields
            if key > total or stage == "rollback":
                assert project == original
            elif stage == "apply":
                assert project == "brainlayer"
            else:
                assert project in (original, "brainlayer")
        assert peer.execute("SELECT * FROM tags ORDER BY id").fetchall() == [
            (key, f"zone-{key % 7}") for key in expected
        ]
        assert peer.execute("SELECT rowid,content FROM notes ORDER BY rowid").fetchall() == [
            (key, row[1]) for key, row in expected.items()
        ]
        assert peer.execute("SELECT doc,offset,term FROM terms ORDER BY doc,offset").fetchall() == [
            (key, pos, word) for key, row in expected.items() for pos, word in enumerate(row[1].split())
        ]

    def lock_after_progress(previous):
        assert control.recv(1) == b"C", "child exited before a committed turn"
        assert peer.execute("SELECT project FROM chunks WHERE id=?", (previous + 1,)).fetchone()[0] == "brainlayer"
        peer.execute("BEGIN IMMEDIATE")
        done = peer.execute("SELECT count(*) FROM chunks WHERE project='brainlayer'").fetchone()[0]
        assert previous < done < total
        return done

    with closing(sqlite3.connect(db, isolation_level=None, timeout=1)) as peer:
        peer.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE chunks(id TEXT PRIMARY KEY, project TEXT, content TEXT, source_file TEXT, created_at TEXT);
            CREATE INDEX by_project ON chunks(project);
            CREATE TABLE tags(id INTEGER PRIMARY KEY, tag TEXT);
            CREATE VIRTUAL TABLE notes USING fts5(content);
            CREATE VIRTUAL TABLE terms USING fts5vocab(notes, 'instance');
            BEGIN IMMEDIATE;
        """)
        insert(1, total, OLD)
        peer.commit()
        control, remote = socket.socketpair()
        with control, remote:
            control.settimeout(7)
            helper = Path(__file__).with_name("relabel_turn_child.py")
            command = [*cli[:2], str(helper), str(remote.fileno()), *cli[3:], "--apply"]
            with subprocess.Popen(command, pass_fds=(remote.fileno(),)) as child:
                remote.close()  # EOF must be visible if the child exits early.
                try:
                    done = lock_after_progress(0)
                    if writer:
                        insert(total + 1, 13, "fieldwork")
                        peer.commit()
                        control.sendall(b"G")
                        done = lock_after_progress(done)
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=2)
                    peer.rollback()
        assert child.returncode == -9
        assert peer.execute("SELECT count(*) FROM chunks WHERE project='brainlayer'").fetchone()[0] == done
        print(f"Killed after {done}/{total} rows committed, {len(expected) - total} peer inserts")
        history = undo.read_bytes()
        assert [json.loads(line) for line in history.splitlines()] == [
            [str(key), OLD, "brainlayer"] for key in range(1, total + 1)
        ]
        verify("killed")
        for stage in ("apply", "rollback"):
            subprocess.run([*cli, f"--{stage}"], check=True, timeout=5)
            assert undo.read_bytes().startswith(history)
            verify(stage)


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
