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


def test_explicit_db_never_resolves_the_default(home, monkeypatch):
    from scripts import relabel_project_names as repair

    db = database(home, [(OLD, "gone", "2026")])
    monkeypatch.setattr(repair, "resolve_db_path", lambda: pytest.fail("looked up the default store"))
    assert run(db) == run(db, "--apply") == run(db, "--rollback") == 0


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


def test_lossy_folder_requires_its_own_evidence(home, capsys):
    cwd = "/home/guest/.t3/worktrees/orchard.tools/t3-abc12345"
    folder = encode_folder(cwd)
    assert folder == encode_folder(cwd.replace("orchard.tools", "orchard_tools"))
    assert folder == encode_folder(cwd.replace("orchard.tools", "orchard-tools"))
    source = session(home / ".claude/projects" / folder / "proof.jsonl", {"cwd": cwd})
    config = home / ".config/brainlayer/scopes.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("scopes:\n  ~/Gits/mapped.repo: orchard-mapped\n")
    rows = [
        (folder, "gone"),
        (folder, source),
        (encode_folder(cwd.replace("orchard.tools", "mapped.repo")), "gone"),
        (encode_folder(cwd.replace("orchard.tools", "fruit42")), "gone"),
        (encode_folder(cwd.replace("orchard.tools", "private-name")), "gone"),
    ]
    db = database(home, [(old, src, "2026") for old, src in rows])
    initial = snapshot(db)
    assert run(db) == 0
    preview = capsys.readouterr().out
    assert "path: left (ambiguous spelling) 2" in preview
    assert all(value not in preview for value in (folder, cwd, "private-name", source, initial[0][-1]))
    assert snapshot(db) == initial
    assert run(db, "--apply") == 0
    assert [r[1] for r in snapshot(db)] == [folder, "orchard.tools", "orchard-mapped", "fruit42", rows[-1][0]]
    assert run(db, "--rollback") == 0
    assert snapshot(db) == initial


@pytest.mark.parametrize("later", ["seen_count", "tags", "importance", "added_column"])
def test_undo_ignores_unrelated_changes(home, later):
    db = database(home, [(OLD, "source", "2026")])
    with closing(sqlite3.connect(db, isolation_level=None)) as peer:
        peer.executescript("""
            ALTER TABLE chunks ADD COLUMN seen_count INTEGER DEFAULT 0;
            ALTER TABLE chunks ADD COLUMN tags TEXT;
            ALTER TABLE chunks ADD COLUMN importance REAL;
        """)
        assert run(db, "--apply") == 0
        if later == "added_column":
            peer.execute("ALTER TABLE chunks ADD COLUMN later_release TEXT DEFAULT 'ok'")
        else:
            peer.execute(f"UPDATE chunks SET {later}=?", ("new tag" if later == "tags" else 9,))
        edited = snapshot(db)[0]
        assert run(db, "--rollback") == 0
        assert snapshot(db)[0] == (edited[0], OLD, *edited[2:])


def test_changed_since_run_warns_and_preserves_only_conflicts(home, capsys):
    db = database(home, [(OLD, "gone", "2026")] * 7)
    with closing(sqlite3.connect(db, isolation_level=None)) as peer:
        peer.execute("ALTER TABLE chunks ADD COLUMN conversation_id TEXT")
        assert run(db, "--apply") == 0
        peer.executescript("""
            UPDATE chunks SET content='replacement' WHERE id='0';
            UPDATE chunks SET created_at='later' WHERE id='1';
            UPDATE chunks SET source_file='new source' WHERE id='2';
            UPDATE chunks SET conversation_id='different' WHERE id='3';
            UPDATE chunks SET project='manual' WHERE id='4';
            DELETE FROM chunks WHERE id='5';
        """)
    edited = snapshot(db)
    capsys.readouterr()
    assert run(db, "--rollback") != 0
    result = capsys.readouterr()
    assert "6 changed since the run" in result.err and "updated 1, skipped 0" in result.out
    assert "replacement" not in result.err
    assert snapshot(db)[:-1] == edited[:-1]
    assert snapshot(db)[-1][1] == OLD


def test_round_one_record_refuses_entire_file_before_any_write(home, capsys):
    db = database(home, [(OLD, "source", "2026"), ("brainlayer", "gone", "2026")])
    assert run(db, "--apply") == 0
    before = snapshot(db)
    undo = home / "undo"
    with undo.open("a") as stream:
        stream.write(json.dumps(["1", OLD, "brainlayer", "0" * 64]) + "\n")
    history = undo.read_bytes()
    assert run(db, "--rollback") != 0
    assert "whole-row" in capsys.readouterr().err
    assert snapshot(db) == before and undo.read_bytes() == history


@pytest.mark.parametrize("interrupted", [True, False])
def test_undo_preserves_replacement_even_with_same_id_and_project(home, monkeypatch, interrupted):
    from scripts import relabel_project_names as repair

    db = database(home, [(OLD, "same-source", "2026")] * 2)
    with closing(sqlite3.connect(db, isolation_level=None)) as peer:
        peer.execute("PRAGMA journal_mode=WAL")

        def replace():
            peer.execute("UPDATE chunks SET content='replacement', project='brainlayer' WHERE id='1'")

        if interrupted:

            def interrupt(seconds):
                if not peer.in_transaction:
                    assert peer.execute("SELECT project FROM chunks WHERE id='0'").fetchone() == ("brainlayer",)
                    peer.execute("BEGIN IMMEDIATE")
                    replace()

            with monkeypatch.context() as patch:
                patch.setattr(repair, "TURN_ROWS", 1)
                patch.setattr(repair, "sleep", interrupt)
                assert run(db, "--apply", "--busy-limit-seconds", "0.01") == 3
            peer.commit()
        else:
            assert run(db, "--apply") == 0
            replace()
        assert run(db, "--rollback") == (0 if interrupted else 4)
        assert [r[1] for r in snapshot(db)] == [OLD, "brainlayer"]
        history = (home / "undo").read_text()
        assert [json.loads(line)[0] for line in history.splitlines()] == (["0"] if interrupted else ["0", "1"])
        assert "same-source" not in history and "x" * 100 not in history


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
    assert len(undo.read_bytes().splitlines()) == (1 if mode == "--apply" else 2)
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
        journal = [json.loads(line) for line in history.splitlines()]
        assert [row[:3] for row in journal] == [[str(key), OLD, "brainlayer"] for key in range(1, done + 1)]
        assert all(len(row) == 4 and row[3].startswith("v2:") and len(row[3]) == 67 for row in journal)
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
    plan = repair.plan

    def race(*args):
        changes = plan(*args)
        assert len(changes) == 5
        conn = sqlite3.connect(db, isolation_level=None)
        conn.execute("UPDATE chunks SET project='manual' WHERE id='1'")
        conn.close()
        return changes

    def stop(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(repair, "plan", race)
        m.setattr(repair, "TURN_ROWS", 2)
        m.setattr(repair, "sleep", stop)
        assert run(db, "--apply") == 130
    assert [r[1] for r in snapshot(db)] == ["brainlayer", "manual", OLD, OLD, OLD]
    first = (home / "undo").read_bytes()
    assert [json.loads(line)[0] for line in first.splitlines()] == ["0"]
    assert run(db, "--apply") == 0
    assert (home / "undo").read_bytes().startswith(first)
    assert [r[1] for r in snapshot(db)] == ["brainlayer", "manual", *(["brainlayer"] * 3)]
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("UPDATE chunks SET project='later' WHERE id='3'")
    conn.close()
    assert run(db, "--rollback") == 4
    assert [r[1] for r in snapshot(db)] == [OLD, "manual", OLD, "later", OLD]
    assert snapshot(db)[0] == initial[0]


def test_legacy_undo_and_new_records_can_share_a_file(home, capsys):
    db = database(home, [("brainlayer", "gone", "2026"), (OLD, "gone", "2026")])
    undo = home / "undo"
    undo.write_text(json.dumps(["0", OLD, "brainlayer"]))
    undo.chmod(0o600)
    assert run(db, "--apply") == 0
    assert [len(json.loads(line)) for line in undo.read_text().splitlines()] == [3, 4]
    assert run(db, "--rollback") == 0
    assert [r[1] for r in snapshot(db)] == [OLD, OLD]
    assert "id and project only" in capsys.readouterr().err


def test_undo_ignores_same_text_from_a_different_source(home):
    db = database(home, [(OLD, "original", "2026")])
    assert run(db, "--apply") == 0
    with closing(sqlite3.connect(db, isolation_level=None)) as peer:
        peer.execute("UPDATE chunks SET source_file='replacement'")
    edited = snapshot(db)
    assert run(db, "--rollback") == 4
    assert snapshot(db) == edited


def test_busy_commit_does_not_publish_uncommitted_rows(home):
    db = database(home, [(OLD, "gone", "2026")])
    initial = snapshot(db)
    undo = home / "undo"
    undo.write_text('["earlier", "old", "new"]\n')
    undo.chmod(0o600)
    saved = undo.read_bytes()
    with closing(sqlite3.connect(db, isolation_level=None)) as reader:
        # A rollback-journal reader permits BEGIN IMMEDIATE and the UPDATE,
        # then holds off COMMIT until the repair exhausts its busy budget.
        assert reader.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        reader.execute("BEGIN")
        assert reader.execute("SELECT * FROM chunks").fetchall() == initial
        assert run(db, "--apply", "--busy-limit-seconds", "0.01") == 3
    assert snapshot(db) == initial
    assert undo.read_bytes() == saved


def test_batches_append_to_the_same_private_file(home, monkeypatch):
    from scripts import relabel_project_names as repair

    db = database(home, [(OLD, "gone", "2026")] * 4)
    undo = home / "undo"
    undo.touch(mode=0o600)
    sizes = []
    with undo.open("rb") as reader, monkeypatch.context() as patch:

        def observe(_):
            assert os.path.samestat(os.fstat(reader.fileno()), undo.stat())
            sizes.append(len(reader.readlines()))

        patch.setattr(repair, "TURN_ROWS", 1)
        patch.setattr(repair, "sleep", observe)
        assert run(db, "--apply") == 0
        observe(0)
    assert sizes == [1, 1, 1, 1]
    assert run(db, "--rollback") == 0
    assert [r[1] for r in snapshot(db)] == [OLD] * 4


@pytest.mark.parametrize("resume", [False, True])
def test_torn_last_line_is_discarded_before_replay_or_append(home, resume, capsys):
    db = database(home, [(OLD, "gone", "2026")] * 2)
    initial = snapshot(db)
    assert run(db, "--apply", "--limit-rows", "1") == 0
    undo = home / "undo"
    committed = undo.read_bytes()
    with undo.open("ab") as stream:
        stream.write(b'["1","obsolete","brainlayer","abcd')
    if resume:
        assert run(db, "--apply") == 0
    assert run(db, "--rollback") == 0
    assert "incomplete" in capsys.readouterr().err.lower()
    assert snapshot(db) == initial
    assert undo.read_bytes().startswith(committed)
    assert [json.loads(line)[0] for line in undo.read_bytes().splitlines()] == (["0", "1"] if resume else ["0"])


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
    undo.write_text('["id","old","new"]\n[\n')
    assert run(db, "--apply") == 1
    assert run(db, "--rollback") == 1
    assert snapshot(db) == initial
    assert undo.read_text() == '["id","old","new"]\n[\n'


@pytest.mark.parametrize("step", ["write", "short write", "fsync", "folder", "hard link", "symlink"])
def test_failed_undo_file_keeps_previous_records_and_uncommitted_rows(home, monkeypatch, step):
    db = database(home, [(OLD, "gone", "2026")])
    initial = snapshot(db)
    undo = home / "undo"
    undo.write_text('["a", "b", "c"]\n')
    undo.chmod(0o600)
    before = undo.read_bytes()
    write, sync = os.write, os.fsync

    def fail_write(fd, data):
        if step == "short write":
            return write(fd, data[:5])
        raise OSError("disk full")

    def fail_sync(fd):
        if os.path.samestat(os.fstat(fd), undo.stat()) == (step == "fsync"):
            raise OSError(step)
        sync(fd)

    with monkeypatch.context() as patch:
        if step in ("write", "short write"):
            patch.setattr(os, "write", fail_write)
        elif step in ("folder", "fsync"):
            patch.setattr(os, "fsync", fail_sync)
        elif step == "hard link":
            os.link(undo, home / "other")
        else:
            undo.rename(home / "other")
            undo.symlink_to(home / "other")
        assert run(db, "--apply") == 1
    assert snapshot(db) == initial
    assert undo.read_bytes() == before


def test_cleanup_error_preserves_the_original_append_error(home, monkeypatch):
    from scripts import relabel_project_names as repair

    def fail(*args):
        raise OSError("write failed")

    def cleanup(*args):
        raise PermissionError("cleanup")

    with closing(sqlite3.connect(":memory:")) as db, repair.open_journal(home / "undo", apply=True) as (journal, _):
        db.execute("BEGIN")
        monkeypatch.setattr(os, "write", fail)
        monkeypatch.setattr(os, "ftruncate", cleanup)
        with pytest.raises(OSError, match="write failed"):
            repair.append_batch(db, journal, [("id", "old", "new")])
