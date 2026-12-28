"""Real Stop process, isolated home and queue."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "hooks/brainbar-stop-index.py"


def environment(home):
    return {"HOME": str(home), "PATH": os.defpath, "BRAINLAYER_DB": str(home / "locked.db")}


def turn(text):
    return json.dumps({"session_id": "test-session", "last_assistant_message": text, "cwd": "/work/demo"})


def test_busy_writer(tmp_path):
    with sqlite3.connect(tmp_path / "locked.db") as conn:
        conn.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT)")
        conn.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        subprocess.run(
            [sys.executable, str(HOOK)],
            env=environment(tmp_path),
            input=turn("x" * 1000),
            text=True,
            check=True,
            timeout=10,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 2
        (note,) = (tmp_path / ".brainlayer/queue").glob("*.jsonl")
        assert json.loads(note.read_text())["content"] == "Assistant: " + "x" * 1000


def test_unicode_and_prompt_survive_drain(tmp_path, monkeypatch):
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    pending = tmp_path / ".brainlayer/pending/test-session.txt"
    pending.parent.mkdir(parents=True)
    pending.write_text("שאלה", encoding="utf-8")
    message = "Response with emoji 😀 and lone surrogate \ud800.  \n"
    subprocess.run([sys.executable, str(HOOK)], env=environment(tmp_path), input=turn(message), text=True, check=True)
    assert not pending.exists()
    assert not (tmp_path / "locked.db").exists()
    queue = tmp_path / ".brainlayer/queue"
    (note,) = queue.glob("*.jsonl")
    event = json.loads(note.read_text())
    db = tmp_path / "drained.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    assert drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "log") == 1
    with sqlite3.connect(db) as conn:
        content, metadata = conn.execute("SELECT content,metadata FROM chunks").fetchone()
    assert content == "User: שאלה\n\nAssistant: " + message.replace("\ud800", "\ufffd")
    assert json.loads(metadata) == dict(
        session_id="test-session", id_digest=event["content_hash"], cwd="/work/demo", has_prompt=True
    )


def test_failed_publication_is_visible(tmp_path):
    queue = tmp_path / ".brainlayer/queue"
    queue.parent.mkdir()
    queue.touch()
    message = "private text that must not reach diagnostics"
    result = subprocess.run(
        [sys.executable, str(HOOK)], env=environment(tmp_path), input=turn(message), text=True, capture_output=True
    )
    assert result.returncode == 1
    assert "could not queue" in result.stderr and message not in result.stderr
    assert len(result.stderr.splitlines()) == 1


def test_kill_during_publication(tmp_path):
    # Stop only this synthetic child, at each boundary of the real queue publisher.
    import signal

    from brainlayer.drain import _clean_stop_temporaries

    script = """
import os, runpy, signal, stat, sys
sync, replace = os.fsync, os.replace
def stop(phase):
    if phase == sys.argv[2]:
        os.kill(os.getpid(), signal.SIGKILL)
def barrier(fd):
    if stat.S_ISREG(os.fstat(fd).st_mode):
        stop("written")
        sync(fd)
        stop("synced")
    else:
        sync(fd)
def publish(src, dst):
    stop("before")
    replace(src, dst)
    stop("after")
os.fsync, os.replace = barrier, publish
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    secret = "gh" + "p_" + "A1bc" * 9
    for index, phase in enumerate(["written", "synced", "before", "after"] * 10):
        home = tmp_path / str(index)
        result = subprocess.run(
            [sys.executable, "-c", script, str(HOOK), phase],
            env={**environment(home), "BRAINLAYER_MASK_PERSONAL_NUMBERS": "labelled"},
            input=turn("Synthetic credential example: " + secret + " and Bank account 12345678"),
            text=True,
        )
        assert result.returncode == -signal.SIGKILL
        queue = home / ".brainlayer/queue"
        (path,) = queue.iterdir()
        assert path.suffix == (".jsonl" if phase == "after" else ".tmp")
        data = path.read_text()
        assert secret not in data and "12345678" not in data
        assert data.endswith("\n") and json.loads(data)["kind"] == "hook_chunk"
        os.utime(path, (1, 1))
        _clean_stop_temporaries(queue)
        assert path.exists() == (phase == "after")


def run_hook(home, text, **fields):
    payload = {**json.loads(turn(text)), **fields}
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env={**environment(home), "BRAINLAYER_MASK_PERSONAL_NUMBERS": "labelled"},
    )


@pytest.mark.parametrize(
    "answers",
    [
        ["היום שתלנו עץ זית ליד הגדר שבקצה החצר", "מחר ניסע ברכבת לבקר את המשפחה בירושלים"],
        [
            'Here is a protocol example {"jsonrpc": "2.0"} in prose.',
            "BrainLayer unavailable while we restart the service.",
        ],
    ],
)
def test_distinct_turns_survive_real_drain(tmp_path, monkeypatch, answers):
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "notes.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "labelled")
    cwd = "/work/bank account 12345678"
    transcript = cwd + "/t.jsonl"
    queue = tmp_path / ".brainlayer/queue"
    for text in answers:
        run_hook(tmp_path, text, cwd=cwd, transcript_path=transcript).check_returncode()
        (note,) = queue.glob("*.jsonl")
        event = json.loads(note.read_text())
        assert (event["cwd"], event["source_file"], event["project"]) == (cwd, transcript, Path(cwd).name)
        assert drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "log") == 1
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT content,project,source_file,metadata FROM chunks ORDER BY rowid").fetchall()
    assert [row[0] for row in rows] == ["Assistant: " + text for text in answers]
    for _, project, source, meta in rows:
        assert (project, source, json.loads(meta)["cwd"]) == (Path(cwd).name, transcript, cwd)


def test_scrubbed_cwd_and_refused_identifier(tmp_path):
    secret = "gh" + "p_" + "A1bc" * 9
    run_hook(tmp_path, "A harmless answer for this synthetic test.", cwd="/work/" + secret + "/demo").check_returncode()
    queue = tmp_path / ".brainlayer/queue"
    (note,) = queue.glob("*.jsonl")
    assert secret not in note.read_text()
    result = run_hook(tmp_path, "This turn must never be queued under this identifier.", session_id=secret)
    assert result.returncode == 1 and secret not in result.stderr
    assert list(queue.iterdir()) == [note]


@pytest.mark.parametrize("bad_encoding", [True, False])
def test_bad_prompt_keeps_answer(tmp_path, bad_encoding):
    pending = tmp_path / ".brainlayer/pending/test-session.txt"
    pending.parent.mkdir(parents=True)
    if bad_encoding:
        pending.write_bytes(b"private prompt\xff")
    else:
        pending.mkdir()
    text = "Private response that should still reach storage."
    result = run_hook(tmp_path, text)
    result.check_returncode()
    assert len(result.stderr.splitlines()) == 1 and "private" not in result.stderr.lower()
    (note,) = (tmp_path / ".brainlayer/queue").glob("*.jsonl")
    event = json.loads(note.read_text())
    assert event["content"] == "Assistant: " + text and event["has_prompt"] is False
    if bad_encoding:
        assert not pending.exists()


@pytest.mark.parametrize("phase", ["success", "write", "directory", "scrub"])
def test_consume_prompt_after_publication_attempt(tmp_path, monkeypatch, phase):
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("stop", HOOK)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    monkeypatch.delenv("BRAINLAYER_HOOKS_DISABLED", raising=False)
    monkeypatch.delenv("CLAUDE_NON_INTERACTIVE", raising=False)
    monkeypatch.setattr(hook, "PENDING_DIR", tmp_path)
    pending = tmp_path / "test-session.txt"
    pending.write_text("First question")
    attempts = []

    def publish(event, **kwargs):
        attempts.append(pending.exists())
        if phase == "write":
            raise OSError()
        if phase == "directory":
            raise hook.PublishedQueueSyncError(tmp_path / "note.jsonl", OSError())

    def refuse(*args, **kwargs):
        raise ValueError()

    if phase == "scrub":
        monkeypatch.setattr(hook.secret_scrub, "scrub_for_storage", refuse)
    monkeypatch.setattr(hook, "enqueue_jsonl", publish)
    monkeypatch.setattr(sys, "stdin", io.StringIO(turn("A long enough answer to the first question.")))
    assert hook.main() == (None if phase == "success" else 1)
    assert attempts == ([] if phase == "scrub" else [True])
    assert not pending.exists()
