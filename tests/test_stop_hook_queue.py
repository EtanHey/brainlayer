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
CAPTURE = HOOK.with_name("brainbar-prompt-capture.py")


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


def capture(home, *, session_id="test-session", **fields):
    subprocess.run(
        [sys.executable, str(CAPTURE)],
        input=json.dumps({"session_id": session_id, **fields}),
        text=True,
        check=True,
        env=environment(home),
    )
    return home / ".brainlayer/pending" / f"{session_id}.txt"


@pytest.mark.parametrize("reply", ["בשעה תשע בבוקר.", "OK", "", None])
def test_skipped_stop_consumes_only_its_question(tmp_path, reply):
    other = capture(tmp_path, session_id="other", prompt="What time does the train leave?")
    pending = capture(tmp_path, prompt="מתי נפתחת הספרייה ביום שלישי?")
    assert pending.is_file()
    run_hook(tmp_path, reply).check_returncode()
    assert not list((tmp_path / ".brainlayer/queue").glob("*.jsonl"))
    assert not pending.exists()
    assert other.read_text() == "What time does the train leave?"
    answer = "The picture shows a blackbird perched on a yellow post."
    run_hook(tmp_path, answer).check_returncode()
    (note,) = (tmp_path / ".brainlayer/queue").glob("*.jsonl")
    event = json.loads(note.read_text())
    assert event["has_prompt"] is False
    assert event["content"] == "Assistant: " + answer


def stored(home, answer, active):
    """Run one Stop and return the content it queued, or None."""
    queue = home / ".brainlayer/queue"
    before = set(queue.glob("*.jsonl"))
    run_hook(home, answer, stop_hook_active=active).check_returncode()
    new = [json.loads(note.read_text())["content"] for note in set(queue.glob("*.jsonl")) - before]
    return new[0] if new else None


BICYCLE, LIBRARY = "Where is the blue bicycle?", "When does the library open?"
LONG = "It is behind the green shed near the garden gate."
LATER = "The library opens at nine on Tuesday mornings."


@pytest.mark.parametrize("short", [1, 3])
def test_question_waits_for_a_later_stop_of_the_same_turn(tmp_path, short):
    capture(tmp_path, prompt=BICYCLE)
    for number in range(short):
        assert stored(tmp_path, "Done.", active=number > 0) is None
    assert stored(tmp_path, LONG, active=True) == f"User: {BICYCLE}\n\nAssistant: {LONG}"
    # It is used up, for this turn too.
    assert stored(tmp_path, LATER, active=True) == "Assistant: " + LATER


def test_question_of_a_short_answer_never_meets_a_later_turn(tmp_path):
    # The next turn reaches Stop without any capture. Its first Stop is not a continuation.
    capture(tmp_path, prompt=BICYCLE)
    assert stored(tmp_path, "Done.", active=False) is None
    assert stored(tmp_path, LATER, active=False) == "Assistant: " + LATER
    capture(tmp_path, prompt=BICYCLE)
    assert stored(tmp_path, "Done.", active=False) is None
    assert stored(tmp_path, "OK", active=False) is None
    assert stored(tmp_path, LATER, active=True) == "Assistant: " + LATER


@pytest.mark.parametrize("next_prompt", ["saved", "textless", "failed"])
def test_new_prompt_after_an_interrupted_continuation_replaces_the_question(tmp_path, next_prompt):
    capture(tmp_path, prompt=BICYCLE)
    assert stored(tmp_path, "Done.", active=False) is None
    # Another hook lets Claude go on, the person interrupts and asks something else.
    if next_prompt == "failed":
        broken_capture(tmp_path, *FAILED_SAVES["close"])
    else:
        capture(tmp_path, prompt=LIBRARY if next_prompt == "saved" else "")
    question = f"User: {LIBRARY}\n\n" if next_prompt == "saved" else ""
    assert stored(tmp_path, LATER, active=True) == f"{question}Assistant: {LATER}"
    assert not list((tmp_path / ".brainlayer/pending").iterdir())


@pytest.mark.parametrize("fields", [{}, {"prompt": ""}, {"prompt": " \n "}, {"user_message": None}])
def test_textless_submission_replaces_waiting_question(tmp_path, fields):
    pending = capture(tmp_path, user_message="What are the library hours?")
    assert pending.is_file()
    capture(tmp_path, **fields)
    assert not pending.exists()


def test_invalid_session_cannot_discard_another_prompt(tmp_path):
    pending = capture(tmp_path, prompt="When is the next train?")
    capture(tmp_path, session_id="../pending/test-session", prompt="")
    run_hook(tmp_path, "OK", session_id="../pending/test-session")
    assert pending.read_text() == "When is the next train?"


@pytest.mark.parametrize("switch", ["BRAINLAYER_HOOKS_DISABLED", "CLAUDE_NON_INTERACTIVE"])
def test_capture_inactive_leaves_no_prompt(tmp_path, switch):
    subprocess.run(
        [sys.executable, str(CAPTURE)],
        input=json.dumps({"session_id": "test-session", "prompt": "What are the library hours?"}),
        text=True,
        check=True,
        env={**environment(tmp_path), switch: "1"},
    )
    assert not (tmp_path / ".brainlayer").exists()


@pytest.mark.parametrize("field", ["prompt", "user_message"])
def test_capture_clipped_unicode_preserves_question(tmp_path, field):
    question = "איפה הספרייה? 😀\ud800 Call me later.\udfff"
    expected = "איפה הספרייה? 😀\ufffd Call me later.\ufffd"
    pending = capture(tmp_path, **{field: question})
    assert pending.read_text(encoding="utf-8") == expected
    answer = "The library is opposite the train station."
    run_hook(tmp_path, answer).check_returncode()
    (note,) = (tmp_path / ".brainlayer/queue").glob("*.jsonl")
    event = json.loads(note.read_text())
    assert event["has_prompt"] is True
    assert event["content"] == f"User: {expected}\n\nAssistant: {answer}"
    assert not pending.exists()


def test_empty_legacy_prompt_does_not_claim_an_answer(tmp_path):
    pending = tmp_path / ".brainlayer/pending/test-session.txt"
    pending.parent.mkdir(parents=True)
    pending.touch()
    answer = "The library is opposite the train station."
    run_hook(tmp_path, answer).check_returncode()
    (note,) = (tmp_path / ".brainlayer/queue").glob("*.jsonl")
    event = json.loads(note.read_text())
    assert event["content"] == "Assistant: " + answer
    assert event["has_prompt"] is False
    assert not pending.exists()


def test_capture_failed_write_leaves_no_partial_question(tmp_path):
    # Limit only the synthetic child. Its first eight bytes can reach disk before the write fails.
    script = """
import resource, runpy, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (8, 8))
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(CAPTURE)],
        input=json.dumps({"session_id": "test-session", "prompt": "When does the library open?"}),
        text=True,
        capture_output=True,
        env=environment(tmp_path),
    )
    assert result.returncode == 0 and "OSError" in result.stderr
    assert not list((tmp_path / ".brainlayer/pending").iterdir())


def broken_capture(home, setup, prompt):
    """Run the real capture hook after `setup` broke one file operation inside that child."""
    script = "import os, pathlib, runpy, sys\n" + setup + "\nrunpy.run_path(sys.argv[1], run_name='__main__')\n"
    return subprocess.run(
        [sys.executable, "-B", "-c", script, str(CAPTURE)],
        input=json.dumps({"session_id": "test-session", "prompt": prompt}),
        text=True,
        capture_output=True,
        env=environment(home),
    )


def only_event(home):
    (note,) = (home / ".brainlayer/queue").glob("*.jsonl")
    return json.loads(note.read_text())


FULL = "import resource, signal; signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
FULL += "resource.setrlimit(resource.RLIMIT_FSIZE, (8, 8))"
FAILED_SAVES = {
    # Longer than the file's buffer, so the write itself fails. A short one fails when close flushes it.
    "write": (FULL, "When does the library open? " * 300),
    "close": (FULL, "When does the library open?"),
    "replace": ("def refuse(*args): raise OSError(27, 'File too large')\nos.replace = refuse", "When does it open?"),
}


@pytest.mark.parametrize("step", FAILED_SAVES)
def test_failed_save_never_leaves_the_older_question_for_a_new_answer(tmp_path, step):
    pending = capture(tmp_path, prompt="Where is the blue bicycle?")
    result = broken_capture(tmp_path, *FAILED_SAVES[step])
    assert "OSError" in result.stderr
    assert not list(pending.parent.iterdir())
    answer = "The library opens at nine on Tuesday mornings."
    run_hook(tmp_path, answer).check_returncode()
    event = only_event(tmp_path)
    assert event["has_prompt"] is False
    assert event["content"] == "Assistant: " + answer


def assert_quiet(result):
    assert result.returncode == 0
    assert len(result.stderr.splitlines()) == 1 and len(result.stderr) < 120
    assert not any(word in result.stderr for word in ("Traceback", "library", "bicycle", "open?"))


@pytest.mark.parametrize("step", FAILED_SAVES)
def test_failed_save_ends_quietly(tmp_path, step):
    assert_quiet(broken_capture(tmp_path, *FAILED_SAVES[step]))


@pytest.mark.parametrize("prompt", ["When does the library open?", ""])
@pytest.mark.parametrize("obstacle", ["file", "locked"])
def test_unusable_pending_folder_ends_quietly(tmp_path, prompt, obstacle):
    if obstacle == "file":
        (tmp_path / ".brainlayer").touch()
        assert_quiet(broken_capture(tmp_path, "", prompt))
        return
    pending = capture(tmp_path, prompt="Where is the blue bicycle?")
    pending.chmod(0o400)
    pending.parent.chmod(0o500)
    try:
        assert_quiet(broken_capture(tmp_path, "", prompt))
    finally:
        pending.parent.chmod(0o700)


def test_capture_starts_without_tempfile(tmp_path):
    # Importing tempfile alone costs about 2 ms of the hook's 5 ms.
    check = "import atexit; atexit.register(lambda: print(sorted({'tempfile', 'random', 'shutil'} & set(sys.modules))))"
    result = broken_capture(tmp_path, check, "When does the library open?")
    assert (result.returncode, result.stdout.strip(), result.stderr) == (0, "[]", "")


def test_leftover_of_a_killed_capture_does_not_block(tmp_path):
    pending = capture(tmp_path, prompt="Where is the blue bicycle?")
    leftover = f"pathlib.Path({str(pending.parent)!r}, f'{{os.getpid()}}.tmp').write_text('older words' * 9)"
    result = broken_capture(tmp_path, leftover, "When does the library open?")
    assert (result.returncode, result.stderr) == (0, "")
    assert pending.read_text() == "When does the library open?"
    assert pending.stat().st_mode & 0o777 == 0o600
    assert list(pending.parent.iterdir()) == [pending]


def test_question_in_a_locked_folder_is_emptied(tmp_path):
    # The folder refuses removal during capture and is writable again when Stop comes.
    pending = capture(tmp_path, prompt="Where is the blue bicycle?")
    pending.parent.chmod(0o500)
    try:
        broken_capture(tmp_path, "", "When does the library open?")
    finally:
        pending.parent.chmod(0o700)
    answer = "The library opens at nine on Tuesday mornings."
    run_hook(tmp_path, answer).check_returncode()
    assert only_event(tmp_path)["content"] == "Assistant: " + answer


def test_stop_pairs_only_a_question_it_can_take_away(tmp_path):
    # Neither hook can remove or empty the older question. A later answer must not carry it.
    pending = capture(tmp_path, prompt="Where is the blue bicycle?")
    pending.chmod(0o400)
    pending.parent.chmod(0o500)
    answer = "The library opens at nine on Tuesday mornings."
    try:
        broken_capture(tmp_path, "", "When does the library open?")
        assert pending.read_text() == "Where is the blue bicycle?"
        result = run_hook(tmp_path, answer)
    finally:
        pending.parent.chmod(0o700)
    result.check_returncode()
    assert len(result.stderr.splitlines()) == 1 and "bicycle" not in result.stderr
    event = only_event(tmp_path)
    assert event["has_prompt"] is False
    assert event["content"] == "Assistant: " + answer


def test_capture_replaces_whole_prompt_with_legacy_limit(tmp_path):
    pending = capture(tmp_path, prompt="Old question.")
    capture(tmp_path, user_message="ת" * 10001, prompt="Fallback text")
    assert pending.read_text(encoding="utf-8") == "ת" * 10000
    assert list(pending.parent.iterdir()) == [pending]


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
def test_consume_prompt_before_publication_attempt(tmp_path, monkeypatch, phase):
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
    assert attempts == ([] if phase == "scrub" else [False])
    assert not pending.exists()
