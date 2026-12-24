"""The drain gives the store's write lock back after a time budget, and loses nothing by it.

Real queue files, real SQLite stores and real processes. Time is made certain by an event that
takes longer than the budget, so no test depends on how busy the machine is.
"""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import apsw
import pytest

from brainlayer import dedupe, drain
from brainlayer.drain import burn_drain_once, drain_once
from brainlayer.queue_io import enqueue_hook_chunk, enqueue_jsonl_batch, enqueue_rewind_archive_batch, enqueue_store
from brainlayer.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
BUDGET = "BRAINLAYER_DRAIN_MAX_TRANSACTION_MS"
TEXTS = (
    "The vegetable garden log says which raised beds needed extra water this morning.",
    "A geometry workshop moved its weekly meeting into the classroom beside the library.",
    "We compared the telescope photographs with a printed chart of the winter evening sky.",
    "Bread dough for the school fair has to rest overnight in the coldest kitchen corner.",
    "The bicycle club repaired eleven punctured tyres before riding along the harbour wall.",
)


def message(index, text):
    return {
        "kind": "watcher_chunk",
        "chunk_id": f"rt-budget-{index}",
        "content": text,
        "metadata": {},
        "source_file": "/fixture/session.jsonl",
        "project": "fixture",
        "content_type": "user_message",
        "value_type": "high",
        "created_at": "2026-01-02T03:04:05Z",
        "conversation_id": "fixture-session",
        "source_end_offset": 100 * (index + 1),
        "sender": "user",
        "tags": None,
        "chunk_origin": None,
    }


@pytest.fixture
def store(tmp_path, monkeypatch):
    db, queue = tmp_path / "fixture.db", tmp_path / "queue"
    with VectorStore(db):
        pass
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setenv("BRAINLAYER_DRAIN_POST_COMMIT_YIELD_MS", "0")
    return db, queue


def drained(mode, store, **options):
    db, queue = store
    if mode == "burn":
        return burn_drain_once(db_path=db, queue_dir=queue, **options).applied_events
    return drain_once(db_path=db, queue_dir=queue, **options)


def stored(db):
    with closing(sqlite3.connect(db)) as conn:
        return [row[0] for row in conn.execute("SELECT content FROM chunks ORDER BY source_end_offset")]


def queued(queue):
    return [json.loads(line) for path in sorted(queue.glob("*.jsonl")) for line in path.read_text().splitlines()]


def slow_events(monkeypatch, seconds=0.03):
    """Make each event outlast a 1 ms budget, whichever path applies it."""
    monkeypatch.setenv(BUDGET, "1")
    for name in ("_apply_event", "_apply_watcher_batch_event"):
        real = getattr(drain, name)

        def slow(*args, real=real, **kwargs):
            time.sleep(seconds)
            return real(*args, **kwargs)

        monkeypatch.setattr(drain, name, slow)


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_spent_budget_commits_what_is_applied_and_queues_the_rest_in_order(store, monkeypatch, mode):
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)

    for done in range(1, len(TEXTS) + 1):
        assert drained(mode, store) == 1
        assert stored(db) == list(TEXTS[:done])
        assert [event["content"] for event in queued(queue)] == list(TEXTS[done:])
    assert list(queue.glob("*.jsonl")) == []


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_events_inside_the_budget_still_share_one_transaction(store, monkeypatch, mode):
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    monkeypatch.setenv(BUDGET, "600000")
    assert drained(mode, store) == len(TEXTS)
    assert stored(db) == list(TEXTS) and queued(queue) == []


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_a_later_file_waits_for_the_rest_of_the_cut_file(store, monkeypatch, mode):
    """A rewind queued after its messages must not run before the last of them is stored."""
    db, queue = store
    queue.mkdir()
    first, second = queue / "a-messages.jsonl", queue / "b-rewind.jsonl"
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS[:3])], source="watcher", queue_dir=queue)
    next(queue.glob("watcher-*.jsonl")).rename(first)
    enqueue_rewind_archive_batch(
        [{"filepath": "/fixture/session.jsonl", "session_id": "fixture-session", "old_offset": 300, "new_offset": 0}],
        queue_dir=queue,
        detected_at=time.time() + 60,
    ).rename(second)
    untouched = second.read_bytes()
    slow_events(monkeypatch)

    for done in (1, 2):
        assert drained(mode, store) == 1
        assert stored(db) == list(TEXTS[:done])
        assert second.read_bytes() == untouched
    while queued(queue):
        assert drained(mode, store)
    with closing(sqlite3.connect(db)) as conn:
        # One rewind event is one update of every matching row: it is never cut in the middle.
        assert conn.execute("SELECT COUNT(*), COUNT(archived_at) FROM chunks").fetchone() == (3, 3)


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_event_that_cannot_be_stored_survives_the_cut(store, monkeypatch, mode):
    db, queue = store
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            f"CREATE TRIGGER reject BEFORE INSERT ON chunks WHEN NEW.content = '{TEXTS[0]}' "
            "BEGIN SELECT RAISE(ABORT, 'fixture constraint'); END"
        )
        conn.commit()
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS[:3])], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)

    assert drained(mode, store) == 1
    assert stored(db) == [TEXTS[1]]
    # The one that failed goes behind the one that has not had its turn.
    assert [event["content"] for event in queued(queue)] == [TEXTS[2], TEXTS[0]]


def test_maintenance_burn_keeps_going_until_the_queue_is_empty(store, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from brainlayer.maintenance import _run_burn_until_empty

    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)
    total = _run_burn_until_empty(SimpleNamespace(db_path=db, queue_dir=queue, log_path=tmp_path / "burn.log"))
    assert (total.applied_events, total.failed_files) == (len(TEXTS), 0)
    assert stored(db) == list(TEXTS) and queued(queue) == []


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_fingerprint_is_computed_before_the_write_lock(store, monkeypatch, mode):
    """Half of an insert's CPU time must not be spent while every other writer waits."""
    db, queue = store
    # Text no other test uses, so nothing is remembered from an earlier one.
    texts = [f"{text} Noted again for the {mode} run." for text in TEXTS]
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(texts)], source="watcher", queue_dir=queue)
    enqueue_store(content=f"A saved note about the {mode} run of the harbour ferry timetable.", queue_dir=queue)
    enqueue_hook_chunk(
        session_id="fixture-session",
        content=f"A prompt from the {mode} run asking where the spare lighthouse key is kept.",
        queue_dir=queue,
    )
    real, lock_was_held = dedupe._weighted_features, []

    def probe(*args, **kwargs):
        other = apsw.Connection(str(db))
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("ROLLBACK")
            lock_was_held.append(False)
        except apsw.BusyError:
            lock_was_held.append(True)
        finally:
            other.close()
        return real(*args, **kwargs)

    monkeypatch.setattr(dedupe, "_weighted_features", probe)
    monkeypatch.setenv(BUDGET, "600000")
    count = len(TEXTS) + 2
    assert drained(mode, store) == count
    assert lock_was_held == [False] * count


CRASH = """
import os, signal, sys, time
from pathlib import Path
from brainlayer import drain

mode, where, db, queue = sys.argv[1:]

def die(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

if where == "before-rewrite":
    drain._preserve_remaining_events = die
name = "_apply_event" if mode == "burn" else "_apply_watcher_batch_event"
real, calls = getattr(drain, name), []

def apply(*args, **kwargs):
    calls.append(1)
    if where == "before-commit" and len(calls) == 2:
        die()
    result = real(*args, **kwargs)
    time.sleep(0.03)
    return result

setattr(drain, name, apply)
run = drain.burn_drain_once if mode == "burn" else drain.drain_once
run(db_path=Path(db), queue_dir=Path(queue))
"""


@pytest.mark.parametrize("mode", ["once", "burn"])
@pytest.mark.parametrize("where", ["before-commit", "before-rewrite"])
def test_kill_around_the_commit_neither_loses_nor_repeats_an_event(store, monkeypatch, mode, where):
    """The process is really killed: inside the transaction, or after a cut commit and before the
    queue file is shortened. The next run finishes the file from what is on disk."""
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    before = queued(queue)
    result = subprocess.run(
        [sys.executable, "-c", CRASH, mode, where, str(db), str(queue)],
        env=os.environ | {"PYTHONPATH": str(ROOT / "src"), BUDGET: "1" if where == "before-rewrite" else "600000"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    assert queued(queue) == before
    assert stored(db) == (list(TEXTS[:1]) if where == "before-rewrite" else [])

    slow_events(monkeypatch)
    for _ in range(2 * len(TEXTS)):
        if not queued(queue):
            break
        drained(mode, store)
    assert queued(queue) == []
    assert stored(db) == list(TEXTS)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
