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
    monkeypatch.setattr(drain, "_SPENT_BUDGET_PAUSE_SECONDS", 0.0, raising=False)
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


def refuse(db, *texts):
    """The store itself refuses these texts, as it would an event with bad data."""
    with closing(sqlite3.connect(db)) as conn:
        for text in texts:
            conn.execute(
                f"CREATE TRIGGER refuse_{TEXTS.index(text)} BEFORE INSERT ON chunks WHEN NEW.content = '{text}' "
                "BEGIN SELECT RAISE(ABORT, 'fixture constraint'); END"
            )
        conn.commit()


@pytest.fixture
def tries(monkeypatch):
    """How many events each transaction tried, in order."""
    counts = []
    real_open, real_apply = drain._open_connection, drain._apply_event

    def opened(*args, **kwargs):
        counts.append(0)
        return real_open(*args, **kwargs)

    def tried(*args, **kwargs):
        counts[-1] += 1
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(drain, "_open_connection", opened)
    monkeypatch.setattr(drain, "_apply_event", tried)
    return counts


def test_spent_budget_commits_what_is_applied_and_queues_the_rest_in_order(store, monkeypatch):
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)

    for done in range(1, len(TEXTS) + 1):
        assert drained("once", store) == 1
        assert stored(db) == list(TEXTS[:done])
        assert [event["content"] for event in queued(queue)] == list(TEXTS[done:])
    assert list(queue.glob("*.jsonl")) == []


def test_burn_gives_the_lock_back_between_events_and_finishes_its_batch(store, monkeypatch, tries):
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    monkeypatch.setenv(BUDGET, "0")
    assert drained("burn", store) == len(TEXTS)
    assert tries == [1] * len(TEXTS)
    assert stored(db) == list(TEXTS) and list(queue.glob("*.jsonl")) == []


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_events_inside_the_budget_still_share_one_transaction(store, monkeypatch, mode):
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    monkeypatch.setenv(BUDGET, "600000")
    assert drained(mode, store) == len(TEXTS)
    assert stored(db) == list(TEXTS) and queued(queue) == []


def six_messages(source="/fixture/session.jsonl", prefix=""):
    texts = [*TEXTS, "The night train to the coast now leaves from the platform beside the clock tower."]
    name = Path(source).stem
    return [
        message(i, f"{prefix}{text}") | {"chunk_id": f"rt-{name}-{i}", "source_file": source}
        for i, text in enumerate(texts)
    ]


def rewind(queue, source="/fixture/session.jsonl"):
    intent = {"filepath": source, "session_id": "fixture-session", "old_offset": 600, "new_offset": 0}
    return enqueue_rewind_archive_batch([intent], queue_dir=queue)


def archived(db, source="/fixture/session.jsonl"):
    with closing(sqlite3.connect(db)) as conn:
        query = "SELECT COUNT(*), COUNT(archived_at) FROM chunks WHERE source_file = ?"
        return conn.execute(query, (source,)).fetchone()


@pytest.mark.parametrize("mode", ["once", "burn"])
@pytest.mark.parametrize("cut", ["row-cap", "every-event", "fifth-event"])
def test_a_rewind_waits_for_every_older_event_of_its_transcript(store, monkeypatch, mode, cut):
    """Six messages are one more than a normal transaction takes. A rewind that runs after five
    would leave the sixth visible for good."""
    db, queue = store
    events = six_messages()
    enqueue_jsonl_batch(events, source="watcher", queue_dir=queue)
    rewind(queue)
    if cut == "every-event":
        monkeypatch.setenv(BUDGET, "0")
    elif cut == "fifth-event":  # the time runs out on the last row the row cap allows
        monkeypatch.setenv(BUDGET, "300")
        real = drain._apply_event

        def slow_fifth(conn, event):
            time.sleep(0.4 if event.get("content") == events[4]["content"] else 0)
            return real(conn, event)

        monkeypatch.setattr(drain, "_apply_event", slow_fifth)

    for _ in range(20):
        if not queued(queue):
            break
        assert drained(mode, store)
    assert queued(queue) == []
    assert archived(db) == (6, 6)


def test_only_the_rewind_of_an_unfinished_transcript_waits(store):
    db, queue = store
    enqueue_jsonl_batch(six_messages(), source="watcher", queue_dir=queue)
    own = rewind(queue)
    others = six_messages("/fixture/another.jsonl", "Second notebook: ")[:3]
    enqueue_jsonl_batch(others, source="watcher", queue_dir=queue)
    rewind(queue, "/fixture/another.jsonl")
    assert drained("once", store) == 5 + 3 + 1
    assert archived(db) == (5, 0)
    assert archived(db, "/fixture/another.jsonl") == (3, 3)
    assert own.exists()


def test_a_file_that_keeps_failing_stops_only_its_own_rewind(store, monkeypatch):
    db, queue = store
    enqueue_jsonl_batch(six_messages(), source="watcher", queue_dir=queue)
    own = rewind(queue)
    others = six_messages("/fixture/another.jsonl", "Second notebook: ")[:3]
    enqueue_jsonl_batch(others, source="watcher", queue_dir=queue)
    rewind(queue, "/fixture/another.jsonl")
    real = drain._apply_event

    def broken(conn, event):
        if event.get("kind") == "watcher_chunk" and event["source_file"] == "/fixture/session.jsonl":
            raise RuntimeError("fixture: this file cannot be applied")
        return real(conn, event)

    monkeypatch.setattr(drain, "_apply_event", broken)
    assert [drained("once", store) for _ in range(3)] == [4, 0, 0]
    assert archived(db, "/fixture/another.jsonl") == (3, 3)
    assert own.exists() and len(queued(queue)) == 7


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_a_refused_event_does_not_hold_its_rewind_back_for_good(store, mode):
    db, queue = store
    refuse(db, TEXTS[1])
    enqueue_jsonl_batch(six_messages(), source="watcher", queue_dir=queue)
    rewind(queue)
    for _ in range(4):
        drained(mode, store)
    assert archived(db) == (5, 5)
    assert [event["content"] for event in queued(queue)] == [TEXTS[1]]


GOOD = "The museum lends its smaller globes to schools for one term."


def enqueue_refused_then_good(db, queue):
    refuse(db, *TEXTS)
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    time.sleep(0.002)  # queue names sort by millisecond
    enqueue_jsonl_batch([message(9, GOOD)], source="watcher", queue_dir=queue)


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_refused_events_spend_the_budget_too(store, monkeypatch, mode, tries):
    """All refused: one try for each transaction, nothing lost, and the file behind has its turn."""
    db, queue = store
    enqueue_refused_then_good(db, queue)
    monkeypatch.setenv(BUDGET, "0")
    assert drained(mode, store) == 1
    assert set(tries) == {1}
    assert stored(db) == [GOOD]
    for _ in range(len(TEXTS)):
        assert drained(mode, store) == 0
    assert set(tries) == {1}
    assert sorted(event["content"] for event in queued(queue)) == sorted(TEXTS)


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_a_slow_refused_start_does_not_keep_the_good_rows_waiting(store, monkeypatch, mode, tries):
    db, queue = store
    refuse(db, *TEXTS[:3])
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)
    for _ in range(1 if mode == "burn" else len(TEXTS)):
        drained(mode, store)
    assert set(tries) == {1}
    assert stored(db) == list(TEXTS[3:])
    assert [event["content"] for event in queued(queue)] == list(TEXTS[:3])


def test_burn_passes_over_a_full_batch_of_refused_events(store):
    db, queue = store
    enqueue_refused_then_good(db, queue)
    assert drained("burn", store, max_events_per_transaction=2) == 1
    assert stored(db) == [GOOD] and len(queued(queue)) == len(TEXTS)


def test_the_gap_after_a_long_hold_is_longer_than_a_waiting_writers_look(monkeypatch):
    """SQLite's busy handler looks every 100 ms; the ordinary 10 ms gap goes by unseen."""
    monkeypatch.delenv("BRAINLAYER_DRAIN_POST_COMMIT_YIELD_MS", raising=False)
    assert drain._post_commit_yield_seconds() == 0.01
    assert drain._post_commit_yield_seconds(budget_spent=True) == 0.5
    monkeypatch.setenv("BRAINLAYER_DRAIN_POST_COMMIT_YIELD_MS", "800")
    assert drain._post_commit_yield_seconds(budget_spent=True) == 0.8


@pytest.mark.parametrize("refused", [False, True], ids=["work-left", "all-refused"])
def test_daemon_rests_its_full_interval_unless_a_cut_cycle_moved_the_queue(store, monkeypatch, refused):
    db, queue = store
    if refused:
        refuse(db, *TEXTS)
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    for name, value in {BUDGET: "0", "BRAINLAYER_DB": db, "BRAINLAYER_QUEUE_DIR": queue}.items():
        monkeypatch.setenv(name, str(value))
    gaps, rests = [], []
    monkeypatch.setattr(drain, "_sleep", gaps.append)
    monkeypatch.setattr(drain, "_SPENT_BUDGET_PAUSE_SECONDS", 0.25)
    drain.run_daemon(
        0.5,
        250,
        health_path=db.with_name("health.json"),
        sleep_fn=rests.append,
        max_cycles=len(TEXTS) + 1,
        replay_fallbacks_fn=lambda: None,
    )
    assert set(gaps) == {0.25}
    assert rests == ([0.5] * 6 if refused else [0.0] * 5 + [0.5])


@pytest.mark.parametrize("mode", ["once", "burn"])
def test_event_that_cannot_be_stored_goes_behind_the_ones_without_a_turn(store, monkeypatch, mode):
    db, queue = store
    refuse(db, TEXTS[0])
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS[:3])], source="watcher", queue_dir=queue)
    slow_events(monkeypatch)
    if mode == "once":
        assert drained(mode, store) == 0
        assert [event["content"] for event in queued(queue)] == [TEXTS[1], TEXTS[2], TEXTS[0]]
        assert [drained(mode, store) for _ in range(2)] == [1, 1]
    else:
        assert drained(mode, store) == 2
    assert stored(db) == list(TEXTS[1:3])
    assert [event["content"] for event in queued(queue)] == [TEXTS[0]]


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
from types import SimpleNamespace
from brainlayer import drain

mode, where, db, queue = sys.argv[1:]

def die(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

if where == "before-rewrite":
    drain._preserve_remaining_events = die
if where == "after-rewrite":
    from brainlayer import drain_receipt
    drain_receipt.os = SimpleNamespace(replace=os.replace, unlink=die)
if where == "after-note":
    record = drain.DrainReceipt.record
    drain.DrainReceipt.record = lambda *args: die(record(*args))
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


def counters(db):
    """Everything a second application could change, without the clock columns."""
    with closing(sqlite3.connect(db)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        rows = conn.execute("SELECT id, content, seen_count, tags, archived_at IS NULL FROM chunks ORDER BY id")
        state = {"chunks": rows.fetchall()}
        for table in {"dedupe_audit", "watcher_liveness_events", "chunk_events"} & tables:
            state[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return state


@pytest.fixture
def uninterrupted(tmp_path):
    """The same events drained with nothing in the way: what the store must look like."""

    def run(events):
        db, queue = tmp_path / "control.db", tmp_path / "control-queue"
        with VectorStore(db):
            pass
        enqueue_jsonl_batch(events, source="watcher", queue_dir=queue)
        while queued(queue):
            assert drain_once(db_path=db, queue_dir=queue)
        return counters(db)

    return run


def with_a_repeat():
    """Five different messages and a sixth that repeats the first: a real second sighting."""
    return [message(i, text) for i, text in enumerate(TEXTS)] + [message(5, TEXTS[0]) | {"chunk_id": "rt-again"}]


@pytest.mark.parametrize("mode", ["once", "burn"])
@pytest.mark.parametrize("where", ["before-commit", "after-note", "before-rewrite", "after-rewrite"])
def test_kill_around_the_commit_neither_loses_nor_repeats_an_event(store, monkeypatch, mode, where, uninterrupted):
    """The process is really killed: inside the transaction, between the note and the commit, or after
    a cut commit, before or after the queue file is shortened. The next run works from what is on disk."""
    db, queue = store
    enqueue_jsonl_batch(with_a_repeat(), source="watcher", queue_dir=queue)
    before = queued(queue)
    result = subprocess.run(
        [sys.executable, "-c", CRASH, mode, where, str(db), str(queue)],
        env=os.environ | {"PYTHONPATH": str(ROOT / "src"), BUDGET: "1" if "rewrite" in where else "600000"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    assert queued(queue) == (before[1:] if where == "after-rewrite" else before)
    assert stored(db) == (list(TEXTS[:1]) if "rewrite" in where else [])

    monkeypatch.setenv(BUDGET, "0")
    for _ in range(2 * len(before)):
        if not queued(queue):
            break
        drained(mode, store)
    assert queued(queue) == []
    state = counters(db)
    assert state == uninterrupted(with_a_repeat())
    assert [row[2] for row in state["chunks"]] == [2, 1, 1, 1, 1]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("mode", ["once", "burn", "maintenance"])
def test_a_queue_file_that_cannot_be_rewritten_is_not_applied_again(store, monkeypatch, tmp_path, mode, uninterrupted):
    from types import SimpleNamespace

    from brainlayer.maintenance import _run_burn_until_empty

    db, queue = store
    enqueue_jsonl_batch(with_a_repeat(), source="watcher", queue_dir=queue)
    before = queued(queue)
    monkeypatch.setenv(BUDGET, "0")
    applied, real_apply = [], drain._apply_event
    monkeypatch.setattr(drain, "_apply_event", lambda c, e: (applied.append(e["chunk_id"]), real_apply(c, e))[1])

    def full_disk(*args):
        raise OSError(28, "fixture: no space left on device")

    config = SimpleNamespace(db_path=db, queue_dir=queue, log_path=tmp_path / "burn.log")
    with monkeypatch.context() as broken:
        broken.setattr(drain, "_preserve_remaining_events", full_disk)
        if mode == "maintenance":
            total = _run_burn_until_empty(config, max_batches=20)
            assert (total.applied_events, total.failed_files) == (1, 0)
        else:
            assert [drained(mode, store) for _ in range(4)] == [1, 0, 0, 0]
        assert applied == [before[0]["chunk_id"]]
        assert queued(queue) == before

    for _ in range(2 * len(before)):
        if not queued(queue):
            break
        drained("once" if mode == "once" else "burn", store)
    assert applied == [event["chunk_id"] for event in before]
    assert counters(db) == uninterrupted(with_a_repeat())


def test_one_file_that_cannot_be_rewritten_does_not_stop_the_others(store, monkeypatch):
    db, queue = store
    stuck = enqueue_jsonl_batch(six_messages(), source="watcher", queue_dir=queue)
    own = rewind(queue)
    others = six_messages("/fixture/another.jsonl", "Second notebook: ")[:3]
    enqueue_jsonl_batch(others, source="watcher", queue_dir=queue)
    real = drain._preserve_remaining_events

    def locked(path, events):
        if path == stuck:
            raise PermissionError(1, "fixture: this file is locked")
        return real(path, events)

    with monkeypatch.context() as broken:
        broken.setattr(drain, "_preserve_remaining_events", locked)
        assert [drained("once", store) for _ in range(3)] == [5 + 3, 0, 0]
        others = six_messages("/fixture/thirdly.jsonl", "Third notebook: ")[:2]
        enqueue_jsonl_batch(others, source="watcher", queue_dir=queue)
        assert [drained("once", store) for _ in range(2)] == [2, 0]
        assert own.exists()
    while queued(queue):
        assert drained("once", store)
    assert archived(db) == (6, 6)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT MIN(seen_count), MAX(seen_count) FROM chunks").fetchone() == (1, 1)


@pytest.mark.parametrize("mode", ["once", "burn"])
@pytest.mark.parametrize("note", ["missing", "torn", "other-transaction"])
def test_a_note_that_does_not_match_the_store_never_drops_an_event(store, monkeypatch, mode, note):
    """After a power cut the note can be gone or wrong. Events are then applied (again), not dropped."""
    db, queue = store
    enqueue_jsonl_batch([message(i, text) for i, text in enumerate(TEXTS)], source="watcher", queue_dir=queue)
    path = queue / ".drain-committed.json"
    with monkeypatch.context() as killed:
        killed.setattr(drain.DrainReceipt, "committed", lambda self: None)
        assert drained(mode, store) == len(TEXTS)
    assert len(queued(queue)) == len(TEXTS)
    if note == "missing":
        path.unlink()
    elif note == "torn":
        path.write_text(path.read_text()[:40])
    else:  # the commit the note describes never reached the store
        path.write_text(json.dumps(json.loads(path.read_text()) | {"number": 1}))
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("DELETE FROM chunks")
            conn.commit()
    drained(mode, store)
    assert stored(db) == list(TEXTS)
    assert queued(queue) == [] and not path.exists()


def test_a_fallback_note_is_marked_after_a_kill_before_the_queue_file_is_removed(store, monkeypatch):
    db, queue = store
    marked = []
    monkeypatch.setattr(drain, "_mark_fallback_replays_best_effort", lambda markers, log: marked.extend(markers))
    event = {
        "kind": "store_memory",
        "chunk_id": "note-1",
        "content": TEXTS[0],
        "memory_type": "note",
        "project": "fixture",
        "fallback_source_path": "/fixture/fallback.md",
    }
    enqueue_jsonl_batch([event], source="mcp", queue_dir=queue)
    with monkeypatch.context() as killed:
        killed.setattr(drain.DrainReceipt, "committed", lambda self: None)
        assert drained("once", store) == 1
    assert marked == [] and len(queued(queue)) == 1
    assert drained("once", store) == 0
    assert queued(queue) == []
    assert marked == [drain.FallbackReplayMarker(Path("/fixture/fallback.md"), "note-1", "fixture")]
