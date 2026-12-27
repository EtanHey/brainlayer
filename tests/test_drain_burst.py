"""Exercise the real daemon against invented watcher queues, counting scheduled waits."""

import json
import subprocess
import sys
from types import SimpleNamespace

import apsw
import pytest

from brainlayer import drain
from brainlayer.vector_store import VectorStore


def event(i):
    return dict(kind="watcher_chunk", chunk_id=f"id-{i}", content=f"note {i}", source_end_offset=i + 1)


@pytest.fixture
def lane(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    queue.mkdir()
    pause = tmp_path / "pause"
    health = tmp_path / "health"
    monkeypatch.setattr(drain, "_default_db_path", lambda: db)
    monkeypatch.setattr(drain, "_default_queue_dir", lambda: queue)
    monkeypatch.setattr(drain, "_default_log_path", lambda: tmp_path / "log")
    monkeypatch.setattr(drain, "DEFAULT_PAUSE_SENTINEL_PATH", pause)
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setattr(drain, "_drain_busy_timeout_ms", lambda: 1)
    clock = SimpleNamespace(seconds=0)
    monkeypatch.setattr(drain, "time", SimpleNamespace(monotonic=lambda: clock.seconds, time=drain.time.time))
    waits, yields, waits_for_writer = [], [], []
    writer = apsw.Connection(str(db))
    original = drain._open_connection

    def trace(cursor, sql, bindings):
        if sql == "COMMIT":
            try:
                writer.execute("BEGIN IMMEDIATE")
            except apsw.BusyError:
                waits_for_writer.append(1)
            else:
                writer.execute("ROLLBACK")
                waits_for_writer.append(0)
        return True

    def connect(path):
        conn = original(path)
        conn.set_exec_trace(trace)
        return conn

    def after_commit(seconds):
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("COMMIT")
        yields.append(seconds)

    monkeypatch.setattr(drain, "_open_connection", connect)
    monkeypatch.setattr(drain, "_sleep", after_commit)

    def run(cycles):
        drain.run_daemon(
            0.5, 50, health_path=health, sleep_fn=waits.append, max_cycles=cycles, replay_fallbacks_fn=lambda: None
        )

    def publish(events, name="batch.jsonl"):
        path = queue / name
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
        return path

    yield SimpleNamespace(
        db=db,
        queue=queue,
        writer=writer,
        pause=pause,
        health=health,
        run=run,
        publish=publish,
        waits=waits,
        yields=yields,
        turns=waits_for_writer,
        clock=clock,
    )
    writer.close()


@pytest.mark.parametrize("files,size,expected", [(1, 5, 0), (1, 25, 0), (1, 100, 3), (40, 1, 0)])
def test_schedule(lane, files, size, expected):
    for i in range(files):
        lane.publish([event(j) for j in range(i * size, (i + 1) * size)], f"{i:03}.jsonl")
    cycles = (size + 4) // 5
    lane.run(cycles)
    transactions = files * cycles
    assert lane.turns == [1] * transactions
    assert lane.yields == [0.01] * transactions
    assert list(lane.writer.execute("SELECT id,content,source_end_offset FROM chunks ORDER BY rowid")) == [
        (f"id-{i}", f"note {i}", i + 1) for i in range(files * size)
    ]
    assert not list(lane.queue.glob("*.jsonl"))
    assert json.loads(lane.health.read_text())["drain_cycles"] == cycles
    print(
        files,
        size,
        "transactions",
        len(lane.turns),
        "intervening sleeps",
        len(lane.waits) - 1,
        "max writer turns",
        max(lane.turns),
    )
    assert lane.waits == [0.5] * (expected + 1)


@pytest.mark.parametrize(
    "fault", ["rejected", "skipped", "malformed", "rename", "pause", "deadline", "swap", "busy", "held"]
)
def test_backoff(lane, monkeypatch, fault):
    events = [event(i) for i in range(15)]
    if fault == "rejected":
        events[2]["source_end_offset"] = "invalid"
    if fault == "skipped":
        events[2]["content"] = ""
    path = lane.publish(events)
    if fault == "malformed":
        path.write_text("bad json\n" + path.read_text())
    if fault == "rename":
        replace = type(path).replace

        def interrupted(source, target):
            if target == path:
                raise OSError("before rename")
            return replace(source, target)

        monkeypatch.setattr(type(path), "replace", interrupted)
    if fault == "busy":
        lane.writer.execute("BEGIN IMMEDIATE")
    if fault == "held":
        lane.publish([event(99)], "other.jsonl")
        partition = drain._partition_fallbacks

        def hold(other, *args):
            if other.name == "other.jsonl":
                return [], 1
            return partition(other, *args)

        monkeypatch.setattr(drain, "_partition_fallbacks", hold)
    if fault == "swap":
        replacement = lane.db.with_name("replacement.db")
        VectorStore(replacement).close()
    cycles = 2 if fault in {"pause", "deadline", "swap"} else 1
    write = drain._write_drain_health

    def between(*args, **kwargs):
        write(*args, **kwargs)
        if kwargs["drain_cycles"] == cycles:
            if fault == "pause":
                lane.pause.write_text(json.dumps({"labels": ["com.brainlayer.enrichment"]}))
            if fault == "deadline":
                lane.clock.seconds += 1
            if fault == "swap":
                lane.writer.close()
                replacement.replace(lane.db)

    monkeypatch.setattr(drain, "_write_drain_health", between)
    lane.run(cycles)
    assert lane.waits == [0.5]
    left = drain._read_events(path)
    if fault == "busy":
        assert left == events
    elif fault == "rename":
        assert left == events
        assert lane.writer.execute("SELECT count(*) FROM chunks").fetchone() == (5,)
    elif fault == "rejected":
        assert left == events[5:] + [events[2]]
    elif fault == "swap":
        assert left == events[5 * cycles :]
        with apsw.Connection(str(lane.db)) as new:
            assert new.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    else:
        assert left == events[5 * cycles :]


def test_failed_cleanup_in_an_earlier_file_waits(lane, monkeypatch):
    # The clean tail of b.jsonl must not hide that a.jsonl was not shortened.
    first = lane.publish([event(i) for i in range(15)], "a.jsonl")
    second = lane.publish([event(i) for i in range(20, 35)], "b.jsonl")
    replace = type(first).replace

    def interrupted(source, target):
        if target == first:
            raise OSError("before rename")
        return replace(source, target)

    monkeypatch.setattr(type(first), "replace", interrupted)
    lane.run(1)
    assert (len(drain._read_events(first)), len(drain._read_events(second))) == (15, 10)
    assert lane.waits == [0.5]


def test_held_line_beside_ready_lines_waits(lane, monkeypatch):
    path = lane.publish([event(i) for i in range(7)])
    monkeypatch.setattr(drain, "_partition_fallbacks", lambda path, events, *args: (events[1:], 1))
    lane.run(1)
    assert len(drain._read_events(path)) == 1
    assert lane.waits == [0.5]


@pytest.mark.parametrize("burn", [False, True])
@pytest.mark.parametrize("when", ["open", "checkpoint", "missing"])
def test_store_change_keeps_whole_queue_for_replay(tmp_path, monkeypatch, burn, when):
    live = tmp_path / "live"
    live.mkdir()
    db = live / "test.db"
    VectorStore(db).close()
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    VectorStore(replacement / db.name).close()
    queue = tmp_path / "queue"
    queue.mkdir()
    path = queue / "batch.jsonl"
    original = "".join(json.dumps(event(i)) + "\n" for i in range(6)).encode()
    path.write_bytes(original)
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setenv("BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION", "5")
    run = drain.burn_drain_once if burn else drain.drain_once
    args = dict(db_path=db, queue_dir=queue, log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause")
    marks = []

    def swap():
        # Move the WAL and shared memory with their database.
        live.rename(tmp_path / "old")
        if when != "missing":
            replacement.rename(live)

    connect = drain._open_connection
    checkpoint = drain._post_commit_checkpoint

    def opening(path):
        conn = connect(path)
        swap()
        return conn

    def committed(conn, *args):
        assert conn.getautocommit()
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (6 if burn else 5,)
        result = checkpoint(conn, *args)
        swap()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(drain, "_mark_fallback_replays_best_effort", lambda *a, **kw: marks.append(a))
        if when == "open":
            patch.setattr(drain, "_open_connection", opening)
        else:
            patch.setattr(drain, "_post_commit_checkpoint", committed)
        run(**args)
    assert path.read_bytes() == original
    assert not marks
    assert (tmp_path / "log").read_text().count("store identity changed or unknown") == 1
    if when == "missing":
        replacement.rename(live)
    run(**args)
    if not burn:
        run(**args)
    assert not path.exists()
    with apsw.Connection(str(db)) as new:
        assert list(new.execute("SELECT id FROM chunks ORDER BY id")) == [(f"id-{i}",) for i in range(6)]


@pytest.mark.parametrize("burn", [False, True])
def test_first_install_then_restart_with_store_away(tmp_path, monkeypatch, burn):
    from brainlayer.queue_io import enqueue_store

    db, queue, log = tmp_path / "test.db", tmp_path / "queue", tmp_path / "log"
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    run = drain.burn_drain_once if burn else drain.drain_once
    args = dict(db_path=db, queue_dir=queue, log_path=log, pause_sentinel_path=tmp_path / "pause")
    first = enqueue_store(content="First install", chunk_id="manual-first", queue_dir=queue)
    run(**args)
    assert db.exists() and not first.exists()
    away = tmp_path / "away.db"
    db.rename(away)
    queued = enqueue_store(content="During restore", chunk_id="manual-gap", queue_dir=queue)
    saved = queued.read_bytes()
    for _ in range(2):
        run(**args)
        assert not db.exists() and queued.read_bytes() == saved
    assert log.read_text().count("waiting for store") == 1
    # A fresh interpreter has no record of the earlier successful drain.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from brainlayer import drain; "
            "db, queue, log, pause = map(Path, sys.argv[2:]); "
            "getattr(drain, sys.argv[1])(db_path=db, queue_dir=queue, log_path=log, pause_sentinel_path=pause)",
            run.__name__,
            db,
            queue,
            log,
            args["pause_sentinel_path"],
        ],
        check=True,
        timeout=30,
    )
    assert not db.exists() and queued.read_bytes() == saved
    away.rename(db)
    run(**args)
    assert not queued.exists()
    assert log.read_text().count("store returned") == 1
    with apsw.Connection(str(db)) as conn:
        assert list(conn.execute("SELECT id FROM chunks ORDER BY id")) == [("manual-first",), ("manual-gap",)]


def test_missing_identity_never_opens(tmp_path):
    db = tmp_path / "missing.db"
    assert drain._open_identified_store(db, tmp_path / "log") is None
    assert not db.exists()


def test_burn_counts_damaged_hold_and_changed_store(tmp_path, monkeypatch):
    db, queue = tmp_path / "test.db", tmp_path / "queue"
    VectorStore(db).close()
    queue.mkdir()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    (queue / "a.jsonl").write_text(json.dumps(event(1)))
    (queue / "a.jsonl.held").write_text("{")
    (queue / "b.jsonl").write_text(json.dumps(event(2)))
    connect = drain._open_connection

    def opening(path):
        conn = connect(path)
        db.rename(tmp_path / "away.db")
        return conn

    monkeypatch.setattr(drain, "_open_connection", opening)
    result = drain.burn_drain_once(
        db_path=db, queue_dir=queue, log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause"
    )
    assert result.unreadable_holds == 1
    assert result.failed_files == 2


def test_burn_counts_swap_before_marking_fallback(tmp_path, monkeypatch):
    db, queue = tmp_path / "test.db", tmp_path / "queue"
    VectorStore(db).close()
    queue.mkdir()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    path = queue / "a.jsonl"
    note = dict(
        kind="store_memory",
        content="Saved fallback",
        chunk_id="manual-test",
        fallback_source_path=str(tmp_path / "note.md"),
        metadata={"origin_checked": True},
    )
    path.write_text(json.dumps(note))
    unlink = type(path).unlink

    def remove(target, *args, **kwargs):
        unlink(target, *args, **kwargs)
        if target == path:
            db.rename(tmp_path / "away.db")

    monkeypatch.setattr(type(path), "unlink", remove)
    marks = []
    monkeypatch.setattr(drain, "_mark_fallback_replays_best_effort", lambda *a, **kw: marks.append(a))
    result = drain.burn_drain_once(
        db_path=db, queue_dir=queue, log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause"
    )
    assert result.files_deleted == 1 and not marks
    assert result.failed_files == 1
