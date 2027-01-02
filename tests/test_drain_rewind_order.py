from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import apsw
import pytest


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    from brainlayer import chunk_origin_wipe

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: tmp_path / "account")
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")


@pytest.fixture
def queue(synthetic_account, tmp_path, monkeypatch):
    from brainlayer import drain, queue_io
    from brainlayer.vector_store import VectorStore

    assert Path(drain.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/drain.py"
    assert drain._max_events_per_transaction() == 5
    db = tmp_path / "store.db"
    VectorStore(db).close()
    directory = tmp_path / "queue"
    clock = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(queue_io, "time", SimpleNamespace(time=lambda: clock.now))

    def publish(offsets, name="old", conversation="session"):
        clock.now += 1
        return queue_io.enqueue_watcher_chunks(
            [
                dict(
                    chunk_id=f"{name}-{offset}",
                    content=f"Synthetic observation {name} at position {offset}",
                    metadata={},
                    source_file=str(tmp_path / "source.jsonl"),
                    source_end_offset=offset,
                    project="invented",
                    content_type="assistant_text",
                    value_type="high",
                    created_at="2026-01-01T00:00:00Z",
                    conversation_id=conversation,
                )
                for offset in offsets
            ],
            queue_dir=directory,
        )

    def rewind(*conversations):
        clock.now += 1
        return queue_io.enqueue_rewind_archive_batch(
            [
                dict(filepath=str(tmp_path / "source.jsonl"), session_id=session, old_offset=600, new_offset=500)
                for session in conversations or ("session",)
            ],
            queue_dir=directory,
        )

    def cycle():
        return drain.drain_once(
            db_path=db,
            queue_dir=directory,
            log_path=tmp_path / "drain.log",
            pause_sentinel_path=tmp_path / "pause",
            batch_size=50,
        )

    def rows():
        with closing(apsw.Connection(str(db), flags=apsw.SQLITE_OPEN_READONLY)) as conn:
            return dict(conn.execute("SELECT id, archived_at IS NOT NULL FROM chunks"))

    def snapshot():
        with closing(apsw.Connection(str(db), flags=apsw.SQLITE_OPEN_READONLY)) as conn:
            return list(
                conn.execute("SELECT id, archived_at, source_last_queued_at, status, archived FROM chunks ORDER BY id")
            )

    return SimpleNamespace(publish=publish, rewind=rewind, cycle=cycle, rows=rows, snapshot=snapshot)


def test_rewind_replay_preserves_archive_times_and_new_generation(queue):
    queue.publish([500, 550, 600])
    rewind = queue.rewind()
    original = rewind.read_bytes()
    assert queue.cycle() == 4
    assert queue.rows() == {"old-500": 0, "old-550": 1, "old-600": 1}
    archived = queue.snapshot()
    queue.publish([550, 600], name="new")
    assert queue.cycle() == 2
    before = queue.snapshot()
    assert before[2:] == archived
    assert queue.rows()["new-550"] == queue.rows()["new-600"] == 0
    rewind.write_bytes(original)
    assert queue.cycle() == 1
    assert queue.snapshot() == before
    assert not rewind.exists()


def test_rewind_waits_for_sixth_watcher_chunk(queue):
    offsets = range(100, 601, 100)
    chunks = queue.publish(offsets)
    rewind = queue.rewind()
    first = queue.cycle()
    prefix = {f"old-{offset}": 0 for offset in offsets[:-1]}
    assert queue.rows() == prefix
    assert chunks.exists()
    second = queue.cycle()
    final = queue.rows()
    assert queue.cycle() == 0
    assert queue.rows() == final == {**prefix, "old-600": 1}
    assert (first, second) == (5, 2)
    assert not chunks.exists() and not rewind.exists()


def test_rewind_only_waits_for_its_own_tail_across_cycles(queue):
    queue.publish([*range(50, 501, 50), 600])
    queue.publish([600], name="other", conversation="other")
    rewind = queue.rewind("session", "other")
    queue.publish([600], name="replacement")

    first = queue.cycle()
    assert queue.rows()["other-600"] == 1
    assert queue.rows()["replacement-600"] == 0
    retained = rewind.exists()
    second = queue.cycle()
    still_retained = rewind.exists()
    third = queue.cycle()
    assert queue.rows()["old-600"] == 1
    assert queue.rows()["replacement-600"] == 0
    assert retained and still_retained
    assert (first, second, third) == (8, 5, 2)
    assert queue.cycle() == 0


def test_rewind_does_not_wait_for_new_generation_at_same_offset(queue):
    queue.publish([600])
    rewind = queue.rewind()
    queue.publish(range(100, 601, 100), name="new")
    assert queue.cycle() == 7
    assert queue.rows()["old-600"] == 1
    assert not rewind.exists()
    assert queue.cycle() == 1
    assert queue.rows()["new-600"] == 0


def test_rewind_waits_for_failed_event_retry(queue, monkeypatch):
    from brainlayer import drain

    apply = drain._apply_event

    def fail_once(conn, event, *args):
        if event.get("chunk_id") == "old-600":
            raise ValueError("synthetic retry")
        return apply(conn, event, *args)

    chunks = queue.publish([500, 600])
    rewind = queue.rewind()
    with monkeypatch.context() as patch:
        patch.setattr(drain, "_apply_event", fail_once)
        first = queue.cycle()
    retained = chunks.exists() and rewind.exists()
    second = queue.cycle()
    assert queue.rows() == {"old-500": 0, "old-600": 1}
    assert retained
    assert (first, second) == (1, 2)


def test_nonoverlapping_tail_does_not_delay_rewind(queue):
    queue.publish([600, 100, 200, 300, 400, 500, 700])
    rewind = queue.rewind()
    assert queue.cycle() == 6
    assert not rewind.exists()
    assert queue.rows()["old-600"] == 1
    assert queue.cycle() == 2
    assert queue.rows()["old-500"] == queue.rows()["old-700"] == 0


def test_rolled_back_watcher_file_keeps_rewind_queued(queue, monkeypatch):
    from brainlayer import drain

    apply = drain._apply_event

    def fail_transaction(conn, event, *args):
        if event.get("chunk_id") == "old-600":
            raise RuntimeError("synthetic rollback")
        return apply(conn, event, *args)

    queue.publish([500, 600])
    rewind = queue.rewind()
    with monkeypatch.context() as patch:
        patch.setattr(drain, "_apply_event", fail_transaction)
        first = queue.cycle()
    retained = rewind.exists()
    assert queue.rows() == {}
    second = queue.cycle()
    assert queue.rows() == {"old-500": 0, "old-600": 1}
    assert retained
    assert (first, second) == (0, 3)


def test_rewind_archives_stored_rows_during_persistent_failure(queue, monkeypatch, tmp_path):
    from brainlayer import drain

    apply = drain._apply_event

    def fail_tail(conn, event, *args):
        if event.get("chunk_id") == "old-600":
            raise RuntimeError("synthetic retry")
        return apply(conn, event, *args)

    offsets = range(550, 601, 10)
    chunks = queue.publish(offsets)
    rewind = queue.rewind()
    prefix = {f"old-{offset}": 1 for offset in offsets[:-1]}
    with monkeypatch.context() as patch:
        patch.setattr(drain, "_apply_event", fail_tail)
        first = queue.cycle()
        initial = queue.snapshot()
        second = queue.cycle()
        assert queue.rows() == prefix
        assert queue.snapshot() == initial
        assert chunks.exists() and rewind.exists()
        assert (first, second) == (5, 0)
        queue.publish([600], name="new")
        assert queue.cycle() == 1
        assert queue.rows() == {**prefix, "new-600": 0}
    assert queue.cycle() == 2
    assert queue.rows() == {**prefix, "old-600": 1, "new-600": 0}
    assert not chunks.exists() and not rewind.exists()
    assert queue.cycle() == 0
    assert (tmp_path / "drain.log").read_text().count("rewind waiting") == 1


def test_waiting_rewinds_rotate_without_crowding_out_ready_intent(queue, monkeypatch, tmp_path):
    from brainlayer import drain

    names = [f"session-{i}" for i in range(6)]
    for name in names:
        queue.publish([550, 600], name=name, conversation=name)
    queue.publish([600], name="ready", conversation="ready")
    rewind = queue.rewind(*names, "ready")
    apply = drain._apply_event
    applied = []

    def fail_tails(conn, event, *args):
        if event["kind"] == "rewind_archive":
            applied.append(event["conversation_id"])
        elif event["conversation_id"] in names and event["source_end_offset"] == 600:
            raise ValueError("synthetic failure")
        return apply(conn, event, *args)

    with monkeypatch.context() as patch:
        patch.setattr(drain, "_apply_event", fail_tails)
        first = queue.cycle()
        assert queue.rows()["ready-600"] == 1
        assert first == 8
        assert len(applied) == 5
        applied.clear()
        assert queue.cycle() == 0
        assert len(applied) == 5
        assert all(queue.rows()[f"{name}-550"] == 1 for name in names)
        assert rewind.exists()
    assert (tmp_path / "drain.log").read_text().count("rewind waiting") == 6
    assert queue.cycle() == 11
    assert queue.cycle() == 1
    assert not rewind.exists()
    assert all(queue.rows()[f"{name}-600"] == 1 for name in names)
