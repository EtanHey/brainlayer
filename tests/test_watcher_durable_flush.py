"""Exercise the watcher, its real queue publication barriers and the existing drain on fixtures."""

import json
import os
import sqlite3
import stat
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brainlayer import queue_io, watcher_bridge
from brainlayer.drain import burn_drain_once, drain_once
from brainlayer.health_facts import watcher_health_observation
from brainlayer.health_verdict import GREEN, Facts, Thresholds, evaluate
from brainlayer.vector_store import VectorStore
from brainlayer.watcher import JSONLWatcher
from brainlayer.watcher_bridge import create_flush_callback
from tests._clock import patch_clock

MESSAGES = (
    "A garden maintenance log records which vegetable beds needed irrigation this morning.",
    "The geometry workshop moved its weekly meeting to a classroom near the library.",
    "We compared the telescope photographs against a chart of the evening sky.",
)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    source = root / "fixture-project" / "session.jsonl"
    source.parent.mkdir(parents=True)
    records = [
        json.dumps({"type": "user", "message": {"role": "user", "content": message}}) + "\n" for message in MESSAGES
    ]
    source.write_text("".join(records))
    queue = tmp_path / "queue"
    db = tmp_path / "fixture.db"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    return root, source, queue, db


def make_watcher(paths, tmp_path):
    root, _source, _queue, db = paths
    return JSONLWatcher(
        watch_dir=root,
        registry_path=tmp_path / "offsets.json",
        health_path=tmp_path / "watcher-health.json",
        on_flush=create_flush_callback(db, arbitrated=True),
        batch_size=1,
        registry_flush_interval_s=0,
    )


@pytest.mark.parametrize("stage, failed_index", [("mask_for_storage", 0), ("scrub_secrets", 1)])
def test_failed_record_and_suffix_survive_restart(paths, tmp_path, monkeypatch, stage, failed_index):
    _root, source, queue, db = paths
    VectorStore(db).close()
    watcher = make_watcher(paths, tmp_path)
    watcher.indexer.batch_size = 2
    original = getattr(watcher_bridge, stage)

    def selective_failure(text):
        if text == MESSAGES[failed_index]:
            raise RuntimeError("fixture failure")
        return original(text)

    with monkeypatch.context() as fault:
        fault.setattr(watcher_bridge, stage, selective_failure)
        assert watcher.poll_once() == len(MESSAGES)
        prefix = [0, *line_end_offsets(source)][failed_index]
        assert make_watcher(paths, tmp_path).registry.get(str(source))[0] == prefix
        assert [
            json.loads(line)["content"] for path in queue.glob("*.jsonl") for line in path.read_text().splitlines()
        ] == list(MESSAGES[:failed_index])
        assert watcher.indexer.retained_failed_input_count() == len(MESSAGES) - failed_index
        for _ in range(4):
            watcher.poll_once()
        health = json.loads(watcher.health_path.read_text())
        assert health["flush_failure_count"] == 1
        [failure] = health["flush_failures"]
        assert failure["file_path"] == str(source)
        assert failure["retained_count"] == len(MESSAGES) - failed_index
        assert MESSAGES[failed_index] not in json.dumps(health)

    restarted = make_watcher(paths, tmp_path)
    assert restarted.poll_once() == len(MESSAGES) - failed_index
    assert restarted.registry.get(str(source))[0] == source.stat().st_size
    assert drain_once(db_path=db, queue_dir=queue) == len(MESSAGES)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT content FROM chunks ORDER BY source_end_offset").fetchall() == [
            (message,) for message in MESSAGES
        ]


def test_failed_singleton_holds_only_its_file_and_retries_before_reading_more(paths, tmp_path, monkeypatch):
    _root, source, queue, db = paths
    VectorStore(db).close()
    watcher = make_watcher(paths, tmp_path)
    watcher.max_lines_per_file = 1
    original = watcher_bridge.mask_for_storage

    def fail_first(text):
        if text == MESSAGES[0]:
            raise RuntimeError("fixture failure")
        return original(text)

    with monkeypatch.context() as fault:
        fault.setattr(watcher_bridge, "mask_for_storage", fail_first)
        assert watcher.poll_once() == 1
        other = source.with_name("independent.jsonl")
        other.write_text(source.read_text().splitlines()[1].replace("geometry", "pottery") + "\n")
        assert watcher.poll_once() == 1
        assert watcher.registry.get(str(other))[0] == other.stat().st_size
        for _ in range(4):
            assert watcher.poll_once() == 0
            assert watcher.indexer.retained_failed_input_count() == 1
            assert watcher.registry.get(str(source))[0] == 0
        assert drain_once(db_path=db, queue_dir=queue) == 1
    watcher.poll_once()
    assert "flush_failures" not in json.loads(watcher.health_path.read_text())
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert drain_once(db_path=db, queue_dir=queue) == len(MESSAGES)


def test_checkpoint_hold_cannot_hide_a_same_size_rewrite(paths, tmp_path, monkeypatch):
    _root, source, queue, db = paths
    VectorStore(db).close()
    watcher = make_watcher(paths, tmp_path)
    watcher.poll_once()
    assert drain_once(db_path=db, queue_dir=queue) == len(MESSAGES)
    old = source.stat()
    replacement = MESSAGES[0].replace("garden", "forest")
    source.write_text(source.read_text().replace(MESSAGES[0], replacement))
    assert (source.stat().st_ino, source.stat().st_size) == (old.st_ino, old.st_size)
    newer = source.with_name("newer.jsonl")
    newer.write_text(source.read_text().splitlines()[1] + "\n")
    for i, path in enumerate((source, newer), 1):
        os.utime(path, (old.st_mtime + i, old.st_mtime + i))

    def hold(items):
        assert items[0]["_source_file"] == str(newer)
        error = queue_io.ArchiveCheckpointHeldError("checkpoint held")
        error.source_file = str(newer)
        raise error

    with monkeypatch.context() as fault:
        fault.setattr(watcher.indexer, "on_flush", hold)
        assert watcher.poll_once() == 1
        assert watcher.indexer.checkpoint_held is not None
    assert watcher.poll_once() == len(MESSAGES)
    assert watcher.poll_once() == 0
    drain_once(db_path=db, queue_dir=queue)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM chunks WHERE content = ?", (replacement,)).fetchone() == (1,)


def test_first_poll_keeps_health_unmeasured_while_flush_is_blocked(paths, tmp_path, monkeypatch):
    watcher = make_watcher(paths, tmp_path)
    _root, source, queue, _db = paths
    entered, release = threading.Event(), threading.Event()
    sync = queue_io._sync_directory
    errors = []

    def block_publication(directory):
        if directory == queue and not entered.is_set():
            entered.set()
            if not release.wait(10):
                raise RuntimeError("fixture did not release the publication barrier")
        sync(directory)

    def poll():
        try:
            watcher.poll_once()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(queue_io, "_sync_directory", block_publication)
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        assert entered.wait(10)
        assert list(queue.glob("watcher-*.jsonl"))
        assert watcher.registry.get(str(source))[0] == 0
        assert not (tmp_path / "offsets.json").exists()
        assert not watcher.health_path.exists(), "the first queue publication has not succeeded"
    finally:
        release.set()
        worker.join(10)

    assert not worker.is_alive()
    assert not errors
    completed = json.loads(watcher.health_path.read_text())
    assert completed["poll_count"] == 1
    assert completed["poll_in_progress"] is False
    assert completed["updated_at"] == completed["last_completed_at"]
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert json.loads((tmp_path / "offsets.json").read_text())[str(source)]["offset"] == source.stat().st_size


@pytest.mark.parametrize("prior_completion", [False, True], ids=["first-ever", "after-completion"])
def test_fresh_activity_cannot_hide_repeated_failed_polls(paths, tmp_path, monkeypatch, prior_completion):
    import brainlayer.watcher as watcher_module
    from brainlayer.health_check import HealthCheckResult
    from brainlayer.health_facts import collect_facts
    from brainlayer.health_verdict import RED
    from tests.test_health_facts import _config

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    watcher = make_watcher(paths, tmp_path)
    config = _config(evidence, watcher_health_path=watcher.health_path)
    now = datetime(2026, 11, 2, 6, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(watcher_module, "datetime", Clock)
    if prior_completion:
        watcher.poll_once()
    discover = watcher._discover_jsonl_files
    seconds = 0
    monotonic = time.monotonic

    def slow_discovery():
        nonlocal seconds
        seconds += 31
        return discover()

    def fail_retry():
        raise RuntimeError("incomplete fixture poll")

    result = HealthCheckResult(checked_at=now.isoformat(), ok=True)
    prior = collectors = None
    thresholds = Thresholds(ingest_amber_s=45, ingest_red_s=90)
    snapshots = []
    with monkeypatch.context() as failures:
        patch_clock(failures, watcher_module, monotonic=lambda: monotonic() + seconds)
        failures.setattr(watcher, "_discover_jsonl_files", slow_discovery)
        failures.setattr(watcher, "_retry_discarded_progress", fail_retry)
        for _ in range(5):
            now += timedelta(seconds=31)
            with pytest.raises(RuntimeError, match="incomplete fixture poll"):
                watcher.poll_once()
            assert watcher.poll_count == int(prior_completion)
            snapshots.append(json.loads(watcher.health_path.read_text()))
            facts, collectors = collect_facts(config, result, collectors, now)
            verdict = evaluate(facts, prior, thresholds)
            prior = verdict.state
    assert verdict.check("ingest").state == RED
    assert "poll has not completed" in verdict.check("ingest").note
    assert all(snapshot["poll_in_progress"] for snapshot in snapshots)
    assert len({snapshot["updated_at"] for snapshot in snapshots}) == 1
    assert len({snapshot["unfinished_since"] for snapshot in snapshots}) == 1

    for expected in (RED, GREEN):
        now += timedelta(seconds=31)
        watcher.poll_once()
        facts, collectors = collect_facts(config, result, collectors, now)
        assert facts.watcher_incomplete_since is None
        verdict = evaluate(facts, prior, thresholds)
        prior = verdict.state
        assert verdict.check("ingest").state == expected


def test_one_flush_syncs_one_queue_file_and_publication_directory(paths, tmp_path, monkeypatch):
    _root, source, queue, db = paths
    VectorStore(db).close()
    barriers = []
    sync_fd = queue_io._sync_queue_fd
    sync_directory = queue_io._sync_directory

    def record_file_sync(fd):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            barriers.append("file")
        sync_fd(fd)

    def record_directory_sync(directory):
        if directory == queue:
            barriers.append("directory")
        sync_directory(directory)

    monkeypatch.setattr(queue_io, "_sync_queue_fd", record_file_sync)
    monkeypatch.setattr(queue_io, "_sync_directory", record_directory_sync)
    watcher = make_watcher(paths, tmp_path)
    assert watcher.poll_once() == len(MESSAGES)
    assert barriers == ["file", "directory"]
    (queued,) = queue.glob("watcher-*.jsonl")
    events = [json.loads(line) for line in queued.read_text().splitlines()]
    assert [event["content"] for event in events] == list(MESSAGES)
    assert [event["kind"] for event in events] == ["watcher_chunk"] * len(MESSAGES)
    assert [event["source"] for event in events] == ["watcher"] * len(MESSAGES)
    assert len({event["chunk_id"] for event in events}) == len(MESSAGES)
    assert [event["source_end_offset"] for event in events] == list(line_end_offsets(source))
    assert watcher.registry.get(str(source))[0] == source.stat().st_size

    monkeypatch.setenv("BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION", "1")
    for remaining in range(len(MESSAGES) - 1, -1, -1):
        assert drain_once(db_path=db, queue_dir=queue) == 1
        if remaining:
            assert [json.loads(line) for line in queued.read_text().splitlines()] == events[-remaining:]
    assert not queued.exists()
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(
            "SELECT content, source_end_offset FROM chunks WHERE source = 'realtime_watcher' ORDER BY source_end_offset"
        ).fetchall() == list(zip(MESSAGES, line_end_offsets(source), strict=True))


def test_long_poll_activity_keeps_the_last_completed_measurements(paths, tmp_path, monkeypatch):
    import brainlayer.watcher as watcher_module

    now = datetime(2026, 11, 2, 6, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(watcher_module, "datetime", Clock)
    watcher = make_watcher(paths, tmp_path)
    watcher.poll_once()
    previous = json.loads(watcher.health_path.read_text())
    _root, source, queue, _db = paths
    for name in ("second", "third", "fourth", "fifth", "sixth"):
        source.with_stem(name).write_bytes(source.read_bytes())

    sync = queue_io._sync_directory
    clock = time.monotonic
    elapsed = 0.0
    during = []
    thresholds = Thresholds()
    between_batches_s = thresholds.ingest_red_s / 4 + 1

    def between_flushes(directory):
        nonlocal elapsed, now
        sync(directory)
        if directory == queue:
            during.append(json.loads(watcher.health_path.read_text()))
            heartbeat, codes, count, completion, unfinished = watcher_health_observation(watcher.health_path)
            facts = Facts(
                now=now,
                watcher_updated_at=heartbeat,
                watcher_stall_codes=codes,
                watcher_poll_count=count,
                watcher_completed_at=completion,
                watcher_incomplete_since=unfinished,
            )
            state = evaluate(facts, thresholds=thresholds).check("ingest").state
            assert state == GREEN
            elapsed += between_batches_s
            now += timedelta(seconds=between_batches_s)

    patch_clock(monkeypatch, watcher_module, monotonic=lambda: clock() + elapsed)
    monkeypatch.setattr(queue_io, "_sync_directory", between_flushes)
    now += timedelta(seconds=1)
    watcher.poll_once()
    assert len(during) == 5
    first, last = during[0], during[-1]
    assert len({snapshot["last_confirmed_batch_at"] for snapshot in during[1:]}) == 4
    assert last["last_confirmed_batch_at"] > first["updated_at"]
    assert (
        datetime.fromisoformat(last["updated_at"]) - datetime.fromisoformat(first["updated_at"])
    ).total_seconds() > thresholds.ingest_red_s
    assert all(
        snapshot["poll_in_progress"]
        and snapshot["poll_count"] == previous["poll_count"]
        and snapshot["last_completed_at"] == previous["updated_at"]
        and snapshot["catch_up"] == previous["catch_up"]
        for snapshot in during
    )
    assert previous["updated_at"] == first["updated_at"] < last["updated_at"]
    completed = json.loads(watcher.health_path.read_text())
    assert completed["updated_at"] > last["updated_at"]
    assert completed["poll_count"] == previous["poll_count"] + 1


@pytest.mark.parametrize("mode", ["ordinary", "burn"])
def test_drain_preserves_failed_event_and_commits_the_other_batch_events(paths, tmp_path, monkeypatch, mode):
    _root, _source, queue, db = paths
    with VectorStore(db) as store:
        store.conn.execute(
            f"""
            CREATE TRIGGER reject_fixture_message BEFORE INSERT ON chunks
            WHEN NEW.content = '{MESSAGES[1]}'
            BEGIN SELECT RAISE(ABORT, 'fixture constraint'); END
            """
        )
    make_watcher(paths, tmp_path).poll_once()
    (queued,) = queue.glob("watcher-*.jsonl")

    if mode == "burn":
        result = burn_drain_once(db_path=db, queue_dir=queue)
        assert result.applied_events == 2
        assert result.failed_files == 1
    else:
        monkeypatch.setenv("BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION", "1")
        assert drain_once(db_path=db, queue_dir=queue) == 1
        assert drain_once(db_path=db, queue_dir=queue) == 0
        assert drain_once(db_path=db, queue_dir=queue) == 1
    assert json.loads(queued.read_text())["content"] == MESSAGES[1]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT content FROM chunks ORDER BY source_end_offset").fetchall() == [
            (MESSAGES[0],),
            (MESSAGES[2],),
        ]
        conn.execute("DROP TRIGGER reject_fixture_message")
    if mode == "burn":
        assert burn_drain_once(db_path=db, queue_dir=queue).applied_events == 1
    else:
        assert drain_once(db_path=db, queue_dir=queue) == 1
    assert not queued.exists()


@pytest.mark.parametrize("boundary", ["before_rename", "after_rename"])
def test_queue_sync_failure_retains_the_whole_batch_for_one_later_retry(paths, tmp_path, monkeypatch, boundary):
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    data = source.read_bytes()
    source.write_bytes(b"")
    watcher.poll_once()
    previous = json.loads(watcher.health_path.read_text())
    source.write_bytes(data)
    sync_fd, sync_directory = queue_io._sync_queue_fd, queue_io._sync_directory
    attempts = []

    def fail():
        attempts.append(boundary)
        raise OSError("fixture durability barrier unavailable")

    def file_sync(fd):
        if boundary == "before_rename" and stat.S_ISREG(os.fstat(fd).st_mode):
            fail()
        sync_fd(fd)

    def directory_sync(directory):
        if boundary == "after_rename" and directory == queue:
            fail()
        sync_directory(directory)

    with monkeypatch.context() as failure:
        failure.setattr(queue_io, "_sync_queue_fd", file_sync)
        failure.setattr(queue_io, "_sync_directory", directory_sync)
        failure.setenv("BRAINLAYER_WATCHER_FLUSH_RETAIN_LIMIT", "1")
        for _ in range(3):
            watcher.poll_once()
            assert watcher.registry.get(str(source))[0] == 0
            assert watcher.indexer.total_outputs == 0
            assert watcher.indexer.retained_failed_input_count() == len(MESSAGES)
            health = json.loads(watcher.health_path.read_text())
            assert health["flush_failures"] == [{"file_path": str(source), "retained_count": len(MESSAGES)}]
            assert health["poll_in_progress"] and health["updated_at"] == previous["updated_at"]

    assert attempts == [boundary] * 3
    assert not list(queue.glob("*.tmp"))
    assert len(list(queue.glob("*.jsonl"))) == (1 if boundary == "after_rename" else 0)
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert watcher.indexer.total_outputs == len(MESSAGES)
    assert watcher.indexer.retained_failed_input_count() == 0
    assert "flush_failures" not in json.loads(watcher.health_path.read_text())


def test_retry_after_drain_consumed_uncertain_publication(paths, tmp_path, monkeypatch):
    _root, source, queue, db = paths
    VectorStore(db).close()
    watcher = make_watcher(paths, tmp_path)
    sync_directory = queue_io._sync_directory

    def fail_publication(directory):
        if directory == queue:
            raise OSError("fixture publication unconfirmed")
        sync_directory(directory)

    with monkeypatch.context() as failure:
        failure.setattr(queue_io, "_sync_directory", fail_publication)
        watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == 0
    (uncertain,) = queue.glob("watcher-*.jsonl")
    first_ids = [json.loads(line)["chunk_id"] for line in uncertain.read_text().splitlines()]
    assert drain_once(db_path=db, queue_dir=queue) == len(MESSAGES)
    assert not uncertain.exists()

    watcher.poll_once()
    (republication,) = queue.glob("watcher-*.jsonl")
    assert [json.loads(line)["chunk_id"] for line in republication.read_text().splitlines()] == first_ids
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert drain_once(db_path=db, queue_dir=queue) == len(MESSAGES)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone() == (
            len(MESSAGES),
        )


@pytest.mark.parametrize("mode", ["ordinary", "burn"])
def test_restart_replays_unconfirmed_intents_idempotently_through_the_existing_drain(
    paths, tmp_path, monkeypatch, mode
):
    _root, source, queue, db = paths
    VectorStore(db).close()
    watcher = make_watcher(paths, tmp_path)
    sync = queue_io._sync_directory

    def drain():
        if mode == "ordinary":
            return drain_once(db_path=db, queue_dir=queue)
        result = burn_drain_once(db_path=db, queue_dir=queue)
        assert result.failed_files == 0
        return result.applied_events

    def interrupt_before_directory_sync(directory):
        if directory == queue:
            raise KeyboardInterrupt
        sync(directory)

    with monkeypatch.context() as interruption:
        interruption.setattr(queue_io, "_sync_directory", interrupt_before_directory_sync)
        with pytest.raises(KeyboardInterrupt):
            watcher.poll_once()

    assert watcher.registry.get(str(source))[0] == 0
    assert not watcher.health_path.exists()
    (uncertain,) = queue.glob("watcher-*.jsonl")
    first_ids = [json.loads(line)["chunk_id"] for line in uncertain.read_text().splitlines()]
    # The old file was visible and may already have reached the drain.
    assert drain() == len(MESSAGES)
    restarted = make_watcher(paths, tmp_path)
    assert restarted.poll_once() == len(MESSAGES)
    (replay,) = queue.glob("watcher-*.jsonl")
    assert [json.loads(line)["chunk_id"] for line in replay.read_text().splitlines()] == first_ids
    assert restarted.registry.get(str(source))[0] == source.stat().st_size
    assert drain() == len(MESSAGES)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM chunks WHERE source = 'realtime_watcher'").fetchone() == (
            len(MESSAGES),
        )


def line_end_offsets(source: Path):
    offset = 0
    for line in source.read_bytes().splitlines(keepends=True):
        offset += len(line)
        yield offset


def test_busy_neighbour_keeps_batches_while_held_file_alerts_then_clears(paths, tmp_path, monkeypatch, caplog):
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    original = watcher_bridge.mask_for_storage

    def fail_first(text):
        if text == MESSAGES[0]:
            raise ValueError(text)
        return original(text)

    with monkeypatch.context() as fault:
        fault.setattr(watcher_bridge, "mask_for_storage", fail_first)
        watcher.poll_once()
        first = json.loads(watcher.health_path.read_text())["file_ingestion_failures"][0]
        busy = source.with_name("busy.jsonl")
        for poll in range(2):
            before = len(list(queue.glob("watcher-*.jsonl")))
            with busy.open("a") as stream:
                for i in range(30):
                    text = f"{MESSAGES[1]} Neighbour {poll} record {i}."
                    stream.write(json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n")
            assert watcher.poll_once() == 30
            assert len(list(queue.glob("watcher-*.jsonl"))) - before == 1
            assert watcher.registry.get(str(busy))[0] == busy.stat().st_size
            health = json.loads(watcher.health_path.read_text())
            assert health["alerting"] and "file_ingestion_failure" in health["alert_reasons"]
            assert health["file_ingestion_failure_count"] == 1
            assert health["file_ingestion_failures"] == [
                {
                    "file_path": str(source),
                    "first_seen_at": first["first_seen_at"],
                    "observed_at": first["first_seen_at"],
                    "error_type": "ValueError",
                    "retained_count": 3,
                }
            ]
            assert MESSAGES[0] not in json.dumps(health) + caplog.text
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    health = json.loads(watcher.health_path.read_text())
    assert not health["alerting"] and health["file_ingestion_failures"] == []


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("stage", ["classify", "chunk"])
def test_plain_text_fallback_reaches_queue_and_drain(paths, tmp_path, monkeypatch, caplog, role, stage):
    _root, source, queue, db = paths
    VectorStore(db).close()
    raw = MESSAGES[0] + " scrub-marker mask-marker"
    expected = MESSAGES[0] + " scrubbed masked"
    source.write_text(json.dumps({"type": role, "message": {"role": role, "content": raw}}) + "\n")
    scrub = watcher_bridge.scrub_secrets

    def fail(_item):
        raise ValueError(raw)

    monkeypatch.setattr(watcher_bridge, f"{stage}_content", fail)
    monkeypatch.setattr(watcher_bridge, "scrub_secrets", lambda text: scrub(text.replace("scrub-marker", "scrubbed")))
    monkeypatch.setattr(watcher_bridge, "mask_for_storage", lambda text: text.replace("mask-marker", "masked"))
    watcher = make_watcher(paths, tmp_path)
    assert watcher.poll_once() == 1
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    [publication] = queue.glob("watcher-*.jsonl")
    assert json.loads(publication.read_text())["content"] == expected
    assert json.loads(watcher.health_path.read_text())["plain_text_fallbacks_total"] == 1
    assert MESSAGES[0] not in watcher.health_path.read_text() + caplog.text
    assert drain_once(db_path=db, queue_dir=queue) == 1
    with closing(sqlite3.connect(db)) as conn:
        [(content, metadata)] = conn.execute("SELECT content, metadata FROM chunks").fetchall()
    assert content == expected
    assert json.loads(metadata)["plain_text_fallback"] == {"stage": stage, "error_type": "ValueError"}


def test_failed_plain_text_fallback_still_holds_the_checkpoint(paths, tmp_path, monkeypatch):
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)

    def fail(_item):
        raise ValueError("fixture failure")

    monkeypatch.setattr(watcher_bridge, "classify_content", fail)
    with monkeypatch.context() as fault:
        fault.setattr(watcher_bridge, "mask_for_storage", fail)
        watcher.poll_once()
        assert watcher.registry.get(str(source))[0] == 0
        assert not list(queue.glob("*.jsonl"))
        assert watcher.indexer.retained_failed_input_count() == len(MESSAGES)
        assert json.loads(watcher.health_path.read_text())["plain_text_fallbacks_total"] == 0
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert json.loads(watcher.health_path.read_text())["plain_text_fallbacks_total"] == len(MESSAGES)


@pytest.mark.parametrize(
    "middle,broken,result",
    [
        ([], False, False),
        ({"type": "user"}, False, False),
        ({"type": "assistant"}, False, False),
        ({"type": "assistant", "message": {"content": None}}, False, False),
        ({"type": "user", "message": {"content": [{"type": "text", "text": None}]}}, False, False),
        (
            "diff --git a/x.txt b/x.txt\ndeleted file mode 100644\n--- a/x.txt\n+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n-first old line\n-second old line",
            True,
            False,
        ),
        ("An invented marker that scrubs down to a short string.", True, False),
        ("<task-notification><status>completed</status></task-notification>", True, False),
        (f"<task-notification><result>{MESSAGES[1]}</result></task-notification>", True, True),
    ],
)
def test_non_note_between_good_turns(paths, tmp_path, monkeypatch, middle, broken, result):
    _root, source, queue, _db = paths
    lines = source.read_text().splitlines()
    if isinstance(middle, str):
        middle = {"type": "user", "message": {"role": "user", "content": middle}}

    scrub = watcher_bridge.scrub_secrets

    def scrub_marker(text):
        return scrub("short" if text.startswith("An invented marker") else text)

    monkeypatch.setattr(watcher_bridge, "scrub_secrets", scrub_marker)
    lines[1] = json.dumps(middle)
    source.write_text("\n".join(lines) + "\n")

    def fail(_entry):
        raise ValueError("fixture failure")

    if broken:
        monkeypatch.setattr(watcher_bridge, "classify_content", fail)
    watcher = make_watcher(paths, tmp_path)
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert watcher.indexer.retained_failed_input_count() == 0
    rows = [json.loads(line) for path in queue.glob("*.jsonl") for line in path.read_text().splitlines()]
    assert sorted(row["content"] for row in rows) == sorted(MESSAGES if result else MESSAGES[::2])
    if result:
        row = next(row for row in rows if row["content"] == MESSAGES[1])
        assert row["sender"] == "assistant"
        assert row["metadata"]["role_source"] == "task_notification_result"


@pytest.mark.parametrize("keep,replace", [(1, False), (2, False), (1, True)])
def test_shrink_or_replace_held_generation(paths, tmp_path, monkeypatch, keep, replace):
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    mask = watcher_bridge.mask_for_storage

    def fail_second(text):
        if text == MESSAGES[1]:
            raise ValueError("fixture failure")
        return mask(text)

    with monkeypatch.context() as fault:
        fault.setattr(watcher_bridge, "mask_for_storage", fail_second)
        watcher.poll_once()
        assert watcher.indexer.retained_failed_input_count() == 2
        prefix = "".join(source.read_text().splitlines(keepends=True)[:keep])
        if replace:
            source.rename(tmp_path / "old.jsonl")
        source.write_text(prefix)
        watcher.poll_once()
        watcher.poll_once()
        assert watcher.indexer.retained_failed_input_count() == (2 if replace else keep - 1)
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert watcher.indexer.retained_failed_input_count() == 0
    saved = {json.loads(line)["content"] for path in queue.glob("*.jsonl") for line in path.read_text().splitlines()}
    assert saved == set(MESSAGES if replace else MESSAGES[:keep])


def test_shrink_starts_a_new_generation_while_old_note_is_held(paths, tmp_path, monkeypatch):
    _root, source, _queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    rewinds = []
    watcher.on_rewind = lambda *args: rewinds.append(args)
    mask = watcher_bridge.mask_for_storage

    def fail_first(text):
        if text == MESSAGES[0]:
            raise ValueError("fixture failure")
        return mask(text)

    monkeypatch.setattr(watcher_bridge, "mask_for_storage", fail_first)
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == 0
    source.write_text(source.read_text().splitlines()[1] + "\n")
    watcher.poll_once()
    watcher.poll_once()
    assert len(rewinds) == 1
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert watcher.indexer.retained_failed_input_count() == 0


def test_first_seen_survives_retry_queue_failure(paths, tmp_path, monkeypatch):
    watcher = make_watcher(paths, tmp_path)

    def fail(_batch):
        raise ValueError("fixture failure")

    def queue_down(_batch):
        raise queue_io.WatcherQueuePublishError("fixture outage")

    monkeypatch.setattr(watcher.indexer, "on_flush", fail)
    watcher.poll_once()
    [first] = watcher.indexer.held_file_failures()
    monkeypatch.setattr(watcher.indexer, "on_flush", queue_down)
    watcher.poll_once()
    assert watcher.indexer.queue_publish_failed
    monkeypatch.setattr(watcher.indexer, "on_flush", fail)
    watcher.poll_once()
    [again] = watcher.indexer.held_file_failures()
    assert again["observed_at"] == again["first_seen_at"] == first["first_seen_at"]


def test_long_plain_text_fallback_preserves_both_ends(paths, tmp_path, monkeypatch):
    _root, source, queue, _db = paths
    text = "\n".join(f"{i} {MESSAGES[0]}" for i in range(60))
    source.write_text(json.dumps({"type": "user", "message": {"content": text}}) + "\n")

    def fail(_item):
        raise ValueError("fixture failure")

    monkeypatch.setattr(watcher_bridge, "chunk_content", fail)
    watcher = make_watcher(paths, tmp_path)
    watcher.poll_once()
    [publication] = queue.glob("watcher-*.jsonl")
    pieces = [json.loads(line)["content"] for line in publication.read_text().splitlines()]
    assert len(pieces) > 1
    assert text.startswith(pieces[0])
    assert text.endswith(pieces[-1])
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
