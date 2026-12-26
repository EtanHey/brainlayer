"""An archive reread that cannot be checked holds its whole batch.

Entries are flushed one by one after a failed batch. If only the refused entry were kept, a later
entry of the same file would confirm a higher offset, and a restart would skip the refused one.
"""

import json
import os
import sqlite3
from contextlib import closing

import apsw
import pytest

from brainlayer import drain
from brainlayer.queue_io import ArchiveCheckpointHeldError
from brainlayer.vector_store import VectorStore
from brainlayer.watcher import BatchIndexer
from brainlayer.watcher_bridge import create_flush_callback
from tests.test_codex_zst_watcher import compress as _compress
from tests.test_codex_zst_watcher import rollout, watcher

compress = _compress
ARCHIVED = "This archived answer is long enough to be kept, so it must be stored or its offset must stay unconfirmed."


@pytest.fixture
def quarantine(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    path = tmp_path / "quarantine"
    monkeypatch.setenv("BRAINLAYER_WATCHER_QUARANTINE_DIR", str(path))
    return path


def entries(tmp_path, count):
    """An archive reread ending at 456 and, for two, a filtered entry of the same file ending at 789."""
    source = str(tmp_path / "projects/alpha/session.jsonl")
    reread = {
        "type": "assistant",
        "message": {"role": "assistant", "content": ARCHIVED},
        "timestamp": "2026-12-24T12:00:00Z",
        "_source_file": source,
        "_line_end_offset": 456,
        "_archive_reconciliation": True,
    }
    return [reread, {"type": "progress", "_source_file": source, "_line_end_offset": 789}][:count]


def indexer_for(flush):
    confirmed = []
    indexer = BatchIndexer(flush, batch_size=100, on_confirm_batch=lambda marks, _batch: confirmed.append(marks))
    return indexer, confirmed


@pytest.mark.parametrize("count", [1, 2])
def test_queue_mode_keeps_the_batch_until_the_lookup_works(tmp_path, quarantine, count):
    db = tmp_path / "store.db"
    batch = entries(tmp_path, count)
    indexer, confirmed = indexer_for(create_flush_callback(db, arbitrated=True))
    indexer.add(list(batch))
    for _ in range(5):  # past the retry limit that quarantines a poison record
        indexer.flush()
        assert (confirmed, indexer._buffer) == ([], batch)
    assert indexer.retained_failed_input_count() == count
    assert not quarantine.exists() and not list((tmp_path / "queue").glob("*.jsonl"))
    VectorStore(db).close()
    indexer.flush()
    assert confirmed == [{batch[0]["_source_file"]: batch[-1]["_line_end_offset"]}]
    assert indexer._buffer == [] and indexer.retained_failed_input_count() == 0
    assert len(list((tmp_path / "queue").glob("*.jsonl"))) == 1


@pytest.mark.parametrize("count", [1, 2])
def test_direct_mode_keeps_the_batch_after_a_failed_rollback(tmp_path, quarantine, monkeypatch, count):
    db = tmp_path / "store.db"
    batch = entries(tmp_path, count)
    flush = create_flush_callback(db, arbitrated=False)
    indexer, confirmed = indexer_for(flush)

    def fail(conn, *_args):
        conn.authorizer = lambda op, first, *_rest: (
            apsw.SQLITE_DENY if (op, first) == (apsw.SQLITE_TRANSACTION, "ROLLBACK") else apsw.SQLITE_OK
        )
        raise OSError("liveness write failed")

    indexer.add(list(batch))
    with monkeypatch.context() as patch:
        patch.setattr(drain, "_record_watcher_liveness", fail)
        for _ in range(5):
            indexer.flush()
            # A single failed note waits on its file's own held list, a refused batch in the buffer.
            held = [item for items in indexer.failed_sources.values() for item in items]
            assert (confirmed, held + indexer._buffer) == ([], batch)
            assert indexer.retained_failed_input_count() == count
    assert not quarantine.exists()
    flush.close()  # rolls the unfinished row back
    indexer.on_flush = create_flush_callback(db, arbitrated=False)
    indexer.flush()
    indexer.on_flush.close()
    assert confirmed == [{batch[0]["_source_file"]: batch[-1]["_line_end_offset"]}]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (1,)


def test_the_watcher_reports_the_hold_and_goes_on_after_it(compress, tmp_path, monkeypatch, quarantine):
    db, health = tmp_path / "store.db", tmp_path / "health.json"
    old = rollout("Previously indexed original prefix prompt")
    data = old + rollout("Fresh unique suffix after the old checkpoint").splitlines(keepends=True)[1]
    instance, _ = watcher(tmp_path, monkeypatch)
    other = tmp_path / "other.jsonl"
    other.write_bytes(rollout("Original message in another session that waits for the store"))
    assert instance.poll_once() == 1
    before = other.stat()
    other.write_bytes(other.read_bytes().replace(b"Original", b"Modified"))
    os.utime(other, (before.st_mtime + 1, before.st_mtime + 1))
    archive = compress("resume.jsonl.zst", data)
    os.utime(archive, (before.st_mtime + 2, before.st_mtime + 2))
    source = str(archive.with_suffix(""))
    instance.health_path = health
    instance.indexer.on_flush = create_flush_callback(db, arbitrated=True)
    stat = archive.stat()
    token = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, ino=stat.st_ino)
    instance.registry.set(source, len(old), 0, archive=token)
    for polls in range(2, 7):
        instance.poll_once()
        report = json.loads(health.read_text())
        assert report["poll_count"] == polls and report["alerting"] is True
        assert "file_ingestion_failure" in report["alert_reasons"]
        [failure] = report["file_ingestion_failures"]
        assert failure["file_path"] == str(archive) and "checkpoint held" in failure["error"]
        assert instance.registry.get(source)[0] == len(old)
    assert not quarantine.exists() and instance.indexer.retained_failed_input_count() <= 2
    VectorStore(db).close()
    for _ in range(3):
        instance.poll_once()
    assert instance.registry.get(source)[0] == len(data)
    assert instance.registry.get(str(other))[0] == other.stat().st_size
    assert any("Modified message" in path.read_text() for path in (tmp_path / "queue").glob("*.jsonl"))
    report = json.loads(health.read_text())
    assert report["file_ingestion_failures"] == [] and "file_ingestion_failure" not in report["alert_reasons"]
    instance.stop()


def test_a_hold_gives_back_the_failure_it_covered(tmp_path, monkeypatch):
    source = str(tmp_path / "resume.jsonl")
    held = ArchiveCheckpointHeldError("checkpoint held")
    held.source_file = source
    instance, _ = watcher(tmp_path, monkeypatch)
    instance._record_file_ingestion_failure(source, OSError("quarantine failed"))
    for _ in range(2):  # a second held poll must not forget what the first one covered
        instance.indexer.checkpoint_held = held
        instance._report_checkpoint_hold()
        assert "checkpoint held" in instance._file_ingestion_failures[source]["error"]
    instance.indexer.checkpoint_held = None
    instance._report_checkpoint_hold()
    assert instance._file_ingestion_failures[source]["error"] == "quarantine failed"
    instance._clear_file_ingestion_failure(source)
    instance._report_checkpoint_hold()
    assert source not in instance._file_ingestion_failures
    instance.stop()


def test_failed_archive_does_not_spend_the_next_polls_only_decode_slot(compress, tmp_path, monkeypatch):
    instance, accepted = watcher(tmp_path, monkeypatch, cap=1, max_lines=2)
    data = rollout(ARCHIVED)
    blocked = compress("held.jsonl.zst", data + data.splitlines(keepends=True)[1] * 5)
    accept = instance.indexer.on_flush

    def fail_held(items):
        if items[0]["_source_file"] == str(blocked.with_suffix("")):
            raise ValueError("fixture failure")
        return accept(items)

    instance.indexer.on_flush = fail_held
    try:
        instance.poll_once()
        assert instance.indexer.retained_failed_input_count() > 0
        other = compress("other.jsonl.zst", rollout("Another archive has a note to read this poll."))
        instance.poll_once()
        assert [entry["_source_file"] for entry in accepted] == [str(other.with_suffix(""))]
    finally:
        instance.stop()
