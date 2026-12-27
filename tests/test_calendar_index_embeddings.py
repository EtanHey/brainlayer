"""Calendar replay against watcher IDs, using actual JSONL, SQLite and fake vectors."""

import json
import os
import struct

import pytest
from typer.testing import CliRunner

import brainlayer.cli as cli
import brainlayer.index_new as adapter
from brainlayer import index_admission, vector_store
from brainlayer.dedupe import normalized_exact_hash
from brainlayer.embeddings import EmbeddedChunk
from brainlayer.index_budget import calendar_index_work_budget_s
from brainlayer.vector_store import VectorStore
from brainlayer.watcher_bridge import _realtime_chunk_id
from tests._clock import patch_clock

STAMP = "2026-01-01T00:00:00Z"


def vector(text):
    return list(text.encode()[:1024].ljust(1024, b"\0"))


def message(i):
    return f"Please inspect the synthetic calendar example number {i} before indexing it."


def line(i):
    return json.dumps(dict(type="user", timestamp=STAMP, message=dict(role="user", content=message(i)))) + "\n"


@pytest.fixture
def calendar(tmp_path, monkeypatch):
    source = tmp_path / "projects"
    source.mkdir()
    path = source / "12345678-1234-1234-1234-123456789abc.jsonl"
    db = tmp_path / "fixture.db"
    monkeypatch.setenv("BRAINLAYER_WRITER_PIDFILE_DIR", str(tmp_path / "pidfiles"))
    monkeypatch.setenv("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD", "100000")
    monkeypatch.setenv("BRAINLAYER_LAUNCHD_SERVICE", "index")
    monkeypatch.setattr(cli, "get_db_path", lambda: db)
    monkeypatch.setattr(cli, "_calendar_index_budget_s", lambda: 90)
    encoded = []

    def embed(chunks, **kwargs):
        encoded.extend(c.content for c in chunks)
        return [EmbeddedChunk(c, vector(c.content)) for c in chunks]

    monkeypatch.setattr(adapter, "embed_chunks", embed)
    return path, db, encoded


def seed(path, db, n):
    rows = []
    for i in range(n):
        content = message(i)
        rows.append(
            dict(
                id=_realtime_chunk_id(path.stem, None, normalized_exact_hash(content)[:16]),
                content=content,
                source_file=str(path),
                source="realtime_watcher",
                created_at=STAMP,
                content_type="user_message",
                tags=["watcher"],
            )
        )
    with VectorStore(db) as store:
        if rows:
            store.upsert_chunks(rows, [vector(r["content"]) for r in rows])


def run(path):
    return CliRunner().invoke(cli.app, ["index", str(path.parent)])


@pytest.mark.parametrize("existing", [64, 32, 0])
def test_watcher_replay(calendar, existing):
    path, db, encoded = calendar
    path.write_text("".join(map(line, range(64))))
    seed(path, db, existing)
    result = run(path)
    assert result.exit_code == 0, (result.output, result.exception)
    with VectorStore(db, readonly=True) as store:
        rows = list(store.conn.execute("SELECT id, source, seen_count, tags FROM chunks"))
        merges = list(store.conn.execute("SELECT chunk_id_dropped,chunk_id_kept FROM dedupe_audit"))
        assert f"INDEX_VECTORS checked=64 current={existing} watcher_current={existing}" in result.output
        assert sorted(merges) == sorted(
            store.conn.execute("SELECT old_chunk_id, canonical_chunk_id FROM chunk_id_alias")
        )
        assert len(rows) == 64 and len(merges) == existing
        assert sum(r[2] for r in rows) == 64 + existing
        assert all(
            json.loads(tags) == ["watcher"] and seen == 2
            for _, source, seen, tags in rows
            if source == "realtime_watcher"
        )
        assert store.conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone() == (64,)
        for text, blob in store.conn.execute("SELECT content,embedding FROM chunks JOIN chunk_vectors ON chunk_id=id"):
            assert list(struct.unpack("1024f", blob)) == vector(text)
    with path.open("a") as f:
        f.write(line(64))
    checkpoint = cli._CalendarIndexCheckpoint(db, path.parent, None, False)
    checkpoint.begin([path])
    checkpoint.measured(path, 65)
    assert checkpoint.backlog()["chunks_remaining"] == 1
    assert encoded == [message(i) for i in range(existing, 64)]


def hotlane(db):
    from scripts.hotlane_brainbar_daemon import _run_split_cycle

    encoded = []

    def encode(text):
        encoded.append(text)
        return vector(text)

    _run_split_cycle(
        db_path=db,
        vector_store_cls=VectorStore,
        embed_fn=encode,
        recent_limit=5,
        backlog_batch=16,
        enrich_limit=0,
        enrich_since_hours=0,
    )
    return encoded


def test_stale_hint_rechecks_under_lock_and_hotlane_repairs(calendar, monkeypatch):
    path, db, encoded = calendar
    path.write_text(line(0))
    seed(path, db, 1)
    original = VectorStore.upsert_chunks

    def race(store, rows, embeddings, **kw):
        assert not store.conn.in_transaction
        assert embeddings == [None]
        # A competing writer changes the only matching row and invalidates its vector.
        with VectorStore(db) as other:
            target = other.conn.execute("SELECT id FROM chunks").fetchone()[0]
            original(other, [dict(rows[0], id=target, content=message(77))], [None])
        return original(store, rows, embeddings, **kw)

    monkeypatch.setattr(VectorStore, "upsert_chunks", race)
    result = run(path)
    assert result.exit_code == 0, (result.output, result.exception)
    assert encoded == []
    assert sorted(hotlane(db)) == sorted([message(0), message(77)])
    with VectorStore(db, readonly=True) as store:
        assert store.conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone() == (2,)
        assert store.conn.execute("SELECT COUNT(*) FROM chunk_id_alias").fetchone() == (0,)


@pytest.fixture
def elapsed(monkeypatch):
    seconds = [0.0]

    def sleep(delay):
        assert 0 < delay <= 30
        seconds[0] += delay

    for module in (cli, adapter, index_admission, vector_store):
        patch_clock(monkeypatch, module, monotonic=lambda: seconds[0])
    monkeypatch.setattr(adapter, "_sleep", sleep)
    return seconds


def test_busy_pass_skips_ahead_then_paces_batches(calendar, monkeypatch, elapsed):
    path, db, encoded = calendar
    later = path.with_name("22345678-1234-1234-1234-123456789abc.jsonl")
    path.write_text(line(128))
    later.write_text("".join(map(line, range(128))))
    seed(later, db, 128)
    monkeypatch.setenv("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD", "8")
    monkeypatch.setattr(os, "getloadavg", lambda: (30, 0, 0))
    result = run(path)
    assert result.exit_code == 0 and not encoded, result.output
    assert "committed_chunks=128" in result.output
    assert not json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())["deferred"]
    path.write_text("".join(map(line, range(128, 576))))
    elapsed[0] = 0
    turns = []
    encode = adapter.embed_chunks

    def record(chunks, **kw):
        turns.append(elapsed[0])
        return encode(chunks, **kw)

    monkeypatch.setattr(adapter, "embed_chunks", record)
    monkeypatch.setattr(cli, "_calendar_index_budget_s", lambda: 1800)
    result = run(path)
    assert result.exit_code == 0, result.output
    assert elapsed[0] == calendar_index_work_budget_s(1800)
    assert turns == [300, 600, 900, 1200, 1500]
    assert len(encoded) == 5 * 64
    assert encoded == [message(i) for i in range(128, 448)]
    monkeypatch.setattr(os, "getloadavg", lambda: (1, 0, 0))
    assert run(path).exit_code == 0
    assert encoded == [message(i) for i in range(128, 576)]


def test_pause_spends_budget_before_scheduler_retry(calendar, monkeypatch, elapsed):
    import datetime as dt

    from brainlayer.job_schedules import dispatch_due, mark

    path, db, encoded = calendar
    path.write_text(line(0))
    seed(path, db, 0)
    (db.parent / "hotlane.pause").touch()
    monkeypatch.setattr(cli, "_calendar_index_budget_s", lambda: 1800)
    due = dt.datetime.fromisoformat("2026-12-26T14:00:00+02:00")
    rows = {"index": dict(enabled=True, effective_at=due.isoformat(), weekday=None, time="14:00")}
    entries = {}
    mark(db.parent, entries, "index", due, "running")
    result = run(path)
    assert result.exit_code == 75 and not encoded, result.output
    assert elapsed[0] == calendar_index_work_budget_s(1800)
    for minute in range(1, 30):
        assert not dispatch_due(rows, entries, due + dt.timedelta(minutes=minute))
    mark(db.parent, entries, "index", due, "deferred")
    assert "index" in dispatch_due(rows, entries, due + dt.timedelta(seconds=elapsed[0] + 60))
    assert json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())["deferred"]


@pytest.mark.parametrize("reason", ["high load", "pause marker", "load unavailable"])
def test_yield_before_first_missing_vector_and_resume(calendar, monkeypatch, reason, elapsed):
    path, db, encoded = calendar
    path.write_text("".join(map(line, range(65))))
    seed(path, db, 64)
    with monkeypatch.context() as m:
        if reason == "high load":
            m.setenv("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD", "8")
            m.setattr(os, "getloadavg", lambda: (9, 0, 0))
        elif reason == "pause marker":
            (db.parent / "hotlane.pause").touch()
        else:

            def unavailable():
                raise OSError

            m.setattr(os, "getloadavg", unavailable)
        result = run(path)
    assert result.exit_code == 0 and f"reason={reason}" in result.output, result.output
    assert not encoded
    files = json.loads(next(db.parent.glob("index-checkpoint-*.json")).read_text())["files"]
    assert files[str(path.resolve())]["next_chunk"] == 64
    (db.parent / "hotlane.pause").unlink(missing_ok=True)
    assert run(path).exit_code == 0
    assert encoded == [message(64)]
    with VectorStore(db, readonly=True) as store:
        assert store.conn.execute("SELECT sum(seen_count) FROM chunks").fetchone() == (129,)


@pytest.mark.parametrize("value", ["abc", "nan", "-1", "", None])
def test_bad_load_setting_uses_default(calendar, monkeypatch, value):
    from brainlayer import hotlane_budget

    path, db, encoded = calendar
    path.write_text(line(0))
    seed(path, db, 0)
    name = "BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD"

    def cores():
        if value is None:
            raise OSError("sysctl failed")
        return 4

    monkeypatch.setattr(hotlane_budget, "_performance_cores", cores)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.setattr(os, "getloadavg", lambda: (8, 0, 0))
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    result = run(path)
    assert result.exit_code == 0 and encoded == [message(0)], result.output
    assert result.output.count(name) == 1 and "using default 8" in result.output


def test_rewrite_replaces_vector_and_reuses_unchanged_position(calendar):
    path, db, encoded = calendar
    path.write_text(line(0) + line(1))
    seed(path, db, 0)
    assert run(path).exit_code == 0
    path.write_text(line(0) + line(1234))

    assert run(path).exit_code == 0
    assert encoded == [message(0), message(1), message(1234)]
    with VectorStore(db, readonly=True) as store:
        vectors = dict(store.conn.execute("SELECT chunk_id,embedding FROM chunk_vectors"))
        assert list(struct.unpack("1024f", vectors[f"{path}:0"])) == vector(message(0))
        assert list(struct.unpack("1024f", vectors[f"{path}:1"])) == vector(message(1234))


def test_missing_watcher_vector_and_incomplete_encoder(calendar, monkeypatch):
    path, db, encoded = calendar
    path.write_text(line(0) + line(1) + line(2))
    seed(path, db, 2)
    with VectorStore(db) as store:
        target = store.conn.execute("SELECT id FROM chunks WHERE content=?", (message(1),)).fetchone()[0]
        store._delete_chunk_vector(store.conn.cursor(), target)
    with monkeypatch.context() as m:
        m.setattr(adapter, "embed_chunks", lambda chunks, **kw: [EmbeddedChunk(chunks[0], vector(chunks[0].content))])
        result = run(path)
        assert result.exit_code == 1 and "embeddings do not match" in result.output
    assert run(path).exit_code == 0
    assert encoded == [message(1), message(2)]
    assert hotlane(db) == []


def test_abrupt_exit_after_checkpoint_resumes_without_remerging(calendar):
    import subprocess
    import sys
    from pathlib import Path

    path, db, encoded = calendar
    path.write_text("".join(map(line, range(66))))
    seed(path, db, 32)
    child = """
import os, sys
from pathlib import Path
from typer.testing import CliRunner
import brainlayer.cli as cli
import brainlayer.index_new as adapter
from brainlayer.embeddings import EmbeddedChunk
cli.get_db_path = lambda: Path(sys.argv[2])
cli._calendar_index_budget_s = lambda: 90
from tests.test_calendar_index_embeddings import vector
adapter.embed_chunks = lambda chunks, **kw: [EmbeddedChunk(c, vector(c.content)) for c in chunks]
save = cli._CalendarIndexCheckpoint.save
def stop(self, *args, **kwargs):
    save(self, *args, **kwargs)
    os._exit(42)
cli._CalendarIndexCheckpoint.save = stop
CliRunner().invoke(cli.app, ["index", sys.argv[1]])
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    result = subprocess.run([sys.executable, "-c", child, str(path.parent), str(db)], env=env, timeout=45)
    assert result.returncode == 42
    resumed = run(path)
    assert resumed.exit_code == 0, resumed.output
    assert encoded == [message(64), message(65)]
    with VectorStore(db, readonly=True) as store:
        assert store.conn.execute("SELECT COUNT(*), SUM(seen_count) FROM chunks").fetchone() == (66, 98)
        assert store.conn.execute("SELECT COUNT(*) FROM dedupe_audit").fetchone() == (32,)


def test_mask_precedes_lookup_and_encoding(calendar, monkeypatch):
    path, db, encoded = calendar
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(db.parent / "absent.env"))
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "labelled")
    path.write_text(
        line(0).replace(message(0), "Please review this synthetic account number 12345678 for the calendar.")
    )
    seed(path, db, 0)
    hashes = []
    original = adapter.normalized_exact_hash

    def observe(text):
        hashes.append(text)
        return original(text)

    monkeypatch.setattr(adapter, "normalized_exact_hash", observe)
    result = run(path)
    assert result.exit_code == 0, result.output
    assert hashes == encoded and "[personal-number]" in hashes[0] and "12345678" not in hashes[0]


def test_last_lookup_uses_remaining_budget(calendar, monkeypatch):
    path, db, encoded = calendar
    path.write_text(line(0))
    seed(path, db, 0)
    clock = [100.0]
    for module in (adapter, index_admission, vector_store):
        patch_clock(monkeypatch, module, monotonic=lambda: clock[0])

    def expired(*args):
        clock[0] += 5
        return True

    monkeypatch.setattr(adapter.CalendarEmbeddings, "needs_vector", expired)
    from brainlayer.pipeline.chunk import chunk_content
    from brainlayer.pipeline.classify import classify_content

    with VectorStore(db) as store, pytest.raises(adapter.IndexDeadlineExceeded):
        adapter.index_chunks_to_sqlite(
            chunk_content(classify_content(json.loads(line(0)))),
            str(path),
            store=store,
            deadline_monotonic=104.0,
            calendar_embeddings=adapter.CalendarEmbeddings(db, 100000),
        )
    assert not encoded
