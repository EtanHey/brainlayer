import json
import sqlite3
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from brainlayer import dedupe, drain
from brainlayer.drain_liveness import check_drain_liveness


@pytest.mark.parametrize("old_count", [101, 12000])
def test_common_band_finds_best_this_week_without_reading_history(old_count):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT, created_at TEXT, project TEXT, content_type TEXT)"
    )
    dedupe.ensure_dedupe_schema(conn)
    conn.execute("CREATE INDEX idx_chunks_observability_time ON chunks(datetime(created_at) DESC, id)")
    content = "one two three four five six seven eight nine ten"
    now = "2026-12-21T00:00:00Z"
    fields = dedupe.compute_dedupe_fields(content, now)
    sql = "INSERT INTO chunks(id,content,created_at,simhash,simhash_band_0) VALUES(?,?,?,?,?)"
    conn.executemany(sql, ((str(i), content, "2025-01-01", fields.simhash, fields.bands[0]) for i in range(old_count)))
    slower = f"{int(fields.simhash, 16) ^ 1:016x}"
    conn.executemany(sql, ((f"near-{i}", content, now, slower, fields.bands[0]) for i in range(101)))
    conn.execute(sql, ("best", content, "2026-12-21T02:30:00+01:00", fields.simhash, fields.bands[0]))
    ticks = 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    conn.set_progress_handler(progress, 100)
    hit, _ = dedupe.find_duplicate(conn, chunk_id="new", content=content, created_at=now)
    assert ticks < 300
    assert hit == dedupe.DuplicateHit("best", "simhash", 0)


def test_commits_refresh_health_mid_batch_then_stuck_writer_ages(tmp_path, monkeypatch):
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "test.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    queue.mkdir()
    health = tmp_path / "health.json"
    for i in range(4):
        (queue / f"{i}.jsonl").write_text(
            json.dumps({"kind": "watcher_chunk", "chunk_id": str(i), "content": "sample"})
        )
    monkeypatch.setattr(drain, "_default_queue_dir", lambda: queue)
    monkeypatch.setattr(drain, "_default_db_path", lambda: db)
    monkeypatch.setattr(drain, "_default_log_path", lambda: tmp_path / "log")
    monkeypatch.setattr(drain, "_precompute_event_embeddings", lambda *_: {})
    monkeypatch.setattr(drain, "_apply_event", lambda *_: drain.ApplyResult())
    snapshots = []
    elapsed = 0

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 21, tzinfo=tz) + timedelta(seconds=elapsed)

    monkeypatch.setattr(drain, "datetime", Clock)
    monkeypatch.setattr(
        drain, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=lambda _: None, time=drain.time.time)
    )

    def checkpoint(conn, *_):
        nonlocal elapsed
        assert conn.getautocommit()
        snapshots.append(json.loads(health.read_text()) if health.exists() else None)
        elapsed += 1 if len(snapshots) == 1 else 151
        return 0

    monkeypatch.setattr(drain, "_post_commit_checkpoint", checkpoint)
    drain.run_daemon(0, 4, health_path=health, max_cycles=1, replay_fallbacks_fn=lambda: None)
    assert len(snapshots) == 4
    assert snapshots[0] and snapshots[0]["drained_total"] == 1
    assert snapshots[1] == snapshots[0]
    assert snapshots[3]["drained_total"] == 4
    updated = datetime.fromisoformat(snapshots[3]["updated_at"])
    assert updated - datetime.fromisoformat(snapshots[0]["updated_at"]) == timedelta(seconds=303)
    assert (
        check_drain_liveness(
            drain_label="test", drain_loaded=True, queue_count=2, drain_health=snapshots[3], now=updated
        )
        is None
    )
    issue = check_drain_liveness(
        drain_label="test",
        drain_loaded=True,
        queue_count=2,
        drain_health=snapshots[3],
        now=updated + timedelta(seconds=301),
    )
    assert issue and issue.code == "drain_liveness_stalled"
