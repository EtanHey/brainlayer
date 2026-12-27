"""Backpressure for callbacks which return successfully but defer an entire source."""

import json
import os
import time
from pathlib import Path

import pytest

from brainlayer import watcher
from brainlayer.queue_io import WatcherQueuePublishError
from brainlayer.watcher import BatchIndexer, JSONLWatcher, WatchRoot
from brainlayer.watcher_bridge import FlushWatermarks
from tests._clock import patch_clock


def append(path: Path, text: str):
    message = {"role": "user", "content": text}
    record = {"type": "user", "message": message}
    if path.name.startswith("rollout"):
        record = {
            "type": "response_item",
            "payload": {"type": "message", **message, "content": [{"type": "input_text", "text": text}]},
        }
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def test_sustained_deferral(tmp_path):
    codex = tmp_path / "codex"
    claude = tmp_path / "claude"
    codex.mkdir()
    claude.mkdir()
    held = codex / "rollout-example.jsonl"
    free = claude / "free.jsonl"
    stored = {str(held): [], str(free): []}
    attempts = 0
    offline = True

    def flush(items):
        nonlocal attempts
        attempts += len(items)
        result = FlushWatermarks()
        for item in items:
            source = item["_source_file"]
            if offline and source == str(held):
                result.deferred_entries.append(item)
            else:
                stored[source].append(item["_line_end_offset"])
                result[source] = item["_line_end_offset"]
                result.inserted += 1
        return result

    watcher = JSONLWatcher(
        watch_roots=[WatchRoot("codex", codex), WatchRoot("claude", claude, "*.jsonl")],
        registry_path=tmp_path / "offsets.json",
        health_path=tmp_path / "watcher-health.json",
        on_flush=flush,
        flush_interval_ms=0,
        catch_up_budget_s=0,
    )
    work = []
    times = []
    ends = []
    for i in range(1000):
        append(held, f"held message {i}")
        ends.append(held.stat().st_size)
        append(free, f"free message {i}")
        before = attempts
        start = time.perf_counter()
        watcher.poll_once()
        times.append(time.perf_counter() - start)
        work.append(attempts - before)
        assert watcher.registry.get(str(held))[0] == 0
        assert watcher.registry.get(str(free))[0] == free.stat().st_size
    health = json.loads(watcher.health_path.read_text())
    print(
        f"load={os.getloadavg()} examined={attempts} peak={max(work)} last={work[-1]} "
        f"mean_ms={1000 * sum(times) / len(times):.3f} last_100_mean_ms={sum(times[-100:]) * 10:.3f} "
        f"healthy={len(stored[str(free)])} failed_per_min={health['failed_flush_inputs_per_minute']} "
        f"catch_up={health['catch_up']}"
    )
    assert len(stored[str(free)]) == 1000
    assert max(work) == 2
    assert health["catch_up"]["deferred"]["entries"] == 1
    assert health["catch_up"]["deferred"]["oldest_age_s"] > 0
    offline = False
    watcher.catch_up_budget_s = 5
    watcher.poll_once()
    watcher.poll_once()
    assert stored[str(held)] == ends
    assert watcher.registry.get(str(held))[0] == ends[-1]
    assert json.loads(watcher.health_path.read_text())["catch_up"]["deferred"]["entries"] == 0


@pytest.mark.parametrize("change", ["restart", "rewind", "replace", "rewrite"])
def test_deferred_source_changes(tmp_path, change):
    source = tmp_path / "session.jsonl"
    stored = []
    offline = True

    def flush(items):
        if offline:
            return FlushWatermarks(deferred_entries=items)
        stored.extend(item["message"]["content"] for item in items)
        return FlushWatermarks({str(source): items[-1]["_line_end_offset"]}, inserted=len(items))

    def make_watcher():
        return JSONLWatcher(
            watch_roots=[WatchRoot("claude", tmp_path, "*.jsonl")],
            registry_path=tmp_path / "offsets.json",
            on_flush=flush,
            batch_size=1,
            max_lines_per_file=1,
            flush_interval_ms=0,
            registry_flush_interval_s=0,
            catch_up_budget_s=5,
        )

    watcher = make_watcher()
    original = "first" * 100
    append(source, original)
    watcher.poll_once()
    if change == "restart":
        append(source, "second")
        watcher.poll_once()
        assert watcher.registry.get(str(source))[0] == 0
        watcher = make_watcher()
    elif change == "replace":
        replacement = tmp_path / "new"
        append(replacement, "second")
        replacement.replace(source)
    elif change == "rewrite":
        source.write_text(source.read_text().replace(original, "other" * 100))
        os.utime(source, (time.time() + 5,) * 2)
    else:
        source.write_text("")
        append(source, "second")
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == 0
    assert not stored
    offline = False
    watcher.poll_once()
    watcher.poll_once()
    assert stored == [original, "other" * 100 if change == "rewrite" else "second"]
    assert watcher.registry.get(str(source))[0] == source.stat().st_size


def test_catch_up_flushes_do_not_retry_the_held_file(tmp_path):
    slow = tmp_path / "slow.jsonl"
    fast = tmp_path / "fast.jsonl"
    for i in range(30):
        append(slow, f"slow {i}")
        append(fast, f"fast {i}")
    attempts = []

    def flush(items):
        result = FlushWatermarks()
        for item in items:
            if item["_source_file"] == str(slow):
                attempts.append(item["_line_end_offset"])
                result.deferred_entries.append(item)
            else:
                result[str(fast)] = item["_line_end_offset"]
        return result

    watcher = JSONLWatcher(
        watch_roots=[WatchRoot("claude", tmp_path, "*.jsonl")],
        registry_path=tmp_path / "offsets.json",
        on_flush=flush,
        batch_size=1,
        max_lines_per_file=1,
        flush_interval_ms=0,
        catch_up_budget_s=5,
    )
    watcher.poll_once()
    assert watcher.registry.get(str(fast))[0] == fast.stat().st_size
    assert watcher.registry.get(str(slow))[0] == 0
    attempts.clear()
    for i in range(30):
        append(fast, f"new {i}")
    watcher.poll_once()
    assert watcher.registry.get(str(fast))[0] == fast.stat().st_size
    assert len(attempts) == 1


@pytest.mark.parametrize("second_raises", [True, False])
def test_isolation_cannot_confirm_past_a_waiting_entry(second_raises):
    first, second = ({"_source_file": "f", "_line_end_offset": end} for end in (10, 20))
    neighbour = {"_source_file": "g", "_line_end_offset": 30}
    confirmed = {}
    broken = True

    def flush(items):
        if broken and (len(items) > 1 or (second_raises and items == [second])):
            raise RuntimeError("isolate failed batch")
        if first in items:
            return FlushWatermarks(deferred_entries=items)
        return FlushWatermarks({i["_source_file"]: i["_line_end_offset"] for i in items})

    indexer = BatchIndexer(flush, batch_size=2, on_confirm_batch=lambda marks, items: confirmed.update(marks))
    indexer.add([first, second])
    broken = False
    indexer.add([neighbour, neighbour.copy()])
    assert confirmed == {"g": 30}
    assert indexer.deferred_health()["entries"] == 2


def test_busy_neighbour_does_not_postpone_retry(monkeypatch):
    now = 0
    patch_clock(monkeypatch, watcher, monotonic=lambda: now)
    calls = []

    def flush(items):
        calls.append(items[0]["_source_file"])
        return FlushWatermarks(deferred_entries=items if calls[-1] == "waiting" else [])

    indexer = BatchIndexer(flush, batch_size=1, flush_interval_ms=1000)
    indexer.add([{"_source_file": "waiting"}])
    now = 0.9
    indexer.add([{"_source_file": "busy"}])
    now = 1
    indexer.tick()
    assert calls == ["waiting", "busy", "waiting"]


def test_held_publication_retries_the_same_batch():
    calls = []

    def flush(items):
        calls.append([i["_source_file"] for i in items])
        if len(calls) == 2:
            raise WatcherQueuePublishError("queue unavailable")
        return FlushWatermarks(deferred_entries=items if len(calls) == 1 else [])

    indexer = BatchIndexer(flush, batch_size=1)
    indexer.add([{"_source_file": "waiting"}])
    indexer.add([{"_source_file": "publishing"}])
    assert indexer.batch_held
    indexer.flush()
    indexer.flush()
    assert calls == [["waiting"], ["publishing"], ["publishing"], ["waiting"]]
