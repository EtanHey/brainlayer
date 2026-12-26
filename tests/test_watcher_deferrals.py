"""Backpressure for callbacks which return successfully but defer an entire source."""

import json
import os
import time
from pathlib import Path

import pytest

from brainlayer.watcher import JSONLWatcher, WatchRoot
from brainlayer.watcher_bridge import FlushWatermarks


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


@pytest.mark.parametrize("change", ["restart", "rewind", "replace"])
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
    else:
        source.write_text("")
        append(source, "second")
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == 0
    assert not stored
    offline = False
    watcher.poll_once()
    watcher.poll_once()
    assert stored == [original, "second"]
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
