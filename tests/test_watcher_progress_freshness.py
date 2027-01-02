"""Check the producer's event clock against the CLI and standalone relay defaults."""

import json
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

import brainlayer.cli as cli
import brainlayer.watcher as watcher_module
from brainlayer import queue_io
from scripts.health_relay import health_relay
from tests._clock import patch_clock
from tests.test_watcher_durable_flush import MESSAGES, make_watcher


@pytest.fixture
def watch(tmp_path, monkeypatch):
    root, queue = tmp_path / "projects", tmp_path / "queue"
    root.mkdir()
    source = root / "fixture-project" / "session.jsonl"
    source.parent.mkdir()
    source.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": MESSAGES[0]}}) + "\n")
    paths = root, source, queue, tmp_path / "fixture.db"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    start = datetime(2026, 11, 2, tzinfo=UTC)
    seconds = [0]
    monotonic = time.monotonic

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            instant = start + timedelta(seconds=seconds[0])
            return instant.astimezone(tz) if tz is not None else instant.replace(tzinfo=None)

    monkeypatch.setattr(watcher_module, "datetime", Clock)
    monkeypatch.setattr(cli, "datetime", Clock)
    patch_clock(monkeypatch, watcher_module, monotonic=lambda: monotonic() + seconds[0])
    return paths, seconds, Clock


def observe(watcher, source, queue, clock):
    exists = watcher.health_path.exists()
    raw = watcher.health_path.read_text() if exists else None
    payload = json.loads(raw) if exists else None
    freshness = cli._status_watcher_freshness(payload)
    sources = {key: {"s": "absent"} for key in health_relay.SOURCES}
    if exists:
        sources["watcher"] = {"s": "ok", "text": raw}
    result = health_relay.evaluate(
        {"sources": sources, "now": clock.now(UTC).timestamp()},
        health_relay.DEFAULTS,
        [],
        False,
    )
    issues, measured, _held = result
    relay = "fresh" if "watcher" in measured else "stale" if "watcher-stale" in issues else "unmeasured"
    offsets = [watcher.registry.get(str(path))[0] for path in sorted(source.parent.glob("*.jsonl"))]
    print(
        json.dumps(
            {
                "now": clock.now(UTC).isoformat(),
                "updated_at": payload.get("updated_at") if payload else None,
                "poll_count": watcher.poll_count,
                "offsets": offsets,
                "queue_files": len(list(queue.glob("watcher-*.jsonl"))),
                "cli": freshness,
                "relay": relay,
                "relay_issues": sorted(issue for issue in issues if "watcher" in issue),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert freshness["max_age_seconds"] == 300
    assert health_relay.DEFAULTS["watcher_max_age_seconds"] == 600
    return payload, freshness["status"], relay


@pytest.mark.parametrize("prior_completion", [False, True], ids=["first-ever", "after-completion"])
def test_blocked_publication_cannot_renew_freshness(watch, tmp_path, monkeypatch, prior_completion):
    paths, seconds, clock = watch
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    if prior_completion:
        watcher.poll_once()
        initial = json.loads(watcher.health_path.read_text())["updated_at"]
        source = source.with_stem("another")
        source.write_bytes(paths[1].read_bytes())
    entered, release = threading.Event(), threading.Event()
    real_sync = queue_io._sync_directory
    errors = []

    def block(directory):
        if directory == queue:
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test failed to release private queue barrier")
        real_sync(directory)

    def poll():
        try:
            watcher.poll_once()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(queue_io, "_sync_directory", block)
    seconds[0] = 10
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        assert entered.wait(10)
        assert watcher.registry.get(str(source))[0] == 0
        assert len(list(queue.glob("watcher-*.jsonl"))) == 1 + int(prior_completion)
        observations = []
        for t in (10, 300, 301, 600, 601):
            seconds[0] = t
            observations.append(observe(watcher, source, queue, clock))
        if prior_completion:
            assert [o[0]["updated_at"] for o in observations] == [initial] * 5
            assert [o[1:] for o in observations] == [
                ("fresh", "fresh"),
                ("fresh", "fresh"),
                ("stale", "fresh"),
                ("stale", "fresh"),
                ("stale", "stale"),
            ]
        else:
            assert observations == [(None, "missing", "unmeasured")] * 5
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive() and not errors
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert observe(watcher, source, queue, clock)[1:] == ("fresh", "fresh")


def test_unconfirmed_first_retries_and_restart_leave_health_missing(watch, tmp_path, monkeypatch):
    paths, seconds, clock = watch
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    real_sync = queue_io._sync_directory

    def fail(directory):
        if directory == queue:
            raise OSError("private publication unconfirmed")
        real_sync(directory)

    with monkeypatch.context() as failure:
        failure.setattr(queue_io, "_sync_directory", fail)
        observations = []
        for t in (0, 301, 601):
            seconds[0] = t
            watcher.poll_once()
            assert watcher.registry.get(str(source))[0] == 0
            observations.append(observe(watcher, source, queue, clock))
        watcher = make_watcher(paths, tmp_path)
        seconds[0] = 902
        watcher.poll_once()
        assert watcher.registry.get(str(source))[0] == 0
        observations.append(observe(watcher, source, queue, clock))
        assert observations == [(None, "missing", "unmeasured")] * 4
        assert watcher.poll_count == 0
    watcher.poll_once()
    assert watcher.registry.get(str(source))[0] == source.stat().st_size
    assert observe(watcher, source, queue, clock)[1:] == ("fresh", "fresh")
    seconds[0] += 601
    watcher.poll_once()  # Nothing new to flush, but a quiet poll really completed.
    payload, cli_status, relay = observe(watcher, source, queue, clock)
    assert (cli_status, relay) == ("fresh", "fresh")
    assert payload["updated_at"] == payload["last_completed_at"] == clock.now(UTC).isoformat()


def test_durable_batch_times_keep_long_poll_fresh_at_both_defaults(watch, tmp_path, monkeypatch):
    paths, seconds, clock = watch
    _root, source, queue, _db = paths
    watcher = make_watcher(paths, tmp_path)
    for index in range(4):
        source.with_stem(f"second-{index}").write_bytes(source.read_bytes())
    real_sync = queue_io._sync_directory
    observations = []

    def sync(directory):
        real_sync(directory)
        if directory == queue:
            # The previous batch has finished its own barrier and advanced its offset.
            observations.append(observe(watcher, source, queue, clock))
            seconds[0] += 230

    monkeypatch.setattr(queue_io, "_sync_directory", sync)
    watcher.poll_once()
    assert observations[0] == (None, "missing", "unmeasured")
    assert len(observations) == 5 and seconds[0] > 600
    for index, (payload, cli_status, relay_status) in enumerate(observations[1:], 1):
        assert (cli_status, relay_status) == ("fresh", "fresh")
        assert payload["poll_count"] == 0 and payload["last_completed_at"] is None
        assert payload["updated_at"] == payload["last_confirmed_batch_at"]
        assert datetime.fromisoformat(payload["updated_at"]) == clock.now(UTC) - timedelta(
            seconds=(len(observations) - index) * 230
        )
    assert all(watcher.registry.get(str(path))[0] == path.stat().st_size for path in source.parent.glob("*.jsonl"))
