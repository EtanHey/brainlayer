"""The fallback queue drains itself.

The write half of the brain_store fallback worked for months while the replay half
only ever ran when a human typed the script: 122 memories sat in
`docs.local/decisions` from June and July, invisible to `brain_search`, while every
agent that said "brainlayer's down, it'll replay" was misinforming Etan. A queue
nothing drains on its own is the hidden-crash-loop class, so the drain daemon sweeps
it at startup — under a bound, so a pathological backlog cannot flood the queue on
every restart.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest


def _git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _repo(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(("git", "init", "-q"), cwd=path, env=_git_env(), check=True)
    return path


def _pending(repo: Path, name: str) -> Path:
    path = repo / "docs.local" / "decisions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "intended_brain_store: true\n"
        "importance: 8\n"
        "tags: [correction]\n"
        "timestamp: 2026-06-28T10:00:00+03:00\n"
        "reason: transport_closed\n"
        "chunk_id:\n"
        "---\n"
        f"body of {name}\n",
        encoding="utf-8",
    )
    return path


def test_enqueue_pending_fallbacks_reports_deferred_and_leaves_nothing_unseen(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    _pending(repo, "one.md")
    _pending(repo, "two.md")
    queued = []

    def enqueue(**kwargs):
        target = tmp_path / "queue" / f"{len(queued)}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n", encoding="utf-8")
        queued.append(kwargs)
        return target

    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=enqueue,
        replayed_by="test",
        limit=10,
    )

    assert len(queued) == 2
    assert summary["pending_before"] == 2
    assert summary["attempted"] == 2
    assert summary["remaining"] == 0
    assert summary["outcome_counts"] == {"deferred": 2}


def test_enqueue_pending_fallbacks_stops_at_the_batch_bound(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    for index in range(5):
        _pending(repo, f"file-{index}.md")
    queued = []

    def enqueue(**kwargs):
        target = tmp_path / "queue" / f"{len(queued)}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n", encoding="utf-8")
        queued.append(kwargs)
        return target

    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=enqueue,
        replayed_by="test",
        limit=2,
    )

    assert len(queued) == 2
    assert summary["pending_before"] == 5
    assert summary["attempted"] == 2
    assert summary["limit"] == 2
    assert summary["remaining"] == 3


def test_refused_notes_do_not_use_up_the_batch_bound(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    for name in ("a-refused.md", "b-refused.md"):
        path = _pending(repo, name)
        path.write_text(path.read_text().replace(f"body of {name}", "BrainLayer MCP is down"))
    good = [_pending(repo, name) for name in ("c-good.md", "d-good.md")]
    queued = []

    def enqueue(**kwargs):
        queued.append(kwargs["fallback_source_path"])
        target = tmp_path / f"{len(queued)}.jsonl"
        target.write_text("{}\n")
        return target

    for sweep in (1, 2):
        summary = enqueue_pending_fallbacks(
            gits_root=tmp_path / "gits", scope_map={}, enqueue_func=enqueue, replayed_by="test", limit=1
        )
        assert queued == [str(path) for path in good[:sweep]]
        assert (summary["attempted"], summary["queued"], len(summary["refused"])) == (1, 1, 2)


def test_a_sweep_of_refused_notes_stops_at_its_deadline(tmp_path, monkeypatch):
    from brainlayer import fallback_replay

    repo = _repo(tmp_path / "gits", "systems")
    for index in range(6):
        _pending(repo, f"{index}.md")
    clock = {"now": 0.0}
    tried = []

    def refuse(entry, **_kwargs):
        tried.append(entry.path.name)
        clock["now"] += 8
        return fallback_replay.ReplayResult(entry.path, False, None, error="refused", outcome="held")

    monkeypatch.setattr(fallback_replay, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(fallback_replay, "queue_entry", refuse)
    summary = fallback_replay.enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits", scope_map={}, enqueue_func=None, replayed_by="test", limit=1
    )
    assert tried == ["0.md", "1.md", "2.md"]
    assert (summary["attempted"], summary["remaining"], len(summary["held"])) == (0, 6, 3)


def test_enqueue_pending_fallbacks_rejects_a_nonpositive_bound(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    with pytest.raises(ValueError):
        enqueue_pending_fallbacks(
            gits_root=tmp_path,
            scope_map={},
            enqueue_func=lambda **_kwargs: tmp_path / "unused.jsonl",
            replayed_by="test",
            limit=0,
        )


def test_enqueue_pending_fallbacks_reports_a_per_file_error_without_abandoning_the_rest(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    _pending(repo, "aaa-boom.md")
    _pending(repo, "zzz-fine.md")
    queued = []

    def enqueue(**kwargs):
        if "aaa-boom" in str(kwargs["fallback_source_path"]):
            raise RuntimeError("queue write failed")
        target = tmp_path / "queue" / "ok.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}\n", encoding="utf-8")
        queued.append(kwargs)
        return target

    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=enqueue,
        replayed_by="test",
        limit=10,
    )

    assert len(queued) == 1
    assert summary["outcome_counts"] == {"deferred": 1, "error": 1}
    assert summary["errors"] == 1


def test_run_daemon_sweeps_once_after_the_first_empty_cycle(tmp_path):
    from brainlayer.drain import run_daemon

    calls = []
    started = threading.Event()

    def sweep():
        calls.append("fallback-sweep")
        started.set()

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=tmp_path / "drain-health.json",
        drain_once_fn=lambda **_kwargs: calls.append("drain") or 0,
        sleep_fn=lambda _seconds: None,
        max_cycles=3,
        replay_fallbacks_fn=sweep,
    )

    assert started.wait(5)
    assert calls[0] == "drain"
    assert calls.count("fallback-sweep") == 1
    assert calls.count("drain") == 3


def test_run_daemon_keeps_draining_when_the_fallback_sweep_raises(tmp_path):
    from brainlayer.drain import run_daemon

    drained = []
    attempted = threading.Event()

    def boom():
        attempted.set()
        raise RuntimeError("inventory blew up")

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=tmp_path / "drain-health.json",
        drain_once_fn=lambda **_kwargs: drained.append("drain") or 0,
        sleep_fn=lambda _seconds: None,
        max_cycles=2,
        replay_fallbacks_fn=boom,
    )

    assert attempted.wait(5)
    assert drained == ["drain", "drain"]


def test_fallback_sweep_on_start_defaults_to_enabled_and_logs_its_receipt(monkeypatch, tmp_path):
    from brainlayer import drain, fallback_replay

    monkeypatch.delenv("BRAINLAYER_FALLBACK_REPLAY_ON_START", raising=False)
    seen = {}

    def fake_sweep(**kwargs):
        seen.update(kwargs)
        return {"pending_before": 3, "attempted": 3, "remaining": 0, "outcome_counts": {"deferred": 3}, "errors": 0}

    monkeypatch.setattr(fallback_replay, "enqueue_pending_fallbacks", fake_sweep)

    log_path = tmp_path / "drain.log"
    summary = drain.replay_fallbacks_on_start(log_path=log_path)

    assert summary["attempted"] == 3
    assert seen["limit"] == drain.DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT
    assert seen["replayed_by"] == "brainlayer-drain-start"
    assert "fallback replay on start" in log_path.read_text(encoding="utf-8")


def test_fallback_sweep_bound_is_configurable_and_ignores_junk(monkeypatch):
    from brainlayer import drain

    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START_LIMIT", "7")
    assert drain._fallback_replay_on_start_limit() == 7

    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START_LIMIT", "not-a-number")
    assert drain._fallback_replay_on_start_limit() == drain.DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT

    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START_LIMIT", "-4")
    assert drain._fallback_replay_on_start_limit() == drain.DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT


def _queue_file(tmp_path: Path, name: str) -> Path:
    target = tmp_path / "queue" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}\n", encoding="utf-8")
    return target


def test_opt_out_blocks_the_symbol_production_actually_calls(monkeypatch, tmp_path):
    """Round-1 review, #777 @198-205 (HIGH).

    The old version patched `drain.enqueue_pending_fallbacks_for_start` with `raising=False` — a name
    that exists nowhere in `src/`. It created a dead attribute nothing reads, so removing the early
    return would have left this test green while the sweep hit the real filesystem. Patch the symbol
    `replay_fallbacks_on_start` really imports.
    """
    from brainlayer import drain, fallback_replay

    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START", "0")
    calls = []
    monkeypatch.setattr(
        fallback_replay,
        "enqueue_pending_fallbacks",
        lambda **kwargs: calls.append(kwargs),
    )

    assert drain.replay_fallbacks_on_start(log_path=tmp_path / "drain.log") is None
    assert calls == []


def test_the_opt_out_test_would_catch_a_broken_early_return(monkeypatch, tmp_path):
    """The mutation the test above must fail on: an enabled check that ignores the env."""
    from brainlayer import drain, fallback_replay

    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START", "0")
    monkeypatch.setattr(drain, "_fallback_replay_on_start_enabled", lambda: True)
    calls = []
    monkeypatch.setattr(fallback_replay, "enqueue_pending_fallbacks", lambda **kwargs: calls.append(kwargs) or {})

    drain.replay_fallbacks_on_start(log_path=tmp_path / "drain.log")

    # With the early return defeated, the production symbol IS reached — which is exactly what the
    # previous assertion proves does not happen while the opt-out holds.
    assert len(calls) == 1


def test_the_bound_is_spent_on_files_that_still_need_queueing(tmp_path):
    """Round-1 review, #777 @294-307 (MEDIUM).

    `inventory.pending` keeps a file until the DRAIN marks `chunk_id`, so a file already on the queue
    is still pending. `pending[:limit]` therefore spent the whole bound on head files that
    `queue_entry` only no-ops on, and the unqueued tail was never selected — on a KeepAlive restart
    loop, the same head could starve the tail forever.
    """
    from brainlayer.fallback_replay import enqueue_pending_fallbacks, parse_fallback_file, queue_entry

    repo = _repo(tmp_path / "gits", "systems")
    for index in range(4):
        _pending(repo, f"head-{index}.md")
    for index in range(3):
        _pending(repo, f"tail-{index}.md")

    # Put the four `head-*` files on the queue first; they stay `pending` until the drain marks them.
    for index in range(4):
        path = repo / "docs.local" / "decisions" / f"head-{index}.md"
        queue_entry(
            parse_fallback_file(path),
            enqueue_func=lambda _i=index, **_kwargs: _queue_file(tmp_path, f"head-{_i}.jsonl"),
            replayed_by="test",
        )

    queued = []
    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=lambda **kwargs: queued.append(kwargs) or _queue_file(tmp_path, f"new-{len(queued)}.jsonl"),
        replayed_by="test",
        limit=3,
    )

    # The bound went to the tail, not to four no-ops on the head.
    assert len(queued) == 3
    assert sorted(Path(call["fallback_source_path"]).name for call in queued) == [
        "tail-0.md",
        "tail-1.md",
        "tail-2.md",
    ]
    assert summary["pending_before"] == 7
    assert summary["already_queued"] == 4
    assert summary["awaiting_queue"] == 3
    assert summary["queued"] == 3
    assert summary["remaining"] == 0


def test_remaining_counts_a_failed_file_as_still_owed(tmp_path):
    """Round-1 review, #777 @123-151 (LOW).

    Two pending, one enqueue failure: `remaining` used to be `pending - attempted` = 0, while one
    file was still pending and would reappear on the next start. A receipt that reports 0 owed while
    owing 1 is the same class of lie this whole lane exists to remove.
    """
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    _pending(repo, "aaa-boom.md")
    _pending(repo, "zzz-fine.md")

    def enqueue(**kwargs):
        if "aaa-boom" in str(kwargs["fallback_source_path"]):
            raise RuntimeError("queue write failed")
        return _queue_file(tmp_path, "ok.jsonl")

    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=enqueue,
        replayed_by="test",
        limit=10,
    )

    assert summary["pending_before"] == 2
    assert summary["attempted"] == 2
    assert summary["queued"] == 1
    assert summary["errors"] == 1
    assert summary["remaining"] == 1


def test_remaining_reports_the_tail_the_bound_did_not_reach(tmp_path):
    from brainlayer.fallback_replay import enqueue_pending_fallbacks

    repo = _repo(tmp_path / "gits", "systems")
    for index in range(5):
        _pending(repo, f"file-{index}.md")
    queued = []

    summary = enqueue_pending_fallbacks(
        gits_root=tmp_path / "gits",
        scope_map={},
        enqueue_func=lambda **kwargs: queued.append(kwargs) or _queue_file(tmp_path, f"q-{len(queued)}.jsonl"),
        replayed_by="test",
        limit=2,
    )

    assert summary["awaiting_queue"] == 5
    assert summary["attempted"] == 2
    assert summary["queued"] == 2
    assert summary["remaining"] == 3


def test_is_already_queued_is_the_predicate_queue_entry_short_circuits_on(tmp_path):
    """One definition, so batch selection and the short-circuit cannot drift apart."""
    from brainlayer.fallback_replay import is_already_queued, parse_fallback_file, queue_entry

    repo = _repo(tmp_path / "gits", "systems")
    path = _pending(repo, "one.md")
    assert is_already_queued(parse_fallback_file(path)) is False

    queue_file = _queue_file(tmp_path, "one.jsonl")
    queue_entry(parse_fallback_file(path), enqueue_func=lambda **_kwargs: queue_file, replayed_by="test")
    assert is_already_queued(parse_fallback_file(path)) is True

    # A queue file that vanished means it is NOT queued any more — it needs a slot again.
    queue_file.unlink()
    assert is_already_queued(parse_fallback_file(path)) is False


def test_max_cycles_zero_is_a_true_no_op(tmp_path):
    """Round-2 review, #777 @1818 (MEDIUM).

    The sweep ran BEFORE the cycle bound was checked, so `run_daemon(max_cycles=0)` still enqueued up
    to the replay limit, mutated fallback markers, appended durable queue work — and then returned
    without draining any of it. `max_cycles` is supposed to gate every daemon side effect.
    """
    from brainlayer.drain import run_daemon

    calls = []

    run_daemon(
        interval=0,
        batch_size=10,
        health_path=tmp_path / "drain-health.json",
        drain_once_fn=lambda **_kwargs: calls.append("drain") or 0,
        sleep_fn=lambda _seconds: None,
        max_cycles=0,
        replay_fallbacks_fn=lambda: calls.append("fallback-sweep"),
    )

    assert calls == []


@pytest.fixture
def startup_queue(tmp_path, monkeypatch):
    from brainlayer import drain, queue_io
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "queue.db"
    VectorStore(db).close()
    queue = tmp_path / "queue"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    monkeypatch.setattr(drain, "DEFAULT_PAUSE_SENTINEL_PATH", tmp_path / "pause")
    for i in range(3):
        queue_io.enqueue_store(content=f"waiting note number {i}")
    return queue


def test_slow_sweep_starts_after_waiting_notes_and_does_not_block_arrivals(tmp_path, startup_queue):
    import apsw

    from brainlayer import drain, queue_io

    health = tmp_path / "health.json"
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    before, released = [], []

    def sweep():
        before.extend(startup_queue.glob("*.jsonl"))
        queue_io.enqueue_store(content="arrived during sweep")
        started.set()
        released.append(release.wait(10))
        finished.set()

    def tick(_seconds):
        if json.loads(health.read_text())["drain_cycles"] == 4:
            assert started.wait(5)

    try:
        drain.run_daemon(0, 1, max_cycles=5, health_path=health, sleep_fn=tick, replay_fallbacks_fn=sweep)
        assert started.is_set() and not finished.is_set()
        assert before == []
        assert not list(startup_queue.glob("*.jsonl"))
        with apsw.Connection(str(tmp_path / "queue.db")) as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (4,)
        snapshot = json.loads(health.read_text())
        assert snapshot["fallback_replay"] == "running"
        assert snapshot["drained_total"] == 4
    finally:
        release.set()
    assert finished.wait(5) and released == [True]


def test_busy_marker_does_not_block_drain_and_is_retried_next_sweep(tmp_path, startup_queue):
    from brainlayer import drain, fallback_replay, queue_io

    root = tmp_path / "gits"
    repo = _repo(root, "systems")
    busy = _pending(repo, "a.md")
    _pending(repo, "b.md")
    summaries = []
    finished = threading.Event()

    def sweep():
        summaries.append(
            fallback_replay.enqueue_pending_fallbacks(
                gits_root=root, scope_map={}, enqueue_func=queue_io.enqueue_store, replayed_by="test", limit=1
            )
        )
        finished.set()

    # The child releases on EOF. The timeout also bounds the old blocking implementation.
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, select, sys\nf = open(sys.argv[1], 'a')\nfcntl.flock(f, fcntl.LOCK_EX)\n"
            "print('locked', flush=True)\nselect.select([sys.stdin], [], [], 10)",
            str(busy.with_name(".a.md.lock")),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout.readline().strip() == "locked"
        drain.run_daemon(
            0,
            10,
            max_cycles=2,
            health_path=tmp_path / "health.json",
            sleep_fn=lambda _: None,
            replay_fallbacks_fn=sweep,
        )
        assert finished.wait(5)
        assert holder.poll() is None
        assert summaries[0]["remaining"] == summaries[0]["queued"] == 1
        assert str(busy) in summaries[0]["held"]
        assert drain.drain_once() == 1
        assert not list(startup_queue.glob("*.jsonl"))
    sweep()
    assert summaries[1]["queued"] == 1
    assert drain.drain_once() == 1
    sweep()
    assert summaries[2]["pending_before"] == 0


def test_remaining_does_not_count_a_skipped_batch_entry_as_owed(tmp_path):
    """Round-2 review, #777 @343 (LOW).

    `queued` counted only clean DEFERRED, so an entry that turned SKIPPED under the lock — stored, or
    no longer pending, between inventory and `queue_entry` — inflated `remaining`. Race-only today,
    but the receipt would overstate the backlog the next start will actually select.
    """
    from brainlayer import fallback_replay as fr

    repo = _repo(tmp_path / "gits", "systems")
    _pending(repo, "a.md")
    _pending(repo, "b.md")

    real_queue_entry = fr.queue_entry
    seen = {"n": 0}

    def flaky_queue_entry(entry, **kwargs):
        seen["n"] += 1
        if seen["n"] == 1:
            # Simulate the race: the drain marked this one between inventory and the lock.
            return fr.ReplayResult(path=entry.path, attempted=False, chunk_id=None, outcome=fr.OUTCOME_SKIPPED)
        return real_queue_entry(entry, **kwargs)

    fr.queue_entry = flaky_queue_entry
    try:
        summary = fr.enqueue_pending_fallbacks(
            gits_root=tmp_path / "gits",
            scope_map={},
            enqueue_func=lambda **_kwargs: _queue_file(tmp_path, "ok.jsonl"),
            replayed_by="test",
            limit=10,
        )
    finally:
        fr.queue_entry = real_queue_entry

    assert summary["awaiting_queue"] == 2
    assert summary["queued"] == 1
    assert summary["outcome_counts"] == {"deferred": 1, "skipped": 1}
    # One deferred + one already-resolved skip means nothing is still owed.
    assert summary["remaining"] == 0


def test_the_inventory_walk_resolves_each_repo_root_once(tmp_path):
    """Round-2 review, #777 @316 (MEDIUM).

    The bound capped enqueues but not discovery: every daemon start re-walked and re-parsed the whole
    tree, and `_git_root` shelled out to `git rev-parse` PER FILE. Measured on the real tree that was
    412 subprocesses and ~2.6 s before the first drain cycle, on every KeepAlive restart — the same
    class of idle burn as #759. Every file in one repo shares one `decisions/` directory, so the
    resolution is cached per directory for the duration of a walk.
    """
    from brainlayer import fallback_replay as fr

    root = tmp_path / "gits"
    repo = _repo(root, "systems")
    for index in range(6):
        _pending(repo, f"f-{index}.md")

    calls = {"n": 0}
    real = fr.subprocess.check_output

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    fr.subprocess.check_output = counting
    try:
        inventory = fr.inventory_fallbacks(root, scope_map={})
    finally:
        fr.subprocess.check_output = real

    assert len(inventory.structured) == 6
    # Two listings of the repo (its notes, and all tracked names), however many notes it holds.
    assert calls["n"] == 2


def test_the_git_root_cache_does_not_leak_between_walks(tmp_path):
    """A cache that outlived a walk would hand a stale repo root to the next one."""
    from brainlayer import fallback_replay as fr

    root = tmp_path / "gits"
    repo = _repo(root, "systems")
    _pending(repo, "one.md")

    first = fr.inventory_fallbacks(root, scope_map={})
    second = fr.inventory_fallbacks(root, scope_map={})

    assert first.structured[0].origin_repo_path == second.structured[0].origin_repo_path
    assert first.structured[0].origin_repo_path == repo.resolve()


def test_the_suite_cannot_inherit_a_real_fallback_root_from_the_environment():
    """Round-2 review, #777 @1811 (LOW) — the systemic half.

    `BRAINLAYER_FALLBACK_GITS_ROOT` is absolute, so it bypasses conftest's HOME remapping entirely.
    With it exported, any test reaching the startup sweep could `queue_entry`-write markers into
    production `docs.local` files while using an isolated queue. `tests/conftest.py` now scrubs it
    for every unmarked test.
    """
    assert "BRAINLAYER_FALLBACK_GITS_ROOT" not in os.environ


def test_refused_id_keeps_file_and_next_note_drains_scrubbed(tmp_path, monkeypatch):
    from brainlayer import drain, fallback_replay, queue_io
    from brainlayer.vector_store import VectorStore

    root = tmp_path / "gits"
    repo = _repo(root, "systems")
    first = _pending(repo, "a.md")
    second = _pending(repo, "b.md")
    marker = "ghp_" + "a" * 32
    second.write_text(second.read_text() + marker)
    original_id = fallback_replay._fallback_chunk_id
    monkeypatch.setattr(
        fallback_replay, "_fallback_chunk_id", lambda entry: marker if entry.path == first else original_id(entry)
    )
    queue = tmp_path / "q"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    summary = fallback_replay.enqueue_pending_fallbacks(
        gits_root=root, scope_map={}, enqueue_func=queue_io.enqueue_store, replayed_by="test", limit=2
    )
    assert summary["errors"] == summary["remaining"] == summary["queued"] == 1
    assert "body of a.md" in first.read_text()
    assert [
        entry.path
        for entry in fallback_replay.inventory_fallbacks(root, scope_map={}).pending
        if not fallback_replay.is_already_queued(entry)
    ] == [first]
    (path,) = queue.glob("*.jsonl")
    assert marker not in path.read_text()
    event = json.loads(path.read_text())
    db = tmp_path / "private.db"
    VectorStore(db).close()
    assert drain.drain_once(db_path=db, queue_dir=queue) == 1
    store = VectorStore(db)
    try:
        (row,) = store.conn.execute("SELECT * FROM chunks").fetchall()
        assert marker not in str(row)
        chunk_id, metadata = store.conn.execute("SELECT id, metadata FROM chunks").fetchone()
        assert chunk_id == event["chunk_id"]
        assert json.loads(metadata)["secret_scrub_redactions"] == ["github"]
    finally:
        store.close()


@pytest.mark.parametrize("value", ["high", "8/10"])
def test_legacy_importance_cannot_prevent_sweep(tmp_path, startup_queue, value):
    from brainlayer import drain, fallback_replay, queue_io

    root = tmp_path / "gits"
    path = _pending(_repo(root, "systems"), "new.md")
    path.write_text(path.read_text().replace("importance: 8", f"importance: {value}"))
    old = next(startup_queue.glob("*.jsonl"))
    old.write_text(json.dumps({**json.loads(old.read_text()), "importance": value}) + "\n")
    done = threading.Event()

    def sweep():
        fallback_replay.enqueue_pending_fallbacks(
            gits_root=root, scope_map={}, enqueue_func=queue_io.enqueue_store, replayed_by="test", limit=1
        )
        done.set()

    drain.run_daemon(
        0, 10, health_path=tmp_path / "health", max_cycles=2, sleep_fn=lambda _: None, replay_fallbacks_fn=sweep
    )
    assert done.wait(2)
    assert not old.exists()
    (queued,) = startup_queue.glob("*.jsonl")
    assert json.loads(queued.read_text()).get("importance") is None
    assert drain.drain_once() == 1
    assert not fallback_replay.inventory_fallbacks(root, scope_map={}).pending


@pytest.mark.parametrize("arrivals", [False, True])
def test_stuck_initial_file_cannot_starve_sweep(tmp_path, startup_queue, monkeypatch, arrivals):
    from brainlayer import drain, queue_io

    stuck = next(startup_queue.glob("*.jsonl"))
    original = drain._partition_fallbacks

    def partition(path, *args):
        if path == stuck:
            raise ValueError("damaged hold")
        return original(path, *args)

    monkeypatch.setattr(drain, "_partition_fallbacks", partition)
    started = threading.Event()
    health = tmp_path / "health"

    def tick(_seconds):
        if arrivals:
            queue_io.enqueue_store(content=f"arrival {json.loads(health.read_text())['drain_cycles']}")

    drain.run_daemon(
        0, 10, health_path=health, max_cycles=32 if arrivals else 2, sleep_fn=tick, replay_fallbacks_fn=started.set
    )
    assert stuck.exists()
    assert json.loads(health.read_text())["drained_total"] == (33 if arrivals else 2)
    assert started.wait(2)


@pytest.mark.parametrize("release_early", [True, False])
def test_marker_held_at_commit(tmp_path, startup_queue, monkeypatch, release_early):
    import contextlib
    import fcntl
    import time

    import apsw

    from brainlayer import drain, fallback_replay, queue_io

    assert drain.drain_once() == 3
    root = tmp_path / "gits"
    path = _pending(_repo(root, "systems"), "held.md")

    def sweep():
        return fallback_replay.enqueue_pending_fallbacks(
            gits_root=root, scope_map={}, enqueue_func=queue_io.enqueue_store, replayed_by="test", limit=1
        )

    assert sweep()["queued"] == 1
    (queued,) = startup_queue.glob("*.jsonl")
    chunk = json.loads(queued.read_text())["chunk_id"]
    original = fcntl.flock
    contended = threading.Event()
    with path.with_name(".held.md.lock").open("a") as lock:
        original(lock, fcntl.LOCK_EX)

        def observe(fd, flags):
            try:
                return original(fd, flags)
            except BlockingIOError:
                contended.set()
                if release_early:
                    original(lock, fcntl.LOCK_UN)
                raise

        monkeypatch.setattr(fcntl, "flock", observe)
        start = time.monotonic()
        assert drain.drain_once() == 1
        elapsed = time.monotonic() - start
        assert contended.is_set()
        assert not queued.exists()
        if not release_early:
            assert 0.9 <= elapsed < 5
    # closing, not the connection itself: that would hold one transaction open and lock the drain out
    with contextlib.closing(apsw.Connection(str(tmp_path / "queue.db"))) as conn:
        assert conn.execute("SELECT count(*) FROM chunks WHERE id=?", (chunk,)).fetchone() == (1,)
        if not release_early:
            conn.execute("UPDATE chunks SET content='merged later' WHERE id=?", (chunk,))
            assert sweep()["queued"] == 1
            assert drain.drain_once() == 1
            assert conn.execute("SELECT content FROM chunks WHERE id=?", (chunk,)).fetchall() == [("merged later",)]
        assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (4,)
    assert fallback_replay.parse_fallback_file(path).frontmatter["chunk_id"] == chunk
    assert sweep()["pending_before"] == 0
