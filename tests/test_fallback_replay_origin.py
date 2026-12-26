"""Fallback replay admits local notes and explicitly mapped tracked notes."""

import json
import os
import subprocess
import sys

import pytest

from brainlayer import drain
from brainlayer import fallback_replay as replay
from brainlayer.vector_store import VectorStore
from scripts import replay_brain_store_fallbacks as manual


def git(repo, *args):
    return subprocess.run(
        ["/usr/bin/git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", *args],
        cwd=repo,
        stdout=subprocess.PIPE,
        check=True,
        env={"PATH": "/usr/bin:/bin", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    )


def note(repo, name, project="local"):
    path = repo / "docs.local" / "decisions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nintended_brain_store: true\nproject: {project}\n---\nA distinct decision for {name}.\n")
    return path


@pytest.fixture
def checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q")
    tracked = note(source, "tracked.md", "sample")
    git(source, "add", "-f", str(tracked))
    git(source, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
    repo = tmp_path / "repos" / "useful-tool"
    git(tmp_path, "clone", "-q", str(source), str(repo))
    return repo


def run_manual(repo, monkeypatch, capsys, *args):
    db = repo.parent.parent / "copy.db"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--apply",
            "--json",
            "--db",
            str(db),
            "--gits-root",
            str(repo.parent),
            "--scopes",
            str(db.parent / "scopes.yaml"),
            *args,
        ],
    )
    assert manual.main() == 0
    return json.loads(capsys.readouterr().out)


def test_only_local_note_is_stored_without_an_exact_scope(checkout, tmp_path, monkeypatch, capsys):
    tracked = checkout / "docs.local/decisions/tracked.md"
    before = tracked.read_bytes()
    note(checkout, "owner.md")
    (tmp_path / "scopes.yaml").write_text(f"scopes:\n  {checkout.parent}: parent\n  {tracked.parent}: child\n")
    receipt = run_manual(checkout, monkeypatch, capsys, "--direct-db-write")
    with VectorStore(tmp_path / "copy.db") as store:
        rows = list(store.conn.cursor().execute("SELECT project FROM chunks ORDER BY project"))
    assert rows == [("local",)]
    assert receipt["held_count"] == 1
    assert str(tracked) in receipt["held"]
    assert "scopes.yaml" in receipt["held_action"]
    assert tracked.read_bytes() == before


def test_drain_names_all_held_notes_and_queues_ignored_local_note(checkout, tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    log = tmp_path / "drain.log"
    monkeypatch.setenv("BRAINLAYER_FALLBACK_GITS_ROOT", str(checkout.parent))
    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START", "1")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    tracked = [checkout / "docs.local/decisions/tracked.md"]
    tracked.extend(note(checkout, f"decision-{i}.md") for i in range(58))
    git(checkout, "add", "-f", "docs.local")
    (checkout / ".gitignore").write_text("docs.local/\n")
    owner = note(checkout, "ignored local.md")
    summary = drain.replay_fallbacks_on_start(log_path=log)
    assert summary["held_count"] == 59
    assert set(summary["held"]) == {str(path) for path in tracked}
    assert summary["queued"] == summary["attempted"] == 1
    assert summary["remaining"] == 0
    logged = log.read_text()
    assert "scopes.yaml" in logged and all(str(path) in logged for path in tracked)
    (event,) = [json.loads(p.read_text()) for p in queue.glob("*.jsonl")]
    assert event["project"] == "local"
    assert owner.name in event["content"]
    assert not list(owner.parent.glob(".decision-*.lock"))


def test_scope_applies_to_tracked_files_only_and_two_git_calls_cover_legacy(checkout, tmp_path, monkeypatch, capsys):
    legacy = checkout / "docs.local/brain-store-fallback/old/legacy.md"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("An old note.\n")
    git(checkout, "add", "-f", str(legacy))
    before = legacy.read_bytes()
    receipt = run_manual(checkout, monkeypatch, capsys, "--legacy")
    assert receipt["held_count"] == 2
    assert not receipt["replayed"] and not receipt["legacy_replayed"]
    assert legacy.read_bytes() == before
    entry = replay.legacy_entry_from_path(legacy, scope_map={})
    assert replay.queue_legacy_entry(entry, enqueue_func=pytest.fail, replayed_by="test").outcome == "held"
    assert replay.replay_entry(entry, store_func=pytest.fail, replayed_by="test").outcome == "held"
    (tmp_path / "scopes.yaml").write_text(f"scopes:\n  {checkout}: mapped\n")
    note(checkout, "local.md")
    calls = []
    original = subprocess.check_output

    def count(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", count)
    receipt = run_manual(checkout, monkeypatch, capsys, "--legacy")
    assert len(calls) == 2
    assert receipt["held_count"] == 0
    assert receipt["outcome_counts"] == {"deferred": 3}
    events = [json.loads(p.read_text()) for p in (tmp_path / "queue").glob("*.jsonl")]
    assert sorted(e["project"] for e in events) == ["local", "mapped", "mapped"]
    assert "project: mapped" in (checkout / "docs.local/decisions/tracked.md").read_text()


def test_no_git_does_not_inherit_an_enclosing_checkout(tmp_path):
    git(tmp_path, "init", "-q")
    path = note(tmp_path / "repo", "pending.md")
    inventory = replay.inventory_fallbacks(tmp_path, scope_map={str(tmp_path / "repo"): "named"})
    assert not inventory.pending and str(path) in inventory.held


@pytest.mark.parametrize("kind", ["nested", "submodule"])
def test_nested_checkouts_are_held_even_when_outer_repo_is_named(tmp_path, kind):
    repo = tmp_path / "gits" / "repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    nested = repo / "docs.local/decisions"
    nested.mkdir(parents=True)
    git(nested, "init", "-q")
    path = note(repo, "nested.md")
    if kind == "submodule":
        git(nested, "add", "-f", path.name)
        git(nested, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "note")
        git(repo, "add", "-f", "docs.local/decisions")
        git(repo, "config", "-f", ".gitmodules", "submodule.notes.path", "docs.local/decisions")
        git(repo, "submodule", "absorbgitdirs")
        assert (nested / ".git").is_file()
    inventory = replay.inventory_fallbacks(repo.parent, scope_map={str(repo): "named"})
    assert not inventory.pending and str(path) in inventory.held


@pytest.mark.parametrize("component", ["docs.local", "docs.local/decisions", "docs.local/decisions/tracked.md"])
def test_symlinks_are_held_without_following_them(checkout, tmp_path, component):
    path = checkout / component
    target = tmp_path / "elsewhere"
    path.rename(target)
    path.symlink_to(target)
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert not inventory.pending and str(path) in inventory.held


@pytest.mark.parametrize(
    "failure", [FileNotFoundError(), subprocess.CalledProcessError(1, "git"), subprocess.TimeoutExpired("git", 2)]
)
def test_git_failure_holds_the_whole_repo(checkout, monkeypatch, failure):
    note(checkout, "local.md")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(subprocess, "check_output", fail)
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert not inventory.pending and len(inventory.held) == 2


def test_git_is_pinned_and_repo_programs_disabled(checkout, tmp_path, monkeypatch):
    signal = tmp_path / "invoked"
    program = tmp_path / "monitor"
    program.write_text(f"#!/bin/sh\ntouch '{signal}'\n")
    program.chmod(0o700)
    git(checkout, "config", "core.fsmonitor", str(program))
    git(checkout, "config", "core.pager", str(program))
    original = subprocess.check_output
    calls = []

    def inspect(args, **kwargs):
        calls.append(args)
        assert args[0] == "/usr/bin/git"
        assert {"--no-pager", "core.hooksPath=/dev/null", "core.fsmonitor=false"} <= set(args)
        assert 0 < kwargs["timeout"] <= 5
        assert "GIT_INDEX_FILE" not in kwargs["env"]
        return original(args, **kwargs)

    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "other"))
    monkeypatch.setattr(subprocess, "check_output", inspect)
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert len(calls) == 2 and not signal.exists()
    assert [entry.project for entry in inventory.pending] == ["named"]


def test_status_names_held_note_and_explains_the_scope(checkout, tmp_path):
    from typer.testing import CliRunner

    from brainlayer.cli import app

    args = [
        "status",
        "--db",
        str(tmp_path / "copy.db"),
        "--queue-dir",
        str(tmp_path / "queue"),
        "--fallback-gits-root",
        str(checkout.parent),
        "--fallback-scopes",
        str(tmp_path / "scopes.yaml"),
    ]
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue/example.jsonl.held").write_text("{}\n")
    result = CliRunner().invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["held_queue_files"] == 1 and payload["queue_depth"] == 0
    debt = payload["fallback_replay"]
    assert not payload["operational_green"] and not debt["green"]
    assert debt["held_count"] == 1 and debt["pending_count"] == 0
    assert str(checkout / "docs.local/decisions/tracked.md") in debt["held"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0
    assert "Held queue files: 1" in result.output
    assert "1 held" in result.output and "tracked.md" in result.output and "scopes.yaml" in result.output


def test_missing_index_is_not_a_local_note(checkout):
    (checkout / ".git/index").rename(checkout / ".git/index.saved")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert not inventory.pending
    assert str(checkout / "docs.local/decisions/tracked.md") in inventory.held


def test_named_repo_reaches_drain_and_is_marked_once(checkout, tmp_path, monkeypatch):
    from pathlib import Path

    queue = tmp_path / "queue"
    log = tmp_path / "drain.log"
    db = tmp_path / "copy.db"
    monkeypatch.setenv("BRAINLAYER_FALLBACK_GITS_ROOT", str(checkout.parent))
    monkeypatch.setenv("BRAINLAYER_FALLBACK_REPLAY_ON_START", "1")
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    scopes = Path.home() / ".config/brainlayer/scopes.yaml"
    scopes.parent.mkdir(parents=True, exist_ok=True)
    scopes.write_text(f"scopes:\n  {checkout}: mapped\n")
    note(checkout, "owner.md")
    calls = []
    original = subprocess.check_output

    def count(*args, **kwargs):
        if "ls-files" in args[0]:
            calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", count)
    assert drain.replay_fallbacks_on_start(log_path=log)["queued"] == 2
    assert len(calls) == 2
    calls.clear()
    assert drain.drain_once(db_path=db, queue_dir=queue, log_path=log, pause_sentinel_path=tmp_path / "pause") == 2
    assert len(calls) == 2
    with VectorStore(db) as store:
        assert list(store.conn.cursor().execute("SELECT project FROM chunks ORDER BY project")) == [
            ("local",),
            ("mapped",),
        ]
    assert drain.replay_fallbacks_on_start(log_path=log)["pending_before"] == 0


def test_folder_spelling(checkout):
    docs = checkout / "docs.local"
    docs.rename(checkout / "docſ.local")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert not inventory.pending
    assert inventory.held
    assert "rename the folder" in inventory.held_summary()["held_action"]


def test_index_and_head_in_both_listings(checkout, monkeypatch):
    path = checkout / "docs.local/decisions/tracked.md"
    git(checkout, "rm", "--cached", str(path))
    calls = []
    original = subprocess.check_output

    def count(command, **kwargs):
        calls.append(command)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", count)
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert len(calls) == 2 and all("--with-tree=HEAD" in args for args in calls)
    assert "--" not in calls[1]
    assert not inventory.pending and str(path) in inventory.held


def test_unknown_listing_holds_repository(checkout, monkeypatch):
    path = note(checkout, "local.md")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"? docs.local/decisions/local.md\0X unknown\0")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert not inventory.pending and str(path) in inventory.held


def test_empty_links_are_quiet(tmp_path):
    root = tmp_path / "repos"
    (root / "repo").mkdir(parents=True)
    target = tmp_path / "empty"
    target.mkdir()
    (root / "alias").symlink_to(target)
    (root / "repo/docs.local").symlink_to(target)
    assert replay.inventory_fallbacks(root, scope_map={}).summary()["green"]


@pytest.mark.parametrize("mapped", [False, True])
def test_stored_mark_uses_project_in_note(checkout, mapped):
    path = checkout / "docs.local/decisions/tracked.md"
    entry = replay.parse_fallback_file(path, scope_map={})
    path.write_text(path.read_text().replace("project:", f"chunk_id: {replay._fallback_chunk_id(entry)}\nproject:"))
    scopes = {str(checkout): "named"} if mapped else {}
    assert replay.inventory_fallbacks(checkout.parent, scope_map=scopes).summary()["green"]
    path.write_text(path.read_text() + "New text.\n")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map=scopes)
    assert bool(inventory.pending) == mapped
    assert bool(inventory.held) != mapped


def test_index_lock_holds_local_notes(checkout):
    path = note(checkout, "local.md")
    (checkout / ".git/index.lock").touch()
    assert str(path) in replay.inventory_fallbacks(checkout.parent, scope_map={}).held


def test_mark_requires_verified_origin(checkout):
    path = checkout / "docs.local/decisions/tracked.md"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unnamed"):
        replay.mark_fallback_stored(path, chunk_id="stored", scope_map={})
    assert path.read_bytes() == before


@pytest.mark.parametrize("burn", [False, True])
def test_drain_counts_and_keeps_held_line(checkout, tmp_path, monkeypatch, burn):
    from brainlayer.queue_io import enqueue_store

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    log = tmp_path / "drain.log"
    path = checkout / "docs.local/decisions/tracked.md"
    queued = enqueue_store(
        content="A queued decision",
        memory_type="note",
        project="sample",
        queue_dir=queue,
        fallback_source_path=str(path),
    )
    before = queued.read_bytes()
    args = dict(db_path=tmp_path / "copy.db", queue_dir=queue, log_path=log, pause_sentinel_path=tmp_path / "pause")
    if burn:
        result = drain.burn_drain_once(**args)
        assert result.applied_events == 0 and result.held_fallback_events == 1
    else:
        assert drain.drain_once(**args) == 0
    assert not queued.exists()
    assert json.loads(queued.with_suffix(".jsonl.held").read_text()) == json.loads(before)
    assert "held_fallback_events=1" in log.read_text()


def test_sweep_budget(checkout, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(replay, "monotonic", lambda: clock[0])
    calls = []

    def listing(*args, **kwargs):
        calls.append(kwargs["timeout"])
        clock[0] += 20
        return b"H docs.local/decisions/tracked.md\0"

    monkeypatch.setattr(subprocess, "check_output", listing)
    other = checkout.parent / "z-other"
    other.mkdir()
    git(other, "init", "-q")
    note(other, "other.md")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert calls == [2]
    assert len(inventory.held) == 2
    assert all("20 s" in reason for reason in inventory.held.values())


def test_normalized_note_names(checkout, monkeypatch):
    path = note(checkout, "cafe\u0301.md")
    listing = "? docs.local/decisions/café.md\0H docs.local/decisions/tracked.md\0"
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: listing.encode())
    assert [entry.path for entry in replay.inventory_fallbacks(checkout.parent, scope_map={}).pending] == [path]
    listing += "H docs.local/decisions/CAFÉ.md\0"
    assert str(path) in replay.inventory_fallbacks(checkout.parent, scope_map={}).held


@pytest.mark.parametrize("burn", [False, True])
def test_mixed_queue_keeps_only_held_line(checkout, tmp_path, monkeypatch, burn):
    from brainlayer.queue_io import enqueue_store

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    path = checkout / "docs.local/decisions/tracked.md"
    queued = enqueue_store(
        content="A queued decision",
        memory_type="note",
        project="sample",
        queue_dir=queue,
        fallback_source_path=str(path),
    )
    held = json.loads(queued.read_text())
    ready = {**held, "chunk_id": "manual-ready", "metadata": {}, "content": "A separate local note."}
    queued.write_text(json.dumps(held) + "\n" + json.dumps(ready) + "\n")
    args = dict(
        db_path=tmp_path / "copy.db",
        queue_dir=queue,
        log_path=tmp_path / "drain.log",
        pause_sentinel_path=tmp_path / "pause",
    )
    if burn:
        result = drain.burn_drain_once(**args)
        assert result.applied_events == result.held_fallback_events == 1
    else:
        assert drain.drain_once(**args) == 1
    assert not queued.exists()
    assert json.loads(queued.with_suffix(".jsonl.held").read_text()) == held
    with VectorStore(args["db_path"]) as store:
        assert list(store.conn.cursor().execute("SELECT id FROM chunks")) == [("manual-ready",)]


def test_repository_names(checkout):
    path = note(checkout, "sample.md")
    blob = git(checkout, "rev-parse", "HEAD:docs.local/decisions/tracked.md").stdout.decode().strip()
    git(checkout, "config", "core.ignorecase", "false")
    git(checkout, "update-index", "--add", "--cacheinfo", f"100644,{blob},docs.local/Decisions/SAMPLE.md")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert str(path) in inventory.held and not inventory.pending


def test_repository_names_unavailable(checkout, monkeypatch):
    path = note(checkout, "sample.md")
    original = subprocess.check_output

    def listing(args, **kwargs):
        if "--others" in args:
            return original(args, **kwargs)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", listing)
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    assert str(path) in inventory.held and not inventory.pending


def test_other_paths_still_replay(checkout, monkeypatch):
    path = note(checkout, "sample.md")
    listing = b"? docs.local/decisions/sample.md\0? docs.local/decisions/sub/\0S docs.local/decisions/tracked.md\0"
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **kw: listing if "--others" in args else b"docs.local/decisions/tracked.md\0",
    )
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert [entry.path for entry in inventory.pending] == [path]
    assert str(checkout / "docs.local/decisions/tracked.md") in inventory.held


def test_quiet_folders_and_alias(checkout):
    (checkout.parent / "alias").symlink_to(checkout)
    for directory in ("Docs.Local/decisions", "docs.local/Decisions"):
        folder = checkout.parent / ("another-" + directory.split("/")[0]) / directory
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "readme.md").write_text("An ordinary document.")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={str(checkout): "named"})
    assert not inventory.held and len(inventory.pending) == 1


@pytest.mark.parametrize("burn", [False, True])
def test_first_cycle_after_holds(tmp_path, monkeypatch, burn):
    from brainlayer.queue_io import enqueue_store

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    queue = tmp_path / "queue"
    queue.mkdir()
    for i in range(50):
        event = {"fallback_source_path": str(tmp_path / f"missing-{i}.md"), "content": "Saved note"}
        (queue / f"fallback-replay-{i}.jsonl").write_text(json.dumps(event) + "\n")
    enqueue_store(
        content="An independent decision.", memory_type="note", source="mcp", queue_dir=queue, chunk_id="manual-ready"
    )
    db = tmp_path / "copy.db"
    log = tmp_path / "drain.log"
    run = drain.burn_drain_once if burn else drain.drain_once
    run(db_path=db, queue_dir=queue, batch_size=50, log_path=log, pause_sentinel_path=tmp_path / "pause")
    assert len(list(queue.glob("*.jsonl.held"))) == 50 and not list(queue.glob("*.jsonl"))
    assert log.read_text().count("held_fallback_events=") == 50
    with VectorStore(db) as store:
        assert list(store.conn.cursor().execute("SELECT id FROM chunks")) == [("manual-ready",)]


def test_checked_note_survives_removal(checkout, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    path = note(checkout, "sample.md")
    run_manual(checkout, monkeypatch, capsys)
    path.unlink()
    db = tmp_path / "copy.db"
    assert (
        drain.drain_once(
            db_path=db, queue_dir=tmp_path / "queue", log_path=tmp_path / "log", pause_sentinel_path=tmp_path / "pause"
        )
        == 1
    )
    with VectorStore(db) as store:
        assert list(store.conn.cursor().execute("SELECT project FROM chunks")) == [("local",)]


def test_held_publication_retry(tmp_path, monkeypatch):
    from brainlayer import queue_io

    path = tmp_path / "mixed.jsonl"
    held = {"fallback_source_path": str(tmp_path / "missing.md")}
    ready = {"content": "A separate note"}
    path.write_text("".join(json.dumps(event) + "\n" for event in [held, ready, held]))
    replace = queue_io.durable_replace_queue_file

    def interrupt(target, text):
        if target == path:
            raise OSError("interrupted")
        replace(target, text)

    def partition():
        return drain._partition_fallbacks(path, drain._read_events(path), tmp_path / "log", replay.DrainGitCache())

    with monkeypatch.context() as patch:
        patch.setattr(queue_io, "durable_replace_queue_file", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            partition()
    saved = path.with_suffix(".jsonl.held")
    assert drain._read_events(saved) == [held, held]
    assert drain._read_events(path) == [held, ready, held]
    partition()
    assert drain._read_events(saved) == [held, held] and drain._read_events(path) == [ready]


def test_queue_budget_after_listing(checkout, monkeypatch):
    note(checkout, "sample.md")
    inventory = replay.inventory_fallbacks(checkout.parent, scope_map={})
    clock = [0]
    monkeypatch.setattr(replay, "monotonic", lambda: clock[0])

    def list_notes(*args, **kwargs):
        clock[0] += 20
        return inventory

    monkeypatch.setattr(replay, "inventory_fallbacks", list_notes)
    result = replay.enqueue_pending_fallbacks(
        gits_root=checkout.parent, scope_map={}, enqueue_func=lambda **kw: None, replayed_by="test", limit=50
    )
    assert result["queued"] == 1


def test_rotating_start(tmp_path, monkeypatch):
    tick = [0]
    monkeypatch.setattr(replay, "time", lambda: tick[0])
    assert not replay.inventory_fallbacks(tmp_path, scope_map={}).held
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    visited = []
    monkeypatch.setattr(replay, "_note_paths", lambda repo, *_: visited.append(repo.name) or [])
    for start in (0, 1):
        tick[0] = start
        replay.inventory_fallbacks(tmp_path, scope_map={})
    assert visited == ["a", "b", "b", "a"]


def test_shared_git_budget(checkout, monkeypatch):
    clock = [0]
    monkeypatch.setattr(replay, "monotonic", lambda: clock[0])
    original = subprocess.check_output
    calls = []

    def listing(args, **kwargs):
        calls.append(kwargs["timeout"])
        clock[0] += 2
        return original(args, **kwargs)

    other = checkout.parent / "other"
    git(checkout, "clone", "-q", str(checkout), str(other))
    monkeypatch.setattr(subprocess, "check_output", listing)
    cache = replay.DrainGitCache()
    for repo in (checkout, other):
        replay.parse_fallback_file(repo / "docs.local/decisions/tracked.md", git_cache=cache, scope_map={})
    assert calls == [2]


def test_manual_queue_budget(checkout, tmp_path, monkeypatch):
    import argparse

    note(checkout, "first.md")
    note(checkout, "second.md")
    entries = replay.inventory_fallbacks(checkout.parent, scope_map={}).pending
    args = argparse.Namespace(db=tmp_path / "copy.db", queue_dir=tmp_path / "queue")
    clock = [20]
    monkeypatch.setattr(manual, "monotonic", lambda: clock[0])
    original = manual.enqueue_store

    def enqueue(**kwargs):
        clock[0] += 20
        return original(**kwargs)

    monkeypatch.setattr(manual, "enqueue_store", enqueue)
    results, _ = manual._replay_via_queue(args, entries, [])
    assert [item.outcome for item in results] == ["deferred", "held"]
    assert len(list(args.queue_dir.glob("*.jsonl"))) == 1
