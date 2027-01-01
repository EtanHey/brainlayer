"""Exercise first writers and daemon startup in conftest's isolated home."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from brainlayer import drain, paths, queue_io, spotlight


@pytest.fixture
def roots(monkeypatch):
    monkeypatch.delenv("BRAINLAYER_DB")
    monkeypatch.delenv("BRAINLAYER_QUEUE_DIR")
    previous = os.umask(0o022)
    try:
        yield paths.get_canonical_db_path().parent, Path.home() / ".brainlayer"
    finally:
        os.umask(previous)


def mode(path):
    return oct(stat.S_IMODE(path.stat().st_mode))


def start():
    drain.run_daemon(
        0.5,
        1,
        max_cycles=1,
        health_path=Path.home() / "fixture-health.json",
        drain_once_fn=lambda batch_size: 0,
        replay_fallbacks_fn=lambda: None,
        sleep_fn=lambda _: None,
    )


def test_first_store_and_queue(roots):
    data, runtime = roots
    assert paths.get_db_path().parent == data
    queue_io.enqueue_jsonl({"text": "example"}, source="fixture")
    assert (mode(data), mode(runtime)) == ("0o700", "0o700")


def test_install_layout(roots):
    spotlight.ensure_spotlight_excluded_layout()
    assert [mode(path) for path in roots] == ["0o700", "0o700"]


@pytest.mark.parametrize(
    ("hook", "output"), [("prompt-capture", "pending/example.txt"), ("stop-index", "queue/stop-hook-*.jsonl")]
)
def test_first_hook(roots, hook, output, monkeypatch):
    data, runtime = roots
    monkeypatch.setenv("BRAINLAYER_DB", str(data / "missing" / "fixture.db"))
    monkeypatch.delenv("BRAINLAYER_HOOKS_DISABLED", raising=False)
    monkeypatch.delenv("CLAUDE_NON_INTERACTIVE", raising=False)
    script = Path(__file__).parents[1] / "hooks" / f"brainbar-{hook}.py"
    payload = {
        "session_id": "example",
        "prompt": "example question",
        "last_assistant_message": "An invented answer long enough to queue.",
    }
    subprocess.run([sys.executable, str(script)], input=json.dumps(payload), text=True, check=True, timeout=10)
    assert [path.is_file() for path in runtime.glob(output)] == [True]
    assert mode(runtime) == "0o700"


def test_start_only_removes_permissions_once(roots):
    data, runtime = roots
    data.mkdir(parents=True)
    child, note = data / "logs", data / "note.txt"
    child.mkdir()
    note.write_text("example")
    rights = mode(child), mode(note)
    runtime.mkdir(mode=0o500)
    runtime.chmod(0o555)
    try:
        drain.run_daemon(0.5, 1, max_cycles=0)
        assert (mode(data), mode(runtime)) == ("0o755", "0o555")
        start()
        assert (mode(data), mode(runtime)) == ("0o700", "0o500")
        changed = [path.stat().st_ctime_ns for path in roots]
        start()
        assert [path.stat().st_ctime_ns for path in roots] == changed
        assert (mode(child), mode(note)) == rights == ("0o755", "0o644")
    finally:
        runtime.chmod(0o700)


@pytest.mark.parametrize("rights", [0o755, 0o070])
def test_custom_paths_and_symlinks_untouched(roots, tmp_path, monkeypatch, rights):
    data, runtime = roots
    shared = tmp_path / "shared-brainlayer"
    shared.mkdir()
    data.parent.mkdir(parents=True)
    data.symlink_to(shared, target_is_directory=True)
    runtime.symlink_to(shared, target_is_directory=True)
    monkeypatch.setenv("BRAINLAYER_DB", str(shared / "brainlayer.db"))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(shared / "queue"))
    shared.chmod(rights)
    try:
        assert paths.get_db_path().parent == shared
        start()
        assert data.is_symlink() and runtime.is_symlink()
        assert mode(shared) == oct(rights)
    finally:
        shared.chmod(0o700)


def test_parent_link_does_not_change_another_store(roots, tmp_path):
    data, runtime = roots
    other = tmp_path / "share/brainlayer"
    other.mkdir(parents=True)
    (Path.home() / ".local").symlink_to(tmp_path, target_is_directory=True)
    runtime.mkdir()
    start()
    assert mode(data) == "0o755"
    assert mode(runtime) == "0o700"


def test_foreign_owner_is_skipped(roots, monkeypatch):
    for root in roots:
        root.mkdir(parents=True)
    monkeypatch.setattr(os, "geteuid", lambda: roots[0].stat().st_uid + 1)
    start()
    assert [mode(path) for path in roots] == ["0o755", "0o755"]


def test_failed_tightening_logs_once_and_continues(roots, monkeypatch, caplog):
    data, runtime = roots
    data.mkdir(parents=True)
    runtime.mkdir()
    real_chmod = os.fchmod

    def fail_data(fd, rights):
        if os.path.samestat(os.fstat(fd), data.stat()):
            raise PermissionError("fixture refusal")
        real_chmod(fd, rights)

    monkeypatch.setattr(os, "fchmod", fail_data)
    start()
    assert (mode(data), mode(runtime)) == ("0o755", "0o700")
    assert caplog.text.count("fixture refusal") == 1


REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("first", ["prompt", "offsets", "telemetry", "storage"])
def test_first_writer(roots, first, monkeypatch):
    import runpy

    from brainlayer import storage, watcher, writer_telemetry

    data, _ = roots
    assert not data.exists()
    if first == "prompt":
        hook = runpy.run_path(str(REPO / "hooks/brainlayer-prompt-search.py"))
        monkeypatch.delenv("BRAINLAYER_PROMPT_CLASSIFICATION_LOG", raising=False)
        output = data / "prompt_classification_events.jsonl"
        hook["record_prompt_classification"]("example", "example question", "test")
    elif first == "offsets":
        output = data / "offsets.json"
        offsets = watcher.OffsetRegistry(output)
        offsets.set("example", 5, 42)
        assert offsets.flush()
    elif first == "telemetry":
        output = data / "logs/writer-telemetry.jsonl"
        monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY_PATH", str(output))
        monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1")
        assert writer_telemetry.append_event({"event": "fixture"})
    else:
        output = storage.BrainStorage(base_dir=data / "storage").base_dir
    assert output.exists()
    assert mode(data) == "0o700"


def test_nested_runtime_directory(roots, tmp_path):
    for root in roots:
        target = root / "a/b"
        paths.mkdir_runtime_directory(target)
        assert (mode(root), mode(target.parent), mode(target)) == ("0o700", "0o755", "0o755")
    outside = tmp_path / "brainlayer/a/b"
    paths.mkdir_runtime_directory(outside)
    assert mode(outside.parent.parent) == "0o755"


def test_linked_home(roots, tmp_path, monkeypatch):
    for root in roots:
        root.mkdir(parents=True)
    alias = tmp_path / "home"
    alias.symlink_to(Path.home(), target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias))
    start()
    assert [mode(root) for root in roots] == ["0o700", "0o700"]


def test_only_first_cycle_tightens(roots):
    data, _ = roots
    data.mkdir(parents=True)
    seen = []

    def cycle(batch_size):
        seen.append(mode(data))
        data.chmod(0o755)
        return 0

    drain.run_daemon(
        0.5,
        1,
        max_cycles=3,
        health_path=Path.home() / "cycle-health.json",
        drain_once_fn=cycle,
        replay_fallbacks_fn=lambda: None,
        sleep_fn=lambda _: None,
    )
    assert seen == ["0o700", "0o755", "0o755"]


def test_private_leaf_keeps_stricter_mode(roots):
    data, _ = roots
    target = data / "supervisor"
    paths.mkdir_runtime_directory(target, mode=0o700)
    assert (mode(data), mode(target)) == ("0o700", "0o700")


def test_first_writer_calls_stay_guarded():
    """Guard individual call sites even when another writer normally runs first."""
    writers = {
        "backup_daily": ["path.parent", "output_dir", "resolved_attempt_dir", "staging_dir"],
        "cli/__init__": ["path.parent"],
        "drain": ["path.parent", "queue_dir", "queue_dir", "path.parent"],
        "drive_archive": ["directory, mode=0o700"],
        "git_learning": ["target.parent"],
        "health_check": ["resolved.parent", "lock_path.parent"],
        "ingest/t3": ["self.health_path.parent"],
        "jsonl_backup": ["path.parent", "path.parent", "staging_dir", "staging_dir", "staging_dir"],
        "maintenance": ["path.parent", "quarantine_dir", "lock_path.parent", "config.backup_staging_dir"],
        "mcp/store_handler": ["path.parent"],
        "migration_custody": ["control, mode=0o700"],
        "paths": ["db_path.parent"],
        "pipeline/style_index": ["db_path"],
        "queue_io": ["directory, parents=False"],
        "session_coverage": ["path.parent", "path.parent"],
        "setup": ["backup_dir"],
        "spotlight": ["resolved"],
        "storage": ["self.base_dir"],
        "supervisor_guard": ["self.directory, mode=0o700"],
        "vector_store": ["self.db_path.parent"],
        "watcher": ["self.path.parent", "quarantine_dir", "self.health_path.parent"],
        "writer_telemetry": ["path.parent", "path.parent"],
    }
    from collections import Counter

    for module, calls in writers.items():
        source = (REPO / "src/brainlayer" / f"{module}.py").read_text()
        for args, count in Counter(calls).items():
            assert source.count(f"mkdir_runtime_directory({args})") >= count, (module, args)
    assert (
        "_blocking(mkdir_runtime_directory, directory, mode=0o700)"
        in (REPO / "src/brainlayer/maintenance_calendar.py").read_text()
    )
    assert "paths.mkdir_runtime_directory(parent)" in (REPO / "hooks/brainlayer-prompt-search.py").read_text()
    assert (
        "BrainBarPrivateFolders.createDirectory("
        in (REPO / "brain-bar/Sources/BrainBar/BrainBarStatusVerdict.swift").read_text()
    )
    scripts = REPO / "scripts/launchd"
    install = (scripts / "install.sh").read_text()
    assert install.index('mkdir -p -m 700 "$HOME/.local/share/brainlayer" "$HOME/.brainlayer"') < install.index(
        'mkdir -p "$LAUNCH_DIR"'
    )


def test_installed_helpers_keep_their_bytes():
    """When changing a script, update its pin and add its new SHA-256 to RELEASED_HELPERS.

    Keep prior release hashes. For WRAPPER add the new digest under both display names.
    """
    import hashlib

    from brainlayer.launchd_install import WRAPPER
    from brainlayer.script_copy_refresh import FLEET_WATCHDOG_SHA256, RELEASED_HELPERS

    pins = {
        "brainlayer-env-run.sh": "3eb36537c0631d6555607c8ff8eaef97b413e6a2a8e5a3252fc3c095823c0086",
        "backup-daily.sh": "d7a17df9d41a71ee47ea0f7e385de46e710bfbc0e6b5c3889795e22e59be642e",
        "jsonl-backup.sh": "6215e6ee60e1a794d001ad3a46fcca2177aa46c5a07e3232e3884539f08948f1",
    }
    scripts = REPO / "scripts/launchd"
    assert FLEET_WATCHDOG_SHA256 == "0858779c9496b875a5c94849601095dc7402f0297e4fe82c2041ff516c7603c6"
    assert hashlib.sha256((scripts / "fleet-watchdog.sh").read_bytes()).hexdigest() == FLEET_WATCHDOG_SHA256
    current = {name: hashlib.sha256((scripts / name).read_bytes()).hexdigest() for name in pins}
    assert current == pins, "Update the script pin and add the new digest to RELEASED_HELPERS"
    for name in ("BrainLayer Daemon", "BrainLayer Maintenance"):
        current[name] = hashlib.sha256(WRAPPER).hexdigest()
    for name, digest in current.items():
        assert digest in RELEASED_HELPERS[name], f"Add {digest} to RELEASED_HELPERS for {name}"
