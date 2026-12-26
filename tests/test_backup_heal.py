"""Force the lost-response and heal interleavings without launchd or a live database."""

import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from brainlayer import backup_daily as backup
from brainlayer import health_check as health
from brainlayer import supervisor_guard

TARGET = ".2026-12-26.db.attempt-1-" + "a" * 32


def partial(root, *, owner=None, target=TARGET):
    folder = root / f".brainbar-vacuum-{str(uuid.uuid4()).upper()}"
    folder.mkdir(mode=0o700)
    if owner:
        pid, start = owner
        (folder / "owner.json").write_text(json.dumps({"pid": pid, "start": start, "target": target}))
    (folder / "raw.db").write_bytes(bytes(4096))
    (folder / "raw.db-journal").touch()
    return folder


@pytest.fixture
def fake_copy(tmp_path, monkeypatch):
    source = tmp_path / "db"
    source.touch()
    staging = tmp_path / "backups"
    staging.mkdir()
    monkeypatch.setattr(backup.backup_clone, "supported", lambda *_: False)
    monkeypatch.setattr(backup, "_probe_raw_reclamation", lambda *_: (False, "test"))
    monkeypatch.setattr(backup, "_database_logical_size_bytes", lambda _: 37_000_000_000)
    monkeypatch.setattr(backup, "_estimated_gzip_bytes", lambda *_: 15_000_000_000)
    monkeypatch.setattr(backup, "_sleep", lambda _: None)
    monkeypatch.setenv("BRAINLAYER_BACKUP_COMPRESSOR", "gzip")
    monkeypatch.setenv(backup.BACKUP_CLIENT_TIMEOUT_ENV, "3900")
    monkeypatch.setenv("BRAINBAR_SOCKET_PATH", str(tmp_path / "socket"))
    monkeypatch.setattr(backup, "_brainbar_writer_started_at", lambda *_: time.time() + 1)

    def space(*_, **kwargs):
        free = 67_500_000_000
        return backup.disk_space.DiskSpace(free, free, 0, "test", "")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", space)

    @backup._serialized_backup_run
    def run(staging_dir):
        return backup.create_sqlite_backup_artifact(source, staging_dir, date_stamp="2026-12-26")

    return staging, lambda: run(staging_dir=staging)


def test_hour_of_canary_failures_during_copy(fake_copy, monkeypatch):
    staging, run = fake_copy
    commands = []
    events = []
    monkeypatch.setattr(health, "_emit_heal_event", events.append)
    monkeypatch.setattr(health, "_log_health_event", lambda *a, **kw: None)
    config = health.HealthCheckConfig(
        db_path=staging / "db",
        socket_path=staging / "socket",
        backup_staging_dir=staging,
        heal=True,
        heal_min_consecutive_failures=2,
    )
    code = "brain_search_canary_failed"
    label = config.brainbar_daemon_label
    key = health._heal_key(label, code)
    ping = active = True

    def rpc(path, request, timeout_seconds):
        assert path == config.socket_path
        if request["method"] == "ping":
            return {"id": 2, "result": {}} if ping else {}
        assert request["method"] == "initialize"
        return {"id": request["id"], "result": {"serverInfo": {"backupSnapshotInProgress": active}}}

    monkeypatch.setattr(health, "_brainbar_request", rpc)

    def runner(args):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "1", "")

    def tick(previous):
        result = health.HealthCheckResult("2026-12-26T15:00:00Z", False, [health.HealthIssue(code, "critical", "red")])
        counts, tripped = health._apply_heals_with_custody(
            result=result,
            issue_labels={code: (label, staging)},
            previous_failures=previous,
            previous_tripped=set(),
            config=config,
            command_runner=runner,
        )
        assert result.issues and not result.ok and not tripped
        return counts, result.actions

    def send(path, request, timeout_seconds):
        nonlocal active, ping
        assert request["method"] == "tools/call"
        partial(
            staging,
            owner=(os.getpid(), supervisor_guard.start_time(os.getpid())),
            target=Path(request["params"]["arguments"]["target_path"]).name,
        )
        now = time.monotonic()
        monkeypatch.setattr(getattr(backup, "backup_vacuum", backup), "_clock", lambda: now, raising=False)
        counts, _ = tick({})
        for _ in range(12):
            now += 300
            counts, actions = tick(counts)
            assert actions == [f"heal_backoff:{label}:{code}:backup_in_progress"]
            assert counts == {key: 1}
        assert len(events) == 12 and all(event["ping_ok"] for event in events)
        assert not any("kickstart" in args for args in commands)
        ping = False
        assert f"kickstart:{label}" in tick(counts)[1]
        ping, active = True, False
        assert f"kickstart:{label}" in tick(counts)[1]
        active = True
        now += 301
        assert f"kickstart:{label}" in tick(counts)[1]
        raise backup.BackupTimeoutError("end of test")

    monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
    with pytest.raises(backup.BackupTimeoutError, match="end of test"):
        run()
    assert f"kickstart:{label}" in tick({key: 1})[1]  # lock files remain, client gone


@pytest.mark.parametrize("reused", [False, True])
def test_lost_copy_reclaimed_before_retry(fake_copy, monkeypatch, reused, capsys):
    staging, run = fake_copy
    attempts = []

    def send(path, request, timeout_seconds):
        target = Path(request["params"]["arguments"]["target_path"]).name
        if attempts:
            assert not attempts[0].exists()
            raise backup.BackupTimeoutError("second request admitted")
        if reused:
            owner = (os.getpid(), "1:2" if sys.platform == "darwin" else "1")
            attempts.append(partial(staging, owner=owner, target=target))
        else:
            # The fake daemon exits with its file still open, before linking the attempt.
            folder = staging / f".brainbar-vacuum-{str(uuid.uuid4()).upper()}"
            writer = """
import json, os, sys
from pathlib import Path
from brainlayer.supervisor_guard import start_time
folder = Path(sys.argv[1])
folder.mkdir(mode=0o700)
pid = os.getpid()
owner = {"pid": pid, "start": start_time(pid), "target": sys.argv[2]}
(folder / "owner.json").write_text(json.dumps(owner))
raw = (folder / "raw.db").open("wb", buffering=0)
raw.write(bytes(4096))
os._exit(7)
"""
            child = subprocess.run([sys.executable, "-c", writer, str(folder), target], timeout=10)
            assert child.returncode == 7
            attempts.append(folder)
        raise ConnectionResetError("writer died")

    monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
    with pytest.raises(backup.BackupTimeoutError, match="second request admitted"):
        run()
    output = capsys.readouterr().out
    assert attempts[0].name in output and "bytes=4096" in output


def test_legacy_next_day_sweep_requires_lock_new_writer_and_closed_raw(fake_copy, monkeypatch):
    staging, _ = fake_copy
    folder = partial(staging)
    raw = folder / "raw.db"
    with (staging / ".backup.lock").open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        backup._sweep_clones_before_admission(staging)
        assert raw.exists()
    command = "import sys; f=open(sys.argv[1],'rb'); print('ready', flush=True); sys.stdin.read()"
    child = subprocess.Popen([sys.executable, "-c", command, str(raw)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline() == b"ready\n"
        backup._sweep_clones_before_admission(staging)
        assert raw.exists()
    finally:
        child.communicate(timeout=10)
    monkeypatch.setattr(backup, "_brainbar_writer_started_at", lambda *_: raw.stat().st_mtime)
    backup._sweep_clones_before_admission(staging)
    assert raw.exists()
    monkeypatch.setattr(backup, "_brainbar_writer_started_at", lambda *_: time.time() + 1)
    backup._sweep_clones_before_admission(staging)
    assert not folder.exists()


@pytest.mark.parametrize(
    "case",
    [
        "receipt",
        "archive",
        "symlink",
        "hardlink",
        "bad_name",
        "linked_dir",
        "world_writable",
        "malformed_owner",
        "published",
        "finished",
        "changed",
        "no_lsof",
    ],
)
def test_uncertain_copies_are_kept(fake_copy, monkeypatch, case, capsys):
    staging, _ = fake_copy
    folder = partial(staging)
    raw = folder / "raw.db"
    if case == "receipt":
        (folder / "receipt.json").touch()
    elif case == "archive":
        (folder / "2026-12-25.db.zst").touch()
    elif case == "symlink":
        raw.rename(staging / "peer")
        raw.symlink_to(staging / "peer")
    elif case == "hardlink":
        os.link(raw, staging / "peer")
    elif case == "bad_name":
        folder = folder.rename(staging / ".brainbar-vacuum-ours-maybe")
    elif case == "linked_dir":
        folder.symlink_to(folder.rename(staging / "elsewhere"), target_is_directory=True)
    elif case == "world_writable":
        folder.chmod(0o777)
    elif case == "malformed_owner":
        (folder / "owner.json").write_text('{"pid": false}')
    elif case == "published":
        (folder / "owner.json").write_text(
            json.dumps({"pid": os.getpid(), "start": "1:2" if sys.platform == "darwin" else "1", "target": TARGET})
        )
        (staging / (TARGET + ".complete")).touch()
    elif case == "finished":
        raw.write_bytes(b"SQLite format 3\0" + bytes(4080))
    elif case == "changed":

        def swap(*args):
            raw.rename(staging / "old")
            raw.write_bytes(bytes(4096))
            return True

        monkeypatch.setattr(backup.backup_vacuum, "_only_our_open_files", swap)
    elif case == "no_lsof":
        monkeypatch.setenv("PATH", str(staging))
    backup._sweep_clones_before_admission(staging)
    assert (folder / "raw.db").stat().st_size == 4096
    assert (folder / "raw.db-journal").exists()
    output = capsys.readouterr().out
    assert "retained" in output and folder.name in output and "bytes=" in output


def test_live_writer_without_an_open_handle_keeps_growth_and_names_copy(fake_copy, monkeypatch):
    staging, run = fake_copy
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    calls = []

    def send(path, request, timeout_seconds):
        target = Path(request["params"]["arguments"]["target_path"]).name
        calls.append(partial(staging, owner=(child.pid, supervisor_guard.start_time(child.pid)), target=target))
        raise ConnectionResetError("client disconnected")

    try:
        monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
        with pytest.raises(RuntimeError, match="1 unconfirmed attempts reserve 37000000000") as error:
            run()
        assert len(calls) == 1 and calls[0].exists()
        assert f"{calls[0].name}/raw.db bytes=4096" in str(error.value)
    finally:
        child.communicate(timeout=10)


def test_unrelated_dead_writer_cannot_release_lost_request(fake_copy, monkeypatch):
    staging, run = fake_copy
    copies = []

    def send(path, request, timeout_seconds):
        copies.append(partial(staging, owner=(os.getpid(), "1:2" if sys.platform == "darwin" else "1")))
        raise ConnectionResetError("no response")

    monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
    with pytest.raises(RuntimeError, match="1 unconfirmed attempts reserve 37000000000") as error:
        run()
    assert len(copies) == 1 and not copies[0].exists()
    assert f"{copies[0].name}/raw.db bytes=4096" in str(error.value)


def test_gate_measures_after_reclaim_and_reports_survivors(fake_copy, monkeypatch):
    from brainlayer import backup_heavy_gate as gate

    staging, _ = fake_copy
    dead = partial(staging)
    live = partial(staging, owner=(os.getpid(), supervisor_guard.start_time(os.getpid())))
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(staging))
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setattr(backup, "get_db_path", lambda: staging / "db")

    def measure(*args, **kwargs):
        assert not dead.exists() and live.exists()
        return backup.disk_space.DiskSpace(0, 0, 0, "test", "")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", measure)
    assert f"{live.name}/raw.db bytes=4096" in gate._disk_reason("m4")


def test_client_deadline_and_both_locks_are_required(tmp_path, monkeypatch):
    vacuum = backup.backup_vacuum
    now = 10
    monkeypatch.setattr(vacuum, "_clock", lambda: now)

    @backup._serialized_backup_run
    def client(staging_dir, deadline_monotonic):
        assert not vacuum.client_copying(staging_dir)
        with vacuum.copying(staging_dir, 28800):
            nonlocal now
            assert vacuum.client_copying(staging_dir)
            now = deadline_monotonic
            assert not vacuum.client_copying(staging_dir)
            now -= 1
            (staging_dir / ".backup.lock").rename(staging_dir / "old")
            (staging_dir / ".backup.lock").touch()
            assert not vacuum.client_copying(staging_dir)

    client(tmp_path, 20)
    assert not vacuum.client_copying(tmp_path)
