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
from tests._clock import patch_clock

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
    script = Path(__file__).parents[1] / "scripts/launchd/backup-daily.sh"
    path = next(line for line in script.read_text().splitlines() if line.startswith("export PATH="))
    monkeypatch.setenv("PATH", os.path.expandvars(path.split("=", 1)[1].strip('"')))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(tmp_path / "heavy.log"))
    source = tmp_path / "db"
    source.touch()
    monkeypatch.setenv("BRAINLAYER_DB", str(source))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(tmp_path / "backup.jsonl"))
    staging = tmp_path / "backups"
    staging.mkdir()
    monkeypatch.setattr(backup, "DEFAULT_STAGING_DIR", staging)
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", lambda: time.time_ns() + 7200 * 10**9, raising=False)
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
        db_path=staging.parent / "db",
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
def test_dead_writer_releases_only_growth_before_retry(fake_copy, monkeypatch, reused, capsys):
    staging, run = fake_copy
    attempts = []

    def send(path, request, timeout_seconds):
        target = Path(request["params"]["arguments"]["target_path"]).name
        if attempts:
            assert (attempts[0] / "raw.db").read_bytes() == bytes(4096)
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


@pytest.mark.parametrize("opened", ["raw.db", "raw.db-journal"])
def test_legacy_next_day_sweep_requires_lock_new_writer_and_closed_raw(fake_copy, monkeypatch, opened):
    staging, _ = fake_copy
    folder = partial(staging)
    raw = folder / "raw.db"
    with (staging / ".backup.lock").open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        backup._sweep_clones_before_admission(staging)
        assert raw.exists()
    command = "import sys; f=open(sys.argv[1],'rb'); print('ready', flush=True); sys.stdin.read()"
    child = subprocess.Popen(
        [sys.executable, "-c", command, str(folder / opened)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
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
        "journal_missing",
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
    elif case == "journal_missing":
        (folder / "raw.db-journal").unlink()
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

        def unavailable(*args, **kwargs):
            raise FileNotFoundError("lsof")

        monkeypatch.setattr(subprocess, "run", unavailable)
    backup._sweep_clones_before_admission(staging)
    assert (folder / "raw.db").stat().st_size == 4096
    assert (folder / "raw.db-journal").exists() == (case != "journal_missing")
    output = capsys.readouterr().out
    assert "retained" in output and str(folder) in output and "bytes=" in output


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
    assert len(copies) == 1 and copies[0].exists()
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


def newest_ns(folder):
    return max(max(s.st_ctime_ns, s.st_mtime_ns) for s in (p.stat() for p in [folder, *folder.iterdir()]))


@pytest.mark.parametrize("newest", [".", "raw.db", "raw.db-journal", "owner.json"])
def test_strict_hour_from_newest_change(fake_copy, monkeypatch, newest):
    staging, _ = fake_copy
    folder = partial(staging, owner=(os.getpid(), "1:2" if sys.platform == "darwin" else "1"))
    stamp = time.time_ns() + 100 * 10**9
    os.utime(folder / newest, ns=(stamp, stamp))
    newest_time = newest_ns(folder)
    now = newest_time - 1
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", lambda: now, raising=False)
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()
    now = newest_time + 3600 * 10**9
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()
    now += 1
    backup._sweep_clones_before_admission(staging)
    assert not folder.exists()


def test_recent_ctime_despite_backdated_mtimes(fake_copy, monkeypatch):
    staging, _ = fake_copy
    folder = partial(staging)
    for p in [folder, *folder.iterdir()]:
        os.utime(p, (1, 1))
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", time.time_ns, raising=False)
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()


def test_clock_reversal_during_probe_keeps_copy(fake_copy, monkeypatch):
    staging, _ = fake_copy
    folder = partial(staging)
    now = newest_ns(folder) + 7200 * 10**9
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", lambda: now, raising=False)

    def rollback(*_):
        nonlocal now
        now -= 10**9
        return True

    monkeypatch.setattr(backup.backup_vacuum, "_only_our_open_files", rollback)
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()


def test_busy_copy_lock_without_staging_holder_keeps_copy(fake_copy, capsys):
    staging, _ = fake_copy
    folder = partial(staging)
    with (staging / ".backup-vacuum.lock").open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        backup._sweep_clones_before_admission(staging)
        assert folder.exists()
    (line,) = capsys.readouterr().out.splitlines()
    assert str(folder) in line and "bytes=4096" in line and "copy lock" in line


def test_only_direct_children_of_our_backups(fake_copy, tmp_path):
    staging, _ = fake_copy
    other = tmp_path / "other"
    other.mkdir()
    outside = partial(other)
    sub = staging / "nested"
    sub.mkdir()
    nested = partial(sub)
    backup._sweep_clones_before_admission(other)
    backup._sweep_clones_before_admission(staging)
    assert outside.exists() and nested.exists()


def test_no_cleanup_inside_admitted_run(fake_copy, monkeypatch):
    staging, run = fake_copy
    prior = partial(staging)

    def send(*_, **kw):
        raise backup.BackupTimeoutError("admitted")

    monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
    with pytest.raises(backup.BackupTimeoutError, match="admitted"):
        run()
    assert prior.exists()


def test_legacy_restart_two_seconds_before_final_change(fake_copy, monkeypatch, capsys):
    staging, _ = fake_copy
    folder = partial(staging)
    (folder / "raw.db-journal").write_bytes(bytes(1024))
    changed = newest_ns(folder) / 10**9
    monkeypatch.setattr(backup, "_brainbar_writer_started_at", lambda: changed - 2)
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()
    monkeypatch.setattr(backup, "_brainbar_writer_started_at", lambda: changed + 1)
    backup._sweep_clones_before_admission(staging)
    assert not folder.exists()
    kept, removed, journal = capsys.readouterr().out.splitlines()
    assert f"{folder}/raw.db-journal bytes=1024" in journal and "removed" in journal
    assert "retained" in kept and "no later writer" in kept and "removed" in removed
    assert all(f"{folder}/raw.db bytes=4096" in line for line in (kept, removed))


def test_finished_neighbors_untouched(fake_copy):
    staging, _ = fake_copy
    stopped = partial(staging)
    paths = [staging / name for name in (TARGET, TARGET + ".complete", "2026-12-25.db.zst", "2026-12-25.db")]
    for path in paths:
        path.write_bytes(path.name.encode())

    def snapshot():
        return [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_ino) for p in paths]

    before = snapshot()
    backup._sweep_clones_before_admission(staging)
    assert not stopped.exists() and snapshot() == before


@pytest.mark.parametrize("failure", ["describe", "probe", "lock"])
def test_cleanup_error_still_measures_space(fake_copy, monkeypatch, failure, capsys):
    from brainlayer import backup_heavy_gate as gate

    staging, _ = fake_copy
    folder = partial(staging)
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(staging))
    monkeypatch.setattr(backup, "get_db_path", lambda: staging / "db")

    def fail(*_):
        raise TimeoutError("probe unavailable")

    if failure == "lock":
        (staging / ".backup.lock").symlink_to(staging / "other")
    else:
        monkeypatch.setattr(backup.backup_vacuum, "describe" if failure == "describe" else "_only_our_open_files", fail)
    measured = []

    def space(*args, **kwargs):
        measured.append(True)
        return backup.disk_space.DiskSpace(10**12, 10**12, 0, "test", "")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", space)
    assert gate._disk_reason("m4") is None
    assert measured and folder.exists()
    assert str(folder) in capsys.readouterr().out


def test_retry_out_of_space_names_dead_copy_until_next_run(fake_copy, monkeypatch):
    from brainlayer.backup_heavy_gate import BackupGateDeferred

    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    staging, run = fake_copy
    copies = []
    now = time.time_ns()
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", lambda: now)

    def send(path, request, timeout_seconds):
        target = Path(request["params"]["arguments"]["target_path"]).name
        copies.append(partial(staging, owner=(os.getpid(), "1:2" if sys.platform == "darwin" else "1"), target=target))
        monkeypatch.setattr(
            backup.disk_space, "measure_disk_space", lambda *a, **kw: backup.disk_space.DiskSpace(0, 0, 0, "test", "")
        )
        raise ConnectionResetError("writer died")

    monkeypatch.setattr(backup, "_send_brainbar_json_request", send)
    with pytest.raises(RuntimeError, match="Insufficient free space for backup retry") as error:
        run()
    assert not isinstance(error.value, BackupGateDeferred)
    (folder,) = copies
    assert "0 unconfirmed attempts reserve 0 growth bytes" in str(error.value)
    assert f"{folder}/raw.db bytes=4096" in str(error.value)
    now = newest_ns(folder) + 3600 * 10**9
    backup._sweep_clones_before_admission(staging)
    assert folder.exists()
    now += 1
    backup._sweep_clones_before_admission(staging)
    assert not folder.exists()


def configure_gate(fake_copy, monkeypatch, phase):
    from brainlayer import backup_heavy_gate as gate
    from brainlayer import backup_overdue

    staging, _ = fake_copy
    root = staging.parent
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", phase)
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(staging))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(root / "heavy"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", str(root / "upload"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_LOG_PATH", str(root / "upload.log"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(root / "log"))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(root / "alerts.json"))
    monkeypatch.delenv(backup.BACKUP_SUPERVISED_CHILD_ENV, raising=False)
    monkeypatch.setattr(gate, "_escalation", lambda *a, **kw: None)
    monkeypatch.setattr(gate, "_pressure_reason", lambda *a: None)
    monkeypatch.setattr(gate, "_upload_peak_bytes", lambda *a, **kw: 0)
    monkeypatch.setattr(backup_overdue, "read_age", lambda: backup_overdue.Age(None, None, 3600))
    monkeypatch.setattr(backup, "get_db_path", lambda: root / "db")
    monkeypatch.setattr(backup, "_configured_backup_timeout_seconds", lambda: 9000)
    return staging, root


@pytest.mark.parametrize("case", ["slow_lsof", "silent_writer", "fast"])
def test_recovery_admission_budget(fake_copy, monkeypatch, case):
    from brainlayer import backup_heavy_gate as gate

    staging, root = configure_gate(fake_copy, monkeypatch, "snapshot")
    folders = [partial(staging) for _ in range(2 if case == "silent_writer" else 1)]
    vacuum = backup.backup_vacuum
    now = 100.0

    def advance(seconds):
        nonlocal now
        now += seconds

    def silent():
        advance(5)
        raise TimeoutError

    def slow(command, **kwargs):
        advance(min(20, kwargs["timeout"]))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    for module in (gate, backup, vacuum):
        patch_clock(monkeypatch, module, monotonic=lambda: now)
    monkeypatch.setattr(vacuum, "_clock", lambda: now)
    monkeypatch.setattr(vacuum, "_sleep", advance)
    monkeypatch.setattr(
        backup.disk_space,
        "measure_disk_space",
        lambda *a, **kw: backup.disk_space.DiskSpace(10**12, 10**12, 0, "test", ""),
    )
    with monkeypatch.context() as probe:
        if case == "silent_writer":
            probe.setattr(backup, "_brainbar_writer_started_at", silent)
        elif case == "slow_lsof":
            probe.setattr(vacuum.subprocess, "run", slow)
        with gate.backup_heavy_gate(deadline=115, job_key="backup-snapshot"):
            assert now < 115
    assert [f.exists() for f in folders] == [case != "fast"] * len(folders)
    assert (root / "log").read_text().count("cleanup skipped: admission deadline") == int(case != "fast")
    with gate.backup_heavy_gate():
        assert not any(f.exists() for f in folders)


@pytest.mark.parametrize("phase", ["all", "snapshot", "upload"])
def test_admission_once_even_on_disk_recheck_and_again_after_refusal(fake_copy, monkeypatch, phase, capsys):
    staging, root = configure_gate(fake_copy, monkeypatch, phase)
    folder = partial(staging)
    now = newest_ns(folder)
    monkeypatch.setattr(backup.backup_vacuum, "_wall_ns", lambda: now)
    probes = []

    def measure(*a, **kw):
        nonlocal now
        probes.append(folder.exists())
        now += 7200 * 10**9
        return backup.disk_space.DiskSpace(10**12, 10**12, 0, "test", "")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", measure)
    results = iter([backup.BACKUP_DEFERRED_EXIT_CODE, 0])
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *a, **kw: next(results))
    assert backup.main(["run"]) == backup.BACKUP_DEFERRED_EXIT_CODE
    assert probes == [True, True] and folder.exists()
    assert backup.main([]) == 0
    assert probes == [True, True, False, False] and not folder.exists()
    lines = [line for line in capsys.readouterr().out.splitlines() if str(folder) in line]
    assert len(lines) == 3  # One retention, then one unlink each for raw and journal.
    gate_log = (root / ("upload.log" if phase == "upload" else "log")).read_text()
    assert all(gate_log.count(line) == 1 for line in lines)


def test_configured_live_database_inside_candidate_is_untouched(fake_copy, monkeypatch, capsys):
    staging, _ = fake_copy
    folder = partial(staging)
    raw = folder / "raw.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(raw))
    backup._sweep_clones_before_admission(staging)
    assert raw.read_bytes() == bytes(4096)
    assert "configured database" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["receipt", "copy_lock", "staging_lock", "journal"])
def test_recheck_after_open_file_probe(fake_copy, monkeypatch, change):
    staging, _ = fake_copy
    folder = partial(staging, owner=(os.getpid(), "1:2" if sys.platform == "darwin" else "1"))

    def change_during_probe(*_):
        if change == "receipt":
            (staging / (TARGET + ".complete")).touch()
        elif change == "journal":
            (folder / "raw.db-journal").write_bytes(b"changed")
        else:
            lock = staging / (".backup.lock" if change == "staging_lock" else ".backup-vacuum.lock")
            lock.rename(staging / "old-lock")
            lock.touch()
        return True

    monkeypatch.setattr(backup.backup_vacuum, "_only_our_open_files", change_during_probe)
    backup._sweep_clones_before_admission(staging)
    assert (folder / "raw.db").read_bytes() == bytes(4096)


def test_weekly_capture_keeps_cleanup_in_gate_log(fake_copy, monkeypatch, tmp_path):
    from brainlayer import maintenance

    staging, _ = fake_copy
    # Isolate the weekly logging regression from the daily PATH failure on the old code.
    monkeypatch.setenv("PATH", "/usr/sbin:/usr/bin:/bin")
    removed = partial(staging)
    retained = partial(staging)
    (retained / "receipt.json").touch()
    receipts = tmp_path / "receipts.jsonl"
    receipts.write_text("{}\n")
    config = maintenance.MaintenanceConfig(
        db_path=tmp_path / "db", backup_staging_dir=staging, backup_log_path=receipts
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(tmp_path / "heavy"))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    # Use a real child and the weekly stdout pipe. Replace only the expensive backup workload.
    child = """
import os, time
from pathlib import Path
from brainlayer import backup_daily as backup, backup_heavy_gate as gate, backup_overdue
backup.DEFAULT_STAGING_DIR = Path(os.environ["BRAINLAYER_BACKUP_STAGING_DIR"])
backup.backup_vacuum._wall_ns = lambda: time.time_ns() + 7200 * 10**9
backup._brainbar_writer_started_at = lambda: time.time() + 1
gate._pressure_reason = lambda *_: None
gate._escalation = lambda *a, **kw: None
backup_overdue.read_age = lambda: backup_overdue.Age(None, None, 3600)
def disk(*a, first_probe, **kw):
    backup._sweep_clones_before_admission(backup.DEFAULT_STAGING_DIR, first_probe=first_probe)
gate._disk_reason = disk
with gate.backup_heavy_gate():
    print('{"verified": true}')
"""
    launch = subprocess.Popen

    def weekly_child(args, **kwargs):
        assert args[1:] == ["-m", "brainlayer.backup_daily"]
        return launch([args[0], "-c", child], **kwargs)

    monkeypatch.setattr(maintenance.subprocess, "Popen", weekly_child)
    assert maintenance._run_bounded_weekly_backup(config, 30) == {"verified": True}
    assert not removed.exists() and retained.exists()
    lines = (tmp_path / "heavy.log").read_text().splitlines()
    assert sum("removed" in line and str(removed) in line for line in lines) == 2
    assert sum("retained" in line and str(retained) in line for line in lines) == 1
    assert receipts.read_text() == "{}\n"


@pytest.mark.parametrize("failure", [OSError, SystemExit])
def test_interrupted_unlinks_are_logged_and_rechecked(fake_copy, monkeypatch, capsys, failure):
    staging, _ = fake_copy
    folder = partial(staging, owner=(os.getpid(), "1:2" if sys.platform == "darwin" else "1"))
    unlink = os.unlink

    def stop(name, **kwargs):
        if name == "owner.json":
            raise failure("stop")
        unlink(name, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", stop)
        if failure is SystemExit:
            with pytest.raises(SystemExit):
                backup._sweep_clones_before_admission(staging)
        else:
            backup._sweep_clones_before_admission(staging)
    output = capsys.readouterr().out
    assert output.count(f"{folder}/raw.db bytes=4096") == 1 and "removed" in output
    assert {p.name for p in folder.iterdir()} == {"owner.json", "raw.db-journal"}
    with monkeypatch.context() as patch:
        patch.setattr(backup.backup_vacuum, "_wall_ns", time.time_ns)
        backup._sweep_clones_before_admission(staging)
        assert folder.exists()
    with (folder / "raw.db-journal").open("rb"):
        backup._sweep_clones_before_admission(staging)
        assert folder.exists()
    backup._sweep_clones_before_admission(staging)
    assert not folder.exists()
    output = capsys.readouterr().out
    assert "owner.json bytes=" in output and "raw.db-journal bytes=0" in output


@pytest.mark.parametrize("case", ["other", "link", "ancestor"])
def test_skipped_root_explained_once(fake_copy, monkeypatch, tmp_path, capsys, case):
    staging, _ = fake_copy
    folder = partial(staging)
    root = tmp_path / "other"
    if case == "other":
        root.mkdir()
    else:
        root.symlink_to(staging if case == "link" else tmp_path, target_is_directory=True)
        if case == "ancestor":
            root /= "backups"
        monkeypatch.setattr(backup, "DEFAULT_STAGING_DIR", root)
    backup._sweep_clones_before_admission(root)
    backup._sweep_clones_before_admission(root, first_probe=False)
    (line,) = capsys.readouterr().out.splitlines()
    assert ("non-default" if case == "other" else "symlink") in line and str(root) in line
    assert folder.exists()


@pytest.mark.parametrize("busy_twice", [False, True])
def test_busy_writer_probe_retries_once(fake_copy, monkeypatch, busy_twice):
    staging, _ = fake_copy
    folder = partial(staging)
    events = []

    def probe():
        events.append("probe")
        if busy_twice or len(events) == 1:
            raise RuntimeError("busy")
        return time.time() + 1

    monkeypatch.setattr(backup, "_brainbar_writer_started_at", probe)
    monkeypatch.setattr(backup.backup_vacuum, "_sleep", events.append)
    backup._sweep_clones_before_admission(staging)
    assert events == ["probe", 3, "probe"]
    assert folder.exists() == busy_twice


def test_health_reader_releases_copy_lock_during_grace(fake_copy, monkeypatch):
    staging, _ = fake_copy
    vacuum = backup.backup_vacuum
    waits = []
    with (staging / ".backup-vacuum.lock").open("a+") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)

        def release(delay):
            waits.append(delay)
            fcntl.flock(reader, fcntl.LOCK_UN)

        monkeypatch.setattr(vacuum, "_sleep", release)

        @backup._serialized_backup_run
        def client(staging_dir):
            with vacuum.copying(staging_dir, 60):
                assert vacuum.client_copying(staging_dir)

        client(staging)
        assert len(waits) == 1


def test_starter_waits_for_two_slow_sweep_probes(fake_copy, monkeypatch):
    from types import SimpleNamespace

    staging, _ = fake_copy
    partial(staging)
    partial(staging)
    now = 0

    @backup._serialized_backup_run
    def client(staging_dir):
        return True

    with (staging / ".backup.lock").open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)

        def advance(delay):
            nonlocal now
            now += delay
            if now >= 86:
                fcntl.flock(holder, fcntl.LOCK_UN)

        monkeypatch.setattr(backup, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
        assert client(staging)


def test_lsof_timeout_keeps_copy(fake_copy, monkeypatch, capsys):
    staging, _ = fake_copy
    folder = partial(staging)
    probes = []

    def timeout(command, **kwargs):
        probes.append((command[0], kwargs["timeout"]))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    backup._sweep_clones_before_admission(staging)
    assert probes == [("/usr/sbin/lsof" if sys.platform == "darwin" else "/usr/bin/lsof", 30)]
    assert folder.exists() and "TimeoutExpired" in capsys.readouterr().out


def test_copy_lock_still_busy_after_one_second(fake_copy, monkeypatch):
    staging, _ = fake_copy
    vacuum = backup.backup_vacuum
    now = 0

    def advance(delay):
        nonlocal now
        now += delay

    monkeypatch.setattr(vacuum, "_clock", lambda: now)
    monkeypatch.setattr(vacuum, "_sleep", advance)

    @backup._serialized_backup_run
    def client(staging_dir):
        with vacuum.copying(staging_dir, 60):
            pytest.fail("entered while health reader still held its lock")

    with (staging / ".backup-vacuum.lock").open("a+") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        with pytest.raises(BlockingIOError):
            client(staging)
    assert now == pytest.approx(1)
