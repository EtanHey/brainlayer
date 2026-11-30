"""Final admission regressions; all custody and artifacts are synthetic."""

import contextlib
import fcntl
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from brainlayer import backup_daily as backup
from brainlayer import backup_heavy_gate as gate
from brainlayer import job_alerts
from tests.test_backup_disk_gate_reclaimable import GIB, rotation_artifacts, save_rotation_rows
from tests.test_backup_disk_gate_reclaimable import capacity as _capacity

capacity = _capacity


@pytest.fixture(scope="module", autouse=True)
def replay_base():
    """Optional exact-source replay, without changing the worktree on disk."""
    if os.environ.get("BACKUP_FINAL_REPLAY_BASE"):
        for module in (backup, gate):
            source = subprocess.check_output(
                ["git", "show", f"9c0ded5b:src/brainlayer/{module.__name__.split('.')[-1]}.py"], text=True
            )
            exec(compile(source, module.__file__, "exec"), module.__dict__)


@pytest.mark.parametrize("phase", ["snapshot", "upload"])
def test_raw_floor_counted_once(capacity, monkeypatch, phase):
    _, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", phase)
    peak = 19 * GIB if phase == "snapshot" else 2 * GIB
    space.free = (peak + 1024**2) / GIB
    assert gate._disk_reason("m4") is None
    space.free = (peak - 1) / GIB
    assert "raw needs" in gate._disk_reason("m4")


def test_staging_probe_after_slow_disk_check(capacity, monkeypatch):
    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    probes = 0
    with (root / ".backup.lock").open("a") as lock:

        def disk(*args, **kwargs):
            nonlocal probes
            probes += 1
            if probes == 2:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return None

        monkeypatch.setattr(gate, "_disk_reason", disk)
        with pytest.raises(gate.BackupGateDeferred, match="staging busy"):
            with gate.backup_heavy_gate(deadline=2):
                pytest.fail("child admitted after disk probe lost staging custody")


@pytest.mark.parametrize("drain", [False, True])
def test_upload_child_staging_contention_defers_without_error_receipt(capacity, monkeypatch, drain, capsys):
    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setenv(backup.BACKUP_SUPERVISED_CHILD_ENV, "1")
    monkeypatch.setattr(backup, "BACKUP_LOCK_ADMISSION_TIMEOUT_SECONDS", 0)
    real_run = backup.run_backup
    calls = 0
    with (root / ".backup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def run(**kwargs):
            nonlocal calls
            calls += 1
            if drain and calls == 1:
                return {"snapshot": "first", "verified": True}
            return real_run(**kwargs)

        monkeypatch.setattr(backup, "run_backup", run)
        assert backup._run_backup_process(30) == backup.BACKUP_DEFERRED_EXIT_CODE
    assert not (root / "receipts.jsonl").exists()
    output = capsys.readouterr().out
    assert "staging busy" in output
    assert "backup failed" not in output


def test_supervisor_preserves_child_deferral_without_deadline(capacity, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.delenv(backup.BACKUP_SUPERVISED_CHILD_ENV, raising=False)
    monkeypatch.setattr(gate, "backup_heavy_gate", lambda **kw: contextlib.nullcontext())
    monkeypatch.setattr(backup, "_supervise_backup_process", lambda *a, **kw: backup.BACKUP_DEFERRED_EXIT_CODE)
    report = Mock()
    monkeypatch.setattr(job_alerts, "report", report)
    assert backup.main() == backup.BACKUP_DEFERRED_EXIT_CODE
    report.assert_not_called()


@pytest.mark.parametrize("slow", ["build_drive_service", "_find_drive_folder_ids", "_list_drive_backup_files"])
def test_rotation_deadline_stops_after_each_drive_call(capacity, monkeypatch, slow):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    save_rotation_rows(root, rows)
    old = Path(rows[0]["snapshot"])
    space.free = space.available = (42 * GIB - old.stat().st_blocks * 512) / GIB
    original = getattr(backup, slow)
    calls = []
    clock = [0.0]
    monkeypatch.setattr(gate.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(backup.time, "monotonic", lambda: clock[0])
    for name in ("build_drive_service", "_find_drive_folder_ids", "_list_drive_backup_files"):
        operation = getattr(backup, name)

        def drive(*args, _name=name, _operation=operation):
            calls.append(_name)
            if _name == slow:
                time.sleep(0.01)
                clock[0] = 2.0
                return original(*args)
            return _operation(*args)

        monkeypatch.setattr(backup, name, drive)
    with pytest.raises(gate.BackupGateDeferred, match="deadline"):
        with gate.backup_heavy_gate(deadline=1):
            pytest.fail("expired rotation admitted")
    assert calls[-1] == slow
    assert old.exists()
    assert not (root / ".brainlayer-backup-upload.lock").exists()


def test_failed_rotation_proof_does_not_rehash_unchanged_archive(capacity, monkeypatch):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    oldest = root / "2026-11-27.db.zst"
    oldest.write_bytes(b"another-old-archive")
    extra = {**rows[0], "snapshot": str(oldest), "local_artifact": backup._upload_identity(oldest)}
    extra["drive_file"] = {
        **rows[0]["drive_file"],
        "id": "missing",
        "name": oldest.name,
        "size": str(oldest.stat().st_size),
    }
    rows.append(extra)
    save_rotation_rows(root, rows)
    old = Path(rows[0]["snapshot"])
    space.free = space.available = (42 * GIB - old.stat().st_blocks * 512 - oldest.stat().st_blocks * 512) / GIB
    hashing = Mock(wraps=backup._md5_file)
    monkeypatch.setattr(backup, "_md5_file", hashing)
    failed = set()
    assert gate._disk_reason("m4", failed) is not None
    assert gate._disk_reason("m4", failed) is not None
    assert hashing.call_count == 1
    old.write_bytes(b"synthetic-XX")
    assert gate._disk_reason("m4", failed) is not None
    assert hashing.call_count == 2
    assert old.exists() and oldest.exists()


def test_malformed_rotation_log_keeps_disk_shortfall_reason(capacity, monkeypatch):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    (root / "receipts.jsonl").write_text("{broken\n")
    space.free = space.available = 1
    reason = gate._disk_reason("m4")
    assert "disk space needs" in reason
    assert "measurement unavailable" not in reason


def test_unidentifiable_machine_keeps_disk_shortfall_reason(capacity, monkeypatch):
    # CI's Linux runner has no Mac machine id; that must mean "no reclaim", not a measurement failure.
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    save_rotation_rows(root, rows)
    old = Path(rows[0]["snapshot"])
    monkeypatch.setattr(backup, "resolve_machine_id", Mock(side_effect=backup.InvalidMachineIdError("no machine id")))
    space.free = space.available = 1
    reason = gate._disk_reason("m4")
    assert "disk space needs" in reason
    assert "measurement unavailable" not in reason
    assert old.exists()


def test_rotation_timeout_is_not_a_measurement_failure(capacity, monkeypatch):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    save_rotation_rows(root, rows)
    old = Path(rows[0]["snapshot"])
    space.free = space.available = (42 * GIB - old.stat().st_blocks * 512) / GIB
    monkeypatch.setattr(backup, "build_drive_service", Mock(side_effect=backup.BackupTimeoutError("stopped")))
    with pytest.raises(backup.BackupTimeoutError):
        gate._disk_reason("m4")
    assert old.exists()
