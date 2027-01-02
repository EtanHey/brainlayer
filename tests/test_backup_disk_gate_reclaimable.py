"""Admission and rotation on tiny local artifacts; Drive is a read-only fake."""

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brainlayer import backup_daily as backup
from brainlayer import backup_heavy_gate as gate

GIB = 1024**3


@pytest.fixture
def capacity(tmp_path, monkeypatch):
    assert Path(gate.__file__).resolve().is_relative_to(Path.cwd())
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(tmp_path))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(tmp_path / "receipts.jsonl"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(tmp_path / "gate.log"))
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", "1")
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", raising=False)
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", raising=False)
    monkeypatch.delenv("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", raising=False)
    monkeypatch.setattr(gate, "_uses_reclaimable_capacity", lambda: True)
    monkeypatch.setattr(backup, "get_db_path", lambda: tmp_path / "source.db")
    monkeypatch.setattr(backup, "_should_run_full_verify", lambda _: False)
    monkeypatch.setattr(backup, "_database_logical_size_bytes", lambda _: GIB)
    monkeypatch.setattr(backup, "_estimated_gzip_bytes", lambda *_: GIB)
    monkeypatch.setattr(backup.backup_clone, "supported", lambda *_: False)
    monkeypatch.setattr(backup, "_peak_backup_required_bytes", lambda *a, **kw: 19 * GIB)
    monkeypatch.setattr(gate, "_upload_peak_bytes", lambda *a, **kw: 2 * GIB)
    clock = [0.0]
    monkeypatch.setattr(
        gate,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)),
    )
    space = SimpleNamespace(free=41, available=124, probes=[])

    def measure(path, *, include_available):
        assert path == tmp_path
        space.probes.append(include_available)
        free = space.free * GIB
        return backup.disk_space.DiskSpace(space.available * GIB, free, 0, "fake", "fake")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", measure)
    return tmp_path, space


def test_reclaimable_space_satisfies_host_floor(capacity):
    _, space = capacity
    assert gate._disk_reason("m4") is None
    assert space.probes == [True]


def test_darwin_capacity_model_keeps_linux_lock_platform(request, monkeypatch):
    monkeypatch.setattr(gate, "sys", SimpleNamespace(platform="linux"))
    _, space = request.getfixturevalue("capacity")

    assert gate._disk_reason("m4") is None
    assert space.probes == [True]
    assert gate.sys.platform == "linux"


def test_purgeable_never_waives_peak_plus_raw_floor(capacity):
    _, space = capacity
    space.free = 18
    reason = gate._disk_reason("m4")
    assert "free-now 18.000 GiB" in reason
    assert "124.000 GiB available" in reason
    assert "raw" in reason


def test_non_macos_keeps_free_now_admission(capacity, monkeypatch):
    _, space = capacity
    monkeypatch.setattr(gate, "_uses_reclaimable_capacity", lambda: False)
    assert gate._disk_reason("m4") is not None
    assert space.probes == [False]


def test_host_floor_override_is_one_process_environment(capacity, monkeypatch):
    _, space = capacity
    space.available = space.free = 41
    assert gate._disk_reason("m4") is not None
    with monkeypatch.context() as invocation:
        invocation.setenv("BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB", "20")
        assert gate._disk_reason("m4") is None
    assert gate._disk_reason("m4") is not None


def test_upload_uses_private_lock_under_load_with_both_slots_held(capacity, monkeypatch):
    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    shared = [root / ".m4-heavy.lock", root / ".m4-heavy-2.lock"]
    for lock in shared:
        lock.mkdir()
    monkeypatch.setattr(gate, "_pressure_reason", lambda *_: "load 16")
    with gate.backup_heavy_gate(deadline=gate.time.monotonic() + 0.1):
        assert (root / ".brainlayer-backup-upload.lock").is_dir()
        assert all(lock.is_dir() for lock in shared)
    assert not (root / ".brainlayer-backup-upload.lock").exists()
    assert all(lock.is_dir() for lock in shared)


def rotation_artifacts(root, monkeypatch):
    machine = "test-mac"
    monkeypatch.setattr(backup, "resolve_machine_id", lambda: machine)
    monkeypatch.setattr(backup, "default_drive_folder_parts", lambda _: ["test-folder"])
    monkeypatch.setattr(backup, "local_backup_date", lambda: dt.date(2026, 11, 30))
    rows = []
    for day in (28, 30):
        path = root / f"2026-11-{day}.db.zst"
        path.write_bytes(f"synthetic-{day}".encode())
        rows.append(
            {
                "snapshot": str(path),
                "db": str(root / "source.db"),
                "machine_id": machine,
                "drive_folder": "test-folder",
                "backup_log_provenance": backup._backup_log_provenance(),
                "local_verified": True,
                "local_integrity": "ok",
                "local_integrity_pragma": "integrity_check",
                "local_artifact": backup._upload_identity(path),
                "uploaded": day == 28,
                "verified": day == 28,
                "local_md5": backup._md5_file(path),
            }
        )
    old, new = rows
    old["drive_file"] = {
        "id": "old-id",
        "name": Path(old["snapshot"]).name,
        "size": str(Path(old["snapshot"]).stat().st_size),
        "md5Checksum": old["local_md5"],
        "parents": ["folder-id"],
        "appProperties": {"brainlayer_machine": machine},
    }
    service = Mock()
    monkeypatch.setattr(backup, "build_drive_service", lambda: service)
    monkeypatch.setattr(backup, "_find_drive_folder_ids", lambda *a: ["folder-id"])
    monkeypatch.setattr(backup, "_list_drive_backup_files", lambda *a: [old["drive_file"]])
    return rows, service


@pytest.mark.parametrize(
    "unsafe",
    [
        None,
        "unverified",
        "pinned",
        "new_changed",
        "new_no_integrity",
        "listing_missing",
        "old_changed",
        "revoked",
        "pin_unreadable",
        "staging_busy",
        "new_wrong_machine",
    ],
)
def test_two_snapshot_admission_rotates_only_with_both_proofs(capacity, monkeypatch, unsafe):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, service = rotation_artifacts(root, monkeypatch)
    old, new = map(lambda r: Path(r["snapshot"]), rows)
    if unsafe == "unverified":
        rows[0]["verified"] = False
    elif unsafe == "pinned":
        (root / ".weekly-backup-pin.json").write_text(json.dumps({"date": "2026-11-28", "snapshot": str(old)}))
    elif unsafe == "new_changed":
        new.write_bytes(b"changed")
    elif unsafe == "new_no_integrity":
        rows[1].pop("local_integrity")
    elif unsafe == "listing_missing":
        monkeypatch.setattr(backup, "_list_drive_backup_files", lambda *a: [])
    elif unsafe == "old_changed":
        old.write_bytes(b"synthetic-XX")
    elif unsafe == "revoked":
        rows.append({**rows[0], "verified": False})
    elif unsafe == "pin_unreadable":
        (root / ".weekly-backup-pin.json").write_text("broken")
    elif unsafe == "staging_busy":
        import fcntl

        lock = (root / ".backup.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif unsafe == "new_wrong_machine":
        rows[1]["machine_id"] = "other-mac"
    (root / "receipts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def measure(path, *, include_available):
        free = 42 * GIB - (old.stat().st_blocks * 512 if old.exists() else 0)
        return backup.disk_space.DiskSpace(free, free, 0, "fake", "fake")

    monkeypatch.setattr(backup.disk_space, "measure_disk_space", measure)
    reason = gate._disk_reason("m4")
    if unsafe == "staging_busy":
        lock.close()
    assert new.exists()
    if unsafe is None:
        assert reason is None
        assert not old.exists()
        assert any(r.get("local_removed") for r in backup._read_backup_receipts(root / "receipts.jsonl"))
    else:
        assert reason is not None
        assert old.exists()
    service.files.return_value.create.assert_not_called()
    service.files.return_value.update.assert_not_called()
    service.files.return_value.delete.assert_not_called()


def test_upload_private_lock_serializes_uploads_and_never_reserves_m1(capacity, monkeypatch):
    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m1")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_SWAP_GIB", "invalid-unused-setting")
    private = root / ".brainlayer-backup-upload.lock"
    private.mkdir()
    with pytest.raises(gate.BackupGateDeferred, match="upload lock held"):
        with gate.backup_heavy_gate(deadline=2):
            pytest.fail("second upload admitted")
    assert private.is_dir()
    assert not (root / ".m1-heavy.next").exists()
    assert not (root / ".m1-heavy.lock").exists()


def save_rotation_rows(root, rows):
    (root / "receipts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_rotation_cannot_close_gap_skips_listing_and_hash(capacity, monkeypatch):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    save_rotation_rows(root, rows)
    listing = Mock(side_effect=AssertionError("listing cannot help admission"))
    hashing = Mock(side_effect=AssertionError("hash cannot help admission"))
    monkeypatch.setattr(backup, "_list_drive_backup_files", listing)
    monkeypatch.setattr(backup, "_upload_identity", hashing)
    space.free = space.available = 6
    assert gate._disk_reason("m4") is not None
    assert gate._disk_reason("m4") is not None
    assert Path(rows[0]["snapshot"]).exists()
    listing.assert_not_called()
    hashing.assert_not_called()


def test_rotation_retry_reuses_hash_until_file_identity_changes(capacity, monkeypatch):
    import os

    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    save_rotation_rows(root, rows)
    old, new = (Path(row["snapshot"]) for row in rows)
    space.free = space.available = (42 * GIB - old.stat().st_blocks * 512) / GIB
    listing = backup._list_drive_backup_files
    monkeypatch.setattr(backup, "_list_drive_backup_files", lambda *a: [])
    hashing = Mock(wraps=backup._upload_identity)
    monkeypatch.setattr(backup, "_upload_identity", hashing)
    assert gate._disk_reason("m4") is not None
    assert not hashing.called  # Nothing can be deleted, so the kept archive is not read.
    monkeypatch.setattr(backup, "_list_drive_backup_files", listing)
    unlink = Path.unlink

    def refuse_old(path, *args, **kwargs):
        if path == old:
            raise PermissionError("invented: old archive is busy")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse_old)
    for _ in range(3):
        assert gate._disk_reason("m4") is not None
    assert sum(call.args[0] == new for call in hashing.call_args_list) == 1
    before = new.stat()
    new.write_bytes(b"synthetic-XX")  # Same size and restored mtime; ctime still invalidates the proof.
    os.utime(new, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert gate._disk_reason("m4") is not None
    assert sum(call.args[0] == new for call in hashing.call_args_list) == 2
    assert old.exists()


def test_upload_default_log_is_private_beside_private_lock(capacity, monkeypatch):
    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    monkeypatch.delenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH")
    private = root / "custom-upload.lock"
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH", str(private))
    with gate.backup_heavy_gate(deadline=1):
        assert private.is_dir()
    assert not (root / ".m4-heavy.log").exists()
    assert "released" in private.with_suffix(".log").read_text()


def test_upload_staging_busy_defers_after_disk_before_child(capacity, monkeypatch):
    import fcntl

    root, _ = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    disk = Mock(wraps=gate._disk_reason)
    monkeypatch.setattr(gate, "_disk_reason", disk)
    with (root / ".backup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(gate.BackupGateDeferred, match="staging busy"):
            with gate.backup_heavy_gate(deadline=2):
                pytest.fail("upload child admitted while snapshot owns staging")
    assert disk.called
    assert not (root / ".brainlayer-backup-upload.lock").exists()


@pytest.mark.parametrize("new_state", ["absent", "uploaded_unverified"])
def test_old_archive_kept_without_newer_verified_local_copy(capacity, monkeypatch, new_state):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    old = Path(rows[0]["snapshot"])
    if new_state == "absent":
        Path(rows.pop()["snapshot"]).unlink()
    else:
        rows[1].update(uploaded=True, verified=False)
    save_rotation_rows(root, rows)
    space.free = space.available = (42 * GIB - old.stat().st_blocks * 512) / GIB
    assert gate._disk_reason("m4") is not None
    assert old.exists()


def test_live_proofs_must_still_cover_gap_before_any_deletion(capacity, monkeypatch):
    root, space = capacity
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "upload")
    rows, _ = rotation_artifacts(root, monkeypatch)
    oldest = root / "2026-11-27.db.zst"
    oldest.write_bytes(b"synthetic-27")
    extra = {
        **rows[0],
        "snapshot": str(oldest),
        "local_artifact": backup._upload_identity(oldest),
        "local_md5": backup._md5_file(oldest),
    }
    extra["drive_file"] = {
        **rows[0]["drive_file"],
        "id": "oldest-id",
        "name": oldest.name,
        "md5Checksum": extra["local_md5"],
        "size": str(oldest.stat().st_size),
    }
    rows.append(extra)
    save_rotation_rows(root, rows)
    # Both look reclaimable in receipts, but the live listing proves only one.
    space.free = space.available = (
        42 * GIB - oldest.stat().st_blocks * 512 - Path(rows[0]["snapshot"]).stat().st_blocks * 512
    ) / GIB
    monkeypatch.setattr(backup, "_list_drive_backup_files", lambda *a: [extra["drive_file"]])
    assert gate._disk_reason("m4") is not None
    assert oldest.exists()
    assert Path(rows[0]["snapshot"]).exists()
