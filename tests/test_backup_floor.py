"""Synthetic snapshots and receipt-bound local rotation, with no live Drive or BrainBar."""
# ruff: noqa: F811 - shared pytest fixtures

import json
from pathlib import Path

import pytest

from brainlayer import backup_daily as backup
from tests.test_backup_local_removal import _old_receipt, _write, removal_lane  # noqa: F401
from tests.test_weekly_local_gate import local_lane  # noqa: F401


def test_drop_keeps_every_archive(removal_lane, monkeypatch):
    lane = removal_lane
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    old = _old_receipt(lane, sentinel_snapshot_chunks=99)
    newer = _old_receipt(lane, "2026-10-24.db.zst", sentinel_snapshot_chunks=100)
    _write(lane, [old, newer], keeper=False)
    try:
        result = backup.run_backup(**lane)
    except RuntimeError as exc:
        assert "fell to 1," in str(exc) and "100 notes" in str(exc)
    else:
        pytest.fail(f"verified={result['verified']} deleted={result['local_gzip_retention_deleted']}")
    receipt = json.loads(lane["log_path"].read_text().splitlines()[-1])
    assert receipt["upload_state"] == "failed" and not receipt["verified"]
    assert not receipt.get("local_verified") and not receipt["uploaded"]
    assert all(Path(row["snapshot"]).is_file() for row in (old, newer, receipt))
    from datetime import UTC, datetime

    from brainlayer.health_facts import _backup_floor_note
    from brainlayer.health_verdict import Facts, backup_facts, evaluate

    note = _backup_floor_note([receipt], lane["db_path"])
    verdict = evaluate(Facts(now=datetime.now(UTC), check_notes={"backup_local": note}))
    assert "fell from 100 to 1" in verdict.check("backup_local").note
    assert backup_facts([receipt]).local_verified_at is None


def prior(lane):
    return dict(
        db=str(lane["db_path"]),
        machine_id="test-machine",
        drive_folder="/".join(backup.default_drive_folder_parts("test-machine")),
        snapshot="2026-01-01.db.gz",
        backup_log_provenance="real",
        uploaded=True,
        verified=True,
        sentinel_snapshot_chunks=100,
    )


@pytest.mark.parametrize("count", [101, 100, 95, 90, 89, 1])
def test_real_sqlite_snapshot(local_lane, count, monkeypatch):
    import sqlite3

    lane = local_lane
    monkeypatch.setenv("BRAINLAYER_BACKUP_COMPRESSOR", "gzip")
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_METHOD", "vacuum")
    with sqlite3.connect(lane["db_path"]) as db:
        db.executemany("INSERT INTO chunks VALUES (?)", [(str(i),) for i in range(1, count)])
    _write(lane, [prior(lane)], keeper=False)
    if count < 90:
        from tests.test_backup_receipt_unreadable import _verified_raw_pair

        lane["staging_dir"].mkdir()
        raw = _verified_raw_pair(lane["staging_dir"])
        with pytest.raises(RuntimeError, match=rf"fell to {count},.*100 notes"):
            backup.run_backup(**lane, phase="snapshot")
        assert raw.exists()
        failed = json.loads(lane["log_path"].read_text().splitlines()[-1])
        assert failed["snapshot_floor"] == "failed" and Path(failed["snapshot"]).is_file()
        assert not any(r.get("local_verified") for r in backup._read_backup_receipts(lane["log_path"]))
    else:
        receipt = backup.run_backup(**lane, phase="snapshot")
        assert receipt["snapshot_floor"] == "passed" and receipt["local_verified"]
        assert receipt["sentinel_snapshot_chunks"] == count


@pytest.mark.parametrize(
    "other",
    [
        None,
        {"db": "elsewhere"},
        {"machine_id": "other"},
        {"drive_folder": "other"},
        {"backup_log_provenance": "pytest"},
        {"verified": False},
        {"drive_md5_match": False},
    ],
)
def test_first_run_logged(removal_lane, monkeypatch, other):
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    if other:
        _write(removal_lane, [prior(removal_lane) | other], keeper=False)
    backup.run_backup(**removal_lane, upload=False)
    receipt = json.loads(removal_lane["log_path"].read_text().splitlines()[-1])
    assert receipt["snapshot_floor"] == "first_run" and receipt["local_verified"]


@pytest.mark.parametrize("bad", [None, True, 0, -1, "100"])
def test_bad_count_fails_closed(removal_lane, monkeypatch, bad):
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    _write(removal_lane, [prior(removal_lane) | {"sentinel_snapshot_chunks": bad}], keeper=False)
    with pytest.raises(RuntimeError, match="no valid note count"):
        backup.run_backup(**removal_lane)


def test_damage_never_authorizes_retention(removal_lane, monkeypatch):
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    old = _old_receipt(removal_lane, sentinel_snapshot_chunks=100)
    _write(removal_lane, [old], keeper=False)
    with removal_lane["log_path"].open("a") as log:
        log.write("damaged\n")
    with pytest.raises(backup.BackupReceiptUnreadableError):
        backup.run_backup(**removal_lane)
    assert Path(old["snapshot"]).exists()


def test_explicit_override_logged_for_exact_drop(removal_lane, monkeypatch):
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    _write(removal_lane, [prior(removal_lane)], keeper=False)
    approval = "2026-10-26:100:1"
    monkeypatch.setenv("BRAINLAYER_BACKUP_ALLOW_NOTE_DROP", approval)
    result = backup.run_backup(**removal_lane)
    assert result["verified"] and result["note_drop_override"] == approval
    assert json.loads(removal_lane["log_path"].read_text().splitlines()[-1])["snapshot_floor"] == "overridden"
    with pytest.raises(RuntimeError, match="below 90%"):
        backup._check_snapshot_floor({}, 100, Path("2026-10-27.db.gz"), 1)


def test_pending_upload_cannot_rotate_or_replace_newer_good_backup(tmp_path, monkeypatch):
    from tests.test_backup_disk_gate_reclaimable import rotation_artifacts, save_rotation_rows

    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    log = tmp_path / "receipts.jsonl"
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(log))
    monkeypatch.setattr(backup, "get_db_path", lambda: tmp_path / "source.db")
    rows, _ = rotation_artifacts(tmp_path, monkeypatch)
    rows[0]["sentinel_snapshot_chunks"] = 100
    rows[1]["sentinel_snapshot_chunks"] = 1
    save_rotation_rows(tmp_path, rows)
    monkeypatch.setattr(backup, "build_drive_service", lambda: pytest.fail("unexpected Drive access"))
    assert backup._rotate_verified_archives_before_upload(tmp_path) == []
    with pytest.raises(RuntimeError, match="fell to 1,.*100 notes"):
        backup.run_backup(db_path=tmp_path / "source.db", staging_dir=tmp_path, log_path=log, phase="upload")
    assert all(Path(row["snapshot"]).exists() for row in rows)


def test_newest_snapshot_wins_over_late_upload_test_and_failure(removal_lane):
    good = prior(removal_lane)
    older = good | {"snapshot": "2025-12-30.db.gz", "sentinel_snapshot_chunks": 20}
    _write(
        removal_lane,
        [
            good,
            older,
            good | {"backup_log_provenance": "pytest", "sentinel_snapshot_chunks": 1},
            good | {"snapshot": "2026-01-02.db.gz", "verified": False},
        ],
        keeper=False,
    )
    assert backup._previous_verified_chunks(removal_lane["log_path"], good) == 100


def test_empty_journal_stays_damaged_after_failure_receipt(removal_lane, monkeypatch):
    monkeypatch.setenv(backup.BACKUP_LOG_PROVENANCE_ENV, "real")
    removal_lane["log_path"].touch()
    with pytest.raises(backup.BackupReceiptUnreadableError):
        backup.run_backup(**removal_lane)
    with pytest.raises(backup.BackupReceiptUnreadableError):
        backup.run_backup(**removal_lane)
