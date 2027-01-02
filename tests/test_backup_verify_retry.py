"""Exercise completed-upload retries with a private journal and an in-memory remote."""

import gzip
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, monkeypatch, tmp_path):
    from brainlayer import chunk_origin_wipe

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: tmp_path / "account")


@pytest.fixture
def upload(synthetic_account, tmp_path, monkeypatch):
    from brainlayer import backup_daily as daily
    from brainlayer import job_alerts

    assert Path(daily.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/backup_daily.py"
    for name in (
        daily.BACKUP_FULL_VERIFY_ENV,
        daily.BACKUP_REUSE_VERIFIED_MAX_AGE_HOURS_ENV,
        "BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT",
        "BRAINLAYER_BACKUP_UPLOAD_SHA256",
    ):
        monkeypatch.delenv(name, raising=False)
    staging = tmp_path / "stage"
    staging.mkdir()
    archive = staging / "2026-12-27.db.gz"
    archive.write_bytes(gzip.compress(b"alpha", mtime=0))
    remote = SimpleNamespace(payload=gzip.compress(b"bravo", mtime=0), downloads=[])
    assert len(remote.payload) == archive.stat().st_size
    log = tmp_path / "journal"
    db = tmp_path / "source.db"
    metadata = {
        "id": "fixed",
        "parents": ["folder"],
        "md5Checksum": hashlib.md5(remote.payload).hexdigest(),
        "name": archive.name,
        "size": str(len(remote.payload)),
        "appProperties": {daily.DRIVE_MACHINE_PROPERTY: "unit"},
    }
    daily._append_json_log(
        log,
        dict(
            attempted_at="2026-12-27T08:00:00+00:00",
            snapshot_created_at="2026-12-27T08:00:00+00:00",
            db=str(db),
            machine_id="unit",
            drive_folder="unit",
            backup_log_provenance=daily._backup_log_provenance(),
            snapshot=str(archive),
            local_verified=True,
            local_artifact=daily._upload_identity(archive),
            raw_sha256=hashlib.sha256(b"alpha").hexdigest(),
            local_integrity="ok",
            local_integrity_pragma="integrity_check",
            sentinel_snapshot_chunks=1,
            uploaded=True,
            verified=False,
            drive_file=metadata,
            verification_pending=True,
        ),
    )
    service = Mock()
    remote.files = {"fixed": metadata}
    service.files.return_value.get.side_effect = lambda fileId, **kw: Mock(execute=lambda: remote.files[fileId])

    def download(service, *, file_id, sink):
        remote.downloads.append(file_id)
        if remote.payload is None:
            raise TimeoutError("synthetic download timeout")
        sink.write(remote.payload)

    monkeypatch.setattr(daily, "_download_drive_to_stream", download)
    monkeypatch.setattr(daily, "build_drive_service", lambda: service)
    monkeypatch.setattr(daily, "ensure_drive_folder_chain", lambda *args: "folder")
    monkeypatch.setattr(daily, "get_drive_credentials", lambda: pytest.fail("unexpected upload"))
    monkeypatch.setattr(daily.backup_sleep, "SleepTracker", lambda: None)
    monkeypatch.setattr(daily, "_cleanup_consumed_raw_remnants", lambda *args: [])
    monkeypatch.setattr(daily, "_cleanup_raw_snapshots", lambda *args: ([], []))
    monkeypatch.setattr(daily, "_weekly_pin_protection", lambda *args: (set(), None))
    monkeypatch.setattr(daily, "_reclaim_superseded_local", lambda *args: None)
    monkeypatch.setattr(daily, "_prune_owned_temps_after_verified", lambda *args: [])
    monkeypatch.setattr(daily, "_one_off_copies", lambda *args: [])
    remote.alerts = []
    monkeypatch.setattr(job_alerts, "report", lambda key, reason, **kw: reason and remote.alerts.append(reason))

    def run(day, journal=log):
        return daily.run_backup(
            db_path=db,
            staging_dir=staging,
            folder_parts=["unit"],
            machine_id="unit",
            log_path=journal,
            phase="upload",
            date_stamp=day,
            remove_local_after_upload=False,
        )

    return SimpleNamespace(
        run=run, remote=remote, archive=archive, log=log, rows=lambda: daily._read_backup_receipts(log)
    )


def test_failed_full_verification_survives_weekday_retry(upload):
    upload.remote.payload = None
    sunday = upload.run("2026-12-27")
    assert sunday["verification_mode"] == "full"
    assert "drive_md5_match" not in sunday and "synthetic download timeout" in sunday["verification_error"]
    assert sunday["verified"] is False
    assert upload.rows()[-1]["upload_state"] == "failed"
    assert upload.remote.downloads == ["fixed"]
    boundary = len(upload.rows())
    monday = upload.run("2026-12-28")
    assert monday["drive_file"]["id"] == sunday["drive_file"]["id"] == "fixed"
    assert monday["local_artifact"] == sunday["local_artifact"]
    assert upload.rows()[boundary]["verification_pending"] is True
    assert (monday["verified"], monday["verification_mode"], len(upload.remote.downloads)) == (False, "full", 2)
    assert "drive_md5_match" not in upload.rows()[-1]
    assert "synthetic download timeout" in monday["verification_error"]

    upload.remote.payload = upload.archive.read_bytes()
    matched = upload.run("2026-12-29")
    assert matched["verified"] is True and matched["drive_md5_match"] is True
    assert "full_verification_required" not in matched
    assert upload.remote.downloads == ["fixed"] * 3


def test_interrupted_retry_keeps_remote_proof_required(upload, tmp_path):
    from brainlayer import backup_daily as daily

    upload.remote.payload = None
    upload.run("2026-12-27")
    boundary = len(upload.rows())
    upload.run("2026-12-28")
    rows = upload.rows()
    pending = [i for i in range(boundary, len(rows)) if rows[i].get("verification_pending")]
    assert len(pending) == 2
    for index in pending:
        # Replay only the durable prefix left by interruption at this checkpoint.
        journal = tmp_path / f"prefix-{index}"
        for row in rows[: index + 1]:
            daily._append_json_log(journal, row)
        retry = upload.run("2026-12-29", journal)
        assert retry["verified"] is False and retry["verification_mode"] == "full"
        assert "drive_md5_match" not in retry and "synthetic download timeout" in retry["verification_error"]
    assert upload.remote.downloads == ["fixed"] * 4


def test_weekday_without_prior_failure_stays_quick(upload):
    upload.remote.payload = upload.archive.read_bytes()
    result = upload.run("2026-12-28")
    assert result["verified"] is True and result["verification_mode"] == "quick"
    assert not upload.remote.downloads


@pytest.fixture
def replacement(upload, monkeypatch):
    from brainlayer import backup_daily as daily

    remote = upload.remote
    remote.uploads = []
    remote.fail = False

    def send(path, folder, credentials, **kwargs):
        assert "resume_session_url" not in kwargs
        assert folder == "folder"
        remote.uploads.append(path.read_bytes())
        if remote.fail:
            raise RuntimeError("synthetic upload failure")
        remote.payload = getattr(remote, "damage", path.read_bytes())
        file_id = "fresh" if path == upload.archive else "newer"
        remote.files[file_id] = dict(
            remote.files["fixed"], id=file_id, name=path.name, md5Checksum=daily._md5_file(path)
        )
        return remote.files[file_id]

    monkeypatch.setattr(daily, "get_drive_credentials", object)
    monkeypatch.setattr(daily, "assert_drive_folder_owned_by_machine", lambda *a, **kw: None)
    monkeypatch.setattr(daily, "upload_file_to_drive_raw", send)
    monkeypatch.setattr(
        daily.backup_sleep, "SleepTracker", lambda: SimpleNamespace(tick=lambda **kw: {"sleep_intervals": []})
    )
    monkeypatch.setattr(daily.backup_sleep, "sleep_note", lambda *a, **kw: None)
    sunday = upload.run("2026-12-27")
    assert sunday["verification_mode"] == "full" and sunday["drive_md5_match"] is False
    assert sunday["verified"] is False and sunday["upload_state"] == "failed"
    return upload


def test_nightly_retry_replaces_bad_object_and_releases_old_local(replacement, monkeypatch):
    from brainlayer import backup_daily as daily
    from brainlayer.backup_retention import verified_drive_receipts

    upload = replacement
    remote = upload.remote
    original = upload.archive.read_bytes()
    monday = upload.archive.with_name("2026-12-28.db.gz")
    monday.write_bytes(original)
    remote.files["monday"] = dict(
        remote.files["fixed"], id="monday", name=monday.name, md5Checksum=daily._md5_file(monday)
    )
    daily._append_json_log(
        upload.log,
        dict(
            upload.rows()[0],
            snapshot=str(monday),
            attempted_at="2026-12-28T08:00:00+00:00",
            snapshot_created_at="2026-12-28T08:00:00+00:00",
            local_artifact=daily._upload_identity(monday),
            drive_file=remote.files["monday"],
        ),
    )
    current = upload.run("2026-12-28")
    assert current["verified"] and current["drive_file"]["id"] == "monday"
    retry = upload.run("2026-12-28")
    assert retry["snapshot"] == str(upload.archive)
    assert retry["verification_mode"] == "full"
    assert (retry["verified"], retry["drive_file"]["id"], remote.downloads) == (True, "fresh", ["fixed", "fresh"])
    assert remote.uploads == [original]
    assert set(verified_drive_receipts(upload.rows())) == {"monday", "fresh"}
    assert upload.run("2026-12-29")["upload_state"] == "nothing_pending"
    monkeypatch.setattr(daily, "_local_retention_keep", lambda: 1)
    monkeypatch.setattr(daily, "local_backup_date", lambda: daily.dt.date(2026, 12, 29))
    removed = daily._sweep_verified_local_archives(
        upload.log, monday.parent, retry, remove_local=True, live_files=list(remote.files.values()), folder_id="folder"
    )
    assert removed == [upload.archive.name]
    assert monday.exists() and not upload.archive.exists()


def test_failed_replacement_and_interrupted_journals_never_revive_bad_id(replacement, tmp_path):
    from brainlayer import backup_daily as daily

    upload = replacement
    upload.remote.fail = True
    # Even a stale session field must disappear before the first pending write.
    daily._append_json_log(upload.log, dict(upload.rows()[-1], resumable_upload={"folder_id": "obsolete"}))
    boundary = len(upload.rows())
    with pytest.raises(RuntimeError, match="synthetic upload failure"):
        upload.run("2026-12-28")
    rows = upload.rows()
    assert rows[boundary]["upload_state"] == "pending"
    assert rows[-1]["upload_state"] == "failed"
    for row in rows[boundary:]:
        assert not row["uploaded"] and not row["verified"] and row["drive_file"] is None
        assert "resumable_upload" not in row
    assert upload.archive.exists()
    upload.remote.fail = False
    journal = tmp_path / "interrupted"
    for row in rows[: boundary + 1]:
        daily._append_json_log(journal, row)
    for source in (journal, upload.log):
        retry = upload.run("2026-12-29", source)
        assert retry["verified"] and retry["drive_file"]["id"] == "fresh"
        assert retry["verification_mode"] == "full"
    assert upload.remote.downloads == ["fixed", "fresh", "fresh"]
    assert upload.remote.uploads == [upload.archive.read_bytes()] * 3
    rows = upload.rows()
    completed = next(
        i for i, row in enumerate(rows) if row.get("verification_pending") and row["drive_file"]["id"] == "fresh"
    )
    journal = tmp_path / "completed"
    for row in rows[: completed + 1]:
        daily._append_json_log(journal, row)
    resumed = upload.run("2026-12-30", journal)
    assert resumed["verified"] and resumed["drive_file"]["id"] == "fresh"
    assert len(upload.remote.uploads) == 3 and upload.remote.downloads == ["fixed", "fresh", "fresh", "fresh"]


def test_twice_damaged_replacement_retains_local_and_allows_new_upload(replacement):
    from brainlayer import backup_daily as daily

    upload = replacement
    remote = upload.remote
    remote.damage = remote.payload
    original = upload.archive.read_bytes()
    failed = upload.run("2026-12-28")
    assert failed["verified"] is False
    assert failed["drive_md5_match"] is False and failed["verification_mode"] == "full"
    assert upload.rows()[-1]["verified"] is False
    assert upload.run("2026-12-29")["upload_state"] == "nothing_pending"
    assert remote.uploads == [original]
    assert remote.downloads == ["fixed", "fresh"]
    del remote.damage
    newer = upload.archive.with_name("2026-12-29.db.gz")
    newer.write_bytes(gzip.compress(b"delta", mtime=0))
    daily._append_json_log(
        upload.log,
        dict(
            upload.rows()[0],
            snapshot=str(newer),
            snapshot_created_at="2026-12-29T08:00:00+00:00",
            local_artifact=daily._upload_identity(newer),
            raw_sha256=hashlib.sha256(b"delta").hexdigest(),
            uploaded=False,
            drive_file=None,
            verification_pending=False,
        ),
    )
    current = upload.run("2026-12-29")
    assert current["verified"] and current["verification_mode"] == "quick"
    assert upload.run("2026-12-30")["upload_state"] == "nothing_pending"
    assert remote.uploads == [original, newer.read_bytes()]
    assert upload.archive.read_bytes() == original
    assert len(remote.alerts) == 1 and upload.archive.name in remote.alerts[0]


def test_verified_full_receipt_missing_only_id_stays_quick(replacement, monkeypatch):
    from brainlayer import backup_daily as daily

    row = dict(
        replacement.rows()[0], verified=True, verification_mode="full", drive_file={}, verification_pending=False
    )
    daily._append_json_log(replacement.log, row)
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT", replacement.archive.name)
    result = replacement.run("2026-12-28")
    assert result["verified"] and result["verification_mode"] == "quick"
    assert replacement.remote.downloads == ["fixed"]


def test_changed_local_bytes_cannot_replace_bad_object(replacement):
    replacement.archive.write_bytes(gzip.compress(b"delta", mtime=0))
    assert replacement.run("2026-12-28")["upload_state"] == "nothing_pending"
    assert replacement.rows()[-1]["upload_state"] == "abandoned"
    assert not replacement.remote.uploads
