"""Real age, zstd and SQLite, with an in-memory Drive and disposable in-memory identities."""

import datetime as dt
import hashlib
import io
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brainlayer import backup_daily as backup
from brainlayer import backup_retention as retention
from brainlayer import maintenance_calendar, maintenance_upload_recovery
from tests.test_backup_retention import daily, receipt
from tests.test_backup_zstd import lane  # noqa: F401


def keypair():
    keygen = shutil.which("age-keygen")
    if not keygen or not shutil.which("age"):
        pytest.skip("age tools unavailable")
    identity = subprocess.run([keygen], capture_output=True, check=True).stdout
    public = subprocess.run([keygen, "-y"], input=identity, capture_output=True, check=True).stdout.strip()
    return identity, public


@pytest.fixture
def locked(lane, monkeypatch, tmp_path):  # noqa: F811
    db, stage = lane
    monkeypatch.setenv("BRAINLAYER_BACKUP_SNAPSHOT_METHOD", "vacuum")
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "on")
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK_IDENTITY", str(tmp_path / "identity"))
    recipients = tmp_path / "recipients"
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK_RECIPIENTS", str(recipients))
    secret, public = keypair()
    recovery, other = keypair()
    recipients.write_bytes(public + b"\n" + other + b"\n")
    # Never write secret bytes to pytest's in-checkout scratch. Test file policy separately.
    monkeypatch.setattr(backup.backup_lock, "identity_bytes", lambda path: secret)
    log = stage / "receipts"
    drive = {}
    posts = []
    service = Mock()
    monkeypatch.setattr(backup, "build_drive_service", lambda: service)
    monkeypatch.setattr(backup, "get_drive_credentials", lambda: SimpleNamespace(token="fixture"))
    monkeypatch.setattr(backup, "ensure_drive_folder_chain", lambda *a: "folder")
    monkeypatch.setattr(backup, "assert_drive_folder_owned_by_machine", lambda *a, **kw: None)
    monkeypatch.setattr(backup, "_download_drive_to_stream", lambda _, file_id, sink: sink.write(drive[file_id]))

    def metadata(name):
        return {
            "id": name,
            "name": name,
            "size": str(len(drive[name])),
            "md5Checksum": hashlib.md5(drive[name]).hexdigest(),
            "appProperties": {"brainlayer_machine": "test-machine"},
        }

    service.files().get.side_effect = lambda fileId, **kw: Mock(execute=lambda: metadata(fileId))

    def start(url, data, **kw):
        name = json.loads(data)["name"]
        posts.append(name)
        return Mock(headers={"Location": url.split("?")[0] + "?upload_id=" + name})

    def put(_, url, data, **kw):
        name = url.split("=")[-1]
        if not data:
            return Mock(status_code=308, headers={})
        drive[name] = data
        return Mock(status_code=200, json=lambda: metadata(name))

    monkeypatch.setattr(backup.requests, "post", start)
    monkeypatch.setattr(backup, "_drive_put_with_deadline", put)

    def run(day="2026-11-23", **kw):
        return backup.run_backup(db, stage, log_path=log, date_stamp=day, remove_local_after_upload=False, **kw)

    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(stage))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(log))
    plan = maintenance_calendar.calendar_steps("python", "cli", stage, dt.date(2026, 11, 23))

    def pending():
        return maintenance_upload_recovery.pending_upload_step(plan, stage)

    def recover():
        step, reservation, reason = pending()
        assert reason == "pending-upload"
        maintenance_upload_recovery.reserve_upload_attempt(reservation)
        with monkeypatch.context() as child:
            for key, value in step.env.items():
                child.setenv(key, value)
            return run(phase=step.env["BRAINLAYER_BACKUP_PHASE"])

    return SimpleNamespace(
        posts=posts,
        pending=pending,
        recover=recover,
        service=service,
        run=run,
        stage=stage,
        drive=drive,
        recipients=recipients,
        recovery=lambda: recovery,
        log=log,
        put=put,
    )


def test_lock_round_trip_and_key_snapshot(locked, monkeypatch):
    vacuum = backup.request_brainbar_vacuum_into

    def change(*a, **kw):
        locked.recipients.unlink()
        return vacuum(*a, **kw)

    monkeypatch.setattr(backup, "request_brainbar_vacuum_into", change)
    row = locked.run()
    assert row["verified"] and row["locked"] and row["drive_md5_match"]
    assert len(set(row["recipient_ids"])) == 2
    assert "age1" not in locked.log.read_text() and "AGE-SECRET" not in locked.log.read_text()
    name = "2026-11-23.db.zst.age"
    assert locked.drive == {name: (locked.stage / name).read_bytes()}
    assert list(locked.stage.glob("*.db*")) == [locked.stage / name]
    compressed = subprocess.run(
        ["age", "-d", "-i", "-", str(locked.stage / name)], input=locked.recovery(), capture_output=True, check=True
    ).stdout
    raw = subprocess.run(["zstd", "-dcq"], input=compressed, capture_output=True, check=True).stdout
    assert len(raw) == row["raw_size"] and hashlib.sha256(raw).hexdigest() == row["raw_sha256"]


@pytest.mark.parametrize("mode", ["", "ON", "oops", "wrong-key", "missing-tool", "duplicate", "malformed"])
def test_bad_config_stops_before_snapshot(locked, mode, monkeypatch):
    if mode == "wrong-key":
        locked.recipients.write_bytes(keypair()[1] + b"\n" + keypair()[1])
    elif mode == "missing-tool":
        monkeypatch.setattr(backup.backup_lock, "find_tool", lambda name: None)
    elif mode in {"duplicate", "malformed"}:
        first = locked.recipients.read_bytes().splitlines()[0]
        locked.recipients.write_bytes(first + b"\n" + (first if mode == "duplicate" else b"garbage"))
    else:
        monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", mode)
    vacuum = Mock(wraps=backup.request_brainbar_vacuum_into)
    monkeypatch.setattr(backup, "request_brainbar_vacuum_into", vacuum)
    with pytest.raises((ValueError, RuntimeError)):
        locked.run()
    vacuum.assert_not_called()
    assert not locked.drive and not list(locked.stage.glob("*.db*"))
    assert json.loads(locked.log.read_text().splitlines()[-1])["upload_state"] == "failed"


def test_recovery_skips_readable_file_after_switch(locked, monkeypatch, capsys):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "off")
    plain = Path(locked.run(phase="snapshot")["snapshot"])
    assert locked.pending()[1] is not None
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "on")
    assert locked.pending()[:2] == (None, None)
    message = capsys.readouterr().out
    assert plain.name in message and "readable" in message
    assert plain.exists() and not (locked.stage / "upload-recovery.json").exists()
    assert not locked.posts


def test_stalled_trial_owns_its_progress_and_error(locked, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial")
    upload = backup.upload_file_to_drive_raw

    def stall(path, *args, **kwargs):
        if "trial_stream" in kwargs:
            kwargs["progress_callback"](f"https://www.googleapis.com/upload/drive/v3/files?upload_id={path.name}", 2)
            raise backup.DriveUploadStalledError(bytes_confirmed=3, total_bytes=42, attempts=1)
        return upload(path, *args, **kwargs)

    monkeypatch.setattr(backup, "upload_file_to_drive_raw", stall)
    with pytest.raises(RuntimeError, match="stall"):
        locked.run("2026-11-22")
    rows = backup._read_backup_receipts(locked.log)
    row = rows[-1]
    primary = next(r for r in rows if r.get("uploaded") and "trial_copy" not in r)
    assert row["uploaded"] and not row["verified"] and row["drive_md5_match"]
    assert row.get("bytes_confirmed") == primary.get("bytes_confirmed")
    assert row.get("bytes_confirmed_at") == primary.get("bytes_confirmed_at")
    assert "error_code" not in row
    assert row["trial_copy"]["bytes_confirmed"] == 3
    assert row["trial_copy"]["error_code"] == "drive_upload_stalled"
    monkeypatch.setattr(backup, "upload_file_to_drive_raw", upload)
    assert locked.recover()["verified"]
    assert locked.posts == ["2026-11-22.db.zst.age"]


def test_maintenance_bad_lock_declines_reuse(locked, monkeypatch):
    from brainlayer import maintenance

    row = locked.run()
    config = SimpleNamespace(
        backup_log_path=locked.log,
        db_path=Path(row["db"]),
        now_fn=lambda: dt.datetime.now(dt.UTC),
        backup_reuse_max_age_hours=6,
    )
    load = Mock(wraps=backup.backup_lock.load)
    monkeypatch.setattr(backup.backup_lock, "load", load)
    assert maintenance._recent_verified_backup(config)["snapshot"] == row["snapshot"]
    load.assert_called_once()
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "invalid")
    assert maintenance._recent_verified_backup(config) is None


def test_switch_and_resume(locked, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "off")
    plain = locked.run(phase="snapshot")
    assert "locked" not in plain
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "on")
    assert locked.run(phase="upload")["upload_state"] == "nothing_pending"
    assert not locked.drive
    row = locked.run(phase="snapshot")
    assert row["locked"] and row["local_verified"]
    monkeypatch.setattr(backup, "_drive_put_with_deadline", Mock(side_effect=RuntimeError("interrupted")))
    with pytest.raises(RuntimeError, match="interrupted"):
        locked.run(phase="upload")
    assert not locked.drive and Path(row["snapshot"]).exists()
    assert json.loads(locked.log.read_text().splitlines()[-1])["upload_state"] == "failed"
    monkeypatch.setattr(backup, "_drive_put_with_deadline", locked.put)
    assert locked.run(phase="upload")["verified"]
    assert list(locked.drive) == ["2026-11-23.db.zst.age"]


@pytest.mark.parametrize("point", ["compress", "proof", "truncate"])
def test_interrupted_before_publication(locked, monkeypatch, point):
    module = backup.backup_lock
    encrypt = module.encrypt

    def interrupted(raw, output, *a, **kw):
        if point == "compress":
            output.write_bytes(b"unfinished")
            raise RuntimeError("stop")
        encrypt(raw, output, *a, **kw)
        if point == "proof":
            raise RuntimeError("stop")
        output.write_bytes(output.read_bytes()[:-1])

    monkeypatch.setattr(module, "encrypt", interrupted)
    with pytest.raises((ValueError, RuntimeError)):
        locked.run()
    assert not locked.drive and not list(locked.stage.glob("*.age"))
    assert not list(locked.stage.glob("brainlayer-backup-*"))
    assert json.loads(locked.log.read_text().splitlines()[-1])["upload_state"] == "failed"


def test_trial_only_sunday(locked, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial")
    row = locked.run("2026-11-22")
    assert row["verified"]
    assert set(retention.verified_drive_receipts([row])) == set(locked.drive)
    assert locked.run()["verified"]
    assert sorted(locked.drive) == ["2026-11-22.db.zst", "2026-11-22.db.zst.age", "2026-11-23.db.zst.age"]
    assert locked.drive["2026-11-22.db.zst"].startswith(b"\x28\xb5\x2f\xfd")
    assert not list(locked.stage.glob("*.zst"))


def test_same_date_siblings_use_one_slot():
    files = [daily(1), daily(2, suffix=".db.zst.age"), daily(3), daily(3, suffix=".db.zst.age")]
    names = {f["name"] for f in files}
    assert retention.local_keep_names(names, names, keep_latest=2) == names - {files[0]["name"]}
    selection = retention.drive_retention_report(
        files,
        machine_id="MacBook-Pro",
        folder_id="folder",
        as_of=dt.date(2026, 11, 4),
        rule=retention.DriveRetentionRule(2, 0),
        receipts=[receipt(f) for f in files],
    )
    assert selection["configured"]["would_remove"]["count"] == 1
    assert selection["configured"]["on_drive"]["count"] == 4


def test_guard_upload_rejects_replaced_inode_before_put(locked, monkeypatch):
    start = backup.requests.post

    def replace_after_proof(url, data, **kwargs):
        path = locked.stage / json.loads(data)["name"]
        other = path.with_suffix(".other")
        other.write_bytes(b"x" * path.stat().st_size)
        other.replace(path)
        return start(url, data, **kwargs)

    monkeypatch.setattr(backup.requests, "post", replace_after_proof)
    with pytest.raises(RuntimeError, match="Locked backup changed after proof"):
        locked.run()
    assert not locked.drive


@pytest.mark.parametrize("fault", ["short", "long", "exit"])
def test_guard_trial_stream_finishes_before_put(tmp_path, monkeypatch, fault):
    path = tmp_path / "fixture.age"
    path.touch()
    streams = iter([(b"abc", False), (b"abcd" if fault == "long" else b"abc", True)])

    @contextmanager
    def unlocked(source, identity):
        data, uploading = next(streams)
        yield io.BytesIO(data)
        if fault == "exit" and uploading:
            raise ValueError("age exit")

    monkeypatch.setattr(backup.backup_lock, "unlocked", unlocked)
    put = Mock(side_effect=AssertionError("sent unsafe bytes"))
    monkeypatch.setattr(backup, "_drive_put_with_deadline", put)
    monkeypatch.setattr(backup.requests, "post", lambda *a, **kw: Mock(headers={"Location": "fixture"}))
    with closing(backup.backup_lock.TrialStream(path, None)) as stream:
        if fault == "short":
            stream.stream = Mock(read=Mock(side_effect=[b"", AssertionError("retried past EOF")]))
            with pytest.raises(ValueError, match="Short weekly"):
                stream.read_at(1, 2)
        else:
            with pytest.raises(ValueError, match="Long weekly" if fault == "long" else "age exit"):
                backup.upload_file_to_drive_raw(
                    path, "folder", SimpleNamespace(token="fixture"), machine_id="fixture", trial_stream=stream
                )
    put.assert_not_called()


def test_guard_locked_vacuum_disables_raw_reclaim(locked, monkeypatch):
    monkeypatch.setattr(backup, "_probe_raw_reclamation", lambda path: (True, None))
    peaks = Mock(wraps=backup._backup_phase_peaks)
    monkeypatch.setattr(backup, "_backup_phase_peaks", peaks)
    assert locked.run(phase="snapshot")["local_verified"]
    assert peaks.called and all(not call.kwargs["reclaim_raw"] for call in peaks.call_args_list)


def test_guard_serialized_run_skips_unscoped_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv(backup.BACKUP_REUSE_VERIFIED_MAX_AGE_HOURS_ENV, "6")
    monkeypatch.setenv(backup.backup_lock.MODE, "on")
    monkeypatch.setattr(backup, "_recent_verified_backup_for_reuse", lambda *a, **kw: {"stale": True})

    @backup._serialized_backup_run
    def run(db_path, staging_dir):
        return {"ran": True}

    assert run(tmp_path / "fixture.db", tmp_path) == {"ran": True}


def test_guard_forecast_adds_overhead_to_plain_sample(tmp_path, monkeypatch):
    (tmp_path / "2026-11-01.db.zst").write_bytes(b"a" * 65537)
    monkeypatch.setenv(backup.backup_lock.MODE, "trial")
    assert backup._estimated_gzip_bytes(tmp_path, 1000000) == 65537 + 256 * 1024 + 32


def test_guard_monthly_selection_keeps_both_siblings():
    files = [daily(day, suffix=suffix) for day in (1, 2) for suffix in (".db.zst", ".db.zst.age")]
    for item in files[2:]:
        item["name"] = item["name"].replace("2026-11", "2026-12")
    report = retention.drive_retention_report(
        files,
        machine_id="MacBook-Pro",
        folder_id="folder",
        as_of=dt.date(2026, 12, 3),
        rule=retention.DriveRetentionRule(1, 1),
        receipts=[receipt(f) for f in files],
    )
    assert report["configured"]["kept_by_rule"]["count"] == 4


def test_guard_raw_stays_without_identity(tmp_path, monkeypatch):
    raw = tmp_path / "2026-11-22.db"
    raw.write_bytes(b"only readable copy")
    raw.with_suffix(".db.zst.age").write_bytes(b"locked")
    monkeypatch.setenv(backup.backup_lock.MODE, "off")
    with pytest.raises(ValueError, match="without a configured backup identity"):
        backup._remove_raw_with_verified_archive(tmp_path, raw)
    assert raw.read_bytes() == b"only readable copy"


def test_rotation_keeps_last_of_both_kinds(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    files = [daily(1), daily(2, suffix=".db.zst.age"), daily(3)]
    log = tmp_path / "receipts"
    for item in files:
        path = tmp_path / item["name"]
        path.write_bytes(b"fixture!")
        item["md5Checksum"] = backup._md5_file(path)
        backup._append_json_log(log, dict(receipt(item), snapshot=str(path)))
    removed = backup._sweep_verified_local_archives(
        log,
        tmp_path,
        {"machine_id": "MacBook-Pro", "db": "/fixture.db"},
        remove_local=True,
        live_files=files,
        folder_id="folder",
    )
    assert removed == [files[0]["name"]]
    assert all((tmp_path / item["name"]).exists() for item in files[1:])


def test_locked_readers_and_restore(locked, tmp_path):
    from brainlayer import health_check, observability_backup
    from brainlayer.eval.experiment_store import materialize_snapshot

    row = locked.run(phase="snapshot")
    archive = Path(row["snapshot"])
    assert backup._estimated_gzip_bytes(locked.stage, 0) == archive.stat().st_size
    assert health_check._jsonl_backup_attempt_time({"snapshot": str(archive)})
    assert archive.name in observability_backup._retained_stall_diagnostic({"retained_stalled_backups": [archive.name]})
    restored = materialize_snapshot(backup_gzip_path=archive, snapshot_db_path=tmp_path / "copy.db")
    with sqlite3.connect(f"file:{restored}?immutable=1", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT count(*) FROM chunks").fetchone() == (4,)
    with pytest.raises(FileExistsError):
        backup._decompress_archive_to(archive, restored)


def test_identity_permissions_and_links(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir(mode=0o700)
    path = folder / "identity"
    path.write_bytes(b"fixture only")
    path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        backup.backup_lock.identity_bytes(path)
    path.chmod(0o600)
    folder.chmod(0o755)
    with pytest.raises(ValueError, match="0700"):
        backup.backup_lock.identity_bytes(path)
    folder.chmod(0o700)
    (folder / ".git").mkdir()
    with pytest.raises(ValueError, match="repositories"):
        backup.backup_lock.identity_bytes(path)
    link = folder / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="links"):
        backup.backup_lock.identity_bytes(link)
    (folder / "other").hardlink_to(path)
    with pytest.raises(ValueError, match="links"):
        backup.backup_lock.identity_bytes(path)


def test_trial_interrupted_then_on_never_resumes_plain(locked, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial")

    def interrupted(_, url, **kw):
        if url.endswith(".zst"):
            raise RuntimeError("trial interrupted")
        return locked.put(_, url, **kw)

    monkeypatch.setattr(backup, "_drive_put_with_deadline", interrupted)
    with pytest.raises(RuntimeError, match="trial interrupted"):
        locked.run("2026-11-22")
    assert list(locked.drive) == ["2026-11-22.db.zst.age"]
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "on")
    assert locked.run("2026-11-22", phase="upload")["verified"]
    assert list(locked.drive) == ["2026-11-22.db.zst.age"]


def test_truncated_resume_never_uploads(locked):
    archive = Path(locked.run(phase="snapshot")["snapshot"])
    archive.write_bytes(archive.read_bytes()[:-16])
    assert locked.run(phase="upload")["upload_state"] == "nothing_pending"
    assert archive.exists() and not locked.drive
    assert json.loads(locked.log.read_text().splitlines()[-1])["upload_state"] == "abandoned"


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("target", ["locked", "trial"])
def test_wrong_drive_bytes_replaced_once(locked, monkeypatch, target, recover):
    day = "2026-11-22" if target == "trial" else "2026-11-23"
    plain = day + ".db.zst"
    encrypted = plain + ".age"
    damaged = plain if target == "trial" else encrypted
    if target == "trial":
        monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial")

    def corrupt(_, url, data, **kw):
        if url.endswith(damaged) and damaged not in locked.drive:
            data = data[:-1] + bytes([data[-1] ^ 1])
        return locked.put(_, url, data, **kw)

    monkeypatch.setattr(backup, "_drive_put_with_deadline", corrupt)
    assert not locked.run(day)["verified"]
    row = json.loads(locked.log.read_text().splitlines()[-1])
    assert row["upload_state"] == "failed" and not row["verified"]
    before = locked.posts.copy()
    assert before == ([encrypted, plain] if target == "trial" else [encrypted])
    repaired = locked.recover() if recover else locked.run(day)
    assert repaired["verified"] and locked.posts == before + [damaged]
    assert locked.drive[encrypted] == Path(row["snapshot"]).read_bytes()
    failed = row["trial_copy"] if target == "trial" else row
    assert failed["drive_md5_match"] is False and failed["verified"] is False
    if target == "trial":
        assert row["drive_md5_match"] is True and repaired["trial_copy"]["verified"]


def test_wrong_drive_bytes_do_not_release_trial_copy(locked, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial")

    def corrupt(_, url, data, **kw):
        return locked.put(_, url, data[:-1] + bytes([data[-1] ^ 1]), **kw)

    monkeypatch.setattr(backup, "_drive_put_with_deadline", corrupt)
    assert "MD5 mismatch" in locked.run("2026-11-22")["verification_error"]
    row = json.loads(locked.log.read_text().splitlines()[-1])
    assert row["upload_state"] == "failed" and not row["verified"]
    assert list(locked.drive) == ["2026-11-22.db.zst.age"]
    assert Path(row["snapshot"]).read_bytes() != next(iter(locked.drive.values()))
    monkeypatch.setattr(backup, "_drive_put_with_deadline", locked.put)
    assert locked.run("2026-11-22")["verified"]
    assert locked.posts == ["2026-11-22.db.zst.age"] * 2 + ["2026-11-22.db.zst"]


@pytest.mark.parametrize("trial", [False, True])
def test_second_mismatch_alarms_without_third_upload(locked, monkeypatch, trial):
    from brainlayer import job_alerts

    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "trial" if trial else "on")
    damaged = "2026-11-22.db.zst" + ("" if trial else ".age")
    alert = Mock()
    monkeypatch.setattr(job_alerts, "report", alert)

    def corrupt(_, url, data, **kw):
        if url.endswith(damaged):
            data = data[:-1] + bytes([data[-1] ^ 1])
        return locked.put(_, url, data, **kw)

    monkeypatch.setattr(backup, "_drive_put_with_deadline", corrupt)
    assert not locked.run("2026-11-22")["verified"]
    assert not locked.recover()["verified"]
    assert alert.call_args.args[0] == "backup-upload-abandoned"
    assert damaged in alert.call_args.args[1]
    assert not locked.run(phase="upload")["verified"]
    assert locked.posts.count(damaged) == 2


def test_missing_checksum_rechecks_without_replacing(locked, monkeypatch):
    get = locked.service.files().get
    original = get.side_effect

    def missing(**kwargs):
        metadata = original(**kwargs).execute()
        metadata.pop("md5Checksum")
        return Mock(execute=lambda: metadata)

    monkeypatch.setattr(get, "side_effect", missing)
    with pytest.raises(RuntimeError, match="missing MD5"):
        locked.run()
    row = json.loads(locked.log.read_text().splitlines()[-1])
    assert row["uploaded"] and not row["verified"] and "drive_md5_match" not in row
    monkeypatch.setattr(get, "side_effect", original)
    assert locked.recover()["verified"]
    assert len(locked.posts) == 1


def test_locked_clone_and_changed_keys(locked, monkeypatch):
    monkeypatch.setattr(backup.backup_clone, "supported", lambda *a: True)
    monkeypatch.setattr(backup.backup_clone, "host_reserve_bytes", lambda: 0)

    def copy(source, target, validate, **kw):
        with sqlite3.connect(source) as db:
            db.execute("VACUUM INTO ?", (str(target),))
        validate(target)
        return target.stat()

    monkeypatch.setattr(backup.backup_clone, "snapshot", copy)
    row = locked.run(phase="snapshot")
    assert row["snapshot_method"] == "apfs_clone" and row["local_verified"]
    assert not list(locked.stage.glob("*.db"))
    with locked.recipients.open("ab") as output:
        output.write(keypair()[1] + b"\n")
    monkeypatch.setenv("BRAINLAYER_BACKUP_UPLOAD_SNAPSHOT", Path(row["snapshot"]).name)
    with pytest.raises(RuntimeError, match="no longer pending"):
        locked.run(phase="upload")
    assert not locked.drive


def test_off_does_not_consult_keys_or_change_archive(lane, tmp_path, monkeypatch):  # noqa: F811
    db, stage = lane
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK_IDENTITY", str(tmp_path / "missing"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK_RECIPIENTS", str(tmp_path / "missing"))
    monkeypatch.delenv("BRAINLAYER_BACKUP_LOCK", raising=False)
    first = backup.run_backup(db, stage, upload=False)
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOCK", "off")
    second = backup.run_backup(db, tmp_path / "off", upload=False, log_path=tmp_path / "off.log")
    assert "locked" not in first and "recipient_ids" not in first
    assert first.keys() == second.keys()
    assert Path(first["snapshot"]).name == Path(second["snapshot"]).name
    assert Path(first["snapshot"]).read_bytes() == Path(second["snapshot"]).read_bytes()
