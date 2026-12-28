"""Exercise only the local retention sweep, with invented files and listing."""

import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    from brainlayer import chunk_origin_wipe

    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: Path.home())
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(tmp_path / "alerts.json"))
    from brainlayer import backup_daily as daily

    monkeypatch.setattr(daily, "_local_retention_keep", lambda: 1)
    monkeypatch.setattr(daily, "local_backup_date", lambda: dt.date(2030, 1, 3))
    return daily


@pytest.fixture
def archives(synthetic_account, tmp_path):
    daily = synthetic_account
    context = {"machine_id": "invented", "db": str(tmp_path / "unused.db")}
    log = tmp_path / "receipts.jsonl"
    older = tmp_path / "2030-01-01.db.gz"
    newer = tmp_path / "2030-01-02.db.gz"
    listing = []
    receipts = []
    for path, payload in ((older, b"older"), (newer, b"newer")):
        path.write_bytes(payload)
        digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
        item = {
            "id": path.stem,
            "name": path.name,
            "size": str(len(payload)),
            "md5Checksum": digest,
            "parents": ["folder"],
            "appProperties": {"brainlayer_machine": "invented"},
        }
        listing.append(item)
        receipts.append(
            {
                **context,
                "snapshot": str(path),
                "uploaded": True,
                "verified": True,
                "local_md5": digest,
                "drive_file": item,
                "local_verified": True,
                "local_integrity": "ok",
                "local_integrity_pragma": "integrity_check",
                "local_artifact": {
                    "path": str(path),
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                },
            }
        )

    def sweep(context=context, **options):
        log.write_text("".join(json.dumps(r) + "\n" for r in receipts))
        return daily._sweep_verified_local_archives(
            log,
            tmp_path,
            context,
            live_files=listing,
            folder_id="folder",
            remove_local=options.pop("remove_local", True),
            **options,
        )

    return older, newer, sweep, listing, receipts


@pytest.mark.parametrize("failure", ["damaged", "unreadable"])
def test_retained_failure_alert(archives, synthetic_account, tmp_path, monkeypatch, failure):
    from brainlayer import job_alerts

    older, newer, sweep, _, receipts = archives
    context = {key: receipts[0][key] for key in ("machine_id", "db")}
    if failure == "damaged":
        newer.write_bytes(b"Newer")
    else:
        original = synthetic_account._md5_file

        def read(path):
            if path == newer:
                raise OSError("fixture read failed")
            return original(path)

        monkeypatch.setattr(synthetic_account, "_md5_file", read)

    assert sweep(context=context) == []
    assert older.read_bytes() == b"older"
    assert newer.read_bytes() == (b"Newer" if failure == "damaged" else b"newer")
    alerts = job_alerts.active_alerts(tmp_path / "alerts.json")
    assert newer.name in alerts.get("backup-retention", "")
    assert context["local_retention_inventory"] == "unmeasurable"
    assert newer.name in context["retention_error"]


@pytest.mark.parametrize("before_upload", [False, True])
def test_same_size_damage_cannot_displace_intact_copy(archives, before_upload):
    older, newer, sweep, _, _ = archives
    newer.write_bytes(b"Newer")
    removed = sweep(before_upload=before_upload)
    assert older.exists()
    assert older.read_bytes() == b"older"
    assert newer.read_bytes() == b"Newer"
    assert removed == []


@pytest.mark.parametrize("before_upload", [False, True])
def test_healthy_rotation(archives, before_upload):
    older, newer, sweep, _, _ = archives
    assert sweep(before_upload=before_upload) == [older.name]
    assert not older.exists()
    assert newer.read_bytes() == b"newer"


@pytest.mark.parametrize("failure", ["read", "replace", "replace_after_check"])
def test_retained_proof_must_stay_current(archives, synthetic_account, monkeypatch, failure):
    older, newer, sweep, _, _ = archives
    original = synthetic_account._md5_file
    lstat = Path.lstat
    reads = []

    def replace():
        replacement = newer.with_name("replacement")
        replacement.write_bytes(b"other")
        replacement.replace(newer)

    def checked(path):
        reads.append(path)
        if path == newer and failure == "read":
            raise OSError("unreadable fixture")
        digest = original(path)
        if path == newer and failure == "replace":
            replace()
        return digest

    def after_check(path):
        info = lstat(path)
        if path == newer and newer in reads and failure == "replace_after_check" and path.read_bytes() == b"newer":
            replace()
        return info

    monkeypatch.setattr(synthetic_account, "_md5_file", checked)
    monkeypatch.setattr(Path, "lstat", after_check)
    assert sweep() == []
    assert reads.count(newer) == 1
    assert older.read_bytes() == b"older"
    if failure != "read":
        assert newer.read_bytes() == b"other"


@pytest.mark.parametrize("damage", [False, True])
def test_local_only_replacement_needs_intact_bytes_and_cannot_authorize_deletion(archives, damage):
    older, newer, sweep, listing, receipts = archives
    listing.pop()
    receipts[1].update(uploaded=False, verified=False)
    if damage:
        newer.write_bytes(b"Newer")
    assert sweep() == []
    assert sweep(before_upload=True) == ([] if damage else [older.name])
    assert older.exists() == damage
    assert newer.exists()


@pytest.mark.parametrize("barrier", ["opt_out", "pin", "no_live_copy", "minimum", "previous_failure", "within_limit"])
def test_no_retained_reads_without_possible_deletion(archives, synthetic_account, monkeypatch, barrier):
    older, newer, sweep, listing, _ = archives
    options = {}
    failed = set()
    if barrier == "opt_out":
        options["remove_local"] = False
    elif barrier == "pin":
        older.with_name(".weekly-backup-pin.json").write_text(
            json.dumps({"date": "2030-01-01", "snapshot": str(older)})
        )
    elif barrier == "no_live_copy":
        listing.pop(0)
    elif barrier == "minimum":
        options["minimum_reclaim_bytes"] = older.stat().st_blocks * 512 + 1
    elif barrier == "previous_failure":
        failed.add(("archive_rotation", str(older), *synthetic_account._file_proof_identity(older.lstat())))
    else:
        monkeypatch.setattr(synthetic_account, "_local_retention_keep", lambda: 2)
    original = synthetic_account._md5_file

    def checked(path):
        assert path == older and barrier == "minimum"
        return original(path)

    monkeypatch.setattr(synthetic_account, "_md5_file", checked)
    monkeypatch.setattr(synthetic_account, "_upload_identity", lambda path: pytest.fail("unnecessary SHA read"))
    assert sweep(before_upload=True, failed_proofs=failed, **options) == []
    assert older.exists() and newer.exists()
    if barrier == "minimum":
        assert failed
