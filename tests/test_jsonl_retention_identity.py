"""Exercise nightly retention with metadata only. No archive is built or uploaded."""

import json
from unittest.mock import Mock

import pytest

from brainlayer import backup_sources
from brainlayer import jsonl_backup as backup


@pytest.mark.parametrize(
    ("survivor", "same_name", "interrupt"),
    [("B", True, False), ("A", True, False), ("B", False, False), ("B", True, True)],
)
def test_retention_uses_drive_identity(tmp_path, monkeypatch, survivor, same_name, interrupt):
    name = "claude-jsonl-2026-01-02.tar.gz"
    old_name = name if same_name else "claude-jsonl-2026-01-01.tar.gz"
    old = {"id": "A", "name": old_name, "md5Checksum": "a" * 32}
    newer = [
        {"id": str(day), "name": f"claude-jsonl-2026-03-{day:02}.tar.gz", "md5Checksum": "c" * 32}
        for day in range(1, 30)
    ]
    state_path = tmp_path / "state.json"
    prior = {"archive": old_name, "archive_id": "A", "archive_md5": old["md5Checksum"]}
    state_path.write_text(json.dumps({"files": {"old.jsonl": prior}, "drive_archives": {old_name: prior}}))
    root = tmp_path / "inputs"
    root.mkdir()
    source = root / "new.jsonl"
    source.write_text("{}\n")
    placeholder = tmp_path / name
    placeholder.touch()
    new = {"id": "B", "name": name, "md5Checksum": backup._md5_file(placeholder)}
    pair = [new, old] if survivor == "B" else [old, new]
    service = Mock()
    files = service.files.return_value
    last = [{"id": "X", "name": "claude-jsonl-2025-12-31.tar.gz", "md5Checksum": "d" * 32}] if interrupt else []
    files.list.return_value.execute.side_effect = [{"files": newer + [old] + last}, {"files": newer + pair + last}]
    pending_listings = []

    def trash():
        pending = json.loads(state_path.read_text())
        assert pending["local_retention_revoke_pending"] is True
        assert pending["drive_archives"] == {}
        if interrupt:
            pending_listings.append(pending["drive_listing"])
        if files.update.call_args.kwargs["fileId"] == "X":
            raise RuntimeError("lost trash response")

    files.update.return_value.execute.side_effect = trash
    monkeypatch.setattr(backup, "_retention_enabled", lambda: True)
    monkeypatch.setattr(backup, "_forever_enabled", lambda: False)
    monkeypatch.setattr(backup, "_new_bundle", lambda changed, *a, **kw: backup._Bundle(placeholder, changed))
    monkeypatch.setattr(backup, "verify_jsonl_bundle", Mock(return_value={"verified": True}))
    monkeypatch.setattr(backup.backup_daily, "resolve_machine_id", lambda: "synthetic")
    monkeypatch.setattr(backup.backup_daily, "get_drive_credentials", object)
    monkeypatch.setattr(backup.backup_daily, "build_drive_service", lambda: service)
    monkeypatch.setattr(backup.backup_daily, "ensure_drive_folder_chain", Mock(return_value="folder"))
    monkeypatch.setattr(backup.backup_daily, "upload_file_to_drive_raw", Mock(return_value=new))
    monkeypatch.setattr(backup.backup_daily, "verify_drive_upload", Mock())

    def run():
        return backup.run_backup(
            source_roots=[root],
            state_path=state_path,
            staging_dir=tmp_path / "staging",
            log_path=tmp_path / "log",
            queue_dir=tmp_path / "queue",
            date_stamp="2026-01-02",
            now=source.stat().st_mtime + 3600,
        )

    if interrupt:
        with pytest.raises(RuntimeError, match="lost trash response"):
            run()
        state = json.loads(state_path.read_text())
        assert state["local_retention_revoke_pending"] is True
        assert state["drive_archives"] == {}
        assert [call.kwargs["fileId"] for call in files.update.call_args_list] == ["A", "X"]
        # Old rows without a receipt can still prove coverage by id and checksum alone.
        listing = state["drive_listing"]
        assert not backup_sources.archive_holds(prior, {}, listing)
        assert backup_sources.archive_holds(state["files"][str(source)], {}, listing)
        assert listing == {item["id"]: item["md5Checksum"] for item in newer + [new]}
        assert pending_listings == [listing, listing]
        return

    result = run()
    files.update.assert_called_once_with(fileId=pair[1]["id"], body={"trashed": True}, supportsAllDrives=True)
    assert result["retention_deleted"] == [pair[1]["name"]]
    state = json.loads(state_path.read_text())
    assert state["local_retention_revoke_pending"] is False
    receipts, listing = state["drive_archives"], state["drive_listing"]
    covered = {path for path, entry in state["files"].items() if backup_sources.archive_holds(entry, receipts, listing)}
    assert covered == ({str(source)} if survivor == "B" else {"old.jsonl"})
    assert listing == {item["id"]: item["md5Checksum"] for item in newer + [pair[0]]}
    if survivor == "B":
        assert receipts[name]["archive_id"] == "B"
        assert receipts[name]["verified"] is True
        assert set(receipts) == {name}
    else:
        assert receipts == {}
