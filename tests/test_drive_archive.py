"""`brainlayer drive-archive`: fakes for Drive and the disk, temp dirs only, no network."""

from __future__ import annotations

import json
import os
import pwd
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from brainlayer import backup_daily, drive_archive
from brainlayer.drive_archive import DriveArchiveRefused
from tests._clock import patch_clock


@pytest.fixture
def zstd_available():
    """Skip only the tests that run the compressor, using the production resolver (honours the env override)."""
    try:
        return drive_archive._resolve_zstd()
    except (DriveArchiveRefused, ValueError) as exc:
        pytest.skip(f"zstd unavailable: {exc}")


GIB = 1024**3
OLD = time.time() - 30 * 86400
SESSION = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=abc123"
FOLDER = "Brain Drive/06_ARCHIVE/m4-purge"


def test_module_under_test_is_this_worktree():
    assert Path(drive_archive.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


# ---------------------------------------------------------------- fakes


class _Req:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class FakeFiles:
    def __init__(self, drive):
        self.d = drive

    def list(self, q, pageToken=None, **_kwargs):
        def run():
            if self.d.empty_first_page and pageToken is None:
                return {"files": [], "nextPageToken": "page-2"}  # Drive may page before the end
            name = re.search(r"name = '((?:[^'\\]|\\.)*)'", q).group(1).replace("\\'", "'")
            parent = re.search(r"'([^']+)' in parents", q)
            parent = parent.group(1) if parent else None
            want_folder = "mimeType" in q
            hits = [
                {"id": fid, "name": meta["name"], "size": meta.get("size")}
                for fid, meta in self.d.items.items()
                if meta["name"] == name
                and not meta.get("trashed")
                and (meta["folder"] == want_folder)
                and (parent is None or parent in meta["parents"])
            ]
            return {"files": hits}

        return _Req(run)

    def get(self, fileId, fields, **_kwargs):
        self.d.gets.append((fileId, fields))

        def run():
            for callback in self.d.before_get:
                callback()
            return dict(self.d.items[fileId])

        return _Req(run)

    def create(self, body, **_kwargs):
        def run():
            fid = f"folder-{len(self.d.items)}"
            self.d.items[fid] = {"name": body["name"], "folder": True, "parents": body.get("parents", [])}
            self.d.created.append(body["name"])
            return {"id": fid}

        return _Req(run)

    def delete(self, *a, **k):  # pragma: no cover - must never be called
        raise AssertionError("drive-archive must never delete on Drive")

    def update(self, *a, **k):  # pragma: no cover - must never be called
        raise AssertionError("drive-archive must never update or trash on Drive")

    def emptyTrash(self, *a, **k):  # pragma: no cover - must never be called
        raise AssertionError("drive-archive must never empty the Drive trash")


class FakeDrive:
    def __init__(self, roots=1):
        self.items: dict[str, dict] = {}
        self.gets: list = []
        self.created: list[str] = []
        self.empty_first_page = False
        self.before_get: list = []  # callbacks run inside the live files.get request
        for i in range(roots):
            self.items[f"root-{i}"] = {"name": "Brain Drive", "folder": True, "parents": ["my-drive"]}

    def files(self):
        return FakeFiles(self)

    def add_uploaded(self, fid, path: Path, folder_id: str, md5: str, **over):
        self.items[fid] = {
            "id": fid,
            "name": path.name,
            "size": str(path.stat().st_size),
            "md5Checksum": md5,
            "trashed": False,
            "parents": [folder_id],
            "folder": False,
            **over,
        }


# drive-archive calls orchestrator drive-offload's holds() through node. The suite uses this stand-in planner so
# it runs anywhere (CI has no orchestrator checkout); the real-planner tests below run orchestrator's own holds().
FAKE_PLANNER = r"""
export function holds(protect = []) {
  return (path, stat, content) => {
    if (/(^|\/)docs\.local\/protected-folder(\/|$)/.test(path)) return 'protected';
    if (path.split('/').pop() === 'held-by-rules.txt') return 'credential';
    return null;
  };
}
"""
PLANNER_ENV = "BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PLANNER"  # spelled out: pinned to the module below
PROTECT_ENV = "BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PROTECT"
NODE_ENV = "BRAINLAYER_DRIVE_ARCHIVE_NODE"
REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)  # the account's home, whatever the suite set HOME to
REAL_PLANNER = REAL_HOME / "Gits/orchestrator/scripts/drive-offload/planner.mjs"


@pytest.fixture(autouse=True)
def _drive_offload_planner(tmp_path_factory):
    # Its own MonkeyPatch: a test's `monkeypatch.undo()` must not drop the planner and fall back to a real checkout
    # (CI failed exactly that way: the retry after undo() looked for a real orchestrator checkout on the runner).
    folder = tmp_path_factory.mktemp("drive-offload")
    (folder / "planner.mjs").write_text(FAKE_PLANNER)
    (folder / "protect.txt").write_text("")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(PLANNER_ENV, str(folder / "planner.mjs"))
        patch.setenv(PROTECT_ENV, str(folder / "protect.txt"))
        yield


def _age(root: Path) -> None:
    for current, dirs, files in os.walk(root, topdown=False):
        for name in dirs + files:
            os.utime(Path(current) / name, (OLD, OLD), follow_symlinks=False)
    os.utime(root, (OLD, OLD), follow_symlinks=False)


def _plenty(_path):
    return 10_000 * GIB


@pytest.fixture
def home(tmp_path):
    return tmp_path / "home"


@pytest.fixture
def state(home):
    return home / ".local/share/brainlayer/drive-archive"


@pytest.fixture
def evidence(home, zstd_available):
    root = home / "Gits/demo-repo/docs.local/weave-2026-10"
    (root / "sub").mkdir(parents=True)
    (root / "a.md").write_text("alpha\n")
    (root / "sub/b.json").write_text('{"b": 1}\n')
    (root / "sub/link").symlink_to("../a.md")
    (root / "prod.env").write_text("SECRET=1\n")
    (root / "api_key.txt").write_text("k\n")
    (root / "sub/2026-11-30-PAGE-ANSWERS-x.md").write_text("answers\n")
    (root / "tokens").mkdir()
    (root / "tokens/inner.txt").write_text("t\n")
    _age(root)
    return root


def _pack(evidence, state, **kw):
    return drive_archive.pack(evidence, state_dir=state, disk_free_now=_plenty, **kw)


def _uploader_returning(drive: FakeDrive, md5: str, calls: list):
    def upload(file_path, folder_id, credentials, **kwargs):
        calls.append({"folder_id": folder_id, **kwargs})
        assert credentials.token == "tok"
        drive.add_uploaded("file-1", file_path, folder_id, md5)
        return {"id": "file-1", "name": file_path.name}

    return upload


def _creds():
    return SimpleNamespace(token="tok")


def _ledger(state):
    return [json.loads(line) for line in (state / "ledger.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- pack


def test_pack_excludes_secret_like_names_and_lists_them(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    assert archive == evidence.with_name("weave-2026-10.tar.zst")
    assert sorted(row["excluded"]) == ["api_key.txt", "prod.env", "sub/2026-11-30-PAGE-ANSWERS-x.md", "tokens"]
    listing = Path(row["listing"]).read_text().splitlines()
    assert "weave-2026-10/a.md" in listing
    assert not any("sub/link" in line for line in listing)  # drive-offload holds symlinks: never packed
    assert row["held"] == {"sub/link": "symlink"}
    assert not any("env" in line or "key" in line or "token" in line or "ANSWERS" in line for line in listing)
    sha_line = archive.with_name(archive.name + ".sha256").read_text()
    assert sha_line == f"{row['sha256']}  {archive.name}\n"
    # The held symlink is not in the archive at all (drive-offload never offloads a symlink).
    tar_path = archive.with_name("check.tar")
    subprocess.run([drive_archive._resolve_zstd(), "-q", "-d", "-o", str(tar_path), str(archive)], check=True)
    with tarfile.open(tar_path) as tar:
        assert "weave-2026-10/sub/link" not in tar.getnames()
        assert sorted(m.name for m in tar.getmembers() if m.isfile()) == [
            "weave-2026-10/a.md",
            "weave-2026-10/sub/b.json",
        ]


def test_pack_is_deterministic(evidence, state, tmp_path):
    first = _pack(evidence, state, out=tmp_path / "one.tar.zst")
    second = _pack(evidence, state, out=tmp_path / "two.tar.zst")
    assert first["sha256"] == second["sha256"]
    assert first["tree_fingerprint"] == second["tree_fingerprint"]


def test_pack_refused_when_disk_is_short(evidence, state):
    with pytest.raises(DriveArchiveRefused, match="25 GiB"):
        drive_archive.pack(evidence, state_dir=state, disk_free_now=lambda _p: 24 * GIB)
    assert not evidence.with_name("weave-2026-10.tar.zst").exists()
    assert _ledger(state)[-1]["status"] == "refused"


def test_pack_refused_for_recent_files_unless_allowed(evidence, state):
    (evidence / "sub/new.md").write_text("fresh\n")
    with pytest.raises(DriveArchiveRefused, match="14 days"):
        _pack(evidence, state)
    assert _pack(evidence, state, allow_recent=True)["status"] == "ok"


def test_pack_refuses_overwrite_and_symlinked_dir(evidence, state, tmp_path):
    _pack(evidence, state)
    with pytest.raises(DriveArchiveRefused, match="already exists"):
        _pack(evidence, state)
    link = tmp_path / "link-dir"
    link.symlink_to(evidence)
    with pytest.raises(DriveArchiveRefused, match="not a real directory"):
        _pack(link, state, out=tmp_path / "x.tar.zst")


# ---------------------------------------------------------------- upload


def test_upload_creates_missing_segments_under_unique_root(evidence, state):
    row = _pack(evidence, state)
    drive, calls = FakeDrive(), []
    result = drive_archive.upload(
        Path(row["archive"]),
        folder=FOLDER,
        state_dir=state,
        service=drive,
        credentials_loader=_creds,
        uploader=_uploader_returning(drive, row["md5"], calls),
        machine_id="test-mac",
    )
    assert drive.created == ["06_ARCHIVE", "m4-purge"]
    assert result["drive_id"] == "file-1" and result["status"] == "ok"
    assert calls[0]["resume_session_url"] is None


@pytest.mark.parametrize("roots,match", [(0, "does not exist"), (2, "ambiguous")])
def test_upload_refused_on_missing_or_duplicate_root(evidence, state, roots, match):
    row = _pack(evidence, state)
    drive = FakeDrive(roots=roots)
    with pytest.raises(DriveArchiveRefused, match=match):
        drive_archive.upload(
            Path(row["archive"]),
            folder=FOLDER,
            state_dir=state,
            service=drive,
            credentials_loader=_creds,
            uploader=lambda *a, **k: pytest.fail("must not upload"),
            machine_id="test-mac",
        )
    assert drive.created == []
    assert _ledger(state)[-1]["step"] == "upload" and _ledger(state)[-1]["status"] == "refused"


def test_upload_refused_when_same_name_already_on_drive(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()
    drive.add_uploaded("old", archive, "root-0", row["md5"])
    with pytest.raises(DriveArchiveRefused, match="duplicate"):
        drive_archive.upload(
            archive,
            folder="Brain Drive",
            state_dir=state,
            service=drive,
            credentials_loader=_creds,
            uploader=lambda *a, **k: pytest.fail("must not upload"),
            machine_id="test-mac",
        )


def test_upload_resumes_from_persisted_session_after_kill(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()

    def killed(file_path, folder_id, credentials, *, progress_callback, **kwargs):
        progress_callback(SESSION, 64)
        raise KeyboardInterrupt  # the process dies mid-upload

    with pytest.raises(KeyboardInterrupt):
        drive_archive.upload(
            archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
            uploader=killed, machine_id="test-mac",
        )  # fmt: skip
    saved = json.loads(next((state / "uploads").glob("*.json")).read_text())
    assert saved["session_url"] == SESSION and saved["bytes_confirmed"] == 64
    assert oct((state / "uploads" / next((state / "uploads").glob("*.json")).name).stat().st_mode & 0o777) == "0o600"

    calls: list = []
    result = drive_archive.upload(
        archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
        uploader=_uploader_returning(drive, row["md5"], calls), machine_id="test-mac",
    )  # fmt: skip
    assert calls[0]["resume_session_url"] == SESSION
    assert result["drive_id"] == "file-1"
    assert "session" not in json.dumps(_ledger(state)).lower().replace("session_url", "")


def test_upload_does_not_resume_a_changed_file(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()

    def killed(file_path, folder_id, credentials, *, progress_callback, **kwargs):
        progress_callback(SESSION, 64)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        drive_archive.upload(
            archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
            uploader=killed, machine_id="test-mac",
        )  # fmt: skip
    with archive.open("ab") as handle:
        handle.write(b"x")
    calls: list = []
    drive_archive.upload(
        archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
        uploader=_uploader_returning(drive, "md5", calls), machine_id="test-mac",
    )  # fmt: skip
    assert calls[0]["resume_session_url"] is None


def test_upload_stall_pauses_and_resumes_without_failing(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive, calls, slept = FakeDrive(), [], []
    good = _uploader_returning(drive, row["md5"], calls)

    def flaky(file_path, folder_id, credentials, **kwargs):
        if not calls:
            calls.append({"stalled": True, **kwargs})
            raise backup_daily.DriveUploadStalledError(
                bytes_confirmed=128, total_bytes=999, attempts=30, session_url=SESSION
            )
        return good(file_path, folder_id, credentials, **kwargs)

    result = drive_archive.upload(
        archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
        uploader=flaky, machine_id="test-mac", sleep=slept.append, round_pause_seconds=7,
    )  # fmt: skip
    assert result["status"] == "ok" and result["rounds"] == 2
    assert slept == [7]
    assert calls[1]["resume_session_url"] == SESSION


def test_real_uploader_rides_out_a_network_cut(evidence, state, monkeypatch):
    """The real upload_file_to_drive_raw: a dropped PUT probes, backs off, then completes."""
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()
    slept, puts = [], []

    class Resp:
        def __init__(self, status, headers=None, body=None):
            self.status_code, self.headers, self._body = status, headers or {}, body

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

    monkeypatch.setattr(backup_daily.requests, "post", lambda *a, **k: Resp(200, {"Location": SESSION}))

    def put(session, url, *, headers, data, deadline, **kwargs):
        puts.append(headers["Content-Range"])
        if len(puts) == 1:
            raise ConnectionError("network cut")
        if headers["Content-Range"].startswith("bytes */"):
            return Resp(308)
        drive.add_uploaded("file-1", archive, kwargs.get("folder_id", "x"), row["md5"])
        return Resp(200, body={"id": "file-1", "name": archive.name})

    monkeypatch.setattr(backup_daily, "_drive_put_with_deadline", put)
    monkeypatch.setattr(backup_daily, "_sleep", slept.append)
    result = drive_archive.upload(
        archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds, machine_id="test-mac"
    )
    assert result["status"] == "ok" and result["drive_id"] == "file-1"
    assert puts[1].startswith("bytes */") and len(slept) == 1


def test_upload_is_one_at_a_time(evidence, state):
    row = _pack(evidence, state)
    with drive_archive._upload_lock(state):
        with pytest.raises(DriveArchiveRefused, match="one at a time"):
            drive_archive.upload(
                Path(row["archive"]), folder=FOLDER, state_dir=state, service=FakeDrive(),
                credentials_loader=_creds, uploader=lambda *a, **k: pytest.fail("must not upload"),
                machine_id="test-mac",
            )  # fmt: skip


def test_refreshing_credentials_reload_before_expiry(monkeypatch):
    tokens = iter(["one", "two"])
    creds = drive_archive._RefreshingCredentials(lambda: SimpleNamespace(token=next(tokens)), max_age=60)
    now = [1000.0]
    patch_clock(monkeypatch, drive_archive, monotonic=lambda: now[0])
    assert creds.token == "one"
    now[0] += 30
    assert creds.token == "one"
    now[0] += 31
    assert creds.token == "two"


# ---------------------------------------------------------------- verify


def _uploaded(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()
    drive_archive.upload(
        archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
        uploader=_uploader_returning(drive, row["md5"], []), machine_id="test-mac",
    )  # fmt: skip
    return row, archive, drive


def test_verify_passes_and_records_verified_at(evidence, state):
    row, archive, drive = _uploaded(evidence, state)
    result = drive_archive.verify(archive, state_dir=state, service=drive)
    assert result["status"] == "ok" and result["verified_at"]
    assert drive.gets == [("file-1", "id,name,size,md5Checksum,trashed,parents")]


@pytest.mark.parametrize(
    "override,match",
    [
        ({"md5Checksum": "0" * 32}, "md5"),
        ({"size": "1"}, "size"),
        ({"trashed": True}, "trashed"),
        ({"parents": ["root-0"]}, "parents"),
        ({"name": "other.tar.zst"}, "name"),
    ],
)
def test_verify_fails_on_any_mismatch(evidence, state, override, match):
    row, archive, drive = _uploaded(evidence, state)
    drive.items["file-1"].update(override)
    with pytest.raises(DriveArchiveRefused, match=match):
        drive_archive.verify(archive, state_dir=state, service=drive)
    assert _ledger(state)[-1]["status"] == "failed" and _ledger(state)[-1]["verified_at"] is None


# ---------------------------------------------------------------- finalize


def test_finalize_removes_dir_and_archive_keeps_secrets_and_writes_stub(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    result = drive_archive.finalize(evidence, archive=archive, state_dir=state, service=drive, home=home)
    assert result["status"] == "ok" and result["removed_at"] and result["verified_at"]
    assert not archive.exists() and not archive.with_name(archive.name + ".sha256").exists()
    remaining = sorted(str(p.relative_to(evidence)) for p in evidence.rglob("*"))
    assert remaining == [
        "ARCHIVED.listing.txt",
        "ARCHIVED.md",
        "api_key.txt",
        "prod.env",
        "sub",
        "sub/2026-11-30-PAGE-ANSWERS-x.md",
        "sub/link",  # held by drive-offload's rules: symlinks stay local
        "tokens",
        "tokens/inner.txt",
    ]
    stub = (evidence / "ARCHIVED.md").read_text()
    for needle in ("file-1", row["sha256"], row["md5"], FOLDER, "Restore", "prod.env"):
        assert needle in stub
    assert len(drive.gets) == 1  # the live verify ran inside finalize


def test_finalize_refuses_without_a_passing_live_verify(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    drive.items["file-1"]["md5Checksum"] = "f" * 32
    with pytest.raises(DriveArchiveRefused, match="md5"):
        drive_archive.finalize(evidence, archive=archive, state_dir=state, service=drive, home=home)
    assert (evidence / "a.md").exists() and archive.exists() and not (evidence / "ARCHIVED.md").exists()


def test_finalize_refuses_without_ledger_rows(evidence, state, home):
    row = _pack(evidence, state)
    with pytest.raises(DriveArchiveRefused, match="no upload ledger row"):
        drive_archive.finalize(evidence, archive=Path(row["archive"]), state_dir=state, service=FakeDrive(), home=home)
    assert (evidence / "a.md").exists()


def test_finalize_refuses_outside_allowed_roots(state, home, tmp_path):
    outside = home / "Gits/demo-repo/src/thing"
    outside.mkdir(parents=True)
    with pytest.raises(DriveArchiveRefused, match="outside"):
        drive_archive.finalize(outside, archive=tmp_path / "x.tar.zst", state_dir=state, home=home)
    docs_root = home / "Gits/demo-repo/docs.local"
    with pytest.raises(DriveArchiveRefused, match="outside"):
        drive_archive.finalize(docs_root, archive=tmp_path / "x.tar.zst", state_dir=state, home=home)
    protected = docs_root / "handoffs"
    protected.mkdir(parents=True)
    with pytest.raises(DriveArchiveRefused, match="protected"):
        drive_archive.finalize(protected, archive=tmp_path / "x.tar.zst", state_dir=state, home=home)
    assert outside.exists() and protected.exists()


def test_finalize_refuses_a_symlinked_dir(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    link = evidence.with_name("linked")
    link.symlink_to(evidence)
    with pytest.raises(DriveArchiveRefused, match="symlink"):
        drive_archive.finalize(link, archive=archive, state_dir=state, service=drive, home=home)
    assert (evidence / "a.md").exists()


def test_finalize_refuses_when_dir_changed_after_pack(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    (evidence / "sub/late.md").write_text("late\n")
    with pytest.raises(DriveArchiveRefused, match="changed after pack"):
        drive_archive.finalize(evidence, archive=archive, state_dir=state, service=drive, home=home)
    assert (evidence / "a.md").exists() and archive.exists()


# ---------------------------------------------------------------- ledger and CLI


def test_every_step_writes_a_ledger_row(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    drive_archive.finalize(evidence, archive=archive, state_dir=state, service=drive, home=home)
    rows = _ledger(state)
    assert [r["step"] for r in rows] == ["pack", "upload", "verify", "finalize"]
    assert all(r["status"] == "ok" for r in rows)
    required = {"step", "local_path", "archive", "bytes", "sha256", "md5", "drive_folder", "drive_id",
                "uploaded_at", "verified_at", "removed_at"}  # fmt: skip
    assert all(required <= set(r) for r in rows)
    final = rows[-1]
    assert final["drive_id"] == "file-1" and final["sha256"] == row["sha256"] and final["removed_at"]


def test_cli_is_registered_and_prints_one_json_object(evidence, monkeypatch, home):
    from brainlayer.cli import app

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(drive_archive, "_default_disk_free_now", _plenty)
    runner = CliRunner()
    result = runner.invoke(app, ["drive-archive", "pack", str(evidence), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["step"] == "pack" and payload["status"] == "ok"
    refused = runner.invoke(app, ["drive-archive", "pack", str(evidence), "--json"])
    assert refused.exit_code == 2 and json.loads(refused.output)["status"] == "refused"
    plain = runner.invoke(app, ["drive-archive", "verify", str(evidence) + ".tar.zst"])
    assert plain.exit_code == 2 and plain.output.startswith("verify: REFUSED: no upload ledger row")
    assert (home / ".local/share/brainlayer/drive-archive/ledger.jsonl").exists()


# ---------------------------------------------------------------- fix round (Codex r1 R1-R3, CodeRabbit r1)


def _finalize(evidence, archive, state, drive, home):
    return drive_archive.finalize(evidence, archive=archive, state_dir=state, service=drive, home=home)


def test_r1_excluded_name_file_created_during_live_get_survives(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    late = evidence / "late.secret"
    drive.before_get.append(lambda: late.write_text("synthetic secret only\n"))
    result = _finalize(evidence, archive, state, drive, home)
    assert late.read_text() == "synthetic secret only\n"
    assert result["status"] == "partial" and "late.secret" in result["still_here"]
    assert "late.secret" in (evidence / "ARCHIVED.md").read_text()
    assert archive.exists()  # a PARTIAL keeps the local archive


def test_r1_root_replaced_by_symlink_during_live_get_deletes_nothing(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    outside = home / "outside-allowed-roots"
    outside.mkdir()
    victim = outside / "private.md"
    victim.write_text("never packed\n")
    original = evidence.with_name("original-evidence")

    def swap_root():
        evidence.rename(original)
        evidence.symlink_to(outside, target_is_directory=True)

    drive.before_get.append(swap_root)
    with pytest.raises(DriveArchiveRefused):
        _finalize(evidence, archive, state, drive, home)
    assert victim.read_text() == "never packed\n"
    assert sorted(p.name for p in outside.iterdir()) == ["private.md"]  # no stub outside the roots
    assert (original / "a.md").exists() and archive.exists()
    assert _ledger(state)[-1]["step"] == "finalize" and _ledger(state)[-1]["status"] == "refused"


def test_r1_file_added_after_pack_survives(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    late = evidence / "sub/late.md"
    drive.before_get.append(lambda: late.write_text("written during verify\n"))
    result = _finalize(evidence, archive, state, drive, home)
    assert late.read_text() == "written during verify\n"
    assert result["status"] == "partial" and result["still_here"] == ["sub/late.md"]
    assert not (evidence / "a.md").exists()  # archived, unchanged entries are still removed


def test_r2_same_size_edit_with_restored_mtime_is_not_deleted(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    target = evidence / "a.md"
    before = target.stat()
    target.write_text("omega\n")  # same length as "alpha\n"
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert drive_archive.scan_tree(evidence).fingerprint() == row["tree_fingerprint"]
    result = _finalize(evidence, archive, state, drive, home)
    assert target.read_text() == "omega\n"
    assert result["status"] == "partial" and result["still_here"] == ["a.md"]
    assert archive.exists()
    assert not (evidence / "sub/b.json").exists()


def test_r2_same_size_edit_during_live_get_is_not_deleted(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    target = evidence / "sub/b.json"

    def edit():
        before = target.stat()
        target.write_text('{"b": 2}\n')
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))

    drive.before_get.append(edit)
    result = _finalize(evidence, archive, state, drive, home)
    assert target.read_text() == '{"b": 2}\n' and result["status"] == "partial"


def test_r2_pack_fails_when_a_file_changes_while_it_is_read(evidence, state, monkeypatch):
    original_addfile = tarfile.TarFile.addfile

    def addfile(self, tarinfo, fileobj=None, **kwargs):
        result = original_addfile(self, tarinfo, fileobj, **kwargs)
        if tarinfo.name.endswith("/a.md"):
            path = evidence / "a.md"
            before = path.stat()
            path.write_text("omega\n")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return result

    monkeypatch.setattr(tarfile.TarFile, "addfile", addfile)
    with pytest.raises(DriveArchiveRefused, match="changed while it was being packed"):
        _pack(evidence, state)
    archive = evidence.with_name("weave-2026-10.tar.zst")
    assert not archive.exists() and not archive.with_name(archive.name + ".listing.txt").exists()


def test_pack_records_a_sha256_manifest_of_the_archived_bytes(evidence, state):
    row = _pack(evidence, state)
    manifest = json.loads(Path(row["manifest"]).read_text())
    by_rel = {entry["rel"]: entry for entry in manifest["entries"]}
    import hashlib

    assert by_rel["a.md"]["sha256"] == hashlib.sha256(b"alpha\n").hexdigest()
    assert "sub/link" not in by_rel and manifest["held"] == {"sub/link": "symlink"}
    assert {"ino", "size", "mtime_ns", "ctime_ns"} <= set(by_rel["a.md"])
    assert "prod.env" not in by_rel and "prod.env" in manifest["excluded"]


def test_r3_cli_upload_json_stdout_is_one_object_through_a_network_cut(evidence, state, monkeypatch, home):
    """The real Typer CLI and the real raw uploader with fake HTTP: progress and retry lines go to stderr."""
    from brainlayer.cli import app

    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()
    puts = []

    class Resp:
        def __init__(self, status, headers=None, body=None):
            self.status_code, self.headers, self._body = status, headers or {}, body

        def json(self):
            return self._body

        def raise_for_status(self):
            assert self.status_code < 400

    def put(session, url, *, headers, data, deadline, **kwargs):
        puts.append(headers["Content-Range"])
        if len(puts) == 1:
            raise ConnectionError("synthetic network cut")
        if headers["Content-Range"].startswith("bytes */"):
            return Resp(308)
        return Resp(200, body={"id": "file-1", "name": archive.name})

    monkeypatch.setattr(drive_archive, "default_state_dir", lambda *a: state)
    monkeypatch.setattr(backup_daily, "build_drive_service", lambda: drive)
    monkeypatch.setattr(backup_daily, "get_drive_credentials", _creds)
    monkeypatch.setattr(backup_daily, "resolve_machine_id", lambda: "test-mac")
    monkeypatch.setattr(backup_daily.requests, "post", lambda *a, **k: Resp(200, {"Location": SESSION}))
    monkeypatch.setattr(backup_daily, "_drive_put_with_deadline", put)
    monkeypatch.setattr(backup_daily, "_sleep", lambda _s: None)
    result = CliRunner().invoke(app, ["drive-archive", "upload", str(archive), "--folder", FOLDER, "--json"])
    assert result.exit_code == 0, result.output
    assert len(result.stdout.strip().splitlines()) == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok" and payload["drive_id"] == "file-1"
    assert "stalled" in result.stderr  # the uploader's retry line still reached the operator


def test_atomic_json_writers_never_share_a_staging_file(tmp_path, monkeypatch):
    target = tmp_path / "hash-cache.json"
    real_fsync, nested = os.fsync, []

    def fsync(fd):
        real_fsync(fd)
        if not nested:  # a second writer lands while the first is staged
            nested.append(True)
            drive_archive._atomic_write_json(target, {"writer": "b"})

    monkeypatch.setattr(drive_archive.os, "fsync", fsync)
    drive_archive._atomic_write_json(target, {"writer": "a"})
    assert json.loads(target.read_text()) in ({"writer": "a"}, {"writer": "b"})
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("sidecar", [".listing.txt", ".sha256"])
def test_pack_never_overwrites_an_existing_sidecar(evidence, state, sidecar):
    existing = evidence.with_name("weave-2026-10.tar.zst" + sidecar)
    existing.write_text("keep me\n")
    with pytest.raises(DriveArchiveRefused, match="already exists"):
        _pack(evidence, state)
    assert existing.read_text() == "keep me\n"
    assert not evidence.with_name("weave-2026-10.tar.zst").exists()


def test_pack_rolls_back_published_outputs_and_records_the_failure(evidence, state, monkeypatch):
    def broken(*_a, **_k):
        raise OSError("disk went away")

    monkeypatch.setattr(drive_archive, "local_hashes", broken)
    with pytest.raises(OSError):
        _pack(evidence, state)
    archive = evidence.with_name("weave-2026-10.tar.zst")
    for path in (
        archive,
        archive.with_name(archive.name + ".listing.txt"),
        archive.with_name(archive.name + ".sha256"),
    ):
        assert not path.exists()
    last = _ledger(state)[-1]
    assert last["step"] == "pack" and last["status"] == "failed" and "disk went away" in last["error"]
    monkeypatch.undo()
    assert _pack(evidence, state)["status"] == "ok"  # a retry is not blocked by half a pack


def test_upload_transport_failure_is_recorded_without_the_session_url(evidence, state):
    row = _pack(evidence, state)

    def cut(file_path, folder_id, credentials, *, progress_callback, **kwargs):
        progress_callback(SESSION, 64)
        raise ConnectionError(f"reset while talking to {SESSION}")

    with pytest.raises(ConnectionError):
        drive_archive.upload(
            Path(row["archive"]), folder=FOLDER, state_dir=state, service=FakeDrive(),
            credentials_loader=_creds, uploader=cut, machine_id="test-mac",
        )  # fmt: skip
    last = _ledger(state)[-1]
    assert last["step"] == "upload" and last["status"] == "failed"
    assert "abc123" not in last["error"] and "ConnectionError" in last["error"]


def test_upload_reads_every_drive_page_before_calling_a_name_unused(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()
    drive.empty_first_page = True
    drive.add_uploaded("old", archive, "root-0", row["md5"])
    with pytest.raises(DriveArchiveRefused, match="duplicate"):
        drive_archive.upload(
            archive, folder="Brain Drive", state_dir=state, service=drive, credentials_loader=_creds,
            uploader=lambda *a, **k: pytest.fail("must not upload"), machine_id="test-mac",
        )  # fmt: skip


def test_upload_does_not_record_success_when_the_archive_changed_during_the_round(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive = FakeDrive()

    def changing(file_path, folder_id, credentials, **kwargs):
        with file_path.open("ab") as handle:
            handle.write(b"x")
        drive.add_uploaded("file-1", file_path, folder_id, "md5")
        return {"id": "file-1", "name": file_path.name}

    with pytest.raises(DriveArchiveRefused, match="changed during upload"):
        drive_archive.upload(
            archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
            uploader=changing, machine_id="test-mac",
        )  # fmt: skip
    assert not [r for r in _ledger(state) if r["step"] == "upload" and r["status"] == "ok"]
    saved = json.loads(next((state / "uploads").glob("*.json")).read_text())
    assert saved["changed_upload"]["id"] == "file-1"  # kept for reconciliation


def test_upload_checks_for_a_duplicate_before_restarting_an_expired_session(evidence, state):
    row = _pack(evidence, state)
    archive = Path(row["archive"])
    drive, calls = FakeDrive(), []

    def expires(file_path, folder_id, credentials, **kwargs):
        calls.append(kwargs["resume_session_url"])
        drive.add_uploaded("sneaky", file_path, folder_id, row["md5"])  # the create landed after all
        raise backup_daily.DriveSessionExpiredError("gone")

    with pytest.raises(DriveArchiveRefused, match="duplicate"):
        drive_archive.upload(
            archive, folder=FOLDER, state_dir=state, service=drive, credentials_loader=_creds,
            uploader=expires, machine_id="test-mac",
        )  # fmt: skip
    assert len(calls) == 1


def test_stub_restore_commands_quote_names_with_spaces():
    text = drive_archive._stub_text(
        directory=Path("/x/Quarterly Notes"), archive=Path("/x/Quarterly Notes.tar.zst"), verified={}, excluded=[]
    )
    assert "shasum -a 256 'Quarterly Notes.tar.zst'" in text
    assert "zstd -d -c 'Quarterly Notes.tar.zst' | tar -x -f -" in text
    assert "<parent of this folder>" not in text


def test_finalize_refuses_when_the_archive_changes_during_verification(evidence, state, home, monkeypatch):
    """The archive is swapped after finalize hashed it and before verify does; Drive matches the new bytes."""
    import hashlib

    row, archive, drive = _uploaded(evidence, state)
    real_hashes, calls = drive_archive.local_hashes, []

    def hashes_then_swap(path, state_dir):
        result = real_hashes(path, state_dir)
        calls.append(path)
        if len(calls) == 1:
            archive.write_bytes(b"different bytes\n")
            drive.items["file-1"].update(
                md5Checksum=hashlib.md5(b"different bytes\n").hexdigest(),  # noqa: S324
                size=str(len(b"different bytes\n")),
            )
        return result

    monkeypatch.setattr(drive_archive, "local_hashes", hashes_then_swap)
    with pytest.raises(DriveArchiveRefused, match="sha256"):
        _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and archive.exists() and not (evidence / "ARCHIVED.md").exists()


def test_finalize_requires_the_restore_listing(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    Path(row["listing"]).unlink()
    with pytest.raises(DriveArchiveRefused, match="listing"):
        _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and archive.exists() and not drive.gets


def test_finalize_keeps_entries_pack_skipped(home, state, zstd_available):
    root = home / "Gits/demo-repo/docs.local/with-fifo"
    root.mkdir(parents=True)
    (root / "a.md").write_text("alpha\n")
    os.mkfifo(root / "pipe")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    assert row["skipped_special"] == ["pipe"]
    result = _finalize(root, archive, state, drive, home)
    assert result["status"] == "ok" and "pipe" in result["kept_in_place"]
    assert (root / "pipe").exists() and not (root / "a.md").exists() and not archive.exists()


def test_cli_finalize_partial_exits_1_with_one_json_object(evidence, state, home, monkeypatch):
    from brainlayer.cli import app

    row, archive, drive = _uploaded(evidence, state)
    before = (evidence / "a.md").stat()
    (evidence / "a.md").write_text("omega\n")
    os.utime(evidence / "a.md", ns=(before.st_atime_ns, before.st_mtime_ns))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(backup_daily, "build_drive_service", lambda: drive)
    result = CliRunner().invoke(app, ["drive-archive", "finalize", str(evidence), "--archive", str(archive), "--json"])
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial" and payload["still_here"] == ["a.md"]


# ---------------------------------------------------------------- final fix round (Codex r2 R2-1/R2-2, CR-R1..R7)

LATE = b"unique never archived evidence\n"
REAL_UNLINK, REAL_RENAME = os.unlink, os.rename


def _quarantine_name(row, rel):
    """The quarantine name finalize gives a manifest entry: its manifest index, zero-padded."""
    entries = json.loads(Path(row["manifest"]).read_text())["entries"]
    return f"{[e['rel'] for e in entries].index(rel):08d}"


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize("name", ["ARCHIVED.md", "ARCHIVED.listing.txt"])
def test_r2_1_a_late_file_at_a_stub_name_survives_byte_for_byte(evidence, state, home, name):
    row, archive, drive = _uploaded(evidence, state)
    late = evidence / name
    drive.before_get.append(lambda: late.write_bytes(LATE))  # arrives during the live files.get
    result = _finalize(evidence, archive, state, drive, home)
    assert late.read_bytes() == LATE
    assert result["status"] == "partial" and name in result["still_here"] and result["archive_kept"]
    assert archive.exists()
    stub = Path(result["stub"])
    assert stub.exists() and "unique never archived" not in stub.read_text()
    assert name in stub.read_text()  # the stub lists the late file under Still here
    if name == "ARCHIVED.md":
        assert stub.name != "ARCHIVED.md" and re.fullmatch(r"ARCHIVED\.[0-9a-f]{8}\.md", stub.name)
    else:
        assert re.fullmatch(r"ARCHIVED\.[0-9a-f]{8}\.listing\.txt", Path(result["listing_stub"]).name)


def test_r2_2_write_by_name_immediately_before_the_real_unlink_survives(evidence, state, home, monkeypatch):
    """Codex r2's probe: a wrapper writes fresh bytes to a.md, then forwards that exact real unlink call."""
    row, archive, drive = _uploaded(evidence, state)
    targets = {"a.md", _quarantine_name(row, "a.md")}

    def unlink(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None and path in targets:
            targets.clear()
            (evidence / "a.md").write_text("fresh bytes written at the unlink boundary\n")
        return REAL_UNLINK(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    result = _finalize(evidence, archive, state, drive, home)
    assert not targets, "the probe must have fired"
    assert (evidence / "a.md").read_text() == "fresh bytes written at the unlink boundary\n"
    assert result["status"] == "partial" and "a.md" in result["still_here"] and archive.exists()


def test_r2_2_write_into_the_inode_being_unlinked_is_written_back(evidence, state, home, monkeypatch):
    """Harsher than r2: the write goes through the very name being unlinked, just before the real unlink."""
    row, archive, drive = _uploaded(evidence, state)
    targets = {"a.md", _quarantine_name(row, "a.md")}

    def unlink(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None and path in targets:
            targets.clear()
            fd = os.open(path, os.O_WRONLY | os.O_APPEND, dir_fd=kwargs["dir_fd"])
            os.write(fd, b"appended at the unlink boundary\n")
            os.close(fd)
        return REAL_UNLINK(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    result = _finalize(evidence, archive, state, drive, home)
    assert not targets, "the probe must have fired"
    assert (evidence / "a.md").read_text() == "alpha\nappended at the unlink boundary\n"
    assert result["status"] == "partial" and "a.md" in result["still_here"] and archive.exists()


def test_r2_2_name_replaced_between_the_check_and_the_move_survives(evidence, state, home, monkeypatch):
    row, archive, drive = _uploaded(evidence, state)
    fired = []

    def replace_then(real):
        def call(src, *args, **kwargs):
            if src == "a.md" and not fired and (kwargs.get("dir_fd") or kwargs.get("src_dir_fd")) is not None:
                fired.append(True)
                swap = evidence / ".swap"
                swap.write_text("replacement written by another process\n")
                REAL_RENAME(swap, evidence / "a.md")  # an atomic save: a new inode under the old name
            return real(src, *args, **kwargs)

        return call

    monkeypatch.setattr(os, "unlink", replace_then(REAL_UNLINK))
    monkeypatch.setattr(os, "rename", replace_then(REAL_RENAME))
    result = _finalize(evidence, archive, state, drive, home)
    assert fired
    assert (evidence / "a.md").read_text() == "replacement written by another process\n"
    assert result["status"] == "partial" and "a.md" in result["still_here"] and archive.exists()
    assert not [p for p in evidence.iterdir() if p.name.startswith(".drive-archive-quarantine-")]


def test_r2_2_a_file_held_open_by_another_process_means_nothing_is_deleted(evidence, state, home):
    """Real lsof, real second process: it holds sub/b.json open while finalize runs."""
    import sys

    row, archive, drive = _uploaded(evidence, state)
    before = _tree(evidence)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys,time; f=open(sys.argv[1]); print('ready', flush=True); time.sleep(60)",
         str(evidence / "sub/b.json")],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "ready"
        result = _finalize(evidence, archive, state, drive, home)
    finally:
        holder.kill()
        holder.wait()
    assert result["status"] == "partial" and result["archive_kept"] and archive.exists()
    assert str(holder.pid) in result["preserved_reason"]
    assert set(before) <= set(_tree(evidence))  # every original entry is still there
    assert (evidence / "a.md").read_text() == "alpha\n" and (evidence / "sub/link").is_symlink()


def test_r2_2_when_exclusive_access_cannot_be_checked_nothing_is_deleted(evidence, state, home, monkeypatch):
    row, archive, drive = _uploaded(evidence, state)
    before = _tree(evidence)
    monkeypatch.setattr(drive_archive, "_lsof_binary", lambda: None)
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "partial" and "lsof is unavailable" in result["preserved_reason"]
    assert set(before) <= set(_tree(evidence)) and archive.exists()
    assert "exclusive access was not established" in Path(result["stub"]).read_text()


def test_r2_2_a_holder_appearing_after_the_moves_puts_everything_back(evidence, state, home, monkeypatch):
    row, archive, drive = _uploaded(evidence, state)
    before = _tree(evidence)
    answers = iter([None, "held open (or used as a working directory) by pid 4242"])
    monkeypatch.setattr(drive_archive, "_exclusive_access", lambda _d: next(answers))
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "partial" and "4242" in result["preserved_reason"]
    assert set(before) <= set(_tree(evidence)) and archive.exists()
    assert (evidence / "a.md").read_text() == "alpha\n" and os.readlink(evidence / "sub/link") == "../a.md"
    assert not [p for p in evidence.iterdir() if p.name.startswith(".drive-archive-quarantine-")]


def test_cr_r5_a_failed_unlink_then_a_retry_finishes_the_cleanup(evidence, state, home, monkeypatch):
    row, archive, drive = _uploaded(evidence, state)
    calls = []

    def unlink(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None:
            calls.append(path)
            if len(calls) == 2:
                raise OSError(5, "Input/output error")
        return REAL_UNLINK(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(OSError):
        _finalize(evidence, archive, state, drive, home)
    assert _ledger(state)[-1]["status"] == "failed" and archive.exists()
    stub_after_failure = (evidence / "ARCHIVED.md").read_text()
    monkeypatch.setattr(os, "unlink", REAL_UNLINK)

    result = _finalize(evidence, archive, state, drive, home)  # re-verifies Drive live, then resumes
    assert result["status"] == "ok" and result["resumed"] is True, result
    assert len(drive.gets) == 2
    assert not archive.exists() and not archive.with_name(archive.name + ".sha256").exists()
    assert _tree(evidence) == [
        "ARCHIVED.listing.txt",
        "ARCHIVED.md",
        "api_key.txt",
        "prod.env",
        "sub",
        "sub/2026-11-30-PAGE-ANSWERS-x.md",
        "sub/link",  # held by drive-offload's rules: symlinks stay local
        "tokens",
        "tokens/inner.txt",
    ]
    assert "IN PROGRESS" in stub_after_failure  # an interrupted run says so, and says how to resume
    assert "IN PROGRESS" not in (evidence / "ARCHIVED.md").read_text()
    assert not list((state / "cleanups").glob("*.json"))


CREDENTIAL_ERROR = (
    "401 Unauthorized: request had Authorization: Bearer x.y.z and access_token=ya29.SYNTHETICVALUE "
    "refresh_token=1//synthetic-refresh client_secret=GOCSPX-synthetic"
)
CREDENTIAL_PIECES = ("x.y.z", "ya29", "SYNTHETICVALUE", "synthetic-refresh", "GOCSPX", "access_token=")


def test_cr_r1_credentials_in_an_exception_never_reach_the_ledger_or_the_terminal(evidence, state, monkeypatch):
    from brainlayer.cli import app

    row = _pack(evidence, state)

    def leaky(*_a, **_k):
        raise RuntimeError(CREDENTIAL_ERROR)

    monkeypatch.setattr(drive_archive, "default_state_dir", lambda *a: state)
    monkeypatch.setattr(backup_daily, "build_drive_service", lambda: FakeDrive())
    monkeypatch.setattr(backup_daily, "get_drive_credentials", _creds)
    monkeypatch.setattr(backup_daily, "resolve_machine_id", lambda: "test-mac")
    monkeypatch.setattr(backup_daily, "upload_file_to_drive_raw", leaky)
    result = CliRunner().invoke(app, ["drive-archive", "upload", row["archive"], "--folder", FOLDER, "--json"])
    ledger_text = (state / "ledger.jsonl").read_text()
    for piece in CREDENTIAL_PIECES:
        assert piece not in ledger_text and piece not in result.stdout and piece not in result.stderr
    assert _ledger(state)[-1]["status"] == "failed"
    assert result.exit_code == 1
    payload = json.loads(result.stdout)  # exactly one JSON object, even for an operational error
    assert payload["status"] == "failed" and payload["error"].startswith("RuntimeError: 401 Unauthorized")


def test_cr_r1_safe_error_keeps_only_allowlisted_words():
    text = drive_archive._safe_error(ValueError(CREDENTIAL_ERROR))
    assert not any(piece in text for piece in CREDENTIAL_PIECES)
    assert text.startswith("ValueError: 401 Unauthorized: request had Authorization: [redacted]")
    assert "Bearer" not in text  # the word after a credential lead word is redacted too
    assert drive_archive._safe_error(OSError(28, "custom text with token=abc")) == (
        "OSError: [ENOSPC] No space left on device"
    )


@pytest.mark.parametrize(
    "message, secret_words",
    [
        ("access_token: abcdef", ("abcdef",)),  # a label glued to its colon, then a plain-word value
        ("access_token : abcdef", ("abcdef",)),  # the separator alone between label and value
        ("refresh token = abcdef", ("abcdef",)),
        ("password is correct horse battery staple", ("correct", "horse", "battery", "staple")),  # multi-word value
        ("cookie\nabcdef", ("abcdef",)),
    ],
)
def test_cr_r1_no_word_after_a_credential_label_survives(message, secret_words):
    text = drive_archive._safe_error(RuntimeError(message))
    assert not any(word in text for word in secret_words), text
    assert text.endswith("[redacted]")


def test_cr_r1_http_status_names_keep_the_diagnostic_readable():
    text = drive_archive._safe_error(RuntimeError("401 Unauthorized: request had invalid scope"))
    assert text == "RuntimeError: 401 Unauthorized: request had invalid scope"


def test_cr_r2_a_rollback_failure_keeps_the_original_error_and_the_ledger_row(evidence, state, monkeypatch):
    archive = evidence.with_name("weave-2026-10.tar.zst")
    listing = archive.with_name(archive.name + ".listing.txt")

    def broken(*_a, **_k):
        raise OSError("disk went away")

    def unlink(path, *args, **kwargs):
        if Path(path) == listing:
            raise PermissionError(13, "Permission denied")
        return REAL_UNLINK(path, *args, **kwargs)

    monkeypatch.setattr(drive_archive, "local_hashes", broken)
    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(OSError, match="disk went away"):
        _pack(evidence, state)
    last = _ledger(state)[-1]
    assert last["step"] == "pack" and last["status"] == "failed" and "disk went away" in last["error"]
    assert len(last["rollback_errors"]) == 1 and "EACCES" in last["rollback_errors"][0]
    assert not archive.exists()  # the outputs that could be rolled back were


def test_cr_r3_pack_rollback_never_deletes_an_output_another_process_replaced(evidence, state, monkeypatch):
    archive = evidence.with_name("weave-2026-10.tar.zst")
    listing = archive.with_name(archive.name + ".listing.txt")

    def replace_listing_then_fail(*_a, **_k):
        other = listing.with_name("other.tmp")
        other.write_text("another process's listing\n")
        REAL_RENAME(other, listing)
        raise OSError("disk went away")

    monkeypatch.setattr(drive_archive, "local_hashes", replace_listing_then_fail)
    with pytest.raises(OSError, match="disk went away"):
        _pack(evidence, state)
    assert listing.read_text() == "another process's listing\n"
    assert not archive.exists()
    assert _ledger(state)[-1]["rollback_kept_replaced"] == [str(listing)]


def test_cr_r7_new_state_directories_are_fsynced_into_their_parents(tmp_path, monkeypatch):
    synced = []
    real = drive_archive._fsync_dir
    monkeypatch.setattr(drive_archive, "_fsync_dir", lambda d: (synced.append(Path(d)), real(d)))
    target = tmp_path / "state" / "uploads" / "key.json"
    drive_archive._atomic_write_json(target, {"ok": True})
    assert tmp_path in synced  # the new state_dir's entry
    assert tmp_path / "state" in synced  # the new uploads/ entry
    assert tmp_path / "state" / "uploads" in synced  # the file's own entry


@pytest.mark.parametrize("which", ["upload_lock", "file_lock"])
def test_cr_r7_lock_paths_create_their_directories_durably(tmp_path, monkeypatch, which):
    synced = []
    real = drive_archive._fsync_dir
    monkeypatch.setattr(drive_archive, "_fsync_dir", lambda d: (synced.append(Path(d)), real(d)))
    state_dir = tmp_path / "state" / "drive-archive"
    lock = (
        drive_archive._upload_lock(state_dir)
        if which == "upload_lock"
        else drive_archive._file_lock(state_dir / "x.lock")
    )
    with lock:
        pass
    assert tmp_path in synced  # the new state/ entry
    assert tmp_path / "state" in synced  # the new drive-archive/ entry


# ---------------------------------------------------------------- hard links (found on the first real pass-2 folder)


@pytest.fixture
def linked(home, zstd_available):
    root = home / "Gits/demo-repo/docs.local/with-links"
    (root / "receipts").mkdir(parents=True)
    (root / "receipts/2026-10-30-run.json").write_text('{"run": 1}\n')
    os.link(root / "receipts/2026-10-30-run.json", root / "receipts/latest.json")  # one inode, two names
    (root / "solo.md").write_text("solo\n")
    _age(root)
    return root


def test_hard_linked_names_are_all_removed_after_a_verified_archive(linked, state, home):
    # tar stores the second name as a link entry with no data, and moving the first name into quarantine
    # changes the shared inode's ctime: before the fix the second name was kept as "changed after pack".
    row, archive, drive = _uploaded(linked, state)
    result = _finalize(linked, archive, state, drive, home)
    assert result["status"] == "ok", result.get("still_here")
    assert not (linked / "receipts/latest.json").exists()
    assert not (linked / "receipts/2026-10-30-run.json").exists()
    assert not (linked / "solo.md").exists() and not archive.exists()


def test_a_changed_hard_linked_inode_is_kept_under_every_name(linked, state, home):
    row, archive, drive = _uploaded(linked, state)
    target = linked / "receipts/2026-10-30-run.json"
    before = target.stat()
    fd = os.open(target, os.O_WRONLY)
    os.write(fd, b'{"run": 9}\n')  # same size, new bytes, mtime put back: only the re-hash can see it
    os.close(fd)
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    result = _finalize(linked, archive, state, drive, home)
    assert result["status"] == "partial"
    assert (linked / "receipts/latest.json").read_bytes() == b'{"run": 9}\n'
    assert target.read_bytes() == b'{"run": 9}\n'
    assert {"receipts/latest.json", "receipts/2026-10-30-run.json"} <= set(result["still_here"])
    assert archive.exists()


# ---------------------------------------------------------------- descriptors (found on a real 300k-directory folder)


def test_finalize_holds_descriptors_for_one_path_not_for_every_directory(home, state, zstd_available, monkeypatch):
    import resource

    root = home / "Gits/demo-repo/docs.local/many-dirs"
    for i in range(160):
        (root / f"d{i:03d}" / "inner").mkdir(parents=True)
        (root / f"d{i:03d}" / "inner" / "f.txt").write_text(f"{i}\n")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    monkeypatch.setattr(drive_archive, "_exclusive_access", lambda _d: None)  # no lsof child under the low cap
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    open_now = len(os.listdir("/dev/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (open_now + 64, hard))  # far fewer than 320 directories
    try:
        result = _finalize(root, archive, state, drive, home)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert result["status"] == "ok", result
    assert sorted(p.name for p in root.iterdir()) == ["ARCHIVED.listing.txt", "ARCHIVED.md"]
    assert not archive.exists()


def test_a_directory_replaced_after_the_check_is_still_left_alone(home, state, zstd_available):
    root = home / "Gits/demo-repo/docs.local/swap-dir"
    (root / "a" / "deep").mkdir(parents=True)
    (root / "a" / "deep" / "f.txt").write_text("archived\n")
    (root / "b").mkdir()
    (root / "b" / "g.txt").write_text("archived too\n")
    _age(root)
    row, archive, drive = _uploaded(root, state)

    def swap():  # during the live get: a/ becomes a different directory holding unarchived bytes
        os.rename(root / "a", root / "a.old")
        (root / "a" / "deep").mkdir(parents=True)
        (root / "a" / "deep" / "f.txt").write_text("NEW, never archived\n")

    drive.before_get.append(swap)
    result = _finalize(root, archive, state, drive, home)
    assert result["status"] == "partial"
    assert (root / "a" / "deep" / "f.txt").read_text() == "NEW, never archived\n"
    assert "a" in result["still_here"] or any(s.startswith("a/") for s in result["still_here"])
    assert not (root / "b" / "g.txt").exists()  # the untouched sibling is still cleaned


def test_a_subdirectory_replaced_by_a_symlink_is_reported_and_its_target_untouched(
    home, state, zstd_available, tmp_path
):
    root = home / "Gits/demo-repo/docs.local/swap-link"
    (root / "b").mkdir(parents=True)
    (root / "b" / "g.txt").write_text("archived\n")
    (root / "c.txt").write_text("archived\n")
    _age(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "g.txt").write_text("outside, never archived\n")
    row, archive, drive = _uploaded(root, state)

    def swap():  # during the live get: b/ becomes a symlink to a folder outside the roots
        os.rename(root / "b", root / "b.old")
        (root / "b").symlink_to(outside, target_is_directory=True)

    drive.before_get.append(swap)
    result = _finalize(root, archive, state, drive, home)  # O_NOFOLLOW gives ELOOP: reported, never raised
    assert result["status"] == "partial" and "b" in result["still_here"]
    assert (outside / "g.txt").read_text() == "outside, never archived\n"
    assert not (root / "c.txt").exists()


# ---------------------------------------------------------------- unmovable entries (found on a real folder with an immutable fixture)


def test_an_entry_in_a_read_only_directory_stays_and_the_rest_is_cleaned(home, state, zstd_available):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory write permission")
    root = home / "Gits/demo-repo/docs.local/read-only-dir"
    (root / "locked").mkdir(parents=True)
    (root / "locked" / "kept.txt").write_text("cannot be moved\n")
    (root / "free.txt").write_text("archived\n")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    os.chmod(root / "locked", 0o555)  # renaming out of it is EACCES
    try:
        result = _finalize(root, archive, state, drive, home)
    finally:
        os.chmod(root / "locked", 0o755)
    assert result["status"] == "partial" and "locked/kept.txt" in result["still_here"]
    assert (root / "locked" / "kept.txt").read_text() == "cannot be moved\n"
    assert not (root / "free.txt").exists() and archive.exists()


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="BSD file flags")
def test_an_immutable_file_stays_and_the_rest_is_cleaned(home, state, zstd_available):
    import stat as stat_module

    root = home / "Gits/demo-repo/docs.local/immutable"
    (root / "anchor").mkdir(parents=True)
    (root / "anchor" / "allowed_signers").write_text("locked\n")
    (root / "free.txt").write_text("archived\n")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    # The flag goes on the DIRECTORY, as on the real folder: a flagged file's own ctime would change and it
    # would be kept as "changed" before any move; a directory is checked by inode only, so this reaches
    # the rename out of it, which is EPERM.
    os.chflags(root / "anchor", stat_module.UF_IMMUTABLE)
    try:
        result = _finalize(root, archive, state, drive, home)
    finally:
        os.chflags(root / "anchor", 0)
    assert result["status"] == "partial" and "anchor/allowed_signers" in result["still_here"]
    assert (root / "anchor" / "allowed_signers").read_text() == "locked\n"
    assert not (root / "free.txt").exists()


# ---------------------------------------------------------------- live references (a real archive removed a file a
# live config named: ~/.golems/ratchet/installed-skills.json -> .../requirements-v2.json; every receipt then refused)


def _clean_git_env():
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def test_a_file_named_by_a_live_config_is_kept_in_place(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    config = home / ".golems/ratchet/installed-skills.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"requirements": str(evidence / "a.md")}))
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok", result
    assert (evidence / "a.md").read_text() == "alpha\n"  # kept: something live names it
    assert result["kept_referenced"] == {"a.md": [str(config)]}
    assert not (evidence / "sub/b.json").exists()  # everything nobody names is still cleaned
    assert "named by a live reference" in (evidence / "ARCHIVED.md").read_text()


def test_a_tilde_reference_to_a_subdirectory_keeps_its_files(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    agent = home / "Library/LaunchAgents/com.example.job.plist"
    agent.parent.mkdir(parents=True)
    agent.write_text("<string>~/Gits/demo-repo/docs.local/weave-2026-10/sub</string>\n")
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok", result
    assert (evidence / "sub/b.json").exists() and (evidence / "sub/link").is_symlink()
    assert not (evidence / "a.md").exists()


def test_a_symlink_into_the_folder_keeps_its_target(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    link = home / ".config/tool/current.json"
    link.parent.mkdir(parents=True)
    link.symlink_to(evidence / "sub/b.json")
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and (evidence / "sub/b.json").exists()
    assert result["kept_referenced"] == {"sub/b.json": [f"{link} (symlink)"]}


def test_a_tracked_file_in_a_repo_naming_a_path_keeps_it(evidence, state, home):
    repo = home / "Gits/other-repo"
    (repo / "runbooks").mkdir(parents=True)
    (repo / "runbooks/deploy.md").write_text(f"Follow `{evidence}/sub/b.json`.\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=_clean_git_env())
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and (evidence / "sub/b.json").exists()
    assert result["kept_referenced"] == {"sub/b.json": ["other-repo:runbooks/deploy.md"]}


def test_a_reference_to_the_folder_itself_refuses_before_any_change(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    config = home / ".config/tool/config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(f'data_dir = "{evidence}"\n')
    with pytest.raises(DriveArchiveRefused, match="itself is named by"):
        _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and not (evidence / "ARCHIVED.md").exists() and archive.exists()
    assert _ledger(state)[-1]["status"] == "refused"


def test_transcripts_and_longer_sibling_names_are_not_references(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    transcript = home / ".claude/projects/x/session.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(json.dumps({"text": f"I read {evidence}/a.md"}) + "\n")  # a mention, not a dependency
    sibling = home / ".config/tool/other.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text(json.dumps({"path": f"{evidence}-other/a.md"}))  # weave-2026-10-other is another folder
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and result["kept_referenced"] == {}
    assert not (evidence / "a.md").exists()


def test_paths_written_relative_to_gits_or_to_the_owning_repo_count(evidence, state, home):
    # A real skill named `orchestrator/docs.local/huddle/.../m1-skills-sync-PROCEDURE.r5f.md`: no ~/Gits prefix.
    other = home / "Gits/other-repo"
    (other / ".claude/skills/verify").mkdir(parents=True)
    (other / ".claude/skills/verify/SKILL.md").write_text("Diff against `demo-repo/docs.local/weave-2026-10/a.md`.\n")
    owner = home / "Gits/demo-repo"  # the folder's own repo: docs.local is ignored, its scripts are tracked
    (owner / "scripts").mkdir(parents=True)
    (owner / ".gitignore").write_text("docs.local/\n")
    (owner / "scripts/run.sh").write_text("cat docs.local/weave-2026-10/sub/b.json\n")
    for repo in (other, owner):
        for args in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "x"],
        ):
            subprocess.run(["git", "-C", str(repo), *args], check=True, env=_clean_git_env())
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok", result
    assert result["kept_referenced"] == {
        "a.md": ["other-repo:.claude/skills/verify/SKILL.md"],
        "sub/b.json": ["demo-repo:scripts/run.sh"],
    }
    assert (evidence / "a.md").exists() and (evidence / "sub/b.json").exists()


# ---------------------------------------------------------------- drive-offload hold rules, called (orc 30 Nov 17:35)

# The real rules protect everything under ~/.t3, a test's own folder in a T3 worktree included.
_UNDER_T3 = Path(__file__).resolve().is_relative_to(REAL_HOME / ".t3")
needs_real_planner = pytest.mark.skipif(
    _UNDER_T3 or not REAL_PLANNER.is_file(),
    reason="orchestrator drive-offload not checked out, or this checkout is under ~/.t3, which its rules protect",
)


@pytest.fixture
def real_planner(monkeypatch, tmp_path):
    # The real planner imports drive-filing's rollup from node's homedir(), and the suite isolates HOME: give only
    # the node child the account's real home (Path.home() in this process is untouched).
    wrapper = tmp_path / "node-with-real-home"
    wrapper.write_text(f'#!/bin/sh\nHOME="{REAL_HOME}" exec "{shutil.which("node")}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv(NODE_ENV, str(wrapper))
    monkeypatch.setenv(PLANNER_ENV, str(REAL_PLANNER))
    monkeypatch.delenv(PROTECT_ENV, raising=False)


@needs_real_planner
def test_real_holds_refuse_a_huddle_folder(home, state, zstd_available, real_planner):
    root = home / "Gits/demo-repo/docs.local/huddle"  # orchestrator drive-offload: docs.local/huddle is protected
    (root / "2026-10-26").mkdir(parents=True)
    (root / "2026-10-26/notes.md").write_text("held\n")
    _age(root)
    with pytest.raises(DriveArchiveRefused, match="held by drive-offload"):
        _pack(root, state, home=home)
    assert not root.with_name("huddle.tar.zst").exists()


@needs_real_planner
def test_real_holds_keep_a_credential_named_file_out_of_the_archive_and_in_place(evidence, state, home, real_planner):
    (evidence / ".netrc").write_text("machine example.com\n")  # not secret-like to drive-archive's own patterns
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    assert row["held"].get(".netrc") == "credential"
    assert not any(".netrc" in line for line in Path(row["listing"]).read_text().splitlines())
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and (evidence / ".netrc").read_text() == "machine example.com\n"
    assert ".netrc" in result["kept_held"]


@needs_real_planner
def test_real_holds_keep_a_file_with_credential_shaped_content(evidence, state, home, real_planner):
    header = "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5  # built at runtime: no key-shaped literal in source
    (evidence / "sub/notes.txt").write_text(f"{header}\nsynthetic\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    assert row["held"].get("sub/notes.txt") == "credential-content"
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and (evidence / "sub/notes.txt").exists()


def test_a_held_file_is_never_packed_or_removed(evidence, state, home):
    (evidence / "sub/held-by-rules.txt").write_text("held\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    assert row["held"]["sub/held-by-rules.txt"] == "credential"
    assert not any("held-by-rules" in line for line in Path(row["listing"]).read_text().splitlines())
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and (evidence / "sub/held-by-rules.txt").read_text() == "held\n"
    assert "held by orchestrator drive-offload" in (evidence / "ARCHIVED.md").read_text()


def test_a_folder_held_after_pack_is_refused_at_finalize(home, state, zstd_available, monkeypatch, tmp_path):
    root = home / "Gits/demo-repo/docs.local/later"
    root.mkdir(parents=True)
    (root / "a.md").write_text("alpha\n")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    stricter = tmp_path / "stricter.mjs"  # the rules changed after pack: now this folder is protected
    stricter.write_text(
        "export function holds() { return (path) => path.endsWith('/docs.local/later') ? 'protected' : null; }\n"
    )
    monkeypatch.setenv(PLANNER_ENV, str(stricter))
    with pytest.raises(DriveArchiveRefused, match="held by drive-offload"):
        _finalize(root, archive, state, drive, home)
    assert (root / "a.md").exists() and not (root / "ARCHIVED.md").exists()


def test_missing_hold_rules_refuse_before_anything_is_packed(evidence, state, monkeypatch, tmp_path):
    monkeypatch.setenv(PLANNER_ENV, str(tmp_path / "absent/planner.mjs"))
    with pytest.raises(DriveArchiveRefused, match="hold rules are not at"):
        _pack(evidence, state)
    assert not evidence.with_name("weave-2026-10.tar.zst").exists()


def test_the_hold_rule_settings_keep_their_names():
    assert (drive_archive.HOLDS_PLANNER_ENV, drive_archive.HOLDS_PROTECT_ENV, drive_archive.HOLDS_NODE_ENV) == (
        PLANNER_ENV,
        PROTECT_ENV,
        NODE_ENV,
    )


# ---------------------------------------------------------------- Codex review of 1749071b: six blocking findings


def _live_config(home, text):
    config = home / ".config/tool/settings.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text)
    return config


def test_a_resumed_finalize_applies_a_new_hold_to_bytes_already_in_quarantine(
    evidence, state, home, monkeypatch, tmp_path
):
    row, archive, drive = _uploaded(evidence, state)
    real_verify = drive_archive._verify_and_unlink
    monkeypatch.setattr(drive_archive, "_verify_and_unlink", lambda *a: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(OSError):
        _finalize(evidence, archive, state, drive, home)
    assert not (evidence / "a.md").exists()  # moved into quarantine, not yet deleted
    stricter = tmp_path / "stricter.mjs"
    stricter.write_text("export function holds() { return (p) => p.endsWith('/a.md') ? 'protected' : null; }\n")
    monkeypatch.setenv(PLANNER_ENV, str(stricter))
    monkeypatch.setattr(drive_archive, "_verify_and_unlink", real_verify)
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").read_text() == "alpha\n" and result["kept_held"].get("a.md") == "protected"


@pytest.mark.parametrize("name", ["file with spaces.txt", "file,part.txt", "notes (final).md"])
def test_a_named_file_with_spaces_or_commas_is_kept(evidence, state, home, name):
    target = evidence / name
    target.write_text("needed\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(target)}))
    result = _finalize(evidence, archive, state, drive, home)
    assert target.read_text() == "needed\n" and name in result["kept_referenced"]


def test_a_different_letter_case_names_the_same_file_on_this_volume(evidence, state, home):
    if not (evidence / "A.MD").exists():
        pytest.skip("case-sensitive volume: A.MD is a different name here")
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(evidence / "A.MD")}))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_named_empty_directory_is_kept(evidence, state, home):
    (evidence / "working-dir").mkdir()
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"cwd": str(evidence / "working-dir")}))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "working-dir").is_dir() and "working-dir" in result["kept_referenced"]


def test_a_big_config_is_read_whole(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"padding": "x" * (3 << 20), "path": str(evidence / "a.md")}))  # name past 3 MiB
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_linked_worktree_naming_a_file_keeps_it(evidence, state, home):
    main = home / "Gits/main-repo"
    main.mkdir(parents=True)
    (main / "run.sh").write_text("echo initial\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(main), *args], check=True, env=_clean_git_env())
    linked = main / ".worktrees/lane"  # nested, the fleet's layout
    subprocess.run(
        ["git", "-C", str(main), "worktree", "add", "-q", "--detach", str(linked)], check=True, env=_clean_git_env()
    )
    (linked / "run.sh").write_text(f"cat {evidence}/a.md\n")  # only the worktree's tracked file names it
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and result["kept_referenced"]["a.md"] == ["lane:run.sh"]


def test_a_name_that_is_not_utf8_is_held_without_asking_node(home):
    name = Path(os.fsdecode(b"/nonexistent/bad-\xff.txt"))
    assert drive_archive.drive_offload_holds([name], home) == {name: "error: name is not UTF-8"}


# ---------------------------------------------------------------- Codex re-check of 3822b827: four more spellings


@pytest.mark.parametrize("name", ['quote"name.txt', "single'name.txt", "back\\slash.txt", "café.txt"])
def test_a_json_escaped_name_is_kept(evidence, state, home, name):
    target = evidence / name
    target.write_text("dependency\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(target)}))  # json.dumps escapes quotes, backslashes and é
    result = _finalize(evidence, archive, state, drive, home)
    assert target.read_text() == "dependency\n" and name in result["kept_referenced"]


def test_a_path_with_every_slash_json_escaped_is_kept(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(evidence / "a.md")}).replace("/", "\\/"))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_url_keeps_both_names_it_could_mean(evidence, state, home):
    needed = evidence / "file name.txt"
    needed.write_text("needed URL target\n")
    (evidence / "file%20name.txt").write_text("a different file\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"url": needed.as_uri()}))  # file:///.../file%20name.txt
    result = _finalize(evidence, archive, state, drive, home)
    assert needed.exists() and {"file name.txt", "file%20name.txt"} <= set(result["kept_referenced"])


def test_a_unicode_case_alias_names_the_same_folder(home, state, zstd_available):
    root = home / "Gits/demo-repo/docs.local/café"
    root.mkdir(parents=True)
    (root / "a.md").write_text("alpha\n")
    if not (root.with_name("CAFÉ") / "a.md").exists():
        pytest.skip("case-sensitive volume: CAFÉ is a different folder here")
    _age(root)
    row, archive, drive = _uploaded(root, state)
    _live_config(home, json.dumps({"path": str(root.with_name("CAFÉ") / "a.md")}, ensure_ascii=False))
    result = _finalize(root, archive, state, drive, home)
    assert (root / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_linked_worktree_whose_path_holds_a_newline_is_scanned(evidence, state, home):
    main = home / "Gits/main-repo"
    main.mkdir(parents=True)
    (main / "run.sh").write_text("echo initial\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(main), *args], check=True, env=_clean_git_env())
    linked = home / "elsewhere/linked\nworktree"
    linked.parent.mkdir()
    subprocess.run(
        ["git", "-C", str(main), "worktree", "add", "-q", "--detach", str(linked)], check=True, env=_clean_git_env()
    )
    (linked / "run.sh").write_text(f"cat {evidence}/a.md\n")
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


# ---------------------------------------------------------------- Codex re-check 2 of d5396a32: four more


@pytest.mark.parametrize(
    "encode",
    [
        lambda text: text.replace("weave", "%77eave"),
        lambda text: text.replace("weave", "\\u0077eave"),
        lambda text: text.replace("docs.local", "docs%2Elocal"),
        lambda text: text.replace("docs.local", "docs\\u002elocal"),
    ],
    ids=["percent-folder", "json-folder", "percent-dot", "json-dot"],
)
def test_an_escaped_folder_name_or_dot_still_names_the_file(evidence, state, home, encode):
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, encode(json.dumps({"path": str(evidence / "a.md")})))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_fully_percent_encoded_file_url_names_the_file(evidence, state, home):
    row, archive, drive = _uploaded(evidence, state)
    encoded = "".join(f"%{byte:02X}" for byte in str(evidence / "a.md").lstrip("/").encode())
    _live_config(home, json.dumps({"url": f"file:///{encoded}"}))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


@pytest.mark.parametrize("where", ["folder", "file"])
def test_a_shell_line_continuation_inside_the_path_still_names_the_file(evidence, state, home, where):
    path = str(evidence / "a.md")
    split = path.replace("weave-2026-", "weave-2026-\\\n") if where == "folder" else path.replace("a.md", "a.\\\nmd")
    assert subprocess.run(["/bin/sh", "-c", f"cat {split}\n"], capture_output=True, check=True).stdout == b"alpha\n"
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, f"cat {split}\n")
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


def test_a_file_name_holding_a_newline_is_kept(evidence, state, home):
    target = evidence / "line\nbreak.txt"
    target.write_text("dependency\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(target)}))
    result = _finalize(evidence, archive, state, drive, home)
    assert target.exists() and "line\nbreak.txt" in result["kept_referenced"]


def test_a_longer_manifest_name_does_not_hide_the_one_a_json_string_names(evidence, state, home):
    (evidence / 'a.md", "other": "x').write_text("a different file\n")
    _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(evidence / "a.md"), "other": "x"}))
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]


@pytest.mark.parametrize("where", ["filename", "unrelated-value"])
def test_a_json_escaped_emoji_neither_crashes_nor_hides_the_file(evidence, state, home, where):
    target = evidence / ("face-\U0001f600.txt" if where == "filename" else "a.md")
    if where == "filename":
        target.write_text("dependency\n")
        _age(evidence)
    row, archive, drive = _uploaded(evidence, state)
    _live_config(home, json.dumps({"path": str(target), "label": "\U0001f600"}))  # a surrogate pair in JSON
    result = _finalize(evidence, archive, state, drive, home)
    assert target.exists() and target.name in result["kept_referenced"]


# ---------------------------------------------------------------- what is not configuration text (measured on the M4)


def test_binary_stores_and_append_only_logs_are_not_references(evidence, state, home):
    # Codex's SQLite history named every folder ever discussed: counted as references, it refused almost every archive.
    db = home / ".codex/thread_history_1.sqlite"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"SQLite format 3\x00" + json.dumps({"cwd": str(evidence)}).encode())  # NUL in the first 8 KiB
    log = home / ".claude/hooks/stop-advisories.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"message": f"looked at {evidence}/a.md"}) + "\n")
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert result["status"] == "ok" and result["kept_referenced"] == {}
    assert not (evidence / "a.md").exists()


def test_a_hook_script_beside_a_log_still_counts(evidence, state, home):
    hook = home / ".claude/hooks/check.sh"
    hook.parent.mkdir(parents=True)
    hook.write_text(f"cat {evidence}/a.md\n")
    row, archive, drive = _uploaded(evidence, state)
    result = _finalize(evidence, archive, state, drive, home)
    assert (evidence / "a.md").exists() and "a.md" in result["kept_referenced"]
