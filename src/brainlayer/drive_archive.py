"""A thin, safe big-file path to Brain Drive: pack, upload, verify, finalize.

Every Drive call reuses the backup uploader's machinery in ``backup_daily``: the resumable,
stall-retrying ``upload_file_to_drive_raw``, the never-creating ``_find_drive_folder_ids``, and
the BrainLayer-owned credentials. Nothing here trashes, deletes, moves or updates a Drive file;
the only Drive writes are creating missing folders below an existing root and one upload.

Local removal happens only in ``finalize``, after a LIVE verification in the same process, and
never touches the secret-like files that ``pack`` excluded.
"""

from __future__ import annotations

import datetime as dt
import errno
import fcntl
import fnmatch
import hashlib
import json
import os
import stat
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import backup_daily

GIB = 1024**3
PACK_FREE_MARGIN_BYTES = 25 * GIB
RECENT_DAYS = 14
SECRET_NAME_PATTERNS = ("*.env", "*key*", "*token*", "*secret*", "config.local.json", "*page-answers*")
PROTECTED_DIR_NAMES = frozenset(
    {
        "handoffs",
        "collab",
        "plans",
        "briefs",
        "reports",
        "scratch",
        "grokbot",
        "shadow-orc-2",
        "from-worktrees",
    }
)
STUB_NAME = "ARCHIVED.md"
STUB_LISTING_NAME = "ARCHIVED.listing.txt"
ZSTD_PATH_ENV = "BRAINLAYER_DRIVE_ARCHIVE_ZSTD_PATH"
DEFAULT_UPLOAD_ROUNDS = 6
DEFAULT_ROUND_PAUSE_SECONDS = 120.0
DEFAULT_ROUND_DEADLINE_SECONDS = 24 * 60 * 60
CREDENTIAL_MAX_AGE_SECONDS = 40 * 60
_SYSTEM_TEMP_ROOTS = ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")


class DriveArchiveRefused(RuntimeError):
    """A safety rule refused the step; nothing was changed."""


@dataclass(frozen=True)
class ArchivePaths:
    archive: Path

    @property
    def listing(self) -> Path:
        return self.archive.with_name(self.archive.name + ".listing.txt")

    @property
    def sha256(self) -> Path:
        return self.archive.with_name(self.archive.name + ".sha256")


def default_state_dir(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".local/share/brainlayer/drive-archive"


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


# ---------------------------------------------------------------- ledger and state


def append_ledger(state_dir: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    """Append one JSONL row (fsynced). Every step writes one, refused or not."""
    record = {
        "recorded_at": _now(),
        "step": None,
        "status": None,
        "local_path": None,
        "archive": None,
        "bytes": None,
        "sha256": None,
        "md5": None,
        "drive_folder": None,
        "drive_folder_id": None,
        "drive_id": None,
        "uploaded_at": None,
        "verified_at": None,
        "removed_at": None,
        **row,
    }
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    line = json.dumps(record, sort_keys=True) + "\n"
    fd = os.open(state_dir / "ledger.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return record


def read_ledger(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "ledger.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _last_ok_row(state_dir: Path, step: str, **match: Any) -> dict[str, Any] | None:
    for row in reversed(read_ledger(state_dir)):
        if row.get("step") == step and row.get("status") == "ok" and all(row.get(k) == v for k, v in match.items()):
            return row
    return None


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    partial = path.with_name(path.name + ".partial")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _upload_state_path(state_dir: Path, archive: Path) -> Path:
    key = hashlib.sha256(str(archive.resolve()).encode("utf-8")).hexdigest()[:24]
    return state_dir / "uploads" / f"{key}.json"


# ---------------------------------------------------------------- local identity and hashes


def file_identity(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "dev": st.st_dev,
        "ino": st.st_ino,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
    }


def local_hashes(path: Path, state_dir: Path) -> dict[str, str]:
    """sha256 and md5 in one pass, cached by file identity (a changed ctime invalidates)."""
    identity = file_identity(path)
    key = json.dumps(identity, sort_keys=True)
    cache_path = state_dir / "hash-cache.json"
    cache = _read_json(cache_path) or {}
    cached = cache.get(key)
    if isinstance(cached, dict) and isinstance(cached.get("sha256"), str) and isinstance(cached.get("md5"), str):
        return {"sha256": cached["sha256"], "md5": cached["md5"]}
    sha = hashlib.sha256()
    md5 = hashlib.md5()  # noqa: S324 - parity with Drive's md5Checksum, not a security use.
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    result = {"sha256": sha.hexdigest(), "md5": md5.hexdigest()}
    if file_identity(path) != identity:
        raise DriveArchiveRefused(f"{path} changed while it was being hashed")
    cache = {k: v for k, v in cache.items() if json.loads(k).get("path") != identity["path"]}
    cache[key] = result
    _atomic_write_json(cache_path, cache)
    return result


# ---------------------------------------------------------------- tree walking


def is_secret_like(name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatchcase(lowered, pattern) for pattern in SECRET_NAME_PATTERNS)


@dataclass
class TreeScan:
    entries: list[tuple[str, os.stat_result]]  # (relative posix path, lstat) in archive order
    excluded: list[str]
    skipped_special: list[str]
    total_bytes: int
    newest_mtime: float

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for rel, st in self.entries:
            kind = "l" if stat.S_ISLNK(st.st_mode) else "d" if stat.S_ISDIR(st.st_mode) else "f"
            size = 0 if kind == "d" else st.st_size
            digest.update(f"{rel}\0{kind}\0{size}\0{st.st_mtime_ns}\n".encode("utf-8", "surrogateescape"))
        for rel in self.excluded:
            digest.update(f"excluded\0{rel}\n".encode("utf-8", "surrogateescape"))
        return digest.hexdigest()


def scan_tree(root: Path, *, ignore: frozenset[str] = frozenset()) -> TreeScan:
    """Deterministic lstat walk; never follows symlinks; secret-like names are excluded with their subtree."""
    root_st = root.lstat()
    entries: list[tuple[str, os.stat_result]] = []
    excluded: list[str] = []
    skipped: list[str] = []
    total = 0
    newest = root_st.st_mtime

    def walk(directory: Path, rel_prefix: str) -> None:
        nonlocal total, newest
        for name in sorted(os.listdir(directory)):
            rel = f"{rel_prefix}{name}"
            if rel in ignore:
                continue
            path = directory / name
            st = path.lstat()
            newest = max(newest, st.st_mtime)
            if is_secret_like(name):
                excluded.append(rel)
                continue
            if stat.S_ISDIR(st.st_mode):
                entries.append((rel, st))
                walk(path, rel + "/")
            elif stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
                entries.append((rel, st))
                total += st.st_size
            else:
                skipped.append(rel)

    walk(root, "")
    return TreeScan(entries, excluded, skipped, total, newest)


def _recent_paths(root: Path, days: int, *, limit: int = 5) -> list[str]:
    cutoff = time.time() - days * 86400
    found: list[str] = []
    if root.lstat().st_mtime >= cutoff:
        found.append(".")
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(dirs) + sorted(files):
            path = Path(current) / name
            if path.lstat().st_mtime >= cutoff:
                found.append(str(path.relative_to(root)))
                if len(found) >= limit:
                    return found
    return found


def _tree_size(root: Path) -> int:
    total = 0
    for current, _dirs, files in os.walk(root, followlinks=False):
        for name in files:
            total += (Path(current) / name).lstat().st_size
    return total


def _under_system_temp(path: Path) -> bool:
    resolved = str(path.resolve())
    roots = {*_SYSTEM_TEMP_ROOTS, str(Path(tempfile.gettempdir()).resolve())}
    return any(resolved == root or resolved.startswith(root.rstrip("/") + "/") for root in roots)


# ---------------------------------------------------------------- pack


def _default_disk_free_now(path: Path) -> int:
    from .disk_space import measure_disk_space

    return measure_disk_space(path, include_available=False).free_now_bytes


def pack(
    directory: Path,
    *,
    out: Path | None = None,
    allow_recent: bool = False,
    state_dir: Path | None = None,
    disk_free_now: Callable[[Path], int] | None = None,
    zstd_binary: str | None = None,
) -> dict[str, Any]:
    directory = Path(directory).expanduser().absolute()
    state_dir = state_dir or default_state_dir()
    archive = Path(out).expanduser().absolute() if out else directory.with_name(directory.name + ".tar.zst")
    base = {"step": "pack", "local_path": str(directory), "archive": str(archive)}
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise DriveArchiveRefused(f"{directory} is not a real directory (symlinks are refused)")
        if archive.exists() or archive.is_symlink():
            raise DriveArchiveRefused(f"{archive} already exists; refusing to overwrite")
        if _under_system_temp(archive):
            raise DriveArchiveRefused(f"{archive} is in the system temp; write the archive beside the directory")
        if archive.resolve().is_relative_to(directory.resolve()):
            raise DriveArchiveRefused("the archive cannot be written inside the directory it packs")
        if not allow_recent:
            recent = _recent_paths(directory, RECENT_DAYS)
            if recent:
                raise DriveArchiveRefused(
                    f"modified in the last {RECENT_DAYS} days: {', '.join(recent)} (pass --allow-recent to override)"
                )
        size = _tree_size(directory)
        free_now = (disk_free_now or _default_disk_free_now)(archive.parent)
        if free_now < size + PACK_FREE_MARGIN_BYTES:
            raise DriveArchiveRefused(
                f"free now {free_now / GIB:.1f} GiB < directory {size / GIB:.1f} GiB + 25 GiB margin"
            )
        binary = zstd_binary or _resolve_zstd()
        scan = scan_tree(directory)
        paths = ArchivePaths(archive)
        _write_tar_zst(directory, scan, paths, binary)
        hashes = local_hashes(archive, state_dir)
        _write_text_atomic(paths.sha256, f"{hashes['sha256']}  {archive.name}\n")
    except DriveArchiveRefused as exc:
        append_ledger(state_dir, {**base, "status": "refused", "error": str(exc)})
        raise
    row = append_ledger(
        state_dir,
        {
            **base,
            "status": "ok",
            "bytes": archive.stat().st_size,
            "source_bytes": scan.total_bytes,
            "sha256": hashes["sha256"],
            "md5": hashes["md5"],
            "entries": len(scan.entries),
            "excluded": scan.excluded,
            "skipped_special": scan.skipped_special,
            "tree_fingerprint": scan.fingerprint(),
            "listing": str(paths.listing),
            "packed_at": _now(),
        },
    )
    return row


def _resolve_zstd() -> str:
    from .zstd_stream import resolve_zstd

    binary = resolve_zstd(ZSTD_PATH_ENV)
    if binary is None:
        raise DriveArchiveRefused(f"zstd not found (set {ZSTD_PATH_ENV})")
    return binary


def _write_text_atomic(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _write_tar_zst(directory: Path, scan: TreeScan, paths: ArchivePaths, zstd_binary: str) -> None:
    """Stream a deterministic PAX tar into zstd; the archive appears only once complete."""
    partial = paths.archive.with_name(paths.archive.name + ".partial")
    listing_partial = paths.listing.with_name(paths.listing.name + ".partial")
    for leftover in (partial, listing_partial):
        if leftover.exists():
            raise DriveArchiveRefused(f"{leftover} exists from an interrupted pack; inspect and remove it first")
    proc = subprocess.Popen(
        [zstd_binary, "-q", "-T0", "-3", "--no-progress", "-o", str(partial), "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    prefix = directory.name
    try:
        with listing_partial.open("w", encoding="utf-8", errors="surrogateescape") as listing:
            with tarfile.open(fileobj=proc.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for arcname, path in [(prefix, directory)] + [
                    (f"{prefix}/{rel}", directory / rel) for rel, _st in scan.entries
                ]:
                    info = tar.gettarinfo(str(path), arcname=arcname)  # lstat: links stay links
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = int(info.mtime)
                    if info.isreg():
                        with path.open("rb") as handle:
                            tar.addfile(info, handle)
                    else:
                        tar.addfile(info)
                    suffix = "/" if info.isdir() else ""
                    listing.write(f"{arcname}{suffix}" + (f" -> {info.linkname}" if info.issym() else "") + "\n")
            listing.flush()
            os.fsync(listing.fileno())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"zstd failed ({proc.returncode}): {stderr.strip()}")
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for leftover in (partial, listing_partial):
            leftover.unlink(missing_ok=True)
        raise
    os.replace(partial, paths.archive)
    os.replace(listing_partial, paths.listing)


# ---------------------------------------------------------------- Drive folder resolution


def parse_folder_path(folder: str) -> list[str]:
    parts = [part.strip() for part in folder.strip().strip("/").split("/")]
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise DriveArchiveRefused(f"invalid Drive folder path: {folder!r}")
    return parts


def resolve_drive_folder(service: Any, folder: str) -> str:
    """The root must already exist exactly once; missing deeper segments are created under it."""
    parts = parse_folder_path(folder)
    roots = backup_daily._find_drive_folder_ids(service, parts[:1])
    if not roots:
        raise DriveArchiveRefused(f"Drive root folder {parts[0]!r} does not exist; refusing to create a root")
    if len(roots) > 1:
        raise DriveArchiveRefused(f"Drive root folder {parts[0]!r} is ambiguous ({len(roots)} folders)")
    parent = roots[0]
    for name in parts[1:]:
        found = backup_daily._find_drive_folder_ids(service, [name], parent_id=parent)
        if len(found) > 1:
            raise DriveArchiveRefused(f"Drive folder {name!r} is ambiguous under {parent} ({len(found)} folders)")
        parent = found[0] if found else backup_daily.ensure_drive_folder(service, name, parent)
    return parent


def _drive_files_named(service: Any, folder_id: str, name: str) -> list[dict[str, Any]]:
    query = (
        f"name = '{backup_daily._escape_drive_query_value(name)}' and "
        f"'{backup_daily._escape_drive_query_value(folder_id)}' in parents and trashed = false"
    )
    result = backup_daily._execute_drive_read(
        service.files().list(q=query, spaces="drive", fields="files(id,name,size)", supportsAllDrives=True),
        what="Drive duplicate check",
    )
    return list(result.get("files", []))


class _RefreshingCredentials:
    """Exposes ``.token`` for the raw uploader, reloading before Google's one-hour expiry."""

    def __init__(self, loader: Callable[[], Any], *, max_age: float = CREDENTIAL_MAX_AGE_SECONDS):
        self._loader = loader
        self._max_age = max_age
        self._creds: Any = None
        self._loaded_at = 0.0

    @property
    def token(self) -> str:
        if self._creds is None or time.monotonic() - self._loaded_at > self._max_age:
            self._creds = self._loader()
            self._loaded_at = time.monotonic()
        return self._creds.token


# ---------------------------------------------------------------- upload


@contextmanager
def _upload_lock(state_dir: Path) -> Iterator[None]:
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(state_dir / "upload.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EWOULDBLOCK, errno.EAGAIN}:
                raise DriveArchiveRefused("another drive-archive upload is running (one at a time)") from None
            raise
        yield
    finally:
        os.close(fd)


def upload(
    file_path: Path,
    *,
    folder: str,
    state_dir: Path | None = None,
    service: Any = None,
    credentials_loader: Callable[[], Any] | None = None,
    uploader: Callable[..., dict[str, Any]] | None = None,
    machine_id: str | None = None,
    max_rounds: int = DEFAULT_UPLOAD_ROUNDS,
    round_pause_seconds: float = DEFAULT_ROUND_PAUSE_SECONDS,
    round_deadline_seconds: float = DEFAULT_ROUND_DEADLINE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    file_path = Path(file_path).expanduser().absolute()
    state_dir = state_dir or default_state_dir()
    base = {"step": "upload", "archive": str(file_path), "drive_folder": folder}
    try:
        with _upload_lock(state_dir):
            return _upload_locked(
                file_path,
                folder=folder,
                state_dir=state_dir,
                service=service,
                credentials_loader=credentials_loader,
                uploader=uploader,
                machine_id=machine_id,
                max_rounds=max_rounds,
                round_pause_seconds=round_pause_seconds,
                round_deadline_seconds=round_deadline_seconds,
                sleep=sleep,
                base=base,
            )
    except DriveArchiveRefused as exc:
        append_ledger(state_dir, {**base, "status": "refused", "error": str(exc)})
        raise


def _upload_locked(
    file_path: Path,
    *,
    folder: str,
    state_dir: Path,
    service: Any,
    credentials_loader: Callable[[], Any] | None,
    uploader: Callable[..., dict[str, Any]] | None,
    machine_id: str | None,
    max_rounds: int,
    round_pause_seconds: float,
    round_deadline_seconds: float,
    sleep: Callable[[float], None],
    base: dict[str, Any],
) -> dict[str, Any]:
    if file_path.is_symlink() or not file_path.is_file():
        raise DriveArchiveRefused(f"{file_path} is not a regular file")
    parse_folder_path(folder)
    hashes = local_hashes(file_path, state_dir)
    identity = file_identity(file_path)
    state_path = _upload_state_path(state_dir, file_path)
    state = _read_json(state_path)
    if state is not None and (state.get("identity") != identity or state.get("drive_folder") != folder):
        print("drive-archive: saved upload state is for a different file identity or folder; starting fresh")
        state = None
    if state is not None and isinstance(state.get("drive_file"), dict) and state["drive_file"].get("id"):
        drive_file = state["drive_file"]
        return append_ledger(
            state_dir,
            {
                **base,
                "status": "ok",
                "note": "already uploaded; run verify",
                "bytes": identity["size"],
                **hashes,
                "drive_folder_id": state["drive_folder_id"],
                "drive_id": drive_file["id"],
                "uploaded_at": state.get("uploaded_at"),
            },
        )
    service = service if service is not None else backup_daily.build_drive_service()
    folder_id = resolve_drive_folder(service, folder)
    resume_url = state.get("session_url") if state else None
    if resume_url is not None and (
        state.get("drive_folder_id") != folder_id or not backup_daily._safe_upload_url(resume_url)
    ):
        resume_url = None
    if resume_url is None:
        existing = _drive_files_named(service, folder_id, file_path.name)
        if existing:
            raise DriveArchiveRefused(
                f"{file_path.name!r} already exists in the Drive folder ({existing[0].get('id')}); "
                "refusing a duplicate upload"
            )
    state = {
        "identity": identity,
        **hashes,
        "drive_folder": folder,
        "drive_folder_id": folder_id,
        "session_url": resume_url,
        "bytes_confirmed": (state or {}).get("bytes_confirmed", 0) if resume_url else 0,
        "updated_at": _now(),
    }
    _atomic_write_json(state_path, state)

    def persist_progress(url: str, confirmed: int) -> None:
        state.update({"session_url": url, "bytes_confirmed": confirmed, "updated_at": _now()})
        _atomic_write_json(state_path, state)

    credentials = _RefreshingCredentials(credentials_loader or backup_daily.get_drive_credentials)
    run_upload = uploader or backup_daily.upload_file_to_drive_raw
    resolved_machine = machine_id or backup_daily.resolve_machine_id()
    rounds = 0
    while True:
        rounds += 1
        try:
            uploaded = run_upload(
                file_path,
                folder_id,
                credentials,
                machine_id=resolved_machine,
                resume_session_url=state["session_url"],
                progress_callback=persist_progress,
                run_deadline=time.monotonic() + round_deadline_seconds,
            )
            break
        except backup_daily.DriveSessionExpiredError:
            # Drive forgot the session: restart a fresh session for the same unchanged bytes.
            persist_progress(None, 0)  # type: ignore[arg-type]
            if rounds >= max_rounds:
                raise
        except backup_daily.DriveUploadStalledError as exc:
            if exc.session_url and exc.checkpoint_observed:
                persist_progress(exc.session_url, exc.bytes_confirmed)
            if rounds >= max_rounds:
                raise
            print(
                f"drive-archive: upload stalled (round {rounds}/{max_rounds}, "
                f"confirmed {exc.bytes_confirmed} bytes); pausing {round_pause_seconds:.0f}s before resuming",
                flush=True,
            )
            sleep(round_pause_seconds)
        if file_identity(file_path) != identity:
            raise DriveArchiveRefused(f"{file_path} changed during upload")
    file_id = uploaded.get("id") if isinstance(uploaded, dict) else None
    if not file_id:
        raise RuntimeError(f"Drive upload response missing file id: {uploaded!r}")
    uploaded_at = _now()
    state.update({"drive_file": uploaded, "uploaded_at": uploaded_at, "session_url": None})
    _atomic_write_json(state_path, state)
    return append_ledger(
        state_dir,
        {
            **base,
            "status": "ok",
            "bytes": identity["size"],
            **hashes,
            "drive_folder_id": folder_id,
            "drive_id": file_id,
            "uploaded_at": uploaded_at,
            "rounds": rounds,
        },
    )


# ---------------------------------------------------------------- verify


def verify(
    file_path: Path,
    *,
    state_dir: Path | None = None,
    service: Any = None,
) -> dict[str, Any]:
    """Live ``files.get``: name, size and md5 must equal the local file; not trashed; parent is the folder."""
    file_path = Path(file_path).expanduser().absolute()
    state_dir = state_dir or default_state_dir()
    base = {"step": "verify", "archive": str(file_path)}
    try:
        uploaded = _last_ok_row(state_dir, "upload", archive=str(file_path))
        if uploaded is None or not uploaded.get("drive_id"):
            raise DriveArchiveRefused(f"no upload ledger row for {file_path}")
        if file_path.is_symlink() or not file_path.is_file():
            raise DriveArchiveRefused(f"{file_path} is not a regular file")
        hashes = local_hashes(file_path, state_dir)
        size = file_path.stat().st_size
        base.update(
            {
                "drive_folder": uploaded.get("drive_folder"),
                "drive_folder_id": uploaded.get("drive_folder_id"),
                "drive_id": uploaded["drive_id"],
                "uploaded_at": uploaded.get("uploaded_at"),
                "bytes": size,
                **hashes,
            }
        )
        service = service if service is not None else backup_daily.build_drive_service()
        metadata = backup_daily._execute_drive_read(
            service.files().get(
                fileId=uploaded["drive_id"],
                fields="id,name,size,md5Checksum,trashed,parents",
                supportsAllDrives=True,
            ),
            what="drive-archive verification",
        )
        problems = []
        if metadata.get("trashed"):
            problems.append("trashed on Drive")
        if metadata.get("name") != file_path.name:
            problems.append(f"name {metadata.get('name')!r} != {file_path.name!r}")
        try:
            drive_size = int(metadata.get("size", -1))
        except (TypeError, ValueError):
            drive_size = -1
        if drive_size != size:
            problems.append(f"size {metadata.get('size')!r} != {size}")
        if metadata.get("md5Checksum") != hashes["md5"]:
            problems.append(f"md5 {metadata.get('md5Checksum')!r} != {hashes['md5']}")
        if uploaded.get("drive_folder_id") not in (metadata.get("parents") or []):
            problems.append(f"parents {metadata.get('parents')!r} do not include {uploaded.get('drive_folder_id')}")
        if problems:
            raise DriveArchiveRefused("verification failed: " + "; ".join(problems))
    except DriveArchiveRefused as exc:
        append_ledger(state_dir, {**base, "status": "failed", "error": str(exc)})
        raise
    return append_ledger(state_dir, {**base, "status": "ok", "verified_at": _now()})


# ---------------------------------------------------------------- finalize


def _check_allowed_root(directory: Path, home: Path) -> None:
    if directory.is_symlink():
        raise DriveArchiveRefused(f"{directory} is a symlink")
    resolved = directory.resolve()
    if resolved != Path(os.path.normpath(directory)):
        raise DriveArchiveRefused(f"{directory} resolves through a symlink to {resolved}")
    try:
        rel = resolved.relative_to(home.resolve() / "Gits")
    except ValueError:
        raise DriveArchiveRefused(f"{directory} is outside ~/Gits/*/docs.local/**") from None
    parts = rel.parts
    if len(parts) < 3 or parts[1] != "docs.local":
        raise DriveArchiveRefused(f"{directory} is outside ~/Gits/*/docs.local/**")
    if directory.name in PROTECTED_DIR_NAMES:
        raise DriveArchiveRefused(f"{directory.name!r} is a protected name and is never archived")


def _stub_text(
    *,
    directory: Path,
    archive: Path,
    verified: Mapping[str, Any],
    excluded: list[str],
) -> str:
    lines = [
        f"# ARCHIVED: {directory.name}",
        "",
        "This folder was archived to Brain Drive and removed locally by `brainlayer drive-archive finalize`.",
        "",
        f"- Drive folder: {verified.get('drive_folder')} (id `{verified.get('drive_folder_id')}`)",
        f"- Drive file: `{archive.name}` (id `{verified.get('drive_id')}`)",
        f"- Size: {verified.get('bytes')} bytes",
        f"- sha256: `{verified.get('sha256')}`",
        f"- md5: `{verified.get('md5')}`",
        f"- Verified on Drive: {verified.get('verified_at')}",
        f"- Removed locally: {_now()}",
        f"- File listing: `{STUB_LISTING_NAME}` beside this file",
        "",
        "## Restore",
        "",
        "1. Download the Drive file by id into the parent of this folder.",
        f"2. Check it: `shasum -a 256 {archive.name}` must print the sha256 above.",
        f"3. Extract: `zstd -d -c {archive.name} | tar -x -f - -C <parent of this folder>`.",
        "",
    ]
    if excluded:
        lines += [
            "## Kept in place (secret-like names, never uploaded)",
            "",
            *[f"- `{rel}`" for rel in excluded],
            "",
        ]
    return "\n".join(lines)


def _remove_tree_keeping(directory: Path, keep: set[str]) -> int:
    """Bottom-up removal that never follows links and leaves every kept path (and its ancestors)."""

    def kept(rel: str) -> bool:
        return any(rel == k or rel.startswith(k + "/") or k.startswith(rel + "/") for k in keep)

    removed = 0
    for current, dirs, files in os.walk(directory, topdown=False, followlinks=False):
        current_path = Path(current)
        for name in files + [d for d in dirs if (current_path / d).is_symlink()]:
            path = current_path / name
            rel = path.relative_to(directory).as_posix()
            if kept(rel):
                continue
            path.unlink()
            removed += 1
        for name in dirs:
            path = current_path / name
            if path.is_symlink():
                continue
            rel = path.relative_to(directory).as_posix()
            if kept(rel):
                continue
            path.rmdir()
            removed += 1
    return removed


def finalize(
    directory: Path,
    *,
    archive: Path,
    state_dir: Path | None = None,
    service: Any = None,
    home: Path | None = None,
) -> dict[str, Any]:
    directory = Path(directory).expanduser().absolute()
    archive = Path(archive).expanduser().absolute()
    state_dir = state_dir or default_state_dir(home)
    home = home or Path.home()
    base = {"step": "finalize", "local_path": str(directory), "archive": str(archive)}
    try:
        _check_allowed_root(directory, home)
        if not directory.is_dir():
            raise DriveArchiveRefused(f"{directory} is not a directory")
        packed = _last_ok_row(state_dir, "pack", local_path=str(directory), archive=str(archive))
        if packed is None:
            raise DriveArchiveRefused(f"no pack ledger row for {directory} -> {archive}")
        if _last_ok_row(state_dir, "upload", archive=str(archive)) is None:
            raise DriveArchiveRefused(f"no upload ledger row for {archive}")
        scan = scan_tree(directory)
        if scan.fingerprint() != packed.get("tree_fingerprint"):
            raise DriveArchiveRefused(f"{directory} changed after pack; re-pack before finalizing")
        hashes = local_hashes(archive, state_dir)
        if hashes["sha256"] != packed.get("sha256"):
            raise DriveArchiveRefused(f"{archive} sha256 differs from the pack ledger row")
        verified = verify(archive, state_dir=state_dir, service=service)  # LIVE, in this process
        paths = ArchivePaths(archive)
        _write_text_atomic(
            directory / STUB_NAME,
            _stub_text(directory=directory, archive=archive, verified=verified, excluded=list(scan.excluded)),
        )
        if paths.listing.is_file():
            os.replace(paths.listing, directory / STUB_LISTING_NAME)
        keep = {STUB_NAME, STUB_LISTING_NAME, *scan.excluded}
        removed = _remove_tree_keeping(directory, keep)
        archive.unlink()
        paths.sha256.unlink(missing_ok=True)
    except DriveArchiveRefused as exc:
        append_ledger(state_dir, {**base, "status": "refused", "error": str(exc)})
        raise
    return append_ledger(
        state_dir,
        {
            **base,
            "status": "ok",
            "bytes": verified.get("bytes"),
            "sha256": verified.get("sha256"),
            "md5": verified.get("md5"),
            "drive_folder": verified.get("drive_folder"),
            "drive_folder_id": verified.get("drive_folder_id"),
            "drive_id": verified.get("drive_id"),
            "uploaded_at": verified.get("uploaded_at"),
            "verified_at": verified.get("verified_at"),
            "removed_at": _now(),
            "removed_entries": removed,
            "kept_in_place": list(scan.excluded),
            "stub": str(directory / STUB_NAME),
        },
    )
