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
import mmap
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import backup_daily
from .paths import mkdir_runtime_directory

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
    _ensure_dir_durable(state_dir)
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


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_dir_durable(directory: Path) -> None:
    """Create ``directory`` and missing ancestors, fsyncing each new directory's parent so its entry survives a crash."""
    missing: list[Path] = []
    current = directory
    while not os.path.lexists(current) and current != current.parent:
        missing.append(current)
        current = current.parent
    mkdir_runtime_directory(directory, mode=0o700)
    for created in reversed(missing):  # top-down: each new entry is durable before the one below it
        _fsync_dir(created.parent)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Unique staging file per writer, fsynced, renamed, then the directory entry fsynced."""
    _ensure_dir_durable(path.parent)
    fd, partial = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    except BaseException:
        Path(partial).unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """A blocking advisory lock for short read-modify-write updates of a shared state file."""
    _ensure_dir_durable(path.parent)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


# Allowlist for words of an exception message: plain words and small numbers, with light punctuation.
# Anything else (paths, URLs, key=value pairs, dotted or mixed tokens) becomes "[redacted]".
_SAFE_ERROR_WORD = re.compile(r"[(\"']?(?:[A-Za-z][a-z]{0,23}|[A-Z]{1,6}|\d{1,6})[)\"']?[.,:;!?]?")
# A word that names a credential (``Bearer``, ``access_token:``, ``password``, ``Set-Cookie``...) redacts EVERY word after
# it, whatever separator or spacing follows ("access_token : abc"), so a multi-word value is covered too.
_CREDENTIAL_MARKERS = (
    "token",
    "secret",
    "passw",
    "passphrase",
    "auth",
    "bearer",
    "basic",
    "credential",
    "cookie",
    "session",
    "signature",
    "key",
)
# HTTP status names that contain a marker but label no value; they keep "401 Unauthorized: ..." readable.
_CREDENTIAL_MARKER_EXEMPT = frozenset({"unauthorized", "unauthenticated"})
SAFE_ERROR_MAX_CHARS = 300


def _safe_error(exc: BaseException) -> str:
    """A diagnostic safe for the ledger and the terminal: the exception type plus allowlisted words only.

    An OSError with an errno reports its errno name and the OS's own text for it. Any other message
    keeps only plain words and small numbers; every other token is redacted, and so is every word after
    one that names a credential (``Bearer``, ``access_token:``, ``password``...), so a bearer token, an
    ``access_token: value`` pair, a multi-word passphrase or a session URL never reaches the ledger or
    stdout/stderr.
    """
    name = type(exc).__name__
    if isinstance(exc, OSError) and isinstance(exc.errno, int):
        code = errno.errorcode.get(exc.errno, str(exc.errno))
        return f"{name}: [{code}] {os.strerror(exc.errno)}"
    kept: list[str] = []
    redact_rest = False
    for word in str(exc).split():
        lowered = word.lower()
        names_credential = lowered.strip("()\"'.,:;!?") not in _CREDENTIAL_MARKER_EXEMPT and any(
            marker in lowered for marker in _CREDENTIAL_MARKERS
        )
        if redact_rest or not _SAFE_ERROR_WORD.fullmatch(word):
            word = "[redacted]"
        redact_rest = redact_rest or names_credential
        if not (word == "[redacted]" and kept and kept[-1] == "[redacted]"):
            kept.append(word)
    message = " ".join(kept)[:SAFE_ERROR_MAX_CHARS]
    return f"{name}: {message}" if message else name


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
    cached = (_read_json(cache_path) or {}).get(key)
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
    with _file_lock(state_dir / "hash-cache.lock"):  # merge under a lock: concurrent updates both survive
        cache = _read_json(cache_path) or {}
        cache = {k: v for k, v in cache.items() if json.loads(k).get("path") != identity["path"]}
        cache[key] = result
        _atomic_write_json(cache_path, cache)
    return result


# ---------------------------------------------------------------- tree walking


def is_secret_like(name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatchcase(lowered, pattern) for pattern in SECRET_NAME_PATTERNS)


# ---------------------------------------------------------------- drive-offload hold rules (called, never copied)

# orchestrator `scripts/drive-offload` owns the fleet's hold list: `docs.local/huddle`, `~/.t3`, the protect-prefix
# file, credential names and directories, credential-shaped content, and symlinks (never offloaded). drive-archive
# CALLS its `holds()` through node so there is one list; a held path is never packed, uploaded or removed.
HOLDS_PLANNER_ENV = "BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PLANNER"
HOLDS_PROTECT_ENV = "BRAINLAYER_DRIVE_ARCHIVE_HOLDS_PROTECT"
HOLDS_NODE_ENV = "BRAINLAYER_DRIVE_ARCHIVE_NODE"
_HOLDS_JS = r"""
import * as fs from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const [planner, protectFile] = process.argv.slice(1);
const { holds } = await import(pathToFileURL(planner).href);
const protect = protectFile ? fs.readFileSync(protectFile, 'utf8').split('\n').map(s => s.trim())
  .filter(s => s && !s.startsWith('#')).map(s => resolve(s)) : [];
const check = holds(protect);
const out = [];
// Pairs: the path whose rules apply (its name, directory, protect prefixes), then the path holding the bytes now
// (the same path, or the entry's copy in finalize's quarantine on a resumed run).
const parts = fs.readFileSync(0).toString('utf8').split('\0');
for (let i = 0; i + 1 < parts.length; i += 2) {
  const [policy, content] = [parts[i], parts[i + 1]];
  let st = null, reason = null;
  try { st = fs.lstatSync(content); } catch (error) { reason = error.code === 'ENOENT' ? 'absent' : 'error: ' + error.message; }
  if (st) {
    try {
      reason = st.isSymbolicLink() ? 'symlink' : check(policy, st, false) || (st.isFile() ? check(content, st, true) : null);
    } catch (error) {
      reason = 'error: ' + error.message;  // e.g. the policy path's directory is gone: held, never 'absent'
    }
  }
  out.push(JSON.stringify([i / 2, reason]));
}
process.stdout.write(out.join('\n') + '\n');
"""


def _holds_config(home: Path) -> tuple[str, Path, Path | None]:
    node = os.environ.get(HOLDS_NODE_ENV) or shutil.which("node")
    if not node:
        raise DriveArchiveRefused(
            "node not found, so drive-offload's hold rules cannot run; nothing archived or removed"
        )
    planner = Path(os.environ.get(HOLDS_PLANNER_ENV) or home / "Gits/orchestrator/scripts/drive-offload/planner.mjs")
    if not planner.is_file():
        raise DriveArchiveRefused(f"drive-offload's hold rules are not at {planner} (set {HOLDS_PLANNER_ENV})")
    protect_env = os.environ.get(HOLDS_PROTECT_ENV)  # the offload protect-prefix file; no built-in default
    if not protect_env:
        return node, planner, None
    protect = Path(protect_env)
    if not protect.is_file():
        raise DriveArchiveRefused(f"{HOLDS_PROTECT_ENV} names {protect}, which is not a file")
    return node, planner, protect


def drive_offload_holds(paths: list[Path] | list[tuple[Path, Path]], home: Path) -> dict[Path, str]:
    """``{path: reason}`` for each path orchestrator drive-offload's ``holds()`` holds (one node call for all).

    Each item is a path, or ``(path whose rules apply, path holding its bytes now)``. Bytes that are gone answer
    ``absent`` and are not held; any other error holds the path (fail closed), and so does a name that is not
    UTF-8 (node would read a different name). node or the planner missing, a failed run, or an answer that does
    not cover every path refuses.
    """
    pairs = [item if isinstance(item, tuple) else (item, item) for item in paths]
    if not pairs:
        return {}
    held: dict[Path, str] = {}
    sendable: list[int] = []
    for index, pair in enumerate(pairs):
        try:
            [os.fsencode(part).decode("utf-8") for part in pair]
            sendable.append(index)
        except UnicodeDecodeError:
            held[pair[0]] = "error: name is not UTF-8"
    if not sendable:
        return held
    node, planner, protect = _holds_config(home)
    proc = subprocess.run(
        [node, "--input-type=module", "-e", _HOLDS_JS, str(planner), str(protect or "")],
        input=b"\0".join(os.fsencode(part) for index in sendable for part in pairs[index]),
        capture_output=True,
        timeout=3600,
    )
    if proc.returncode != 0:
        detail = _safe_error(RuntimeError(proc.stderr.decode("utf-8", "replace")[-300:]))
        raise DriveArchiveRefused(f"drive-offload's hold rules failed (exit {proc.returncode}): {detail}")
    answers = [json.loads(line) for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    if sorted(index for index, _ in answers) != list(range(len(sendable))):
        raise DriveArchiveRefused(f"drive-offload's hold rules answered {len(answers)} of {len(sendable)} paths")
    held.update({pairs[sendable[i]][0]: reason for i, reason in answers if reason and reason != "absent"})
    return held


def _held_entries(
    directory: Path, rels: list[str], home: Path, content_paths: Mapping[str, Path] | None = None
) -> dict[str, str]:
    """``{rel: reason}`` for entries drive-offload holds; refuses when it holds the folder itself (``huddle``).

    ``content_paths`` names where an entry's bytes are now when that is not its own path (finalize's quarantine
    on a resumed run): the entry's original path still decides the name and directory rules.
    """
    content_paths = content_paths or {}
    pairs = [(directory, directory), *((directory / rel, content_paths.get(rel, directory / rel)) for rel in rels)]
    held = drive_offload_holds(pairs, home)
    if directory in held:
        raise DriveArchiveRefused(f"{directory} is held by drive-offload's rules ({held[directory]}); nothing done")
    return {str(path.relative_to(directory)): reason for path, reason in held.items()}


def _under_any(rel: str, rels: Mapping[str, Any]) -> bool:
    parts = rel.split("/")
    return any("/".join(parts[: i + 1]) in rels for i in range(len(parts)))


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


def _kind(st: os.stat_result) -> str:
    return "l" if stat.S_ISLNK(st.st_mode) else "d" if stat.S_ISDIR(st.st_mode) else "f"


def _stat_identity(st: os.stat_result) -> dict[str, int]:
    """What finalize re-checks before it unlinks a file: same inode, same bytes, same times."""
    return {"ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


class _HashingReader:
    """Feeds every byte ``tarfile`` reads through sha256, so pack hashes the bytes it archived."""

    def __init__(self, handle: Any):
        self._handle = handle
        self.sha = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        block = self._handle.read(size)
        self.sha.update(block)
        return block


def _manifest_path(state_dir: Path, archive: Path, archive_sha256: str) -> Path:
    key = hashlib.sha256(str(archive).encode("utf-8")).hexdigest()[:24]
    return state_dir / "manifests" / f"{key}-{archive_sha256[:16]}.json"


def _load_manifest(packed: Mapping[str, Any]) -> dict[str, Any]:
    """The pack manifest, checked against the sha256 the pack ledger row recorded for it."""
    path = packed.get("manifest")
    if not isinstance(path, str) or not packed.get("manifest_sha256"):
        raise DriveArchiveRefused("the pack ledger row has no source manifest; re-pack before finalizing")
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise DriveArchiveRefused(f"cannot read the pack manifest {path}: {exc}") from None
    if hashlib.sha256(raw).hexdigest() != packed["manifest_sha256"]:
        raise DriveArchiveRefused(f"the pack manifest {path} differs from its ledger sha256")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise DriveArchiveRefused(f"the pack manifest {path} is malformed")
    return manifest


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
    home: Path | None = None,
) -> dict[str, Any]:
    directory = Path(directory).expanduser().absolute()
    state_dir = state_dir or default_state_dir()
    home = home or Path.home()
    archive = Path(out).expanduser().absolute() if out else directory.with_name(directory.name + ".tar.zst")
    base = {"step": "pack", "local_path": str(directory), "archive": str(archive)}
    paths = ArchivePaths(archive)
    created: list[_Published] = []  # outputs THIS attempt published (with their inode); only these are rolled back
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise DriveArchiveRefused(f"{directory} is not a real directory (symlinks are refused)")
        for output in (paths.archive, paths.listing, paths.sha256):
            if output.exists() or output.is_symlink():
                raise DriveArchiveRefused(f"{output} already exists; refusing to overwrite")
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
        root_st = directory.lstat()
        scan = scan_tree(directory)
        held = _held_entries(directory, [rel for rel, _ in scan.entries], home)  # never packed, never removed
        packed = TreeScan(
            [(rel, st) for rel, st in scan.entries if not _under_any(rel, held)],
            scan.excluded,
            scan.skipped_special,
            scan.total_bytes,
            scan.newest_mtime,
        )
        entries = _write_tar_zst(directory, packed, paths, binary, created)
        hashes = local_hashes(archive, state_dir)
        _create_text_exclusive(paths.sha256, f"{hashes['sha256']}  {archive.name}\n", created)
        manifest = {
            "version": 1,
            "local_path": str(directory),
            "archive": str(archive),
            "archive_sha256": hashes["sha256"],
            "root": {"dev": root_st.st_dev, "ino": root_st.st_ino},
            "entries": entries,
            "excluded": scan.excluded,
            "skipped_special": scan.skipped_special,
            "held": held,
        }
        manifest_path = _manifest_path(state_dir, archive, hashes["sha256"])
        _atomic_write_json(manifest_path, manifest)
        manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        return append_ledger(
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
                "held": held,
                "tree_fingerprint": scan.fingerprint(),
                "manifest": str(manifest_path),
                "manifest_sha256": manifest_sha256,
                "listing": str(paths.listing),
                "packed_at": _now(),
            },
        )
    except BaseException as exc:
        # Never leave half a pack: no ok row means no outputs. A rollback problem is recorded beside
        # the original error and never replaces it; the original exception is what propagates.
        rollback = _rollback_outputs(created)
        if isinstance(exc, DriveArchiveRefused):
            append_ledger(state_dir, {**base, "status": "refused", "error": str(exc), **rollback})
        elif isinstance(exc, Exception):
            append_ledger(state_dir, {**base, "status": "failed", "error": _safe_error(exc), **rollback})
        raise


@dataclass(frozen=True)
class _Published:
    path: Path
    dev: int
    ino: int


def _rollback_outputs(created: list[_Published]) -> dict[str, list[str]]:
    """Unlink only outputs that are still the inode this attempt published; report, never raise."""
    errors: list[str] = []
    kept: list[str] = []
    for output in reversed(created):
        try:
            st = os.lstat(output.path)
            if (st.st_dev, st.st_ino) != (output.dev, output.ino):
                kept.append(str(output.path))  # another process replaced it: not ours to delete
                continue
            os.unlink(output.path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{output.path}: {_safe_error(exc)}")
    result: dict[str, list[str]] = {}
    if errors:
        result["rollback_errors"] = errors
    if kept:
        result["rollback_kept_replaced"] = kept
    return result


def _publish_no_clobber(partial: Path, final: Path, created: list[_Published]) -> None:
    """Move a finished staging file to its final name, failing (never replacing) if the name is taken."""
    st = os.lstat(partial)  # a hard link shares this inode: it is the identity rollback checks
    try:
        os.link(partial, final)
    except FileExistsError:
        raise DriveArchiveRefused(f"{final} appeared during the pack; refusing to overwrite") from None
    created.append(_Published(final, st.st_dev, st.st_ino))
    partial.unlink()


def _create_text_exclusive(path: Path, text: str, created: list[_Published]) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    except FileExistsError:
        raise DriveArchiveRefused(f"{path} appeared during the pack; refusing to overwrite") from None
    st = os.fstat(fd)
    created.append(_Published(path, st.st_dev, st.st_ino))
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _resolve_zstd() -> str:
    from .zstd_stream import resolve_zstd

    binary = resolve_zstd(ZSTD_PATH_ENV)
    if binary is None:
        raise DriveArchiveRefused(f"zstd not found (set {ZSTD_PATH_ENV})")
    return binary


def _write_tar_zst(
    directory: Path, scan: TreeScan, paths: ArchivePaths, zstd_binary: str, created: list[_Published]
) -> list[dict[str, Any]]:
    """Stream a deterministic PAX tar into zstd; the archive appears only once complete.

    Returns the source manifest: one row per archived entry with its identity, and for files the
    sha256 of exactly the bytes that went into the tar. A file that changes while it is being read
    (or between the scan and the read) fails the pack.
    """
    manifest: list[dict[str, Any]] = []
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
                for rel, scanned, arcname, path in [(None, None, prefix, directory)] + [
                    (rel, st, f"{prefix}/{rel}", directory / rel) for rel, st in scan.entries
                ]:
                    info = tar.gettarinfo(str(path), arcname=arcname)  # lstat: links stay links
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = int(info.mtime)
                    row: dict[str, Any] = {}
                    if scanned is not None:
                        row = {"rel": rel, "kind": _kind(scanned), "dev": scanned.st_dev, **_stat_identity(scanned)}
                    if info.isreg():
                        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                        with os.fdopen(fd, "rb") as handle:
                            before = os.fstat(handle.fileno())
                            if scanned is None or _stat_identity(before) != _stat_identity(scanned):
                                raise DriveArchiveRefused(f"{path} changed between the scan and the pack")
                            if info.size != before.st_size:
                                raise DriveArchiveRefused(f"{path} changed while it was being packed")
                            reader = _HashingReader(handle)
                            tar.addfile(info, reader)
                        after = os.lstat(path)
                        if not stat.S_ISREG(after.st_mode) or _stat_identity(after) != _stat_identity(before):
                            raise DriveArchiveRefused(f"{path} changed while it was being packed")
                        row["sha256"] = reader.sha.hexdigest()
                    else:
                        tar.addfile(info)
                        if info.issym():
                            row["linkname"] = info.linkname
                    if row:
                        manifest.append(row)
                    suffix = "/" if info.isdir() else ""
                    listing.write(f"{arcname}{suffix}" + (f" -> {info.linkname}" if info.issym() else "") + "\n")
            listing.flush()
            os.fsync(listing.fileno())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"zstd failed ({proc.returncode}): {stderr.strip()}")
        # Publish without clobbering; pack() unlinks whatever this attempt published if anything later fails.
        _publish_no_clobber(listing_partial, paths.listing, created)
        _publish_no_clobber(partial, paths.archive, created)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for leftover in (partial, listing_partial):
            leftover.unlink(missing_ok=True)
        raise
    return manifest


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
    found: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:  # Drive may return an empty page before the end; only a missing token ends the results
        kwargs: dict[str, Any] = {
            "q": query,
            "spaces": "drive",
            "fields": "nextPageToken,files(id,name,size)",
            "supportsAllDrives": True,
            "includeItemsFromAllDrives": True,
        }
        if page_token:
            kwargs["pageToken"] = page_token
        result = backup_daily._execute_drive_read(service.files().list(**kwargs), what="Drive duplicate check")
        found.extend(result.get("files", []))
        page_token = result.get("nextPageToken")
        if not page_token:
            return found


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
    _ensure_dir_durable(state_dir)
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
    except Exception as exc:
        append_ledger(state_dir, {**base, "status": "failed", "error": _safe_error(exc)})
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
        print(
            "drive-archive: saved upload state is for a different file identity or folder; starting fresh",
            file=sys.stderr,
            flush=True,
        )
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
        if not state["session_url"]:
            # Every round that will CREATE a file checks first, including a restart after an expired session.
            existing = _drive_files_named(service, folder_id, file_path.name)
            if existing:
                raise DriveArchiveRefused(
                    f"{file_path.name!r} already exists in the Drive folder ({existing[0].get('id')}); "
                    "refusing a duplicate upload"
                )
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
                file=sys.stderr,
                flush=True,
            )
            sleep(round_pause_seconds)
        if file_identity(file_path) != identity:
            raise DriveArchiveRefused(f"{file_path} changed during upload")
    file_id = uploaded.get("id") if isinstance(uploaded, dict) else None
    if not file_id:
        raise RuntimeError(f"Drive upload response missing file id: {uploaded!r}")
    if file_identity(file_path) != identity:
        # Keep the Drive id for reconciliation, but never record success for bytes that changed mid-upload.
        state.update({"session_url": None, "changed_upload": uploaded, "updated_at": _now()})
        _atomic_write_json(state_path, state)
        raise DriveArchiveRefused(f"{file_path} changed during upload; Drive file {file_id} needs reconciliation")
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
    except Exception as exc:
        append_ledger(state_dir, {**base, "status": "failed", "error": _safe_error(exc)})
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
    skipped: list[str] = (),  # type: ignore[assignment]
    referenced: Mapping[str, list[str]] | None = None,
    held: Mapping[str, str] | None = None,
    remaining: list[str] = (),  # type: ignore[assignment]
    listing_name: str = STUB_LISTING_NAME,
    note: str | None = None,
    in_progress: bool = False,
) -> str:
    quoted = shlex.quote(archive.name)
    lines = [
        f"# ARCHIVED: {directory.name}",
        "",
        "This folder was archived to Brain Drive and removed locally by `brainlayer drive-archive finalize`.",
        "",
    ]
    if in_progress:
        lines += [
            "**IN PROGRESS:** finalize is removing the archived entries now. If this line is still here, the",
            "run stopped part-way: run the same `finalize` command again to resume (it re-verifies Drive first).",
            "",
        ]
    if note:
        lines += [f"**Entries were kept because exclusive access was not established:** {note}.", ""]
    if remaining:
        lines += [
            "**PARTIAL:** some entries were NOT removed because they changed after pack or were never",
            "archived (listed under *Still here* below). The local archive was kept too. Check those entries",
            "by hand before removing anything.",
            "",
        ]
    lines += [
        f"- Drive folder: {verified.get('drive_folder')} (id `{verified.get('drive_folder_id')}`)",
        f"- Drive file: `{archive.name}` (id `{verified.get('drive_id')}`)",
        f"- Size: {verified.get('bytes')} bytes",
        f"- sha256: `{verified.get('sha256')}`",
        f"- md5: `{verified.get('md5')}`",
        f"- Verified on Drive: {verified.get('verified_at')}",
        f"- Removed locally: {_now()}",
        f"- File listing: `{listing_name}` beside this file",
        "",
        "## Restore",
        "",
        "1. Download the Drive file by id into the parent folder of this folder, and `cd` there.",
        f"2. Check it: `shasum -a 256 {quoted}` must print the sha256 above.",
        f"3. Extract: `zstd -d -c {quoted} | tar -x -f -`.",
        "",
    ]
    if excluded:
        lines += [
            "## Kept in place (secret-like names, never uploaded)",
            "",
            *[f"- `{rel}`" for rel in excluded],
            "",
        ]
    if skipped:
        lines += [
            "## Kept in place (sockets, FIFOs and devices pack skipped)",
            "",
            *[f"- `{rel}`" for rel in skipped],
            "",
        ]
    if held:
        lines += [
            "## Kept in place (held by orchestrator drive-offload's rules; never uploaded)",
            "",
            *[f"- `{rel}` ({reason})" for rel, reason in held.items()],
            "",
        ]
    if referenced:
        lines += [
            "## Kept in place (named by a live reference; archived too)",
            "",
            *[f"- `{rel}`, named by {', '.join(f'`{s}`' for s in sources)}" for rel, sources in referenced.items()],
            "",
        ]
    if remaining:
        lines += [
            "## Still here (changed after pack, or never archived)",
            "",
            *[f"- `{rel}`" for rel in remaining],
            "",
        ]
    return "\n".join(lines)


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_IDENTITY_KEYS = ("ino", "size", "mtime_ns", "ctime_ns")
QUARANTINE_PREFIX = ".drive-archive-quarantine-"
LSOF_TIMEOUT_SECONDS = 120.0


def _open_root(directory: Path) -> int:
    try:
        return os.open(directory, _DIR_FLAGS)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise DriveArchiveRefused(f"{directory} is a symlink or not a directory") from None
        raise DriveArchiveRefused(f"cannot open {directory}: {exc.strerror}") from None


def _assert_same_root(directory: Path, home: Path, root_fd: int) -> None:
    """The path must still name the directory we opened: same (dev, ino), never a symlink, still allowed."""
    _check_allowed_root(directory, home)
    try:
        st = os.lstat(directory)
    except FileNotFoundError:
        raise DriveArchiveRefused(f"{directory} disappeared; nothing removed") from None
    pinned = os.fstat(root_fd)
    if stat.S_ISLNK(st.st_mode) or (st.st_dev, st.st_ino) != (pinned.st_dev, pinned.st_ino):
        raise DriveArchiveRefused(f"{directory} was replaced after it was checked; nothing removed")


# ---------------------------------------------------------------- finalize: stubs, never replacing a file


@dataclass(frozen=True)
class _Owned:
    """A file THIS finalize attempt created in the folder, proven by its inode."""

    name: str
    dev: int
    ino: int


_READ_BLOCK = 8 * 1024 * 1024


def _write_all_at(fd: int, data: bytes, offset: int = 0) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.pwrite(fd, view[written:], offset + written)


def _is_owned(root_fd: int, owned: _Owned) -> bool:
    try:
        st = os.stat(owned.name, dir_fd=root_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == (owned.dev, owned.ino)


def _create_exclusive_at(root_fd: int, name: str, data: bytes) -> _Owned:
    """O_CREAT|O_EXCL|O_NOFOLLOW relative to the pinned folder: an existing name raises, it is never replaced."""
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=root_fd)
    st = os.fstat(fd)
    owned = _Owned(name, st.st_dev, st.st_ino)
    try:
        _write_all_at(fd, data)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        if _is_owned(root_fd, owned):
            os.unlink(name, dir_fd=root_fd)
        raise
    os.close(fd)
    os.fsync(root_fd)
    return owned


def _rewrite_owned(root_fd: int, owned: _Owned, data: bytes) -> bool:
    """Overwrite a stub only through a descriptor proven to be the inode this attempt created."""
    try:
        fd = os.open(owned.name, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root_fd)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (owned.dev, owned.ino):
            return False  # replaced by another file: that file is left exactly as it is
        os.ftruncate(fd, 0)
        _write_all_at(fd, data)
        os.fsync(fd)
        return True
    finally:
        os.close(fd)


def _fallback_name(preferred: str) -> str:
    stem, _, rest = preferred.partition(".")
    return f"{stem}.{secrets.token_hex(4)}.{rest}"


def _publish_owned(root_fd: int, preferred: str, data: bytes, previous: _Owned | None) -> tuple[_Owned, bool]:
    """Publish ``data`` at ``preferred`` without ever replacing a file this attempt cannot prove it wrote.

    ``previous`` (this attempt's own stub) is rewritten in place while it is still that inode.
    Otherwise ``preferred`` is created with O_EXCL; if the name is taken, the existing file stays
    untouched and the stub goes to a unique fallback name. Returns (owned, rewrote_previous).
    """
    if previous is not None and _rewrite_owned(root_fd, previous, data):
        return previous, True
    for name in [preferred] + [_fallback_name(preferred) for _ in range(8)]:
        try:
            return _create_exclusive_at(root_fd, name, data), False
        except FileExistsError:
            continue
    raise DriveArchiveRefused(f"cannot publish {preferred} without replacing an existing file")


def _read_regular_nofollow(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise DriveArchiveRefused(f"{path} is not a regular file")
        chunks, offset = [], 0
        while block := os.pread(fd, _READ_BLOCK, offset):
            chunks.append(block)
            offset += len(block)
        return b"".join(chunks)
    finally:
        os.close(fd)


# ---------------------------------------------------------------- finalize: exclusive access


def _lsof_binary() -> str | None:
    return shutil.which("lsof") or next((p for p in ("/usr/sbin/lsof", "/usr/bin/lsof") if os.path.exists(p)), None)


def _exclusive_access(directory: Path) -> str | None:
    """None when no other process holds anything under ``directory`` open or as its cwd; otherwise why not.

    Runs ``lsof -w -t +D`` with a bounded timeout. It fails closed: a missing lsof, a timeout, any
    diagnostic on stderr, or output that is not a pid list all return a reason, and finalize then
    preserves everything. This process's own descriptors (the pinned folder) are ignored.
    """
    binary = _lsof_binary()
    if binary is None:
        return "lsof is unavailable, so exclusive access could not be checked"
    try:
        proc = subprocess.run(
            [binary, "-w", "-t", "+D", str(directory)],
            capture_output=True,
            text=True,
            timeout=LSOF_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"the exclusive-access check (lsof) did not finish within {LSOF_TIMEOUT_SECONDS:.0f}s"
    except OSError as exc:
        return f"the exclusive-access check (lsof) could not run ({_safe_error(exc)})"
    pids = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode not in (0, 1) or proc.stderr.strip() or not all(pid.isdigit() for pid in pids):
        return f"the exclusive-access check (lsof) failed (exit {proc.returncode})"
    others = sorted({int(pid) for pid in pids} - {os.getpid()})
    if others:
        return "held open (or used as a working directory) by pid " + ", ".join(str(pid) for pid in others)
    return None


# ---------------------------------------------------------------- finalize: quarantine, verify, unlink


def _sha256_fd(fd: int) -> str:
    """sha256 of the whole file behind ``fd``, read from offset 0 (independent of the fd's position)."""
    digest = hashlib.sha256()
    offset = 0
    while block := os.pread(fd, _READ_BLOCK, offset):
        digest.update(block)
        offset += len(block)
    return digest.hexdigest()


def _row_identity(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row.get(k) for k in _IDENTITY_KEYS}


def _entry_matches(parent_fd: int, name: str, row: Mapping[str, Any]) -> bool | None:
    """Stat-level gate before an entry is moved: True if it is what pack recorded, False if changed, None if gone.

    The content (sha256) is re-checked later, from a descriptor on the quarantined inode.
    """
    try:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    actual, expected = _stat_identity(st), _row_identity(row)
    if row.get("hard_link_group"):  # moving another name of this inode changed its ctime; the bytes are re-hashed
        del actual["ctime_ns"], expected["ctime_ns"]
    if _kind(st) != row.get("kind") or st.st_dev != row.get("dev") or actual != expected:
        return False
    if row["kind"] == "l":
        return os.readlink(name, dir_fd=parent_fd) == row.get("linkname")
    return True


def _with_hard_link_groups(entries: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Mark manifest files that share one inode (hard links), and give each one the group's sha256.

    tar stores every name of an inode after the first as a link entry with no data, so pack hashed only
    the first name; and moving any one name into quarantine (a rename) changes the shared inode's ctime.
    Without this, every later name looked "changed after pack" and was kept. A group member is
    stat-checked without ctime and inherits the one sha256 its group recorded; its bytes are still
    re-hashed from its own descriptor before it is unlinked. Same length and order as ``entries``.
    """
    groups: dict[tuple[Any, Any], list[int]] = {}
    for idx, row in enumerate(entries):
        if row.get("kind") == "f":
            groups.setdefault((row.get("dev"), row.get("ino")), []).append(idx)
    marked = list(entries)
    for members in groups.values():
        if len(members) < 2:
            continue
        hashes = {entries[i].get("sha256") for i in members} - {None}
        group_sha = hashes.pop() if len(hashes) == 1 else None  # none, or conflicting: no member can verify
        for i in members:
            marked[i] = {**entries[i], "hard_link_group": True, "sha256": entries[i].get("sha256") or group_sha}
    return marked


def _quarantine_index(name: str) -> int | None:
    return int(name) if len(name) == 8 and name.isdigit() else None


def _restore(q_fd: int, qname: str, parent_fd: int | None, name: str) -> bool:
    """Move a quarantined entry back to its original name, only if that name is still free (link never replaces)."""
    if parent_fd is None:
        return False
    try:
        os.link(qname, name, src_dir_fd=q_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return False  # the name is taken again (or cannot be linked): the entry stays in quarantine
    os.unlink(qname, dir_fd=q_fd)
    return True


def _recover_bytes(fd: int, parent_fd: int | None, name: str, q_fd: int, qname: str) -> None:
    """The inode changed during its unlink: write its current bytes back, to the original name if free."""
    targets = ([(parent_fd, name)] if parent_fd is not None else []) + [(q_fd, f"{qname}.recovered")]
    for dir_fd, target in targets:
        try:
            out = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd)
        except FileExistsError:
            continue
        try:
            offset = 0
            while block := os.pread(fd, _READ_BLOCK, offset):
                _write_all_at(out, block, offset)
                offset += len(block)
            os.fsync(out)
        finally:
            os.close(out)
        return
    raise RuntimeError(f"could not write back the changed bytes of quarantined entry {qname}")


def _verify_and_unlink(q_fd: int, qname: str, row: Mapping[str, Any], parent_fd: int | None, name: str) -> str:
    """Re-verify a quarantined entry from its own descriptor, then unlink it.

    Returns ``removed``, ``gone``, ``mismatch`` (left untouched in quarantine), or ``recovered`` (the
    inode changed during the unlink; its bytes were written back). ``rename`` updates an inode's
    ctime on APFS, so ctime is compared with the manifest before the move (``_entry_matches``) and
    with the descriptor's own fstat across the hash here.
    """
    try:
        st = os.stat(qname, dir_fd=q_fd, follow_symlinks=False)
    except FileNotFoundError:
        return "gone"
    packed = (row.get("dev"), row.get("ino"), row.get("size"), row.get("mtime_ns"))
    if _kind(st) != row.get("kind") or (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != packed:
        return "mismatch"
    if row["kind"] == "l":
        if os.readlink(qname, dir_fd=q_fd) != row.get("linkname"):
            return "mismatch"
        os.unlink(qname, dir_fd=q_fd)
        return "removed"
    if not stat.S_ISREG(st.st_mode):
        return "mismatch"
    fd = os.open(qname, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=q_fd)
    try:
        before = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != packed:
            return "mismatch"
        if _sha256_fd(fd) != row.get("sha256"):
            return "mismatch"
        checked = os.fstat(fd)
        if _stat_identity(checked) != _stat_identity(before):
            return "mismatch"  # written to while it was being hashed
        named = os.stat(qname, dir_fd=q_fd, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != (before.st_dev, before.st_ino):
            return "mismatch"
        os.unlink(qname, dir_fd=q_fd)
        after = os.fstat(fd)  # the descriptor keeps the inode readable after its last name is gone
        if (after.st_size, after.st_mtime_ns) != (checked.st_size, checked.st_mtime_ns) or _sha256_fd(fd) != row.get(
            "sha256"
        ):
            _recover_bytes(fd, parent_fd, name, q_fd, qname)
            return "recovered"
        return "removed"
    finally:
        os.close(fd)


# Where something live can name a path: per-user config and agent settings, launchd jobs (and every checkout's
# tracked files, below). Transcripts, logs and caches mention paths without depending on them, so they are skipped.
_REFERENCE_ROOTS = (".golems", ".config", "Library/LaunchAgents", ".claude", ".codex")
_REFERENCE_SKIP = (
    ".claude/projects",
    ".claude/file-history",
    ".claude/shell-snapshots",
    ".claude/logs",
    ".claude/paste-cache",
    ".claude/todos",
    ".codex/sessions",
    ".codex/archived_sessions",
    ".codex/log",
)
_LOG_SUFFIXES = (".jsonl", ".ndjson", ".log")  # append-only logs under the config roots mention, never depend
_REFERENCE_DELIMS = r"\"'`\s,;()\[\]{}<>|\\"  # what may follow the folder's own name
_REFERENCE_TAIL = 1024  # characters of path text read after the folder name
# Where a named path may end inside the text after it. A path's own text runs to a NUL only: quotes, apostrophes,
# spaces, commas and even newlines can be part of a file name, so EVERY manifest entry the text can name is kept.
_REFERENCE_CUTS = frozenset(" \t\r\n,;:()[]{}|=&#?!./\"'`<>")
_SCAN_CHUNK = 64 << 20  # bigger files are memory-mapped and read in chunks (with overlap); nothing is skipped
_SCAN_OVERLAP = 8 << 10
# Text of any size is read whole; a file with a NUL byte in its first 8 KiB is binary (SQLite history and state,
# images, caches) and is not parsed. On the real M4 home that was most of 68 GiB, and every false "the folder itself
# is named" came from Codex's SQLite history.
_BINARY_SNIFF = 8 << 10
_JSON_ESCAPE = re.compile(r'\\(["\\/bfnrt]|u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|u[0-9a-fA-F]{4})')
_CONTINUATION = re.compile(r"\\\r?\n")  # a shell line continuation: the path goes on on the next line


def _case_insensitive(directory: Path) -> bool:
    """True when this volume treats ``A.MD`` and ``a.md`` as one name (the APFS default)."""
    for probe in (directory, *directory.parents):
        twin = probe.name.swapcase()
        if probe.name and twin != probe.name:
            try:
                return os.path.samefile(probe, probe.with_name(twin))
            except OSError:
                return False
    return False


def _folder(insensitive: bool) -> Callable[[str], str]:
    """How names compare: Unicode NFC always (APFS is normalization-insensitive), plus full case folding."""
    if insensitive:
        return lambda text: unicodedata.normalize("NFC", text).casefold()
    return lambda text: unicodedata.normalize("NFC", text)


def _json_unescaped(text: str) -> str:
    def one(match: re.Match[str]) -> str:
        code = match.group(1)
        if code[0] in "uU" and len(code) == 11:  # a UTF-16 surrogate pair, as json.dumps writes an emoji
            high, low = int(code[1:5], 16), int(code[7:11], 16)
            return chr(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
        if code[0] == "u":
            return chr(int(code[1:], 16))
        return {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}.get(code, code)

    return _JSON_ESCAPE.sub(one, text)


def _percent_decoded(text: str) -> str:
    """``%20``-style escapes decoded (a file: URL names a path that way); invalid UTF-8 is kept as escapes."""
    raw = re.sub(rb"%([0-9A-Fa-f]{2})", lambda m: bytes([int(m.group(1), 16)]), text.encode("utf-8", "surrogateescape"))
    return raw.decode("utf-8", "surrogateescape")


def _text_variants(data: bytes, fold: Callable[[str], str]) -> set[str]:
    """Every spelling a path can hide in, each normalized and folded.

    Raw, line continuations joined, JSON-unescaped, %-decoded, and their combinations. A decoding that cannot
    apply to this text (a lone escaped surrogate, say) drops only that one spelling; it never fails the scan.
    """
    spellings = {data.decode("utf-8", "surrogateescape")}
    for decode in (lambda t: _CONTINUATION.sub("", t), _json_unescaped, _percent_decoded):
        for text in list(spellings):
            try:
                spellings.add(decode(text))
            except (UnicodeError, ValueError):
                continue
    variants = set()
    for text in spellings:
        try:
            variants.add(fold(text))
        except (UnicodeError, ValueError):
            continue
    return variants


def _anchors(directory: Path) -> list[bytes]:
    """ASCII text every spelling of a path into this folder contains, once decoded (the pre-filter, AND-ed)."""
    runs = re.findall(r"[A-Za-z0-9_-]{3,}", directory.name)
    anchors = [max(runs, key=len).lower().encode()] if runs else []
    return anchors + ([b"docs.local"] if "docs.local" in directory.parts else [])


def _anchor_spelling(anchor: bytes, *, ere: bool) -> str:
    """A pattern for ``anchor`` in every spelling the decoder handles, so the pre-filter never drops a reference.

    Each character may be literal, ``%HH`` or ``\\u00HH`` (matched case-insensitively), as a JSON string or a file:
    URL writes it. The Python form also allows a shell line continuation between characters; ``ere`` is the
    extended-regex form for line-based ``git grep`` (no continuation, plain groups).
    """
    group = "(" if ere else "(?:"
    joiner = "" if ere else r"(?:\\\r?\n)?"
    parts = [f"{group}{re.escape(chr(c)) if chr(c) == '.' else chr(c)}|%{c:02x}|\\\\u{c:04x})" for c in anchor]
    return joiner.join(parts)


def _reference_pattern(forms: list[str]) -> re.Pattern[str]:
    """Any of ``forms`` (already normalized and folded), not preceded by a file-name character, then path text.

    The form for a folder under ~/Gits is its path relative to ~/Gits (``repo/docs.local/notes``), so the
    absolute, ``~/`` and ``$HOME/`` spellings all contain it, and so does the relative spelling a skill used.
    The lookbehind stops ``xrepo/...`` matching; the lookahead stops ``notes-2`` matching ``notes``.
    """
    alternatives = "|".join(re.escape(form) for form in forms)
    tail = str(_REFERENCE_TAIL)
    return re.compile(
        r"(?<![A-Za-z0-9._-])(?:"
        + alternatives
        + r")(?=$|[/"
        + _REFERENCE_DELIMS
        + r"])((?:/[^\x00]{0,"
        + tail
        + r"})?)",
        re.DOTALL,
    )


def _candidate(suffix: str) -> str:
    """The text after the folder name: ``""`` names the folder itself, anything else is resolved later."""
    text = suffix[1:]  # drop the "/" (an empty suffix stays empty)
    return "" if not text or text[0] in _REFERENCE_CUTS - {"."} else text


def _scan_file(path: str, size: int, anchors: list[bytes], sink: Callable[[bytes], None]) -> None:
    """Read the whole file (big ones memory-mapped, in overlapping chunks); ``sink`` gets what passes the anchors.

    Every anchor must appear, in any spelling the decoder handles (literal, %HH, \\u00HH, split by a line
    continuation); a file with none of them cannot name the folder, decoded or not.
    """
    spellings = [re.compile(_anchor_spelling(anchor, ere=False).encode(), re.IGNORECASE) for anchor in anchors]

    def passes(data: bytes) -> bool:
        return all(spelling.search(data) for spelling in spellings)

    with open(path, "rb") as handle:
        if b"\0" in handle.read(_BINARY_SNIFF):
            return  # a binary file (SQLite, image, cache) is not configuration text, as drive-offload's inspector rules
        handle.seek(0)
        if size <= _SCAN_CHUNK:
            data = handle.read()
            if passes(data):
                sink(data)
            return
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for start in range(0, size, _SCAN_CHUNK):
                chunk = mapped[start : start + _SCAN_CHUNK + _SCAN_OVERLAP]
                if passes(chunk):
                    sink(chunk)


def _git(repo: Path, *args: str, env: Mapping[str, str]) -> Any:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=dict(env), timeout=300)


def _checkouts(gits: Path, env: Mapping[str, str]) -> list[tuple[Path, Path]]:
    """``(checkout, its main repo)`` for every ~/Gits checkout and every linked worktree git knows (deduplicated)."""
    found: dict[str, tuple[Path, Path]] = {}
    for marker in sorted(gits.glob("*/.git")):
        repo = marker.parent
        found.setdefault(os.path.realpath(repo), (repo, repo))
        if not marker.is_dir():
            continue  # a linked worktree itself: scanned above, its main repo lists it too
        proc = _git(repo, "worktree", "list", "--porcelain", "-z", env=env)  # NUL-separated: any path survives
        if proc.returncode != 0:
            raise DriveArchiveRefused(
                f"live-reference scan: git worktree list failed in {repo} (exit {proc.returncode})"
            )
        for record in proc.stdout.decode("utf-8", "surrogateescape").split("\0"):
            if record.startswith("worktree ") and Path(record[9:]).is_dir():
                found.setdefault(os.path.realpath(record[9:]), (Path(record[9:]), repo))
    return list(found.values())


def live_references(directory: Path, home: Path) -> dict[str, list[str]]:
    """Text that names a path inside ``directory``, mapped to who names it (``""`` = the folder itself).

    "Untouched for 14 days" is not "unused": a real archive removed a requirements file that
    ``~/.golems/ratchet/installed-skills.json`` named, and every guarded receipt on the machine then refused.
    Searched, whole files at any size: ~/.golems, ~/.config, ~/Library/LaunchAgents, ~/.claude and ~/.codex
    (transcripts, logs and caches skipped), symlinks there that point into the folder, and the tracked files of
    every ~/Gits checkout and linked worktree. A path counts in any spelling that contains its path relative to
    ~/Gits (absolute, ``~/``, ``$HOME/`` or bare ``repo/docs.local/...``), in the owning repo's own checkouts also
    as ``docs.local/...``; raw, JSON-escaped or %-encoded; in NFC; and in any letter case on a case-insensitive
    volume. Every spelling's match is kept (an ambiguous text keeps every entry it can name). A directory that
    cannot be read, or a git command that fails, refuses: the scan is all or nothing. Processes holding files
    open are the exclusive-access check's job.
    """
    insensitive = _case_insensitive(directory)
    fold = _folder(insensitive)
    forms, owning_repo, own_forms = _reference_forms(directory, home)
    patterns = {
        False: _reference_pattern([fold(f) for f in forms]),
        True: _reference_pattern([fold(f) for f in [*forms, *own_forms]]),
    }
    anchors = _anchors(directory)
    folder = fold(os.path.normpath(str(directory)))
    found: dict[str, set[str]] = {}

    searched: dict[tuple[bytes, bool], set[str]] = {}  # content digest -> candidates: 416 checkouts share content

    def sink_for(source: str, own: bool) -> Callable[[bytes], None]:
        def sink(data: bytes) -> None:
            data = bytes(data)
            key = (hashlib.sha256(data).digest(), own)
            if key not in searched:
                searched[key] = {
                    _candidate(match.group(1))
                    for text in _text_variants(data, fold)
                    for match in patterns[own].finditer(text)
                }
            for candidate in searched[key]:
                found.setdefault(candidate, set()).add(source)

        return sink

    def unreadable(exc: OSError) -> None:
        raise DriveArchiveRefused(f"live-reference scan could not read {exc.filename}: {exc.strerror}")

    skip = {str(home / rel) for rel in _REFERENCE_SKIP}
    for root in (home / rel for rel in _REFERENCE_ROOTS):
        if not root.is_dir():
            continue
        for current, dirs, files in os.walk(root, onerror=unreadable):
            dirs[:] = [name for name in dirs if os.path.join(current, name) not in skip]
            for name in [*dirs, *files]:
                path = os.path.join(current, name)
                try:
                    st = os.lstat(path)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    target = fold(os.path.normpath(os.path.join(current, os.readlink(path))))
                    if target == folder or target.startswith(folder + "/"):
                        found.setdefault(target[len(folder) + 1 :], set()).add(f"{path} (symlink)")
                elif stat.S_ISREG(st.st_mode) and st.st_size and not name.endswith(_LOG_SUFFIXES):
                    try:
                        _scan_file(path, st.st_size, anchors, sink_for(path, False))
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        unreadable(exc)

    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    gits = home / "Gits"
    owner = os.path.realpath(owning_repo) if owning_repo else None
    # Tracked files: every anchor, in any spelling the decoder handles, somewhere in the file (--all-match); the full
    # decode-and-match runs on every file this lists. (A line continuation splitting an anchor inside a tracked
    # file is the one spelling git grep, being line-based, cannot pre-select.)
    needles = [_anchor_spelling(anchor, ere=True) for anchor in anchors] or ["."]
    for checkout, repo in _checkouts(gits, git_env) if gits.is_dir() else []:
        own = owner is not None and os.path.realpath(repo) == owner
        flags = ["-I", "-l", "-z", "-E", "-i", "--all-match"]
        proc = _git(checkout, "grep", *flags, *[a for n in needles for a in ("-e", n)], env=git_env)
        if proc.returncode not in (0, 1):
            raise DriveArchiveRefused(f"live-reference scan: git grep failed in {checkout} (exit {proc.returncode})")
        for rel_file in filter(None, proc.stdout.split(b"\0")):
            path = checkout / rel_file.decode("utf-8", "surrogateescape")
            source = f"{checkout.name}:{rel_file.decode('utf-8', 'replace')}"
            try:
                _scan_file(str(path), path.stat().st_size, anchors, sink_for(source, own))
            except OSError as exc:
                unreadable(exc)
    return {candidate: sorted(sources) for candidate, sources in found.items()}


def _reference_forms(directory: Path, home: Path) -> tuple[list[str], Path | None, list[str]]:
    """(forms for every source, the owning repo, extra forms for that repo's own tracked files)."""
    try:
        under_gits = directory.relative_to(home / "Gits")
    except ValueError:
        return [str(directory)], None, []
    repo = home / "Gits" / under_gits.parts[0]
    return [str(under_gits)], repo, [str(directory.relative_to(repo))]  # + the bare ``docs.local/<folder>``


def _resolve_candidate(candidate: str, keys: Mapping[str, str]) -> list[str]:
    """EVERY manifest path (``keys`` normalized and folded, like ``candidate``) the text could be naming.

    Not just the longest: a file literally named ``a.md", "other": "x`` must not hide the ``a.md`` a JSON string
    names. Keeping one entry too many is safe; deleting the one named is not.
    """
    ends = [len(candidate), *(i for i in range(len(candidate) - 1, 0, -1) if candidate[i] in _REFERENCE_CUTS)]
    found = {key: rel for end in ends if (rel := keys.get(key := candidate[:end].rstrip("/"))) is not None}
    # A directory the text only passes through on the way to a deeper match is not named itself (``sub/b.json``
    # names b.json, not all of ``sub``); a directory the text ends at is (and keeps everything under it).
    return [rel for key, rel in found.items() if not any(other.startswith(key + "/") for other in found)]


def _referenced_entries(
    entries: list[Mapping[str, Any]], references: Mapping[str, list[str]], insensitive: bool = False
) -> dict[str, list[str]]:
    """Manifest entries a reference names: a file or link, or a directory with everything under it (empty too)."""
    fold = _folder(insensitive)
    keys = {fold(row["rel"]): row["rel"] for row in entries}
    kinds = {row["rel"]: row.get("kind") for row in entries}
    kept: dict[str, list[str]] = {}

    def add(rel: str, sources: list[str]) -> None:
        kept[rel] = sorted({*kept.get(rel, ()), *sources})

    for candidate, sources in references.items():
        for rel in _resolve_candidate(candidate, keys) if candidate else []:
            add(rel, sources)
            if kinds.get(rel) == "d":
                prefix = fold(rel) + "/"
                for row in entries:
                    if fold(row["rel"]).startswith(prefix):
                        add(row["rel"], sources)
    return kept


class _DirChain:
    """Descriptors for the directories of ONE path at a time, so cleanup needs about its depth in descriptors.

    Holding one descriptor per directory hit EMFILE on a real 300k-directory folder (the per-process cap
    is ``kern.maxfilesperproc``). Every directory is opened component by component from the pinned root,
    O_NOFOLLOW, and must still be the inode pack recorded, each time it is re-opened. A directory that is
    gone or replaced is remembered (a replaced one is reported as changed once), and nothing under it is
    touched. Every operation still goes through a descriptor whose identity was checked when it was opened.
    """

    def __init__(self, root_fd: int, entries: list[Mapping[str, Any]], changed: list[str]) -> None:
        self.root_fd = root_fd
        self.rows = {row["rel"]: row for row in entries if row.get("kind") == "d"}
        self.stack: list[tuple[str, int]] = []  # (rel, fd), outermost first; the pinned root is not on it
        self.unusable: set[str] = set()
        self.changed = changed

    def fd(self, rel: str) -> int | None:
        if not rel:
            return self.root_fd
        parts = rel.split("/")
        prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
        if any(prefix in self.unusable for prefix in prefixes):
            return None
        while self.stack and (len(self.stack) > len(prefixes) or self.stack[-1][0] != prefixes[len(self.stack) - 1]):
            os.close(self.stack.pop()[1])
        for prefix in prefixes[len(self.stack) :]:
            parent_fd = self.stack[-1][1] if self.stack else self.root_fd
            row = self.rows.get(prefix)
            if row is None:  # not a directory pack recorded
                self.unusable.add(prefix)
                return None
            try:
                fd = os.open(prefix.rpartition("/")[2], _DIR_FLAGS, dir_fd=parent_fd)
            except FileNotFoundError:
                self.unusable.add(prefix)
                return None
            except OSError as exc:
                if exc.errno not in (errno.ENOTDIR, errno.ELOOP):
                    raise  # EMFILE, EACCES, EIO...: a real error, never mistaken for a replaced directory
                self.unusable.add(prefix)
                self.changed.append(prefix)  # replaced by a symlink or a file
                return None
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != (row.get("dev"), row.get("ino")):
                os.close(fd)
                self.unusable.add(prefix)
                self.changed.append(prefix)
                return None
            self.stack.append((prefix, fd))
        return self.stack[-1][1]

    def close(self) -> None:
        while self.stack:
            os.close(self.stack.pop()[1])


@dataclass
class _Cleanup:
    removed: int = 0
    changed: list[str] = field(default_factory=list)
    note: str | None = None  # why exclusive access was not established, when it was not


def _clean_entries(
    root_fd: int,
    entries: list[Mapping[str, Any]],
    q_fd: int,
    recheck: Callable[[], str | None],
    keep: frozenset[str] = frozenset(),
) -> _Cleanup:
    """Remove ONLY manifest entries that still match, relative to the pinned root fd, never following links.

    Directories are opened component by component with O_NOFOLLOW and must keep their packed inode.
    Each file or link whose stat identity still matches is MOVED (renameat between dir fds) into the
    private quarantine; entries an earlier attempt already quarantined are picked up again. After
    the moves, exclusive access is checked again; then each quarantined entry is re-opened
    O_NOFOLLOW, fstat-checked and re-hashed from that descriptor, and only then unlinked. Any
    mismatch moves it back to its original name if that name is free, else it stays in quarantine.
    Directories are removed only when empty. Entries not in the manifest are never touched.
    """
    result = _Cleanup()
    entries = _with_hard_link_groups(entries)
    changed = result.changed
    dirs = _DirChain(root_fd, entries, changed)

    def parent_of(row: Mapping[str, Any]) -> tuple[int | None, str]:
        parent, _, name = row["rel"].rpartition("/")
        return dirs.fd(parent), name

    try:
        for row in entries:  # pre-order: check every directory once; only the current path stays open
            if row.get("kind") == "d":
                dirs.fd(row["rel"])

        moved: list[tuple[int, str]] = []  # (manifest index, quarantine name)
        for qname in sorted(os.listdir(q_fd)):  # an earlier attempt's quarantine: resume it
            idx = _quarantine_index(qname)
            if idx is not None and idx < len(entries) and entries[idx].get("kind") != "d":
                if entries[idx]["rel"] in keep:  # named by a live reference since: put it back, never delete it
                    parent_fd, name = parent_of(entries[idx])
                    if not _restore(q_fd, qname, parent_fd, name):
                        changed.append(entries[idx]["rel"])
                    continue
                moved.append((idx, qname))
        resumed = {idx for idx, _ in moved}
        for idx, row in enumerate(entries):
            if row.get("kind") == "d" or idx in resumed or row["rel"] in keep:
                continue
            parent_fd, name = parent_of(row)
            if parent_fd is None:
                continue  # its directory was replaced or is gone; whatever is there stays
            matched = _entry_matches(parent_fd, name, row)
            if matched is None:
                continue  # already removed (or never there)
            if not matched:
                changed.append(row["rel"])
                continue
            qname = f"{idx:08d}"
            try:
                os.rename(name, qname, src_dir_fd=parent_fd, dst_dir_fd=q_fd)  # renameat: moves the link, never follows
            except FileNotFoundError:
                continue  # gone since the stat: nothing to remove
            except PermissionError:  # EPERM/EACCES: an immutable flag or a read-only directory; it stays, reported
                changed.append(row["rel"])
                continue
            moved.append((idx, qname))
        os.fsync(q_fd)

        # Nothing is reachable by its old name now; anyone still holding one of these files keeps them all.
        result.note = recheck() if moved else None
        for idx, qname in moved:
            row = entries[idx]
            parent_fd, name = parent_of(row)
            outcome = "mismatch" if result.note else _verify_and_unlink(q_fd, qname, row, parent_fd, name)
            if outcome == "removed":
                result.removed += 1
            elif outcome == "mismatch":
                _restore(q_fd, qname, parent_fd, name)
                changed.append(row["rel"])
            elif outcome == "recovered":
                changed.append(row["rel"])

        for row in reversed(entries):  # deepest directories first
            if row.get("kind") != "d" or row["rel"] in dirs.unusable or row["rel"] in keep:
                continue
            parent_fd, name = parent_of(row)
            if parent_fd is None:
                continue
            try:
                st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                if (st.st_dev, st.st_ino) != (row.get("dev"), row.get("ino")):
                    continue
                os.rmdir(name, dir_fd=parent_fd)
                result.removed += 1
            except OSError:
                pass  # not empty (something kept inside) or gone
    finally:
        dirs.close()
    result.changed = sorted(set(changed))
    return result


def _remaining_leaves(root_fd: int, owned: list[_Owned]) -> list[str]:
    """Every leaf left under the root (files, links, specials, empty dirs), except stubs this attempt owns."""
    leaves: list[str] = []
    owned_names = {item.name: item for item in owned}

    def walk(fd: int, prefix: str) -> None:
        with os.scandir(fd) as it:
            items = sorted(it, key=lambda e: e.name)
        for item in items:
            rel = f"{prefix}{item.name}"
            if not prefix and item.name in owned_names and _is_owned(fd, owned_names[item.name]):
                continue
            if item.is_dir(follow_symlinks=False):
                try:
                    sub = os.open(item.name, _DIR_FLAGS, dir_fd=fd)
                except OSError:
                    leaves.append(rel)
                    continue
                try:
                    before = len(leaves)
                    walk(sub, rel + "/")
                    if len(leaves) == before and not os.listdir(sub):
                        leaves.append(rel + "/")
                finally:
                    os.close(sub)
            else:
                leaves.append(rel)

    walk(root_fd, "")
    return leaves


# ---------------------------------------------------------------- finalize: resumable cleanup intent


def _cleanup_intent_path(state_dir: Path, directory: Path, archive: Path) -> Path:
    key = hashlib.sha256(f"{directory}\0{archive}".encode("utf-8", "surrogateescape")).hexdigest()[:24]
    return state_dir / "cleanups" / f"{key}.json"


def _load_intent(
    path: Path, *, directory: Path, archive: Path, packed: Mapping[str, Any], pinned: os.stat_result
) -> dict[str, Any] | None:
    """The cleanup intent an earlier finalize persisted, only if it is for this exact pack and folder."""
    intent = _read_json(path)
    if intent is None:
        return None
    expected = {
        "local_path": str(directory),
        "archive": str(archive),
        "manifest_sha256": packed.get("manifest_sha256"),
        "archive_sha256": packed.get("sha256"),
        "root": {"dev": pinned.st_dev, "ino": pinned.st_ino},
    }
    if any(intent.get(key) != value for key, value in expected.items()):
        return None
    quarantine = intent.get("quarantine")
    if not isinstance(intent.get("stubs"), dict) or not isinstance(quarantine, dict):
        return None
    name = quarantine.get("name")
    if not isinstance(name, str) or "/" in name or not name.startswith(QUARANTINE_PREFIX):
        return None
    return intent


def _owned_from(value: Any) -> _Owned | None:
    if not isinstance(value, dict):
        return None
    name, dev, ino = value.get("name"), value.get("dev"), value.get("ino")
    if not isinstance(name, str) or "/" in name or name in {"", ".", ".."}:
        return None
    if not isinstance(dev, int) or not isinstance(ino, int):
        return None
    return _Owned(name, dev, ino)


def _open_quarantine(root_fd: int, quarantine: dict[str, Any]) -> int:
    """Create (or re-open, on a resume) the private quarantine directory inside the pinned folder."""
    name = quarantine["name"]
    created = False
    try:
        os.mkdir(name, 0o700, dir_fd=root_fd)
        created = True
    except FileExistsError:
        pass
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=root_fd)
    except OSError:
        raise DriveArchiveRefused(f"{name} is not a directory this cleanup created; resolve it by hand") from None
    st = os.fstat(fd)
    recorded = (quarantine.get("dev"), quarantine.get("ino"))
    if not created and recorded != (st.st_dev, st.st_ino) and (quarantine.get("ino") is not None or os.listdir(fd)):
        os.close(fd)
        raise DriveArchiveRefused(f"{name} is not the quarantine this cleanup created; resolve it by hand")
    if created:
        os.fsync(root_fd)
    quarantine.update(dev=st.st_dev, ino=st.st_ino)
    return fd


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
    root_fd: int | None = None
    q_fd: int | None = None
    try:
        _check_allowed_root(directory, home)
        root_fd = _open_root(directory)  # every later write and removal is relative to THIS directory
        _assert_same_root(directory, home, root_fd)
        packed = _last_ok_row(state_dir, "pack", local_path=str(directory), archive=str(archive))
        if packed is None:
            raise DriveArchiveRefused(f"no pack ledger row for {directory} -> {archive}")
        if _last_ok_row(state_dir, "upload", archive=str(archive)) is None:
            raise DriveArchiveRefused(f"no upload ledger row for {archive}")
        manifest = _load_manifest(packed)
        pinned = os.fstat(root_fd)
        if manifest.get("root") != {"dev": pinned.st_dev, "ino": pinned.st_ino}:
            raise DriveArchiveRefused(f"{directory} is not the directory that was packed (inode changed)")
        entries = manifest["entries"]
        if any(row.get("rel") in {STUB_NAME, STUB_LISTING_NAME} for row in entries):
            raise DriveArchiveRefused(f"{directory} already holds {STUB_NAME}; resolve it by hand")
        excluded = list(manifest.get("excluded") or [])
        skipped = list(manifest.get("skipped_special") or [])
        intent_path = _cleanup_intent_path(state_dir, directory, archive)
        intent = _load_intent(intent_path, directory=directory, archive=archive, packed=packed, pinned=pinned)
        resumed = intent is not None
        # A resumed cleanup changed the tree itself (stubs written, entries removed or quarantined);
        # every entry is still re-checked one by one below, and anything unexpected stays.
        if not resumed and scan_tree(directory).fingerprint() != packed.get("tree_fingerprint"):
            raise DriveArchiveRefused(f"{directory} changed after pack; re-pack before finalizing")
        paths = ArchivePaths(archive)
        if paths.listing.is_symlink() or not paths.listing.is_file():
            raise DriveArchiveRefused(f"{paths.listing} is missing; the stub's restore listing must exist")
        hashes = local_hashes(archive, state_dir)
        if hashes["sha256"] != packed.get("sha256"):
            raise DriveArchiveRefused(f"{archive} sha256 differs from the pack ledger row")
        verified = verify(archive, state_dir=state_dir, service=service)  # LIVE, in this process
        if verified.get("sha256") != packed.get("sha256"):
            raise DriveArchiveRefused(f"{archive} changed during verification (sha256 differs from pack)")
        _assert_same_root(directory, home, root_fd)  # the live request may be slow: check again after it
        references = live_references(directory, home)  # before any change: a reference to the folder refuses
        if "" in references:
            named_by = ", ".join(references[""][:3])
            raise DriveArchiveRefused(f"{directory} itself is named by {named_by}; nothing removed")
        referenced = _referenced_entries(entries, references, _case_insensitive(directory))
        held_at_pack = dict(manifest.get("held") or {})  # never packed: still in the folder, never touched
        in_quarantine: dict[str, Path] = {}  # a resumed run: the rules today must see these bytes too
        quarantine_name = str(((intent or {}).get("quarantine") or {}).get("name") or "")
        quarantine_dir = directory / quarantine_name if quarantine_name.startswith(QUARANTINE_PREFIX) else None
        if quarantine_dir is not None and quarantine_dir.is_dir() and not quarantine_dir.is_symlink():
            for qname in os.listdir(quarantine_dir):
                idx = _quarantine_index(qname)
                if idx is not None and idx < len(entries) and entries[idx].get("kind") != "d":
                    in_quarantine[entries[idx]["rel"]] = quarantine_dir / qname
        rels = [row["rel"] for row in entries]
        held = {**held_at_pack, **_held_entries(directory, rels, home, in_quarantine)}  # the rules today
        listing_bytes = _read_regular_nofollow(paths.listing)
        if intent is None:
            token = secrets.token_hex(8)
            intent = {
                "version": 1,
                "local_path": str(directory),
                "archive": str(archive),
                "listing": str(paths.listing),
                "manifest": packed.get("manifest"),
                "manifest_sha256": packed.get("manifest_sha256"),
                "archive_sha256": packed.get("sha256"),
                "drive_id": verified.get("drive_id"),
                "root": {"dev": pinned.st_dev, "ino": pinned.st_ino},
                "quarantine": {"name": f"{QUARANTINE_PREFIX}{token}"},
                "stubs": {},
                "started_at": _now(),
            }
            _atomic_write_json(intent_path, intent)  # before the first change in the folder: a retry resumes
        listing, _ = _publish_owned(
            root_fd, STUB_LISTING_NAME, listing_bytes, _owned_from(intent["stubs"].get("listing"))
        )
        intent["stubs"]["listing"] = asdict(listing)
        _atomic_write_json(intent_path, intent)
        stub_args = {
            "directory": directory,
            "archive": archive,
            "verified": verified,
            "excluded": excluded,
            "skipped": skipped,
            "referenced": referenced,
            "held": held,
            "listing_name": listing.name,
        }
        stub, _ = _publish_owned(
            root_fd,
            STUB_NAME,
            _stub_text(**stub_args, in_progress=True).encode("utf-8"),
            _owned_from(intent["stubs"].get("stub")),
        )
        intent["stubs"]["stub"] = asdict(stub)
        _atomic_write_json(intent_path, intent)

        cleanup = _Cleanup(note=_exclusive_access(directory))
        if cleanup.note is None:
            q_fd = _open_quarantine(root_fd, intent["quarantine"])
            _atomic_write_json(intent_path, intent)
            cleanup = _clean_entries(
                root_fd, entries, q_fd, lambda: _exclusive_access(directory), keep=frozenset({*referenced, *held})
            )
            os.close(q_fd)
            q_fd = None
            try:
                os.rmdir(intent["quarantine"]["name"], dir_fd=root_fd)
            except OSError:
                pass  # not empty: whatever it still holds is listed under Still here
        expected = [*excluded, *skipped, *referenced, *held]

        def still_present(owned: list[_Owned]) -> list[str]:
            remaining = [
                leaf
                for leaf in _remaining_leaves(root_fd, owned)
                if not any(leaf.rstrip("/") == keep or leaf.startswith(keep + "/") for keep in expected)
            ]
            return sorted({*cleanup.changed, *remaining})

        still_here = still_present([listing, stub])
        final_args = {**stub_args, "note": cleanup.note}
        stub, rewrote = _publish_owned(
            root_fd, STUB_NAME, _stub_text(**final_args, remaining=still_here).encode("utf-8"), stub
        )
        if not rewrote:  # our stub was replaced by a file nobody archived: it stays, and it is listed
            still_here = still_present([listing, stub])
            stub, _ = _publish_owned(
                root_fd, STUB_NAME, _stub_text(**final_args, remaining=still_here).encode("utf-8"), stub
            )
        partial = bool(still_here or cleanup.note or not rewrote)
        if not partial:
            archive.unlink()
            paths.sha256.unlink(missing_ok=True)
            paths.listing.unlink(missing_ok=True)  # its copy is the folder's listing stub now
            intent_path.unlink(missing_ok=True)
    except DriveArchiveRefused as exc:
        append_ledger(state_dir, {**base, "status": "refused", "error": str(exc)})
        raise
    except Exception as exc:
        append_ledger(state_dir, {**base, "status": "failed", "error": _safe_error(exc)})
        raise
    finally:
        if q_fd is not None:
            os.close(q_fd)
        if root_fd is not None:
            os.close(root_fd)
    return append_ledger(
        state_dir,
        {
            **base,
            "status": "partial" if partial else "ok",
            "still_here": still_here,
            "archive_kept": partial,
            "preserved_reason": cleanup.note,
            "resumed": resumed,
            "removed_entries": cleanup.removed,
            "bytes": verified.get("bytes"),
            "sha256": verified.get("sha256"),
            "md5": verified.get("md5"),
            "drive_folder": verified.get("drive_folder"),
            "drive_folder_id": verified.get("drive_folder_id"),
            "drive_id": verified.get("drive_id"),
            "uploaded_at": verified.get("uploaded_at"),
            "verified_at": verified.get("verified_at"),
            "removed_at": _now(),
            "kept_in_place": [*excluded, *skipped, *referenced, *held],
            "kept_referenced": referenced,
            "kept_held": held,
            "stub": str(directory / stub.name),
            "listing_stub": str(directory / listing.name),
        },
    )
