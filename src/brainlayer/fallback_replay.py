"""Replay docs.local BrainLayer fallback files with origin attribution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from time import monotonic, sleep, time
from typing import Any, Callable

import yaml

_FALLBACK_LOCKS_LOCK = threading.Lock()
_FALLBACK_LOCKS: dict[Path, threading.Lock] = {}


@dataclass(frozen=True)
class FallbackEntry:
    path: Path
    frontmatter: dict[str, Any]
    body: str
    origin_repo_path: Path
    project: str
    hold_reason: str | None = None
    tracked: bool = False


# The brain_store outcomes (AGENTS.md #725), plus HELD for an unverified origin,
# SKIPPED for an already stored file and ERROR for a store that raised.
# STORED/DUPLICATE/MERGED/DEFERRED are all success — a receipt
# that collapses them into "replayed" cannot tell a fresh insert from a no-op.
OUTCOME_STORED = "stored"
OUTCOME_DUPLICATE = "duplicate"
OUTCOME_MERGED = "merged"
OUTCOME_DEFERRED = "deferred"
OUTCOME_REJECTED = "rejected"
OUTCOME_ERROR = "error"
OUTCOME_HELD = "held"
OUTCOME_SKIPPED = "skipped"
# A store that came back with a chunk id but described the write in a word outside
# {stored, duplicate, merged}. `stored` is the strongest claim in the vocabulary and this row has
# not earned it, so it gets its own value and an error naming what the store actually said.
OUTCOME_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class ReplayResult:
    path: Path
    attempted: bool
    chunk_id: str | None
    error: str | None = None
    # What the write actually did. Defaults to SKIPPED so a result built without
    # one never claims a write that did not happen.
    outcome: str = OUTCOME_SKIPPED


@dataclass(frozen=True)
class FallbackInventory:
    structured: list[FallbackEntry]
    legacy: list[Path]
    legacy_entries: list[FallbackEntry] = field(default_factory=list)
    legacy_errors: list[ReplayResult] = field(default_factory=list)
    held: dict[str, str] = field(default_factory=dict)

    def held_summary(self) -> dict[str, Any]:
        return {
            "held_count": len(self.held),
            "held": self.held,
            "held_action": (
                "For tracked notes, name the exact repository folder and project in ~/.config/brainlayer/scopes.yaml. "
                "For a spelling mismatch, rename the folder. For unverified paths, check Git and use a regular file inside a single checkout."
            )
            if self.held
            else None,
        }

    @property
    def pending(self) -> list[FallbackEntry]:
        return [entry for entry in self.structured if is_pending_entry(entry)]

    def summary(self, *, sample_limit: int = 20) -> dict[str, Any]:
        pending = self.pending
        return {
            "green": not pending and not self.legacy and not self.held,
            **self.held_summary(),
            "structured_count": len(self.structured),
            "pending_count": len(pending),
            "legacy_count": len(self.legacy),
            "pending_sample": [str(entry.path) for entry in pending[:sample_limit]],
            "legacy_sample": [str(path) for path in self.legacy[:sample_limit]],
        }


def load_scope_map(scopes_path: Path | None = None) -> dict[str, str]:
    path = scopes_path or Path.home() / ".config" / "brainlayer" / "scopes.yaml"
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    scopes = data.get("scopes") or {}
    return {
        str(Path(prefix).expanduser().resolve()): project.strip()
        for prefix, project in scopes.items()
        if isinstance(prefix, str) and prefix.strip() and isinstance(project, str) and project.strip()
    }


_BUDGET_REASON = "fallback sweep exceeded 20 s"


def _nfc(path: Path) -> Path:
    return Path(unicodedata.normalize("NFC", str(path)))


def _git_files(repo: Path, *, deadline: float | None = None) -> dict[Path, str]:
    """Compare note paths with all tracked names. Known limits are in the private report."""
    git_dir = repo / ".git"
    if repo.is_symlink() or git_dir.is_symlink() or not git_dir.is_dir():
        return {}
    try:
        index = git_dir / "index"
        if index.is_symlink() or (git_dir / "index.lock").exists():
            return {}
        # Require an index for checkouts with history. Known limits are in the private report.
        has_history = (
            (git_dir / "logs/HEAD").exists()
            or (git_dir / "packed-refs").exists()
            or any((git_dir / "refs/heads").iterdir())
            or not (git_dir / "HEAD").read_bytes().startswith(b"ref: refs/heads/")
        )
        if has_history and not index.is_file():
            return {}
        if "docs.local" not in os.listdir(repo):
            return {}
        folders = os.listdir(repo / "docs.local")

        def listing(*options: str) -> bytes:
            timeout = 2 if deadline is None else min(2, deadline - monotonic())
            if timeout <= 0:
                raise TimeoutError
            return subprocess.check_output(
                [
                    "/usr/bin/git",
                    "--no-pager",
                    "--git-dir=.git",
                    "--work-tree=.",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "-c",
                    "core.fsmonitor=false",
                    "-c",
                    "core.untrackedCache=false",
                    "-c",
                    "core.preloadIndex=false",
                    "ls-files",
                    "-z",
                    *(["--with-tree=HEAD"] if has_history else []),
                    "--cached",
                    *options,
                ],
                cwd=repo,
                env={
                    "PATH": "/usr/bin:/bin",
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_OPTIONAL_LOCKS": "0",
                    "GIT_ALLOW_PROTOCOL": "",
                },
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )

        output = listing("-t", "--others", "--", "docs.local/decisions", "docs.local/brain-store-fallback")
        names = listing()
    except (OSError, subprocess.SubprocessError):
        return {}
    if (output and not output.endswith(b"\0")) or (names and not names.endswith(b"\0")):
        return {}
    folded = set()
    for raw in names.split(b"\0")[:-1]:
        name = os.fsdecode(raw)
        if any(part in ("", ".", "..") for part in name.split("/")):
            return {}
        folded.add(str(_nfc(repo / name)).casefold())
    tracked, local, sparse = set(), set(), set()
    for record in output.split(b"\0")[:-1]:
        if not record.startswith((b"? ", b"H ", b"M ", b"S ")):
            return {}
        name = os.fsdecode(record[2:])
        if name in ("docs.local/decisions", "docs.local/brain-store-fallback") or (
            record.startswith(b"? ") and name.endswith("/")
        ):
            continue
        parts = name.split("/")
        if (
            len(parts) < 3
            or parts[0] != "docs.local"
            or parts[1] not in ("decisions", "brain-store-fallback")
            or any(part in ("", ".", "..") for part in parts)
        ):
            return {}
        if record.startswith(b"S "):
            sparse.add(_nfc(repo / name))
        elif parts[1] in folders:
            (local if record.startswith(b"? ") else tracked).add(_nfc(repo / name))
    tracked -= sparse
    folded.update(str(path).casefold() for path in tracked | sparse)
    files = {path: "local" for path in local if str(path).casefold() not in folded}
    files.update(dict.fromkeys(tracked, "tracked"))
    return files


def _safe_note_path(path: Path, repo: Path) -> bool:
    if repo.is_symlink() or path.is_symlink() or not path.is_file():
        return False
    for parent in path.parents:
        if parent == repo:
            return True
        if parent.is_symlink() or os.path.lexists(parent / ".git"):
            return False
    return False


def _has_notes(directory: Path, deadline: float) -> bool:
    legacy = directory.name.casefold() == "brain-store-fallback"
    for path in directory.glob("**/*.md" if legacy else "*.md"):
        if legacy or monotonic() >= deadline or path.is_symlink():
            return True
        frontmatter, _ = _split_frontmatter(path.read_text(encoding="utf-8"))
        if frontmatter.get("intended_brain_store"):
            return True
    return False


def _note_paths(repo: Path, inventory: FallbackInventory, deadline: float) -> Iterator[tuple[Path, bool]]:
    docs = repo / "docs.local"
    if repo.is_symlink() or docs.is_symlink():
        if any((docs / name).is_dir() for name in ("decisions", "brain-store-fallback")):
            inventory.held[str(repo if repo.is_symlink() else docs)] = "symlink"
        return
    names = os.listdir(repo)
    for name in names:
        if name.casefold() == "docs.local" and name != "docs.local":
            actual = repo / name
            if actual.is_dir() and any(
                p.name.casefold() in ("decisions", "brain-store-fallback") and _has_notes(p, deadline)
                for p in actual.iterdir()
            ):
                inventory.held[str(actual)] = "unverified folder spelling"
    if "docs.local" not in names or not docs.is_dir():
        return
    for directory in sorted(docs.iterdir()):
        folder = directory.name.casefold()
        if folder not in ("decisions", "brain-store-fallback"):
            continue
        if directory.is_symlink():
            inventory.held[str(directory)] = "symlink"
            continue
        if folder != directory.name:
            if _has_notes(directory, deadline):
                inventory.held[str(directory)] = "unverified folder spelling"
            continue
        legacy = folder == "brain-store-fallback"
        for path in directory.glob("**/*.md" if legacy else "*.md"):
            if monotonic() >= deadline:
                inventory.held[str(directory)] = _BUDGET_REASON
                break
            if not _safe_note_path(path, repo):
                inventory.held[str(path)] = "unverified note path"
                continue
            yield path, legacy


def inventory_fallbacks(
    gits_root: Path, *, scope_map: dict[str, str], deadline: float | None = None
) -> FallbackInventory:
    if deadline is None:
        deadline = monotonic() + 20
    inventory = FallbackInventory(structured=[], legacy=[])
    if not gits_root.exists():
        return inventory

    repos = sorted(path for path in gits_root.iterdir() if path.is_dir())
    if not repos:
        return inventory
    root = gits_root.resolve()
    targets = {root / repo.name for repo in repos if not repo.is_symlink()}
    start = int(time()) % len(repos)
    for repo in repos[start:] + repos[:start]:
        if repo.is_symlink() and repo.resolve() in targets:
            continue
        if monotonic() >= deadline:
            inventory.held[str(repo)] = _BUDGET_REASON
            continue
        try:
            paths = sorted(_note_paths(repo, inventory, deadline))
        except (OSError, UnicodeError, yaml.YAMLError):
            inventory.held[str(repo)] = "could not list fallback folders"
            continue
        if not paths:
            continue
        files = _git_files(repo, deadline=deadline)
        origin = repo.resolve()
        for path, legacy in paths:
            if monotonic() >= deadline:
                inventory.held[str(path)] = _BUDGET_REASON
                continue
            _inventory_note(inventory, path, origin, files.get(_nfc(path)), scope_map, legacy=legacy)
    return inventory


def _inventory_note(
    inventory: FallbackInventory, path: Path, origin: Path, kind: str | None, scope_map: dict[str, str], *, legacy: bool
) -> None:
    reason = _hold_reason(kind, origin, scope_map)
    try:
        entry = _parse_note(path, origin, kind, scope_map, reason)
        if legacy:
            entry = _as_legacy(entry)
    except Exception as exc:
        if reason:
            inventory.held[str(path)] = reason
        else:
            inventory.legacy.append(path)
            inventory.legacy_errors.append(
                ReplayResult(path, True, None, error=f"legacy parse failed: {exc}", outcome=OUTCOME_ERROR)
            )
        return

    if not legacy and not entry.frontmatter.get("intended_brain_store"):
        return
    if reason and not is_pending_entry(entry) and _stored_chunk_id(entry.frontmatter):
        return
    if reason:
        inventory.held[str(path)] = reason
    elif not legacy:
        inventory.structured.append(entry)
    elif not entry.frontmatter.get("intended_brain_store") or is_pending_entry(entry):
        inventory.legacy.append(path)
        inventory.legacy_entries.append(entry)


def _hold_reason(kind: str | None, origin: Path, scope_map: dict[str, str]) -> str | None:
    if kind == "tracked":
        return None if scope_map.get(str(origin)) else "tracked file in an unnamed repository"
    if kind != "local":
        return "Git could not verify the note path"
    return None


def _parse_note(
    path: Path, origin: Path, kind: str | None, scope_map: dict[str, str], reason: str | None
) -> FallbackEntry:
    frontmatter, body = _split_frontmatter(path.read_text(encoding="utf-8"))
    project = _resolve_project(path, frontmatter=frontmatter, origin_repo_path=origin, scope_map=scope_map)
    entry = FallbackEntry(path, frontmatter, body, origin, project, reason, tracked=kind == "tracked")
    if kind == "tracked" and not reason:
        marked = _as_legacy(entry) if _is_legacy_fallback_path(path) else entry
        if not _stored_chunk_id(frontmatter) or is_pending_entry(marked):
            entry = replace(entry, project=scope_map[str(origin)])
    return entry


class DrainGitCache(dict[Path, dict[Path, str]]):
    """One Git budget for classification and post-commit marks in a drain cycle."""

    deadline: float | None = None

    def __missing__(self, repo: Path) -> dict[Path, str]:
        if self.deadline is None:
            self.deadline = monotonic() + 2
        self[repo] = _git_files(repo, deadline=self.deadline)
        return self[repo]


def parse_fallback_file(
    path: Path,
    *,
    scope_map: dict[str, str] | None = None,
    git_cache: dict[Path, dict[Path, str]] | None = None,
) -> FallbackEntry:
    repo = _heuristic_repo_root(path)
    if not _safe_note_path(path, repo):
        raise ValueError("unverified fallback note path")
    if git_cache is None:
        git_cache = {}
    try:
        files = git_cache[repo]
    except KeyError:
        files = git_cache[repo] = _git_files(repo)
    kind = files.get(_nfc(path))
    origin = repo.resolve()
    scopes = load_scope_map() if scope_map is None else scope_map
    return _parse_note(path, origin, kind, scopes, _hold_reason(kind, origin, scopes))


def is_pending_entry(entry: FallbackEntry) -> bool:
    if not entry.frontmatter.get("intended_brain_store"):
        return False
    chunk_id = str(entry.frontmatter.get("chunk_id") or "").strip()
    if not chunk_id:
        return True
    replayed_body_sha256 = str(entry.frontmatter.get("replayed_body_sha256") or "").strip()
    if replayed_body_sha256:
        return replayed_body_sha256 != _body_sha256(entry.body)
    if chunk_id.startswith("fallback-") and chunk_id != _fallback_chunk_id(entry):
        return True
    return False


def replay_entry(
    entry: FallbackEntry,
    *,
    store_func: Callable[..., Any],
    replayed_by: str,
) -> ReplayResult:
    if entry.hold_reason:
        return ReplayResult(entry.path, False, None, error=entry.hold_reason, outcome=OUTCOME_HELD)
    try:
        store_kwargs = {
            "content": entry.body,
            "memory_type": str(entry.frontmatter.get("memory_type") or "note"),
            "project": entry.project,
            "tags": _normalize_tags(entry.frontmatter.get("tags")),
            "importance": entry.frontmatter.get("importance"),
            "created_at": str(entry.frontmatter.get("timestamp") or ""),
            "fallback_source_path": str(entry.path),
            "origin_repo_path": str(entry.origin_repo_path),
            "replayed_by": replayed_by,
        }
        if entry.frontmatter.get("chunk_origin"):
            store_kwargs["chunk_origin"] = entry.frontmatter["chunk_origin"]
        result = store_func(**store_kwargs)
    except Exception as exc:
        try:
            _write_replay_attempt(entry, chunk_id=entry.frontmatter.get("chunk_id") or None)
        except Exception as write_exc:
            return ReplayResult(
                path=entry.path,
                attempted=True,
                chunk_id=None,
                error=f"store failed: {exc}; write_replay_attempt failed: {write_exc}",
                outcome=OUTCOME_ERROR,
            )
        return ReplayResult(path=entry.path, attempted=True, chunk_id=None, error=str(exc), outcome=OUTCOME_ERROR)

    chunk_id = _extract_chunk_id(result)
    if not chunk_id:
        error = "store result did not include a chunk_id"
        try:
            _write_replay_attempt(entry, chunk_id=None)
        except Exception as exc:
            error = f"{error}; write_replay_attempt failed: {exc}"
        # A store that answered `error` described its own failure; `rejected` is a different state in
        # #725 and putting the wrong word in the receipt is the thing this PR exists to stop. A store
        # that returned nothing at all still has no word for itself, so that stays `rejected`.
        said = _raw_store_outcome(result)
        outcome = OUTCOME_ERROR if said == OUTCOME_ERROR else OUTCOME_REJECTED
        return ReplayResult(path=entry.path, attempted=True, chunk_id=None, error=error, outcome=outcome)

    outcome = _store_outcome(result)
    outcome_error = _unresolved_outcome_error(result) if outcome == OUTCOME_UNRESOLVED else None

    try:
        _write_replay_attempt(entry, chunk_id=chunk_id, trust_chunk_id=True)
    except Exception as exc:
        return ReplayResult(
            path=entry.path,
            attempted=True,
            chunk_id=chunk_id,
            error=f"stored chunk_id={chunk_id} but failed to update fallback frontmatter: {exc}",
            outcome=outcome,
        )

    return ReplayResult(path=entry.path, attempted=True, chunk_id=chunk_id, outcome=outcome, error=outcome_error)


def _is_already_queued_locked(latest: FallbackEntry) -> bool:
    """Marker says queued, the row is still pending, and the queue file is still there.

    One definition, because two callers need it: `queue_entry` short-circuits on it, and the
    startup sweep must not spend its bound on files that would only hit that short-circuit.
    """
    chunk_id = _fallback_chunk_id(latest)
    queued = str(latest.frontmatter.get("queued_chunk_id") or "").strip()
    queued_path = _queued_queue_path(latest)
    return queued == chunk_id and is_pending_entry(latest) and (queued_path is None or queued_path.exists())


def is_already_queued(entry: FallbackEntry) -> bool:
    """Advisory read of `_is_already_queued_locked` for batch selection.

    Advisory on purpose: `queue_entry` re-checks under the file lock, so a race here costs a wasted
    slot, never a double enqueue.
    """
    return _is_already_queued_locked(_latest_entry(entry))


def queue_entry(
    entry: FallbackEntry,
    *,
    enqueue_func: Callable[..., Any],
    replayed_by: str,
    source: str = "fallback-replay",
    wait_for_marker: bool = True,
) -> ReplayResult:
    if entry.hold_reason:
        return ReplayResult(entry.path, False, None, error=entry.hold_reason, outcome=OUTCOME_HELD)
    with _fallback_marker_file_lock(entry.path, wait=wait_for_marker):
        latest = _latest_entry(entry)
        chunk_id = _fallback_chunk_id(latest)
        pending = is_pending_entry(latest)
        if _is_already_queued_locked(latest):
            # Already on the queue from an earlier run; the drain still owes us the commit.
            return ReplayResult(path=entry.path, attempted=True, chunk_id=chunk_id, outcome=OUTCOME_DEFERRED)

        stored = _stored_chunk_id(latest.frontmatter)
        if stored and not pending and _fallback_chunk_matches(latest, stored):
            return ReplayResult(path=entry.path, attempted=True, chunk_id=stored, outcome=OUTCOME_SKIPPED)
        if not pending:
            return ReplayResult(path=entry.path, attempted=False, chunk_id=None, outcome=OUTCOME_SKIPPED)

        from .ingest_guard import deliberate_refusal
        from .pipeline.secret_scrub import scrub_for_storage

        try:
            cleaned, _ = scrub_for_storage(latest.body.strip())
            refusal = deliberate_refusal(cleaned, {"chunk_id": chunk_id})
        except Exception:
            return ReplayResult(entry.path, False, None, error="could not clean fallback note", outcome=OUTCOME_ERROR)
        if refusal:
            return ReplayResult(entry.path, False, None, error=refusal, outcome=OUTCOME_HELD)

        try:
            queue_path = enqueue_func(
                content=latest.body,
                memory_type=str(latest.frontmatter.get("memory_type") or "note"),
                project=latest.project,
                tags=_normalize_tags(latest.frontmatter.get("tags")),
                importance=latest.frontmatter.get("importance"),
                created_at=_json_safe_scalar(latest.frontmatter.get("timestamp")) or None,
                source=source,
                chunk_id=chunk_id,
                fallback_source_path=str(latest.path),
                origin_checked=True,
                origin_repo_path=str(latest.origin_repo_path),
                replayed_by=replayed_by,
                chunk_origin=latest.frontmatter.get("chunk_origin"),
            )
        except Exception as exc:
            try:
                _write_replay_attempt_locked(latest, chunk_id=None)
            except Exception as write_exc:
                return ReplayResult(
                    path=entry.path,
                    attempted=True,
                    chunk_id=None,
                    error=f"queue failed: {exc}; write_replay_attempt failed: {write_exc}",
                    outcome=OUTCOME_ERROR,
                )
            return ReplayResult(path=entry.path, attempted=True, chunk_id=None, error=str(exc), outcome=OUTCOME_ERROR)

        try:
            _write_queue_attempt_locked(latest, chunk_id=chunk_id, queue_path=queue_path)
        except Exception as exc:
            return ReplayResult(
                path=entry.path,
                attempted=True,
                chunk_id=chunk_id,
                error=f"queued chunk_id={chunk_id} but failed to update fallback frontmatter: {exc}",
                outcome=OUTCOME_DEFERRED,
            )

    # The row is durably queued; the drain turns it into stored/duplicate/merged later.
    return ReplayResult(path=entry.path, attempted=True, chunk_id=chunk_id, outcome=OUTCOME_DEFERRED)


def enqueue_pending_fallbacks(
    *,
    gits_root: Path,
    scope_map: dict[str, str],
    enqueue_func: Callable[..., Any],
    replayed_by: str,
    limit: int,
) -> dict[str, Any]:
    """Put up to ``limit`` pending fallback files onto the durable queue.

    The bound is the point. A backlog that grows faster than it drains would be
    re-enqueued in full on every daemon start, so the sweep takes a fixed batch and
    reports what it left behind — a partial drain that says so beats a flood.

    Writes go to the queue, never to the DB: the drain stays the single writer, and
    it is the drain that later marks each file stored.
    """
    if limit <= 0:
        raise ValueError(f"fallback replay limit must be positive, got {limit}")

    deadline = monotonic() + 20
    inventory = inventory_fallbacks(gits_root.expanduser(), scope_map=scope_map, deadline=deadline)
    deadline = monotonic() + 20
    pending = inventory.pending
    # A file stays in `inventory.pending` until the DRAIN marks its chunk_id, so a file already on
    # the queue is still pending. Spending the bound on those would let a head of already-queued
    # files starve the unqueued tail across a KeepAlive restart loop, forever.
    awaiting = []
    for entry in pending:
        if monotonic() >= deadline:
            inventory.held[str(entry.path)] = _BUDGET_REASON
            awaiting.append(entry)
        elif not is_already_queued(entry):
            awaiting.append(entry)
    results = []
    attempted = 0
    for entry in awaiting:
        # A refused file stays pending and is met again on every start. It must not use up the bound either.
        if attempted >= limit:
            break
        if monotonic() >= deadline:
            inventory.held[str(entry.path)] = _BUDGET_REASON
            continue
        try:
            result = queue_entry(entry, enqueue_func=enqueue_func, replayed_by=replayed_by, wait_for_marker=False)
        except _MarkerBusy:
            inventory.held[str(entry.path)] = "marker busy, retry next sweep"
            continue
        results.append(result)
        attempted += result.attempted

    counts: dict[str, int] = {}
    for result in results:
        counts[result.outcome] = counts.get(result.outcome, 0) + 1
    queued = sum(1 for result in results if result.outcome == OUTCOME_DEFERRED and not result.error)
    # A batch entry that turned SKIPPED under the lock -- stored, or no longer pending, between the
    # inventory and `queue_entry` -- is resolved, not owed. Counting it as remaining would overstate
    # the backlog the next start actually selects.
    skipped = sum(1 for result in results if result.outcome == OUTCOME_SKIPPED and not result.error)

    return {
        **inventory.held_summary(),
        "refused": {str(r.path): r.error for r in results if r.outcome == OUTCOME_HELD},
        "cleaning_failures": sum(r.error == "could not clean fallback note" for r in results),
        "pending_before": len(pending),
        # Pending, but the drain already owes the commit: not this sweep's work.
        "already_queued": len(pending) - len(awaiting),
        "awaiting_queue": len(awaiting),
        "legacy_count": len(inventory.legacy),
        "limit": limit,
        "attempted": attempted,
        "queued": queued,
        # Files that still need a queue slot after this sweep. Counts the ones the bound did not
        # reach AND the ones that errored -- an errored file is still owed and will be back next
        # start, so reporting it as progress would be the same lie this lane exists to remove.
        "remaining": max(0, len(awaiting) - queued - skipped),
        "errors": sum(1 for result in results if result.error and result.outcome != OUTCOME_HELD),
        "outcome_counts": dict(sorted(counts.items())),
    }


def legacy_entry_from_path(
    path: Path,
    *,
    scope_map: dict[str, str] | None = None,
) -> FallbackEntry:
    return _as_legacy(parse_fallback_file(path, scope_map=scope_map))


def _as_legacy(entry: FallbackEntry) -> FallbackEntry:
    frontmatter = dict(entry.frontmatter)
    frontmatter.setdefault("intended_brain_store", True)
    frontmatter["legacy_brain_store_fallback"] = True
    frontmatter.setdefault("importance", _infer_legacy_importance(entry.body))
    frontmatter.setdefault("tags", ["legacy-fallback", "brain-store-fallback", entry.project])
    frontmatter.setdefault("timestamp", _infer_legacy_timestamp(entry.path))
    frontmatter.setdefault("reason", "legacy_brain_store_fallback")
    return replace(entry, frontmatter=frontmatter)


def queue_legacy_entry(
    entry: FallbackEntry,
    *,
    enqueue_func: Callable[..., Any],
    replayed_by: str,
    source: str = "fallback-replay",
) -> ReplayResult:
    return queue_entry(entry, enqueue_func=enqueue_func, replayed_by=replayed_by, source=source)


def _fallback_chunk_id(entry: FallbackEntry) -> str:
    stable = json.dumps(
        {
            "path": os.path.relpath(entry.path.resolve(), entry.origin_repo_path.resolve()),
            "body": entry.body,
            "timestamp": _json_safe_scalar(entry.frontmatter.get("timestamp")),
            "project": entry.project,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "fallback-" + hashlib.sha256(stable.encode("utf-8")).hexdigest()[:16]


def remapped_fallback_id(path: Path, old_project: str, old_id: str) -> str | None:
    """Prove that only the project changed between a held ID and the source's stored marker."""
    repo = _heuristic_repo_root(path)
    if not path.is_absolute() or path.suffix != ".md" or "docs.local" not in path.parts or ".." in path.parts:
        return None
    try:
        if not _safe_note_path(path, repo) or path.stat().st_nlink != 1:
            return None
        frontmatter, body = _split_frontmatter(path.read_text(encoding="utf-8"))
        project = frontmatter.get("project")
        marker = _stored_chunk_id(frontmatter)
        if not marker or not isinstance(project, str) or project == old_project:
            return None
        entry = FallbackEntry(path, frontmatter, body, repo, project)
        if _is_legacy_fallback_path(path):
            entry = _as_legacy(entry)
        if marker == _fallback_chunk_id(entry) and old_id == _fallback_chunk_id(replace(entry, project=old_project)):
            return marker
    except (OSError, ValueError, RuntimeError, TypeError, yaml.YAMLError):
        pass  # An unreadable or edited source is never proof of storage.
    return None


def _body_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def mark_fallback_stored(
    path: Path,
    *,
    chunk_id: str,
    project: str | None = None,
    origin_repo_path: Path | None = None,
    scope_map: dict[str, str] | None = None,
    git_cache: dict[Path, dict[Path, str]] | None = None,
) -> None:
    entry = parse_fallback_file(path, scope_map=scope_map, git_cache=git_cache)
    if _is_legacy_fallback_path(path):
        entry = _as_legacy(entry)
    if entry.hold_reason:
        raise ValueError(entry.hold_reason)
    entry = replace(
        entry, origin_repo_path=origin_repo_path or entry.origin_repo_path, project=project or entry.project
    )
    # Publication can race the queued marker. Allow a short handoff after
    # commit, sharing one deadline across the thread and file locks.
    with _fallback_marker_file_lock(entry.path, timeout=1.0):
        _write_replay_attempt_locked(entry, chunk_id=chunk_id)


def _latest_entry(entry: FallbackEntry) -> FallbackEntry:
    # Refresh only the editable fields. The walk already verified the origin and project.
    if not _safe_note_path(entry.path, _heuristic_repo_root(entry.path)):
        raise ValueError("unverified fallback note path")
    frontmatter, body = _split_frontmatter(entry.path.read_text(encoding="utf-8"))
    if _is_legacy_fallback_path(entry.path):
        for key, value in entry.frontmatter.items():
            frontmatter.setdefault(key, value)
    return replace(entry, frontmatter=frontmatter, body=body)


def _stored_chunk_id(frontmatter: dict[str, Any]) -> str:
    return str(frontmatter.get("chunk_id") or "").strip()


def _fallback_chunk_matches(entry: FallbackEntry, chunk_id: Any) -> bool:
    text = str(chunk_id or "").strip()
    return not text.startswith("fallback-") or text == _fallback_chunk_id(entry)


def _is_legacy_fallback_path(path: Path) -> bool:
    return "brain-store-fallback" in path.parts


def _queued_queue_path(entry: FallbackEntry) -> Path | None:
    value = str(entry.frontmatter.get("queued_queue_path") or "").strip()
    if not value:
        return None
    return Path(value).expanduser()


def _resolved_queue_path(queue_path: Any) -> str | None:
    if not queue_path:
        return None
    return str(Path(queue_path).expanduser().resolve())


def _write_queue_attempt(entry: FallbackEntry, *, chunk_id: Any, queue_path: Any = None) -> None:
    with _fallback_marker_file_lock(entry.path):
        _write_queue_attempt_locked(entry, chunk_id=chunk_id, queue_path=queue_path)


def _write_queue_attempt_locked(entry: FallbackEntry, *, chunk_id: Any, queue_path: Any = None) -> None:
    latest = _latest_entry(entry)
    pending = is_pending_entry(latest)
    stored = _stored_chunk_id(latest.frontmatter)
    if stored and not pending and _fallback_chunk_matches(latest, stored):
        return
    if not pending:
        return
    if chunk_id and not _fallback_chunk_matches(latest, chunk_id):
        return
    updated = _frontmatter_with_resolved_project(latest)
    updated["retry_attempted"] = True
    updated["queued_chunk_id"] = chunk_id
    updated["queued_queue_path"] = _resolved_queue_path(queue_path)
    updated["chunk_id"] = None
    _write_frontmatter(latest.path, updated, latest.body)


def _write_replay_attempt(entry: FallbackEntry, *, chunk_id: Any, trust_chunk_id: bool = False) -> None:
    with _fallback_marker_file_lock(entry.path):
        _write_replay_attempt_locked(entry, chunk_id=chunk_id, trust_chunk_id=trust_chunk_id)


def _write_replay_attempt_locked(entry: FallbackEntry, *, chunk_id: Any, trust_chunk_id: bool = False) -> None:
    latest = _latest_entry(entry)
    pending = is_pending_entry(latest)
    stored = _stored_chunk_id(latest.frontmatter)
    if not chunk_id and not pending and stored and _fallback_chunk_matches(latest, stored):
        return
    if chunk_id and not pending:
        return
    if chunk_id and latest.body != entry.body:
        raise RuntimeError("fallback body changed before replay writeback")
    if chunk_id and not trust_chunk_id and not _fallback_chunk_matches(latest, chunk_id):
        raise RuntimeError("fallback chunk marker changed before replay writeback")
    if not pending:
        return
    updated = _frontmatter_with_resolved_project(latest)
    updated["retry_attempted"] = True
    updated["chunk_id"] = chunk_id or None
    if chunk_id:
        updated.pop("queued_chunk_id", None)
    if trust_chunk_id and chunk_id:
        updated["replayed_body_sha256"] = _body_sha256(latest.body)
    _write_frontmatter(latest.path, updated, latest.body)


class _MarkerBusy(BlockingIOError):
    pass


@contextmanager
def _fallback_marker_file_lock(path: Path, *, wait: bool = True, timeout: float | None = None):
    lock_path = path.with_name(f".{path.name}.lock")
    resolved_lock_path = lock_path.resolve()
    with _FALLBACK_LOCKS_LOCK:
        thread_lock = _FALLBACK_LOCKS.setdefault(resolved_lock_path, threading.Lock())
    deadline = monotonic() + timeout if timeout is not None else None
    if not thread_lock.acquire(blocking=wait, timeout=timeout if timeout is not None else -1):
        raise _MarkerBusy(f"Fallback marker busy: {path}")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as lock_file:
            locked = False
            try:
                import fcntl

                flags = fcntl.LOCK_EX
                if not wait or deadline is not None:
                    flags |= fcntl.LOCK_NB
                while True:
                    try:
                        fcntl.flock(lock_file.fileno(), flags)
                        locked = True
                        break
                    except BlockingIOError as exc:
                        remaining = deadline - monotonic() if deadline is not None else 0
                        if remaining <= 0:
                            raise _MarkerBusy(f"Fallback marker busy: {path}") from exc
                        sleep(min(0.02, remaining))
            except ImportError:
                pass
            try:
                yield
            finally:
                if locked:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        thread_lock.release()


def _frontmatter_with_resolved_project(entry: FallbackEntry) -> dict[str, Any]:
    updated = dict(entry.frontmatter)
    if entry.project:
        updated["project"] = entry.project
    return updated


def _normalize_tags(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, list | tuple | set):
        return [_json_safe_scalar(value)]
    return [_json_safe_scalar(item) for item in value]


def _infer_legacy_importance(body: str) -> int:
    patterns = (
        r"\bimportance\s*[:=]\s*(10|[1-9])\b",
        r"\bimp\s*[:=]\s*(10|[1-9])\b",
        r"\[imp\s*:\s*(10|[1-9])\]",
        r"\(imp\s*(10|[1-9])\)",
    )
    for pattern in patterns:
        match = re.search(pattern, body, flags=re.I)
        if match:
            return int(match.group(1))
    return 7


def _infer_legacy_timestamp(path: Path) -> str:
    match = re.search(r"(20\d{2}-\d{2}-\d{2})", str(path))
    if match:
        return f"{match.group(1)}T00:00:00Z"
    return ""


def _json_safe_scalar(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def numeric_importance(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not re.match(r"\A---\r?\n", text):
        return {}, text
    match = re.match(r"\A---\r?\n(.*?)(?:\r?\n---(?:\r?\n|\Z))(.*)\Z", text, flags=re.S)
    if not match:
        return {}, text
    frontmatter_text = match.group(1)
    frontmatter = yaml.safe_load(frontmatter_text) or {}
    if not isinstance(frontmatter, dict):
        frontmatter = {}
    if "importance" in frontmatter and numeric_importance(frontmatter["importance"]) is None:
        frontmatter["importance"] = None
    raw_timestamp = _raw_frontmatter_scalar(frontmatter_text, "timestamp")
    if raw_timestamp:
        frontmatter["timestamp"] = raw_timestamp
    return frontmatter, match.group(2)


def _raw_frontmatter_scalar(frontmatter_text: str, key: str) -> str | None:
    prefix = f"{key}:"
    for line in frontmatter_text.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip().strip("\"'")
    return None


def _heuristic_repo_root(path: Path) -> Path:
    # Anchor at docs.local even for a missing or nested checkout. Never walk up to
    # a different repository to infer permission.
    return next((parent.parent for parent in path.parents if parent.name == "docs.local"), path.parent)


def _resolve_project(
    path: Path,
    *,
    frontmatter: dict[str, Any],
    origin_repo_path: Path,
    scope_map: dict[str, str],
) -> str:
    explicit = frontmatter.get("project") or frontmatter.get("scope")
    if explicit:
        return str(explicit)

    if not scope_map:
        return origin_repo_path.name
    candidates = [str(origin_repo_path), str(path.resolve())]
    matches: list[tuple[int, str]] = []
    for prefix, project in scope_map.items():
        expanded = str(Path(prefix).expanduser().resolve())
        for candidate in candidates:
            if candidate == expanded or candidate.startswith(expanded + os.sep):
                matches.append((len(expanded), project))
    if matches:
        matches.sort(key=lambda item: item[0], reverse=True)
        return matches[0][1]
    return origin_repo_path.name


# The three words that describe a write that actually resolved. `mcp/store_handler.py:603-606`
# draws the same line: `_store_receipt` "handles resolved writes only".
_RESOLVED_STORE_OUTCOMES = frozenset({OUTCOME_STORED, OUTCOME_DUPLICATE, OUTCOME_MERGED})


def _raw_store_outcome(result: Any) -> str | None:
    raw = result.get("outcome") if isinstance(result, dict) else getattr(result, "outcome", None)
    return None if raw is None else str(raw).strip().lower()


def _store_outcome(result: Any) -> str:
    """The write store_memory reports.

    ABSENT is the one case that defaults, and it defaults to ``stored`` exactly as
    ``mcp/store_handler.py:1126`` does -- a store predating the field still committed a write.

    A value that is PRESENT and not a resolved write is never remapped to ``stored``. The MCP path
    raises on those (``store_handler.py:601-606``); raising here would abandon the rest of a 122-file
    batch for one odd row, so the row gets ``unresolved`` and carries the raw word in its error.
    Either way the claim is not upgraded, which is the whole point of a receipt.
    """
    raw = result.get("outcome") if isinstance(result, dict) else getattr(result, "outcome", None)
    if raw is None:
        return OUTCOME_STORED
    # A blank or whitespace value is PRESENT. `mcp/store_handler.py` takes it through
    # `result.get("outcome", "stored")` unchanged and `_store_receipt` then rejects it, so treating
    # it as `stored` here is fail-open on the strongest claim -- the same defect one layer down.
    text = str(raw).strip().lower()
    if text in _RESOLVED_STORE_OUTCOMES:
        return text
    return OUTCOME_UNRESOLVED


def _unresolved_outcome_error(result: Any) -> str:
    raw = result.get("outcome") if isinstance(result, dict) else getattr(result, "outcome", None)
    return (
        f"store returned a chunk_id but described the write as {raw!r}, which is not one of "
        f"{sorted(_RESOLVED_STORE_OUTCOMES)}; recorded as {OUTCOME_UNRESOLVED} rather than assumed stored"
    )


def _extract_chunk_id(result: Any) -> str | None:
    if isinstance(result, dict):
        value = result.get("id") or result.get("chunk_id")
        return str(value) if value else None
    value = getattr(result, "id", None) or getattr(result, "chunk_id", None)
    return str(value) if value else None


def _write_frontmatter(path: Path, frontmatter: dict[str, Any], body: str) -> None:
    rendered = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp_path.open("x", encoding="utf-8") as stream:
        stream.write(f"---\n{rendered}\n---\n{body}")
    tmp_path.replace(path)
