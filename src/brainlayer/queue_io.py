"""JSONL queue for BrainLayer write arbitration.

POSIX publication syncs file data and directory entries; Darwin also flushes the
device cache. Windows runtimes without directory handles warn that directory-entry
durability is unavailable, while still syncing file data before atomic rename.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
import warnings
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PublishedQueueSyncError(OSError):
    """An intent may be visible, but a file or directory sync did not confirm durability."""

    def __init__(self, published_path: Path, error: Exception, identity: tuple[int, int] | None = None):
        self.published_path = published_path
        self.identity = identity
        super().__init__(f"{error}; queue intent published at {published_path}; durability unconfirmed, do not retry")


class WatcherQueuePublishError(OSError):
    """The watcher batch could not be durably queued; retain its inputs for replay."""


class ArchiveCheckpointHeldError(OSError):
    """An archive reread could not be checked against the store; retain the whole batch for replay."""

    source_file: str | None = None


def _safe_source_name(source: str) -> str:
    safe = "".join(char if char.isalnum() or char in {".", "_", "-"} else "_" for char in source)
    return safe.strip("._-") or "queue"


def get_queue_dir(*, override: str | None = None) -> Path:
    from .paths import _guard_test_runtime_path

    env = override if override is not None else os.environ.get("BRAINLAYER_QUEUE_DIR")
    if env:
        return _guard_test_runtime_path(Path(env).expanduser(), source="BRAINLAYER_QUEUE_DIR")
    return _guard_test_runtime_path(Path.home() / ".brainlayer" / "queue", source="canonical queue path")


RECENT_WRITE_GRACE_SECONDS = 180.0


class QueueUnreadable(RuntimeError):
    """Queue activity cannot be ruled out. Only the error kind belongs in receipts."""

    def __init__(self, error: OSError):
        super().__init__(f"queue-unreadable:{type(error).__name__}")


def maintenance_queue_files(queue_dir: Path) -> list[Path]:
    """Unlike Path.glob, surface scan failures so maintenance cannot mistake them for idle."""
    try:
        with os.scandir(queue_dir) as entries:
            return [queue_dir / entry.name for entry in entries if entry.name.endswith(".jsonl")]
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise QueueUnreadable(exc) from None


def recent_queue_writes(
    files: Iterable[Path], now_ts: float, grace_seconds: float = RECENT_WRITE_GRACE_SECONDS
) -> Iterator[Path]:
    """Yield recent publications, tolerating a concurrent drain between listing and stat."""
    for path in files:
        try:
            modified = path.stat().st_mtime
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise QueueUnreadable(exc) from None
        if now_ts - modified < grace_seconds:
            yield path


def _sync_queue_fd(fd: int) -> None:
    os.fsync(fd)
    if sys.platform == "darwin":
        # fsync only reaches the drive cache; ask Darwin to flush it to media.
        import fcntl

        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def _sync_directory(directory: Path) -> None:
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if directory_flag is None:
        if sys.platform != "win32":
            raise OSError("Queue directory sync requires os.O_DIRECTORY on this platform")
        warnings.warn(
            "Windows queue directory-entry durability is unavailable without os.O_DIRECTORY; "
            "file data is still synced before atomic rename",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    fd = os.open(directory, os.O_RDONLY | directory_flag)
    try:
        _sync_queue_fd(fd)
    finally:
        os.close(fd)


def _mkdir_durable(directory: Path) -> None:
    directory = directory.absolute()
    # Existence cannot prove another creator (or a failed attempt) synced the
    # parent entry. Recheck each ancestor, with the filesystem root as anchor.
    if directory.parent == directory:
        return
    _mkdir_durable(directory.parent)
    if not directory.is_dir():
        from .paths import mkdir_runtime_directory

        mkdir_runtime_directory(directory, parents=False)
    _sync_directory(directory.parent)


def _write_synced_queue_file(path: Path, text: str, *, private: bool = False) -> None:
    if private:
        handle = open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600))
    else:
        handle = path.open("x", encoding="utf-8")
    try:
        with handle:
            handle.write(text)
            handle.flush()
            _sync_queue_fd(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def durable_replace_queue_file(path: Path, text: str) -> None:
    """Publish synced replacement bytes before acknowledging the new directory entry."""
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    if path.name.endswith(".jsonl.held"):
        _write_synced_queue_file(temporary, text, private=True)
    else:
        _write_synced_queue_file(temporary, text)
    try:
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _sync_directory(path.parent)


def durable_retire_queue_file(path: Path) -> None:
    """Retire an old name only after its replacement's publication barrier."""
    path.unlink()
    _sync_directory(path.parent)


def enqueue_jsonl_batch(events: list[dict[str, Any]], *, source: str, queue_dir: Path | None = None) -> Path:
    """Atomically append one or more write intents as a JSONL file."""
    if not events:
        raise ValueError("enqueue_jsonl_batch requires at least one event")
    resolved_dir = queue_dir or get_queue_dir()
    _mkdir_durable(resolved_dir)
    now_ms = int(time.time() * 1000)
    queued_at = time.time()
    safe_source = _safe_source_name(source)
    lines = [
        json.dumps(
            {
                **event,
                "source": source,
                "queued_at": queued_at,
            },
            ensure_ascii=True,
        )
        for event in events
    ]
    final_path = resolved_dir / f"{safe_source}-{now_ms}-{uuid.uuid4().hex}.jsonl"
    tmp_path = final_path.with_suffix(".tmp")
    _write_synced_queue_file(tmp_path, "\n".join(lines) + "\n")
    try:
        identity = _queue_file_identity(tmp_path) if source == "watcher" else None
        tmp_path.replace(final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    try:
        _sync_directory(resolved_dir)
    except Exception as error:
        # Preserve the visible intent. Callers must neither acknowledge durable
        # publication nor create a second fallback copy after this boundary.
        raise PublishedQueueSyncError(final_path, error, identity) from error
    return final_path


def enqueue_jsonl(event: dict[str, Any], *, source: str, queue_dir: Path | None = None) -> Path:
    """Atomically append a write intent as a one-line JSONL file."""
    return enqueue_jsonl_batch([event], source=source, queue_dir=queue_dir)


def _with_scrubbed_providers(target: dict[str, Any] | None, providers: list[str]) -> dict[str, Any]:
    """A copy of ``target`` that also names the providers whose credentials were replaced."""
    merged = dict(target or {})
    merged["secret_scrub_redactions"] = sorted({*(merged.get("secret_scrub_redactions") or []), *providers})
    return merged


def mask_queue_tags(event: dict[str, Any], *, scrubbed: bool = False) -> dict[str, Any]:
    """The event with the tags its file may hold: scrubbed, masked, and marked as masked.

    Unchanged while the number mask is off. A mask that fails raises, so raw tags are never queued.
    """
    from .number_mask import MASKED_FIELDS_KEY, enabled, mask_tags_for_storage

    done = event.get(MASKED_FIELDS_KEY) or []
    tags = event.get("tags")
    if not tags or "tags" in done or not enabled():
        return event
    from .pipeline.secret_scrub import scrub_tags

    # A credential goes first: masking digits inside one would hide it from its pattern.
    tags, found = (tags, {}) if scrubbed else scrub_tags(tags, numbers=False)
    event = {**event, "tags": mask_tags_for_storage(tags), MASKED_FIELDS_KEY: [*done, "tags"]}
    if providers := found.get("secret_scrub_redactions"):
        event["metadata"] = _with_scrubbed_providers(event.get("metadata"), providers)
    return event


class StorePreparationError(RuntimeError):
    """Preparation failed before either queue could be used."""


class StoreIdentifierError(ValueError):
    """An identifier cannot be redacted without changing the target."""


def prepare_store_item(item: dict[str, Any]) -> dict[str, Any]:
    """Clean the flat store payload before either queue format is encoded."""
    from .pipeline.secret_scrub import scrub_nested

    clean, findings = scrub_nested(item)
    for key in ("chunk_id", "conversation_id", "supersedes", "entity_id"):
        if clean.get(key) != item.get(key):
            raise StoreIdentifierError(f"store identifier requires redaction ({key})")
    if providers := findings.get("secret_scrub_redactions"):
        clean = _with_scrubbed_providers(clean, providers)
    clean.pop("numbers_masked", None)  # Only the writer can certify tag masking.
    return mask_queue_tags(clean, scrubbed=True)


def enqueue_store(
    *,
    content: str,
    memory_type: str = "note",
    project: str | None = None,
    tags: list[str] | None = None,
    importance: int | None = None,
    created_at: str | None = None,
    source: str = "mcp",
    queue_dir: Path | None = None,
    _fallback_item: dict[str, Any] | None = None,
    **metadata: Any,
) -> Path:
    try:
        item = prepare_store_item(
            {
                **metadata,
                "content": content,
                "memory_type": memory_type,
                "project": project,
                "tags": tags,
                "importance": importance,
                "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            }
        )
    except StoreIdentifierError:
        raise
    except Exception as exc:
        raise StorePreparationError(str(exc)) from exc
    # Share the cleaned values with the legacy writer if publication fails.
    if _fallback_item is not None:
        _fallback_item.update(item)
    event = {
        "kind": "store_memory",
        "chunk_id": item.pop("chunk_id", None) or f"manual-{uuid.uuid4().hex[:16]}",
        **{
            key: item.pop(key, None)
            for key in (
                "content",
                "memory_type",
                "project",
                "tags",
                "importance",
                "created_at",
                "chunk_origin",
                "conversation_id",
                "supersedes",
            )
        },
    }
    if "numbers_masked" in item:
        event["numbers_masked"] = item.pop("numbers_masked")
    event["metadata"] = {key: value for key, value in item.items() if value is not None}
    return enqueue_jsonl(
        event,
        source=source,
        queue_dir=queue_dir,
    )


def _watcher_chunk_event(
    *,
    chunk_id: str,
    content: str,
    metadata: dict[str, Any],
    source_file: str,
    project: str | None,
    content_type: str,
    value_type: str,
    created_at: str,
    conversation_id: str,
    source_end_offset: int | None = None,
    sender: str | None = None,
    tags: list[str] | None = None,
    chunk_origin: str | None = None,
    content_class: str | None = None,
    provenance_class: str | None = None,
    source_class: str | None = None,
    numbers_masked: list[str] | None = None,
    alias_project: str | None = None,
) -> dict[str, Any]:
    event = {
        "kind": "watcher_chunk",
        "chunk_id": chunk_id,
        "content": content,
        "metadata": metadata,
        "source_file": source_file,
        "project": project,
        "content_type": content_type,
        "value_type": value_type,
        "created_at": created_at,
        "conversation_id": conversation_id,
        "sender": sender,
        "tags": tags,
        "chunk_origin": chunk_origin,
    }
    if alias_project is not None:
        event["alias_project"] = alias_project
    if source_end_offset is not None:
        event["source_end_offset"] = int(source_end_offset)
    if content_class is not None:
        event["content_class"] = content_class
    if provenance_class is not None:
        event["provenance_class"] = provenance_class
    if source_class is not None:
        event["source_class"] = source_class
    if numbers_masked is not None:
        event["numbers_masked"] = numbers_masked
    return mask_queue_tags(event)


def enqueue_watcher_chunk(
    *,
    chunk_id: str,
    content: str,
    metadata: dict[str, Any],
    source_file: str,
    project: str | None,
    content_type: str,
    value_type: str,
    created_at: str,
    conversation_id: str,
    source_end_offset: int | None = None,
    sender: str | None = None,
    tags: list[str] | None = None,
    chunk_origin: str | None = None,
    content_class: str | None = None,
    provenance_class: str | None = None,
    source_class: str | None = None,
    numbers_masked: list[str] | None = None,
    alias_project: str | None = None,
    queue_dir: Path | None = None,
) -> Path:
    event = _watcher_chunk_event(
        chunk_id=chunk_id,
        content=content,
        metadata=metadata,
        source_file=source_file,
        project=project,
        content_type=content_type,
        value_type=value_type,
        created_at=created_at,
        conversation_id=conversation_id,
        source_end_offset=source_end_offset,
        sender=sender,
        tags=tags,
        chunk_origin=chunk_origin,
        content_class=content_class,
        provenance_class=provenance_class,
        source_class=source_class,
        numbers_masked=numbers_masked,
        alias_project=alias_project,
    )
    return enqueue_jsonl(event, source="watcher", queue_dir=queue_dir)


def enqueue_watcher_chunks(chunks: list[dict[str, Any]], *, queue_dir: Path | None = None) -> Path:
    events = [_watcher_chunk_event(**chunk) for chunk in chunks]
    try:
        return enqueue_jsonl_batch(events, source="watcher", queue_dir=queue_dir)
    except PublishedQueueSyncError as error:
        # The transcript is the retry log. If rename succeeded and the final
        # sync failed, the drain may have seen the batch. Stable chunk IDs make
        # replay safe without acknowledging a file of unconfirmed durability.
        raise WatcherQueuePublishError(
            f"{error.__cause__}; durability of {error.published_path.name} is unconfirmed"
        ) from error
    except OSError as error:
        raise WatcherQueuePublishError(str(error)) from error


def _queue_file_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino


def confirm_watcher_publication(receipt: PublishedQueueSyncError) -> bool:
    """Retry the directory barrier for an unchanged visible intent.

    The drain may consume or rewrite a file before or during this check. Re-publish
    from the transcript if the original name no longer refers to the original file.
    """
    path = receipt.published_path
    try:
        if receipt.identity is None or _queue_file_identity(path) != receipt.identity:
            return False
        _sync_directory(path.parent)
        return _queue_file_identity(path) == receipt.identity
    except OSError as error:
        raise WatcherQueuePublishError(str(error)) from error


def enqueue_rewind_archive_batch(
    intents: list[dict[str, Any]],
    *,
    queue_dir: Path | None = None,
    detected_at: float | None = None,
) -> Path:
    """Durably queue offset-bounded rewind archival for the single writer."""
    default_detected_at = time.time() if detected_at is None else float(detected_at)
    events: list[dict[str, Any]] = []
    for intent in intents:
        source_file = str(intent.get("filepath") or intent.get("source_file") or "").strip()
        conversation_id = str(intent.get("session_id") or intent.get("conversation_id") or "").strip()
        old_offset = int(intent.get("old_offset", 0))
        new_offset = int(intent.get("new_offset", 0))
        if not source_file or not conversation_id or old_offset <= new_offset or new_offset < 0:
            raise ValueError("rewind archive intent requires a file, session, and decreasing nonnegative offsets")
        events.append(
            {
                "kind": "rewind_archive",
                "source_file": source_file,
                "conversation_id": conversation_id,
                "old_offset": old_offset,
                "new_offset": new_offset,
                "rewind_detected_at": float(intent.get("rewind_detected_at", default_detected_at)),
            }
        )
    return enqueue_jsonl_batch(events, source="watcher-rewind", queue_dir=queue_dir)


def enqueue_hook_chunk(
    *,
    session_id: str,
    content: str,
    chunk_id: str | None = None,
    content_hash: str | None = None,
    project: str | None = None,
    source_file: str | None = None,
    created_at: str | None = None,
    timestamp: float | None = None,
    metadata: dict[str, Any] | None = None,
    numbers_masked: list[str] | None = None,
    queue_dir: Path | None = None,
) -> Path:
    timestamp = timestamp if timestamp is not None else time.time()
    created_at = created_at or datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    event: dict[str, Any] = {
        "kind": "hook_chunk",
        "session_id": session_id,
        "chunk_id": chunk_id,
        "content": content,
        "content_hash": content_hash,
        "project": project,
        "source_file": source_file,
        "created_at": created_at,
        "timestamp": timestamp,
    }
    if metadata:
        event["metadata"] = metadata
    if numbers_masked is not None:
        event["numbers_masked"] = numbers_masked
    return enqueue_jsonl(
        event,
        source="hook",
        queue_dir=queue_dir,
    )


def enqueue_enrichment_update(
    *,
    chunk_id: str,
    enrichment: dict[str, Any],
    content_hash: str | None = None,
    entities: list[Any] | None = None,
    provenance_class: str | None = None,
    chunk_origin: str | None = None,
    enrichment_model: str | None = None,
    enrichment_backend: str | None = None,
    enrichment_version: str | None = None,
    queue_dir: Path | None = None,
) -> Path:
    return enqueue_enrichment_updates(
        [
            {
                "chunk_id": chunk_id,
                "enrichment": enrichment,
                "content_hash": content_hash,
                "entities": entities,
                "provenance_class": provenance_class,
                "chunk_origin": chunk_origin,
                "enrichment_model": enrichment_model,
                "enrichment_backend": enrichment_backend,
                "enrichment_version": enrichment_version,
            }
        ],
        queue_dir=queue_dir,
    )


def _with_masked_tags(enrichment: dict[str, Any]) -> dict[str, Any]:
    # No marker here: the drain masks the whole enrichment, its tags included.
    if not isinstance(enrichment, dict) or not enrichment.get("tags"):
        return enrichment
    return {**enrichment, "tags": mask_queue_tags({"tags": enrichment["tags"]})["tags"]}


def enqueue_enrichment_updates(
    updates: list[dict[str, Any]],
    *,
    queue_dir: Path | None = None,
) -> Path:
    events = [
        {
            "kind": "enrichment_update",
            "chunk_id": update["chunk_id"],
            "enrichment": _with_masked_tags(update["enrichment"]),
            "content_hash": update.get("content_hash"),
            "entities": update.get("entities"),
            "chunk_origin": update.get("chunk_origin"),
            "provenance_class": update.get("provenance_class"),
            "enrichment_model": update.get("enrichment_model"),
            "enrichment_backend": update.get("enrichment_backend"),
            "enrichment_version": update.get("enrichment_version"),
        }
        for update in updates
    ]
    return enqueue_jsonl_batch(events, source="enrichment", queue_dir=queue_dir)
