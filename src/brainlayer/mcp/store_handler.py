"""Store, update, and digest MCP handlers."""

import asyncio
import fcntl
import json
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

import apsw
from mcp.types import CallToolResult, TextContent

from .. import pending_store
from ..number_mask import mask_tags_for_storage, mask_value_for_storage
from ..paths import mkdir_runtime_directory
from ..pending_store import is_personal_content as _is_personal_content
from ..queue_io import PublishedQueueSyncError, StoreIdentifierError, StorePreparationError
from ._format import STORE_OUTCOMES, format_digest_result, format_store_result
from ._shared import (
    _auto_importance,
    _detect_memory_type,
    _error_result,
    _get_embedding_model,
    _get_vector_store,
    _normalize_project_name,
    logger,
)

# Retry settings for DB lock resilience
_RETRY_MAX_ATTEMPTS = 4
_retry_delay = 0.15  # base delay in seconds (exposed for test patching)
_QUEUE_MAX_SIZE = 100
_DEFAULT_STORE_BUSY_BUDGET_MS = 400
_MAX_APSW_BUSY_TIMEOUT_MS = 2_147_483_647
_STORE_BUSY_TIMEOUT_LOCK = threading.Lock()
_NO_EXEC_TRACE = object()
_fsync = os.fsync


class StoreRejected(ValueError):
    """A pre-write content gate refused the request; nothing was written.

    REJECTED tells an agent "nothing was stored ... Do NOT retry the same
    content". That is only safe to say when no write has happened, so the gates
    that can truthfully say it get their own exception type. A bare ValueError
    from anywhere in the write path -- including this PR's own outcome-vocabulary
    guards, which fire AFTER the commit -- must never be turned into REJECTED
    (PR725 review, MUST-FIX 1).
    """


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    if value <= 0 or value > _MAX_APSW_BUSY_TIMEOUT_MS:
        return default
    return value


def _store_busy_budget_ms() -> int:
    return _positive_int_env("BRAINLAYER_STORE_BUSY_BUDGET_MS", _DEFAULT_STORE_BUSY_BUDGET_MS)


def _store_busy_deadline() -> float:
    return time.monotonic() + (_store_busy_budget_ms() / 1000)


def _is_lock_error(exc: BaseException) -> bool:
    from ..runtime_store import SchemaFingerprintMismatch
    from ..vector_store import WriterInUseError

    text = str(exc).lower()
    return (
        isinstance(exc, apsw.BusyError)
        or isinstance(exc, WriterInUseError)
        or isinstance(exc, SchemaFingerprintMismatch)
        or "locked" in text
        or "busy" in text
        or "sqlite prepare failed" in text
    )


def _new_manual_chunk_id() -> str:
    return f"manual-{uuid.uuid4().hex[:16]}"


def _reservation_created_at(item: dict) -> str | None:
    raw_created_at = item.get("created_at")
    if raw_created_at:
        return str(raw_created_at)
    raw_queued_at = item.get("queued_at")
    if raw_queued_at is None:
        return None
    if isinstance(raw_queued_at, int | float):
        return datetime.fromtimestamp(float(raw_queued_at), timezone.utc).isoformat()
    return str(raw_queued_at)


async def _brain_digest(
    content: str | None = None,
    title: str | None = None,
    project: str | None = None,
    participants: list[str] | None = None,
    mode: str = "digest",
    **_legacy_options: object,
) -> CallToolResult:
    """Handle brain_digest tool call."""
    # Validate inputs before initializing DB connection
    if mode == "enrich":
        return _error_result("Enrichment has been retired. Use brain_digest to ingest or connect content locally.")
    if mode not in ("digest", "connect"):
        return _error_result(f"Unknown brain_digest mode: {mode}")
    if _legacy_options.keys() - {"limit"}:
        return _error_result("Unknown brain_digest option")
    if not content or not content.strip():
        return _error_result(f"content is required for brain_digest mode='{mode}'")

    store = _get_vector_store()

    try:
        from ..pipeline.digest import digest_connect, digest_content

        model = _get_embedding_model()
        loop = asyncio.get_event_loop()
        norm_project = _normalize_project_name(project) if project else None

        if mode == "connect":
            result = await loop.run_in_executor(
                None,
                lambda: digest_connect(
                    content=content,
                    store=store,
                    embed_fn=model.embed_query,
                    title=title,
                    project=norm_project,
                    participants=participants,
                ),
            )
        else:
            result = await loop.run_in_executor(
                None,
                lambda: digest_content(
                    content=content,
                    store=store,
                    embed_fn=model.embed_query,
                    title=title,
                    project=norm_project,
                    participants=participants,
                ),
            )
        formatted = format_digest_result(result)
        return CallToolResult(content=[TextContent(type="text", text=formatted)])
    except ValueError as e:
        return _error_result(str(e))
    except Exception as e:
        return _error_result(f"Digest failed: {e}")


async def _store_new(
    content: str,
    memory_type: str | None = None,
    project: str | None = None,
    tags: list[str] | None = None,
    importance: int | None = None,
    confidence_score: float | None = None,
    outcome: str | None = None,
    reversibility: str | None = None,
    files_changed: list[str] | None = None,
    entity_id: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    file_path: str | None = None,
    function_name: str | None = None,
    line_number: int | None = None,
    supersedes: str | None = None,
    agent_id: str | None = None,
    conversation_id: str | None = None,
):
    """Wrapper for _store with auto-type detection and auto-importance."""
    resolved_type = memory_type or _detect_memory_type(content)
    resolved_importance = importance if importance is not None else _auto_importance(content)
    # Tag chunk with agent identity for per-agent scoping
    if agent_id:
        tags = list(tags or [])
        agent_tag = f"agent:{agent_id}"
        if agent_tag not in tags:
            tags.append(agent_tag)
    if resolved_type == "issue" and status is None:
        status = "open"
    return await _store(
        content=content,
        memory_type=resolved_type,
        project=project,
        tags=tags,
        importance=resolved_importance,
        confidence_score=confidence_score,
        outcome=outcome,
        reversibility=reversibility,
        files_changed=files_changed,
        entity_id=entity_id,
        status=status,
        severity=severity,
        file_path=file_path,
        function_name=function_name,
        line_number=line_number,
        supersedes=supersedes,
        conversation_id=conversation_id,
    )


async def _brain_update(
    action: str,
    chunk_id: str,
    content: str | None = None,
    tags: list[str] | None = None,
    importance: int | None = None,
    merge_chunk_ids: list[str] | None = None,
):
    """Update, archive, or merge memories. Retries on BusyError."""
    # Before the embedding, so the vector describes the stored text.
    content, tags = mask_value_for_storage(content), mask_tags_for_storage(tags)
    last_err = None
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            store = _get_vector_store()

            if action == "archive":
                ok = store.archive_chunk(chunk_id)
                if not ok:
                    return _error_result(f"Chunk not found: {chunk_id}")
                return [TextContent(type="text", text=json.dumps({"action": "archived", "chunk_id": chunk_id}))]

            elif action == "update":
                existing = store.get_chunk(chunk_id)
                if not existing:
                    return _error_result(f"Chunk not found: {chunk_id}")

                embedding = None
                if content is not None:
                    loop = asyncio.get_running_loop()
                    model = _get_embedding_model()
                    embedding = await loop.run_in_executor(None, model.embed_query, content)

                ok = store.update_chunk(
                    chunk_id=chunk_id,
                    content=content,
                    tags=tags,
                    importance=float(importance) if importance is not None else None,
                    embedding=embedding,
                )
                if not ok:
                    return _error_result(f"Update failed for: {chunk_id}")

                result = {"action": "updated", "chunk_id": chunk_id, "fields": []}
                if content is not None:
                    result["fields"].append("content")
                if tags is not None:
                    result["fields"].append("tags")
                if importance is not None:
                    result["fields"].append("importance")
                return [TextContent(type="text", text=json.dumps(result))]

            elif action == "merge":
                if not merge_chunk_ids:
                    return _error_result("merge requires merge_chunk_ids (the duplicates to archive)")
                keeper = store.get_chunk(chunk_id)
                if not keeper:
                    return _error_result(f"Keeper chunk not found: {chunk_id}")
                archived = []
                failed = []
                for dup_id in merge_chunk_ids:
                    ok = store.archive_chunk(dup_id)
                    if ok:
                        archived.append(dup_id)
                    else:
                        failed.append(dup_id)
                result = {"action": "merged", "kept": chunk_id, "archived": archived, "failed": failed}
                return [TextContent(type="text", text=json.dumps(result))]

            else:
                return _error_result(f"Unknown action: {action}. Use update, archive, or merge.")

        except Exception as e:
            is_lock_error = isinstance(e, apsw.BusyError) or "locked" in str(e).lower() or "busy" in str(e).lower()
            if is_lock_error and attempt < _RETRY_MAX_ATTEMPTS - 1:
                delay = _retry_delay * (2**attempt)
                logger.warning(
                    "brain_update BusyError (attempt %d/%d), retrying in %.2fs", attempt + 1, _RETRY_MAX_ATTEMPTS, delay
                )
                await asyncio.sleep(delay)
                last_err = e
                continue
            logger.error("brain_update failed: %s", e)
            return _error_result(f"brain_update error: {e}")

    return _error_result(f"brain_update failed after {_RETRY_MAX_ATTEMPTS} retries: {last_err}")


def _old_note_refusal(chunk: dict, old_id: str) -> str:
    if (successor := chunk.get("superseded_by")) is not None:
        return f"Old note {old_id} was already superseded by {successor}"
    if chunk.get("archived_at") is not None or chunk.get("status") == "archived":
        return f"Old note {old_id} is archived"
    if (keeper := chunk.get("aggregated_into")) is not None:
        return f"Old note {old_id} was folded into {keeper}"
    if chunk.get("status") == "superseded":
        return f"Old note {old_id} was superseded"
    if chunk.get("invalid_at") is not None:
        return f"Old note {old_id} is invalid"
    if chunk.get("status") not in (None, "active"):
        return f"Old note {old_id} is inactive"
    return f"Supersede failed for: {old_id}"


async def _brain_supersede(
    old_chunk_id: str,
    new_chunk_id: str,
    safety_check: str = "auto",
    confirm: bool = False,
):
    """Mark old chunk as superseded by new chunk. Retries on BusyError."""
    if safety_check not in ("auto", "confirm"):
        return _error_result("safety_check must be 'auto' or 'confirm'")

    last_err = None
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            store = _get_vector_store()

            old_chunk = store.get_chunk(old_chunk_id, include_archived=True, include_invalid=True)
            if not old_chunk:
                return _error_result(f"Old chunk not found: {old_chunk_id}")
            # Let the writer verify the exact replay on its own transaction snapshot.
            if (
                old_chunk.get("aggregated_into") is not None
                or old_chunk.get("invalid_at") is not None
                or (old_chunk.get("archived_at") is not None and old_chunk.get("superseded_by") != new_chunk_id)
            ):
                return _error_result(_old_note_refusal(old_chunk, old_chunk_id))
            new_chunk = store.get_chunk(new_chunk_id)
            if not new_chunk:
                return _error_result(f"New chunk not found: {new_chunk_id}")

            # Safety gate: personal content requires explicit confirmation
            if safety_check == "auto" and _is_personal_content(old_chunk):
                return [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "action": "confirm_required",
                                "reason": "Old chunk contains personal data — requires safety_check='confirm' and confirm=true",
                                "old_chunk_id": old_chunk_id,
                                "old_preview": (old_chunk.get("content") or "")[:200],
                                "new_chunk_id": new_chunk_id,
                            }
                        ),
                    )
                ]

            if safety_check == "confirm" and not confirm:
                return [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "action": "confirm_required",
                                "old_chunk_id": old_chunk_id,
                                "old_preview": (old_chunk.get("content") or "")[:200],
                                "new_chunk_id": new_chunk_id,
                                "new_preview": (new_chunk.get("content") or "")[:200],
                                "instruction": "Re-call with confirm=true to proceed",
                            }
                        ),
                    )
                ]

            ok = store.supersede_chunk(old_chunk_id, new_chunk_id)
            if not ok:
                current = store.get_chunk(old_chunk_id, include_archived=True, include_invalid=True)
                return _error_result(_old_note_refusal(current or {}, old_chunk_id))

            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "action": "superseded",
                            "old_chunk_id": old_chunk_id,
                            "new_chunk_id": new_chunk_id,
                        }
                    ),
                )
            ]

        except Exception as e:
            is_lock_error = isinstance(e, apsw.BusyError) or "locked" in str(e).lower() or "busy" in str(e).lower()
            if is_lock_error and attempt < _RETRY_MAX_ATTEMPTS - 1:
                delay = _retry_delay * (2**attempt)
                logger.warning(
                    "brain_supersede BusyError (attempt %d/%d), retrying in %.2fs",
                    attempt + 1,
                    _RETRY_MAX_ATTEMPTS,
                    delay,
                )
                await asyncio.sleep(delay)
                last_err = e
                continue
            logger.error("brain_supersede failed: %s", e)
            return _error_result(f"brain_supersede error: {e}")
    return _error_result(f"brain_supersede failed after {_RETRY_MAX_ATTEMPTS} retries: {last_err}")


async def _brain_archive(
    chunk_id: str,
    reason: str | None = None,
):
    """Archive a chunk (soft-delete with timestamp). Retries on BusyError."""
    last_err = None
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            store = _get_vector_store()

            chunk = store.get_chunk(chunk_id)
            if not chunk:
                return _error_result(f"Chunk not found: {chunk_id}")

            ok = store.archive_chunk(chunk_id)
            if not ok:
                return _error_result(f"Archive failed for: {chunk_id}")

            result = {"action": "archived", "chunk_id": chunk_id}
            if reason:
                result["reason"] = reason
            return [TextContent(type="text", text=json.dumps(result))]

        except Exception as e:
            is_lock_error = isinstance(e, apsw.BusyError) or "locked" in str(e).lower() or "busy" in str(e).lower()
            if is_lock_error and attempt < _RETRY_MAX_ATTEMPTS - 1:
                delay = _retry_delay * (2**attempt)
                logger.warning(
                    "brain_archive BusyError (attempt %d/%d), retrying in %.2fs",
                    attempt + 1,
                    _RETRY_MAX_ATTEMPTS,
                    delay,
                )
                await asyncio.sleep(delay)
                last_err = e
                continue
            logger.error("brain_archive failed: %s", e)
            return _error_result(f"brain_archive error: {e}")
    return _error_result(f"brain_archive failed after {_RETRY_MAX_ATTEMPTS} retries: {last_err}")


def _get_pending_store_path():
    """Path for the store queue buffer file."""
    from ..paths import get_db_path

    return get_db_path().parent / "pending-stores.jsonl"


def _atomic_rewrite_pending_store(path, lines: list[bytes], snapshot: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.writelines(lines)
        f.flush()
        _fsync(f.fileno())
    if path.read_bytes() != snapshot:
        tmp.unlink()
        logger.warning("Pending stores changed outside the lock, keeping the whole file")
        return
    tmp.replace(path)
    _fsync_directory(path.parent)


def _fsync_directory(path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        _fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _pending_store_file_lock(path):
    mkdir_runtime_directory(path.parent)
    lock_path = _pending_store_lock_path(path)
    with open(lock_path, "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _pending_store_lock_path(path):
    return path.parent / f".{path.name}.lock"


def _queue_store(item: dict):
    """Buffer a store request without reading or trimming acknowledged lines."""
    from ..queue_io import enqueue_store, prepare_store_item

    item = {**item, "created_at": _reservation_created_at(item) or datetime.now(timezone.utc).isoformat()}
    fallback = {}
    try:
        return enqueue_store(**item, source="mcp", _fallback_item=fallback)
    except (PublishedQueueSyncError, StoreIdentifierError, StorePreparationError):
        raise
    except Exception:
        logger.debug("Unified queue write failed; falling back to pending-stores.jsonl", exc_info=True)

    item = fallback or prepare_store_item(item)
    # BrainBar expects a boolean for a fully masked note, not a list of fields.
    item.pop("numbers_masked", None)
    item["queue_id"] = str(uuid.uuid4())
    item["chunk_id"] = item.get("chunk_id") or _new_manual_chunk_id()
    item["queued_at"] = datetime.now(timezone.utc).isoformat()
    path = _get_pending_store_path()
    line = json.dumps(item).encode() + b"\n"
    may_replay = False
    try:
        with _pending_store_file_lock(path):
            try:
                with open(path, "a+b") as f:
                    # Frame a torn tail separately, as the Swift appender does.
                    if f.tell():
                        f.seek(-1, os.SEEK_END)
                        if f.read(1) != b"\n":
                            f.write(b"\n")
                    # Replay accepts a complete JSON object even without its final LF.
                    record_end = f.tell() + len(line) - 1
                    may_replay = True
                    f.write(line)
                    f.flush()
                    _fsync(f.fileno())
            except OSError:
                # Close can finish a failed flush. Only a proven short record
                # makes retry safe. A failed stat leaves may_replay true.
                if may_replay:
                    may_replay = path.stat().st_size >= record_end
                raise
    except OSError as exc:
        # Even releasing the lock can fail after publication.
        if may_replay:
            # The caller is told not to retry, so the note depends on this replay.
            _schedule_pending_store_replay()
            raise PublishedQueueSyncError(path, exc) from exc
        raise

    return path


def _queue_has_background_pressure() -> bool:
    """Return true when background queue work is already pending.

    The interactive MCP store path should reserve through the durable queue
    instead of opening a writer connection behind background drain/enrichment
    work. This check is intentionally cheap: finding any queued JSONL file is
    enough signal that drain owns the persistence lane.
    """
    if os.environ.get("PYTEST_CURRENT_TEST") and "BRAINLAYER_QUEUE_DIR" not in os.environ:
        return False
    try:
        from ..queue_io import get_queue_dir

        queue_dir = get_queue_dir()
        return next(queue_dir.glob("*.jsonl"), None) is not None
    except OSError:
        return False


def _interactive_queue_reason() -> str | None:
    if os.environ.get("BRAINLAYER_ARBITRATED") == "1":
        return "ARBITRATED"
    if os.environ.get("BRAINLAYER_INTERACTIVE_STORE_QUEUE") == "1":
        return "INTERACTIVE_PRIORITY"
    if _queue_has_background_pressure():
        return "INTERACTIVE_PRIORITY"
    return None


def _clear_hybrid_search_cache_if_loaded() -> None:
    search_repo = sys.modules.get("brainlayer.search_repo")
    if search_repo is None:
        return
    clear_cache = getattr(search_repo, "clear_hybrid_search_cache", None)
    if clear_cache is not None:
        clear_cache()


def _nothing_was_written(store, chunk_id: str) -> bool:
    """True when the reserved chunk is provably absent from the DB.

    REJECTED and its "nothing was stored" promise may only be returned when this
    holds. If the check itself cannot run we answer False: an unverifiable claim
    about the disk is exactly what MUST-FIX 1 was about.
    """
    if store is None:
        return True
    try:
        row = store.conn.cursor().execute("SELECT 1 FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not verify %s was not written: %s", chunk_id, exc)
        return False
    return row is None


def _store_receipt(chunk_id: str, *, outcome: str, related: list) -> tuple[str, dict]:
    """Build the (text, structured) pair for a write that resolved to a chunk.

    `stored_new` is the one boolean an agent needs: False means the content is
    already in BrainLayer under `chunk_id` and re-storing it is wrong.
    """
    if outcome not in STORE_OUTCOMES:
        raise ValueError(f"unknown store outcome {outcome!r}; expected one of {', '.join(STORE_OUTCOMES)}")
    if outcome not in ("stored", "duplicate", "merged"):
        # DEFERRED has its own receipt builder; REJECTED and ERROR resolve to no
        # chunk at all, so neither belongs on this path.
        raise ValueError(f"_store_receipt handles resolved writes only, got {outcome!r}")
    structured = {
        "chunk_id": chunk_id,
        "status": outcome.upper(),
        "stored_new": outcome == "stored",
        "related": related,
    }
    return format_store_result(chunk_id, outcome=outcome), structured


def _rejected_store_result(reason: str) -> CallToolResult:
    """Content the store gates refused. Nothing was written; retrying is futile."""
    return _error_result(format_store_result(None, outcome="rejected", reason=reason))


def _error_store_result(reason: str) -> CallToolResult:
    """The write failed outright. Unlike DEFERRED, nothing is queued for later."""
    return _error_result(format_store_result(None, outcome="error", reason=reason))


def _deferred_store_receipt(chunk_id: str, queue_path, *, reason: str = "DB_BUSY") -> dict:
    action = "queued_for_replay" if str(queue_path).endswith("pending-stores.jsonl") else "queued_for_drain"
    if action == "queued_for_replay":
        _schedule_pending_store_replay()
    return {
        "chunk_id": chunk_id,
        "queued": True,
        "status": "DEFERRED",
        "related": [],
        "deferred": {
            "status": "DEFERRED",
            "reason": reason,
            "chunk_id": chunk_id,
            "queue_path": str(queue_path),
            "action": action,
        },
    }


def _connection_busy_timeout_ms(conn) -> int | None:
    if conn is None:
        return None
    try:
        row = conn.cursor().execute("PRAGMA busy_timeout").fetchone()
        return int(row[0])
    except Exception:
        return None


def _set_connection_busy_timeout(conn, timeout_ms: int | None) -> None:
    if conn is None or timeout_ms is None:
        return
    try:
        conn.setbusytimeout(max(1, min(timeout_ms, _MAX_APSW_BUSY_TIMEOUT_MS)))
    except Exception:
        logger.debug("Failed to set store busy timeout", exc_info=True)


def _connection_exec_trace(conn):
    if conn is None or not hasattr(conn, "getexectrace"):
        return _NO_EXEC_TRACE
    try:
        return conn.getexectrace()
    except Exception:
        logger.debug("Failed to read store exec trace", exc_info=True)
        return _NO_EXEC_TRACE


def _set_connection_exec_trace(conn, trace) -> None:
    if conn is None or not hasattr(conn, "setexectrace") or trace is _NO_EXEC_TRACE:
        return
    try:
        conn.setexectrace(trace)
    except Exception:
        logger.debug("Failed to set store exec trace", exc_info=True)


def _is_store_busy_cleanup_statement(statement) -> bool:
    if not isinstance(statement, str):
        return False
    sql = statement.lstrip().upper()
    return sql.startswith("ROLLBACK") or sql.startswith("RELEASE")


def _run_connection_exec_trace(trace, cursor, statement, bindings):
    if trace is _NO_EXEC_TRACE or trace is None:
        return True
    result = trace(cursor, statement, bindings)
    return True if result is None else result


def _remaining_store_busy_budget_ms(deadline: float) -> int:
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        raise apsw.BusyError("brain_store busy budget exceeded")
    return max(1, min(remaining_ms, _MAX_APSW_BUSY_TIMEOUT_MS))


@contextmanager
def _temporary_store_busy_timeout(conn, deadline: float):
    if conn is None:
        yield
        return

    timeout_ms = _remaining_store_busy_budget_ms(deadline)
    acquired = _STORE_BUSY_TIMEOUT_LOCK.acquire(timeout=max(timeout_ms, 1) / 1000)
    if not acquired:
        raise apsw.BusyError("brain_store busy_timeout lock wait exceeded")

    original_busy_timeout_ms = _connection_busy_timeout_ms(conn)
    original_exec_trace = _connection_exec_trace(conn)

    def refresh_timeout(cursor, statement, bindings):
        if _is_store_busy_cleanup_statement(statement):
            return _run_connection_exec_trace(original_exec_trace, cursor, statement, bindings)
        _set_connection_busy_timeout(conn, _remaining_store_busy_budget_ms(deadline))
        return _run_connection_exec_trace(original_exec_trace, cursor, statement, bindings)

    try:
        timeout_ms = _remaining_store_busy_budget_ms(deadline)
        _set_connection_busy_timeout(conn, timeout_ms)
        _set_connection_exec_trace(conn, refresh_timeout)
        yield
    finally:
        _set_connection_exec_trace(conn, original_exec_trace)
        _set_connection_busy_timeout(conn, original_busy_timeout_ms)
        _STORE_BUSY_TIMEOUT_LOCK.release()


_pending_replay_lock = threading.Lock()
_pending_replay_active = False


def _has_replayable_content(item) -> bool:
    return isinstance(item, dict) and isinstance(item.get("content"), str) and "\0" not in item["content"]


def _pending_store_has_data(path) -> bool:
    """Recovery-only lines stay on disk but must not keep the retry worker alive."""
    with _pending_store_file_lock(path):
        try:
            with path.open("rb") as pending:
                for line in pending:
                    try:
                        item = json.loads(line.decode("utf-8-sig"))
                    except (ValueError, RecursionError):
                        continue
                    if _has_replayable_content(item):
                        return True
        except FileNotFoundError:
            # A concurrent flush may have removed the file between probes.
            return False
        except OSError as exc:
            # An unreadable queue may still contain an acknowledged note.
            logger.warning("Could not read pending stores, keeping replay armed: %s", exc)
            return True
    return False


def rearm_stranded_pending_stores() -> bool:
    """Re-arm legacy replay if a prior process left a readable note behind.
    Returns True when a replay was armed.

    Runtime replay for agent writes is owned by BrainBar; this helper remains for
    the Python library write path and regression tests only.
    """
    path = _get_pending_store_path()
    if _pending_store_has_data(path):
        _schedule_pending_store_replay()
        return True
    return False


def _schedule_pending_store_replay() -> None:
    """The legacy pending-stores.jsonl fallback has no daemon watching it, but a
    DEFERRED receipt promises automatic persistence — so schedule a bounded
    background replay instead of waiting for an unrelated later store."""
    global _pending_replay_active
    with _pending_replay_lock:
        if _pending_replay_active:
            return
        _pending_replay_active = True

    def _replay() -> None:
        global _pending_replay_active
        try:
            from ..paths import get_db_path
            from ..runtime_store import open_writer_store

            # Retry while readable notes remain: a fixed window would re-strand the
            # queue behind a persistent schema mismatch or long enrichment hold.
            delay = 2.0
            while True:
                time.sleep(delay)
                delay = min(delay * 2, 180.0)
                path = _get_pending_store_path()
                if not _pending_store_has_data(path):
                    break
                store = None
                try:
                    store = open_writer_store(get_db_path())
                    _flush_pending_stores(store, None)
                except Exception:
                    logger.debug("Deferred pending-store replay attempt failed", exc_info=True)
                finally:
                    if store is not None:
                        store.close()
        finally:
            with _pending_replay_lock:
                _pending_replay_active = False
        # A concurrent fallback may append between our last empty check and the
        # flag clear above; re-arm rather than strand that write.
        path = _get_pending_store_path()
        if _pending_store_has_data(path):
            _schedule_pending_store_replay()

    threading.Thread(target=_replay, daemon=True).start()


_HELD = object()


def _store_unavailable(exc: BaseException) -> bool:
    """The store refused, not this note. By type only: an error about one note can carry any words."""
    from ..runtime_store import SchemaFingerprintMismatch
    from ..vector_store import WriterInUseError

    return isinstance(
        exc,
        (
            apsw.BusyError,
            apsw.LockedError,
            apsw.IOError,
            apsw.FullError,
            apsw.CantOpenError,
            apsw.ReadOnlyError,
            apsw.ProtocolError,
            apsw.CorruptError,
            apsw.NotADBError,
            apsw.SchemaChangeError,
            apsw.InterruptError,
            apsw.PermissionsError,
            apsw.ExtensionLoadingError,
            OSError,
            SchemaFingerprintMismatch,
            WriterInUseError,
        ),
    )


def _pending_store_fields(item, key):
    """The same note and reservation go to both store_memory and enqueue_store."""
    item_metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    return dict(
        content=item["content"],
        memory_type=item.get("memory_type", "note"),
        project=item.get("project"),
        tags=item.get("tags"),
        importance=item.get("importance"),
        confidence_score=item.get("confidence_score"),
        outcome=item.get("outcome"),
        reversibility=item.get("reversibility"),
        files_changed=item.get("files_changed"),
        entity_id=item.get("entity_id"),
        status=item.get("status"),
        severity=item.get("severity"),
        file_path=item.get("file_path"),
        function_name=item.get("function_name"),
        line_number=item.get("line_number"),
        chunk_id=pending_store.reservation_id(item, key),
        created_at=_reservation_created_at(item),
        chunk_origin=item.get("chunk_origin") or item_metadata.get("chunk_origin"),
        secret_scrub_redactions=item.get("secret_scrub_redactions") or item_metadata.get("secret_scrub_redactions"),
        conversation_id=item.get("conversation_id"),
    )


class _EmbedderFailed(Exception):
    """The embedder failed on a waiting note; the store did not refuse it."""


def _replay_pending_item(store, embed_fn, item, key):
    from ..held_queue import hold_pending_store
    from ..ingest_guard import deliberate_refusal
    from ..store import store_memory

    if refusal := deliberate_refusal(item["content"], item):
        held = hold_pending_store(item, key)
        logger.warning("%s held: %s", held.name, refusal)
        return _HELD

    def embed(text):
        try:
            return embed_fn(text)
        except Exception as exc:
            raise _EmbedderFailed(str(exc)) from exc

    def save(embed_fn):
        return store_memory(
            store=store,
            embed_fn=embed_fn,
            **_pending_store_fields(item, key),
            pending_queue_id=key,
            pending_supersedes=item.get("supersedes"),
            pending_distinct=not item.get("conversation_id") and not item.get("chunk_id"),
        )

    try:
        result = save(embed_fn and embed)
    except _EmbedderFailed as exc:
        # Kept back, the note could be overtaken by its replacement. The pending-embed job adds the vector.
        logger.warning("Storing a waiting note without a vector: %s", exc)
        result = save(None)
    if result.get("outcome") == "duplicate" and item.get("chunk_id"):
        return pending_store.matches_reservation(store.conn.cursor(), key, item["chunk_id"], result["id"])
    return True


def _consume_pending_stores(
    path, consume, *, failures: list[Exception] | None = None, pending_only: bool = False
) -> tuple[int, int, int]:
    """Both Python readers use BrainBar's LF framing, ordinals and delivery IDs."""
    with _pending_store_file_lock(path):
        try:
            snapshot = path.read_bytes()
        except FileNotFoundError:
            return 0, 0, 0

        # Keep CRs, malformed bytes, and the final line terminator exactly as read.
        parts = snapshot.split(b"\n")
        lines = [part + b"\n" for part in parts[:-1]]
        if parts[-1]:
            lines.append(parts[-1])
        if len(lines) > _QUEUE_MAX_SIZE:
            logger.warning(
                "Pending store queue depth %d exceeds soft limit %d; retaining all acknowledged entries",
                len(lines),
                _QUEUE_MAX_SIZE,
            )

        remaining = []
        flushed = index = skipped = held = 0
        keep_snapshot = False
        blocked = None

        def decode(line):
            nonlocal keep_snapshot
            try:
                return json.loads(line.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            except (ValueError, RecursionError):
                # A decoder limit (e.g. huge integers) does not prove Swift
                # cannot read the line and assign it a positional identity.
                keep_snapshot = True

        items = map(decode, lines)
        if pending_only:
            # Separate queue files can drain in either order. Look ahead under
            # the same lock so even the first note in a chain stays in place.
            from collections import Counter

            items = list(items)
            targets = {i["supersedes"] for i in items if isinstance(i, dict) and isinstance(i.get("supersedes"), str)}
            sessions = Counter(
                i["conversation_id"] for i in items if isinstance(i, dict) and isinstance(i.get("conversation_id"), str)
            )

        for line, item in zip(lines, items):
            if line in (b"\n", b"\r\n", b"\r"):
                remaining.append(line)
                continue
            position = index
            index += 1

            key = None
            try:
                if not _has_replayable_content(item):
                    remaining.append(line)
                    skipped += 1
                    continue
                key = pending_store.queue_id(item, position)
                ordered = pending_only and (
                    item.get("supersedes") is not None
                    or pending_store.reservation_id(item, key) in targets
                    or sessions[item.get("conversation_id")] > 1
                )
                if blocked is not None:
                    raise blocked
                result = not ordered and consume(item, key)
                if result is _HELD:
                    held += 1
                    continue
                if result:
                    flushed += 1
                    continue
            except Exception as exc:
                if failures is not None and key is not None:
                    failures.append(exc)
                if exc is not blocked:
                    logger.warning("Failed to flush pending store item: %s", exc)
                if _store_unavailable(exc):
                    # Every later note waits too: a replacement must never be stored before
                    # the note it replaces.
                    blocked = exc

            skipped += 1
            if flushed or held:
                if key is None or ("queue_id" in item and not (item["queue_id"] or "").strip()):
                    keep_snapshot = True
                elif "queue_id" not in item:
                    # Insert only the missing member. Re-encoding can round large
                    # numbers and discard fields owned by the other reader.
                    end = line.rindex(b"}")
                    line = line[:end] + b',"queue_id":"' + key.encode() + b'"' + line[end:]
            remaining.append(line)

        if (flushed or held) and not keep_snapshot:
            if remaining:
                _atomic_rewrite_pending_store(path, remaining, snapshot)
            elif path.read_bytes() == snapshot:
                path.unlink()
                _fsync_directory(path.parent)
        return flushed, skipped, held


def _flush_pending_stores(store, embed_fn) -> int:
    flushed, _, _ = _consume_pending_stores(
        _get_pending_store_path(), lambda item, key: _replay_pending_item(store, embed_fn, item, key)
    )
    return flushed


async def _store_memory_with_retries(store_memory, *, deadline: float | None = None, **kwargs):
    last_err = None
    budget_ms = _store_busy_budget_ms()
    if deadline is None:
        deadline = _store_busy_deadline()
    conn = getattr(kwargs.get("store"), "conn", None)
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0 and last_err is not None:
            raise last_err
        try:
            with _temporary_store_busy_timeout(conn, deadline):
                return store_memory(**kwargs, busy_deadline=deadline, retry_on_busy=False)
        except Exception as exc:
            if not _is_lock_error(exc) or attempt >= _RETRY_MAX_ATTEMPTS - 1:
                raise
            last_err = exc
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                logger.warning(
                    "brain_store BusyError exceeded %dms busy budget after attempt %d/%d; deferring",
                    budget_ms,
                    attempt + 1,
                    _RETRY_MAX_ATTEMPTS,
                )
                raise
            delay = _retry_delay * (2**attempt)
            if int(delay * 1000) >= remaining_ms:
                logger.warning(
                    "brain_store BusyError has %dms budget left before retry delay; deferring",
                    remaining_ms,
                )
                raise
            logger.warning(
                "brain_store BusyError (attempt %d/%d), retrying in %.2fs",
                attempt + 1,
                _RETRY_MAX_ATTEMPTS,
                delay,
            )
            await asyncio.sleep(delay)
    raise last_err  # type: ignore[misc]


def _get_store_vector_store(deadline: float):
    timeout = max(0.0, deadline - time.monotonic())
    try:
        return _get_vector_store(timeout=timeout)
    except TypeError as exc:
        if "timeout" not in str(exc):
            raise
        return _get_vector_store()


def _validate_store_request(content: str, memory_type: str) -> str:
    """Run the pre-write content gates. Raises StoreRejected, never a bare ValueError.

    Every gate here runs BEFORE anything is written, which is what makes
    REJECTED's promise ("nothing was stored") true. The dedicated exception type
    is how `_store` catches these and only these -- see StoreRejected.
    """
    from ..ingest_guard import deliberate_refusal
    from ..memory_types import VALID_MEMORY_TYPES

    if not content or not content.strip():
        raise StoreRejected("content must be non-empty")
    if "\0" in content:
        raise StoreRejected("Note text contains a NUL character that the replay queue cannot read.")
    content = content.strip()
    if memory_type not in VALID_MEMORY_TYPES:
        raise StoreRejected(f"type must be one of: {', '.join(VALID_MEMORY_TYPES)}")
    if refusal := deliberate_refusal(content):
        raise StoreRejected(refusal)
    return content


async def _store(
    content: str,
    memory_type: str,
    project: str | None = None,
    tags: list[str] | None = None,
    importance: int | None = None,
    confidence_score: float | None = None,
    outcome: str | None = None,
    reversibility: str | None = None,
    files_changed: list[str] | None = None,
    entity_id: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    file_path: str | None = None,
    function_name: str | None = None,
    line_number: int | None = None,
    supersedes: str | None = None,
    conversation_id: str | None = None,
):
    """Store a memory into BrainLayer with deferred embedding.

    The chunk is stored immediately without waiting for embedding generation.
    A background task embeds pending chunks after the response is sent.
    """
    promised_chunk_id = _new_manual_chunk_id()
    reservation_created_at = datetime.now(timezone.utc).isoformat()
    store = None
    committed = False

    def defer(reason):
        try:
            queue_path = _queue_store(
                {
                    "chunk_id": promised_chunk_id,
                    "content": content,
                    "memory_type": memory_type,
                    "project": _normalize_project_name(project),
                    "tags": tags,
                    "importance": importance,
                    "confidence_score": confidence_score,
                    "outcome": outcome,
                    "reversibility": reversibility,
                    "files_changed": files_changed,
                    "entity_id": entity_id,
                    "status": status,
                    "severity": severity,
                    "file_path": file_path,
                    "function_name": function_name,
                    "line_number": line_number,
                    "supersedes": supersedes,
                    "created_at": reservation_created_at,
                    "conversation_id": conversation_id,
                }
            )
        except PublishedQueueSyncError:
            raise
        except StoreIdentifierError as exc:
            if committed or not _nothing_was_written(store, promised_chunk_id):
                raise
            return _error_result(
                f"✖ REJECTED: {exc} ─ nothing was stored and there is no chunk_id. Correct the identifier before retrying."
            )
        except Exception as exc:
            if committed:
                raise
            return _error_store_result(str(exc))
        _clear_hybrid_search_cache_if_loaded()
        structured = _deferred_store_receipt(promised_chunk_id, queue_path, reason=reason)
        formatted = format_store_result(promised_chunk_id, queued=True, queued_reason=reason)
        return ([TextContent(type="text", text=formatted)], structured)

    try:
        content = _validate_store_request(content, memory_type)

        queue_reason = _interactive_queue_reason()
        if queue_reason is not None:
            return defer(queue_reason)

        from ..store import embed_hot_chunk, embed_pending_chunks, store_memory
        from ..vector_store import temporary_write_busy_timeout_ms

        deadline = _store_busy_deadline()
        with temporary_write_busy_timeout_ms(_remaining_store_busy_budget_ms(deadline), deadline=deadline):
            store = _get_store_vector_store(deadline)
        normalized_project = _normalize_project_name(project)

        # Store WITHOUT embedding — returns immediately (no executor needed)
        result = await _store_memory_with_retries(
            store_memory,
            deadline=deadline,
            store=store,
            embed_fn=None,
            content=content,
            memory_type=memory_type,
            project=normalized_project,
            tags=tags,
            importance=importance,
            confidence_score=confidence_score,
            outcome=outcome,
            reversibility=reversibility,
            files_changed=files_changed,
            entity_id=entity_id,
            status=status,
            severity=severity,
            file_path=file_path,
            function_name=function_name,
            line_number=line_number,
            chunk_id=promised_chunk_id,
            pending_supersedes=supersedes,
            created_at=reservation_created_at,
            conversation_id=conversation_id,
        )

        committed = True
        # ---- COMMIT FENCE ---------------------------------------------------
        # `committed` is True from here on. REJECTED and ERROR both tell the
        # agent nothing was stored, so neither may be returned past this point
        # -- including from this PR's own outcome-vocabulary guards, which run
        # after the row is durable. Failing loudly there is correct; claiming
        # the write never happened is what sent agents back to re-store.

        chunk_id = result["id"]

        # Schedule background embedding + flush in a single daemon thread.
        # CRITICAL: must use a separate VectorStore connection — APSW enforces
        # same-thread usage. The main thread's `store.conn` cannot be shared.
        db_path = store.db_path

        def _background_embed_and_flush():
            from ..runtime_store import open_writer_store

            bg_store = None
            try:
                bg_store = open_writer_store(db_path)
                model = _get_embedding_model()
                embed_fn = model.embed_query
                if embed_hot_chunk(store=bg_store, embed_fn=embed_fn, chunk_id=chunk_id):
                    logger.info("Hot-embedded chunk %s", chunk_id)
                count = embed_pending_chunks(
                    store=bg_store,
                    embed_fn=embed_fn,
                    batch_size=64,
                    embed_batch_fn=lambda texts: model.embed_texts(texts, batch_size=64),
                )
                if count > 0:
                    logger.info("Embedded %d pending chunks", count)
                _flush_pending_stores(bg_store, embed_fn)

            except Exception as e:
                logger.warning("Background embedding failed: %s", e)
                # Model loading failed — still try to flush queued stores
                # in deferred mode (without embeddings) so they aren't stranded
                if bg_store:
                    try:
                        _flush_pending_stores(bg_store, None)
                    except Exception as flush_err:
                        logger.warning("Fallback flush also failed: %s", flush_err)
            finally:
                if bg_store:
                    bg_store.close()

        t = threading.Thread(target=_background_embed_and_flush, daemon=True)
        t.start()

        superseded_id = result.get("superseded")
        outcome = result.get("outcome", "stored")
        formatted, structured = _store_receipt(chunk_id, outcome=outcome, related=result["related"])
        if superseded_id:
            if outcome == "stored":
                formatted = format_store_result(chunk_id, outcome=outcome, superseded=superseded_id)
            else:
                formatted += f" Superseded {superseded_id}."
        elif supersedes:
            reason = result.get("supersede_reason")
            target = result.get("confirmation_target", supersedes)
            explanations = {
                "personal": (
                    f"{target} is personal, so both notes stay visible. To replace it, "
                    f"call brain_supersede with old_chunk_id='{target}', new_chunk_id='{chunk_id}', "
                    "safety_check='confirm' and confirm=true."
                ),
                "not_found": f"Could not replace {supersedes} because it was not found.",
                "not_active": f"Could not replace {supersedes} because one of the notes is no longer active.",
                "same_note": f"No replacement was needed because {supersedes} and this save refer to the same note.",
            }
            formatted = formatted.removesuffix(" Nothing further to do.")
            formatted += " " + explanations.get(reason, f"Could not replace {supersedes}.")
            if reason:
                structured["supersede_reason"] = reason
        if supersedes:
            structured["superseded"] = superseded_id
        return ([TextContent(type="text", text=formatted)], structured)

    except PublishedQueueSyncError:
        # Replay may already have consumed the visible intent. Propagate the
        # uncertain outcome without a retry or a false nothing-written receipt.
        raise
    except StoreRejected as e:
        # A pre-write gate refused it: nothing was written and nothing queued,
        # so REJECTED's "nothing was stored / do NOT retry" is literally true.
        return _rejected_store_result(str(e))
    except ValueError as e:
        # Everything below the commit fence is barred from REJECTED. Other
        # pre-write ValueErrors (e.g. an unknown entity_id) roll their
        # transaction back -- but REJECTED is a promise about the disk, so
        # verify it rather than take it on faith.
        if committed or not _nothing_was_written(store, promised_chunk_id):
            raise
        return _rejected_store_result(str(e))
    except Exception as e:
        if _is_lock_error(e):
            from ..runtime_store import SchemaFingerprintMismatch

            deferral_reason = "SCHEMA_FINGERPRINT_MISMATCH" if isinstance(e, SchemaFingerprintMismatch) else "DB_BUSY"
            return defer(deferral_reason)
        if committed:
            # The row is on disk. ERROR says "the memory was NOT stored" -- a
            # committed write may never answer it (PR725 review, MUST-FIX 1).
            raise
        return _error_store_result(str(e))
