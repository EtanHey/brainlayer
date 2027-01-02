"""Single-writer drain loop for BrainLayer's durable JSONL queue."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable

import apsw
import sqlite_vec

from ._helpers import _is_sqlite_busy_error, serialize_f32
from .agent_provenance import (
    is_hidden_source_class,
    normalize_provenance_class,
    normalize_source_class,
)
from .archive_lifecycle import lifecycle_active_sql
from .chunk_origin import detect_chunk_origin, is_precompact_checkpoint_content
from .chunk_write import canonical_content_hash, insert_canonical_chunk, sqlite_text
from .content_class import classify_content_class
from .dedupe import (
    DedupeFields,
    DuplicateHit,
    TurnSession,
    _legacy_hash,
    ensure_dedupe_schema,
    find_duplicate,
    merge_duplicate_chunk,
    merge_existing_chunk_content,
    merge_existing_chunk_seen,
    moved_kept_turn,
    normalized_exact_hash,
    resolve_watcher_id,
    turn_eligibility,
)
from .fallback_replay import DrainGitCache, numeric_importance
from .held_queue import UnreadableHold, read_hold
from .ingest_guard import deliberate_refusal, deliberate_store_event, recursive_mcp_output_reason
from .number_mask import (
    MASKED_FIELDS_KEY,
    mask_enrichment_for_storage,
    mask_for_storage,
    mask_tags_for_storage,
    mask_value_for_storage,
    masked_fields,
)
from .paths import get_db_path, mkdir_runtime_directory, tighten_private_roots
from .pause import (
    DEFAULT_PAUSE_SENTINEL_PATH,
    pause_applies_to_label,
    pause_sentinel_state,
    queue_contains_only_enrichment,
)
from .pipeline.secret_scrub import merge_scrub_metadata, scrub_for_storage, scrub_nested, scrub_tags
from .provenance_integration import enqueue_provenance_resolution_for_entities
from .retired_services import LEGACY_ENRICHMENT_HOLD_LABEL
from .runtime_store import _without_connection_maintenance_hooks
from .vector_store import _configure_writer_pragmas
from .wal_checkpoint import checkpoint_guard
from .wal_checkpoint import get_wal_size as _wal_size_bytes
from .writer_telemetry import IngestMetrics, start_writer_span

logger = logging.getLogger(__name__)
_sleep = time.sleep

_DEFAULT_DRAIN_BUSY_TIMEOUT_MS = 30000
_MAX_APSW_BUSY_TIMEOUT_MS = 2_147_483_647
_DEFAULT_MAX_EVENTS_PER_TRANSACTION = 5
_BURST_MAX_CYCLES = 5
_BURST_MAX_SECONDS = 0.5
_DEFAULT_BURN_MAX_EVENTS_PER_TRANSACTION = 100
_DEFAULT_POST_COMMIT_YIELD_MS = 10.0
_DEFAULT_MAX_ENRICHMENT_FILES_PER_CYCLE = 16
_DEFAULT_DRAIN_BUSY_LOG_INTERVAL_SECONDS = 60.0
_DEFAULT_DRAIN_ERROR_LOG_MAX_BYTES = 5 * 1024 * 1024
_DEFAULT_DRAIN_ERROR_LOG_BACKUPS = 5
_DRAIN_PROGRESS_STALE_SECONDS = 300.0
_DRAIN_PROGRESS_SCAN_INTERVAL_SECONDS = 10.0
# How many pending fallback files one daemon start may put on the queue. Bounded so a
# backlog that outgrows the drain cannot be re-enqueued in full on every restart.
DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT = 50
FALLBACK_REPLAY_ON_START_ENV = "BRAINLAYER_FALLBACK_REPLAY_ON_START"
FALLBACK_REPLAY_ON_START_LIMIT_ENV = "BRAINLAYER_FALLBACK_REPLAY_ON_START_LIMIT"
# The post-commit WAL checkpoint is best-effort and must stay non-blocking. A
# truncating checkpoint can wedge the live writer behind long-lived readers on a
# multi-GB WAL; the scheduled wal-checkpoint job owns truncation.
_DEFAULT_CHECKPOINT_BUSY_TIMEOUT_MS = 1000
_DEFAULT_WAL_RESTART_HIGH_WATER_BYTES = 192_000_000
_DEFAULT_WAL_RESTART_MIN_INTERVAL_SECONDS = 60.0
_LAST_RESTART_ATTEMPT: dict[Path, float] = {}
_DRAIN_BLOCKED_EPISODES: dict[Path, _DrainBlockedEpisode] = {}


def _drain_busy_timeout_ms() -> int:
    try:
        timeout_ms = int(os.environ.get("BRAINLAYER_DRAIN_BUSY_TIMEOUT_MS", str(_DEFAULT_DRAIN_BUSY_TIMEOUT_MS)))
    except (TypeError, ValueError):
        return _DEFAULT_DRAIN_BUSY_TIMEOUT_MS
    if timeout_ms <= 0 or timeout_ms > _MAX_APSW_BUSY_TIMEOUT_MS:
        return _DEFAULT_DRAIN_BUSY_TIMEOUT_MS
    return timeout_ms


def _set_drain_busy_timeout_hook(conn: apsw.Connection) -> None:
    """Install drain busy_timeout before APSW connection best-practice hooks run."""
    conn.setbusytimeout(_drain_busy_timeout_ms())


def _install_drain_busy_timeout_hook() -> None:
    try:
        apsw.connection_hooks.remove(_set_drain_busy_timeout_hook)
    except ValueError:
        pass
    apsw.connection_hooks.insert(0, _set_drain_busy_timeout_hook)


_install_drain_busy_timeout_hook()


def _checkpoint_busy_timeout_ms() -> int:
    try:
        timeout_ms = int(
            os.environ.get("BRAINLAYER_DRAIN_CHECKPOINT_BUSY_TIMEOUT_MS", str(_DEFAULT_CHECKPOINT_BUSY_TIMEOUT_MS))
        )
    except (TypeError, ValueError):
        return _DEFAULT_CHECKPOINT_BUSY_TIMEOUT_MS
    if timeout_ms < 0 or timeout_ms > _MAX_APSW_BUSY_TIMEOUT_MS:
        return _DEFAULT_CHECKPOINT_BUSY_TIMEOUT_MS
    return timeout_ms


def _wal_restart_high_water_bytes() -> int:
    return _positive_int_env(
        "BRAINLAYER_WAL_RESTART_HIGH_WATER_BYTES",
        _DEFAULT_WAL_RESTART_HIGH_WATER_BYTES,
    )


def _wal_restart_min_interval_seconds() -> float:
    return _nonnegative_float_env(
        "BRAINLAYER_WAL_RESTART_MIN_INTERVAL_SECONDS",
        _DEFAULT_WAL_RESTART_MIN_INTERVAL_SECONDS,
    )


def _post_commit_checkpoint(conn: apsw.Connection, db_path: Path, log_path: Path | None = None) -> int:
    """Backfill every commit and make bounded, rate-limited WAL reset attempts."""
    checkpoints = 0
    timeout_changed = False
    try:
        with checkpoint_guard(db_path, blocking=False) as acquired:
            if not acquired:
                return 0
            conn.setbusytimeout(_checkpoint_busy_timeout_ms())
            timeout_changed = True
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            checkpoints += 1
            resolved_path = db_path.resolve()
            now = time.monotonic()
            last_attempt = _LAST_RESTART_ATTEMPT.get(resolved_path)
            restart_due = last_attempt is None or now - last_attempt >= _wal_restart_min_interval_seconds()
            if _wal_size_bytes(str(db_path)) >= _wal_restart_high_water_bytes() and restart_due:
                _LAST_RESTART_ATTEMPT[resolved_path] = now
                conn.execute("PRAGMA wal_checkpoint(RESTART)")
                checkpoints += 1
    except Exception as exc:
        if log_path is not None:
            _log(log_path, f"drain checkpoint skipped: {exc}")
        else:
            logger.debug("Drain checkpoint skipped: %s", exc)
    finally:
        if timeout_changed:
            try:
                conn.setbusytimeout(_drain_busy_timeout_ms())
            except Exception:
                logger.debug("Failed to restore drain busy timeout after checkpoint", exc_info=True)
    return checkpoints


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _nonnegative_float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _max_events_per_transaction() -> int:
    return _positive_int_env("BRAINLAYER_DRAIN_MAX_EVENTS_PER_TRANSACTION", _DEFAULT_MAX_EVENTS_PER_TRANSACTION)


def _max_enrichment_files_per_cycle() -> int:
    return _positive_int_env(
        "BRAINLAYER_DRAIN_MAX_ENRICHMENT_FILES_PER_CYCLE",
        _DEFAULT_MAX_ENRICHMENT_FILES_PER_CYCLE,
    )


def _post_commit_yield_seconds() -> float:
    return _nonnegative_float_env("BRAINLAYER_DRAIN_POST_COMMIT_YIELD_MS", _DEFAULT_POST_COMMIT_YIELD_MS) / 1000.0


@dataclass
class ApplyResult:
    chunk_id: str | None = None
    collision_chunk_id: str | None = None
    fallback_markers: tuple[FallbackReplayMarker, ...] = ()


@dataclass
class BurnDrainResult:
    scanned_files: int = 0
    applied_events: int = 0
    skipped_verified_stale: int = 0
    files_deleted: int = 0
    failed_files: int = 0
    checkpoints: int = 0
    held_fallback_events: int = 0
    unreadable_holds: int = 0


@dataclass(frozen=True)
class FallbackReplayMarker:
    path: Path
    chunk_id: str
    project: str | None = None
    origin_repo_path: Path | None = None


@dataclass
class _DrainBlockedEpisode:
    blocked_since: str
    blocked_since_monotonic: float
    busy_events: int = 0
    last_log_monotonic: float | None = None
    suppressed_logs: int = 0


def _default_db_path() -> Path:
    return get_db_path()


def _default_queue_dir() -> Path:
    from .queue_io import get_queue_dir

    return get_queue_dir()


def _default_log_path() -> Path:
    from .paths import _guard_test_runtime_path

    configured = os.environ.get("BRAINLAYER_DRAIN_LOG_PATH")
    path = Path(configured).expanduser() if configured else Path.home() / ".brainlayer" / "logs" / "drain.log"
    return _guard_test_runtime_path(path, source="drain log path")


def _default_drain_health_path() -> Path:
    from .paths import _guard_test_runtime_path

    configured = os.environ.get("BRAINLAYER_DRAIN_HEALTH_PATH")
    path = (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".local" / "share" / "brainlayer" / "drain-health.json"
    )
    return _guard_test_runtime_path(path, source="drain health path")


def _default_daemon_error_log_path() -> Path:
    configured = os.environ.get("BRAINLAYER_DRAIN_ERROR_LOG_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / "Library" / "Logs" / "brainlayer" / "drain.err.log"


def _configure_daemon_logging(
    *,
    log_path: Path | None = None,
    max_bytes: int | None = None,
    backup_count: int | None = None,
    configure_root: bool = True,
) -> RotatingFileHandler:
    """Give the long-running drain ownership of its rotating error log."""
    path = log_path or _default_daemon_error_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_max_bytes = max_bytes or _positive_int_env(
        "BRAINLAYER_DRAIN_ERROR_LOG_MAX_BYTES",
        _DEFAULT_DRAIN_ERROR_LOG_MAX_BYTES,
    )
    resolved_backup_count = backup_count or _positive_int_env(
        "BRAINLAYER_DRAIN_ERROR_LOG_BACKUPS",
        _DEFAULT_DRAIN_ERROR_LOG_BACKUPS,
    )
    handler = RotatingFileHandler(
        path,
        maxBytes=max(1, resolved_max_bytes),
        backupCount=resolved_backup_count,
        encoding="utf-8",
    )
    if configure_root:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[handler],
            force=True,
        )
    return handler


def _log(path: Path, message: str) -> None:
    mkdir_runtime_directory(path.parent)
    stamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp} {message}\n")


def _blocking_writer_details(db_path: Path) -> dict[str, Any]:
    """Return the freshest instrumented writer currently active on this DB."""
    from .writer_telemetry import _heartbeat_path

    own_heartbeat = _heartbeat_path(db_path)
    heartbeat_prefix = own_heartbeat.name.rsplit("-", 1)[0]
    now = time.monotonic()
    stale_before = time.time() - max(5.0, _drain_busy_timeout_ms() / 1000.0 + 5.0)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for path in own_heartbeat.parent.glob(f"{heartbeat_prefix}-*.json"):
        try:
            if path.stat().st_mtime < stale_before:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        try:
            pid = int(payload.get("executor_pid"))
        except (TypeError, ValueError):
            pid = None
        if pid == os.getpid():
            continue
        for transaction in payload.get("active_transactions") or []:
            if not isinstance(transaction, dict):
                continue
            try:
                started_at = float(transaction.get("txn_started_monotonic"))
            except (TypeError, ValueError):
                started_at = now
            producer = str(transaction.get("producer") or "unknown").strip() or "unknown"
            candidates.append(
                (
                    started_at,
                    {
                        "blocking_writer_class": producer,
                        "blocking_writer_pid": pid,
                        "blocking_writer_seconds": round(max(0.0, now - started_at), 3),
                    },
                )
            )
    if not candidates:
        return {
            "blocking_writer_class": "unknown",
            "blocking_writer_pid": None,
            "blocking_writer_seconds": None,
        }
    return min(candidates, key=lambda item: item[0])[1]


def _busy_log_interval_seconds() -> float:
    return _nonnegative_float_env(
        "BRAINLAYER_DRAIN_BUSY_LOG_INTERVAL_SECONDS",
        _DEFAULT_DRAIN_BUSY_LOG_INTERVAL_SECONDS,
    )


def _record_drain_blocked(
    db_path: Path,
    log_path: Path,
    exc: BaseException,
    blocked_reporter: Callable[[dict[str, Any]], None] | None,
) -> None:
    resolved = db_path.resolve()
    now = datetime.now(timezone.utc)
    now_monotonic = time.monotonic()
    episode = _DRAIN_BLOCKED_EPISODES.get(resolved)
    if episode is None:
        episode = _DrainBlockedEpisode(now.isoformat(), now_monotonic)
        _DRAIN_BLOCKED_EPISODES[resolved] = episode
    episode.busy_events += 1
    blocker = _blocking_writer_details(db_path)
    state = {
        "state": "drain_blocked",
        "reason": f"SQLITE_BUSY after {_drain_busy_timeout_ms()}ms busy timeout: {exc}",
        "blocked_since": episode.blocked_since,
        "blocked_seconds": round(max(0.0, now_monotonic - episode.blocked_since_monotonic), 3),
        "busy_events": episode.busy_events,
        **blocker,
    }
    interval = _busy_log_interval_seconds()
    log_due = episode.last_log_monotonic is None or now_monotonic - episode.last_log_monotonic >= interval
    if log_due:
        suppressed = f" suppressed_retries={episode.suppressed_logs}" if episode.suppressed_logs else ""
        message = (
            "drain_blocked"
            f" writer_class={state['blocking_writer_class']}"
            f" writer_pid={state['blocking_writer_pid']}"
            f" blocked_seconds={state['blocked_seconds']:.3f}"
            f" busy_events={episode.busy_events}{suppressed}"
        )
        _log(log_path, message)
        logger.warning(message)
        episode.last_log_monotonic = now_monotonic
        episode.suppressed_logs = 0
    else:
        episode.suppressed_logs += 1
    _report_drain_state(blocked_reporter, state, log_path, log_failure=log_due)


def _report_drain_state(reporter, state, log_path, *, log_failure=True) -> None:
    if reporter is None:
        return
    try:
        reporter(state)
    except OSError as report_exc:
        if log_failure:
            message = f"drain state reporter failed: {report_exc}"
            try:
                _log(log_path, message)
            except OSError:
                pass
            logger.warning(message, exc_info=True)


def _record_drain_unblocked(
    db_path: Path,
    log_path: Path,
    blocked_reporter: Callable[[dict[str, Any]], None] | None,
) -> None:
    episode = _DRAIN_BLOCKED_EPISODES.pop(db_path.resolve(), None)
    if episode is not None:
        duration = max(0.0, time.monotonic() - episode.blocked_since_monotonic)
        _log(log_path, f"drain_unblocked blocked_seconds={duration:.3f} busy_events={episode.busy_events}")
        logger.info("Drain resumed after %.3fs and %d busy event(s)", duration, episode.busy_events)
    if episode is not None and blocked_reporter is not None:
        _report_drain_state(blocked_reporter, {"state": "ok", "reason": ""}, log_path)


def _open_connection(db_path: Path) -> apsw.Connection:
    conn: apsw.Connection | None = None
    try:
        # Defer constructor-time PRAGMA optimize/WAL writes. The drain should
        # wait once, visibly, at its own BEGIN IMMEDIATE instead.
        with _without_connection_maintenance_hooks():
            conn = apsw.Connection(str(db_path), flags=apsw.SQLITE_OPEN_READWRITE)
        conn.setbusytimeout(_drain_busy_timeout_ms())
        conn.enableloadextension(True)
        conn.loadextension(sqlite_vec.loadable_path())
        conn.enableloadextension(False)
        _configure_writer_pragmas(conn)
        return conn
    except Exception:
        if conn is not None:
            conn.close()
        raise


def _store_identity(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _same_store(path: Path, identity: os.stat_result | None) -> bool:
    current = _store_identity(path)
    return identity is not None and current is not None and os.path.samestat(identity, current)


_waiting_for_store: set[Path] = set()
_seen_stores: set[Path] = set()


def _wait_for_store(path: Path, log_path: Path) -> bool:
    if path not in _waiting_for_store:
        _log(log_path, "drain waiting for store; queue preserved")
        _waiting_for_store.add(path)
    return False


def _store_ready(path: Path, log_path: Path) -> bool:
    """Only a first install may bootstrap. Health files can be redirected or rewritten."""
    from .queue_io import _sync_directory

    marker = path.with_name(path.name + ".drain-seen")
    try:
        try:
            info = path.stat()
        except FileNotFoundError:
            info = None
        if info is None or not info.st_size:
            if path in _seen_stores:
                return _wait_for_store(path, log_path)
            for sign in (marker, Path(f"{path}-wal"), Path(f"{path}-shm"), Path(f"{path}-journal")):
                try:
                    sign.lstat()
                except FileNotFoundError:
                    continue
                _seen_stores.add(path)
                return _wait_for_store(path, log_path)
            if path.is_symlink():
                return _wait_for_store(path, log_path)
            return True
        _seen_stores.add(path)
        if not marker.exists():
            marker.touch(mode=0o600, exist_ok=False)
            _sync_directory(path.parent)
    except OSError:
        return _wait_for_store(path, log_path)
    if path in _waiting_for_store:
        _waiting_for_store.remove(path)
        _log(log_path, "drain store returned; resuming queue")
    return True


def _open_identified_store(path: Path, log_path: Path) -> tuple[apsw.Connection, os.stat_result] | None:
    # A stat only after opening could label the old connection with the replacement's inode.
    before = _store_identity(path)
    if before is None:
        _wait_for_store(path, log_path)
        return None
    try:
        conn = _open_connection(path)
    except apsw.CantOpenError:
        if _store_identity(path) is not None:
            raise
        _wait_for_store(path, log_path)
        return None
    if _same_store(path, before):
        return conn, before
    conn.close()
    _log(log_path, "drain store identity changed or unknown; stopping before write")
    return None


def _can_retire_queue(path: Path, identity: os.stat_result | None, log_path: Path) -> bool:
    if _same_store(path, identity):
        return True
    _log(log_path, "drain store identity changed or unknown; stopping queue cleanup")
    return False


def _ensure_drain_db_schema(db_path: Path, *, create: bool) -> None:
    from .vector_store import VectorStore

    store = VectorStore(db_path, create=create)
    store.close()


def _db_needs_initial_schema(db_path: Path) -> bool:
    try:
        return not db_path.exists() or db_path.stat().st_size == 0
    except OSError:
        return False


def _ensure_drain_db_schema_preserving_queue(
    db_path: Path,
    log_path: Path,
    *,
    context: str,
    force: bool = False,
) -> bool:
    if not force and not _db_needs_initial_schema(db_path):
        return True
    try:
        if not _store_ready(db_path, log_path):
            return False
        _ensure_drain_db_schema(db_path, create=not force and not db_path.exists())
        return _store_ready(db_path, log_path)
    except Exception as exc:
        if not _is_busy_error(exc):
            raise
        _log(log_path, f"{context} schema init busy; batch preserved: {exc}")
        return False


def _acquire_queue_lock(queue_dir: Path) -> int:
    fd = os.open(queue_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except Exception:
        os.close(fd)
        raise
    return fd


def _columns(conn: apsw.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _ensure_enrichment_update_schema(conn: apsw.Connection) -> None:
    """Ensure APSW-only drain writers can persist queued enrichment fields.

    Writable VectorStore instances run the full chunks migration, but queued
    enrichment updates may be produced by a read-only supervisor and applied by
    this plain APSW drain before any VectorStore writer opens the DB.
    """
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks'").fetchone():
        return
    cols = _columns(conn, "chunks")
    for col, typ in (
        ("raw_entities_json", "TEXT"),
        ("provenance_class", "TEXT"),
        ("enrichment_model", "TEXT"),
        ("enrichment_backend", "TEXT"),
    ):
        if col not in cols:
            conn.execute(f"ALTER TABLE chunks ADD COLUMN {col} {typ}")
            cols.add(col)


def _ensure_rewind_archive_schema(conn: apsw.Connection) -> None:
    """Ensure watcher source-position columns before taking the writer lock."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks'").fetchone():
        return
    cols = _columns(conn, "chunks")
    for col, typ in (
        ("source_end_offset", "INTEGER"),
        ("source_last_queued_at", "REAL"),
    ):
        if col not in cols:
            conn.execute(f"ALTER TABLE chunks ADD COLUMN {col} {typ}")
            cols.add(col)


# One implementation only -- see chunk_write.canonical_content_hash. drain writes
# content_hash on its INSERT payloads, so it must not carry its own copy.
_content_hash = canonical_content_hash


def _insert_chunk(conn: apsw.Connection, values: dict[str, Any]) -> None:
    insert_canonical_chunk(conn, values, on_conflict="ignore")


@dataclass
class _DuplicateProbe:
    arguments: dict[str, Any]
    resolved_id: str
    hit: DuplicateHit | None
    fields: DedupeFields


def _lookup_duplicate(conn: apsw.Connection, arguments: dict[str, Any], *, watcher: bool) -> _DuplicateProbe:
    chunk_id = arguments["chunk_id"]
    if watcher:
        chunk_id = resolve_watcher_id(conn, chunk_id, arguments["content"])
    return _DuplicateProbe(arguments, chunk_id, *find_duplicate(conn, **dict(arguments, chunk_id=chunk_id)))


_HOOK_RT_CHUNK_ID_RE = re.compile(r"^rt-.{1,8}-[0-9a-f]{16}$")


def _hook_content(event: dict[str, Any], raw: str) -> tuple[str, dict, bool]:
    """Only a number mask can invalidate a queued turn id. Always scrub credentials."""
    clean, findings = scrub_for_storage(raw, numbers=False)
    if "content" in (event.get(MASKED_FIELDS_KEY) or ()):
        return sqlite_text(clean), findings, True
    masked = mask_for_storage(clean)
    return sqlite_text(masked), findings, masked != clean


def _hook_identity(
    event: dict[str, Any],
    *,
    raw_content: str,
    content: str,
    recompute: bool,
) -> tuple[str, str, str]:
    """Return ``(session_id, id_digest, chunk_id)`` for a hook event.

    When personal-number masking changed ``content`` (or a producer
    marked ``content`` as masked), derive ``id_digest`` and any ``rt-`` chunk id
    from the stored text so a masked number cannot be guessed back from a raw-text
    hash carried by an older hook or a pre-setting queue line.
    """
    session_id = event.get("session_id") or "unknown"
    content_digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    raw_digest = hashlib.sha256(raw_content.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    supplied_digest = event.get("content_hash")
    supplied_chunk_id = event.get("chunk_id")
    if recompute:
        id_digest = content_digest
        if not supplied_chunk_id or (
            isinstance(supplied_chunk_id, str)
            and (
                _HOOK_RT_CHUNK_ID_RE.fullmatch(supplied_chunk_id)
                or (
                    isinstance(supplied_digest, str)
                    and supplied_digest
                    and supplied_chunk_id.endswith(f"-{supplied_digest}")
                )
                or supplied_chunk_id.endswith(f"-{raw_digest}")
            )
        ):
            chunk_id = f"rt-{str(session_id)[:8]}-{id_digest}"
        else:
            chunk_id = supplied_chunk_id
    else:
        id_digest = supplied_digest or content_digest
        chunk_id = supplied_chunk_id or f"rt-{str(session_id)[:8]}-{id_digest}"
    return session_id, id_digest, chunk_id


def _watcher_chunk_id_after_mask(chunk_id: str, *, before_mask: str, after_mask: str) -> str:
    """Recompute a watcher row's hash suffix when drain-time masking changed its text."""
    if after_mask == before_mask:
        return chunk_id
    queued_suffix = "-queued" if chunk_id.endswith("-queued") else ""
    base = chunk_id[: -len(queued_suffix)] if queued_suffix else chunk_id
    old_hash = normalized_exact_hash(before_mask)[:16]
    if base.endswith(f"-{old_hash}") or base.endswith(f"-{_legacy_hash(before_mask)[:16]}"):
        new_hash = normalized_exact_hash(after_mask)[:16]
        return f"{base[:-16]}{new_hash}{queued_suffix}"
    return chunk_id


def _probe_event(conn: apsw.Connection, event: dict[str, Any]) -> _DuplicateProbe | None:
    """Speculate only on stable queue inputs. Apply checks the actual arguments again."""
    event = _event_payload(event)
    kind = event["kind"]
    chunk_id = event.get("chunk_id")
    content = str(event.get("content") or "").strip()
    created_at = event.get("created_at")
    hidden = False
    if not isinstance(chunk_id, str) or not chunk_id or not content:
        return None
    if kind == "watcher_chunk":
        if "content" not in (event.get(MASKED_FIELDS_KEY) or ()):
            before_mask = content
            content = mask_for_storage(content)
            chunk_id = _watcher_chunk_id_after_mask(
                chunk_id,
                before_mask=sqlite_text(before_mask),
                after_mask=sqlite_text(content),
            )
        content_type = event.get("content_type") or "assistant_text"
        hidden = is_hidden_source_class(normalize_source_class(event.get("source_class")))
    elif kind == "store_memory":
        content = scrub_for_storage(content)[0].strip()
        created_at = _event_created_at(event)
        content_type = event.get("memory_type", "note")
    elif kind == "hook_chunk":
        raw_content = str(event["content"])
        content, _, recompute = _hook_content(event, raw_content)
        _, _, chunk_id = _hook_identity(
            event,
            raw_content=raw_content,
            content=content,
            recompute=recompute,
        )
        content_type = "assistant_text"
        if not created_at and event.get("timestamp") is not None:
            created_at = datetime.fromtimestamp(float(event["timestamp"]), timezone.utc).isoformat()
    else:
        return None
    if not created_at:
        return None
    arguments = dict(
        chunk_id=chunk_id,
        content=sqlite_text(content),
        created_at=created_at,
        project=event.get("project"),
        content_type=content_type,
        hidden=hidden,
        exclude_sources=("t3",),
    )
    if kind == "watcher_chunk" and event.get("alias_project") is not None:
        arguments["alias_project"] = event["alias_project"]
    return _lookup_duplicate(conn, arguments, watcher=kind == "watcher_chunk")


def _probe_duplicates(conn: apsw.Connection, events: list[dict[str, Any]]) -> tuple[int, list[_DuplicateProbe | None]]:
    if not any(
        _event_payload(event).get("kind") in ("watcher_chunk", "store_memory", "hook_chunk") for event in events
    ):
        return 0, []
    conn.execute("BEGIN")
    version = conn.pragma("data_version")
    probes = []
    for event in events:
        try:
            # An alias can acquire a newly active target even on a previous
            # miss. Always resolve existing aliases in order after the first event.
            if (
                probes
                and event.get("chunk_id")
                and conn.execute("SELECT 1 FROM chunk_id_alias WHERE old_chunk_id=?", (event["chunk_id"],)).fetchone()
            ):
                probes.append(None)
            else:
                probes.append(_probe_event(conn, event))
        except (TypeError, ValueError, OverflowError, OSError, apsw.BindingsError):
            # Leave malformed inputs to the normal per-event savepoint and error handling.
            probes.append(None)
    conn.execute("END")
    return version, probes


def _invalidate_probes(
    conn: apsw.Connection, probes: list[_DuplicateProbe | None], start: int, event: dict[str, Any], result: ApplyResult
) -> None:
    if start >= len(probes):
        return
    # The returned row carries the resulting hashes. A shared turn carries none:
    # read them from the row it belongs to, whose missing keys it may have filled in.
    # Other event types (rewind, supersession, hooks) can have wider effects.
    if event.get("kind") != "watcher_chunk" or not isinstance(event.get("chunk_id"), str):
        probes.clear()
        return
    if not result.chunk_id:
        return
    row = conn.execute(
        """SELECT dedupe_hash, simhash_band_0, simhash_band_1, simhash_band_2, simhash_band_3 FROM chunks
           WHERE id = (SELECT coalesce(aggregated_into, id) FROM chunks WHERE id=?)""",
        (result.chunk_id,),
    ).fetchone()
    for i in range(start, len(probes)):
        probe = probes[i]
        if probe is None:
            continue
        # Re-read for a new alias, a lost winner or a possible new candidate.
        # Read back the persisted bands because merges and scrubbing can move them.
        if (
            not row
            or probe.arguments["chunk_id"] in (event["chunk_id"], result.chunk_id)
            or probe.resolved_id in (event["chunk_id"], result.chunk_id)
            or (probe.hit and probe.hit.canonical_chunk_id == result.chunk_id)
            or row[0] == probe.fields.dedupe_hash
            or any(a == b for a, b in zip(row[1:], probe.fields.bands, strict=True))
        ):
            probes[i] = None


def _turn_duplicate(
    conn: apsw.Connection,
    values: dict[str, Any],
    hit: DuplicateHit,
    session: TurnSession,
    eligibility: tuple[str, tuple[Any, ...]],
    *,
    has_own_row: bool,
) -> tuple[DuplicateHit | None, bool]:
    """Keep ordinary merges within a session. Only identical cross-session turns share a search hit."""
    same, bindings = session.matches()
    # Check the hit first: old rows may use a different content_hash scheme.
    # The original probe has already checked the project, type and lifecycle.
    eligible, params = eligibility
    target = conn.execute(
        f"SELECT {same}, ({eligible}) FROM chunks WHERE id = ?", (*bindings, *params, hit.canonical_chunk_id)
    ).fetchone()
    if target and target[0]:
        return hit, False
    if has_own_row:
        return None, False
    if target and target[1]:
        return hit, True
    # The hash is only a seek key. Compare the bytes and the scope again.
    row = conn.execute(
        f"""SELECT id, {same} FROM chunks INDEXED BY idx_chunks_content_hash
            WHERE content_hash = ? AND {eligible} AND project IS ? AND content_type IS ?
              AND (source IS NULL OR source != 't3') AND {lifecycle_active_sql()}
            ORDER BY created_at, id LIMIT 1""",
        (*bindings, values["content_hash"], *params, values.get("project"), values["content_type"]),
    ).fetchone()
    return (DuplicateHit(row[0], "sha256", 0), not row[1]) if row else (None, False)


def _insert_or_merge_chunk(
    conn: apsw.Connection,
    values: dict[str, Any],
    probe: _DuplicateProbe | None = None,
    *,
    alias_project: str | None = None,
    turn_session: TurnSession | None = None,
) -> str:
    if "content" in values and "content_class" not in values:
        values = {
            **values,
            "content_class": classify_content_class(
                str(values["content"]),
                content_type=values.get("content_type"),
                tags=values.get("tags"),
                source=values.get("source"),
                source_file=values.get("source_file"),
                project=values.get("project"),
            ),
        }
    chunk_id = values["id"]
    arguments = dict(
        chunk_id=chunk_id,
        content=str(values["content"]),
        created_at=values.get("created_at"),
        project=values.get("project"),
        content_type=values.get("content_type"),
        hidden=is_hidden_source_class(values.get("source_class")),
        exclude_sources=("t3",),
    )
    if alias_project is not None:
        arguments["alias_project"] = alias_project
    if probe is None or probe.arguments != arguments:
        probe = _lookup_duplicate(conn, arguments, watcher=values.get("source") == "realtime_watcher")
    duplicate, fields = probe.hit, probe.fields
    if chunk_id != probe.resolved_id:
        chunk_id = probe.resolved_id
        values = dict(values, id=chunk_id)
    keep_turn = False
    if turn_session and (duplicate is None or duplicate.mechanism != "alias"):
        # A replay of the original file can arrive after the first commit but
        # before queue retirement. The primary key beats any new text twin.
        own = conn.execute(
            """SELECT aggregated_into, source_end_offset, source_last_queued_at, archived_at, created_at,
                      conversation_id = ? AND source_file = ? AND content = ? AND source = ?
                      AND (? IS NULL OR source_class IS ?)
               FROM chunks WHERE id=?""",
            (
                turn_session.conversation_id,
                values["source_file"],
                values["content"],
                values["source"],
                values.get("source_class"),
                values.get("source_class"),
                chunk_id,
            ),
        ).fetchone()
        if own:
            parent, offset, queued, archived, created, same_event = own
            if same_event and parent is not None:
                _merge_watcher_source_position(conn, chunk_id=chunk_id, incoming=values, reactivate=True)
                return chunk_id
            if same_event and archived is None:
                if values["source"] == "realtime" and created == values["created_at"]:
                    return chunk_id
                if offset is not None and offset == values.get("source_end_offset"):
                    # A second read of the transcript can have a fresh queue
                    # timestamp. Keep the rewind fence, not a second sighting.
                    if queued != values.get("source_last_queued_at"):
                        _merge_watcher_source_position(conn, chunk_id=chunk_id, incoming=values)
                    return chunk_id
        if duplicate:
            eligibility = turn_eligibility(conn, values)
            duplicate, keep_turn = _turn_duplicate(
                conn, values, duplicate, turn_session, eligibility, has_own_row=own is not None
            )
            if duplicate is None and own is None and probe.hit.near_query:
                duplicate = probe.hit.near_query.best(conn, arguments["content"], turn_session)
            if keep_turn and values["source"] == "realtime_watcher":
                kept = moved_kept_turn(conn, values, turn_session, eligibility)
                if kept:
                    # Keep the original file and conversation together for rewind.
                    _merge_watcher_source_position(conn, chunk_id=kept[0], incoming=dict(values, source_file=kept[1]))
                    return kept[0]
    if duplicate is not None:
        if not keep_turn:
            _merge_watcher_source_position(conn, chunk_id=duplicate.canonical_chunk_id, incoming=values)
        merge_duplicate_chunk(
            conn,
            canonical_id=duplicate.canonical_chunk_id,
            duplicate_id=chunk_id,
            incoming=values,
            mechanism=duplicate.mechanism,
            hamming_distance_value=duplicate.hamming_distance,
            ensure_schema=False,
            preserve_existing_alias=True,
            keep_turn=keep_turn,
        )
        return chunk_id if keep_turn else duplicate.canonical_chunk_id
    _merge_watcher_source_position(conn, chunk_id=chunk_id, incoming=values, reactivate=True)
    if merge_existing_chunk_seen(conn, chunk_id=chunk_id, incoming=values, ensure_schema=False):
        return chunk_id
    existing = conn.execute("SELECT id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    if existing:
        merge_existing_chunk_content(conn, chunk_id=chunk_id, incoming=values, ensure_schema=False)
        return chunk_id
    # Canonical insertion discards supplied fingerprints if scrubbing changes text.
    values = dict(
        values,
        dedupe_hash=fields.dedupe_hash,
        simhash=fields.simhash,
        **{f"simhash_band_{i}": band for i, band in enumerate(fields.bands)},
    )
    _insert_chunk(conn, values)
    return chunk_id


def _merge_watcher_source_position(
    conn: apsw.Connection,
    *,
    chunk_id: str,
    incoming: dict[str, Any],
    reactivate: bool = False,
) -> None:
    """Merge same-file watcher provenance without mutating cross-source canonicals."""
    if incoming.get("source") != "realtime_watcher" or incoming.get("source_end_offset") is None:
        return
    cols = _columns(conn, "chunks")
    required = {"source", "source_file", "source_end_offset", "source_last_queued_at"}
    if not required.issubset(cols):
        return
    select_cols = ["source", "source_file", "source_end_offset", "source_last_queued_at"]
    has_archived_at = "archived_at" in cols
    if has_archived_at:
        select_cols.append("archived_at")
    if "aggregated_into" in cols:
        select_cols.append("aggregated_into")
    row = conn.execute(
        f"SELECT {', '.join(select_cols)} FROM chunks WHERE id = ?",
        (chunk_id,),
    ).fetchone()
    if not row or row[0] != "realtime_watcher" or row[1] != incoming.get("source_file"):
        return
    existing_offset = row[2]
    incoming_offset = int(incoming["source_end_offset"])
    existing_archived_at = row[4] if has_archived_at else None
    reactivating = reactivate and existing_archived_at is not None
    if reactivating:
        merged_offset = incoming_offset
    else:
        merged_offset = incoming_offset if existing_offset is None else min(int(existing_offset), incoming_offset)
    existing_queued_at = row[3]
    incoming_queued_at = incoming.get("source_last_queued_at")
    if reactivating and incoming_queued_at is not None:
        merged_queued_at = float(incoming_queued_at)
    elif incoming_queued_at is None:
        merged_queued_at = existing_queued_at
    elif existing_queued_at is None:
        merged_queued_at = float(incoming_queued_at)
    else:
        merged_queued_at = max(float(existing_queued_at), float(incoming_queued_at))
    updates: dict[str, Any] = {
        "source_end_offset": merged_offset,
        "source_last_queued_at": merged_queued_at,
    }
    if reactivating:
        updates["archived_at"] = None
        if "archived" in cols:
            updates["archived"] = 0
        if "status" in cols:
            updates["status"] = "superseded" if "aggregated_into" in cols and row[-1] is not None else "active"
        if "value_type" in cols:
            updates["value_type"] = incoming.get("value_type") or "high"
    assignments = ", ".join(f"{column} = ?" for column in updates)
    conn.execute(f"UPDATE chunks SET {assignments} WHERE id = ?", [*updates.values(), chunk_id])


def _refresh_realtime_watcher_ingested_at(conn: apsw.Connection, chunk_id: str, ingested_at: int) -> None:
    cols = _columns(conn, "chunks")
    if "ingested_at" not in cols or "source" not in cols:
        return
    conn.execute(
        """
        UPDATE chunks
        SET ingested_at = ?
        WHERE id = ?
          AND source = 'realtime_watcher'
        """,
        (ingested_at, chunk_id),
    )


def _ensure_watcher_liveness_schema(conn: apsw.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS watcher_liveness_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id TEXT NOT NULL,
            ingested_at INTEGER NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_watcher_liveness_ingested_at ON watcher_liveness_events(ingested_at)")


def _record_watcher_liveness(conn: apsw.Connection, chunk_id: str, ingested_at: int) -> None:
    conn.execute(
        """
        INSERT INTO watcher_liveness_events (chunk_id, ingested_at)
        VALUES (?, ?)
        """,
        (chunk_id, ingested_at),
    )
    conn.execute(
        "DELETE FROM watcher_liveness_events WHERE ingested_at < ?",
        (ingested_at - 86_400,),
    )


def _event_payload(event: dict[str, Any]) -> dict[str, Any]:
    if "kind" in event:
        return event
    if "content" in event and "memory_type" in event:
        return {"kind": "store_memory", **event}
    if "session_id" in event and "content" in event:
        return {"kind": "hook_chunk", **event}
    return {"kind": "unknown", **event}


def _fallback_replay_marker(event: dict[str, Any], chunk_id: str) -> FallbackReplayMarker | None:
    raw_metadata = event.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    raw_path = event.get("fallback_source_path") or metadata.get("fallback_source_path")
    if not raw_path:
        return None
    raw_origin = event.get("origin_repo_path") or metadata.get("origin_repo_path")
    origin_repo_path = Path(str(raw_origin)).expanduser() if raw_origin else None
    marker_path = Path(str(raw_path)).expanduser()
    if origin_repo_path is not None and not marker_path.is_absolute():
        marker_path = origin_repo_path / marker_path
    project = event.get("project")
    return FallbackReplayMarker(
        path=marker_path,
        chunk_id=chunk_id,
        project=str(project) if project else None,
        origin_repo_path=origin_repo_path,
    )


_reported_holds: dict[Path, tuple[int, ...]] = {}


def _report_unreadable_hold(path: Path, log_path: Path) -> None:
    try:
        info = path.lstat()
        signature = (os.getpid(), info.st_ino, info.st_size, info.st_mtime_ns)
    except OSError:
        signature = (os.getpid(),)
    if _reported_holds.get(path) != signature:
        _log(log_path, f"Cannot read {path.name!r}, leaving both files in place")
        _reported_holds[path] = signature


class _StoreCleaningError(Exception):
    """Leave the entire queue file for retry without exposing its contents."""


def _partition_fallbacks(
    path: Path, events: list[dict[str, Any]], log_path: Path, git_cache: DrainGitCache
) -> tuple[list[dict[str, Any]], int]:
    """Publish held lines before retiring their copies from the live queue."""
    from .fallback_replay import parse_fallback_file
    from .queue_io import _sync_directory, durable_retire_queue_file

    destination = path.with_name(path.name + ".held")
    try:
        previous = [event for _, event in read_hold(destination)]
    except UnreadableHold:
        _report_unreadable_hold(destination, log_path)
        raise
    # A crash can leave both copies. Match occurrences, including repeated identical lines.
    published = Counter(json.dumps(event, sort_keys=True) for event in previous)
    ready, held = [], []
    reasons = set()
    for event in events:
        if published:
            key = json.dumps(event, sort_keys=True)
            if published[key]:
                published[key] -= 1
                continue
        if deliberate_store_event(event):
            # Both drains pass here before opening the write transaction. Use
            # the same cleaned text as _apply_store, and publish before removal.
            try:
                body = sqlite_text(scrub_for_storage(str(event.get("content") or "").strip())[0].strip())
                refusal = deliberate_refusal(body, event)
            except Exception:
                _log(log_path, f"{path.name} could not clean queued save, retained for retry")
                raise _StoreCleaningError from None
            if refusal:
                reasons.add(refusal)
                held.append(event)
                continue
        failure = "source"
        try:
            metadata = event.get("metadata")
            if isinstance(metadata, dict) and metadata.get("origin_checked") is True:
                ready.append(event)
                continue
            marker = _fallback_replay_marker(event, "")
            if marker:
                entry = parse_fallback_file(marker.path, git_cache=git_cache)
                if entry.hold_reason:
                    failure = "scope" if entry.tracked else "origin"
                    raise ValueError(entry.hold_reason)
                if entry.tracked and marker.project != entry.project:
                    failure = "project"
                    raise ValueError("queued project differs from the mapped repository")
        except Exception:
            reasons.add(failure)
            held.append(event)
        else:
            ready.append(event)
    count = len(events) - len(ready)
    if count:
        if held:
            _rewrite_events_file(destination, previous + held)
        else:
            # A visible rename may have survived a failed directory sync on the last pass.
            _sync_directory(destination.parent)
        if ready:
            _rewrite_events_file(path, ready)
        else:
            durable_retire_queue_file(path)
        reason = ", ".join(sorted(reasons)) or "retry"
        _log(log_path, f"{destination.name} held_fallback_events={count} reason={reason}")
    return ready, count


def _mark_fallback_replays(
    markers: list[FallbackReplayMarker], log_path: Path, *, git_cache: dict[Path, dict[Path, str]]
) -> None:
    if not markers:
        return
    from .fallback_replay import load_scope_map, mark_fallback_stored

    scope_map = load_scope_map()

    seen: set[tuple[Path, str]] = set()
    for marker in markers:
        key = (marker.path, marker.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        try:
            mark_fallback_stored(
                marker.path,
                chunk_id=marker.chunk_id,
                project=marker.project,
                origin_repo_path=marker.origin_repo_path,
                git_cache=git_cache,
                scope_map=scope_map,
            )
        except Exception as exc:
            _log(log_path, f"WARN: stored fallback chunk {marker.chunk_id} but could not mark {marker.path}: {exc}")


def _mark_fallback_replays_best_effort(
    markers: list[FallbackReplayMarker], log_path: Path, *, git_cache: dict[Path, dict[Path, str]]
) -> None:
    try:
        _mark_fallback_replays(markers, log_path, git_cache=git_cache)
    except Exception as exc:
        message = f"WARN: post-commit fallback replay marker update failed: {exc}"
        try:
            _log(log_path, message)
        except Exception:
            logger.warning(message)


def _events_include_store(events: list[dict[str, Any]]) -> bool:
    return any(_event_payload(event).get("kind") == "store_memory" for event in events)


def _is_missing_chunks_error(exc: BaseException) -> bool:
    return "no such table: chunks" in str(exc).lower()


def _event_created_at(event: dict[str, Any]) -> str:
    raw_created_at = event.get("created_at")
    if raw_created_at:
        return str(raw_created_at)
    raw_queued_at = event.get("queued_at")
    if isinstance(raw_queued_at, int | float):
        return datetime.fromtimestamp(float(raw_queued_at), timezone.utc).isoformat()
    if raw_queued_at:
        return str(raw_queued_at)
    return datetime.now(timezone.utc).isoformat()


def _metadata_with_enrichment_provenance(raw_metadata: Any, event: dict[str, Any]) -> str | None:
    provenance: dict[str, str] = {}
    for key in ("enrichment_model", "enrichment_backend"):
        value = str(event.get(key) or "").strip()
        if value:
            provenance[key] = value
    enriched_by = str(event.get("enriched_by") or provenance.get("enrichment_model") or "").strip()
    if enriched_by:
        provenance["enriched_by"] = enriched_by
    if not provenance:
        return None

    if isinstance(raw_metadata, dict):
        metadata = dict(raw_metadata)
    elif raw_metadata:
        try:
            parsed = json.loads(str(raw_metadata))
            metadata = parsed if isinstance(parsed, dict) else {"_previous_metadata_raw": raw_metadata}
        except (TypeError, json.JSONDecodeError):
            metadata = {"_previous_metadata_raw": raw_metadata}
    else:
        metadata = {}

    metadata.update(provenance)
    return json.dumps(metadata)


def _auto_supersede_dry_run() -> bool | None:
    raw = str(os.environ.get("BRAINLAYER_AUTO_SUPERSEDE") or "").strip().lower()
    if raw in {"", "0", "false", "off", "no"}:
        return None
    return raw != "apply"


def _enrichment_hook_chunk(
    conn: apsw.Connection,
    chunk_id: str,
    *,
    entity: str,
    provenance_class: str,
) -> dict[str, Any] | None:
    cols = _columns(conn, "chunks")
    selected = [
        col for col in ("id", "content", "content_type", "sender", "created_at", "provenance_class") if col in cols
    ]
    if not selected:
        return None
    row = conn.execute(f"SELECT {', '.join(selected)} FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    if not row:
        return None
    chunk = dict(zip(selected, row, strict=False))
    chunk["entity"] = entity
    if provenance_class:
        chunk["provenance_class"] = provenance_class
    return chunk


def _run_enrichment_provenance_hooks(
    conn: apsw.Connection,
    event: dict[str, Any],
    *,
    chunk_id: str,
    provenance_class: str,
) -> None:
    entities = event.get("entities")
    if not entities:
        return
    if not conn.execute("SELECT 1 FROM chunks WHERE id = ?", (chunk_id,)).fetchone():
        return

    try:
        enqueue_provenance_resolution_for_entities(conn, entities, chunk_id=chunk_id, commit=False)
    except Exception:
        logger.exception("Failed to enqueue provenance resolution for drained chunk_id=%s", chunk_id)

    dry_run = _auto_supersede_dry_run()
    if dry_run is None:
        return

    try:
        from .provenance_autosupersede import auto_supersede
        from .provenance_integration import _entity_name_from_payload

        for entity in entities:
            entity_name = _entity_name_from_payload(entity)
            if not entity_name:
                continue
            chunk = _enrichment_hook_chunk(
                conn,
                chunk_id,
                entity=entity_name,
                provenance_class=provenance_class,
            )
            if chunk is None:
                continue
            report = auto_supersede(conn, chunk, dry_run=dry_run, commit=False)
            if (
                report.candidate_count
                or report.contradiction_count
                or report.would_supersede_count
                or report.pending_confirm_count
                or report.skipped_count
            ):
                mode = "dry_run" if dry_run else "apply"
                logger.info(
                    "drain auto_supersede %s entity=%s candidates=%s contradictions=%s would_supersede=%s "
                    "superseded=%s pending_confirm=%s skipped=%s",
                    mode,
                    report.entity,
                    report.candidate_count,
                    report.contradiction_count,
                    report.would_supersede_count,
                    report.superseded_count,
                    report.pending_confirm_count,
                    report.skipped_reason or report.skipped_count,
                )
    except Exception:
        logger.exception("drain auto_supersede failed for chunk_id=%s", chunk_id)


def _apply_store_supersedes(conn: apsw.Connection, old_chunk_id: str | None, new_chunk_id: str) -> None:
    if not old_chunk_id:
        return
    cols = _columns(conn, "chunks")
    if "superseded_by" not in cols:
        return
    from .pending_store import retirement_target

    old_chunk_id, _ = retirement_target(conn, old_chunk_id, new_chunk_id)
    if old_chunk_id is None:
        return
    if "status" in cols:
        # Match VectorStore.supersede_chunk even when the lifecycle columns are empty.
        if not conn.execute(
            "SELECT 1 FROM chunks WHERE id = ? AND COALESCE(status, 'active') = 'active'",
            (new_chunk_id,),
        ).fetchone():
            return
        conn.execute(
            "UPDATE chunks SET superseded_by = ?, status = 'superseded' WHERE id = ?",
            (new_chunk_id, old_chunk_id),
        )
    else:
        conn.execute("UPDATE chunks SET superseded_by = ? WHERE id = ?", (new_chunk_id, old_chunk_id))
    for vector_table in ("chunk_vectors", "chunk_vectors_binary"):
        if conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?", (vector_table,)).fetchone():
            conn.execute(f"DELETE FROM {vector_table} WHERE chunk_id = ?", (old_chunk_id,))


def _apply_store(conn: apsw.Connection, event: dict[str, Any], probe: _DuplicateProbe | None = None) -> ApplyResult:
    raw_content = event.get("content")
    if raw_content is None:
        logger.warning("Skipping malformed store event without content")
        return ApplyResult()
    content = str(raw_content).strip()
    if not content:
        logger.warning("Skipping malformed store event with empty content")
        return ApplyResult()
    # Scrub before anything is derived from the text: stored row, FTS copy,
    # summary and content_hash (so dedup keys on the scrubbed text) all follow.
    content, scrub_metadata = scrub_for_storage(content)
    content = sqlite_text(content.strip())
    chunk_id = event.get("chunk_id") or f"manual-{uuid.uuid4().hex[:16]}"
    if deliberate_store_event(event):
        # A changed scrub result after partitioning must fail the write and
        # keep the live event for the next pass, never count it as delivered.
        if refusal := deliberate_refusal(content, event):
            raise ValueError(refusal)
    else:
        recursive_reason = recursive_mcp_output_reason(
            content,
            chunk_id=chunk_id,
            source_file=event.get("source_file"),
            reject_precompact=True,
        )
        if recursive_reason:
            logger.warning("Skipping recursive MCP store event: %s", recursive_reason)
            return ApplyResult()
    now = datetime.now(timezone.utc).isoformat()
    created_at = _event_created_at(event)
    metadata = {"memory_type": event.get("memory_type", "note")}
    raw_metadata = event.get("metadata")
    if isinstance(raw_metadata, dict):
        metadata.update(raw_metadata)
    elif raw_metadata:
        logger.warning("Skipping non-object store metadata for chunk_id=%s", event.get("chunk_id"))
    already_masked = event.get(MASKED_FIELDS_KEY) or ()
    tags, tag_findings = scrub_tags(event.get("tags"), numbers="tags" not in already_masked)
    # Metadata carried in on the event is stored free text too (#962 review N4).
    metadata, metadata_findings = scrub_nested(metadata)
    # Content findings merge last: the quarantine count describes the chunk body.
    for found in (metadata_findings, tag_findings, scrub_metadata):
        metadata = merge_scrub_metadata(metadata, found)
    # A --pending-only publication may outlive either queue's cleanup. Bind a
    # merge to its original reservation in the same transaction as the merge.
    pending_key = metadata.get("brainbar_queue_id") if event.get("source") == "pending" else None
    if pending_key:
        from . import pending_store

        if prior := pending_store.delivered(conn.cursor(), pending_key):
            if not pending_store.matches_reservation(conn.cursor(), pending_key, chunk_id, prior):
                raise ValueError("pending delivery belongs to another reservation")
            return ApplyResult(chunk_id=prior)
    supersedes = event.get("supersedes") or metadata.get("supersedes")
    explicit_chunk_origin = event.get("chunk_origin") or metadata.get("chunk_origin")
    conversation_id = event.get("conversation_id") or metadata.get("conversation_id")
    position = None
    if conversation_id:
        position_row = conn.execute(
            """
            SELECT COALESCE(MAX(position), -1) + 1
            FROM chunks
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()
        position = int(position_row[0]) if position_row else 0
    existing = conn.execute("SELECT content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    if existing:
        if str(existing[0]).strip() == content:
            merge_existing_chunk_seen(
                conn,
                chunk_id=chunk_id,
                incoming={
                    "id": chunk_id,
                    "content": content,
                    "tags": json.dumps(tags) if tags else None,
                    "importance": numeric_importance(event.get("importance")),
                    "created_at": created_at,
                    "last_seen_at": now,
                },
            )
            _apply_store_supersedes(conn, supersedes, chunk_id)
            marker = _fallback_replay_marker(event, chunk_id)
            return ApplyResult(chunk_id=chunk_id, fallback_markers=(marker,) if marker else ())
        # A fallback ID describes the source, even if the stored row has
        # since been merged or masked. Marker writeback revalidates the ID.
        marker = _fallback_replay_marker(event, chunk_id) if str(chunk_id).startswith("fallback-") else None
        return ApplyResult(collision_chunk_id=chunk_id, fallback_markers=(marker,) if marker else ())
    stored_chunk_id = _insert_or_merge_chunk(
        conn,
        {
            "id": chunk_id,
            "content": content,
            "metadata": json.dumps(metadata),
            "source_file": "brainlayer-queue",
            "project": event.get("project"),
            "content_type": event.get("memory_type", "note"),
            "value_type": "high",
            "char_count": len(content),
            "source": event.get("source") or "manual",
            "created_at": created_at,
            "enriched_at": now,
            "enrich_status": "success",
            "summary": content[:200],
            "tags": json.dumps(tags) if tags else None,
            "importance": numeric_importance(event.get("importance")),
            "content_hash": _content_hash(content),
            "conversation_id": conversation_id,
            "position": position,
            "chunk_origin": detect_chunk_origin(content, explicit_chunk_origin),
            **masked_fields("content", "summary", "tags"),
        },
        probe,
    )
    if pending_key and stored_chunk_id != chunk_id:
        pending_store.link_receipt(conn.cursor(), pending_key, chunk_id, stored_chunk_id)
    _apply_store_supersedes(conn, supersedes, stored_chunk_id)
    entity_id = event.get("entity_id") or metadata.get("entity_id")
    if entity_id and {"kg_entities", "kg_entity_chunks"}.issubset(_table_names(conn)):
        if conn.execute("SELECT id FROM kg_entities WHERE id = ?", (entity_id,)).fetchone():
            conn.execute(
                """
                INSERT OR REPLACE INTO kg_entity_chunks(entity_id, chunk_id, relevance, context)
                VALUES (?, ?, ?, ?)
                """,
                (entity_id, stored_chunk_id, 1.0, f"Stored via brain_store: {event.get('memory_type', 'note')}"),
            )
        else:
            logger.warning("Skipping entity link for unknown entity_id=%s chunk_id=%s", entity_id, chunk_id)
    marker_chunk_id = str(event.get("chunk_id") or stored_chunk_id)
    marker = _fallback_replay_marker(event, marker_chunk_id)
    return ApplyResult(chunk_id=stored_chunk_id, fallback_markers=(marker,) if marker else ())


def _apply_watcher(conn: apsw.Connection, event: dict[str, Any], probe: _DuplicateProbe | None = None) -> ApplyResult:
    chunk_id = event.get("chunk_id")
    raw_content = event.get("content")
    if not chunk_id or raw_content is None:
        logger.warning("Skipping malformed watcher event without chunk_id/content")
        return ApplyResult()
    content = str(raw_content).strip()
    if not content:
        logger.warning("Skipping malformed watcher event with empty content")
        return ApplyResult()
    # Events queued before the setting was turned on are masked before dedupe sees them.
    already_masked = event.get(MASKED_FIELDS_KEY) or ()
    before_mask = content
    if "content" not in already_masked:
        content = mask_for_storage(content)
    content = sqlite_text(content)
    if "content" not in already_masked:
        chunk_id = _watcher_chunk_id_after_mask(
            chunk_id,
            before_mask=sqlite_text(before_mask),
            after_mask=content,
        )
    source_file = event.get("source_file") or "realtime-watcher"
    recursive_reason = recursive_mcp_output_reason(
        content,
        chunk_id=chunk_id,
        source_file=source_file,
        reject_precompact=True,
    )
    if recursive_reason:
        logger.warning("Skipping recursive MCP watcher event: %s", recursive_reason)
        return ApplyResult()
    # A merge copies the incoming tags without the canonical insert, so mask them here.
    tags = event.get("tags")
    if "tags" not in already_masked:
        tags = mask_tags_for_storage(tags)
    ingested_at = int(time.time())
    metadata = dict(event.get("metadata") or {})
    if event.get("queued_at") is not None:
        metadata["ingest_queued_at"] = event["queued_at"]
    values = {
        "id": chunk_id,
        "content": content,
        "metadata": json.dumps(metadata),
        "source_file": source_file,
        "project": event.get("project"),
        "content_type": event.get("content_type") or "assistant_text",
        "value_type": event.get("value_type") or "high",
        "char_count": len(content),
        "source": "realtime_watcher",
        "created_at": event.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "ingested_at": ingested_at,
        "conversation_id": event.get("conversation_id"),
        "sender": event.get("sender"),
        "tags": json.dumps(tags) if tags else None,
        "content_hash": _content_hash(content),
        "chunk_origin": detect_chunk_origin(content, event.get("chunk_origin")),
        **masked_fields("content", "tags"),
    }
    if event.get("source_end_offset") is not None:
        values["source_end_offset"] = int(event["source_end_offset"])
    if event.get("queued_at") is not None:
        values["source_last_queued_at"] = float(event["queued_at"])
    if event.get("content_class"):
        values["content_class"] = event.get("content_class")
    raw_provenance_class = event.get("provenance_class")
    provenance_class = normalize_provenance_class(raw_provenance_class)
    if raw_provenance_class is not None and provenance_class is None:
        logger.warning(
            "Watcher drain refused invalid provenance_class=%r for chunk_id=%s",
            raw_provenance_class,
            chunk_id,
        )
    if provenance_class is not None:
        values["provenance_class"] = provenance_class
    source_class = normalize_source_class(event.get("source_class"))
    if source_class is not None and "source_class" in _columns(conn, "chunks"):
        values["source_class"] = source_class
    stored_chunk_id = _insert_or_merge_chunk(
        conn,
        values,
        probe,
        alias_project=event.get("alias_project"),
        turn_session=TurnSession(values["conversation_id"], metadata.get("codex_native_session_id"))
        if values["conversation_id"]
        else None,
    )
    _refresh_realtime_watcher_ingested_at(conn, stored_chunk_id, ingested_at)
    _record_watcher_liveness(conn, stored_chunk_id, ingested_at)
    return ApplyResult(chunk_id=stored_chunk_id)


def _apply_rewind_archive(conn: apsw.Connection, event: dict[str, Any]) -> ApplyResult:
    source_file = str(event.get("source_file") or "").strip()
    conversation_id = str(event.get("conversation_id") or "").strip()
    try:
        old_offset = int(event.get("old_offset"))
        new_offset = int(event.get("new_offset"))
        detected_at = float(event.get("rewind_detected_at"))
    except (TypeError, ValueError):
        logger.warning("Skipping malformed rewind archive event")
        return ApplyResult()
    if not source_file or not conversation_id or old_offset <= new_offset or new_offset < 0:
        logger.warning("Skipping malformed rewind archive bounds for %s", source_file or "unknown")
        return ApplyResult()
    cols = _columns(conn, "chunks")
    if not {"source_end_offset", "source_last_queued_at", "archived_at"}.issubset(cols):
        raise RuntimeError("rewind archival schema is incomplete")
    assignments = ["archived_at = ?"]
    params: list[Any] = [datetime.now(timezone.utc).isoformat()]
    params.extend([source_file, conversation_id, new_offset, old_offset, detected_at])
    conn.execute(
        f"""
        UPDATE chunks
        SET {", ".join(assignments)}
        WHERE source = 'realtime_watcher'
          AND source_file = ?
          AND conversation_id = ?
          AND archived_at IS NULL
          AND source_end_offset IS NOT NULL
          AND source_end_offset > ?
          AND source_end_offset <= ?
          AND (source_last_queued_at IS NULL OR source_last_queued_at <= ?)
        """,
        params,
    )
    return ApplyResult()


def _apply_hook(conn: apsw.Connection, event: dict[str, Any], probe: _DuplicateProbe | None = None) -> ApplyResult:
    raw_content = event.get("content")
    if raw_content is None:
        logger.warning("Skipping malformed hook event without content")
        return ApplyResult()
    raw_text = str(raw_content)
    if not raw_text.strip():
        logger.warning("Skipping malformed hook event with empty content")
        return ApplyResult()
    content, scrub_metadata, recompute = _hook_content(event, raw_text)
    scrub_metadata = merge_scrub_metadata(scrub_metadata, event.get("metadata") or {})
    # Truncated digest that NAMES the chunk (id suffix + queue key). It is not a
    # content hash: the content_hash column is filled by the canonical contract.
    session_id, id_digest, chunk_id = _hook_identity(
        event,
        raw_content=raw_text,
        content=content,
        recompute=recompute,
    )
    source_file = event.get("source_file") or "realtime-hook"
    recursive_reason = recursive_mcp_output_reason(
        content,
        chunk_id=chunk_id,
        source_file=source_file,
        reject_precompact=True,
    )
    # Stop carries a session's own answer, which can quote the protocol, an outage or a judge's fields.
    # The hook that wrote the store itself kept those answers.
    quoted_by_stop = event.get("stop_turn") is True and recursive_reason in (
        "jsonrpc_message",
        "invalid_jsonrpc_mcp_output",
        "brainlayer_mcp_unavailable_diagnostic",
        "rt-agent judge notes",
        "precompact_checkpoint_noise",
    )
    # Only an answer can quote a checkpoint. A prompt that carries one asks for it.
    if recursive_reason == "precompact_checkpoint_noise":
        prompt, answer, _ = content.partition("Assistant: ")
        quoted_by_stop = quoted_by_stop and bool(answer) and not is_precompact_checkpoint_content(prompt)
    if recursive_reason and not quoted_by_stop:
        logger.warning("Skipping recursive MCP hook event: %s", recursive_reason)
        return ApplyResult()
    ts_raw = event.get("timestamp")
    try:
        timestamp = float(ts_raw) if ts_raw is not None else time.time()
    except (TypeError, ValueError):
        logger.warning("Invalid hook timestamp %r; using current time", ts_raw)
        timestamp = time.time()
    created_at = (
        str(event["created_at"])
        if event.get("created_at")
        else datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    )
    metadata = {"session_id": session_id, "id_digest": id_digest}
    if isinstance(event.get("cwd"), str) and isinstance(event.get("has_prompt"), bool):
        metadata.update(cwd=event["cwd"], has_prompt=event["has_prompt"])
    metadata.update(scrub_metadata)
    stored_chunk_id = _insert_or_merge_chunk(
        conn,
        {
            "id": chunk_id,
            "content": content,
            "metadata": json.dumps(metadata),
            "source_file": source_file,
            "project": event.get("project"),
            "content_type": "assistant_text",
            "value_type": "high",
            "char_count": len(content),
            "source": "realtime",
            "created_at": created_at,
            "conversation_id": session_id,
            "importance": 5,
            "content_hash": _content_hash(content),
            "chunk_origin": detect_chunk_origin(content, event.get("chunk_origin")),
            **masked_fields("content"),
        },
        probe,
        **(
            {"turn_session": TurnSession(session_id)}
            if event.get("stop_turn") is True and event.get("session_id")
            else {}
        ),
    )
    return ApplyResult(chunk_id=stored_chunk_id)


def _apply_enrichment(conn: apsw.Connection, event: dict[str, Any]) -> None:
    chunk_id = event.get("chunk_id")
    if not chunk_id:
        logger.warning("Skipping malformed enrichment event without chunk_id")
        return
    from .pipeline.cloud_scrub import scrub_llm_output

    # A queued event may predate the scrub-before-cloud fix, so the drain scrubs
    # model output itself rather than trusting the producer. A scrub failure
    # raises and the event is not applied.
    enrichment = mask_enrichment_for_storage(scrub_llm_output(event.get("enrichment") or {}))
    entities = mask_value_for_storage(scrub_llm_output(event.get("entities")))
    cols = _columns(conn, "chunks")
    if "content_hash" in cols and event.get("content_hash"):
        row = conn.execute("SELECT content_hash, content FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not row:
            return
        current_hash = row[0] or _content_hash(str(row[1] or ""))
        if current_hash and current_hash != event["content_hash"]:
            logger.warning("Skipping stale enrichment for chunk_id=%s content_hash mismatch", chunk_id)
            return
    updates: dict[str, Any] = {}
    mappings = {
        "summary": "summary",
        "importance": "importance",
        "intent": "intent",
        "epistemic_level": "epistemic_level",
        "version_scope": "version_scope",
        "debt_impact": "debt_impact",
        "sentiment_label": "sentiment_label",
        "sentiment_score": "sentiment_score",
    }
    for key, col in mappings.items():
        if col in cols and key in enrichment:
            updates[col] = enrichment[key]
    for key in ("tags", "primary_symbols", "external_deps", "key_facts", "resolved_queries", "sentiment_signals"):
        if key in cols and enrichment.get(key) is not None:
            updates[key] = json.dumps(enrichment[key])
    if "resolved_query" in cols:
        resolved_query = enrichment.get("resolved_query")
        if (
            not resolved_query
            and isinstance(enrichment.get("resolved_queries"), list)
            and enrichment["resolved_queries"]
        ):
            resolved_query = enrichment["resolved_queries"][0]
        if resolved_query:
            updates["resolved_query"] = resolved_query
    if "raw_entities_json" in cols and entities is not None:
        updates["raw_entities_json"] = json.dumps(entities)
    if "content_hash" in cols and event.get("content_hash"):
        updates["content_hash"] = event["content_hash"]
    raw_provenance_class = event.get("provenance_class")
    provenance_class = normalize_provenance_class(raw_provenance_class)
    if raw_provenance_class is not None and provenance_class is None:
        logger.warning(
            "Enrichment drain refused invalid provenance_class=%r for chunk_id=%s",
            raw_provenance_class,
            chunk_id,
        )
    if "provenance_class" in cols and provenance_class is not None:
        updates["provenance_class"] = provenance_class
    enrichment_model = str(event.get("enrichment_model") or "").strip()
    if "enrichment_model" in cols and enrichment_model:
        updates["enrichment_model"] = enrichment_model
    enrichment_backend = str(event.get("enrichment_backend") or "").strip()
    if "enrichment_backend" in cols and enrichment_backend:
        updates["enrichment_backend"] = enrichment_backend
    enrichment_version = str(event.get("enrichment_version") or "").strip()
    if "enrichment_version" in cols and enrichment_version:
        updates["enrichment_version"] = enrichment_version
    if "metadata" in cols:
        row = conn.execute("SELECT metadata FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not row:
            return
        metadata_json = _metadata_with_enrichment_provenance(row[0], event)
        if metadata_json is not None:
            updates["metadata"] = metadata_json
    requested_status = str(enrichment.get("enrich_status") or "success").strip()
    if requested_status not in {"success", "duplicate"}:
        requested_status = "success"
    if "enriched_at" in cols:
        updates["enriched_at"] = datetime.now(timezone.utc).isoformat()
    if "enrich_status" in cols:
        updates["enrich_status"] = requested_status
    if updates:
        assignments = ", ".join(f"{col} = ?" for col in updates)
        conn.execute(f"UPDATE chunks SET {assignments} WHERE id = ?", [*updates.values(), chunk_id])
    _run_enrichment_provenance_hooks(
        conn, {**event, "entities": entities}, chunk_id=chunk_id, provenance_class=provenance_class or ""
    )


def _apply_event(conn: apsw.Connection, event: dict[str, Any], probe: _DuplicateProbe | None = None) -> ApplyResult:
    event = _event_payload(event)
    kind = event.get("kind")
    if kind == "store_memory":
        return _apply_store(conn, event, probe)
    elif kind == "watcher_chunk":
        return _apply_watcher(conn, event, probe)
    elif kind == "hook_chunk":
        return _apply_hook(conn, event, probe)
    elif kind == "enrichment_update":
        _apply_enrichment(conn, event)
    elif kind == "rewind_archive":
        return _apply_rewind_archive(conn, event)
    elif kind == "hook_refused":
        logger.warning(
            "Turn of session %s not stored: the stop hook could not clean its text (%s, %s characters)",
            event.get("session_id"),
            event.get("error"),
            event.get("length"),
        )
    return ApplyResult()


def _apply_watcher_batch_event(
    conn: apsw.Connection, event: dict[str, Any], probe: _DuplicateProbe | None = None
) -> ApplyResult | None:
    """Isolate event data errors while preserving retry on database or storage failures."""
    conn.execute("SAVEPOINT watcher_queue_event")
    try:
        result = _apply_event(conn, event, probe)
    except (TypeError, ValueError, OverflowError, apsw.BindingsError, apsw.ConstraintError) as error:
        conn.execute("ROLLBACK TO watcher_queue_event")
        logger.error("Watcher event %s remains queued: %s", event.get("chunk_id"), error)
        result = None
    conn.execute("RELEASE watcher_queue_event")
    return result


def _read_events(path: Path) -> list[dict[str, Any]]:
    return _read_events_checked(path)[0]


def _read_events_checked(path: Path) -> tuple[list[dict[str, Any]], bool]:
    events = []
    clean = True
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                clean = False
                logger.warning("Skipping malformed JSON in %s:%d: %s", path, lineno, exc)
                continue
            if isinstance(event, dict):
                events.append(event)
            else:
                clean = False
                logger.warning("Skipping non-object JSON in %s:%d", path, lineno)
    return events, clean


def _table_names(conn: apsw.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual')")}


def _is_busy_error(exc: BaseException) -> bool:
    from .vector_store import WriterInUseError

    return isinstance(exc, WriterInUseError) or _is_sqlite_busy_error(exc)


def _default_embed_fn() -> Callable[[str], list[float]]:
    from .embeddings import get_embedding_model

    model = get_embedding_model()

    def embed_text(text: str) -> list[float]:
        embeddings = model.embed_texts([text], batch_size=1)
        if len(embeddings) != 1:
            raise RuntimeError(f"single text embedder returned {len(embeddings)} embeddings")
        return embeddings[0]

    return embed_text


def _embedding_enabled() -> bool:
    return os.environ.get("BRAINLAYER_DRAIN_EMBED", "1").lower() not in {"0", "false", "no"}


def _precompute_event_embeddings(
    events: list[dict[str, Any]],
    embed_fn: Callable[[str], list[float]] | None,
) -> dict[str, bytes]:
    if not _embedding_enabled():
        return {}
    contents = []
    for event in events:
        payload = _event_payload(event)
        if payload.get("kind") not in {"store_memory", "hook_chunk", "watcher_chunk"}:
            continue
        content = str(payload.get("content") or "").strip()
        if content:
            contents.append(content)
    if not contents:
        return {}
    resolved_embed_fn = embed_fn or _default_embed_fn()
    precomputed: dict[str, bytes] = {}
    for content in dict.fromkeys(contents):
        try:
            precomputed[content] = serialize_f32(resolved_embed_fn(content))
        except Exception as exc:
            logger.warning("Failed to precompute drained embedding: %s", exc)
    return precomputed


def _insert_precomputed_embedding(
    conn: apsw.Connection, chunk_id: str, embedding_bytes: bytes, *, content: str
) -> None:
    if "chunk_vectors" not in _table_names(conn):
        return
    canonical = conn.execute(
        "SELECT content FROM chunks WHERE id = ? AND aggregated_into IS NULL", (chunk_id,)
    ).fetchone()
    # The precomputed vector describes the incoming event, never a merged body.
    # Changed merges invalidate in dedupe; hotlane repairs the canonical text.
    if canonical is None or canonical[0] != content:
        return
    if conn.execute("SELECT 1 FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)).fetchone():
        return  # An unchanged replay keeps its existing canonical vector.
    conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,))
    conn.execute("INSERT INTO chunk_vectors (chunk_id, embedding) VALUES (?, ?)", (chunk_id, embedding_bytes))
    if "chunk_vectors_binary" in _table_names(conn):
        conn.execute("DELETE FROM chunk_vectors_binary WHERE chunk_id = ?", (chunk_id,))
        conn.execute(
            "INSERT INTO chunk_vectors_binary (chunk_id, embedding) VALUES (?, vec_quantize_binary(?))",
            (chunk_id, embedding_bytes),
        )


def _quarantine_file(path: Path, log_path: Path, reason: BaseException) -> None:
    target = path.with_name(f"{path.name}.bad")
    if target.exists():
        target = path.with_name(f"{path.name}.bad-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}")
    try:
        path.replace(target)
        _log(log_path, f"skipped poison queue file {path.name}: {reason}; moved_to={target.name}")
    except OSError as exc:
        _log(log_path, f"skipped poison queue file {path.name}: {reason}; quarantine_failed={exc}")


def _unlink_processed_file(path: Path, log_path: Path) -> bool:
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError as exc:
        _log(log_path, f"drain committed but could not unlink {path}: {exc}")
        return False


def _is_enrichment_queue_file(path: Path) -> bool:
    return path.name.startswith("enrichment-")


def _queue_telemetry(paths: list[Path], events: list[dict[str, Any]]) -> dict[str, Any]:
    sources = sorted({str(event.get("source") or "").strip() for event in events} - {""})
    kinds = {str(event.get("kind") or "").strip() for event in events}
    if "store_memory" in kinds:
        lane = "interactive"
    elif kinds & {"watcher_chunk", "hook_chunk", "rewind_archive"}:
        lane = "realtime"
    elif kinds == {"enrichment_update"}:
        lane = "enrichment"
    else:
        lane = "background"
    mtimes: list[float] = []
    for path in paths:
        try:
            mtimes.append(path.stat().st_mtime)
        except OSError:
            continue
    queued = IngestMetrics.origins(events, "queued_at") or mtimes
    return {
        "lane": lane,
        "queue_source": ",".join(sources) if sources else "unknown",
        "queue_wait_ms": max(0.0, (time.time() - min(queued)) * 1000.0) if queued else None,
    }


def _drain_operation(events: list[dict[str, Any]], default: str) -> str:
    kinds = {str(_event_payload(event).get("kind") or "").strip() for event in events}
    return "rewind_archive" if kinds == {"rewind_archive"} else default


def _clean_stop_temporaries(queue_dir: Path) -> None:
    """Killed publishers leave unpublished bytes. Never consume them as notes."""
    cutoff = time.time() - 86400
    for path in queue_dir.glob("stop-hook-*.tmp"):
        if not re.fullmatch(r"stop-hook-[0-9]+-[0-9a-f]{32}\.tmp", path.name):
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Cannot retire stale Stop temporary (%s)", type(exc).__name__)


def _has_high_priority_queue_files(queue_dir: Path) -> bool:
    try:
        return any(not _is_enrichment_queue_file(path) for path in queue_dir.glob("*.jsonl"))
    except OSError:
        return False


def _queue_file_priority(path: Path) -> tuple[int, str]:
    return (2 if _is_enrichment_queue_file(path) else 0, path.name)


class _PendingWatcherChunks:
    """Index only unretired watcher offsets from files already visited this pass."""

    def __init__(self) -> None:
        self.offsets: dict[tuple[str, str], list[tuple[float, list[int]]]] = {}

    def remember(self, events: list[dict[str, Any]]) -> None:
        # A watcher publication shares one queued_at. Search each publication
        # by offset instead of rescanning a long tail for every rewind intent.
        groups: dict[tuple[str, str, float], list[int]] = {}
        for event in events:
            if event.get("kind") != "watcher_chunk" or event.get("source_end_offset") is None:
                continue
            try:
                offset = int(event["source_end_offset"])
                queued = float(event["queued_at"]) if event.get("queued_at") is not None else float("-inf")
            except (ValueError, TypeError, OverflowError):
                continue  # Cannot be stored as an offset-bearing watcher row.
            key = (str(event.get("source_file")), str(event.get("conversation_id")), queued)
            groups.setdefault(key, []).append(offset)
        for (source, conversation, queued), offsets in groups.items():
            offsets.sort()
            self.offsets.setdefault((source, conversation), []).append((queued, offsets))

    def blocks(self, event: dict[str, Any]) -> bool:
        key = (str(event.get("source_file")).strip(), str(event.get("conversation_id")).strip())
        publications = self.offsets.get(key)
        if not publications:
            return False
        try:
            low, high = int(event.get("new_offset")), int(event.get("old_offset"))
            detected = float(event.get("rewind_detected_at"))
        except (ValueError, TypeError, OverflowError):
            return False  # Leave malformed intents to the normal apply path.
        return any(
            queued <= detected and bisect_right(offsets, low) < bisect_right(offsets, high)
            for queued, offsets in publications
        )


def _defer_overlapping_tails(files: list[Path]) -> list[Path]:
    # A normal drain may consume only a prefix of each file. Sorting alone
    # would let a newer append overtake the rest of a recovered original.
    deferred = set()
    for path in files:
        if ".0-replay-" in path.name:
            match = re.fullmatch(r"(.+)\.0-replay-[0-9a-f]{32}\.jsonl", path.name)
            if match:
                deferred.add(path.with_name(match[1] + ".jsonl"))
    return [path for path in files if path not in deferred] if deferred else files


def _select_priority_queue_files(files: list[Path], batch_size: int, *, cap_enrichment: bool = True) -> list[Path]:
    ordered = sorted(files, key=_queue_file_priority)
    high_priority = [path for path in ordered if not _is_enrichment_queue_file(path)]
    if high_priority:
        return high_priority  # Both drains count the batch after moving held files.
    enrichment_limit = min(batch_size, _max_enrichment_files_per_cycle()) if cap_enrichment else batch_size
    return ordered[:enrichment_limit]


def _rewrite_events_file(path: Path, events: list[dict[str, Any]]) -> None:
    from .queue_io import durable_replace_queue_file

    durable_replace_queue_file(path, "".join(json.dumps(event, ensure_ascii=True) + "\n" for event in events))


def _preserve_remaining_events(path: Path, events: list[dict[str, Any]]) -> None:
    if events and all(_event_payload(event).get("kind") == "enrichment_update" for event in events):
        if not _is_enrichment_queue_file(path):
            enrichment_path = path.with_name(f"enrichment-paused-{uuid.uuid4().hex}-{path.name}")
            from .queue_io import durable_retire_queue_file

            _rewrite_events_file(enrichment_path, events)
            durable_retire_queue_file(path)
            return
    _rewrite_events_file(path, events)


def _queue_files_for_drain(queue_dir: Path, log_path: Path) -> list[Path]:
    """Recover interrupted tail rewrites under the exclusive queue lock."""
    names = os.listdir(queue_dir)
    queued = dict.fromkeys(name for name in names if name.endswith(".jsonl"))
    for name in names:
        if name.endswith(".jsonl.drain-original"):
            backup = queue_dir / name
            path = backup.with_suffix("")
            try:
                restored = _restore_original(backup, path)
            except OSError as exc:
                _log(log_path, f"drain could not recover {backup}: {exc}")
                continue
            queued[restored.name] = None
    return [queue_dir / name for name in queued]


def _restore_original(backup: Path, path: Path) -> Path:
    """The Stop hook can append without our lock. Never replace its file."""
    if backup == path:
        return path
    try:
        path.hardlink_to(backup)
    except FileExistsError:
        if not backup.samefile(path):
            # Sort before the ordinary name, retaining the source priority.
            path = path.with_suffix(f".0-replay-{uuid.uuid4().hex}.jsonl")
            path.hardlink_to(backup)
    backup.unlink()
    return path


def _republish_events(path: Path, events: list[dict[str, Any]]) -> None:
    from .queue_io import _sync_directory, _write_synced_queue_file

    # Only needed for a swap during the last unlink. Publish without replacing
    # an append, even if it arrives after the new bytes have been synced.
    backup = path.with_suffix(".jsonl.drain-original")
    _write_synced_queue_file(backup, "".join(json.dumps(event, ensure_ascii=True) + "\n" for event in events))
    _restore_original(backup, path)
    _sync_directory(path.parent)


def _finish_queue_file(
    path: Path,
    events: list[dict[str, Any]],
    remaining: list[dict[str, Any]],
    db_path: Path,
    identity: os.stat_result,
    log_path: Path,
) -> bool | None:
    """None stops the batch on a store change. False leaves this file for retry."""
    if remaining:
        backup = path.with_suffix(".jsonl.drain-original")
        try:
            backup.hardlink_to(path)
        except OSError as exc:
            _log(log_path, f"drain cannot link {path}, rewriting tail without recovery copy: {exc}")
            _preserve_remaining_events(path, remaining)
            return True if _can_retire_queue(db_path, identity, log_path) else None
        try:
            _preserve_remaining_events(path, remaining)
        except OSError:
            _restore_original(backup, path)
            raise
        if not _can_retire_queue(db_path, identity, log_path):
            _restore_original(backup, path)
            return None
        backup.unlink()
    else:
        # A rename leaves one visible, replayable entry even on process exit.
        # Keep the original priority, including across repeated interruptions.
        staged = path.with_suffix(".retiring.jsonl") if not path.name.endswith(".retiring.jsonl") else path
        if staged != path and staged.exists():
            # Another queue entry owns that name. Never overwrite it.
            staged = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.retiring.jsonl")
        try:
            path.rename(staged)
        except FileNotFoundError:
            return True if _can_retire_queue(db_path, identity, log_path) else None
        if not _can_retire_queue(db_path, identity, log_path):
            _restore_original(staged, path)
            return None
        try:
            deleted = _unlink_processed_file(staged, log_path)
        except OSError:
            _restore_original(staged, path)
            raise
        if not deleted:
            _restore_original(staged, path)
            return False
    # A concurrent restore can even land inside the final unlink. Re-publish
    # from this batch while we still have it. A later restore needs cooperation
    # from the restorer: the two filesystem operations cannot be atomic.
    if not _can_retire_queue(db_path, identity, log_path):
        _republish_events(path, events)
        return None
    return True


def _select_burn_batch(
    files: list[Path],
    max_events_per_transaction: int,
    batch_size: int,
    log_path: Path,
    git_cache: DrainGitCache,
    result: BurnDrainResult,
) -> tuple[list[tuple[Path, list[dict[str, Any]]]], int]:
    selected: list[tuple[Path, list[dict[str, Any]]]] = []
    scanned = 0
    event_count = 0
    for path in files:
        if len(selected) >= batch_size:
            break
        scanned += 1
        try:
            events, held_count = _partition_fallbacks(path, _read_events(path), log_path, git_cache)
            result.held_fallback_events += held_count
            if held_count and not events:
                continue
        except _StoreCleaningError:
            result.failed_files += 1
            continue
        except UnreadableHold:
            result.unreadable_holds += 1
            result.failed_files += 1
            continue
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"failed to read queue file {path.name}: {exc}") from exc
        if not events:
            selected.append((path, []))
            continue
        if selected and event_count + len(events) > max_events_per_transaction:
            break
        selected.append((path, events))
        event_count += len(events)
        if event_count >= max_events_per_transaction:
            break
    return selected, scanned


def _prefetch_enrichment_state(conn: apsw.Connection, events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cols = _columns(conn, "chunks")
    if not {"content_hash", "enrich_status", "enriched_at"}.issubset(cols):
        return {}
    chunk_ids = sorted(
        {
            str(event.get("chunk_id"))
            for event in events
            if _event_payload(event).get("kind") == "enrichment_update" and event.get("chunk_id")
        }
    )
    if not chunk_ids:
        return {}
    placeholders = ", ".join("?" for _ in chunk_ids)
    selected_cols = ["id", "content_hash", "enrich_status", "enriched_at"]
    if "provenance_class" in cols:
        selected_cols.append("provenance_class")
    if "enrichment_model" in cols:
        selected_cols.append("enrichment_model")
    if "enrichment_backend" in cols:
        selected_cols.append("enrichment_backend")
    if "enrichment_version" in cols:
        selected_cols.append("enrichment_version")
    if "raw_entities_json" in cols:
        selected_cols.append("raw_entities_json")
    rows = conn.execute(
        f"SELECT {', '.join(selected_cols)} FROM chunks WHERE id IN ({placeholders})",
        chunk_ids,
    )
    return {str(row[0]): dict(zip(selected_cols[1:], row[1:], strict=False)) for row in rows}


def _already_enriched(enrich_status: str | None, enriched_at: str | None) -> bool:
    return enrich_status == "success" or bool(enriched_at)


def _is_verified_redundant_enrichment(
    event: dict[str, Any],
    prefetched_state: dict[str, dict[str, Any]],
) -> bool:
    payload = _event_payload(event)
    if payload.get("kind") != "enrichment_update":
        return False
    chunk_id = payload.get("chunk_id")
    expected_hash = payload.get("content_hash")
    if not chunk_id or not expected_hash:
        return False
    state = prefetched_state.get(str(chunk_id))
    if state is None:
        return False
    if state.get("content_hash") != expected_hash or not _already_enriched(
        state.get("enrich_status"), state.get("enriched_at")
    ):
        return False

    raw_provenance_class = payload.get("provenance_class")
    provenance_class = normalize_provenance_class(raw_provenance_class)
    if raw_provenance_class is not None and provenance_class is None:
        return False
    if provenance_class and "provenance_class" in state:
        current_provenance_class = str(state.get("provenance_class") or "").strip()
        if current_provenance_class != provenance_class:
            return False

    enrichment_model = str(payload.get("enrichment_model") or "").strip()
    if enrichment_model and "enrichment_model" in state:
        current_enrichment_model = str(state.get("enrichment_model") or "").strip()
        if current_enrichment_model != enrichment_model:
            return False

    enrichment_backend = str(payload.get("enrichment_backend") or "").strip()
    if enrichment_backend and "enrichment_backend" in state:
        current_enrichment_backend = str(state.get("enrichment_backend") or "").strip()
        if current_enrichment_backend != enrichment_backend:
            return False

    enrichment_version = str(payload.get("enrichment_version") or "").strip()
    if enrichment_version and "enrichment_version" in state:
        current_enrichment_version = str(state.get("enrichment_version") or "").strip()
        if current_enrichment_version != enrichment_version:
            return False

    if payload.get("entities") is not None and "raw_entities_json" in state:
        current_entities = str(state.get("raw_entities_json") or "").strip()
        queued_entities = json.dumps(payload["entities"])
        if current_entities != queued_entities:
            return False

    return True


def burn_drain_once(
    *,
    db_path: Path | None = None,
    queue_dir: Path | None = None,
    batch_size: int = 5000,
    max_events_per_transaction: int = _DEFAULT_BURN_MAX_EVENTS_PER_TRANSACTION,
    log_path: Path | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    pause_sentinel_path: Path | None = None,
) -> BurnDrainResult:
    """Drain a large queue backlog with one writer and one commit per large batch.

    Queue files are unlinked only after the transaction commits. Verified redundant
    enrichment updates are skipped inside the same committed batch so old queue
    files can be safely removed without reapplying stale work.
    """
    db_path = db_path or _default_db_path()
    queue_dir = queue_dir or _default_queue_dir()
    log_path = log_path or _default_log_path()
    pause_sentinel_path = pause_sentinel_path or DEFAULT_PAUSE_SENTINEL_PATH
    mkdir_runtime_directory(queue_dir)
    max_events_per_transaction = max(1, max_events_per_transaction)
    pause_payload, pause_active, _pause_stale = pause_sentinel_state(pause_sentinel_path)
    pause_enrichment = pause_active and pause_applies_to_label(pause_payload, LEGACY_ENRICHMENT_HOLD_LABEL)

    result = BurnDrainResult()
    lock_fd = _acquire_queue_lock(queue_dir)
    try:
        _clean_stop_temporaries(queue_dir)
        files = _select_priority_queue_files(
            _queue_files_for_drain(queue_dir, log_path), batch_size, cap_enrichment=False
        )
        if not _store_ready(db_path, log_path):
            result.failed_files += len(files)
            return result
        if not files:
            return result
        git_cache = DrainGitCache()
        try:
            batch, scanned = _select_burn_batch(
                files, max_events_per_transaction, batch_size, log_path, git_cache, result
            )
        except RuntimeError as exc:
            _log(log_path, f"burn drain failed before transaction: {exc}")
            result.failed_files += 1
            return result
        result.scanned_files = scanned
        if not batch:
            return result

        paused_events_by_path: dict[Path, list[dict[str, Any]]] = {}
        originals = dict(batch)
        apply_batch = []
        for path, ready in batch:
            held = []
            if pause_enrichment:
                held.extend(event for event in ready if _event_payload(event).get("kind") == "enrichment_update")
                ready = [event for event in ready if _event_payload(event).get("kind") != "enrichment_update"]
            if held:
                paused_events_by_path[path] = held
            apply_batch.append((path, ready))
        batch = apply_batch

        all_events = [event for _, events in batch for event in events]
        if not all_events:
            for path, _events in batch:
                paused_events = paused_events_by_path.get(path)
                if paused_events and not _is_enrichment_queue_file(path):
                    try:
                        _preserve_remaining_events(path, paused_events)
                    except OSError as exc:
                        _log(
                            log_path, f"burn drain could not preserve held historical metadata updates in {path}: {exc}"
                        )
            return result
        queue_telemetry = _queue_telemetry([path for path, _events in batch], all_events)
        batch_includes_store = _events_include_store(all_events)
        if batch_includes_store and not _ensure_drain_db_schema_preserving_queue(
            db_path,
            log_path,
            context="burn drain failed before transaction",
        ):
            result.failed_files += len(batch)
            return result
        encoding_metrics = IngestMetrics("drain", queue_telemetry["lane"], all_events)
        precomputed_embeddings = encoding_metrics.run("encode", _precompute_event_embeddings, all_events, embed_fn)
        if not _embedding_enabled():
            encoding_metrics.fields["encode_ms"] = 0
        for schema_attempt in range(2):
            metrics = (
                encoding_metrics if schema_attempt == 0 else IngestMetrics("drain", queue_telemetry["lane"], all_events)
            )
            committed_events = []
            opened = metrics.run("open", _open_identified_store, db_path, log_path)
            if opened is None:
                result.failed_files += len(batch)
                return result
            conn, opened_store = opened
            telemetry_span = start_writer_span(
                conn,
                db_path=db_path,
                producer="drain",
                lane=queue_telemetry["lane"],
                operation=_drain_operation(all_events, "burn_apply"),
                rows_planned=len(all_events),
                queue_wait_ms=queue_telemetry["queue_wait_ms"],
                queue_source=queue_telemetry["queue_source"],
            )
            try:
                _ensure_enrichment_update_schema(conn)
                _ensure_watcher_liveness_schema(conn)
                _ensure_rewind_archive_schema(conn)
                ensure_dedupe_schema(conn)
                metrics.run("begin", conn.execute, "BEGIN IMMEDIATE")
                prefetched_state = metrics.run("apply", _prefetch_enrichment_state, conn, all_events)
                fallback_markers_by_path: dict[Path, list[FallbackReplayMarker]] = {}
                rejected_by_path: dict[Path, list[dict[str, Any]]] = {}
                attempt_applied_events = 0
                attempt_skipped_verified_stale = 0
                for path, events in batch:
                    path_fallback_markers: list[FallbackReplayMarker] = []
                    for event in events:
                        if _is_verified_redundant_enrichment(event, prefetched_state):
                            payload = _event_payload(event)
                            metrics.run(
                                "apply",
                                enqueue_provenance_resolution_for_entities,
                                conn,
                                payload.get("entities"),
                                chunk_id=payload.get("chunk_id"),
                                commit=False,
                            )
                            attempt_skipped_verified_stale += 1
                            continue
                        apply = (
                            _apply_watcher_batch_event
                            if _event_payload(event).get("kind") == "watcher_chunk"
                            else _apply_event
                        )
                        applied = metrics.run("apply", apply, conn, event)
                        if applied is None:
                            rejected_by_path.setdefault(path, []).append(event)
                            continue
                        attempt_applied_events += 1
                        if applied.chunk_id:
                            committed_events.append(event)
                            content = str(_event_payload(event).get("content") or "").strip()
                            embedding_bytes = precomputed_embeddings.get(content)
                            if embedding_bytes:
                                metrics.run(
                                    "apply",
                                    _insert_precomputed_embedding,
                                    conn,
                                    applied.chunk_id,
                                    embedding_bytes,
                                    content=content,
                                )
                        path_fallback_markers.extend(applied.fallback_markers)
                    if path_fallback_markers:
                        fallback_markers_by_path[path] = path_fallback_markers
                metrics.run("commit", conn.execute, "COMMIT")
                metrics.committed(committed_events)
                telemetry_span.finish("commit", rows_touched=attempt_applied_events)
                result.applied_events += attempt_applied_events
                result.skipped_verified_stale += attempt_skipped_verified_stale
                result.checkpoints += metrics.run("checkpoint", _post_commit_checkpoint, conn, db_path, log_path)
                break
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                telemetry_span.finish("rollback", error=f"{type(exc).__name__}: {exc}")
                if batch_includes_store and _is_missing_chunks_error(exc) and schema_attempt == 0:
                    conn.close()
                    conn = None
                    if not _ensure_drain_db_schema_preserving_queue(
                        db_path,
                        log_path,
                        context="burn drain failed before transaction",
                        force=True,
                    ):
                        result.failed_files += len(batch)
                        return result
                    continue
                result.failed_files += len(batch)
                _log(log_path, f"burn drain failed; batch preserved: {exc}")
                return result
            finally:
                metrics.finish("commit" if metrics.fields.get("committed_at") is not None else "error")
                if conn is not None:
                    conn.close()

        fallback_markers_to_apply: list[FallbackReplayMarker] = []
        for index, (path, events) in enumerate(batch):
            if not _can_retire_queue(db_path, opened_store, log_path):
                result.failed_files += len(batch) - index
                return result
            rejected = rejected_by_path.get(path, [])
            if rejected:
                result.failed_files += 1
                if len(rejected) == len(events):
                    continue  # nothing from this file committed; keep its original bytes
            held_events = paused_events_by_path.get(path, []) + rejected
            try:
                cleaned = _finish_queue_file(path, originals[path], held_events, db_path, opened_store, log_path)
            except OSError as exc:
                _log(log_path, f"burn drain committed but could not clean up {path}: {exc}")
                continue
            if cleaned is None:
                result.failed_files += len(batch) - index - int(bool(rejected))
                return result
            if cleaned:
                if not held_events:
                    result.files_deleted += 1
                fallback_markers_to_apply.extend(fallback_markers_by_path.get(path, []))
        if fallback_markers_to_apply and not _can_retire_queue(db_path, opened_store, log_path):
            result.failed_files += 1
            return result
        _mark_fallback_replays_best_effort(fallback_markers_to_apply, log_path, git_cache=git_cache)
        if result.applied_events or result.skipped_verified_stale:
            _log(
                log_path,
                "burn drained="
                f"{result.applied_events} skipped_verified_stale={result.skipped_verified_stale} "
                f"files_deleted={result.files_deleted}",
            )
        return result
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def drain_once(
    *,
    db_path: Path | None = None,
    queue_dir: Path | None = None,
    batch_size: int = 250,
    log_path: Path | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    pause_sentinel_path: Path | None = None,
    blocked_reporter: Callable[[dict[str, Any]], None] | None = None,
    progress_reporter: Callable[[int], None] | None = None,
    empty_reporter: Callable[[], None] | None = None,
    startup_reporter: Callable[[list[Path]], None] | None = None,
    tail_reporter: Callable[[os.stat_result], None] | None = None,
    hold_reporter: Callable[[int], None] | None = None,
) -> int:
    db_path = db_path or _default_db_path()
    queue_dir = queue_dir or _default_queue_dir()
    log_path = log_path or _default_log_path()
    pause_sentinel_path = pause_sentinel_path or DEFAULT_PAUSE_SENTINEL_PATH
    mkdir_runtime_directory(queue_dir)
    pause_payload, pause_active, _pause_stale = pause_sentinel_state(pause_sentinel_path)
    pause_enrichment = pause_active and pause_applies_to_label(pause_payload, LEGACY_ENRICHMENT_HOLD_LABEL)

    lock_fd = _acquire_queue_lock(queue_dir)
    try:
        _clean_stop_temporaries(queue_dir)
        # glob can suppress a directory read error. Only a successful listing before
        # priority/batch filtering can prove that the queue was empty.
        queued = _queue_files_for_drain(queue_dir, log_path)
        if startup_reporter is not None:
            startup_reporter(queued)
        files = _select_priority_queue_files(_defer_overlapping_tails(queued), batch_size)
        if not _store_ready(db_path, log_path):
            return 0
        if not files:
            if not queued and empty_reporter is not None:
                empty_reporter()
            _record_drain_unblocked(db_path, log_path, blocked_reporter)
            return 0
        _log(log_path, f"queue_depth={len(files)}")

        drained = 0
        collisions_dropped = 0
        progress_error_logged = False
        # Each file commits separately. Share Git observations only for this drain pass.
        git_cache = DrainGitCache()
        # Only a fully successful pass can request a faster return. Each file
        # starts ineligible so a break, early continue or exception fails closed.
        clean_pass = not pause_active
        tail_store = None
        remaining_files = batch_size
        # watcher-<ms> sorts before watcher-rewind-<ms>. Rebuild from durable
        # tails each cycle, without opening any files outside the batch.
        pending = _PendingWatcherChunks() if any(p.name.startswith("watcher-rewind-") for p in files) else None
        for path in files:
            if remaining_files <= 0:
                break
            remaining_files -= 1
            previous_clean = clean_pass
            clean_pass = False
            try:
                events, clean_input = _read_events_checked(path)
            except (UnicodeDecodeError, OSError) as exc:
                _quarantine_file(path, log_path, exc)
                continue
            if not events:
                _unlink_processed_file(path, log_path)
                continue
            try:
                events, held = _partition_fallbacks(path, events, log_path, git_cache)
            except (UnreadableHold, _StoreCleaningError):
                if pending:
                    pending.remember(events)
                remaining_files += 1
                continue
            except (OSError, ValueError) as exc:
                if pending:
                    pending.remember(events)
                _log(log_path, f"could not move held lines from {path.name}: {exc}")
                continue
            if held and hold_reporter:
                hold_reporter(held)
            if not events:
                remaining_files += 1
                continue
            remaining_events = []
            watcher_batch = len(events) > 1 and all(
                _event_payload(event).get("kind") == "watcher_chunk" for event in events
            )
            apply_event = _apply_watcher_batch_event if watcher_batch else _apply_event
            events_to_apply: list[dict[str, Any]] = []
            waiting: list[dict[str, Any]] = []
            limit = _max_events_per_transaction()
            for event in events:
                if pause_enrichment and _event_payload(event).get("kind") == "enrichment_update":
                    remaining_events.append(event)
                elif len(events_to_apply) >= limit:
                    remaining_events.append(event)
                elif pending and event.get("kind") == "rewind_archive" and pending.blocks(event):
                    waiting.append(event)
                else:
                    events_to_apply.append(event)
            # Give ready intents first choice. Rotate applied waits behind
            # untouched ones so a persistent failure cannot monopolize the cap.
            retained = waiting[: limit - len(events_to_apply)]
            remaining_events.extend(waiting[len(retained) :])
            retiring_count = len(events_to_apply)
            events_to_apply.extend(retained)
            # Reapply the original bounds on every retry. Already archived
            # rows and publications after detection are excluded by the UPDATE.
            remaining_events.extend({**event, "_rewind_wait_logged": True} for event in retained)
            if not events_to_apply:
                if not _is_enrichment_queue_file(path) and all(
                    event.get("kind") == "enrichment_update" for event in remaining_events
                ):
                    try:
                        _preserve_remaining_events(path, remaining_events)
                    except OSError as exc:
                        _log(log_path, f"drain could not preserve held historical metadata updates in {path}: {exc}")
                continue
            queue_telemetry = _queue_telemetry([path], events_to_apply)
            events_include_store = _events_include_store(events_to_apply)
            if events_include_store and not _ensure_drain_db_schema_preserving_queue(
                db_path,
                log_path,
                context=f"drain failed for {path.name}",
            ):
                break

            if tail_reporter and watcher_batch and remaining_events and tail_store is None:
                try:
                    tail_store = db_path.stat()
                except OSError:
                    previous_clean = False
            stop_draining = False
            unretired = events
            encoding_metrics = IngestMetrics("drain", queue_telemetry["lane"], events_to_apply)
            precomputed_embeddings = encoding_metrics.run(
                "encode", _precompute_event_embeddings, events_to_apply, embed_fn
            )
            if not _embedding_enabled():
                encoding_metrics.fields["encode_ms"] = 0
            for attempt in range(5):
                conn: apsw.Connection | None = None
                telemetry_span = None
                attempt_drained = 0
                collision_ids: list[str] = []
                store_chunk_ids: list[str] = []
                fallback_markers: list[FallbackReplayMarker] = []
                failed_events: list[dict[str, Any]] = []
                metrics = (
                    encoding_metrics
                    if attempt == 0
                    else IngestMetrics("drain", queue_telemetry["lane"], events_to_apply)
                )
                committed_events = []
                try:
                    opened = metrics.run("open", _open_identified_store, db_path, log_path)
                    if opened is None:
                        stop_draining = True
                        break
                    conn, opened_store = opened
                    telemetry_span = start_writer_span(
                        conn,
                        db_path=db_path,
                        producer="drain",
                        lane=queue_telemetry["lane"],
                        operation=_drain_operation(events_to_apply, "apply_file"),
                        rows_planned=len(events_to_apply),
                        queue_wait_ms=queue_telemetry["queue_wait_ms"],
                        queue_source=queue_telemetry["queue_source"],
                    )
                    _ensure_enrichment_update_schema(conn)
                    _ensure_watcher_liveness_schema(conn)
                    _ensure_rewind_archive_schema(conn)
                    ensure_dedupe_schema(conn)
                    version, probes = metrics.run("duplicate_probe", _probe_duplicates, conn, events_to_apply)
                    metrics.run("begin", conn.execute, "BEGIN IMMEDIATE")
                    # Same connection, fresh snapshot, no writer can commit past here.
                    if probes and conn.pragma("data_version") != version:
                        probes.clear()
                    for index, event in enumerate(events_to_apply):
                        probe = probes[index] if probes else None
                        result = (
                            metrics.run("apply", apply_event, conn, event, probe)
                            if probe
                            else metrics.run("apply", apply_event, conn, event)
                        )
                        if result is None:
                            failed_events.append(event)
                            continue
                        _invalidate_probes(conn, probes, index + 1, event, result)
                        if result.chunk_id:
                            committed_events.append(event)
                            store_chunk_ids.append(result.chunk_id)
                            content = str(_event_payload(event).get("content") or "").strip()
                            embedding_bytes = precomputed_embeddings.get(content)
                            if embedding_bytes:
                                metrics.run(
                                    "apply",
                                    _insert_precomputed_embedding,
                                    conn,
                                    result.chunk_id,
                                    embedding_bytes,
                                    content=content,
                                )
                        fallback_markers.extend(result.fallback_markers)
                        if result.collision_chunk_id:
                            collision_ids.append(result.collision_chunk_id)
                        if index < retiring_count:
                            attempt_drained += 1
                    metrics.run("commit", conn.execute, "COMMIT")
                    drained += attempt_drained
                    metrics.committed(committed_events)
                    telemetry_span.finish("commit", rows_touched=attempt_drained)
                    _record_drain_unblocked(db_path, log_path, blocked_reporter)
                    if attempt_drained and progress_reporter is not None:
                        try:
                            progress_reporter(drained)
                        except Exception:
                            if not progress_error_logged:
                                progress_error_logged = True
                                logger.error("Drain progress reporter failed")
                    # Best-effort WAL checkpoint. Keep the live writer path PASSIVE:
                    # TRUNCATE can block behind long-lived readers on the live multi-GB
                    # WAL, which stalls queue drain before it can publish health.
                    # journal_size_limit and the scheduled wal-checkpoint job reclaim
                    # disk later. The except keeps a busy checkpoint non-fatal.
                    metrics.run("checkpoint", _post_commit_checkpoint, conn, db_path, log_path)
                    if not _can_retire_queue(db_path, opened_store, log_path):
                        stop_draining = True
                        break
                    collisions_dropped += len(collision_ids)
                    for chunk_id in collision_ids:
                        _log(log_path, f"WARN: queued chunk_id {chunk_id} collided with existing row, dropped")
                    queue_cleanup_succeeded = True
                    if failed_events and not (attempt_drained or remaining_events):
                        # All events still need retry and none are waiting behind them.
                        queue_cleanup_succeeded = False
                    elif retained and not failed_events and remaining_events == events:
                        # The same waits are already durable in this order.
                        pass
                    else:
                        try:
                            cleaned = _finish_queue_file(
                                path, events, remaining_events + failed_events, db_path, opened_store, log_path
                            )
                        except OSError as exc:
                            cleaned = False
                            _log(log_path, f"drain committed but could not preserve remaining events in {path}: {exc}")
                        if cleaned is None:
                            stop_draining = True
                            break
                        queue_cleanup_succeeded = cleaned
                    if queue_cleanup_succeeded:
                        for event in retained:
                            if not event.get("_rewind_wait_logged"):
                                _log(log_path, "rewind waiting for an earlier watcher chunk")
                        # A recovered original may still have a deferred copy
                        # of its tail under the ordinary filename.
                        if pending and ".0-replay-" not in path.name:
                            unretired = remaining_events + failed_events
                        if fallback_markers and not _can_retire_queue(db_path, opened_store, log_path):
                            stop_draining = True
                            break
                        _mark_fallback_replays_best_effort(fallback_markers, log_path, git_cache=git_cache)
                    yield_seconds = _post_commit_yield_seconds()
                    if yield_seconds > 0:
                        _sleep(yield_seconds)
                    clean_pass = (
                        previous_clean
                        and not waiting
                        and clean_input
                        and not held
                        and not attempt
                        and queue_cleanup_succeeded
                        and not collision_ids
                        and len(committed_events) == len(events_to_apply)
                    )
                    if _is_enrichment_queue_file(path) and _has_high_priority_queue_files(queue_dir):
                        stop_draining = True
                    break
                except Exception as exc:
                    if conn is not None:
                        try:
                            conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    if telemetry_span is not None:
                        telemetry_span.finish("rollback", error=f"{type(exc).__name__}: {exc}")
                    if _is_busy_error(exc):
                        _record_drain_blocked(db_path, log_path, exc, blocked_reporter)
                        stop_draining = True
                        break
                    if events_include_store and _is_missing_chunks_error(exc) and attempt < 4:
                        if conn is not None:
                            conn.close()
                            conn = None
                        if not _ensure_drain_db_schema_preserving_queue(
                            db_path,
                            log_path,
                            context=f"drain failed for {path.name}",
                            force=True,
                        ):
                            stop_draining = True
                            break
                        continue
                    _log(log_path, f"drain failed for {path.name}: {exc}")
                    break
                finally:
                    metrics.finish("commit" if metrics.fields.get("committed_at") is not None else "error")
                    if conn is not None:
                        conn.close()
            if stop_draining:
                break
            if pending:
                pending.remember(unretired)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    if drained:
        _log(log_path, f"drained={drained} collisions_dropped={collisions_dropped}")
    if clean_pass and tail_store is not None and tail_reporter:
        tail_reporter(tail_store)
    return drained


def _write_drain_health(
    path: Path,
    *,
    drain_cycles: int,
    drained_total: int,
    last_progress_at: datetime,
    state: dict[str, Any] | None = None,
) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "drain_cycles": drain_cycles,
        "drained_total": drained_total,
        "last_progress_at": last_progress_at.isoformat(),
        "state": "ok",
        "reason": "",
    }
    if state:
        payload.update(state)
    mkdir_runtime_directory(path.parent)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def _last_progress_at(path: Path, now: datetime) -> datetime:
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("last_progress_at")
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is not None and parsed <= now:
            return parsed.astimezone(timezone.utc)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return now


def _queue_progress_state(
    queue_dir: Path, now: datetime, last_progress_at: datetime
) -> tuple[dict[str, Any] | None, int | None]:
    """A fresh daemon heartbeat is not evidence that old queued files are draining."""
    try:
        oldest_age = 0.0
        count = 0
        for path in queue_dir.glob("*.jsonl"):
            try:
                age = max(0.0, now.timestamp() - path.stat().st_mtime)
            except FileNotFoundError:
                continue
            count += 1
            oldest_age = max(oldest_age, age)
    except OSError as exc:
        return {"state": "drain_progress_unknown", "reason": f"queue scan failed: {type(exc).__name__}: {exc}"}, None
    progress_age = max(0.0, (now - last_progress_at).total_seconds())
    if count and oldest_age >= _DRAIN_PROGRESS_STALE_SECONDS and progress_age >= _DRAIN_PROGRESS_STALE_SECONDS:
        pause_payload, pause_active, _ = pause_sentinel_state(DEFAULT_PAUSE_SENTINEL_PATH, now)
        if (
            pause_active
            and pause_applies_to_label(pause_payload, LEGACY_ENRICHMENT_HOLD_LABEL)
            and queue_contains_only_enrichment(queue_dir, count)
        ):
            return {
                "state": "drain_legacy_queue_held",
                "reason": f"queue_count={count} contains only historical metadata updates held by the maintenance sentinel",
            }, count
        return {
            "state": "drain_progress_stalled",
            "reason": (
                f"queue_count={count} oldest_age_seconds={oldest_age:.0f} "
                f"last_progress_age_seconds={progress_age:.0f}; no files processed"
            ),
        }, count
    return None, count


def _fallback_replay_on_start_enabled() -> bool:
    """Default ON. The whole defect was a replay half that never ran by itself."""
    raw = os.environ.get(FALLBACK_REPLAY_ON_START_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _fallback_replay_on_start_limit() -> int:
    raw = os.environ.get(FALLBACK_REPLAY_ON_START_LIMIT_ENV)
    if raw is None:
        return DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r", FALLBACK_REPLAY_ON_START_LIMIT_ENV, raw)
        return DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT
    if value <= 0:
        logger.warning("Ignoring non-positive %s=%r", FALLBACK_REPLAY_ON_START_LIMIT_ENV, raw)
        return DEFAULT_FALLBACK_REPLAY_ON_START_LIMIT
    return value


def replay_fallbacks_on_start(*, log_path: Path | None = None) -> dict[str, Any] | None:
    """Sweep the brain_store fallback queue onto the durable queue, once, at startup.

    Returns the receipt, or None when the sweep is switched off. Enqueue-only: the
    drain loop that commits these and marks the files stored.
    """
    if not _fallback_replay_on_start_enabled():
        return None

    from . import fallback_replay as fallback_replay_module
    from .queue_io import enqueue_store

    log_path = log_path or _default_log_path()
    limit = _fallback_replay_on_start_limit()
    summary = fallback_replay_module.enqueue_pending_fallbacks(
        gits_root=Path(os.environ.get("BRAINLAYER_FALLBACK_GITS_ROOT") or Path.home() / "Gits"),
        scope_map=fallback_replay_module.load_scope_map(),
        enqueue_func=enqueue_store,
        replayed_by="brainlayer-drain-start",
        limit=limit,
    )
    try:
        _log(log_path, f"fallback replay on start: {json.dumps(summary, sort_keys=True)}")
    except OSError:
        logger.debug("Failed to log fallback replay receipt", exc_info=True)
    return summary


def run_daemon(
    interval: float,
    batch_size: int,
    *,
    health_path: Path | None = None,
    drain_once_fn: Callable[..., int] = drain_once,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_cycles: int | None = None,
    replay_fallbacks_fn: Callable[[], Any] | None = None,
) -> None:
    health_path = health_path or Path(os.environ.get("BRAINLAYER_DRAIN_HEALTH_PATH", str(_default_drain_health_path())))
    last_progress_at = _last_progress_at(health_path, datetime.now(timezone.utc))
    drain_cycles = 0
    drained_total = 0
    drain_started_at = datetime.now(timezone.utc).isoformat()
    startup_notes: set[Path] | None = None
    sweep_state = "pending" if replay_fallbacks_fn or _fallback_replay_on_start_enabled() else "disabled"

    def observe_startup_queue(queued: list[Path]) -> None:
        # Follow only the original notes across batches. Later arrivals and
        # paused enrichment must not postpone recovery indefinitely.
        nonlocal startup_notes
        if startup_notes is None:
            startup_notes = {path for path in queued if not _is_enrichment_queue_file(path)}
        else:
            startup_notes.intersection_update(queued)

    def sweep() -> None:
        nonlocal sweep_state
        try:
            (replay_fallbacks_fn or replay_fallbacks_on_start)()
            sweep_state = "finished"
        except Exception:
            sweep_state = "failed"
            logger.warning("Fallback replay sweep failed at drain start; continuing to drain", exc_info=True)

    cycle_state: dict[str, Any] = {"state": "ok", "reason": ""}
    last_cycle_error_log_monotonic: float | None = None
    suppressed_cycle_errors = 0
    last_queue_scan_monotonic: float | None = None
    queue_progress_state: dict[str, Any] | None = None

    last_commit_report: float | None = None
    next_idle_snapshot: float | None = None

    burst_cycles = 0
    burst_started = 0.0

    def report_tail(identity: os.stat_result) -> None:
        nonlocal tail_store
        tail_store = identity

    def report_empty() -> None:
        nonlocal empty
        empty = True

    def report_progress(processed: int) -> None:
        nonlocal last_progress_at, last_commit_report
        last_progress_at = datetime.now(timezone.utc)
        now = time.monotonic()
        if last_commit_report is not None and now - last_commit_report < 5:
            return
        try:
            _write_drain_health(
                health_path,
                drain_cycles=drain_cycles,
                drained_total=drained_total + processed,
                state={"fallback_replay": sweep_state, "drain_started_at": drain_started_at},
                last_progress_at=last_progress_at,
            )
            last_commit_report = now
        except OSError:
            logger.debug("Failed to write drain commit progress", exc_info=True)

    def report_state(state: dict[str, Any]) -> None:
        nonlocal cycle_state, next_idle_snapshot
        next_idle_snapshot = None
        cycle_state = state
        _write_drain_health(
            health_path,
            drain_cycles=drain_cycles,
            drained_total=drained_total,
            last_progress_at=last_progress_at,
            state={**cycle_state, "fallback_replay": sweep_state, "drain_started_at": drain_started_at},
        )

    while True:
        if max_cycles is not None and drain_cycles >= max_cycles:
            return
        if not drain_cycles:
            tighten_private_roots()
        if not burst_cycles:
            burst_started = time.monotonic()
        burst_cycles += 1
        tail_store = None
        empty = False
        previous_progress = last_progress_at
        try:
            cycle_state = {"state": "ok", "reason": ""}
            if drain_once_fn is drain_once:
                drained = drain_once_fn(
                    batch_size=batch_size,
                    blocked_reporter=report_state,
                    progress_reporter=report_progress,
                    empty_reporter=report_empty,
                    tail_reporter=report_tail,
                    startup_reporter=observe_startup_queue if sweep_state == "pending" else None,
                )
            else:
                drained = drain_once_fn(batch_size=batch_size)
                if not drained:
                    observe_startup_queue([])
        except Exception as exc:
            drained = 0
            cycle_state = {"state": "drain_error", "reason": f"{type(exc).__name__}: {exc}"}
            now_monotonic = time.monotonic()
            if (
                last_cycle_error_log_monotonic is None
                or now_monotonic - last_cycle_error_log_monotonic >= _busy_log_interval_seconds()
            ):
                logger.exception(
                    "drain cycle failed; continuing after %.2fs backoff (suppressed_failures=%d)",
                    interval,
                    suppressed_cycle_errors,
                )
                last_cycle_error_log_monotonic = now_monotonic
                suppressed_cycle_errors = 0
            else:
                suppressed_cycle_errors += 1
        drained_total += int(drained or 0)
        now = datetime.now(timezone.utc)
        if drained:
            last_progress_at = now
            queue_progress_state = None
            last_queue_scan_monotonic = None
        elif (now - last_progress_at).total_seconds() >= _DRAIN_PROGRESS_STALE_SECONDS:
            monotonic_now = time.monotonic()
            if (
                last_queue_scan_monotonic is None
                or monotonic_now - last_queue_scan_monotonic >= _DRAIN_PROGRESS_SCAN_INTERVAL_SECONDS
            ):
                queue_progress_state, queue_count = _queue_progress_state(_default_queue_dir(), now, last_progress_at)
                last_queue_scan_monotonic = monotonic_now
                if queue_count != 0:
                    empty = False
                else:
                    last_progress_at = now
                    last_queue_scan_monotonic = None
            if cycle_state["state"] == "ok" and queue_progress_state is not None:
                cycle_state = queue_progress_state
        if (
            sweep_state == "pending"
            and cycle_state["state"] not in {"drain_blocked", "drain_error"}
            # A stuck initial file plus steady arrivals can keep every pass
            # productive forever. Give the initial backlog at most 32 passes.
            and (startup_notes == set() or not drained or drain_cycles + 1 >= 32)
        ):
            sweep_state = "running"
            try:
                threading.Thread(target=sweep, name="fallback-replay", daemon=True).start()
            except RuntimeError:
                sweep_state = "failed"
                logger.warning("Could not start fallback replay", exc_info=True)
        drain_cycles += 1
        # Arm the quiet interval only after publishing a healthy empty cycle.
        # Work, failures and the first empty cycle after either always publish.
        idle = empty and not drained and cycle_state["state"] == "ok"
        if (
            not idle
            or last_progress_at != previous_progress
            or next_idle_snapshot is None
            or time.monotonic() >= next_idle_snapshot
        ):
            try:
                _write_drain_health(
                    health_path,
                    drain_cycles=drain_cycles,
                    drained_total=drained_total,
                    last_progress_at=last_progress_at,
                    state={**cycle_state, "fallback_replay": sweep_state, "drain_started_at": drain_started_at},
                )
                next_idle_snapshot = time.monotonic() + 5.0 if idle else None
            except OSError:
                next_idle_snapshot = None
                logger.debug("Failed to write drain health snapshot", exc_info=True)
        if (
            tail_store is not None
            and cycle_state["state"] == "ok"
            and burst_cycles < _BURST_MAX_CYCLES
            and time.monotonic() - burst_started < _BURST_MAX_SECONDS
        ):
            try:
                _, paused, _ = pause_sentinel_state(DEFAULT_PAUSE_SENTINEL_PATH, strict=True)
                if not paused and os.path.samestat(tail_store, _default_db_path().stat()):
                    continue
            except (OSError, ValueError):
                logger.debug("Cannot confirm drain burst conditions", exc_info=True)
        burst_cycles = 0
        sleep_fn(interval)


def main() -> int:
    from brainlayer.parent_death import install_parent_death_watcher

    install_parent_death_watcher()

    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--burn", action="store_true")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--max-events-per-transaction", type=int, default=_DEFAULT_BURN_MAX_EVENTS_PER_TRANSACTION)
    args = parser.parse_args()
    if args.burn:
        print(
            json.dumps(
                asdict(
                    burn_drain_once(
                        batch_size=args.batch_size,
                        max_events_per_transaction=args.max_events_per_transaction,
                    )
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.once:
        print(drain_once(batch_size=args.batch_size))
        return 0
    _configure_daemon_logging()
    try:
        from brainlayer.deploy_drift import record_launch_from_environment

        record_launch_from_environment()
    except Exception:
        logger.debug("Failed to record drain launch provenance", exc_info=True)
    run_daemon(args.interval, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
