"""Axiom telemetry for BrainLayer components.

Emits structured events to Axiom for observability. Gracefully degrades
when AXIOM_TOKEN is not set or Axiom is unreachable — never blocks the
main pipeline.

Usage:
    from brainlayer.telemetry import emit, emit_many

    emit("brainlayer-watcher", {"_type": "flush", "chunks_indexed": 5})
"""

import hashlib
import logging
import math
import os
import re
import sys
import threading
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

_DATASET_WATCHER = "brainlayer-watcher"
_DATASET_ENRICHMENT = "brainlayer-enrichment"

# Lazy-init client — avoids import-time side effects
_client = None
_client_lock = threading.Lock()
_client_failed = False


def _get_client():
    """Lazy-init the Axiom client. Returns None if unavailable."""
    global _client, _client_failed
    if _client_failed:
        return None
    if _client is not None:
        return _client

    with _client_lock:
        if _client is not None:
            return _client
        if _client_failed:
            return None

        token = os.environ.get("AXIOM_TOKEN")
        if not token:
            logger.debug("AXIOM_TOKEN not set — telemetry disabled")
            _client_failed = True
            return None

        try:
            import axiom_py

            _client = axiom_py.Client(token=token)
            return _client
        except Exception as e:
            logger.warning("Failed to init Axiom client: %s", e)
            _client_failed = True
            return None


# Only these fields and value types may cross the client boundary.
_DATASETS = {
    _DATASET_WATCHER,
    _DATASET_ENRICHMENT,
    "brainlayer-alarms",
    "brainlayer-maintenance",
    "brainlayer-search-degrade",
}
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})"
)
_VERSION = re.compile(r"v?[0-9]+(?:[.][0-9]+){1,3}")
_PHASES = {
    "starting",
    "discover",
    "open_store",
    "close_store",
    "parse",
    "embed_and_upsert",
    "model_load",
    "encode",
    "writer_admission",
    "write",
    "checkpoint",
    "publish_backlog",
}
_LABELS = {
    "com.brainlayer.watch",
    "com.brainlayer.drain",
    "com.brainlayer.health-check",
    "com.brainlayer.index",
    "com.brainlayer.observability",
    "com.brainlayer.hotlane-brainbar",
    "com.brainlayer.brainbar-daemon",
    "com.mcplayer.brainlayer-proxy",
}
_ERRORS = {
    "ArchiveCheckpointHeldError",
    "OversizedJSONLRecordError",
    "T3PayloadError",
    "T3SchemaError",
    "BusyError",
    "SQLError",
    "OperationalError",
    "DatabaseError",
    "IntegrityError",
    "JSONDecodeError",
    "OSError",
    "PermissionError",
    "FileNotFoundError",
    "TimeoutError",
    "MemoryError",
    "RuntimeError",
    "ValueError",
    "TypeError",
    "KeyError",
    "AttributeError",
    "UnicodeDecodeError",
    "EOFError",
}
_ALARMS = {
    "BACKUP_OVERDUE",
    "BACKUP_DEFERRAL_ESCALATED",
    "INDEX_RUNTIME_EXCEEDED",
    "deploy_drift",
    "agy_attribution_unreadable",
    "drain_liveness_stalled",
    "drain_progress_unknown",
    "drain_progress_stalled",
    "t3_session_identity_invalid",
    "t3_runtime_selection_invalid",
    "t3_runtime_linkage_pending",
    "t3_runtime_linkage_invalid",
    "t3_runtime_unavailable",
    "t3_runtime_schema_drift",
    "t3_source_unavailable",
    "t3_payload_invalid",
    "t3_schema_drift",
    "t3_reader_failed",
    "t3_ownership_failure",
    "t3_bookmark_failed",
    "watcher_zero_writes_while_active",
    "watcher_file_ingestion_failed",
    "write_zero",
}
_ISSUES = {
    "agent_census_incomplete",
    "backup_deferral_alarm_sweep_failed",
    "backup_overdue_alarm_check_failed",
    "badge_state_invalidation_failed",
    "badge_state_write_failed",
    "brain_search_canary_embed_failed",
    "brain_search_canary_failed",
    "brain_search_canary_helper_failed",
    "drain_liveness_stalled",
    "drain_no_progress",
    "drain_progress_stalled",
    "drain_progress_unknown",
    "drain_unloaded",
    "health_check_unloaded",
    "held_queue",
    "held_queue_overdue",
    "hotlane_backlog_disabled",
    "hotlane_dead",
    "hotlane_unloaded",
    "job_alert",
    "job_failure",
    "job_scan_failed",
    "job_state_unknown",
    "jsonl_backup_attempt_absent_multiple_nights",
    "jsonl_backup_attempt_failed",
    "jsonl_backup_attempt_invalid",
    "jsonl_backup_attempt_missing",
    "jsonl_backup_attempt_stale",
    "lock_holder_wedge",
    "maintenance_job_removed",
    "missing_embeddings_backlog",
    "missing_embeddings_climbing",
    "missing_embeddings_count_failed",
    "missing_embeddings_not_draining",
    "missing_embeddings_scan_incomplete",
    "observability_unloaded",
    "pause_sentinel_stale",
    "pending_stores_count_failed",
    "process_snapshot_failed",
    "queue_backed_up",
    "retired_service_config",
    "session_coverage_gap",
    "slow_check",
    "supervisor_control_unavailable",
    "t3_ingest_unhealthy",
    "unindexed_agent_running",
    "verdict_failed",
    "watch_unloaded",
    "watchdog_hold_recovery_failed",
    "watcher_stalled",
}
_COMPONENTS = {"watcher", "drain", "index", "brainbar", "maintenance", "health_check", "backup", "search", "t3"}
_CODES = {
    "_type": {
        "startup",
        "heartbeat",
        "flush",
        "error",
        "start",
        "complete",
        "alarm",
        "rewind_detected",
        "watcher_live_locked",
        "health_issue_detected",
        "heal_backoff",
        "heal_escalation",
        "heal",
        "lock_holder_wedge",
        "kg_degraded",
    },
    "code": _ALARMS,
    "issue_code": _ISSUES,
    "severity": {"fatal", "critical", "error", "warning", "info"},
    "component": _COMPONENTS,
    "error_type": _ERRORS | {"poll_cycle", "classify"},
    "error_class": _ERRORS,
    "mode": {"light", "full", "burn"},
    "status": {"completed", "deferred", "aborted"},
    "backup_status": {"local_verified", "unavailable", "gates_failed"},
    "label": _LABELS,
    "action": {
        "kickstart",
        "kickstart_failed",
        "recycle_helper",
        "recycle_helper_failed",
        "recycle_helper_skipped",
        "bootstrap",
        "bootstrap_failed",
        "disabled",
        "loaded",
        "launchctl-unavailable",
        "retired",
    },
    "reason": _ERRORS
    | {
        "embedding_or_model",
        "sqlite_vec_knn",
        "facts_unavailable",
        "facts_and_links_unavailable",
        "store_missing",
        "store_inaccessible",
        "store_not_file",
        "backup_in_progress",
    },
    "process_state": {"U", "U+", "D", "D+"},
}
_CONTEXT_CODES = {
    "component": _COMPONENTS,
    "error_type": _ERRORS,
    "error_class": _ERRORS,
    "phase": _PHASES,
    "emission_reason": {"changed", "hourly_reminder", "lock_or_persist_failed"},
    "drain_label": _LABELS,
    "label": _LABELS,
    "job": {"backup-daily", "backup-snapshot"},
    "drift_status": {"older", "diverged", "release_identity_missing", "version_mismatch"},
}
_COUNTS = {
    "sessions_watched",
    "watcher_pid",
    "chunks_indexed",
    "chunks_skipped",
    "sessions_tracked",
    "chunks_indexed_total",
    "limit",
    "pid",
    "attempted",
    "enriched",
    "skipped",
    "failed",
    "error_count",
    "old_offset",
    "new_offset",
    "repeated_error_count",
    "exit_code",
    "consecutive_failures",
    "memory_pressure_level",
    "db_before_bytes",
    "db_after_bytes",
    "queue_before_files",
    "queue_after_files",
    "data_dir_before_bytes",
    "data_dir_after_bytes",
    "vacuum_before_bytes",
    "vacuum_after_bytes",
    "count",
    "active_entries",
    "queue_count",
    "backlog_count",
    "drain_cycles",
    "drained_total",
    "deferrals",
    "committed_chunks",
    "files_completed",
    "files_tracked",
    "max_offset_lag_bytes",
    "confirmed_offset",
    "read_offset",
    "file_size_bytes",
}
_MEASUREMENTS = {
    "latency_ms",
    "duration_ms",
    "uptime_seconds",
    "search_latency_ms",
    "freelist_ratio",
    "heartbeat_age_seconds",
    "stale_seconds",
    "elapsed_s",
    "max_runtime_s",
    "last_progress_age_s",
    "active_jsonl_entries_per_minute",
    "normalized_jsonl_entries_per_minute",
    "db_realtime_inserts_per_minute",
    "durable_writes_per_minute",
    "failed_flush_inputs_per_minute",
    "watcher_chunks_output_per_minute",
}


def _approved_fields(source: dict[str, Any], *, context: bool = False) -> tuple[dict[str, Any], int]:
    """Copy approved scalars and one level of alarm context, counting omissions at both levels."""
    result: dict[str, Any] = {}
    dropped = 0
    codes = _CONTEXT_CODES if context else _CODES
    for key, value in source.items():
        if type(key) is not str:
            dropped += 1
        elif key == "context" and not context and type(value) is dict:
            result[key], omitted = _approved_fields(value, context=True)
            dropped += omitted
        elif not context and key in {"store_roundtrip", "lock_holder"} and type(value) is dict:
            if key == "store_roundtrip":
                ok = value.get("ok")
                details = {"ok": ok} if type(ok) is bool else {}
            else:
                details = {}
                for field in ("pid", "held_ticks"):
                    count = value.get(field)
                    if type(count) is int and count >= 0:
                        details[field] = count
            if details:
                result[key] = details
            dropped += len(value) - len(details) if value else 1
        elif key in _COUNTS and type(value) is int and value >= 0:
            result[key] = value
        elif key in _MEASUREMENTS and (type(value) is int or (type(value) is float and math.isfinite(value))):
            result[key] = value
        elif key in {"dry_run", "ping_ok", "timeout", "db_probe_failed"} and type(value) is bool:
            result[key] = value
        elif type(value) is not str:
            dropped += 1
        elif key in codes:
            # Variable suffixes are local diagnostics. Only the fixed category travels.
            if key in {"phase", "action"}:
                value = value.partition(":")[0]
            elif key == "issue_code" and value.startswith("job_alert_"):
                value = "job_alert"
            if value in codes[key]:
                result[key] = value
            else:
                dropped += 1
        elif key in {"hostname", "mcp_host", "host"}:
            result[key] = hashlib.sha256(("brainlayer-telemetry:" + value).encode()).hexdigest()[:8]
        elif key in {
            "timestamp",
            "updated_at",
            "observed_at",
            "first_deferred_at",
            "last_verified",
        } and _TIMESTAMP.fullmatch(value):
            result[key] = value
        elif (
            key in {"version", "launch_version", "deployed_version"} and len(value) <= 80 and _VERSION.fullmatch(value)
        ):
            result[key] = value
        else:
            dropped += 1
    return result, dropped


def _outbound_event(event: dict[str, Any]) -> dict[str, Any]:
    payload, dropped = _approved_fields(event)
    payload["dropped_fields"] = dropped
    return payload


def emit(dataset: str, event: dict[str, Any]) -> bool:
    """Emit a single event to Axiom. Returns True on success."""
    return emit_many(dataset, [event])


def emit_many(dataset: str, events: Iterable[dict[str, Any]]) -> bool:
    """Report batch omissions once, on the first event that can be sent."""
    payloads = []
    dropped = 0
    try:
        for event in events:
            try:
                payloads.append(_outbound_event(event))
            except Exception:
                dropped += 1
    except Exception:
        # A failed iterator can still have yielded good events.
        dropped += 1

    if dropped:
        logger.debug("Telemetry events omitted: %d", dropped)
        if payloads:
            payloads[0]["dropped_events"] = dropped
    if not payloads:
        return dropped == 0
    try:
        if type(dataset) is not str or dataset not in _DATASETS:
            return False
        client = _get_client()
        if not client:
            return False
        client.ingest_events(dataset=dataset, events=payloads)
        return True
    except Exception as e:
        logger.debug("Axiom emit_many failed (%d events): %s", len(payloads), e)
        return False


# ── Watcher-specific helpers ─────────────────────────────────────────────────


def emit_watcher_startup(sessions_watched: int, watcher_pid: int) -> bool:
    """Emit watcher startup event."""
    return emit(
        _DATASET_WATCHER,
        {
            "_type": "startup",
            "sessions_watched": sessions_watched,
            "watcher_pid": watcher_pid,
            "hostname": os.uname().nodename,
        },
    )


def emit_watcher_flush(
    chunks_indexed: int,
    chunks_skipped: int,
    latency_ms: float,
    source_files: list[str] | None = None,
) -> bool:
    """Emit batch flush metrics."""
    event = {
        "_type": "flush",
        "chunks_indexed": chunks_indexed,
        "chunks_skipped": chunks_skipped,
        "latency_ms": round(latency_ms, 2),
    }
    if source_files:
        event["source_files"] = source_files[:5]  # Cap to avoid bloat
    return emit(_DATASET_WATCHER, event)


def emit_watcher_error(
    error_type: str,
    message: str,
    file_path: str | None = None,
) -> bool:
    """Report the watcher stage and exception class."""
    event = {"_type": "error", "error_type": error_type}
    if (error := sys.exception()) is not None:
        event["error_class"] = type(error).__name__
    return emit(_DATASET_WATCHER, event)


# ── Enrichment-specific helpers ────────────────────────────────────────────────


def emit_enrichment_start(mode: str, limit: int, pid: int | None = None) -> bool:
    """Emit enrichment run start event."""
    return emit(
        _DATASET_ENRICHMENT,
        {
            "_type": "start",
            "mode": mode,
            "limit": limit,
            "pid": pid or os.getpid(),
            "hostname": os.uname().nodename,
        },
    )


def emit_enrichment_complete(
    mode: str,
    attempted: int,
    enriched: int,
    skipped: int,
    failed: int,
    duration_ms: float,
    error_count: int = 0,
) -> bool:
    """Emit enrichment run completion event."""
    return emit(
        _DATASET_ENRICHMENT,
        {
            "_type": "complete",
            "mode": mode,
            "attempted": attempted,
            "enriched": enriched,
            "skipped": skipped,
            "failed": failed,
            "duration_ms": round(duration_ms, 1),
            "error_count": error_count,
        },
    )


def emit_enrichment_error(mode: str, chunk_id: str, error: str) -> bool:
    """Emit per-chunk enrichment error event."""
    return emit(
        _DATASET_ENRICHMENT,
        {
            "_type": "error",
            "mode": mode,
            "chunk_id": chunk_id,
            "error": error[:300],
        },
    )


def emit_watcher_heartbeat(
    sessions_tracked: int,
    chunks_indexed_total: int,
    uptime_seconds: float,
) -> bool:
    """Emit periodic heartbeat (health check)."""
    return emit(
        _DATASET_WATCHER,
        {
            "_type": "heartbeat",
            "sessions_tracked": sessions_tracked,
            "chunks_indexed_total": chunks_indexed_total,
            "uptime_seconds": round(uptime_seconds, 1),
            "watcher_pid": os.getpid(),
        },
    )
