"""Read-only ingestion for T3 Code's SQLite thread projection.

T3 is a live application database, not a JSONL transcript root.  This adapter
opens it with SQLite's read-only URI mode, validates the projection schema
before reading, and emits ordinary BrainLayer chunks with a distinct
``t3-thread`` provenance class.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from ..alarm import BrainLayerAlarm, raise_alarm
from ..paths import mkdir_runtime_directory
from ..t3_sources import DEFAULT_T3_STATE_DB as DEFAULT_T3_STATE_DB
from ..t3_sources import resolve_t3_sources
from . import t3_bookmark

logger = logging.getLogger(__name__)

# Per-run write cap. Rows are written without a vector, so this bounds the burst the
# hotlane backlog lane must embed; the remainder is held as pending_chunks.
DEFAULT_T3_MAX_CHANGED_CHUNKS = 200
# Who computes the vectors for rows this adapter writes (it never loads the model).
T3_EMBED_DEFERRED_TO = "hotlane"

T3_SOURCE = "t3"
T3_PROVENANCE_CLASS = "t3-thread"
DEFAULT_T3_HEALTH_PATH = Path("~/.local/share/brainlayer/t3-health.json").expanduser()

_PHASES = ("read_ms", "chunk_ms", "change_check_ms", "embed_ms", "write_ms", "side_table_ms")


@contextmanager
def _timed_phase(timings, phase):
    started = perf_counter()
    try:
        yield
    finally:
        timings[phase] = timings.get(phase, 0.0) + (perf_counter() - started) * 1000


def _legacy_fingerprint(path):
    stat = path.stat()
    fingerprint = {**t3_bookmark.identity(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    wal = Path(str(path) + "-wal")
    fingerprint["wal"] = [wal.stat().st_size, wal.stat().st_mtime_ns] if wal.exists() else None
    return fingerprint


_REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "projection_threads": frozenset({"thread_id", "project_id", "title", "created_at"}),
    "projection_thread_messages": frozenset({"message_id", "thread_id", "role", "text", "created_at"}),
    "projection_projects": frozenset({"project_id", "title"}),
    "provider_session_runtime": frozenset({"thread_id", "provider_name", "resume_cursor_json"}),
}

_V2_REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "orchestration_v2_projection_threads": frozenset(
        {"thread_id", "project_id", "title", "created_at", "default_provider", "active_provider_thread_id"}
    ),
    "orchestration_v2_projection_messages": frozenset(
        {"message_id", "thread_id", "role", "created_at", "payload_json", "streaming"}
    ),
    "orchestration_v2_projection_provider_threads": frozenset({"provider_thread_id", "provider", "payload_json"}),
    "projection_projects": frozenset({"project_id", "title"}),
}


class T3PayloadError(RuntimeError):
    """A selected V2 projection contains an unreadable payload."""


def _v2_payload(raw: str, row_id: str) -> dict[str, Any]:
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise T3PayloadError(f"Invalid T3 V2 payload for {row_id}") from error
    if not isinstance(payload, dict):
        raise T3PayloadError(f"T3 V2 payload must be an object for {row_id}")
    return payload


def _v2_native_id(raw: str, provider_thread_id: str) -> str | None:
    payload = _v2_payload(raw, provider_thread_id)
    native_ref = payload.get("nativeThreadRef")
    if native_ref is not None and not isinstance(native_ref, dict):
        raise T3PayloadError(f"Invalid T3 V2 native thread reference for {provider_thread_id}")
    native_id = native_ref.get("nativeId") if native_ref is not None else None
    if native_id is not None and (not isinstance(native_id, str) or not native_id or native_id != native_id.strip()):
        raise T3PayloadError(f"Invalid T3 V2 native thread ID for {provider_thread_id}")
    return native_id


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _scratch_project_ids(conn: sqlite3.Connection) -> set[str]:
    from ..note_project import is_t3_scratch

    if "workspace_root" not in _table_columns(conn, "projection_projects"):
        return set()
    rows = conn.execute("SELECT project_id, workspace_root FROM projection_projects")
    return {key for key, root in rows if isinstance(root, str) and is_t3_scratch(root)}


def _read_v2_catalog(conn: sqlite3.Connection, state_db: str, thread_ids: set[str] | None):
    """Read every provider thread of the selected threads (all threads when ``thread_ids`` is None).

    Feeds the side tables only. A payload this read cannot parse leaves that provider
    thread's native id empty and is counted; it never stops chunk ingestion, which
    validates the active provider thread on its own.
    """
    from ..t3_thread_tables import T3ProviderThread, T3ThreadCatalogEntry, driver_for

    thread_columns = _table_columns(conn, "orchestration_v2_projection_threads")
    provider_columns = _table_columns(conn, "orchestration_v2_projection_provider_threads")
    params: tuple = ()
    thread_filter = message_filter = provider_filter = ""
    if thread_ids is not None:
        params = (json.dumps(sorted(thread_ids)),)
        thread_filter = " WHERE t.thread_id IN (SELECT value FROM json_each(?))"
        message_filter = " AND thread_id IN (SELECT value FROM json_each(?))"
        provider_filter = " WHERE thread_id IN (SELECT value FROM json_each(?))"
    deleted = "t.deleted_at" if "deleted_at" in thread_columns else "NULL"
    forked = (
        "CASE WHEN json_valid(t.payload_json) THEN json_extract(t.payload_json, '$.forkedFrom') END"
        if "payload_json" in thread_columns
        else "NULL"
    )
    thread_rows = conn.execute(
        f"SELECT t.thread_id, t.project_id, p.title, t.title, t.created_at, {deleted}, {forked},"  # noqa: S608
        " t.active_provider_thread_id"
        " FROM orchestration_v2_projection_threads AS t"
        " LEFT JOIN projection_projects AS p ON p.project_id = t.project_id" + thread_filter,
        params,
    ).fetchall()
    last_message = dict(
        conn.execute(
            "SELECT thread_id, max(created_at) FROM orchestration_v2_projection_messages"
            " WHERE streaming = 0" + message_filter + " GROUP BY thread_id",
            params,
        )
    )
    active = {row[7]: row[0] for row in thread_rows if row[7]}
    driver = "driver" if "driver" in provider_columns else "NULL"
    if "thread_id" in provider_columns:
        provider_rows = conn.execute(
            f"SELECT provider_thread_id, thread_id, provider, {driver}, payload_json"  # noqa: S608
            " FROM orchestration_v2_projection_provider_threads" + provider_filter,
            params,
        ).fetchall()
        complete = True
    else:
        # An older schema cannot say which thread owns an inactive provider thread.
        provider_rows = [
            (row[0], active[row[0]], row[1], None, row[2])
            for row in conn.execute(
                "SELECT provider_thread_id, provider, payload_json FROM orchestration_v2_projection_provider_threads"
                " WHERE provider_thread_id IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(active)),),
            )
        ]
        complete = False
    invalid = 0
    providers: dict[str, list] = {}
    for provider_thread_id, thread_id, provider, driver_name, raw in provider_rows:
        try:
            native_id = _v2_native_id(raw, provider_thread_id)
        except T3PayloadError:
            native_id = None
            invalid += 1
        providers.setdefault(thread_id, []).append(
            T3ProviderThread(
                provider_thread_id=provider_thread_id,
                provider=provider,
                driver=driver_for(provider, driver_name),
                native_session_id=native_id,
                is_active=active.get(provider_thread_id) == thread_id,
            )
        )
    entries = [
        T3ThreadCatalogEntry(
            thread_id=thread_id,
            state_db=state_db,
            title=title or "",
            project_id=project_id,
            project_name=project_name,
            forked_from=forked_from,
            created_at=created_at or "",
            deleted_at=deleted_at,
            last_message_at=last_message.get(thread_id),
            provider_threads=tuple(sorted(providers.get(thread_id, ()), key=lambda p: p.provider_thread_id)),
        )
        for thread_id, project_id, project_name, title, created_at, deleted_at, forked_from, _active in thread_rows
    ]
    return entries, {"invalid_provider_payloads": invalid, "all_provider_threads": complete}


@dataclass(frozen=True)
class T3Message:
    message_id: str
    thread_id: str
    role: str
    text: str
    created_at: str


@dataclass(frozen=True)
class T3Thread:
    thread_id: str
    project_id: str
    title: str
    created_at: str
    project_name: str | None = None
    messages: tuple[T3Message, ...] = ()
    provider_name: str | None = None
    provider_session_id: str | None = None
    mirrored: bool = False


@dataclass
class T3IngestionResult:
    read_ms: float = 0.0
    chunk_ms: float = 0.0
    change_check_ms: float = 0.0
    embed_ms: float = 0.0
    write_ms: float = 0.0
    side_table_ms: float = 0.0
    # Why embed_ms is 0: the rows were written without vectors for this embedder.
    embed_deferred_to: str | None = None
    mode: str = "full"
    events_read: int = 0
    bookmark_from: int | None = None
    bookmark_to: int | None = None
    bookmark_held: str | None = None
    threads_seen: int = 0
    threads_ingested: int = 0
    messages_seen: int = 0
    messages_ingested: int = 0
    chunks_planned: int = 0
    chunks_indexed: int = 0
    chunks_deferred: int = 0
    chunks_refused: int = 0
    duplicates_accepted: int = 0
    messages_skipped: dict[str, int] = field(default_factory=dict)
    side_tables: dict[str, Any] = field(default_factory=dict)
    ownership: dict[str, int] = field(default_factory=dict)


class T3SchemaError(RuntimeError):
    """The live T3 projection no longer satisfies the reader contract."""

    def __init__(self, missing_tables: list[str], missing_columns: dict[str, list[str]]) -> None:
        self.missing_tables = missing_tables
        self.missing_columns = missing_columns
        super().__init__(
            "T3 schema drift: "
            + json.dumps(
                {"missing_tables": missing_tables, "missing_columns": missing_columns},
                sort_keys=True,
            )
        )


@dataclass
class _Selection:
    message_ids: set[str]
    thread_ids: set[str]
    # Thread metadata always uses thread_ids, including rename-only events.
    narrowed: set[str] = field(default_factory=set)


def _ownership(destination, catalog, side, previous=None):
    from .t3_ownership import ownership_facts

    if not catalog or not side.get("all_provider_threads") or side.get("invalid_provider_payloads"):
        return {}
    conn = sqlite3.connect(f"{destination.absolute().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only=ON")
        return ownership_facts(conn, catalog, previous)
    finally:
        conn.close()


def _coverage_policy():
    from .. import __version__, number_mask

    return [__version__, number_mask.enabled()]


class T3Reader:
    """Read T3 projection rows without ever opening the source for writing."""

    def __init__(
        self,
        state_db_path: Path | str | None = None,
        *,
        health_path: Path | str | None = DEFAULT_T3_HEALTH_PATH,
        projection_version: int | None = None,
    ):
        self.state_db_path, self.projection_version = resolve_t3_sources(state_db_path, projection_version)[0]
        self.health_path = Path(health_path).expanduser() if health_path is not None else None
        self._last_counts: dict[str, Any] = {}
        self._failures: list[dict[str, Any]] = []
        self._timings = dict.fromkeys(_PHASES, 0.0)

    def read_threads(self, *, report_success: bool = True) -> list[T3Thread]:
        """Read a complete short snapshot of the T3 projections.

        Bookmark reads use one short transaction so the event ceiling and
        projections agree. All rows are materialized and the connection closes
        before indexing; direct reads retain the legacy autocommit behavior.
        """
        conn: sqlite3.Connection | None = None
        try:
            source_identity = t3_bookmark.identity(self.state_db_path)
            conn = self._connect()
            self._validate_schema(conn, self.projection_version)
            selection = None
            if self.projection_version == 2 and hasattr(self, "_previous_bookmark"):
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {"orchestration_events", "orchestration_v2_projection_metadata"} <= tables:
                    conn.execute("BEGIN")
                    self._bookmark_info, mids, tids, self._next_bookmark = t3_bookmark.window(
                        conn,
                        self._previous_bookmark,
                        source_identity,
                        has_pending_chunks=getattr(self, "_has_pending_chunks", False),
                    )
                    if self._bookmark_info["mode"] in ("incremental", "bounded"):
                        tids.update(self._previous_bookmark.get("held_threads", ()))
                        selection = _Selection(mids, tids)
                        if getattr(self, "_include_message_identities", False):
                            # Legacy precedence needs all V2 owners, not just touched threads.
                            # Read IDs only, in the same snapshot as the event window.
                            self._message_identities = set(
                                conn.execute("SELECT thread_id, message_id FROM orchestration_v2_projection_messages")
                            )
            request = getattr(self, "_catalog_request", None)
            if self.projection_version == 2 and request is not None:
                incremental = getattr(self, "_bookmark_info", {}).get("mode") == "incremental"
                ids = selection.thread_ids.copy() if request == "touched" and incremental else None
                if ids is not None:
                    # Watcher-only retries refresh the catalog, never the message bookmark.
                    ids.update(getattr(self, "_catalog_retry_ids", ()))
                self._catalog, self._catalog_info = _read_v2_catalog(conn, str(self.state_db_path), ids)
                self._catalog_info["scope"] = "touched" if ids is not None else "all"
                if incremental:
                    touched = selection.thread_ids & {entry.thread_id for entry in self._catalog}
                    if ids is not None and hasattr(self, "_ownership_db") and touched:
                        selection = self._incremental_selection(conn, selection, touched)
                    self._catalog_info["narrow_threads"] = len(selection.narrowed)
                    self._catalog_info["full_threads"] = len(touched - selection.narrowed)
            threads = (
                self._read_v2_snapshot(conn, selection) if self.projection_version == 2 else self._read_snapshot(conn)
            )
        except BrainLayerAlarm:
            raise
        except T3PayloadError as error:
            self._fail("t3_payload_invalid", "T3 V2 projection payload is unreadable", {}, error)
        except T3SchemaError as error:
            self._fail(
                "t3_schema_drift",
                "T3 schema no longer matches the ingestion reader contract",
                {
                    "missing_tables": error.missing_tables,
                    "missing_columns": error.missing_columns,
                },
                error,
            )
        except sqlite3.OperationalError as error:
            if "no such table" in str(error).lower() or "no such column" in str(error).lower():
                self._fail(
                    "t3_schema_drift",
                    "T3 schema changed while the reader was taking its snapshot",
                    {"sqlite_error": _scrubbed_error_text(error)[:500]},
                    error,
                )
            self._fail(
                "t3_reader_failed",
                "T3 state database could not be read",
                {"state_db_path": str(self.state_db_path), "error_type": type(error).__name__},
                error,
            )
        except (OSError, sqlite3.Error) as error:
            self._fail(
                "t3_reader_failed",
                "T3 state database could not be read",
                {"state_db_path": str(self.state_db_path), "error_type": type(error).__name__},
                error,
            )
        except RuntimeError as error:
            self._last_counts["bookmark_held"] = "event_window_failure"
            self._fail("t3_reader_failed", "T3 event window could not be read", {}, error)
        else:
            self._last_counts = {
                "threads_seen": len(threads),
                "messages_seen": sum(len(thread.messages) for thread in threads),
                "mirrored_threads": sum(thread.mirrored for thread in threads),
            }
            if report_success:
                self._write_health(alerting=False, alert_reasons=[])
            return threads
        finally:
            if conn is not None:
                conn.close()

        raise AssertionError("T3 reader failure path must raise")

    def _incremental_selection(self, conn, selection, touched):
        previous = self._previous_bookmark
        keys = self._coverage_keys
        if (
            not isinstance(keys, dict)
            or self._has_pending_chunks
            or "pending_to" in previous
            or "updated_at" not in _table_columns(conn, "orchestration_v2_projection_messages")
            or not {"payload_json", "event_type"} <= _table_columns(conn, "orchestration_events")
        ):
            return selection
        narrow = touched.intersection(keys).difference(previous.get("held_threads", ()))
        if not narrow:
            return selection
        # Use the same evidence for selecting and classifying messages. The
        # destination read closes before any writer opens. Keep its cost out
        # of read_ms, which measures source selection and projection reads.
        started = perf_counter()
        try:
            self._facts = _ownership(self._ownership_db, self._catalog, self._catalog_info, keys)
        except (OSError, sqlite3.Error) as error:
            self._fail(
                "t3_ownership_failure",
                "BrainLayer session evidence could not be read",
                {"db_path": str(self._ownership_db)},
                error,
            )
        self._ownership_ms = (perf_counter() - started) * 1000
        narrow = {
            tid for tid in narrow if (self._facts[tid].extends_previous if tid in self._facts else keys[tid] == "t3")
        }
        for entry in self._catalog:
            if sum(bool(p.native_session_id) for p in entry.provider_threads) > 1:
                narrow.discard(entry.thread_id)
        if not narrow:
            return selection

        # T3's message.updated projector upserts payload.id, even for backdated
        # edits and streaming completion. Never infer ordering from wall time.
        # Ignore only known non-message activity. An unfamiliar replay/import
        # event or an unusable message identity needs the whole thread.
        rows = conn.execute(
            """
            SELECT stream_id, CASE WHEN event_type='message.updated' AND json_valid(payload_json)
                THEN CASE WHEN json_type(payload_json, '$.id')='text'
                          THEN json_extract(payload_json, '$.id') END END
            FROM orchestration_events WHERE sequence > ? AND sequence <= ?
              AND (event_type IS NULL OR event_type NOT IN (
                'thread.pinned', 'thread.unpinned', 'thread.pin-reordered', 'thread.active-reordered',
                'thread.auto-settle-set', 'thread.marked-unread', 'thread.tool-overrides-updated',
                'thread.guest-share-updated',
                'thread.metadata-updated', 'thread.visit-recorded', 'thread.visited',
                'thread.archived', 'thread.unarchived', 'thread.settled', 'thread.unsettled',
                'thread.snoozed', 'thread.unsnoozed', 'thread.pull-request-link-updated',
                'thread.pull-request-synced', 'thread.issue-synced', 'thread.tags-updated',
                'thread.model-selection-updated', 'thread.interaction-mode-updated',
                'thread.runtime-mode-updated', 'thread.provider-switched',
                'run.created', 'run.updated', 'run.output-submitted', 'run.background-work-cancelled',
                'run-attempt.created', 'run-attempt.updated', 'node.updated', 'subagent.updated',
                'provider-session.attached', 'provider-session.updated', 'provider-session.detached',
                'provider-thread.updated', 'provider-turn.updated', 'runtime-request.updated',
                'plan.updated', 'turn-item.updated', 'checkpoint-scope.created', 'checkpoint.captured',
                'context-handoff.updated', 'context-transfer.created', 'context-transfer.updated'
              ))
            """,
            (previous["last_sequence"], self._next_bookmark["last_sequence"]),
        )
        changed = set()
        for tid, mid in rows:
            if not isinstance(mid, str) or not mid:
                narrow.discard(tid)
            elif tid in narrow:
                changed.add(mid)
        narrow.difference_update(
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT thread_id FROM orchestration_v2_projection_messages "
                "WHERE thread_id IN (SELECT value FROM json_each(?)) AND julianday(updated_at) IS NULL",
                (json.dumps(sorted(narrow)),),
            )
        )
        return _Selection(changed, selection.thread_ids, narrow)

    def _connect(self) -> sqlite3.Connection:
        if not self.state_db_path.is_file():
            raise FileNotFoundError(f"T3 state database not found: {self.state_db_path}")
        uri = f"{self.state_db_path.absolute().as_uri()}?mode=ro&immutable=0"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0, isolation_level=None)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=1000")
        return conn

    @staticmethod
    def _validate_schema(conn: sqlite3.Connection, projection_version: int = 1) -> None:
        required_columns = _V2_REQUIRED_COLUMNS if projection_version == 2 else _REQUIRED_COLUMNS
        actual_tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        missing_tables = sorted(set(required_columns) - actual_tables)
        missing_columns: dict[str, list[str]] = {}
        for table, required in required_columns.items():
            if table not in actual_tables:
                continue
            actual_columns = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()}
            missing = sorted(required - actual_columns)
            if missing:
                missing_columns[table] = missing
        if missing_tables or missing_columns:
            raise T3SchemaError(missing_tables, missing_columns)

    @staticmethod
    def _read_snapshot(conn: sqlite3.Connection) -> list[T3Thread]:
        thread_rows = conn.execute(
            """
            SELECT t.thread_id, t.project_id, p.title, t.title, t.created_at
              FROM projection_threads AS t
              LEFT JOIN projection_projects AS p ON p.project_id = t.project_id
             ORDER BY t.created_at, t.thread_id
            """
        ).fetchall()
        message_rows = conn.execute(
            """
            SELECT message_id, thread_id, role, text, created_at
              FROM projection_thread_messages
             ORDER BY thread_id, created_at, message_id
            """
        ).fetchall()
        runtime_rows = conn.execute(
            """
            SELECT thread_id, provider_name, resume_cursor_json
              FROM provider_session_runtime
            """
        ).fetchall()

        messages_by_thread: dict[str, list[T3Message]] = {}
        for message_id, thread_id, role, text, created_at in message_rows:
            messages_by_thread.setdefault(thread_id, []).append(
                T3Message(
                    message_id=message_id,
                    thread_id=thread_id,
                    role=role,
                    text=text or "",
                    created_at=created_at,
                )
            )

        runtimes = {row[0]: row[1:] for row in runtime_rows}
        threads = []
        scratch = _scratch_project_ids(conn)
        for thread_id, project_id, project_name, title, created_at in thread_rows:
            runtime = runtimes.get(thread_id)
            runtime_provider = runtime[0] if runtime else None
            runtime_session_id = _provider_session_id(runtime[1]) if runtime else None
            threads.append(
                T3Thread(
                    thread_id=thread_id,
                    project_id=project_id,
                    title=title,
                    created_at=created_at,
                    project_name="t3-scratch" if project_id in scratch else project_name,
                    messages=tuple(messages_by_thread.get(thread_id, ())),
                    provider_name=runtime_provider,
                    provider_session_id=runtime_session_id,
                    mirrored=runtime is not None,
                )
            )
        return threads

    @staticmethod
    def _read_v2_snapshot(conn: sqlite3.Connection, selection=None) -> list[T3Thread]:
        """Read only the explicitly selected V2 projection; never fall back to legacy rows."""
        # JSON parameters avoid SQLite's bound-variable limit for large replay windows.
        params = []
        clauses = []
        if selection is not None:
            if selection.message_ids:
                clause = "message_id IN (SELECT value FROM json_each(?))"
                params.append(json.dumps(sorted(selection.message_ids)))
                if selection.narrowed:
                    clause += " AND thread_id IN (SELECT value FROM json_each(?))"
                    params.append(json.dumps(sorted(selection.narrowed)))
                clauses.append(clause)
            full = selection.thread_ids - selection.narrowed
            if full:
                clauses.append("thread_id IN (SELECT value FROM json_each(?))")
                params.append(json.dumps(sorted(full)))
        selected = "" if selection is None else " AND (" + (" OR ".join(clauses) or "0") + ")"
        message_rows = conn.execute(
            "SELECT message_id, thread_id, role, created_at, payload_json "
            "FROM orchestration_v2_projection_messages WHERE streaming = 0 "
            + selected
            + " ORDER BY thread_id, created_at, message_id",
            params,
        ).fetchall()
        thread_filter = ""
        thread_params = ()
        if selection is not None:
            touched = selection.thread_ids | {row[1] for row in message_rows}
            thread_filter = "WHERE t.thread_id IN (SELECT value FROM json_each(?))"
            thread_params = (json.dumps(sorted(touched)),)
        thread_rows = conn.execute(
            """
            SELECT t.thread_id, t.project_id, p.title, t.title, t.created_at,
                   t.default_provider, t.active_provider_thread_id
              FROM orchestration_v2_projection_threads AS t
              LEFT JOIN projection_projects AS p ON p.project_id = t.project_id
            """
            + thread_filter
            + " ORDER BY t.created_at, t.thread_id",
            thread_params,
        ).fetchall()
        provider_ids = json.dumps([row[6] for row in thread_rows if row[6]])
        provider_rows = conn.execute(
            "SELECT provider_thread_id, provider, payload_json FROM orchestration_v2_projection_provider_threads"
            " WHERE provider_thread_id IN (SELECT value FROM json_each(?))",
            (provider_ids,),
        ).fetchall()
        providers = {}
        for provider_thread_id, provider, raw in provider_rows:
            providers[provider_thread_id] = (provider, _v2_native_id(raw, provider_thread_id))

        messages: dict[str, list[T3Message]] = {}
        for message_id, thread_id, role, created_at, raw in message_rows:
            payload = _v2_payload(raw, message_id)
            text = payload.get("text")
            if not isinstance(text, str):
                raise T3PayloadError(f"T3 V2 message text must be a string for {message_id}")
            messages.setdefault(thread_id, []).append(T3Message(message_id, thread_id, role, text, created_at))

        threads = []
        scratch = _scratch_project_ids(conn)
        for thread_id, project_id, project_name, title, created_at, default_provider, active_provider in thread_rows:
            provider = providers.get(active_provider)
            threads.append(
                T3Thread(
                    thread_id=thread_id,
                    project_id=project_id,
                    title=title,
                    created_at=created_at,
                    project_name="t3-scratch" if project_id in scratch else project_name,
                    messages=tuple(messages.get(thread_id, ())),
                    provider_name=provider[0] if provider else default_provider,
                    provider_session_id=provider[1] if provider else None,
                    mirrored=provider is not None,
                )
            )
        return threads

    def _fail(self, code: str, message: str, context: dict[str, Any], error: BaseException) -> None:
        self._last_counts.update(getattr(self, "_bookmark_info", {}))
        if not self._last_counts.get("bookmark_held"):
            self._last_counts["bookmark_held"] = "reader_failure"
        failure = {
            "code": code,
            "message": message,
            "error_type": type(error).__name__,
            "error": _scrubbed_error_text(error)[:500],
            **context,
        }
        self._failures.append(failure)
        self._write_health(
            alerting=True, alert_reasons=["schema_drift" if code == "t3_schema_drift" else "reader_failure"]
        )
        try:
            raise_alarm(code, message, {"state_db_path": str(self.state_db_path), **context})
        except BrainLayerAlarm:
            raise
        raise error

    def _write_health(self, *, alerting: bool, alert_reasons: list[str]) -> None:
        if self.health_path is None:
            return
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": T3_SOURCE,
            "state_db_path": str(self.state_db_path),
            "projection_version": self.projection_version,
            "state_db_paths": getattr(self, "_source_paths", [str(self.state_db_path)]),
            "alerting": alerting,
            "alert_reasons": alert_reasons,
            "failures": list(self._failures),
            **self._timings,
            **self._last_counts,
        }
        try:
            mkdir_runtime_directory(self.health_path.parent)
            temp_path = self.health_path.with_suffix(".tmp")
            temp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            temp_path.replace(self.health_path)
        except OSError:
            logger.exception("Failed to write T3 health snapshot to %s", self.health_path)


def _provider_session_id(resume_cursor_json: str | None) -> str | None:
    if not resume_cursor_json:
        return None
    try:
        value = json.loads(resume_cursor_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    provider_session_id = value.get("threadId")
    return str(provider_session_id) if provider_session_id else None


@dataclass
class _IndexBudget:
    remaining: int = DEFAULT_T3_MAX_CHANGED_CHUNKS
    deferred: int = 0
    refused: int = 0
    oldest_first: bool = False
    pending_ids: set[str] | None = None
    deferred_ids: set[str] = field(default_factory=set)
    timings: dict[str, float] = field(default_factory=dict)


def _changed_chunks(chunks, store):
    existing = {}
    for start in range(0, len(chunks), 400):
        ids = [chunk.metadata["chunk_id"] for chunk in chunks[start : start + 400]]
        placeholders = ",".join("?" for _ in ids)
        existing.update(store.conn.execute(f"SELECT id,content FROM chunks WHERE id IN ({placeholders})", ids))
    return [chunk for chunk in chunks if existing.get(chunk.metadata["chunk_id"]) != chunk.content]


def _newest_chunk_key(chunk):
    created = datetime.fromisoformat(chunk.metadata["created_at"].replace("Z", "+00:00"))
    return created.replace(tzinfo=created.tzinfo or timezone.utc), chunk.metadata["chunk_id"]


def _first_stored_id(destination, ids):
    """Check stable IDs in priority order, including archived rows. Read errors must propagate."""
    from ..vector_store import VectorStore

    try:
        destination.stat()
    except FileNotFoundError:
        return None
    with VectorStore(destination, readonly=True) as store:
        for chunk_id in ids:
            if store.conn.execute("SELECT 1 FROM chunks WHERE id = ?", (chunk_id,)).fetchone():
                return chunk_id
    return None


def _legacy_can_skip(previous, fingerprint, destination):
    # Old bookmarks need one full pass. Explicit null means no candidate was stored.
    if "last_stored_id" not in previous:
        return False
    last = previous["last_stored_id"]
    if previous != {**fingerprint, "last_stored_id": last}:
        return False
    return last is None or (isinstance(last, str) and _first_stored_id(destination, [last]) is not None)


def _index_chunks(
    chunks, *, source_file: str, project: str | None, db_path: Path, budget: _IndexBudget | None = None
) -> int:
    from ..index_new import _scrubbed_chunk, index_chunks_to_sqlite
    from ..ingest_guard import recursive_mcp_output_reason, reject_recursive_mcp_output
    from ..runtime_store import open_writer_store
    from ..system_prompt_guard import looks_like_system_prompt

    budget = budget if budget is not None else _IndexBudget()
    with _timed_phase(budget.timings, "change_check_ms"):
        eligible = [
            _scrubbed_chunk(chunk)
            for chunk in chunks
            if not chunk.metadata.get("is_system_prompt") and not looks_like_system_prompt(chunk.content)
        ]
        # Match index admission before budgeting and change detection.
        # Empty inputs are handled skips, not pending writes to replay.
        # A redaction can lengthen the text past the prompt check's limit, so ask again.
        eligible = [chunk for chunk in eligible if not looks_like_system_prompt(chunk.content)]
        admitted = [chunk for chunk in eligible if chunk.content.strip()]
        skipped_empty = len(eligible) - len(admitted)
        if skipped_empty:
            logger.info("T3 index admission skipped_empty_chunks=%s source_file=%s", skipped_empty, source_file)
        eligible = []
        refusals = Counter()
        for chunk in admitted:
            chunk_id = chunk.metadata.get("chunk_id")
            try:
                reject_recursive_mcp_output(chunk.content, chunk_id=chunk_id, source_file=source_file)
            except ValueError:
                reason = recursive_mcp_output_reason(chunk.content, chunk_id=chunk_id, source_file=source_file)
                if reason is None:
                    raise
                refusals[reason] += 1
                continue
            eligible.append(chunk)
        if refusals:
            budget.refused += refusals.total()
            logger.info("T3 index admission chunks_refused=%s reasons=%s", refusals.total(), dict(refusals))
        if budget.pending_ids is not None:
            eligible = [chunk for chunk in eligible if chunk.metadata["chunk_id"] in budget.pending_ids]
    with ExitStack() as writers:
        # One writer hold covers the change check and the write, so no other indexer
        # can land these IDs in between (main released the writer to embed and had to
        # re-check). Other writers can still touch a t3 row without the pidfile: the
        # drain appends originals when a watcher near-duplicate lands on a t3 canonical
        # row (dedupe.merge_duplicate_chunk). Correctness rests on upsert_chunks reading
        # the stored body again inside BEGIN IMMEDIATE (`previous`): an unchanged
        # embedding input keeps the vector, a changed one drops it for the hotlane.
        with _timed_phase(budget.timings, "change_check_ms"):
            store = writers.enter_context(open_writer_store(db_path))
            changed = _changed_chunks(eligible, store)
            changed.sort(key=_newest_chunk_key, reverse=not budget.oldest_first)
            selected = changed[: budget.remaining]
            budget.remaining -= len(selected)
            budget.deferred += len(changed) - len(selected)
            budget.deferred_ids.update(chunk.metadata["chunk_id"] for chunk in changed[len(selected) :])
        if not selected:
            return 0
        # Rows are written with no vector; the hotlane backlog lane embeds them.
        # t3-ingest never loads the embedding model, so embed_ms stays 0.
        with _timed_phase(budget.timings, "write_ms"):
            indexed = index_chunks_to_sqlite(
                selected,
                source_file=source_file,
                project=project,
                db_path=db_path,
                store=store,
                defer_embedding=True,
                numbers_masked=True,
            )
        if indexed != len(selected):
            raise RuntimeError(
                f"T3 indexing incomplete: indexed {indexed} of {len(selected)} eligible chunks; retain rows for replay"
            )
        return indexed


def _side_table_state(db_path: Path) -> str:
    from ..t3_thread_tables import side_table_state

    if not db_path.is_file():
        return "no_database"
    return side_table_state(db_path)


def _write_side_tables(db_path: Path, entries) -> dict[str, Any]:
    """Plan through a read-only connection, then upsert in one short write transaction.

    Planning reads the session layer's rows (seconds on a full scan) without the
    writer pidfile or a write lock, so the watcher and BrainBar are not held up.
    """
    from ..runtime_store import open_writer_store
    from ..t3_thread_tables import count_changes, plan_t3_thread_rows, summarize_plan, write_t3_thread_rows

    conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only=ON")
        plan = plan_t3_thread_rows(conn, entries)
        pending = count_changes(conn, plan)
    finally:
        conn.close()
    if not pending:
        # Nothing changed: an idle run takes neither the writer pidfile nor a write lock.
        return {**summarize_plan(plan), "threads_written": 0, "sessions_written": 0, "threads_unchanged": len(entries)}
    with open_writer_store(db_path) as store:
        cursor = store.conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")
        try:
            counts = write_t3_thread_rows(cursor, plan)
            cursor.execute("COMMIT")
        except BaseException:
            cursor.execute("ROLLBACK")
            raise
    return {**summarize_plan(plan), **counts}


@functools.lru_cache(maxsize=8192)
def _storage_safe_identity(raw: str, *, digest_of: str, suffix: str = "") -> str:
    """Return ``raw`` unless the at-rest secret scrubber would rewrite it.

    T3 identifiers are arbitrary strings. A delegate-task thread named
    ``...-mockapi-r1`` makes ``t3:<thread>:<message>:0`` read as
    ``<label containing "api">:<long high-entropy value>``, the scrubber redacts
    the tail, and ``chunk_write`` refuses the rewritten identity, failing the
    whole run. Such ids fall back to a deterministic digest of their source
    identity, so replay finds the same row; the raw ids stay in metadata.
    """
    from ..pipeline.secret_scrub import scrub_for_storage

    if scrub_for_storage(raw, numbers=False)[0] == raw:
        return raw
    return f"t3:sha256:{hashlib.sha256(digest_of.encode('utf-8')).hexdigest()}{suffix}"


def _scrubbed_error_text(error: BaseException) -> str:
    from ..pipeline.secret_scrub import scrub_for_storage

    return scrub_for_storage(str(error), numbers=False)[0]


def _chunk_id(thread: T3Thread, message: T3Message, index: int) -> str:
    return _storage_safe_identity(
        f"t3:{thread.thread_id}:{message.message_id}:{index}",
        digest_of=f"{thread.thread_id}\0{message.message_id}",
        suffix=f":{index}",
    )


_NATIVE_ITEM_PREFIX = re.compile(r"^message:provider:[^:]+:native-item:")
# The native item id is URL-encoded inside the message id (":" as "%3A"); accept either form.
_THINKING_ITEM_SUFFIX = re.compile(r"(?::|%3[Aa])thinking(?::|%3[Aa])\d+$")


def _is_thinking_message(message: T3Message) -> bool:
    """True only for a provider's own thinking item.

    T3's payload has no kind field; the only marker is the native item id, URL-encoded
    inside the message id (``...native-item:msg_X%3Athinking%3A1``). Match it exactly:
    a substring test would also hide a user's task named "thinking-policy".
    """
    if message.role != "assistant":
        return False
    prefix = _NATIVE_ITEM_PREFIX.match(message.message_id)
    if prefix is None:
        return False
    return _THINKING_ITEM_SUFFIX.search(message.message_id, prefix.end()) is not None


def _message_chunks(thread: T3Thread, message: T3Message) -> list:
    from ..agent_provenance import THINKING_SOURCE_CLASS, derive_source_class
    from ..pipeline.chunk import Chunk, chunk_content
    from ..pipeline.classify import ClassifiedContent, ContentType, ContentValue, _should_keep_assistant_text

    is_thinking = _is_thinking_message(message)
    # Thinking meets the watcher's gates exactly (classify_thinking): the assistant-text filler
    # and length filter, and no short-text fallback below. Said text keeps T3's own rules.
    if is_thinking and not _should_keep_assistant_text(message.text):
        return []
    content_type = ContentType.USER_MESSAGE if message.role == "user" else ContentType.ASSISTANT_TEXT
    value = ContentValue.HIGH if message.role == "user" else ContentValue.MEDIUM
    base_metadata = {
        "chunk_id": _chunk_id(thread, message, 0),
        "conversation_id": _storage_safe_identity(thread.thread_id, digest_of=thread.thread_id),
        "created_at": message.created_at,
        "allow_duplicate": True,
        "message_id": message.message_id,
        "project": thread.project_name,
        "provenance_class": T3_PROVENANCE_CLASS,
        "sender": message.role,
        "session_id": thread.thread_id,
        "source": T3_SOURCE,
        "source_uri": f"t3://thread/{thread.thread_id}/message/{message.message_id}",
        "t3_thread_id": thread.thread_id,
        "t3_title": thread.title,
        "t3_mirrored": thread.mirrored,
        "t3_provider_name": thread.provider_name,
        "t3_provider_session_id": thread.provider_session_id,
    }
    if is_thinking:
        # Stored, hidden from default search (Etan, 2026-11-17, choice A). Rows written
        # before this change keep their class until an owner-approved reclassification.
        base_metadata.update(
            {
                "source_class": THINKING_SOURCE_CLASS,
                "thinking": True,
                # The class this row would carry if it were not thinking, as the watcher records it.
                "thinking_source_class": derive_source_class(
                    "", provenance_class=T3_PROVENANCE_CLASS, source=T3_SOURCE
                ),
            }
        )
    classified = ClassifiedContent(
        content=message.text,
        content_type=content_type,
        value=value,
        metadata=base_metadata,
    )
    chunks = chunk_content(classified)
    if not chunks:
        if is_thinking or not message.text.strip():
            return []
        chunks = [
            Chunk(
                content=message.text,
                content_type=content_type,
                value=value,
                metadata=base_metadata,
                char_count=len(message.text),
            )
        ]
    for index, chunk in enumerate(chunks):
        chunk.metadata = {
            **base_metadata,
            **chunk.metadata,
            "chunk_id": _chunk_id(thread, message, index),
        }
    return chunks


def ingest_t3(
    state_db_path: Path | str | None = None,
    *,
    db_path: Path | str | None = None,
    health_path: Path | str | None = DEFAULT_T3_HEALTH_PATH,
    dry_run: bool = False,
    projection_version: int | None = None,
    bookmark_path: Path | str | None = None,
) -> T3IngestionResult:
    """Replay changed T3 messages, yielding covered text to the session layer.

    State defaults beside health; ``health_path=None`` disables implicit state.
    Dry runs report health without opening a destination or using replay state.
    """
    destination = Path(db_path).expanduser() if db_path is not None else None
    read_started = perf_counter()
    try:
        sources = resolve_t3_sources(state_db_path, projection_version, tolerate_legacy_failure=True)
    except BrainLayerAlarm as exc:
        failed_path = exc.context["state_db_path"]
        failed_reader = T3Reader(failed_path, health_path=health_path, projection_version=1)
        failed_reader._failures.append({"code": exc.code, "message": _scrubbed_error_text(exc)[:500]})
        failed_reader._write_health(alerting=True, alert_reasons=["source_selection_failure"])
        raise
    reader = T3Reader(sources[0][0], health_path=health_path, projection_version=sources[0][1])
    state_path = (
        Path(bookmark_path).expanduser()
        if bookmark_path is not None
        else (Path(health_path).expanduser().with_name("t3-bookmark.json") if health_path is not None else None)
    )
    if dry_run:
        state_path = None
    state = t3_bookmark.load(state_path) if state_path is not None else {}
    # A different destination needs a full backfill.
    target = str(destination.resolve()) if destination else "default"
    if state.get("target") != target:
        state = {}
    pending_ids = state.get("pending_chunks")
    pending_unknown = "pending_chunks" in state and not (
        isinstance(pending_ids, list)
        and pending_ids
        and all(isinstance(chunk_id, str) and chunk_id for chunk_id in pending_ids)
    )
    if pending_unknown:
        logger.warning("Invalid T3 pending_chunks; replaying the full window")
        pending_ids = None
    next_state = {"target": target, "sources": {}}
    reader._source_paths = [str(path) for path, _ in sources]
    # Side tables (T3 PR 3.1): which T3 thread a session belongs to. Absent until the
    # lead runs the reviewed migration; health says so instead of writing.
    side: dict[str, Any] = {"state": "dry_run"}
    unresolved: dict[str, set[str]] = {}
    if not dry_run:
        if destination is None:
            from ..paths import DEFAULT_DB_PATH

            destination = DEFAULT_DB_PATH
        try:
            side = {"state": _side_table_state(destination)}
            if side["state"] == "populated":
                from ..t3_thread_tables import unresolved_thread_ids

                unresolved = unresolved_thread_ids(destination)
        except (OSError, sqlite3.Error) as error:
            side = {"state": "unreadable", "error": _scrubbed_error_text(error)[:500]}
            reader._last_counts.update(bookmark_held="side_table_failure", t3_side_tables=side)
            reader._failures.append(
                {
                    "code": "t3_side_table_failure",
                    "message": "T3 thread side tables could not be read",
                    "error_type": type(error).__name__,
                    "error": side["error"],
                }
            )
            reader._write_health(alerting=True, alert_reasons=["side_table_failure"])
            raise
    catalog: dict[str, Any] = {}
    # Decide legacy reads before the V2 snapshot, so unchanged legacy sources
    # need neither payloads nor the complete V2 ownership set.
    fingerprints = {}
    for path, version in sources:
        if version == 1:
            try:
                fingerprints[path] = _legacy_fingerprint(path)
            except OSError as error:
                fingerprints[path] = error
    idle_legacy = {
        path
        for path, fingerprint in fingerprints.items()
        if not isinstance(fingerprint, OSError)
        and _legacy_can_skip(state.get("sources", {}).get(str(path.resolve()), {}), fingerprint, destination)
    }
    reader._include_message_identities = any(
        path not in idle_legacy and not isinstance(fingerprint, OSError) for path, fingerprint in fingerprints.items()
    )
    threads = []
    seen_messages = set()
    source_alerts = []
    resume_pending = True
    source_windows = {}
    # Read every selected source before indexing. Newer projections win shared IDs.
    for path, version in sources:
        source_reader = (
            reader
            if path == reader.state_db_path
            else T3Reader(path, health_path=health_path, projection_version=version)
        )
        source_reader._timings = reader._timings
        try:
            key = str(path.resolve())
            previous = state.get("sources", {}).get(key, {})
            if version == 2:
                source_reader._previous_bookmark = {} if pending_unknown else previous
                source_reader._has_pending_chunks = bool(pending_ids)
                if side["state"] in ("empty", "populated"):
                    if sum(v == 2 for _, v in sources) == 1:
                        source_reader._ownership_db = destination
                        source_reader._coverage_policy = _coverage_policy()
                        source_reader._coverage_keys = (
                            previous.get("coverage")
                            if previous.get("coverage_policy") == source_reader._coverage_policy
                            else None
                        )
                    source_reader._catalog_request = "all" if side["state"] == "empty" else "touched"
                    source_reader._catalog_retry_ids = unresolved.get(str(path), set())
            else:
                try:
                    fingerprint = fingerprints[path]
                    if isinstance(fingerprint, OSError):
                        raise fingerprint
                except OSError as error:
                    source_reader._fail(
                        "t3_reader_failed",
                        "T3 legacy source fingerprint could not be read",
                        {"state_db_path": str(path), "error_type": type(error).__name__},
                        error,
                    )
                if path in idle_legacy:
                    next_state["sources"][key] = previous
                    continue
                if "pending_chunks" in state:
                    if previous:
                        next_state["sources"][key] = previous
                else:
                    next_state["sources"][key] = fingerprint
            with _timed_phase(reader._timings, "read_ms"):
                source_threads = source_reader.read_threads(report_success=False)
            if hasattr(source_reader, "_next_bookmark"):
                source_windows[key] = source_reader._bookmark_info
                next_state["sources"][key] = source_reader._next_bookmark
                resume_pending &= source_reader._next_bookmark.pop("resume_pending")
            if hasattr(source_reader, "_catalog"):
                # Newer projections win shared thread ids, as they do for messages.
                for entry in source_reader._catalog:
                    catalog.setdefault(entry.thread_id, entry)
                for name, value in source_reader._catalog_info.items():
                    if isinstance(value, bool):
                        side[name] = side.get(name, True) and value
                    elif isinstance(value, int):
                        side[name] = side.get(name, 0) + value
                    else:
                        side[name] = "all" if "all" in (side.get(name), value) else value
        except BrainLayerAlarm:
            if state_db_path is not None or path == reader.state_db_path or reader.projection_version != 2:
                raise
            source_alerts.append("legacy_source_failure")
            reader._failures.extend({**failure, "state_db_path": str(path)} for failure in source_reader._failures)
            continue
        for thread in source_threads:
            messages = []
            for message in thread.messages:
                identity = (thread.thread_id, message.message_id)
                if identity not in seen_messages:
                    seen_messages.add(identity)
                    messages.append(message)
            threads.append((path, replace(thread, messages=tuple(messages))))
        seen_messages.update(getattr(source_reader, "_message_identities", ()))
    reader._timings["read_ms"] = (perf_counter() - read_started) * 1000 - getattr(reader, "_ownership_ms", 0)
    result = T3IngestionResult(
        **getattr(reader, "_bookmark_info", {}),
        threads_seen=len({thread.thread_id for _, thread in threads}),
        threads_ingested=len({thread.thread_id for _, thread in threads}),
        messages_seen=sum(len(thread.messages) for _, thread in threads),
        duplicates_accepted=len({thread.thread_id for _, thread in threads if thread.mirrored}),
    )
    chunks = []
    batches = {}
    facts = reader._facts if hasattr(reader, "_facts") else _ownership(destination, catalog.values(), side)
    # Only a complete, successfully committed read can establish coverage.
    # Pruning, frozen replay and multiple V2 sources cannot certify skipped rows.
    if (
        hasattr(reader, "_ownership_db")
        and hasattr(reader, "_next_bookmark")
        and reader._bookmark_info["mode"] != "bounded"
        and not pending_ids
        and "pending_to" not in reader._previous_bookmark
    ):
        previous_keys = reader._coverage_keys
        keys = (
            dict(previous_keys)
            if result.mode == "incremental" and side["state"] == "populated" and isinstance(previous_keys, dict)
            else {}
        )
        for path, thread in threads:
            if path == reader.state_db_path:
                fact = facts.get(thread.thread_id)
                keys[thread.thread_id] = fact.fingerprint if fact else "t3"
        reader._next_bookmark["coverage_policy"] = reader._coverage_policy
        reader._next_bookmark["coverage"] = keys
    held_threads_by_source = {}
    with _timed_phase(reader._timings, "chunk_ms"):
        for path, thread in threads:
            for message in thread.messages:
                if message.role not in {"user", "assistant"}:
                    result.messages_skipped["unsupported_role"] = result.messages_skipped.get("unsupported_role", 0) + 1
                    continue
                decision = "t3"
                if thread.thread_id in facts:
                    from .t3_ownership import message_owner

                    decision = message_owner(message, facts[thread.thread_id])
                    result.ownership[decision] = result.ownership.get(decision, 0) + 1
                    if decision == "held":
                        held_threads_by_source.setdefault(str(path.resolve()), set()).add(thread.thread_id)
                    if decision in ("covered", "held", "dropped"):
                        continue
                message_chunks = _message_chunks(thread, message)
                if decision == "session_late":
                    for chunk in message_chunks:
                        chunk.metadata["t3_owner_reason"] = "session_late"
                if not message_chunks:
                    reason = (
                        "short_thinking" if _is_thinking_message(message) and message.text.strip() else "empty_text"
                    )
                    result.messages_skipped[reason] = result.messages_skipped.get(reason, 0) + 1
                    continue
                result.messages_ingested += 1
                chunks.extend(message_chunks)
                batches.setdefault(path, []).extend(message_chunks)
    result.chunks_planned = len(chunks)
    for key, candidate in next_state["sources"].items():
        if "last_sequence" in candidate:
            candidate["held_threads"] = sorted(held_threads_by_source.get(key, ()))
    if chunks and not dry_run:
        if destination is None:
            from ..paths import DEFAULT_DB_PATH

            destination = DEFAULT_DB_PATH
        budget = _IndexBudget(
            remaining=DEFAULT_T3_MAX_CHANGED_CHUNKS,
            oldest_first=hasattr(reader, "_next_bookmark"),
            timings=reader._timings,
        )
        if (
            pending_ids
            and resume_pending
            and not any(source.get("held_threads") for source in state.get("sources", {}).values())
        ):
            budget.pending_ids = set(pending_ids)
        try:
            for path, batch in batches.items():
                result.chunks_indexed += _index_chunks(
                    batch, source_file=str(path), project=None, db_path=destination, budget=budget
                )
            result.chunks_deferred = budget.deferred
            result.chunks_refused = budget.refused
            if result.chunks_indexed:
                result.embed_deferred_to = T3_EMBED_DEFERRED_TO
        except BaseException as exc:
            # Preserve failure/cancellation semantics and any committed rows for stable-ID replay.
            # A successful projection read must not remain the final health result of a failed import.
            reader._last_counts["chunks_planned"] = result.chunks_planned
            reader._last_counts["chunks_refused"] = budget.refused
            reader._last_counts.update(getattr(reader, "_bookmark_info", {}))
            reader._last_counts["bookmark_held"] = "indexing_failure"
            reader._failures.append(
                {
                    "code": "t3_indexing_failure",
                    "message": "T3 chunk indexing did not complete",
                    "error_type": type(exc).__name__,
                    # Scrub before truncating: a cut token can keep a leaking prefix too short to match.
                    "error": _scrubbed_error_text(exc)[:500],
                }
            )
            from ..vector_store import WriterInUseError

            reason = "writer_busy" if isinstance(exc, WriterInUseError) else "indexing_failure"
            reader._write_health(alerting=True, alert_reasons=source_alerts + [reason])
            raise
    if catalog and side["state"] in ("empty", "populated"):
        # Committed before any bookmark save: a failure here holds the bookmark, so the
        # same threads are touched again next run. Chunks are untouched by this step.
        try:
            with _timed_phase(reader._timings, "side_table_ms"):
                side.update(_write_side_tables(destination, list(catalog.values())))
        except BaseException as exc:
            import apsw

            from ..vector_store import WriterInUseError

            side["error"] = _scrubbed_error_text(exc)[:500]
            reader._last_counts.update(getattr(reader, "_bookmark_info", {}))
            reader._last_counts["bookmark_held"] = "side_table_failure"
            reader._last_counts["t3_side_tables"] = side
            reader._failures.append(
                {
                    "code": "t3_side_table_failure",
                    "message": "T3 thread side tables were not written",
                    "error_type": type(exc).__name__,
                    "error": side["error"],
                }
            )
            busy = isinstance(exc, (WriterInUseError, apsw.BusyError))
            reader._write_health(
                alerting=True, alert_reasons=source_alerts + ["writer_busy" if busy else "side_table_failure"]
            )
            raise
    result.side_tables = side
    result.bookmark_held = (
        "chunks_deferred"
        if result.chunks_deferred
        else (
            "source_failure"
            if source_alerts
            else (
                "event_log_unavailable"
                if reader.projection_version == 2 and not hasattr(reader, "_next_bookmark")
                else None
            )
        )
    )
    if result.chunks_deferred and state_path is not None and hasattr(reader, "_next_bookmark"):
        deferred_state = {
            "target": target,
            "sources": dict(state.get("sources", {})),
            "pending_chunks": sorted(budget.deferred_ids),
        }
        for key, ids in held_threads_by_source.items():
            deferred_state["sources"].setdefault(key, {})["held_threads"] = sorted(ids)
        for path, version in sources:
            key = str(path.resolve())
            candidate = next_state["sources"].get(key)
            if version == 2 and candidate:
                deferred_state["sources"][key] = {
                    **candidate,
                    # Only an incremental window can replay from the old sequence.
                    # Full safety scans must keep reloading all pending threads.
                    "last_sequence": (
                        source_windows[key]["bookmark_from"] if source_windows[key]["mode"] == "incremental" else None
                    ),
                    # The held sequence and timestamp must describe the same start.
                    "occurred_at": (
                        state.get("sources", {}).get(key, {}).get("occurred_at")
                        if source_windows[key]["mode"] == "incremental"
                        else None
                    ),
                    "pending_to": candidate["last_sequence"],
                }
        t3_bookmark.save(state_path, deferred_state)
    if state_path is not None and result.bookmark_held is None:
        # A pending replay may have indexed only a subset. Keep its previous fingerprint.
        if "pending_chunks" not in state:
            for path in fingerprints.keys() - idle_legacy:
                newest = sorted(batches.get(path, ()), key=_newest_chunk_key, reverse=True)
                last = _first_stored_id(destination, (c.metadata["chunk_id"] for c in newest)) if newest else None
                next_state["sources"][str(path.resolve())]["last_stored_id"] = last
        try:
            t3_bookmark.save(state_path, next_state)
        except OSError as error:
            reader._last_counts["bookmark_held"] = "state_write_failure"
            reader._fail("t3_bookmark_failed", "T3 replay state could not be saved", {}, error)
    elif state_path is None:
        result.bookmark_held = "state_disabled"
    for phase, elapsed in reader._timings.items():
        setattr(result, phase, elapsed)
    if reader.health_path is not None:
        reader._last_counts.update(
            {
                "threads_seen": result.threads_seen,
                "mode": result.mode,
                "events_read": result.events_read,
                "bookmark_from": result.bookmark_from,
                "bookmark_to": result.bookmark_to,
                "bookmark_held": result.bookmark_held,
                "messages_seen": result.messages_seen,
                "threads_ingested": result.threads_ingested,
                "messages_ingested": result.messages_ingested,
                "chunks_planned": result.chunks_planned,
                "chunks_indexed": result.chunks_indexed,
                "chunks_deferred": result.chunks_deferred,
                "chunks_refused": result.chunks_refused,
                "embed_deferred_to": result.embed_deferred_to,
                "duplicates_accepted": result.duplicates_accepted,
                "messages_skipped": sum(result.messages_skipped.values()),
                "t3_side_tables": side,
                "t3_ownership": result.ownership,
            }
        )
        reader._write_health(alerting=bool(source_alerts), alert_reasons=source_alerts)
    return result
