"""Bridge between JSONLWatcher and BrainLayer's indexing pipeline.

Processes raw JSONL lines through pre-filter → classify → chunk → post-filter → insert.
Chunks are immediately searchable via FTS5; embeddings are backfilled by enrichment.

Filtering layers:
  1. Pre-classify: skip noise entry types, system-reminders, short messages
  2. classify_content: existing pipeline (skip tool JSON, acknowledgments, etc.)
  3. chunk_content: min-length by content type (80 for assistant, 15 for user)
  4. Post-chunk: strip system-reminder injections from content, skip file deletion diffs

Thinking (reasoning) blocks take a parallel path: classify_thinking applies the same
assistant-text gates, layers 3-4 run unchanged, and the chunk is stored with the hidden
``agent-thinking`` source class (Etan, 2026-11-17, choice A: stored, opt-in search only).
"""

import hashlib
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import apsw

from .agent_provenance import (
    THINKING_SOURCE_CLASS,
    ProvenanceDecision,
    classify_provenance,
    effective_visibility,
    is_hidden_source_class,
)
from .agy_attribution import STATE_FILE_NAME, AgyAttributionGate
from .alarm import BrainLayerAlarm
from .chunk_origin import detect_chunk_origin
from .chunk_write import insert_canonical_chunk, sqlite_text
from .claude_paths import extract_claude_conversation_id as _extract_claude_conversation_id
from .content_class import classify_content_class
from .dedupe import (
    TurnSession,
    find_duplicate,
    merge_duplicate_chunk,
    merge_existing_chunk_seen,
    normalized_exact_hash,
    resolve_watcher_id,
)
from .ingest_guard import recursive_mcp_output_reason
from .note_project import encoded_project, folder_epoch, repository_project, session_folder
from .number_mask import mask_for_storage, masked_fields
from .paths import get_db_path
from .pipeline.chunk import Chunk, chunk_content, line_spans
from .pipeline.classify import (
    ClassifiedContent,
    ContentType,
    ContentValue,
    _extract_entry_metadata,
    _extract_task_notification_result,
    _should_keep_assistant_text,
    classify_content,
    classify_thinking,
)
from .pipeline.correction_detection import build_correction_tags, owner_projection
from .pipeline.secret_scrub import scrub_secrets
from .queue_io import (
    ArchiveCheckpointHeldError,
    PublishedQueueSyncError,
    WatcherQueuePublishError,
    confirm_watcher_publication,
    enqueue_watcher_chunk,
    enqueue_watcher_chunks,
)
from .queued_messages import queued_user_text
from .t3_provenance import (
    T3_LINKAGE_HOLD_KEY,
    T3_UNLINKED,
    t3_app_codex_session_ids,
    t3_linkage_hold_started_at,
    t3_linkage_hold_window_s,
)
from .t3_sources import resolve_t3_sources
from .vector_store import VectorStore
from .writer_telemetry import IngestMetrics

logger = logging.getLogger(__name__)

# ── Pre-classify filters ─────────────────────────────────────────────────────

# Entry types to skip entirely (before classify_content sees them)
SKIP_ENTRY_TYPES = frozenset(
    {
        "progress",
        "file-history-snapshot",
        "pr-link",
        "last-prompt",
        "system",
    }
)

# Allowed entry types (whitelist approach — anything not listed is skipped)
ALLOWED_ENTRY_TYPES = frozenset(
    {
        "user",
        "assistant",
        "whatsapp_message",
        "queue-operation",
    }
)

# Minimum raw content length before even attempting classification
MIN_RAW_CONTENT_LENGTH = 20

# Regex for system-reminder blocks injected by hooks
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)

# Regex for pure file deletion diffs (- lines only, no + lines)
_NATIVE_SESSION_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def _realtime_chunk_id(file_stem: str, project: str | None, content_hash: str) -> str:
    """Return the watcher chunk id for one chunk of one source file.

    Native Claude Code session files are named by UUID, so the legacy
    ``rt-{stem[:8]}-{hash}`` key stays unchanged for them and every stored row
    keeps its primary key. Any other stem (``cse-…``, ``rollout-…``, cloud
    exports) shares a fixed prefix, so the legacy key forced identical text
    from unrelated sessions and projects onto one row. Those get a versioned
    key over the full stem and the normalized project. Same-project content
    dedupe is left to ``find_duplicate``, which is already project-scoped.
    """
    if _NATIVE_SESSION_UUID_RE.match(file_stem):
        return f"rt-{file_stem[:8]}-{content_hash}"
    source_key = hashlib.sha256(f"rt2\0{(project or '').strip().lower()}\0{file_stem}".encode()).hexdigest()[:12]
    return f"rt2-{source_key}-{content_hash}"


_PURE_DELETION_DIFF_RE = re.compile(r"^```(?:diff)?\n(?:-[^\n]*\n)+```$", re.MULTILINE)


class FlushWatermarks(dict[str, int]):
    """Confirmed per-source offsets plus entries that require a later retry."""

    def __init__(
        self,
        *args: Any,
        inserted: int = 0,
        skipped: int = 0,
        fallbacks: int = 0,
        deferred_entries: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.inserted = inserted
        self.skipped = skipped
        self.fallbacks = fallbacks
        self.deferred_entries = list(deferred_entries or [])

    def __eq__(self, other: object) -> bool:
        if isinstance(other, int):
            return self.inserted == other
        return super().__eq__(other)


def _nonnegative_float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _strip_system_reminders(text: str) -> str:
    """Remove system-reminder XML blocks from text content."""
    return _SYSTEM_REMINDER_RE.sub("", text).strip()


def _is_pure_deletion_diff(text: str) -> bool:
    """Check if text is just a file deletion diff with no added context."""
    lines = text.strip().splitlines()
    # A Markdown rule and bullet list are not a patch. Require paired file
    # headers and a hunk before accepting any removed lines.
    in_hunk = False
    saw_headers = False
    removals = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            saw_headers = True
            in_hunk = False
            i += 2
            continue
        if saw_headers and re.fullmatch(r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@.*", line):
            in_hunk = True
        elif in_hunk and line.startswith("-"):
            removals += 1
        elif in_hunk and line == "\\ No newline at end of file":
            pass
        elif line.startswith(("diff --git ", "index ", "deleted file mode ")):
            in_hunk = False
        else:
            return False
        i += 1
    return saw_headers and removals > 0


def _extract_raw_text(entry: dict) -> str:
    """Extract the raw text content from any JSONL entry type."""
    entry_type = entry.get("type", "")
    if entry_type == "queue-operation":
        return queued_user_text(entry) or ""
    if entry_type not in ("user", "assistant"):
        return ""
    msg = entry.get("message")
    raw = msg if isinstance(msg, str) else (msg.get("content") if isinstance(msg, dict) else None)
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return ""
    return " ".join(
        block["text"]
        for block in raw
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )


def _plain_turn(entry: dict) -> ClassifiedContent | None:
    """Recover visible text only. Tool payloads and private reasoning stay separate."""
    text = _extract_raw_text(entry)
    if not text.strip():
        return None
    metadata = _extract_entry_metadata(entry)
    if entry["type"] == "queue-operation":
        metadata.update(sender="user", queued=True, entry_type="queue-operation")
    assistant = entry["type"] == "assistant"
    if text.lstrip().startswith("<task-notification"):
        result = _extract_task_notification_result(text)
        if not result or not _should_keep_assistant_text(result):
            return None
        text = result
        assistant = True
        metadata.update(sender="assistant", role_source="task_notification_result")
    return ClassifiedContent(
        text,
        ContentType.ASSISTANT_TEXT if assistant else ContentType.USER_MESSAGE,
        ContentValue.MEDIUM if assistant else ContentValue.HIGH,
        metadata,
    )


def _plain_chunks(item: ClassifiedContent | None, stage: str, error: Exception) -> list[Chunk]:
    if item is None:
        return []
    reason = {"stage": stage, "error_type": type(error).__name__}
    metadata = {**item.metadata, "plain_text_fallback": reason}
    return [
        Chunk(item.content[left:right], item.content_type, item.value, metadata, right - left, (left, right))
        for left, right in line_spans(item.content)
    ]


def should_skip_entry(entry: dict, *, source_file: str | None = None) -> str | None:
    """Pre-classify filter. Returns skip reason or None to keep.

    This runs BEFORE classify_content to reject obvious noise early.
    """
    entry_type = entry.get("type", "")

    # Whitelist: only process known content types
    if entry_type not in ALLOWED_ENTRY_TYPES:
        return f"type:{entry_type}"

    # Extract raw text for content checks
    raw_text = _extract_raw_text(entry)

    # Skip very short content
    if len(raw_text.strip()) < MIN_RAW_CONTENT_LENGTH:
        return "too_short"

    resolved_source_file = source_file or entry.get("_source_file")
    if recursive_mcp_output_reason(raw_text, source_file=resolved_source_file, reject_precompact=True):
        return "recursive_mcp_output"

    # Skip if content is mostly system-reminder injection
    cleaned = _strip_system_reminders(raw_text)
    if len(cleaned.strip()) < MIN_RAW_CONTENT_LENGTH:
        return "system_reminder_only"

    return None


def should_skip_chunk_content(
    content: str,
    *,
    chunk_id: str | None = None,
    source_file: str | None = None,
    joined_correction: bool = False,
) -> str | None:
    """Post-chunk filter. Returns skip reason or None to keep."""
    # Strip system-reminders from the final content
    cleaned = _strip_system_reminders(content)
    if not joined_correction and len(cleaned.strip()) < MIN_RAW_CONTENT_LENGTH:
        return "system_reminder_residue"

    if recursive_mcp_output_reason(cleaned, chunk_id=chunk_id, source_file=source_file, reject_precompact=True):
        return "recursive_mcp_output"

    # Skip pure file deletion diffs
    if _is_pure_deletion_diff(cleaned):
        return "pure_deletion_diff"

    return None


# ── Project extraction ───────────────────────────────────────────────────────

_PROJECT_CACHE: dict[str, str] = {}


def _normalize_project_name(raw: str) -> str:
    """Convert encoded project path to human-readable name."""
    if raw in _PROJECT_CACHE:
        return _PROJECT_CACHE[raw]

    if raw.startswith("-Users-") or raw.startswith("-home-"):
        parts = raw.split("-")
        markers = {"Gits", "Desktop", "projects", "config"}
        last_marker_idx = -1
        for i, part in enumerate(parts):
            if part in markers:
                last_marker_idx = i

        if last_marker_idx >= 0 and last_marker_idx < len(parts) - 1:
            repo_parts = [p for p in parts[last_marker_idx + 1 :] if p]
            name = "-".join(repo_parts) if repo_parts else raw
        else:
            name = raw
    else:
        name = raw

    _PROJECT_CACHE[raw] = name
    return name


def workspace_folder(entry: dict[str, Any] | None) -> tuple[str, str] | None:
    """Select the explicit workspace path and legacy label in watcher priority order."""
    if not isinstance(entry, dict):
        return None

    candidates = [entry]
    for key in ("payload", "metadata"):
        value = entry.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    for candidate in candidates:
        for key in ("cwd", "workspace", "workdir"):
            value = candidate.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            name = _normalize_project_name(Path(value).name)
            if name and not name.isdigit():
                return value, name
    return None


def _workspace_projects(entry: dict[str, Any] | None) -> tuple[str, str] | None:
    if workspace := workspace_folder(entry):
        value, name = workspace
        return repository_project(value) or name, name
    return None


def _extract_project_from_source(source_file: str, entry: dict[str, Any] | None = None) -> str | None:
    """Extract a project only from workspace metadata or Claude's project path.

    Codex, Cursor, and Gemini paths are date-partitioned and therefore cannot
    safely provide a project name. Claude Code encodes the workspace explicitly
    in its `projects/<workspace>` path, which remains a trusted fallback.
    """
    p = Path(source_file)
    parts = p.parts
    if "projects" in parts:
        project_index = parts.index("projects") + 1
        if project_index < len(parts):
            project = _normalize_project_name(parts[project_index])
            if not project.isdigit():
                return project
    projects = _workspace_projects(entry)
    return projects[0] if projects else None


def _session_projects(source_file: str) -> tuple[str, str] | None:
    """Return the write scope and the original ID scope in one metadata pass."""
    legacy = _extract_project_from_source(source_file)
    if legacy:
        parts = Path(source_file).parts
        folder = parts[parts.index("projects") + 1]
        if not folder.startswith(("-", "Users-", "home-")):
            return legacy, legacy
    try:
        with Path(source_file).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if legacy and '"cwd"' not in line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if legacy:
                    start = session_folder(folder, entry.get("cwd")) if isinstance(entry, dict) else None
                    if start:
                        return repository_project(start) or legacy, legacy
                elif projects := _workspace_projects(entry):
                    return projects
    except OSError:
        pass
    if legacy:
        return encoded_project(folder) or legacy, legacy
    return None


def _extract_project_from_session_file(source_file: str) -> str | None:
    """String interface for the numeric-project repair script."""
    projects = _session_projects(source_file)
    return projects[0] if projects else None


def _session_file_stem(source_file: str) -> str:
    """The per-session name of a transcript: its stem, or its conversation dir for agy.

    Every Antigravity (agy) transcript is `brain/<conversation>/.system_generated/logs/transcript_full.jsonl`,
    so its stem names no session; the conversation dir does.
    """
    path = Path(source_file)
    if len(path.parts) >= 4 and path.parts[-3] == ".system_generated" and path.parts[-2] == "logs":
        return path.parts[-4]
    return path.stem


def _source_file_fingerprint(source_file: str) -> tuple[int, int] | None:
    """Return a version token for retrying an unresolved session file."""
    try:
        stat = Path(source_file).stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _source_file_identity(source_file: str) -> tuple[int, int, int] | None:
    """Return enough state to detect replacement or rewind without invalidating on append."""
    try:
        stat = Path(source_file).stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size


def _content_class_for_visibility(base_content_class: str, visibility: str) -> str:
    if visibility == "default":
        return base_content_class
    if visibility == "operational":
        return "operational"
    return "cold"


def _archive_reconciliation_stored(
    db_path,
    chunk_id,
    content,
    created_at,
    project,
    content_type,
    *,
    hidden=None,
    held_conn=None,
    alias_project=None,
    turn_session=None,
):
    """A reread of acknowledged archive bytes is not another sighting.

    ``held_conn`` is the caller's own open connection to ``db_path``, if it has one. It must be
    used then: ``sqlite3`` and ``apsw`` are two SQLite libraries that do not know of each other's
    locks, so closing a ``sqlite3`` connection here would drop the ``apsw`` writer's. A connection
    left in a transaction also shows its own uncommitted rows, so nothing is looked up through it.
    """
    import sqlite3
    from contextlib import closing, nullcontext

    if held_conn is not None and held_conn.in_transaction:
        raise ArchiveCheckpointHeldError("archive reconciliation found an unfinished transaction; checkpoint held")
    try:
        with (
            nullcontext(held_conn)
            if held_conn is not None
            else closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True))
        ) as db:
            chunk_id = resolve_watcher_id(db, chunk_id, content, readonly=True)
            if db.execute("SELECT 1 FROM chunks WHERE id = ?", (chunk_id,)).fetchone():
                return True
            return (
                find_duplicate(
                    db,
                    chunk_id=chunk_id,
                    content=content,
                    created_at=created_at,
                    project=project,
                    content_type=content_type,
                    hidden=hidden,
                    alias_project=alias_project,
                    turn_session=turn_session,
                    exclude_sources=("t3",),
                )[0]
                is not None
            )
    except (sqlite3.Error, apsw.Error) as error:
        raise ArchiveCheckpointHeldError("archive reconciliation lookup failed; checkpoint held") from error


# ── Flush callback ───────────────────────────────────────────────────────────


def create_flush_callback(
    db_path: Path | None = None, *, arbitrated: bool | None = None, preview_chunks: list[dict] | None = None
) -> callable:
    """Create an on_flush callback that processes JSONL lines into BrainLayer.

    Returns a callable that takes a list[dict] of raw JSONL entries and
    inserts them as chunks into the database (deferred embedding).
    """
    if preview_chunks is not None:
        arbitrated = True
    if arbitrated is None:
        arbitrated = os.environ.get("BRAINLAYER_ARBITRATED") == "1"
    store = None if arbitrated else VectorStore(db_path or get_db_path())
    liveness_schema_ready = False
    source_projects: dict[str, tuple[str, str]] = {}
    project_epoch = folder_epoch()
    resolved_source_identities: dict[str, tuple[int, int, int]] = {}
    unresolved_source_versions: dict[str, tuple[int, int] | None] = {}
    agy_gate = AgyAttributionGate(Path(db_path or get_db_path()).expanduser().parent / STATE_FILE_NAME)
    t3_linkage_released: set[str] = set()  # sources whose hold expired, logged once per process

    def ensure_direct_liveness_schema() -> None:
        if liveness_schema_ready or store is None:
            return
        from .drain import _ensure_watcher_liveness_schema

        _ensure_watcher_liveness_schema(store.conn)

    def mark_direct_liveness_schema_ready() -> None:
        nonlocal liveness_schema_ready
        liveness_schema_ready = True

    def record_direct_liveness(chunk_id: str, ingested_at: int) -> None:
        if store is None:
            return
        from .drain import _record_watcher_liveness

        _record_watcher_liveness(store.conn, chunk_id, ingested_at)

    pending_publication: tuple[tuple[dict, ...], PublishedQueueSyncError, FlushWatermarks, set[str]] | None = None

    def record_flush(watermarks: FlushWatermarks, source_files: set[str], latency_ms: float) -> None:
        if watermarks.inserted > 0:
            logger.info(
                "Flushed %d chunks (%d skipped) in %.1fms",
                watermarks.inserted,
                watermarks.skipped,
                latency_ms,
            )
        try:
            from .telemetry import emit_watcher_flush

            emit_watcher_flush(
                chunks_indexed=watermarks.inserted,
                chunks_skipped=watermarks.skipped,
                latency_ms=latency_ms,
                source_files=list(source_files),
            )
        except Exception:
            pass

    def flush_to_db(entries: list[dict[str, Any]]) -> FlushWatermarks:
        """Process raw JSONL entries through pipeline and insert into DB."""
        import time as _time

        nonlocal pending_publication, project_epoch
        if project_epoch != (current_epoch := folder_epoch()):
            # A previously unknown encoded folder may now have a unique local match.
            source_projects.clear()
            resolved_source_identities.clear()
            project_epoch = current_epoch
        flush_start = _time.monotonic()
        metrics = IngestMetrics("watcher", "realtime", entries)
        if pending_publication is not None:
            inputs, receipt, watermarks, source_files = pending_publication
            same_inputs = len(inputs) == len(entries) and all(a is b for a, b in zip(inputs, entries))
            if same_inputs and metrics.run("publish", confirm_watcher_publication, receipt):
                pending_publication = None
                record_flush(watermarks, source_files, (_time.monotonic() - flush_start) * 1000)
                metrics.finish("queued")
                return watermarks
            pending_publication = None
        t3_selection = os.environ.get("BRAINLAYER_T3_STATE_DB")
        t3_state_db = Path(t3_selection).expanduser() if t3_selection else None
        t3_linkage_resolved = True
        try:
            linked_t3_session_ids = (
                metrics.run("provenance", t3_app_codex_session_ids, t3_state_db)
                if any(path.exists() for path, _ in metrics.run("provenance", resolve_t3_sources, t3_state_db))
                or os.environ.get("BRAINLAYER_T3_PROJECTION_VERSION", "1") != "1"
                else set()
            )
        except BrainLayerAlarm:
            linked_t3_session_ids = set()
            t3_linkage_resolved = False
        cursor = None if store is None else store.conn.cursor()
        inserted = 0
        skipped = 0
        fallbacks = 0
        deferred_entries: list[dict[str, Any]] = []
        queued_chunks: list[dict[str, Any]] = []
        source_files_seen: set[str] = set()
        confirmed_offsets: dict[str, int] = {}
        t3_session_identity_cache: dict = {}
        t3_linkage_hold_window = t3_linkage_hold_window_s()
        t3_linkage_hold_starts: dict[str, float] = {}
        flush_wall_now = time.time()

        def confirm_entry(entry: dict[str, Any], source_file: str) -> None:
            raw_offset = entry.get("_line_end_offset")
            if isinstance(raw_offset, int):
                confirmed_offsets[source_file] = max(confirmed_offsets.get(source_file, 0), raw_offset)

        def enqueue_chunk(
            *,
            chunk_id: str,
            clean_content: str,
            metadata: dict[str, Any],
            source_file: str,
            project: str | None,
            content_type: str,
            value_type: str,
            created_at: str,
            conversation_id: str,
            source_end_offset: int | None,
            sender: Any,
            tags: str | None,
            chunk_origin: str | None,
            content_class: str,
            provenance_class: str,
            source_class: str | None,
        ) -> None:
            row = dict(
                chunk_id=chunk_id,
                content=clean_content,
                metadata=metadata,
                source_file=source_file,
                project=project,
                content_type=content_type,
                value_type=value_type,
                created_at=created_at,
                conversation_id=conversation_id,
                source_end_offset=source_end_offset,
                sender=sender,
                tags=json.loads(tags) if tags else None,
                chunk_origin=chunk_origin,
                content_class=content_class,
                provenance_class=provenance_class,
                source_class=source_class,
                **masked_fields("content"),
            )
            if id_project != project:
                row["alias_project"] = id_project
            if preview_chunks is not None:
                preview_chunks.append(row)
            elif arbitrated:
                queued_chunks.append(row)
            else:
                metrics.run("publish", enqueue_watcher_chunk, **row)

        for entry in entries:
            source_file = entry.get("_source_file", "unknown")
            source_files_seen.add(source_file)
            # Recomputed on every attempt: only an entry deferred THIS flush for T3 linkage carries it.
            entry.pop(T3_LINKAGE_HOLD_KEY, None)
            agy_index_now, agy_agent = agy_gate.resolve(source_file)
            if not agy_index_now:
                deferred_entries.append(entry)
                continue
            if not t3_linkage_resolved:
                source_only_provenance = classify_provenance(
                    source_file, t3_linked_session_ids=set(), t3_projection_version=1
                )
                if source_only_provenance.provenance_tag == "codex-session":
                    # Do not persist or confirm ambiguous Codex provenance; retain its payload for a later pass.
                    deferred_entries.append(entry)
                    continue
            try:
                provenance_decision = classify_provenance(
                    source_file,
                    t3_linked_session_ids=linked_t3_session_ids,
                    t3_session_identity_cache=t3_session_identity_cache,
                    t3_session_header=entry.get("_codex_header"),
                    agy_agent=agy_agent,
                )
            except BrainLayerAlarm as alarm_event:
                if alarm_event.code != "t3_runtime_linkage_pending":
                    deferred_entries.append(entry)
                    continue
                # A T3-origin session T3 has not linked. Hold it for the window, counted from the
                # session's own start; T3 links the sessions it adopts within seconds. Past the
                # window T3 never will (it keeps one Codex session per thread), so index it, labelled
                # t3-unlinked, and confirm it: a hold must never become a permanent gap or a stall.
                if source_file not in t3_linkage_hold_starts:
                    t3_linkage_hold_starts[source_file] = t3_linkage_hold_started_at(
                        source_file, session_header=entry.get("_codex_header"), cache=t3_session_identity_cache
                    )
                hold_started_at = t3_linkage_hold_starts[source_file]
                if flush_wall_now - hold_started_at <= t3_linkage_hold_window:
                    entry[T3_LINKAGE_HOLD_KEY] = hold_started_at
                    deferred_entries.append(entry)
                    continue
                if source_file not in t3_linkage_released:
                    t3_linkage_released.add(source_file)
                    logger.warning(
                        "T3 linkage hold expired after %.0f s for %s; indexing it as %s",
                        flush_wall_now - hold_started_at,
                        source_file,
                        T3_UNLINKED,
                    )
                provenance_decision = ProvenanceDecision(
                    T3_UNLINKED, "KEEP", "T3-origin Codex session never linked within the hold window", "cli-agent"
                )
            projects = source_projects.get(source_file)
            if projects is None and entry.get("_compressed_archive"):
                projects = _workspace_projects(entry)
            source_identity = _source_file_identity(source_file)
            cached_identity = resolved_source_identities.get(source_file)
            if projects is not None and source_identity is not None and cached_identity is not None:
                if source_identity[:2] != cached_identity[:2] or source_identity[2] < cached_identity[2]:
                    source_projects.pop(source_file, None)
                    resolved_source_identities.pop(source_file, None)
                    projects = None
                else:
                    resolved_source_identities[source_file] = source_identity
            if projects is None:
                source_version = _source_file_fingerprint(source_file)
                if (
                    source_file not in unresolved_source_versions
                    or unresolved_source_versions[source_file] != source_version
                ):
                    projects = metrics.run("provenance", _session_projects, source_file)
                    if projects is not None:
                        source_projects[source_file] = projects
                        if source_identity is not None:
                            resolved_source_identities[source_file] = source_identity
                        unresolved_source_versions.pop(source_file, None)
                    else:
                        unresolved_source_versions[source_file] = source_version
            project, id_project = projects or (None, None)
            claude_conversation_id = metrics.run("provenance", _extract_claude_conversation_id, source_file)

            # Never flatten private reasoning into the visible turn. If its classifier
            # fails we cannot establish that boundary, so retain the entry for retry.
            thinking = metrics.run("classify", classify_thinking, entry)
            classified = None
            chunks = []
            if not should_skip_entry(entry, source_file=source_file):
                try:
                    classified = metrics.run("classify", classify_content, entry)
                except Exception as exc:
                    classified = _plain_turn(entry)
                    chunks.extend(_plain_chunks(classified, "classify", exc))

            if classified is None and thinking is None:
                skipped += 1
                confirm_entry(entry, source_file)
                continue

            # A failed classification already supplied the visible pieces.
            for item in (None if chunks else classified, thinking):
                if item is None:
                    continue
                try:
                    pieces = list(metrics.run("chunk", chunk_content, item))
                except Exception as exc:
                    plain = item if item is thinking else _plain_turn(entry)
                    if item is classified:
                        classified = plain
                    pieces = _plain_chunks(plain, "chunk", exc)
                chunks.extend(pieces)

            entry_confirmed = True

            owner = None
            joined_reply = False
            if classified is not None and classified.content_type == ContentType.USER_MESSAGE:
                projected = owner_projection(classified.content)
                if projected != classified.content:
                    owner = projected
                    # A real sender switch disappears in the projection. A quoted
                    # marker in user prose or a reminder must not relax the limit.
                    marker = "User message:"
                    if marker in classified.content:
                        joined_reply = _strip_system_reminders(classified.content).count(marker) > owner.count(marker)
            for chunk in chunks:
                clean_content = _strip_system_reminders(chunk.content)
                secret_scrub_result = metrics.run("scrub", scrub_secrets, clean_content)
                # Before the hash that names the row, so a masked re-read is the same row.
                clean_content = sqlite_text(mask_for_storage(secret_scrub_result.text))
                content_hash = normalized_exact_hash(clean_content)[:16]
                file_stem = _session_file_stem(source_file)
                chunk_id = _realtime_chunk_id(file_stem, id_project, content_hash)
                # Distinct origin IDs let the existing exact dedupe retain an alias in
                # either arrival order, while the canonical content stays a single row.
                # queued=true means first seen in the queue, not never delivered:
                # a later delivered user entry aliases to this canonical enqueue time.
                # Withdrawn (popAll) drafts stay stored as the words typed at that time.
                if chunk.metadata.get("queued"):
                    chunk_id += "-queued"

                # A joined reply can occupy a whole short piece ("User message:\nStop.").
                # Only a correction in the owner's part can exempt it from the length check.
                tags = None
                if chunk.content_type == ContentType.USER_MESSAGE:
                    correction_text = clean_content
                    if owner is not None:
                        # Slice before cleaning. Redactions and sentence joins change length.
                        left, right = chunk.source_span or (0, len(owner))
                        visible = _strip_system_reminders(owner[left:right])
                        correction_text = sqlite_text(mask_for_storage(scrub_secrets(visible).text)) if visible else ""
                    correction_tags = build_correction_tags(correction_text, owner_only=owner is not None)
                    if correction_tags:
                        tags = json.dumps(correction_tags)

                # Layer 4: Post-chunk content filter
                skip_reason = should_skip_chunk_content(
                    clean_content,
                    chunk_id=chunk_id,
                    source_file=source_file,
                    joined_correction=joined_reply and tags is not None,
                )
                if skip_reason:
                    skipped += 1
                    continue

                created_at = entry.get("timestamp")
                if not created_at:
                    created_at = datetime.now(timezone.utc).isoformat()

                conversation_id = chunk.metadata.get("session_id") or file_stem
                metadata = dict(chunk.metadata)
                # #655: Codex names its author model per turn, outside the message; the
                # watcher stamps it on the entry. Only an attributed chunk says where from.
                if metadata.get("model") and entry.get("_author_model_source"):
                    metadata["model_source"] = entry["_author_model_source"]
                if entry.get("_author_model_provider"):
                    metadata["model_provider"] = entry["_author_model_provider"]
                if entry.get("codex_native_session_id") is not None:
                    metadata["codex_native_session_id"] = entry["codex_native_session_id"]
                observed = entry.get("_ingest_observed_at")
                if isinstance(observed, (int, float)):
                    metadata["ingest_observed_at"] = observed
                if secret_scrub_result.redactions:
                    metadata["secret_scrub_redactions"] = sorted(
                        {redaction.provider for redaction in secret_scrub_result.redactions}
                    )
                if secret_scrub_result.quarantine:
                    metadata["secret_scrub_quarantine_count"] = len(secret_scrub_result.quarantine)
                if claude_conversation_id:
                    metadata["claude_conversation_id"] = claude_conversation_id
                chunk_origin = detect_chunk_origin(clean_content)
                base_content_class = classify_content_class(
                    clean_content,
                    content_type=chunk.content_type.value,
                    tags=json.loads(tags) if tags else None,
                    source="realtime_watcher",
                    source_file=source_file,
                    project=project,
                )
                visibility = effective_visibility(provenance_decision, base_content_class)
                content_class = _content_class_for_visibility(base_content_class, visibility)
                provenance_class = provenance_decision.provenance_tag
                source_class = provenance_decision.source_class
                if source_class == "brain-worker":
                    skipped += 1
                    continue
                is_thinking = metadata.get("thinking") is True
                if is_thinking:
                    metadata["thinking_source_class"] = source_class
                    source_class = THINKING_SOURCE_CLASS
                metadata["provenance_tag"] = provenance_decision.provenance_tag
                metadata["provenance_search_policy"] = provenance_decision.search_policy
                metadata["provenance_effective_visibility"] = visibility
                metadata["source_class"] = source_class

                if entry.get("_archive_reconciliation") and preview_chunks is None:
                    try:
                        already_stored = _archive_reconciliation_stored(
                            db_path or get_db_path(),
                            chunk_id,
                            clean_content,
                            created_at,
                            project,
                            chunk.content_type.value,
                            hidden=is_hidden_source_class(source_class),
                            alias_project=id_project,
                            turn_session=TurnSession(conversation_id, metadata.get("codex_native_session_id")),
                            held_conn=store.conn if store is not None else None,
                        )
                    except ArchiveCheckpointHeldError as error:
                        error.source_file = source_file
                        raise
                    if already_stored:
                        skipped += 1
                        continue
                if "plain_text_fallback" in metadata:
                    fallbacks += 1
                if arbitrated:
                    try:
                        enqueue_chunk(
                            chunk_id=chunk_id,
                            clean_content=clean_content,
                            metadata=metadata,
                            source_file=source_file,
                            project=project,
                            content_type=chunk.content_type.value,
                            value_type=chunk.value.value,
                            created_at=created_at,
                            conversation_id=conversation_id,
                            source_end_offset=entry.get("_line_end_offset"),
                            sender=metadata.get("sender"),
                            tags=tags,
                            chunk_origin=chunk_origin,
                            content_class=content_class,
                            provenance_class=provenance_class,
                            source_class=source_class,
                        )
                    except Exception:
                        entry_confirmed = False
                        raise
                    inserted += 1
                else:
                    assert cursor is not None and store is not None
                    deadline_s = _nonnegative_float_env("BRAINLAYER_WATCHER_WRITE_DEADLINE_S", 15.0)
                    deadline = time.monotonic() + deadline_s
                    source_end_offset = entry.get("_line_end_offset")
                    if not isinstance(source_end_offset, int):
                        source_end_offset = None
                    source_position_recorded_at = float(time.time()) if source_end_offset is not None else None
                    attempt = 0
                    while True:
                        transaction_started = False
                        try:
                            ingested_at = int(time.time())
                            metrics.run("begin", cursor.execute, "BEGIN IMMEDIATE")
                            transaction_started = True
                            ensure_direct_liveness_schema()
                            chunk_id = resolve_watcher_id(store.conn, chunk_id, clean_content)
                            duplicate, dedupe_fields = find_duplicate(
                                store.conn,
                                chunk_id=chunk_id,
                                content=clean_content,
                                created_at=created_at,
                                project=project,
                                content_type=chunk.content_type.value,
                                hidden=is_hidden_source_class(source_class),
                                alias_project=id_project,
                                exclude_sources=("t3",),
                            )
                            if duplicate is not None:
                                merge_duplicate_chunk(
                                    store.conn,
                                    canonical_id=duplicate.canonical_chunk_id,
                                    duplicate_id=chunk_id,
                                    incoming={
                                        "id": chunk_id,
                                        "content": clean_content,
                                        "tags": tags,
                                        "created_at": created_at,
                                        "last_seen_at": created_at,
                                    },
                                    mechanism=duplicate.mechanism,
                                    hamming_distance_value=duplicate.hamming_distance,
                                    preserve_existing_alias=True,
                                )
                                record_direct_liveness(duplicate.canonical_chunk_id, ingested_at)
                                metrics.run("commit", cursor.execute, "COMMIT")
                                metrics.committed([{"metadata": metadata}])
                                mark_direct_liveness_schema_ready()
                                transaction_started = False
                                inserted += 1
                                break
                            if merge_existing_chunk_seen(
                                store.conn,
                                chunk_id=chunk_id,
                                incoming={
                                    "id": chunk_id,
                                    "content": clean_content,
                                    "tags": tags,
                                    "created_at": created_at,
                                    "last_seen_at": created_at,
                                    # merge_existing_chunk_seen never relabels an existing row as thinking.
                                    "source_class": source_class,
                                },
                            ):
                                record_direct_liveness(chunk_id, ingested_at)
                                metrics.run("commit", cursor.execute, "COMMIT")
                                metrics.committed([{"metadata": metadata}])
                                mark_direct_liveness_schema_ready()
                                transaction_started = False
                                inserted += 1
                                break
                            has_source_class = bool(getattr(store, "_has_source_class", False))
                            insert_canonical_chunk(
                                store.conn,
                                {
                                    "id": chunk_id,
                                    "content": clean_content,
                                    "metadata": metadata,
                                    "source_file": source_file,
                                    "project": project,
                                    "content_type": chunk.content_type.value,
                                    "value_type": chunk.value.value,
                                    "char_count": len(clean_content),
                                    "source": "realtime_watcher",
                                    "created_at": created_at,
                                    "conversation_id": conversation_id,
                                    "sender": metadata.get("sender"),
                                    "tags": tags,
                                    "chunk_origin": chunk_origin,
                                    "seen_count": 1,
                                    "last_seen_at": created_at,
                                    "dedupe_hash": dedupe_fields.dedupe_hash,
                                    "simhash": dedupe_fields.simhash,
                                    "simhash_band_0": dedupe_fields.bands[0],
                                    "simhash_band_1": dedupe_fields.bands[1],
                                    "simhash_band_2": dedupe_fields.bands[2],
                                    "simhash_band_3": dedupe_fields.bands[3],
                                    "source_end_offset": source_end_offset,
                                    "source_last_queued_at": source_position_recorded_at,
                                    "ingested_at": ingested_at,
                                    "content_class": content_class,
                                    "provenance_class": provenance_class,
                                    **({"source_class": source_class} if has_source_class else {}),
                                    **masked_fields("content"),
                                },
                                on_conflict="ignore",
                            )
                            changed = store.conn.changes() > 0
                            if changed:
                                record_direct_liveness(chunk_id, ingested_at)
                            metrics.run("commit", cursor.execute, "COMMIT")
                            metrics.committed([{"metadata": metadata}])
                            mark_direct_liveness_schema_ready()
                            transaction_started = False
                            if changed:
                                inserted += 1
                            else:
                                skipped += 1
                            break
                        except apsw.BusyError:
                            if transaction_started:
                                cursor.execute("ROLLBACK")
                            if time.monotonic() >= deadline:
                                try:
                                    enqueue_chunk(
                                        chunk_id=chunk_id,
                                        clean_content=clean_content,
                                        metadata=metadata,
                                        source_file=source_file,
                                        project=project,
                                        content_type=chunk.content_type.value,
                                        value_type=chunk.value.value,
                                        created_at=created_at,
                                        conversation_id=conversation_id,
                                        source_end_offset=entry.get("_line_end_offset"),
                                        sender=metadata.get("sender"),
                                        tags=tags,
                                        chunk_origin=chunk_origin,
                                        content_class=content_class,
                                        provenance_class=provenance_class,
                                        source_class=source_class,
                                    )
                                except Exception:
                                    logger.exception("spill_failed chunk_id=%s source_file=%s", chunk_id, source_file)
                                    entry_confirmed = False
                                    raise
                                inserted += 1
                                logger.warning("Direct watcher write busy for %s; spilled to queue", chunk_id)
                                break
                            delay = min(0.05 * (2**attempt), 1.0) * random.uniform(0.8, 1.2)
                            attempt += 1
                            time.sleep(delay)
                        except Exception:
                            transaction_started = False
                            try:
                                cursor.execute("ROLLBACK")
                            except Exception:
                                pass
                            entry_confirmed = False
                            raise

            if entry_confirmed:
                confirm_entry(entry, source_file)

        watermarks = FlushWatermarks(
            confirmed_offsets,
            inserted=inserted,
            skipped=skipped,
            fallbacks=fallbacks,
            deferred_entries=deferred_entries,
        )
        if preview_chunks is not None:
            return watermarks
        if queued_chunks:
            # Watermarks and publication telemetry can leave this callback only
            # after both the file and its final directory entry are durable.
            try:
                metrics.run("publish", enqueue_watcher_chunks, queued_chunks)
            except WatcherQueuePublishError as error:
                if isinstance(error.__cause__, PublishedQueueSyncError):
                    pending_publication = tuple(entries), error.__cause__, watermarks, source_files_seen
                raise

        record_flush(watermarks, source_files_seen, (_time.monotonic() - flush_start) * 1000)
        metrics.finish("queued" if arbitrated else "completed")
        return watermarks

    flush_to_db.close = store.close if store is not None else lambda: None
    return flush_to_db
