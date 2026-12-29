"""Codex CLI session ingestion adapter for BrainLayer.

Normalizes Codex (GPT-5.4) session transcripts (~/.codex/sessions/YYYY/MM/DD/*.jsonl)
into BrainLayer-compatible chunks and indexes them with source='codex_cli'.

Codex JSONL format per line:
  {"timestamp": ..., "type": "session_meta"|"response_item"|"event_msg"|"turn_context", "payload": {...}}

Key response_item types:
  - type=message, role=user        → user_message (filter system injections)
  - type=message, role=assistant   → assistant_text / ai_code
  - type=function_call             → skip (just metadata)
  - type=function_call_output      → tool result → file_read / stack_trace / build_log
  - type=reasoning                 → skip (encrypted)
  - role=developer                 → skip (system instructions)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, List, Optional

from ..pipeline.classify import transcript_author_model
from ..zstd_stream import ZstdDecodedFile, logical_jsonl_path

logger = logging.getLogger(__name__)

# System injection patterns — skip these user-role messages
_SYSTEM_INJECTION_PATTERNS = [
    re.compile(r"^#\s*AGENTS\.md instructions for ", re.MULTILINE),
    re.compile(r"^<environment_context>", re.MULTILINE),
    re.compile(r"^<permissions instructions>", re.MULTILINE),
    re.compile(r"^<collaboration_mode>", re.MULTILINE),
]

# Minimum content lengths to keep
_MIN_USER_LEN = 15
_MIN_ASSISTANT_LEN = 50
_MIN_TOOL_OUTPUT_LEN = 50


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_input_text(blocks: list) -> str:
    """Extract text from input_text blocks (user messages)."""
    parts = []
    for block in blocks or []:
        if isinstance(block, dict) and block.get("type") == "input_text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def _extract_output_text(blocks: list) -> str:
    """Extract text from output_text blocks (assistant messages)."""
    parts = []
    for block in blocks or []:
        if isinstance(block, dict) and block.get("type") == "output_text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def _extract_tool_output(output_raw) -> str:
    """Decode function_call_output.output field (str or JSON list of text blocks)."""
    if not output_raw:
        return ""
    if isinstance(output_raw, str):
        # May be JSON-encoded list like [{"type":"text","text":"..."}]
        stripped = output_raw.strip()
        if stripped.startswith("["):
            try:
                blocks = json.loads(stripped)
                if isinstance(blocks, list):
                    parts = []
                    for b in blocks:
                        if isinstance(b, dict) and b.get("type") == "text":
                            parts.append(b.get("text", ""))
                    result = "\n".join(parts)
                    return result if result else stripped
            except (json.JSONDecodeError, ValueError):
                pass
        return stripped
    return str(output_raw)


def _is_system_injection(text: str) -> bool:
    """Return True if this text is a system/developer injection, not a real user prompt."""
    for pattern in _SYSTEM_INJECTION_PATTERNS:
        if pattern.search(text):
            return True
    return False


def _infer_project_from_cwd(cwd: Optional[str]) -> Optional[str]:
    """Derive a project name from the working directory path."""
    if not cwd:
        return None
    from ..note_project import repository_project

    path = Path(cwd)
    # Return the last meaningful directory component
    name = repository_project(cwd) or path.name
    if name and name not in ("", ".", "/"):
        return name
    return None


# ---------------------------------------------------------------------------
# Core parsing
# ---------------------------------------------------------------------------


def _valid_timestamp(value: object) -> bool:
    from ..timestamp_iso import normalize_timestamp

    try:
        normalized = normalize_timestamp(value)
        if not normalized:
            return False
        # The writer's UTC fast path checks shape but accepts e.g. February 30.
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        return True
    except (ValueError, OverflowError, OSError):
        return False


def parse_codex_session(file_path: Path) -> Generator[dict, None, bool]:
    """Parse a Codex session JSONL and yield normalized BrainLayer-compatible entries.

    Return True on exhaustion only for a single valid session header.
    Each yielded dict has:
        content      : str
        content_type : str  (user_message | assistant_text | ai_code | stack_trace |
                              build_log | file_read)
        session_id   : str
        timestamp    : str  (ISO-8601)
        project      : str | None
        source       : "codex_cli"
        metadata     : dict
    """
    session_id: Optional[str] = None
    session_timestamp: Optional[str] = None
    previous_time = None
    fallbacks = unresolved = 0

    def message_time(value):
        nonlocal previous_time, fallbacks, unresolved
        if not value:
            return session_timestamp
        if _valid_timestamp(value):
            previous_time = value
            return value
        if previous_time is not None:
            fallbacks += 1
            return previous_time
        # No evidence for a replacement. Leave the existing writer policy intact.
        unresolved += 1
        return value

    project: Optional[str] = None
    alias_project = None
    model: Optional[str] = None
    model_provider: Optional[str] = None

    # Canonical identity is the logical FILE path. Native session ids are metadata only;
    # forks can share a first session_meta id and must never collapse whole files.
    source_file = str(logical_jsonl_path(file_path))
    records = 0
    with ZstdDecodedFile(file_path) if file_path.name.endswith(".jsonl.zst") else open(file_path, "rb") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            records += 1  # Count malformed records too, even when skipped below.
            try:
                line = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue

            line_type = line.get("type", "")
            payload = line.get("payload") or {}
            line_ts = line.get("timestamp")

            # ------------------------------------------------------------------
            # session_meta — capture session-level metadata
            # ------------------------------------------------------------------
            if line_type == "session_meta":
                session_id = "0" if type(raw_id := payload.get("id")) is int and raw_id == 0 else raw_id
                session_timestamp = payload.get("timestamp") or line_ts
                previous_time = session_timestamp if _valid_timestamp(session_timestamp) else None
                if project is None and (cwd := payload.get("cwd")):
                    project = _infer_project_from_cwd(cwd)
                    old_project = Path(cwd).name
                    alias_project = old_project if old_project != project else None
                model_provider = payload.get("model_provider", "openai")
                continue

            # ------------------------------------------------------------------
            # turn_context — the model that authors the following turn (#655).
            # A session can switch models mid-way, so every turn_context wins.
            # ------------------------------------------------------------------
            if line_type == "turn_context":
                model = transcript_author_model(payload.get("model"))
                continue

            # ------------------------------------------------------------------
            # event_msg — skip (system lifecycle events, token counts, etc.)
            # ------------------------------------------------------------------
            if line_type == "event_msg":
                continue

            # ------------------------------------------------------------------
            # response_item — the main content source
            # ------------------------------------------------------------------
            if line_type != "response_item":
                continue

            ptype = payload.get("type", "")
            role = payload.get("role")

            # Skip system/developer injections
            if role == "developer":
                continue

            # Skip encrypted reasoning
            if ptype == "reasoning":
                continue

            # Skip bare function_call entries (metadata only, no readable content)
            if ptype == "function_call":
                continue

            # ------------------------------------------------------------------
            # User messages
            # ------------------------------------------------------------------
            if ptype == "message" and role == "user":
                text = _extract_input_text(payload.get("content") or [])
                if not text.strip():
                    continue
                # Filter system injections
                if _is_system_injection(text):
                    continue
                if len(text.strip()) < _MIN_USER_LEN:
                    continue

                yield {
                    "content": text,
                    "content_type": "user_message",
                    "session_id": session_id,
                    "timestamp": message_time(line_ts),
                    "project": project,
                    **({"alias_project": alias_project} if alias_project else {}),
                    "source": "codex_cli",
                    "metadata": {
                        "session_id": session_id,
                        "sender": "user",
                        "model_provider": model_provider,
                        "source_file": source_file,
                    },
                }
                continue

            # ------------------------------------------------------------------
            # Assistant messages
            # ------------------------------------------------------------------
            if ptype == "message" and role == "assistant":
                text = _extract_output_text(payload.get("content") or [])
                if not text.strip():
                    continue
                if len(text.strip()) < _MIN_ASSISTANT_LEN:
                    continue

                # Classify: code blocks → ai_code, else assistant_text
                ctype = "ai_code" if "```" in text else "assistant_text"

                yield {
                    "content": text,
                    "content_type": ctype,
                    "session_id": session_id,
                    "timestamp": message_time(line_ts),
                    "project": project,
                    **({"alias_project": alias_project} if alias_project else {}),
                    "source": "codex_cli",
                    "metadata": {
                        "session_id": session_id,
                        "sender": "assistant",
                        "model": model,
                        "model_provider": model_provider,
                        "source_file": source_file,
                    },
                }
                continue

            # ------------------------------------------------------------------
            # Tool outputs
            # ------------------------------------------------------------------
            if ptype == "function_call_output":
                raw_output = payload.get("output", "")
                text = _extract_tool_output(raw_output)
                if not text.strip():
                    continue
                if len(text.strip()) < _MIN_TOOL_OUTPUT_LEN:
                    continue

                # Classify tool output content
                ctype = _classify_tool_output(text)

                yield {
                    "content": text,
                    "content_type": ctype,
                    "session_id": session_id,
                    "timestamp": message_time(line_ts),
                    "project": project,
                    **({"alias_project": alias_project} if alias_project else {}),
                    "source": "codex_cli",
                    "metadata": {
                        "session_id": session_id,
                        "sender": "tool",
                        "call_id": payload.get("call_id"),
                        "model_provider": model_provider,
                        "source_file": source_file,
                    },
                }

    if fallbacks or unresolved:
        logger.warning(
            "Codex import timestamp_fallbacks=%d timestamp_unresolved=%d (no prior valid time)",
            fallbacks,
            unresolved,
        )
    valid_id = isinstance(session_id, (str, int)) and not isinstance(session_id, bool) and str(session_id).strip()
    return records == 1 and bool(valid_id)


_STACK_TRACE_RE = re.compile(
    r"Traceback \(most recent call last\)|" r"at\s+[\w.]+\([\w.]+:\d+\)|" r'File "[^"]+", line \d+',
    re.MULTILINE,
)

_BUILD_LOG_RE = re.compile(
    r"^\s*\d+ (passing|failing)|^npm (ERR!|WARN)|^error\[E\d+\]:|^\[[\d:]+\]",
    re.MULTILINE,
)

_GIT_DIFF_RE = re.compile(r"^diff --git|^@@", re.MULTILINE)

_DIR_LISTING_RE = re.compile(r"^(.*/)?([\w.-]+\.(ts|js|py|json|md|go|rs|sh))\s*$", re.MULTILINE)


def _classify_tool_output(text: str) -> str:
    """Map tool output text to a BrainLayer content_type string."""
    if _STACK_TRACE_RE.search(text):
        return "stack_trace"
    if _BUILD_LOG_RE.search(text):
        return "build_log"
    if _GIT_DIFF_RE.search(text):
        return "git_diff"
    return "file_read"


# ---------------------------------------------------------------------------
# Ingestion entry point
# ---------------------------------------------------------------------------


_MISMATCH = "stored Codex position differs or is missing; file left unchanged"


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class _Resume:
    """Check every assigned position, including sightings merged into another row."""

    def __init__(self, store, path: Path):
        self.store = store
        self.prefix = f"{logical_jsonl_path(path)}:"
        self.last = None
        self.pending = 0
        self.session_id = None
        self.blocked = None

    def context_receipt(self):
        if not self.session_id:
            return None
        row = (
            self.store._read_cursor()
            .execute("SELECT rowid FROM session_context WHERE session_id = ?", (self.session_id,))
            .fetchone()
        )
        if not row:
            raise ValueError("missing Codex session context")
        return [row[0], _digest(str(self.session_id))]

    def context_present(self, marker):
        # Rowids can be reused. Verify identity without saving a native id or path.
        if marker is None:
            return True
        if (
            not isinstance(marker, list)
            or len(marker) != 2
            or not isinstance(marker[0], int)
            or not -(2**63) <= marker[0] < 2**63
        ):
            return False
        row = (
            self.store._read_cursor()
            .execute("SELECT session_id FROM session_context WHERE rowid = ?", (marker[0],))
            .fetchone()
        )
        return bool(row and row[0] and _digest(row[0]) == marker[1])

    def still_blocked(self, marker):
        # Only the conflicting position needs to survive to prove the same conflict.
        if not isinstance(marker, list) or len(marker) != 2 or not str(marker[0]).isdigit():
            return False
        rows = self.store._read_cursor().execute(
            """SELECT content FROM chunks WHERE id = ?1 UNION ALL
               SELECT c.content FROM chunk_id_alias a LEFT JOIN chunks c ON c.id = a.canonical_chunk_id
               WHERE a.old_chunk_id = ?1""",
            (self.prefix + str(marker[0]),),
        )
        return any(_digest(json.dumps(content)) == marker[1] for (content,) in rows)

    def stored(self):
        # Both ranges use primary keys. Ignore longer filenames sharing the prefix.
        return self.store._read_cursor().execute(
            """SELECT id, content, 0, seen_count FROM chunks WHERE id >= ?1 AND id < ?2
               UNION ALL
               SELECT a.old_chunk_id, c.content, 1, c.seen_count FROM chunk_id_alias a
               LEFT JOIN chunks c ON c.id = a.canonical_chunk_id
               WHERE a.old_chunk_id >= ?1 AND a.old_chunk_id < ?2""",
            (self.prefix, self.prefix[:-1] + ";"),
        )

    def __call__(self, rows):
        from ..dedupe import _MERGED_MARKER, _merged_content

        expected = {row["id"]: row["content"] for row in rows}
        existing = set()
        for key, content, alias, seen in self.stored():
            if not key[len(self.prefix) :].isdigit():
                continue
            original = expected.get(key)
            # A merge can change both the alias target and the first position's
            # own body. Ask whether the writer already has this whole original.
            # Ordinary positions still require byte equality.
            matches = content is not None and original == content
            if not matches and content is not None and original is not None:
                if alias or ((seen or 0) > 1 and content.startswith(_MERGED_MARKER)):
                    # Only a whole original counts, never a list item inside one.
                    matches = _merged_content(content, original, outer=True) == content
            if not matches:
                self.blocked = [key[len(self.prefix) :], _digest(json.dumps(content))]
                raise ValueError(_MISMATCH)
            existing.add(key)
        self.last = rows[-1]["position"] if rows else None
        self.pending = len(rows) - len(existing)
        return existing

    def present(self, position):
        cursor = self.store._read_cursor()
        cursor.execute(
            """SELECT 1 FROM chunks WHERE id = ?1 UNION ALL
               SELECT 1 FROM chunk_id_alias a JOIN chunks c ON c.id = a.canonical_chunk_id
               WHERE a.old_chunk_id = ?1 LIMIT 1""",
            (f"{self.prefix}{position}",),
        )
        return cursor.fetchone() is not None

    def entries(self, path):
        self.header_only = yield from parse_codex_session(path)


def _source_identity(source):
    return [source.st_dev, source.st_ino, source.st_ctime_ns]


def _header_receipt(source, database):
    # A null position distinguishes a header from an indexed session. There is
    # no chunk or context to validate, so bind it to the exact file identities.
    identity = [*_source_identity(source), database.st_dev]
    return [source.st_size, source.st_mtime_ns, None, identity, database.st_ino]


def _save_receipts(path, receipts):
    stream = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(receipts, stream)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def ingest_codex_session(
    file_path: Path,
    db_path: Optional[Path] = None,
    project_override: Optional[str] = None,
    dry_run: bool = False,
    verbose: bool = False,
    *,
    _resume: _Resume | None = None,
) -> int:
    """Ingest a single Codex session JSONL into BrainLayer.

    Returns the number of chunks indexed.
    """
    if file_path.name.endswith(".jsonl.zst") and not dry_run:
        raise ValueError("Compressed writes require ingest-codex --from-manifest (existing queue writer)")
    from ..pipeline.chunk import Chunk, chunk_content
    from ..pipeline.classify import ClassifiedContent, ContentType, ContentValue

    # Map string content_type → pipeline enums
    _type_map = {
        "user_message": (ContentType.USER_MESSAGE, ContentValue.HIGH),
        "assistant_text": (ContentType.ASSISTANT_TEXT, ContentValue.MEDIUM),
        "ai_code": (ContentType.AI_CODE, ContentValue.HIGH),
        "stack_trace": (ContentType.STACK_TRACE, ContentValue.HIGH),
        "build_log": (ContentType.BUILD_LOG, ContentValue.LOW),
        "git_diff": (ContentType.GIT_DIFF, ContentValue.MEDIUM),
        "file_read": (ContentType.FILE_READ, ContentValue.MEDIUM),
    }

    all_chunks: List[Chunk] = []
    project: Optional[str] = project_override
    alias_project = None
    session_id: Optional[str] = None
    session_ts: Optional[str] = None

    for entry in _resume.entries(file_path) if _resume is not None else parse_codex_session(file_path):
        if project is None:
            project = entry.get("project")
            alias_project = entry.get("alias_project")
        if session_id is None:
            session_id = entry.get("session_id")
        if session_ts is None:
            session_ts = entry.get("timestamp")

        ctype_str = entry.get("content_type", "assistant_text")
        content_type, value = _type_map.get(ctype_str, (ContentType.ASSISTANT_TEXT, ContentValue.MEDIUM))

        classified = ClassifiedContent(
            content=entry["content"],
            content_type=content_type,
            value=value,
            metadata={
                **entry.get("metadata", {}),
                "created_at": entry.get("timestamp"),
                "source": "codex_cli",
            },
        )

        chunks = chunk_content(classified)
        all_chunks.extend(chunks)

        if verbose and _resume is None:
            print(f"  [{ctype_str}] {entry['content'][:80]!r}")

    if not all_chunks:
        logger.info("No indexable content in %s", file_path)
        return 0

    if dry_run:
        print(f"Dry run: {len(all_chunks)} chunks from {file_path.name} (not stored)")
        return len(all_chunks)

    if db_path is None:
        from ..paths import DEFAULT_DB_PATH

        db_path = DEFAULT_DB_PATH

    from ..index_new import index_chunks_to_sqlite

    # Patch source onto each chunk's metadata before indexing
    for chunk in all_chunks:
        chunk.metadata.setdefault("source", "codex_cli")

    indexed = index_chunks_to_sqlite(
        all_chunks,
        source_file=str(logical_jsonl_path(file_path)),
        project=project,
        alias_project=alias_project,
        db_path=db_path,
        codex_resume=_resume,
        # Pass source through the metadata; index_new reads chunk.metadata["source"]
    )

    # A prior folder import may have committed every chunk before context failed.
    # Check only after position validation, and never replace existing folder context.
    if _resume is not None:
        _resume.session_id = session_id
    if session_id and (
        _resume is None or (_resume.last is not None and _resume.store.get_session_context(session_id) is None)
    ):
        try:
            from ..vector_store import VectorStore

            with VectorStore(db_path) as store:
                store.store_session_context(
                    session_id=session_id,
                    project=project or "codex",
                    started_at=session_ts,
                    ended_at=None,
                )
        except Exception as exc:
            if _resume is not None:
                raise
            logger.debug("Could not store session context for %s: %s", session_id, exc)

    logger.info("Indexed %d chunks from %s (session %s, project %s)", indexed, file_path.name, session_id, project)
    return indexed


def _open_directory_reader(db_path: Path):
    import apsw

    from ..runtime_store import ReadonlyStore, SchemaFingerprintMismatch

    try:
        return ReadonlyStore(db_path)
    except (SchemaFingerprintMismatch, apsw.ReadOnlyError) as exc:
        if (
            isinstance(exc, apsw.ReadOnlyError)
            and getattr(exc, "extendedresult", None) != apsw.SQLITE_READONLY_ROLLBACK
        ):
            raise
        if not db_path.exists():
            raise
        from ..vector_store import VectorStore

        # Let SQLite roll back a hot journal or migrate once under the normal writer claim.
        try:
            VectorStore(db_path, create=False).close()
        except apsw.ReadOnlyError as failure:
            if (
                not isinstance(exc, apsw.ReadOnlyError)
                or getattr(failure, "extendedresult", None) != apsw.SQLITE_READONLY_ROLLBACK
            ):
                raise
            raise PermissionError(
                "SQLite needs to recover an interrupted write, so restore write access to the database and its "
                "directory and retry the Codex import."
            ) from None
        return ReadonlyStore(db_path)


def ingest_codex_dir(
    sessions_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    project_override: Optional[str] = None,
    since_days: Optional[int] = None,
    dry_run: bool = False,
    verbose: bool = False,
    *,
    failed_files: list[Path] | None = None,
) -> tuple[int, int]:
    """Ingest all Codex session files under sessions_dir.

    Args:
        sessions_dir: Root of Codex sessions (default: ~/.codex/sessions).
        db_path: Override BrainLayer DB path.
        project_override: Force a project name on all sessions.
        since_days: Only ingest sessions from the last N days.
        dry_run: Parse and count but do not write to DB.
        verbose: Print each entry as it's classified.
        failed_files: If supplied, append each failed or still-blocked path once.

    Returns:
        (files_processed, total_chunks)
    """
    if sessions_dir is None:
        sessions_dir = Path.home() / ".codex" / "sessions"

    if not sessions_dir.exists():
        raise FileNotFoundError(f"Codex sessions directory not found: {sessions_dir}")

    def record_failure(path: Path, error: Exception | str) -> None:
        logger.warning("Failed to ingest %s: %s", path.name, error)
        if failed_files is not None:
            failed_files.append(path)

    jsonl_files = sorted(sessions_dir.rglob("*.jsonl"))

    if since_days is not None:
        cutoff = datetime.now(timezone.utc).timestamp() - since_days * 86400
        recent = []
        for f in jsonl_files:
            try:
                if f.stat().st_mtime >= cutoff:
                    recent.append(f)
            except OSError as exc:
                record_failure(f, exc)
        jsonl_files = recent

    if not jsonl_files:
        logger.info("No Codex session files found in %s", sessions_dir)
        return 0, 0

    receipts = {}
    changed = False
    if not dry_run:
        from .. import __version__, number_mask
        from ..paths import DEFAULT_DB_PATH

        mask_enabled = number_mask.enabled()
        db_path = Path(db_path or DEFAULT_DB_PATH)
        receipt_path = db_path.with_name(db_path.name + ".codex-import.json")
        try:
            data = json.loads(receipt_path.read_text())
            if isinstance(data, dict):
                receipts = data
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logger.warning("Cannot read Codex receipts, checking stored positions")

    files_processed = total_chunks = 0
    with nullcontext() if dry_run else _open_directory_reader(db_path) as store:
        database = None if dry_run else db_path.stat()
        store_inode = None if database is None else database.st_ino
        for f in jsonl_files:
            try:
                resume = None
                if not dry_run:
                    resume = _Resume(store, f)
                    # The key and position together identify the last ID without
                    # putting source paths or transcript text in the receipt.
                    key = _digest(resume.prefix)
                    before = f.stat()
                    stamp = [before.st_size, before.st_mtime_ns]
                    identity = _source_identity(before)
                    prior = receipts.get(key)
                    block_stamp = [*stamp, identity, database.st_dev, store_inode, __version__, mask_enabled]
                    if (
                        isinstance(prior, dict)
                        and prior.get("stamp") == block_stamp
                        and resume.still_blocked(prior.get("blocked"))
                    ):
                        record_failure(f, _MISMATCH)
                        continue
                    # Older receipts need one pass to bind the source, even if
                    # a replacement preserved both size and modification time.
                    if (
                        isinstance(prior, list)
                        and len(prior) == 6
                        and prior[4] == store_inode
                        and prior[:2] == stamp
                        and prior[5] == identity
                        and isinstance(prior[2], int)
                        and resume.present(prior[2])
                        and resume.context_present(prior[3])
                    ):
                        continue
                    if prior == _header_receipt(before, database) and os.path.samestat(database, db_path.stat()):
                        resume([])  # Detect positions added since the header was seen.
                        continue
                    if key in receipts:
                        del receipts[key]
                        changed = True

                n = ingest_codex_session(
                    f,
                    db_path=db_path,
                    project_override=project_override,
                    dry_run=dry_run,
                    verbose=verbose,
                    _resume=resume,
                )
                if resume is not None:
                    if resume.last is None:
                        resume([])  # Empty or entirely filtered after a truncation.
                    after = f.stat()
                    if (
                        resume.last is None
                        and resume.header_only
                        and _header_receipt(before, database) == _header_receipt(after, db_path.stat())
                    ):
                        receipts[key] = _header_receipt(before, database)
                        changed = True
                    if (
                        resume.last is not None
                        and n == resume.pending
                        and stamp == [after.st_size, after.st_mtime_ns]
                        and identity == _source_identity(after)
                        and resume.present(resume.last)
                    ):
                        receipts[key] = [*stamp, resume.last, resume.context_receipt(), store_inode, identity]
                        changed = True
                files_processed += 1
                total_chunks += n
                if verbose and resume is not None:
                    print(f"Indexed {n} new chunks from {f.name}")
            except Exception as exc:
                record_failure(f, exc)
                if resume is not None and resume.blocked is not None:
                    receipts[key] = {"stamp": block_stamp, "blocked": resume.blocked}
                    changed = True

    if changed:
        _save_receipts(receipt_path, receipts)

    return files_processed, total_chunks


# ---------------------------------------------------------------------------
# Module entry point: python -m brainlayer.ingest.codex <session-file>
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Ingest Codex session transcripts into BrainLayer.")
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to a Codex session JSONL file or sessions directory (default: ~/.codex/sessions)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse but do not write to DB")
    parser.add_argument("--project", default=None, help="Override project name")
    parser.add_argument("--since-days", type=int, default=None, help="Only process last N days")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each entry")
    parser.add_argument("--db", default=None, help="Override BrainLayer DB path")
    args = parser.parse_args()

    db = Path(args.db) if args.db else None
    target = Path(args.path) if args.path else None

    if target and target.is_file():
        n = ingest_codex_session(
            target,
            db_path=db,
            project_override=args.project,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        print(f"Indexed {n} chunks from {target.name}")
    else:
        sessions_root = target if target else None
        failed_files = []
        files, chunks = ingest_codex_dir(
            sessions_dir=sessions_root,
            db_path=db,
            project_override=args.project,
            since_days=args.since_days,
            dry_run=args.dry_run,
            verbose=args.verbose,
            failed_files=failed_files,
        )
        if failed_files:
            print(f"Incomplete — {files} files processed, {len(failed_files)} failed, {chunks} chunks")
            raise SystemExit(1)
        print(f"Processed {files} session files, {chunks} chunks indexed")
