"""Real-time JSONL file watcher for BrainLayer.

Watches ~/.claude/projects/ for new and modified .jsonl files,
tail-follows them from last known offset, and queues parsed lines
for batch insertion into the BrainLayer database.

Architecture (from R47 research):
  1. Directory watcher detects new .jsonl files
  2. Per-file tailer reads from stored offset, buffers partial lines
  3. BatchIndexer accumulates parsed lines and flushes periodically
  4. Offset registry persists progress to survive restarts

This is the Python watchdog prototype. The production version will use
Swift DispatchSource kqueue in BrainBar for sub-1ms notification latency.
"""

import errno
import hashlib
import json
import logging
import math
import os
import sqlite3
import stat
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised via the Windows lock seam
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - unavailable on POSIX
    msvcrt = None  # type: ignore[assignment]

from .alarm import BrainLayerAlarm, raise_alarm
from .claude_paths import UUID_RE
from .ingest_denylist import _match_parts as match_glob_parts
from .ingest_denylist import is_denylisted, is_directory_denylisted
from .paths import mkdir_runtime_directory
from .queue_io import ArchiveCheckpointHeldError, WatcherQueuePublishError
from .queued_messages import queued_user_text
from .sqlite_uri import readonly_uri
from .zstd_stream import logical_jsonl_path

logger = logging.getLogger(__name__)

_WATCH_MAX_FILE_BYTES_ENV = "BRAINLAYER_WATCH_MAX_FILE_BYTES"
_DEFAULT_WATCH_MAX_FILE_BYTES = 100 * 1024 * 1024
_WATCH_MAX_RECORD_BYTES_ENV = "BRAINLAYER_WATCH_MAX_RECORD_BYTES"
_DEFAULT_WATCH_MAX_RECORD_BYTES = 128 * 1024 * 1024
_WATCH_READ_CHUNK_BYTES = 64 * 1024
# Per-poll wall-clock budget for catch-up rounds: after every discovered file has had its normal
# turn, files still behind their size keep reading, round-robin, until they catch up or this is
# spent. One 146 MB resumed transcript otherwise drained at max_lines_per_file per 30 s poll,
# about 7 hours (2026-11-18, M4). 0 disables catch-up. A third of the 30 s poll floor, so the
# loop still sleeps most of each cycle and the discovery walk the floor protects is never re-run.
_WATCH_CATCHUP_BUDGET_ENV = "BRAINLAYER_WATCH_CATCHUP_BUDGET_S"
_DEFAULT_WATCH_CATCHUP_BUDGET_S = 10.0
_MAX_HEALTH_FAILURE_DETAILS = 100
_MAX_HEALTH_QUARANTINE_DETAILS = 100
_POLL_ACTIVITY_INTERVAL_S = 30.0
# A tailer's evidence that a path under the same inode (renamed back, or a new file handed a
# freed inode) is still the file it read: the last consumed bytes ending at its offset, plus a
# digest of the file's head. The tail alone is not enough -- a rewrite whose records line up
# with the old offset and share a suffix (the #1656 DB-copy rehearsal) matches any finite tail.
# Re-ingesting is idempotent (content-hash chunk ids + dedupe); skipping is not (#732).
_SOURCE_ANCHOR_BYTES = 256
_SOURCE_HEAD_BYTES = 4096
_MAX_PENDING_FINGERPRINTS = 4096
# Records a tailer's skip_record predicate drops (a fork's copies of a held parent) do not count
# toward max_lines, so one read keeps going through them -- up to this many per read, and never
# past the byte window. 25,000 copied records clear the 63,085-record /side fork in 3 polls.
_MAX_SKIPPED_RECORDS_PER_READ = 25_000
_MAX_HEALTH_FORK_FILES = 100


def _source_fingerprint(offset: int, head_digest: bytes, tail: bytes) -> str:
    """Identity of the bytes before `offset`, persisted with the checkpoint (#1656)."""
    fingerprint = hashlib.blake2b(digest_size=16)
    fingerprint.update(offset.to_bytes(8, "big"))
    fingerprint.update(head_digest)
    fingerprint.update(tail)
    return fingerprint.hexdigest()


_OFFSET_PRUNE_RETRY_ENV = "BRAINLAYER_WATCHER_OFFSET_PRUNE_RETRY_S"
_DEFAULT_OFFSET_PRUNE_RETRY_S = 900.0

MIN_WATCH_POLL_INTERVAL_S = 30.0


def describe_stream_destination(fd: int) -> str:
    """Name where a file descriptor really writes, read from the kernel, not from docs (#732).

    An operator tailed the documented-but-abandoned `~/.local/share/brainlayer/logs/watch.*` and
    reported a three-month-old lock storm as live. Only the process knows where its logs go, so
    the watcher states it on startup and in watcher-health.json. Never raises.
    """
    try:
        mode = os.fstat(fd).st_mode
    except OSError:
        return "closed"
    if stat.S_ISREG(mode):
        try:
            import fcntl

            get_path = getattr(fcntl, "F_GETPATH", None)  # macOS
            if get_path is not None:
                raw = fcntl.fcntl(fd, get_path, bytes(1024))
                return os.fsdecode(raw.split(b"\0", 1)[0])
        except (ImportError, OSError):
            pass
        try:
            return os.readlink(f"/proc/self/fd/{fd}")  # Linux
        except OSError:
            return "file (path unavailable)"
    if stat.S_ISFIFO(mode):
        return "pipe"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode):
        return "tty" if os.isatty(fd) else "character device"
    return "unknown"


def enforce_min_poll_interval(poll_interval_s: float) -> float:
    """Hold `brainlayer watch --poll` to the R3 >=30s floor, loudly.

    The floor was asserted three ways against values that cannot be violated -- the CLI
    option default and the `--poll` argument in both repo plists -- and against nothing at
    the one boundary a value actually arrives through. That gap is not theoretical: the
    installed ~/Library/LaunchAgents/com.brainlayer.watch.plist still passes `--poll 1.0`,
    so re-enabling the label without re-running scripts/launchd/install.sh watch hands this
    function the exact configuration R3 exists to remove.

    Clamp rather than exit: `watch` runs under launchd KeepAlive, so refusing a stale plist
    turns it into a restart loop that ingests nothing -- trading a CPU burn for a total
    ingestion outage. Clamping keeps the watcher serving at the floor and puts the
    violation in watch.err.log at WARNING, where the operator can see it and fix the source.

    isfinite before the bounds test, for the same reason as
    `_watch_offset_prune_retry_interval_s`: `float("nan") < 30.0` is False, so nan would
    sail past a bare `< MIN` check into `Event.wait(nan)`, and `inf` would park the poll
    loop forever -- both silent, both worse than the value they replaced.
    """
    if math.isfinite(poll_interval_s) and poll_interval_s >= MIN_WATCH_POLL_INTERVAL_S:
        return poll_interval_s
    logger.warning(
        "--poll %r violates the R3 >=%.0fs batching constraint; clamping to %.0fs. "
        "Something still asks this watcher to poll sub-30s -- most likely a stale "
        "~/Library/LaunchAgents/com.brainlayer.watch.plist; re-run "
        "scripts/launchd/install.sh watch to fix it at the source.",
        poll_interval_s,
        MIN_WATCH_POLL_INTERVAL_S,
        MIN_WATCH_POLL_INTERVAL_S,
    )
    return MIN_WATCH_POLL_INTERVAL_S


def _watch_offset_prune_retry_interval_s() -> float:
    """Seconds to wait before re-attempting a prune that could not complete."""
    raw_value = os.environ.get(_OFFSET_PRUNE_RETRY_ENV, str(_DEFAULT_OFFSET_PRUNE_RETRY_S))
    try:
        parsed_value = float(raw_value)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %s",
            _OFFSET_PRUNE_RETRY_ENV,
            raw_value,
            _DEFAULT_OFFSET_PRUNE_RETRY_S,
        )
        return _DEFAULT_OFFSET_PRUNE_RETRY_S
    # isfinite before the sign test: float("nan") and float("inf") survive both
    # ValueError and `<= 0`, and `monotonic() - attempt >= nan/inf` is never true, which
    # would silently disable the retry timer for the life of the process.
    if not math.isfinite(parsed_value) or parsed_value <= 0:
        logger.warning(
            "%s must be a positive finite number; using default %s",
            _OFFSET_PRUNE_RETRY_ENV,
            _DEFAULT_OFFSET_PRUNE_RETRY_S,
        )
        return _DEFAULT_OFFSET_PRUNE_RETRY_S
    return parsed_value


def _watch_read_window_bytes() -> int:
    """Load the per-file, per-poll read window from the legacy environment name."""
    raw_value = os.environ.get(_WATCH_MAX_FILE_BYTES_ENV, str(_DEFAULT_WATCH_MAX_FILE_BYTES))
    try:
        parsed_value = int(raw_value)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %d",
            _WATCH_MAX_FILE_BYTES_ENV,
            raw_value,
            _DEFAULT_WATCH_MAX_FILE_BYTES,
        )
        return _DEFAULT_WATCH_MAX_FILE_BYTES
    if parsed_value <= 0:
        logger.warning(
            "Invalid %s=%r; using default %d",
            _WATCH_MAX_FILE_BYTES_ENV,
            raw_value,
            _DEFAULT_WATCH_MAX_FILE_BYTES,
        )
        return _DEFAULT_WATCH_MAX_FILE_BYTES
    return parsed_value


def _watch_catch_up_budget_s() -> float:
    """Load the per-poll catch-up budget; a bad value falls back to the default, loudly."""
    raw_value = os.environ.get(_WATCH_CATCHUP_BUDGET_ENV, str(_DEFAULT_WATCH_CATCHUP_BUDGET_S))
    try:
        parsed_value = float(raw_value)
    except ValueError:
        parsed_value = math.nan
    # isfinite first: nan and inf survive `< 0`, and an infinite budget would let one file
    # hold the poll loop for as long as it keeps growing.
    if not math.isfinite(parsed_value) or parsed_value < 0:
        logger.warning(
            "Invalid %s=%r; using default %s",
            _WATCH_CATCHUP_BUDGET_ENV,
            raw_value,
            _DEFAULT_WATCH_CATCHUP_BUDGET_S,
        )
        return _DEFAULT_WATCH_CATCHUP_BUDGET_S
    return parsed_value


def _watch_max_record_bytes() -> int:
    """Load the hard in-memory ceiling for one JSONL record."""
    raw_value = os.environ.get(_WATCH_MAX_RECORD_BYTES_ENV, str(_DEFAULT_WATCH_MAX_RECORD_BYTES))
    try:
        parsed_value = int(raw_value)
    except ValueError:
        parsed_value = 0
    if parsed_value <= 0:
        logger.warning(
            "Invalid %s=%r; using default %d",
            _WATCH_MAX_RECORD_BYTES_ENV,
            raw_value,
            _DEFAULT_WATCH_MAX_RECORD_BYTES,
        )
        return _DEFAULT_WATCH_MAX_RECORD_BYTES
    return parsed_value


_RECURSIVE_JSONL_GLOB = "**/*.jsonl"
# Antigravity (agy), the current Gemini agent, exports each conversation's steps under its brain dir.
# transcript.jsonl beside it is the same steps with long fields truncated, so only the full one is read.
AGY_TRANSCRIPT_GLOB = "*/.system_generated/logs/transcript_full.jsonl"


class _JSONLPatternMatcher:
    """Decides whether one DirEntry under `base` is a file that matches `glob_pattern`.

    The default `**/*.jsonl` short-circuits on the suffix and never builds a parts tuple; any
    other pattern is matched on the path relative to base with the denylist's `**`-aware part
    matcher. A regular file is required either way (DirEntry.is_file follows symlinks, as
    pathlib's did).
    """

    def __init__(self, base: str, glob_pattern: str, include_zst: bool = False) -> None:
        self.include_zst = include_zst
        self.default_pattern = glob_pattern == _RECURSIVE_JSONL_GLOB
        self.pattern_parts = tuple(part for part in glob_pattern.split("/") if part)
        self.suffix_only = bool(self.pattern_parts) and self.pattern_parts[-1] == "*.jsonl"
        self.relative_start = len(base.rstrip(os.sep)) + 1

    def __call__(self, entry: os.DirEntry) -> bool:
        name = entry.name.removesuffix(".zst") if self.include_zst else entry.name
        if self.suffix_only and not name.endswith(".jsonl"):
            return False
        if not entry.is_file():
            return False
        if self.default_pattern:
            return True
        return match_glob_parts(
            tuple(
                (str(logical_jsonl_path(entry.path)) if self.include_zst else entry.path)[self.relative_start :].split(
                    os.sep
                )
            ),
            self.pattern_parts,
        )


def _iter_jsonl_files(
    base: Path,
    glob_pattern: str,
    skip_dir: Callable[[str], bool] | None = None,
    include_zst: bool = False,
) -> Iterator[tuple[str, Callable[[], os.stat_result]]]:
    """Yield (path, stat) for every regular file under base that matches glob_pattern.

    An os.scandir walk in place of pathlib.glob, for every root. Semantics kept from the
    glob: directory symlinks are not descended (pathlib's recurse_symlinks default), file
    symlinks count if their target is a regular file, dotfiles match, matching is
    case-sensitive, and the stat handed back follows the symlink. Files are matched against
    the pattern relative to base with the same `**`-aware part matcher the denylist uses, so
    cursor's `**/agent-transcripts/**/*.jsonl` root takes the same path as the default
    `**/*.jsonl` -- which short-circuits on the suffix and never builds a parts tuple. One
    narrowing, on purpose: pathlib would step into a directory symlink whose name matched
    a literal pattern segment; this walk never follows directory symlinks at all.

    `skip_dir(path)` is asked before descending into any directory (including base) and a
    True answer prunes the whole subtree. The watcher passes the denylist's subtree verdict:
    the deployed `~/.cursor/**/agent-transcripts/**` covers 4,315 of the 5,086 directories
    under ~/.cursor/projects, and the walk was reading every one of them on every poll --
    about 1s of kernel time per poll on the efficiency cores -- to discover 4,302 files that
    the per-file denylist then discarded. Measured with the pruning, the same roots read
    ~470 directories.

    The stat is returned as a callable so the caller can apply the per-file denylist first
    and skip the stat entirely for a file it will not track.
    """
    base_str = str(base)
    matches = _JSONLPatternMatcher(base_str, glob_pattern, include_zst)
    # No early `return` before the first yield: a generator that can also "return None" reads
    # as a possible non-sequence to static analysis at the unpacking call site.
    pending = [] if skip_dir is not None and skip_dir(base_str) else [base_str]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if skip_dir is None or not skip_dir(entry.path):
                                pending.append(entry.path)
                        elif matches(entry):
                            yield entry.path, entry.stat
                    except OSError:
                        continue
        except OSError:
            continue


# The health probe counts realtime_watcher rows written since the current health window
# opened. The original single statement,
#     COUNT(*) WHERE source = 'realtime_watcher'
#              AND COALESCE(ingested_at, CAST(strftime('%s', created_at) AS INTEGER)) >= ?
# could only be served by idx_chunks_source, so it visited every realtime_watcher row in the
# table (451,000 on the real DB, 0.33s CPU) on every poll to count the ~50 written in the last
# minute. The two statements below are the two branches of that COALESCE, each on the range
# index that fits it; the `+column` markers keep the planner off the source index. The
# created_at text floor is a day earlier than the window so a legacy timestamp written with a
# non-UTC offset still lands inside the index range; the strftime term then applies the
# exact original comparison to those few rows.
_REALTIME_INSERTS_SINCE_SQL = """
    SELECT COUNT(*) FROM chunks
    WHERE +source = 'realtime_watcher'
      AND ingested_at >= ?
"""
_REALTIME_LEGACY_CREATED_SINCE_SQL = """
    SELECT COUNT(*) FROM chunks
    WHERE +source = 'realtime_watcher'
      AND +ingested_at IS NULL
      AND created_at >= ?
      AND CAST(strftime('%s', created_at) AS INTEGER) >= ?
"""
_CREATED_AT_FLOOR_SLACK_S = 24 * 60 * 60


def realtime_insert_probe_statements(window_start: int) -> list[tuple[str, tuple[Any, ...]]]:
    """The (sql, params) pairs whose counts sum to realtime_watcher rows since window_start."""
    created_at_floor = datetime.fromtimestamp(window_start - _CREATED_AT_FLOOR_SLACK_S, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )
    return [
        (_REALTIME_INSERTS_SINCE_SQL, (window_start,)),
        (_REALTIME_LEGACY_CREATED_SINCE_SQL, (created_at_floor, window_start)),
    ]


@dataclass(frozen=True)
class WatchRoot:
    provider: str
    path: Path | str
    glob_pattern: str = _RECURSIVE_JSONL_GLOB

    @property
    def resolved_path(self) -> Path:
        return Path(self.path).expanduser()


def default_watch_roots(home: Path | None = None) -> list[WatchRoot]:
    root = home or Path.home()
    return [
        WatchRoot("claude", root / ".claude" / "projects"),
        WatchRoot("codex", root / ".codex" / "sessions"),
        WatchRoot("cursor", root / ".cursor" / "sessions"),
        WatchRoot(
            "cursor-agent-transcripts",
            root / ".cursor" / "projects",
            "**/agent-transcripts/**/*.jsonl",
        ),
        WatchRoot("gemini", root / ".gemini" / "antigravity-cli" / "brain", AGY_TRANSCRIPT_GLOB),
    ]


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        for key in ("text", "content", "message"):
            text = _content_to_text(content.get(key))
            if text:
                return text
        return ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") not in {None, "text", "input_text", "output_text"}:
                continue
            text = _content_to_text(item)
            if text:
                parts.append(text)
        return " ".join(parts)
    return ""


def _mapping_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class CodexTurnContext:
    """Which model authors the next Codex turn, as of one byte offset of one file (#655).

    Codex records the model once per turn in a ``turn_context`` line, not on each
    message, so a reader resuming mid-file has already passed it. The context is only
    trusted at exactly ``offset`` of the file whose inode is ``inode``; any other read
    start (restart, replay, rewind, replaced file, quarantined bytes) rebuilds it from
    the file itself instead of carrying a stale model forward.
    """

    inode: int
    offset: int
    model: str | None = None
    model_provider: str | None = None


_CODEX_CONTEXT_LINE_TYPES = frozenset({"turn_context", "session_meta"})


def fold_codex_turn_context(context: CodexTurnContext, line: Any) -> CodexTurnContext:
    """Apply one raw Codex JSONL record to the running author context.

    Mirrors the batch parser: every ``turn_context`` replaces the model (an absent or
    malformed model becomes unknown, never the previous one) and ``session_meta`` names
    the provider. Nothing else changes the context.
    """
    from .pipeline.classify import transcript_author_model

    if not isinstance(line, dict) or line.get("type") not in _CODEX_CONTEXT_LINE_TYPES:
        return context
    payload = _mapping_value(line.get("payload"))
    if line["type"] == "turn_context":
        return CodexTurnContext(
            context.inode, context.offset, transcript_author_model(payload.get("model")), context.model_provider
        )
    return CodexTurnContext(
        context.inode, context.offset, context.model, transcript_author_model(payload.get("model_provider"))
    )


def scan_codex_turn_context(filepath: str, end_offset: int, inode: int) -> CodexTurnContext:
    """Rebuild the author context from the file's own bytes before ``end_offset``.

    Only lines naming a context record are parsed. A context record that cannot be
    parsed makes the model unknown rather than leaving an earlier one in force, and a
    file whose inode is not the one being read yields an unknown context.
    """
    context = CodexTurnContext(inode, end_offset)
    if end_offset <= 0:
        return context
    try:
        with open(filepath, "rb") as handle:
            if inode and os.fstat(handle.fileno()).st_ino != inode:
                return context
            position = 0
            while position < end_offset:
                raw = handle.readline()
                if not raw or position + len(raw) > end_offset:
                    break
                position += len(raw)
                if b"turn_context" not in raw and b"session_meta" not in raw:
                    continue
                try:
                    record = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if b"turn_context" in raw:
                        context = CodexTurnContext(inode, end_offset, None, context.model_provider)
                    continue
                context = fold_codex_turn_context(context, record)
    except OSError as error:
        logger.debug("Codex author context unavailable for %s: %s", filepath, error)
        return CodexTurnContext(inode, end_offset)
    return context


_AGY_STEP_ROLES = {"USER_INPUT": "user", "PLANNER_RESPONSE": "assistant"}
_AGY_REQUEST_OPEN, _AGY_REQUEST_CLOSE = "<USER_REQUEST>", "</USER_REQUEST>"
# The blocks agy appends after the request (measured on 500 real transcripts: every one has both).
_AGY_TRAILING_BLOCKS = ("<ADDITIONAL_METADATA>", "<USER_SETTINGS_CHANGE>")


def _agy_step_text(entry: dict[str, Any], role: str) -> str:
    """An agy step's own words: the user turn without the metadata and settings agy wraps around it."""
    content = entry.get("content")
    if not isinstance(content, str):
        return ""
    stripped = content.strip()
    if role == "user" and stripped.startswith(_AGY_REQUEST_OPEN):
        # agy's shape is `<USER_REQUEST>request</USER_REQUEST>` then its own blocks. The request ends at
        # the first closing tag followed (after whitespace) by one of those blocks or by the end, so a
        # literal closing tag inside the request, or inside a later block, is never the boundary.
        end = stripped.find(_AGY_REQUEST_CLOSE, len(_AGY_REQUEST_OPEN))
        while end >= 0:
            after = stripped[end + len(_AGY_REQUEST_CLOSE) :].lstrip()
            if not after or after.startswith(_AGY_TRAILING_BLOCKS):
                return stripped[len(_AGY_REQUEST_OPEN) : end].strip()
            end = stripped.find(_AGY_REQUEST_CLOSE, end + 1)
    return stripped


_GROWTH_PROVIDERS = frozenset({"claude", "codex", "cursor", "cursor-agent-transcripts", "gemini"})


_GROWTH_CONTENT_ROLES = frozenset({"user", "assistant", "model", "gemini", "ai", "bot"})
_GROWTH_NEUTRAL_TYPES = frozenset({"summary", "system", "progress", "file-history-snapshot", "queue-operation"})
_GROWTH_CODEX_METADATA = frozenset({"session_meta", "turn_context", "event_msg"})
_GROWTH_CODEX_SKIPPED_ITEMS = frozenset({"function_call", "function_call_output"})
_GROWTH_CURSOR_METADATA = frozenset({"tool"})
_GROWTH_AGY_METADATA = frozenset({"GENERIC", "ERROR_MESSAGE"})
_GROWTH_TOOL_BLOCKS = frozenset({"tool_use", "tool_result", "function_call", "function_call_output"})

_GROWTH_LIST_BLOCKS = frozenset({None, "text", "input_text", "output_text"}) | _GROWTH_TOOL_BLOCKS


def _growth_content_shape(value: Any) -> bool:
    if _content_to_text(value):
        return True
    if isinstance(value, str):
        return True
    if isinstance(value, list):
        return all(
            (not isinstance(item, dict) or item.get("type") in _GROWTH_LIST_BLOCKS) and _growth_content_shape(item)
            for item in value
        )
    if isinstance(value, dict):
        if value.get("type") in _GROWTH_TOOL_BLOCKS:
            return any(key in value for key in ("name", "content", "output", "tool_use_id"))
        return any(key in value and _growth_content_shape(value[key]) for key in ("text", "content", "message"))
    return False


def growth_entry_class(entry: dict, provider: str) -> str:
    """Content shape, deliberately skipped metadata, or unknown format; never type-only content."""
    kind = entry.get("type")
    if kind == "queue-operation":
        return "recognised" if queued_user_text(entry) is not None else "neutral"
    if provider == "gemini" and kind in _AGY_STEP_ROLES:
        return "recognised" if "step_index" in entry and isinstance(entry.get("content"), str) else "unrecognised"
    if kind in {"user", "assistant"} and isinstance(entry.get("message"), dict):
        message = entry["message"]
        return "recognised" if "content" in message and _growth_content_shape(message["content"]) else "unrecognised"
    payload = entry.get("payload")
    candidate = payload if isinstance(payload, dict) and payload else entry
    if provider == "codex" and kind == "response_item":
        if candidate.get("type") in _GROWTH_CODEX_SKIPPED_ITEMS:
            return "neutral" if any(key in candidate for key in ("name", "output")) else "unrecognised"
        if not isinstance(payload, dict) or payload.get("type") != "message":
            return "unrecognised"
    role = (
        candidate.get("role")
        or candidate.get("sender")
        or candidate.get("speaker")
        or _mapping_value(candidate.get("author")).get("role")
        or _mapping_value(candidate.get("message")).get("role")
    )
    if str(role or "").lower() in _GROWTH_CONTENT_ROLES:
        body = candidate.get("content") or candidate.get("text") or candidate.get("message")
        if body is None:
            body = next((candidate[key] for key in ("content", "text", "message") if key in candidate), None)
        return "recognised" if _growth_content_shape(body) else "unrecognised"
    # Generic role-bearing metadata can carry content: test the normaliser's role gate first.
    if not role and (
        kind in _GROWTH_NEUTRAL_TYPES
        or provider == "codex"
        and kind in _GROWTH_CODEX_METADATA
        or provider in ("cursor", "cursor-agent-transcripts")
        and kind in _GROWTH_CURSOR_METADATA
        or provider == "gemini"
        and kind in _GROWTH_AGY_METADATA
    ):
        return "neutral"
    return "unrecognised"


def recognised_provider_entry(entry: dict, provider: str) -> bool:
    return growth_entry_class(entry, provider) == "recognised"


def _growth_timestamp(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def normalize_provider_entry(entry: dict[str, Any], provider: str) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None

    # agy steps: tool steps (GENERIC) and ERROR_MESSAGE are not anyone's words and are not indexed.
    agy_role = _AGY_STEP_ROLES.get(entry.get("type")) if provider == "gemini" and "step_index" in entry else None
    if agy_role:
        text = _agy_step_text(entry, agy_role)
        if not text:
            return None
        return {
            "type": agy_role,
            "message": {"role": agy_role, "content": [{"type": "text", "text": text}]},
            "timestamp": entry.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "_provider": provider,
        }

    entry_type = entry.get("type")
    if entry_type == "queue-operation":
        return {**entry, "_provider": provider} if queued_user_text(entry) is not None else None
    if entry_type in {"user", "assistant"} and isinstance(entry.get("message"), dict):
        normalized = dict(entry)
        normalized["_provider"] = provider
        return normalized

    payload = entry.get("payload")
    payload_entry = payload if isinstance(payload, dict) else None
    if (
        provider == "codex"
        and entry_type == "response_item"
        and payload_entry
        and payload_entry.get("type") == "reasoning"
    ):
        # Codex reasoning: only its summary is plaintext (the rest is encrypted). It becomes a
        # thinking block, stored hidden from default search like Claude's thinking.
        summary = payload_entry.get("summary")
        text = "\n\n".join(
            item["text"]
            for item in (summary if isinstance(summary, list) else [])
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()
        )
        if not text:
            return None
        return {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": text}]},
            "timestamp": entry.get("timestamp") or datetime.now(timezone.utc).isoformat(),
            "_provider": provider,
        }
    if provider == "codex" and entry_type == "response_item":
        if not payload_entry or payload_entry.get("type") != "message":
            return None
        candidate = {**payload_entry, "timestamp": entry.get("timestamp")}
    elif payload_entry:
        candidate = {**payload_entry, "timestamp": entry.get("timestamp") or payload_entry.get("timestamp")}
    else:
        candidate = entry

    role = (
        candidate.get("role")
        or candidate.get("sender")
        or candidate.get("speaker")
        or _mapping_value(candidate.get("author")).get("role")
        or _mapping_value(candidate.get("message")).get("role")
    )
    role = str(role or "").lower()
    if role in {"model", "gemini", "ai", "bot"}:
        role = "assistant"
    if role not in {"user", "assistant"}:
        return None

    text = _content_to_text(candidate.get("content") or candidate.get("text") or candidate.get("message"))
    if not text:
        return None

    return {
        "type": role,
        "message": {"role": role, "content": [{"type": "text", "text": text}]},
        "timestamp": candidate.get("timestamp")
        or candidate.get("created_at")
        or datetime.now(timezone.utc).isoformat(),
        "_provider": provider,
    }


ROOT_EXPECTED_FOR_S = 14 * 24 * 3600.0  # a vanished root alarms only if it was active this recently


CATCH_UP_NONE, CATCH_UP_BEHIND, CATCH_UP_CATCHING_UP, CATCH_UP_STALLED = "none", "behind", "catching_up", "stalled"


class CoverageWatchdog:
    def __init__(
        self,
        *,
        coverage_ratio_threshold: float = 0.25,
        lag_threshold_bytes: int = 1_048_576,
        alert_after_s: float = 300.0,
        progress_span_s: float = 60.0,
        rate_window_s: float = 300.0,
        max_eta_s: float = 6 * 3600.0,
        now_fn: Callable[[], float] = time.monotonic,
    ):
        self.coverage_ratio_threshold = coverage_ratio_threshold
        self.lag_threshold_bytes = lag_threshold_bytes
        self.alert_after_s = alert_after_s
        # Catching up = net progress over the WHOLE rate_window_s (the 300 s alert window): every
        # lagging file below every sample of it (a new low), with at least progress_span_s of
        # history, and an ETA no longer than max_eta_s. A sawtooth that grows overall, a reader
        # re-reading from 0, or a lag shrinking a few bytes a poll is a stall (#1827 round 1).
        self.progress_span_s = progress_span_s
        self.rate_window_s = max(rate_window_s, progress_span_s)
        self.max_eta_s = max_eta_s
        self.now_fn = now_fn
        self._coverage_bad_since: float | None = None
        self._lag_bad_since: float | None = None
        # (time, {file: lag}, {file: (confirmed offset, generation)}) for files over the lag
        # threshold only, oldest first.
        self._lag_samples: list[tuple[float, dict[str, int], dict[str, tuple[int, int]] | None]] = []

    def _catch_up(
        self, now: float, over: dict[str, int], progress: dict[str, tuple[int, int]] | None
    ) -> tuple[bool, float | None, float | None]:
        """(shrinking, eta_s, drain_bytes_per_s) for the files over the lag threshold.

        Shrinking means EVERY such file is behind by less than in EVERY sample of the last
        rate_window_s (a new low over the window), the window spans at least progress_span_s, and
        each file's ETA at its window rate is at most max_eta_s. A file absent from a sample was
        under the threshold then, so it grew: not shrinking. One stalled file therefore keeps
        offset_lag even while a bigger file drains beside it.

        When the caller supplies ``progress`` (the watcher always does), each lagging file must
        also have a CONFIRMED offset that advanced since the window's oldest sample, in the same
        registry generation. A lag that falls only because the file shrank (truncation, rewrite:
        a new generation) or because an archive's decoder read ahead with nothing confirmed is not
        progress. A file with no progress entry (an archive: no confirmed decoded checkpoint to
        compare) can never be catching up (#1827 CodeRabbit round).
        """
        window = [(t, s, p) for t, s, p in self._lag_samples if now - t <= self.rate_window_s]
        if not over or not window or now - window[0][0] < self.progress_span_s:
            return False, None, None
        then, oldest, oldest_progress = window[0]
        eta_s = 0.0
        rate_total = 0.0
        for filepath, lag in over.items():
            past = [sample.get(filepath) for _t, sample, _p in window]
            if any(p is None or lag >= p for p in past):
                return False, None, None
            if progress is not None:
                now_confirmed = progress.get(filepath)
                then_confirmed = (oldest_progress or {}).get(filepath)
                if (
                    now_confirmed is None
                    or then_confirmed is None
                    or now_confirmed[1] != then_confirmed[1]
                    or now_confirmed[0] <= then_confirmed[0]
                ):
                    return False, None, None
            rate = (oldest[filepath] - lag) / (now - then)
            eta = lag / rate
            if eta > self.max_eta_s:
                return False, None, None
            rate_total += rate
            eta_s = max(eta_s, eta)
        return True, eta_s, rate_total

    def evaluate(
        self,
        *,
        active_entries_per_minute: float,
        realtime_inserts_per_minute: float,
        max_offset_lag_bytes: int,
        lag_by_file: dict[str, int] | None = None,
        progress_by_file: dict[str, tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        now = self.now_fn()
        reasons = []
        coverage_bad = (
            active_entries_per_minute > 0
            and realtime_inserts_per_minute / active_entries_per_minute < self.coverage_ratio_threshold
        )
        if coverage_bad:
            self._coverage_bad_since = now if self._coverage_bad_since is None else self._coverage_bad_since
            if now - self._coverage_bad_since >= self.alert_after_s:
                reasons.append("coverage_drop")
        else:
            self._coverage_bad_since = None

        lag_bad = max_offset_lag_bytes > self.lag_threshold_bytes
        over = (
            {f: lag for f, lag in lag_by_file.items() if lag > self.lag_threshold_bytes}
            if lag_by_file is not None
            else {}
        )
        progress = (
            {f: progress_by_file[f] for f in over if f in progress_by_file} if progress_by_file is not None else None
        )
        shrinking, eta_s, drain_rate = self._catch_up(now, over, progress) if lag_bad else (False, None, None)
        self._lag_samples = [(t, s, p) for t, s, p in self._lag_samples if now - t <= self.rate_window_s]
        self._lag_samples.append((now, over, progress))
        state = CATCH_UP_NONE
        if lag_bad:
            self._lag_bad_since = now if self._lag_bad_since is None else self._lag_bad_since
            state = CATCH_UP_BEHIND
            if now - self._lag_bad_since >= self.alert_after_s:
                # Net progress (see _catch_up) is published as catch_up.state = catching_up,
                # never as an alert reason (BrainBar and the health verdict make an unknown alert
                # reason a "needs you"). Anything else is offset_lag at once, because the episode
                # clock kept running throughout.
                state = CATCH_UP_CATCHING_UP if shrinking else CATCH_UP_STALLED
                if not shrinking:
                    reasons.append("offset_lag")
        else:
            self._lag_bad_since = None

        return {
            "alerting": bool(reasons),
            "alert_reasons": reasons,
            "catch_up": {
                "state": state,
                "eta_s": eta_s if shrinking else None,
                "drain_bytes_per_s": drain_rate if shrinking else None,
                "lagging_files": len(over),
            },
        }


# ── Offset Registry ──────────────────────────────────────────────────────────


_OFFSET_TOMBSTONES_KEY = "__brainlayer_offset_tombstones__"
_OFFSET_TOMBSTONE_RETENTION_S = 24 * 60 * 60


def _lock_offset_registry_file(lock_file) -> None:
    """Acquire an exclusive advisory lock on POSIX or Windows."""
    if fcntl is not None:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is None:
        raise OSError("no supported offset-registry file lock is available")
    lock_file.seek(0, os.SEEK_END)
    if lock_file.tell() == 0:
        lock_file.write(b"\0")
        lock_file.flush()
    lock_file.seek(0)
    while True:
        try:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EAGAIN}:
                raise
            time.sleep(0.05)


def _unlock_offset_registry_file(lock_file) -> None:
    """Release the platform-specific advisory registry lock."""
    lock_file.seek(0)
    if fcntl is not None:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    elif msvcrt is not None:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


class OffsetRegistry:
    """Persists file read offsets so we resume after restart.

    Stored as JSON: {filepath: {offset, inode, mtime}}
    Atomic writes via tmpfile + rename.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._removed: dict[str, dict[str, int | float]] = {}
        self._dirty_paths: set[str] = set()
        self._dirty = False
        self._last_prune_complete = True
        self.checkpoint_refused_count_total = 0
        self._load()

    def _refuse_checkpoint(self, filepath: str, generation: int, barrier: int) -> None:
        self.checkpoint_refused_count_total += 1
        logger.warning("Watcher checkpoint refused: %s generation=%s barrier=%s", filepath, generation, barrier)

    def revive(self, filepath: str) -> bool:
        """Admit a returned source above its tombstone before attaching batch generations."""
        if filepath not in self._removed:
            return False
        try:
            inode = Path(filepath).stat().st_ino
        except OSError:
            return False
        if inode <= 0:
            return False
        self.mark_rewind(filepath, inode)
        return True

    def is_tombstoned(self, filepath: str) -> bool:
        return filepath in self._removed

    @staticmethod
    def _sanitize_tombstones(raw: object) -> dict[str, dict[str, int | float]]:
        """Load legacy timestamps and validated generation-aware tombstones."""
        if not isinstance(raw, dict):
            return {}
        sanitized: dict[str, dict[str, int | float]] = {}
        for filepath, raw_tombstone in raw.items():
            if not isinstance(filepath, str):
                continue
            if isinstance(raw_tombstone, (int, float)) and not isinstance(raw_tombstone, bool):
                removed_at = float(raw_tombstone)
                generation = 0
                inode = 0
            elif isinstance(raw_tombstone, dict):
                raw_removed_at = raw_tombstone.get("removed_at")
                raw_generation = raw_tombstone.get("generation", 0)
                raw_inode = raw_tombstone.get("inode", 0)
                if not isinstance(raw_removed_at, (int, float)) or isinstance(raw_removed_at, bool):
                    continue
                if not isinstance(raw_generation, int) or isinstance(raw_generation, bool) or raw_generation < 0:
                    continue
                if not isinstance(raw_inode, int) or isinstance(raw_inode, bool) or raw_inode < 0:
                    continue
                removed_at = float(raw_removed_at)
                generation = raw_generation
                inode = raw_inode
            else:
                continue
            if math.isfinite(removed_at):
                sanitized[filepath] = {
                    "removed_at": removed_at,
                    "generation": generation,
                    "inode": inode,
                }
        return sanitized

    @staticmethod
    def _entry_generation(entry: object) -> int:
        """Return a validated rewind generation for one registry entry."""
        if not isinstance(entry, dict):
            return 0
        generation = entry.get("generation", 0)
        if isinstance(generation, int) and not isinstance(generation, bool) and generation >= 0:
            return generation
        return 0

    def _load(self):
        try:
            with open(self.path) as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                loaded = {}
            tombstones = loaded.pop(_OFFSET_TOMBSTONES_KEY, {})
            self._data = loaded
            self._removed = self._sanitize_tombstones(tombstones)
        except (OSError, json.JSONDecodeError):
            self._data = {}
            self._removed = {}

    def get(self, filepath: str) -> tuple[int, int]:
        """Return (offset, inode) for a file. (0, 0) if unknown."""
        entry = self._data.get(filepath, {})
        return entry.get("offset", 0), entry.get("inode", 0)

    def generation(self, filepath: str) -> int:
        """Return the current rewind generation for a file."""
        return self._entry_generation(self._data.get(filepath))

    def fingerprint(self, filepath: str) -> str | None:
        """Identity of the bytes before the stored offset, or None for a legacy entry (#1656)."""
        entry = self._data.get(filepath)
        value = entry.get("fingerprint") if isinstance(entry, dict) else None
        return value if isinstance(value, str) and value else None

    def checkpoint_mtime(self, filepath: str) -> float | None:
        """Wall-clock time the stored offset was last confirmed, if recorded."""
        entry = self._data.get(filepath)
        value = entry.get("mtime") if isinstance(entry, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
        return None

    def set(
        self,
        filepath: str,
        offset: int,
        inode: int,
        *,
        generation: int | None = None,
        fingerprint: str | None = None,
        archive: dict[str, int] | None = None,
    ):
        """Update offset for a file, optionally preserving its validated generation."""
        current_generation = self._entry_generation(self._data.get(filepath))
        preserve_generation = generation is not None
        if generation is None:
            generation = current_generation
        elif not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        elif generation < current_generation:
            self._refuse_checkpoint(filepath, generation, current_generation)
            return
        tombstone = self._removed.get(filepath)
        valid_inode = isinstance(inode, int) and not isinstance(inode, bool) and inode > 0
        if tombstone is not None and valid_inode:
            if preserve_generation and generation <= int(tombstone["generation"]):
                self._refuse_checkpoint(filepath, generation, int(tombstone["generation"]))
                return
            if not preserve_generation:
                generation = max(generation, int(tombstone["generation"]) + 1, time.time_ns())
        entry: dict[str, Any] = {
            "offset": offset,
            "inode": inode,
            "mtime": time.time(),
            "generation": generation,
        }
        if fingerprint:
            entry["fingerprint"] = fingerprint
        if archive is None and generation == current_generation:
            archive = self.archive(filepath)
            if archive and fingerprint != self.fingerprint(filepath):
                archive.pop("complete_offset", None)
        if archive is not None:
            entry["archive"] = dict(archive)
        self._data[filepath] = entry
        if tombstone is None or valid_inode:
            self._removed.pop(filepath, None)
        self._dirty_paths.add(filepath)
        self._dirty = True

    def flush(self) -> bool:
        """Atomically write to disk. Returns True on success."""
        if not self._dirty:
            return True
        tmp_path = None
        try:
            mkdir_runtime_directory(self.path.parent)
            lock_path = self.path.with_name(f"{self.path.name}.lock")
            with lock_path.open("a+b") as lock_file:
                _lock_offset_registry_file(lock_file)
                try:
                    try:
                        with self.path.open() as registry_file:
                            disk_data = json.load(registry_file)
                    except FileNotFoundError:
                        disk_data = {}
                    except (OSError, UnicodeError, json.JSONDecodeError) as error:
                        logger.warning("Failed to read offset registry before merge: %s", error)
                        return False
                    if not isinstance(disk_data, dict):
                        logger.warning("Failed to read offset registry before merge: expected a JSON object")
                        return False

                    disk_tombstones = disk_data.pop(_OFFSET_TOMBSTONES_KEY, {})
                    tombstones = self._sanitize_tombstones(disk_tombstones)
                    for filepath, local_tombstone in self._removed.items():
                        disk_tombstone = tombstones.get(filepath)
                        if disk_tombstone is None or (
                            int(local_tombstone["generation"]),
                            float(local_tombstone["removed_at"]),
                        ) > (
                            int(disk_tombstone["generation"]),
                            float(disk_tombstone["removed_at"]),
                        ):
                            tombstones[filepath] = local_tombstone

                    merged = dict(disk_data)
                    for filepath in self._dirty_paths:
                        local_entry = self._data.get(filepath)
                        if not isinstance(local_entry, dict):
                            continue
                        local_mtime = local_entry.get("mtime", 0)
                        tombstone = tombstones.get(filepath)
                        if tombstone is not None:
                            local_generation = self._entry_generation(local_entry)
                            if local_generation <= int(tombstone["generation"]):
                                self._refuse_checkpoint(filepath, local_generation, int(tombstone["generation"]))
                                merged.pop(filepath, None)
                                continue
                        disk_entry = disk_data.get(filepath)
                        if not isinstance(disk_entry, dict):
                            merged[filepath] = local_entry
                            tombstones.pop(filepath, None)
                            continue
                        local_generation = self._entry_generation(local_entry)
                        disk_generation = self._entry_generation(disk_entry)
                        if local_generation > disk_generation:
                            merged[filepath] = local_entry
                            tombstones.pop(filepath, None)
                            continue
                        if local_generation < disk_generation:
                            self._refuse_checkpoint(filepath, local_generation, disk_generation)
                            continue
                        same_inode = local_entry.get("inode", 0) == disk_entry.get("inode", 0)
                        if same_inode:
                            if local_entry.get("offset", 0) >= disk_entry.get("offset", 0):
                                merged[filepath] = local_entry
                                tombstones.pop(filepath, None)
                        elif local_mtime >= disk_entry.get("mtime", 0):
                            merged[filepath] = local_entry
                            tombstones.pop(filepath, None)
                    for filepath, tombstone in list(tombstones.items()):
                        disk_entry = merged.get(filepath)
                        if isinstance(disk_entry, dict):
                            newer_generation = self._entry_generation(disk_entry) > int(tombstone["generation"])
                            if newer_generation:
                                tombstones.pop(filepath, None)
                                continue
                        merged.pop(filepath, None)
                    tombstone_cutoff = time.time() - _OFFSET_TOMBSTONE_RETENTION_S
                    tombstones = {
                        filepath: tombstone
                        for filepath, tombstone in tombstones.items()
                        if float(tombstone["removed_at"]) >= tombstone_cutoff
                    }

                    fd, tmp_path = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
                    with os.fdopen(fd, "w") as registry_file:
                        persisted = dict(merged)
                        if tombstones:
                            persisted[_OFFSET_TOMBSTONES_KEY] = tombstones
                        json.dump(persisted, registry_file)
                        registry_file.flush()
                        os.fsync(registry_file.fileno())
                    os.replace(tmp_path, self.path)
                    directory_fd = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                    self._data = merged
                    self._removed = tombstones
                    self._dirty_paths.clear()
                finally:
                    _unlock_offset_registry_file(lock_file)
            self._dirty = False
            return True
        except OSError as e:
            logger.warning("Failed to flush offset registry: %s", e)
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False

    def remove(self, filepath: str):
        """Remove tracking for a file."""
        removed_entry = self._data.pop(filepath, None)
        existing_tombstone = self._removed.get(filepath)
        entry_generation = self._entry_generation(removed_entry)
        existing_generation = int(existing_tombstone["generation"]) if existing_tombstone else 0
        inode = removed_entry.get("inode", 0) if isinstance(removed_entry, dict) else 0
        if not isinstance(inode, int) or isinstance(inode, bool) or inode < 0:
            inode = 0
        self._removed[filepath] = {
            "removed_at": time.time(),
            "generation": max(entry_generation + 1, existing_generation, time.time_ns()),
            "inode": inode or (int(existing_tombstone["inode"]) if existing_tombstone else 0),
        }
        self._dirty_paths.discard(filepath)
        self._dirty = True

    def mark_rewind(self, filepath: str, inode: int) -> int:
        """Start a newer offset generation so a confirmed rewind may move backward."""
        current_generation = self._entry_generation(self._data.get(filepath))
        tombstone = self._removed.get(filepath)
        tombstone_generation = int(tombstone["generation"]) if tombstone else 0
        generation = max(current_generation + 1, tombstone_generation + 1, time.time_ns())
        self._data[filepath] = {
            "offset": 0,
            "inode": inode,
            "mtime": time.time(),
            "generation": generation,
        }
        self._removed.pop(filepath, None)
        self._dirty_paths.add(filepath)
        self._dirty = True
        return generation

    @staticmethod
    def _has_unavailable_symlink_ancestor(candidate: Path, root: Path) -> bool:
        """Return True when a path crosses a symlink whose target is unavailable."""
        ancestor = candidate
        while ancestor != root and ancestor.is_relative_to(root):
            try:
                ancestor_mode = ancestor.lstat().st_mode
            except FileNotFoundError:
                ancestor = ancestor.parent
                continue
            except OSError:
                return True
            if stat.S_ISLNK(ancestor_mode):
                try:
                    target_mode = ancestor.stat().st_mode
                except OSError:
                    return True
                target_type_matches = stat.S_ISREG(target_mode) if ancestor == candidate else stat.S_ISDIR(target_mode)
                if not target_type_matches:
                    return True
            ancestor = ancestor.parent
        return False

    @staticmethod
    def _has_live_parent_evidence(candidate: Path, live_parent_dirs: AbstractSet[Path]) -> bool:
        """Require a live transcript in the tracked file's containing directory."""
        parent = candidate.parent
        try:
            if not parent.is_dir():
                return False
        except OSError:
            return False
        return parent in live_parent_dirs

    @property
    def last_prune_complete(self) -> bool:
        """Whether the last prune safely evaluated every tracked root."""
        return self._last_prune_complete

    def has_stale_entries_under(self, new_dirs: AbstractSet[str], live_files: list[str]) -> bool:
        """Whether a tracked entry that is not a live file has its parent on the path to one of new_dirs.

        That is the one shape a prune could act on that a newly appeared directory can create:
        a returning volume brings its directories back with the deleted files' registry entries
        still pointing under them. The relation is the one `prune_missing_files` itself uses as
        live evidence -- `_has_live_parent_evidence` accepts the entry's parent being ANY
        ancestor of a live file -- so a volume that remounts with live files only in a
        subdirectory of the stale entry's parent (new dir `r/sub`, stale entry `r/gone.jsonl`)
        is prunable and must re-trigger too. String prefixes, not pathlib, for the same reason
        as the caller; new_dirs is small (the directories that appeared since the last poll).
        """
        live = set(live_files)
        candidates = tuple(new_dirs)
        for filepath in self._data:
            if filepath in live:
                continue
            parent = filepath.rpartition(os.sep)[0]
            prefix = f"{parent}{os.sep}"
            if any(directory == parent or directory.startswith(prefix) for directory in candidates):
                return True
        return False

    def prune_missing_files(
        self,
        active_roots: list[Path],
        active_files: list[str | Path] | None = None,
        *,
        physical_files: dict[str, str] | None = None,
    ) -> int:
        """Drop deleted offsets only when a sibling file proves the root is mounted."""
        self._last_prune_complete = True
        live_files: list[Path] = []
        candidates = active_files if active_files is not None else list(self._data)
        for filepath in candidates:
            physical = (physical_files or {}).get(str(filepath), str(filepath))
            candidate = Path(os.path.abspath(os.path.expanduser(physical)))
            try:
                if candidate.is_file():
                    live_files.append(candidate)
            except OSError:
                continue
        live_parent_dirs = {parent for live_file in live_files for parent in live_file.parents}

        root_availability: dict[Path, bool] = {}
        for root in active_roots:
            candidate_root = Path(os.path.abspath(os.path.expanduser(str(root))))
            try:
                root_availability[candidate_root] = candidate_root.is_dir() and candidate_root in live_parent_dirs
            except OSError:
                root_availability[candidate_root] = False

        missing: list[str] = []
        for filepath in self._data:
            candidate = Path(os.path.abspath(os.path.expanduser(filepath)))
            matching_roots = [root for root in root_availability if candidate == root or candidate.is_relative_to(root)]
            if not matching_roots:
                continue
            most_specific_depth = max(len(root.parts) for root in matching_roots)
            most_specific_roots = [root for root in matching_roots if len(root.parts) == most_specific_depth]
            if not any(root_availability[root] for root in most_specific_roots):
                self._last_prune_complete = False
                continue
            if any(self._has_unavailable_symlink_ancestor(candidate, root) for root in most_specific_roots):
                self._last_prune_complete = False
                continue
            if not self._has_live_parent_evidence(candidate, live_parent_dirs):
                self._last_prune_complete = False
                continue
            try:
                physical = (physical_files or {}).get(filepath, filepath)
                candidate_mode = Path(physical).stat().st_mode
            except FileNotFoundError:
                missing.append(filepath)
            except OSError:
                self._last_prune_complete = False
                continue
            else:
                if not stat.S_ISREG(candidate_mode):
                    missing.append(filepath)
        for filepath in missing:
            self.remove(filepath)
        return len(missing)

    def archive(self, filepath: str) -> dict[str, int] | None:
        marker = self._data.get(filepath, {}).get("archive")
        if isinstance(marker, dict) and all(
            type(marker.get(k)) is int and marker[k] >= 0 for k in ("size", "mtime_ns", "ino")
        ):
            return dict(marker)
        return None


# ── JSONL Tailer ─────────────────────────────────────────────────────────────


class OversizedJSONLRecordError(ValueError):
    """A single JSONL record exceeded the configured in-memory safety ceiling."""


class JSONLTailer:
    """Tail-follows a single JSONL file from a stored offset.

    Handles partial writes: buffers incomplete lines until a newline arrives.
    Validates JSON before yielding and stops before corrupt records so callers
    can surface the failure without checkpointing unparsed bytes.
    Detects file rewinds (checkpoint restore) when file shrinks.
    """

    def __init__(
        self,
        filepath: str,
        offset: int = 0,
        max_record_bytes: int | None = None,
        *,
        resume_fingerprint: str | None = None,
        resume_checkpoint_mtime: float | None = None,
    ):
        self.filepath = filepath
        self.offset = offset
        self.max_record_bytes = max_record_bytes
        self._buffer = b""
        self.first_record = None
        self.rewound = False  # Set to True when rewind detected
        self.replaced = False  # Set when bytes before the offset changed under the same inode
        self.rewind_old_offset = 0
        self.rewind_new_offset = 0
        self.last_error: OSError | json.JSONDecodeError | UnicodeDecodeError | OversizedJSONLRecordError | None = None
        self.failed_record: bytes | None = None
        # Last consumed bytes ending at `offset`, and a digest of file[0:min(HEAD, offset)].
        # `anchor` is None until verified against the file: a tailer built from a stored offset
        # trusts it only if the persisted fingerprint matches, or -- for a legacy checkpoint with
        # no fingerprint -- the file was not modified after the checkpoint was confirmed (#1656).
        self.anchor: bytes | None = b"" if offset == 0 else None
        self._head_hash = hashlib.blake2b(digest_size=16)
        self._head_len = 0
        self._resume_fingerprint = resume_fingerprint
        self._resume_checkpoint_mtime = resume_checkpoint_mtime
        # Fingerprints at consumed boundaries the registry has not confirmed yet.
        self._fingerprints: dict[int, str] = {}
        self.observed_inode = self.get_inode()
        self.codex_turn_context: CodexTurnContext | None = None
        # A record this returns True for is consumed (offset, anchor, fingerprint) but never
        # emitted, and counts as a neutral source line. The watcher sets it per poll.
        self.skip_record: Callable[[dict], bool] | None = None
        self.skipped_records_total = 0

    def snapshot(self) -> tuple[int, bytes, bytes | None, Any, int]:
        """Capture everything a failed read must roll back, identity included."""
        return (self.offset, self._buffer, self.anchor, self._head_hash.copy(), self._head_len)

    @staticmethod
    def origin_snapshot() -> tuple[int, bytes, bytes | None, Any, int]:
        """The state of a tailer at byte 0, whose identity is trivially verified."""
        return (0, b"", b"", hashlib.blake2b(digest_size=16), 0)

    def restore_snapshot(self, snapshot: tuple[int, bytes, bytes | None, Any, int]) -> None:
        """Put the tailer back to a state captured by `snapshot()` before a failed read.

        Owning the assignments here keeps the buffer private and gives static analysis a typed
        parameter instead of a `tuple | None` it cannot narrow (DeepSource on #781).
        """
        self.offset, self._buffer, self.anchor, head_hash, self._head_len = snapshot
        self._head_hash = head_hash.copy()
        self._fingerprints = {end: fp for end, fp in self._fingerprints.items() if end <= self.offset}

    def _reset_identity(self) -> None:
        self.anchor = b""
        self._head_hash = hashlib.blake2b(digest_size=16)
        self._head_len = 0
        self._resume_fingerprint = None
        self._resume_checkpoint_mtime = None
        self._fingerprints = {}

    def _consume_anchor(self, consumed: bytes) -> None:
        if self.anchor is None:
            return  # unverified identity: nothing trustworthy to extend
        if self._head_len < _SOURCE_HEAD_BYTES:
            head_part = consumed[: _SOURCE_HEAD_BYTES - self._head_len]
            self._head_hash.update(head_part)
            self._head_len += len(head_part)
        self.anchor = (self.anchor + consumed[-_SOURCE_ANCHOR_BYTES:])[-_SOURCE_ANCHOR_BYTES:]

    def _remember_fingerprint(self, end_offset: int) -> None:
        if self.anchor is None:
            return
        if len(self._fingerprints) >= _MAX_PENDING_FINGERPRINTS:
            self._fingerprints.pop(min(self._fingerprints))
        self._fingerprints[end_offset] = _source_fingerprint(end_offset, self._head_hash.digest(), self.anchor)

    def fingerprint_at(self, offset: int) -> str | None:
        """Fingerprint of the bytes before `offset`, if this tailer consumed up to exactly it."""
        return self._fingerprints.get(offset)

    def forget_fingerprints_below(self, offset: int) -> None:
        self._fingerprints = {end: fp for end, fp in self._fingerprints.items() if end >= offset}

    def check_rewind(self) -> bool:
        """Check if file has shrunk (checkpoint restore). Returns True if rewound."""
        try:
            file_size = os.path.getsize(self.filepath)
        except OSError:
            return False

        effective_offset = self.offset + len(self._buffer)
        if file_size < effective_offset:
            self.rewind_old_offset = effective_offset
            self.rewind_new_offset = file_size
            self.offset = 0  # Reset to start of file
            self._buffer = b""
            self._reset_identity()
            self.rewound = True
            logger.warning(
                "Rewind detected: %s shrank from %d to %d",
                self.filepath,
                self.rewind_old_offset,
                self.rewind_new_offset,
            )
            return True
        return False

    def read_new_lines(
        self,
        max_lines: int | None = None,
        max_bytes: int | None = None,
    ) -> list[dict]:
        """Read a bounded window of new bytes and return complete parsed JSON dicts."""
        self.last_error = None
        self.failed_record = None
        # Check for rewind before reading
        self.check_rewind()

        if self.max_record_bytes is not None and self._partial_record_bytes() > self.max_record_bytes:
            return self.read_buffered_lines(max_lines=max_lines)

        lines: list[dict] = []
        skipped_at_start = self.skipped_records_total
        try:
            with self._open_window(max_bytes) as (f, remaining_bytes):
                if f is None:
                    return []
                # One pass without a skip_record predicate, exactly as before. A pass that
                # skipped records (fork copies) read fewer than max_lines emittable lines, so
                # read on through the same open window, the same byte budget, until a pass
                # skips nothing, max_lines are emitted, an error stops parsing, or the per-read
                # skip budget is spent. Every pass parses what it buffered before the next reads.
                while True:
                    wanted = None if max_lines is None else max_lines - len(lines)
                    remaining_bytes = self._fill_buffer(f, wanted, remaining_bytes)
                    if not self._buffer:
                        break
                    skipped_before = self.skipped_records_total
                    lines.extend(self.read_buffered_lines(max_lines=wanted))
                    if (
                        self.last_error is not None
                        or self.skipped_records_total == skipped_before
                        or (max_lines is not None and len(lines) >= max_lines)
                        or self.skipped_records_total - skipped_at_start >= _MAX_SKIPPED_RECORDS_PER_READ
                    ):
                        break
        except OSError as error:
            # Lines a previous pass already consumed must still reach the caller.
            self.last_error = error
            return lines

        return lines

    def _fill_buffer(self, f, max_lines: int | None, remaining_bytes: int | None) -> int | None:
        """Read from `f` until the buffer holds `max_lines` complete records or a bound stops it.

        Returns what is left of the byte window. The buffer changes only after every read
        succeeded, so an OSError leaves it as it was.
        """
        complete_lines = self._buffer.count(b"\n")
        current_record_bytes = self._partial_record_bytes()
        combined = bytearray(self._buffer)
        while remaining_bytes is None or remaining_bytes > 0:
            if max_lines is not None and complete_lines >= max_lines:
                break
            chunk_bytes = _WATCH_READ_CHUNK_BYTES
            if remaining_bytes is not None:
                chunk_bytes = min(chunk_bytes, remaining_bytes)
            if self.max_record_bytes is not None:
                record_capacity = self.max_record_bytes - current_record_bytes + 1
                if record_capacity <= 0:
                    break
                chunk_bytes = min(chunk_bytes, record_capacity)
            new_data = f.read(chunk_bytes)
            if not new_data:
                break
            combined.extend(new_data)
            if remaining_bytes is not None:
                remaining_bytes -= len(new_data)

            cursor = 0
            while True:
                newline_index = new_data.find(b"\n", cursor)
                if newline_index < 0:
                    current_record_bytes += len(new_data) - cursor
                    break
                current_record_bytes += newline_index - cursor
                complete_lines += 1
                current_record_bytes = 0
                cursor = newline_index + 1
        self._buffer = bytes(combined)
        return remaining_bytes

    def _verify_anchor(self, f) -> None:
        """Restart from 0 when the bytes we already consumed are no longer at our offset (#732).

        An appended-to JSONL never rewrites bytes before the offset, so a mismatch means the
        path now holds a different file under the same inode number -- deleted and recreated
        (ext4 reuses a freed inode at once), or replaced in place -- and resuming at the old
        offset would silently skip that much of it. check_rewind has already handled a file
        shorter than the offset. The head digest catches a rewrite whose records line up with
        the old offset and share a suffix longer than the tail (#1656). Costs two small reads
        per poll, only for files that changed.
        """
        anchor = self.anchor or b""
        expected = anchor + self._buffer[:_SOURCE_ANCHOR_BYTES]
        f.seek(self.offset - len(anchor))
        matches = f.read(len(expected)) == expected
        if matches and self.offset > len(anchor):
            f.seek(0)
            matches = hashlib.blake2b(f.read(self._head_len), digest_size=16).digest() == self._head_hash.digest()
        if not matches:
            self._restart_replaced("bytes before offset changed")

    def _verify_resumed_offset(self, f) -> None:
        """Trust a stored offset only with evidence the bytes before it are the ones we read.

        A tailer built from a checkpoint has no live anchor. Priming one from whatever is on disk
        now would vouch for a file rewritten while the watcher was down or before its first read.
        The evidence is the fingerprint persisted with the checkpoint, or -- for a checkpoint
        written before fingerprints existed -- an mtime no later than the time that checkpoint
        was confirmed, taken from the open handle AFTER the reads: any append or rewrite moves
        mtime forward, so an untouched file keeps its offset (upgrading does not re-ingest the
        corpus) while a touched one is re-read. Without either, re-read from 0 (#1656).
        """
        head_len = min(_SOURCE_HEAD_BYTES, self.offset)
        tail_start = max(0, self.offset - _SOURCE_ANCHOR_BYTES)
        f.seek(0)
        head = f.read(head_len)
        f.seek(tail_start)
        tail = f.read(self.offset - tail_start)
        expected = self._resume_fingerprint
        reason = "short read"
        if len(head) == head_len and len(tail) == self.offset - tail_start:
            head_hash = hashlib.blake2b(head, digest_size=16)
            if expected is not None:
                if _source_fingerprint(self.offset, head_hash.digest(), tail) == expected:
                    self._adopt_identity(head_hash, head_len, tail)
                    return
                reason = "persisted fingerprint does not match"
            elif self._resume_checkpoint_mtime is not None and (
                os.fstat(f.fileno()).st_mtime <= self._resume_checkpoint_mtime
            ):
                self._adopt_identity(head_hash, head_len, tail)
                return
            else:
                reason = "no persisted fingerprint and the file changed since its checkpoint"
        self._restart_replaced(reason)

    def _adopt_identity(self, head_hash: Any, head_len: int, tail: bytes) -> None:
        self.anchor = tail
        self._head_hash = head_hash
        self._head_len = head_len
        self._resume_fingerprint = None
        self._resume_checkpoint_mtime = None

    def _restart_replaced(self, reason: str) -> None:
        logger.warning(
            "Source offset not verified: %s (offset %d: %s); re-reading from 0",
            self.filepath,
            self.offset,
            reason,
        )
        self.offset = 0
        self._buffer = b""
        self._reset_identity()
        self.replaced = True

    def has_complete_buffered_line(self) -> bool:
        """Return whether an already-read complete record is waiting to be emitted."""
        return b"\n" in self._buffer

    def _count_source_line(self, end_offset: int, *, neutral: bool = False) -> None:
        self.lines_read_total = getattr(self, "lines_read_total", 0) + 1
        self.neutral_lines_total = getattr(self, "neutral_lines_total", 0) + int(neutral)
        if end_offset > getattr(self, "growth_frontier", 0):
            self.growth_lines_total = getattr(self, "growth_lines_total", 0) + 1
            self.growth_neutral_total = getattr(self, "growth_neutral_total", 0) + int(neutral)

    def read_buffered_lines(self, max_lines: int | None = None) -> list[dict]:
        """Parse complete buffered records without reading more bytes from disk."""
        lines = []
        self.last_error = None
        self.failed_record = None
        consumed_bytes = 0
        starting_offset = self.offset
        boundaries: list[int] = []

        while True:
            if max_lines is not None and len(lines) >= max_lines:
                break
            nl_idx = self._buffer.find(b"\n", consumed_bytes)
            if nl_idx < 0:
                break
            line_data = self._buffer[consumed_bytes:nl_idx]

            if not line_data.strip():
                consumed_bytes = nl_idx + 1
                self._count_source_line(starting_offset + nl_idx + 1, neutral=True)
                continue

            if self.max_record_bytes is not None and len(line_data) > self.max_record_bytes:
                self.last_error = OversizedJSONLRecordError(f"JSONL record exceeds {self.max_record_bytes} bytes")
                break

            try:
                parsed = json.loads(line_data)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                self.last_error = error
                break

            if starting_offset + consumed_bytes == 0 and getattr(self, "capture_header", False):
                from .t3_provenance import compact_codex_header

                self.first_record = compact_codex_header(parsed, nl_idx + 1)
            skipped = isinstance(parsed, dict) and self.skip_record is not None and self.skip_record(parsed)
            # A skipped record is neutral: it is neither unrecognised growth nor indexable input.
            self._count_source_line(starting_offset + nl_idx + 1, neutral=skipped)
            line_end_offset = starting_offset + nl_idx + 1
            consumed_bytes = nl_idx + 1
            if skipped:
                self.skipped_records_total += 1
                continue
            if isinstance(parsed, dict):
                parsed["_line_end_offset"] = line_end_offset
                parsed["_ingest_observed_at"] = time.time()
                lines.append(parsed)
                boundaries.append(nl_idx + 1)

        if consumed_bytes:
            # A checkpoint can land on any record end, so each one gets the fingerprint the
            # registry will persist beside that offset.
            cursor = 0
            for boundary in [*boundaries, consumed_bytes]:
                if boundary > cursor:
                    self._consume_anchor(self._buffer[cursor:boundary])
                    self._remember_fingerprint(starting_offset + boundary)
                    cursor = boundary
            self._buffer = self._buffer[consumed_bytes:]
            self.offset = starting_offset + consumed_bytes

        if self.last_error is not None and b"\n" in self._buffer:
            failed_end = self._buffer.index(b"\n") + 1
            self.failed_record = self._buffer[:failed_end]
        elif self.max_record_bytes is not None and self._partial_record_bytes() > self.max_record_bytes:
            self.last_error = OversizedJSONLRecordError(f"JSONL record exceeds {self.max_record_bytes} bytes")

        return lines

    def discard_failed_record(self) -> tuple[int, int, bytes] | None:
        """Advance over a failed complete record after the caller durably quarantines it."""
        if self.failed_record is None or not self._buffer.startswith(self.failed_record):
            return None
        start_offset = self.offset
        record = self.failed_record
        self._consume_anchor(record)
        self._buffer = self._buffer[len(record) :]
        self.offset += len(record)
        self._remember_fingerprint(self.offset)
        self.failed_record = None
        self.last_error = None
        return start_offset, self.offset, record

    def _partial_record_bytes(self) -> int:
        last_newline = self._buffer.rfind(b"\n")
        return len(self._buffer) if last_newline < 0 else len(self._buffer) - last_newline - 1

    def get_inode(self) -> int:
        """Return the inode of the file, or 0 if not accessible."""
        try:
            return os.stat(self.filepath).st_ino
        except OSError:
            return 0

    @contextmanager
    def _open_window(self, max_bytes):
        with open(self.filepath, "rb") as f:
            if self.anchor is None:
                self._verify_resumed_offset(f)
            elif self.offset:
                self._verify_anchor(f)
            f.seek(self.offset + len(self._buffer))
            yield f, max_bytes if max_bytes is not None and max_bytes > 0 else None


# ── Batch Indexer ────────────────────────────────────────────────────────────


def _entry_source(item: dict) -> tuple:
    """Only entries from the same file generation can advance one another's checkpoint."""
    return (
        item.get("_source_file"),
        item.get("_source_inode"),
        item.get("_source_generation"),
        item.get("_source_epoch"),
    )


class BatchIndexer:
    """Accumulates parsed JSONL lines and flushes to a callback.

    Flushes when batch_size lines accumulate or flush_interval_ms elapses.
    Thread-safe: multiple tailers can feed into one indexer.
    """

    def __init__(
        self,
        on_flush: Callable[[list[dict]], dict[str, int] | None],
        batch_size: int = 10,
        flush_interval_ms: int = 100,
        on_confirm_batch: Callable[[dict[str, int], list[dict]], None] | None = None,
        on_flush_start: Callable[[], None] | None = None,
    ):
        self.on_flush = on_flush
        self.batch_size = batch_size
        self.flush_interval_ms = flush_interval_ms
        self.on_confirm_batch = on_confirm_batch
        self.on_flush_start = on_flush_start
        self._buffer: list[dict] = []
        # Keep successful deferrals out of size-triggered flushes: a busy neighbour
        # must neither retry them on every add nor reset their retry clock.
        self._deferred: list[dict] = []
        self._deferred_sources: set[str] = set()
        self._last_retry = time.monotonic()
        self._lock = threading.RLock()
        self._last_flush = time.monotonic()
        self.total_flushed = 0
        self.total_outputs = 0
        self.total_failed_inputs = 0
        self.total_fallbacks = 0
        self.failed_sources: dict[tuple, list[dict]] = {}
        self._failure_details: dict[tuple, dict] = {}
        self.queue_publish_failed = False
        self.checkpoint_held: ArchiveCheckpointHeldError | None = None

    @property
    def batch_held(self) -> bool:
        """The last flush kept its whole batch; reading on would only grow it."""
        return self.queue_publish_failed or self.checkpoint_held is not None

    def add(self, items: list[dict]):
        """Add parsed lines to the buffer."""
        if not items:
            return
        with self._lock:
            if self.failed_sources:
                for item in items:
                    self.failed_sources.get(_entry_source(item), self._buffer).append(item)
            else:
                self._buffer.extend(items)
            if len(self._buffer) >= self.batch_size:
                self._do_flush()

    def tick(self):
        """Check if flush interval has elapsed. Call periodically."""
        with self._lock:
            now = time.monotonic()
            if self._deferred and (now - self._last_retry) * 1000 >= self.flush_interval_ms:
                self._resume_deferred()
            elif (now - self._last_flush) * 1000 < self.flush_interval_ms:
                return
            if self._buffer:
                self._do_flush()

    def flush(self):
        """Force flush remaining items."""
        with self._lock:
            if self.batch_held:
                self._do_flush()
                return
            retry = list(self.failed_sources)
            self._resume_deferred()
            if self._buffer:
                self._do_flush()
            # One attempt per blocked prefix per poll, never in a neighbour's batch.
            for source in retry:
                if self.batch_held:
                    break
                self._buffer = self.failed_sources.pop(source)
                self._do_flush()

    def discard_rewound_failures(self, filepath: str, inode: int, generation: int) -> None:
        """A replacement inode may still need its predecessor's only copy."""
        with self._lock:
            for source in list(self.failed_sources):
                path, old_inode, old_generation, _ = source
                if path == filepath and old_inode == inode and old_generation < generation:
                    del self.failed_sources[source]
                    self._failure_details.pop(source, None)

    def _resume_deferred(self) -> None:
        self._last_retry = time.monotonic()
        self._buffer[:0] = self._deferred
        self._deferred.clear()
        self._deferred_sources.clear()

    def _park_deferred(self, entries: list[dict]) -> None:
        self._deferred.extend(entries)
        self._deferred_sources.update(
            item["_source_file"] for item in entries if isinstance(item.get("_source_file"), str)
        )

    def has_deferred_source(self, filepath: str) -> bool:
        with self._lock:
            return filepath in self._deferred_sources

    def deferred_health(self) -> dict:
        """Age since the watcher first read the oldest retained entry in this process."""
        with self._lock:
            now = time.time()
            oldest = min((item.get("_ingest_observed_at", now) for item in self._deferred), default=None)
            return {
                "files": len(self._deferred_sources),
                "entries": len(self._deferred),
                "oldest_age_s": round(max(0.0, now - oldest), 3) if oldest is not None else None,
            }

    def has_buffered_source(self, filepath: str) -> bool:
        """Return whether unconfirmed buffered entries came from filepath."""
        with self._lock:
            return (
                filepath in self._deferred_sources
                or any(source[0] == filepath for source in self.failed_sources)
                or any(item.get("_source_file") == filepath for item in self._buffer)
            )

    def _do_flush(self):
        """Internal flush — must be called with _lock held."""
        batch = self._buffer
        self._last_flush = time.monotonic()
        count = len(batch)
        self.queue_publish_failed = False
        self.checkpoint_held = None
        try:
            if self.on_flush_start:
                self.on_flush_start()
            result = self.on_flush(batch)
            deferred_entries = self._deferred_entries(batch, result)
            watermarks = self._confirmed_watermarks(batch, result, deferred_entries)
            if watermarks and self.on_confirm_batch:
                self.on_confirm_batch(watermarks, batch)
            self._park_deferred(deferred_entries)
            self._buffer = []
            self.total_fallbacks += getattr(result, "fallbacks", 0)
            self.total_flushed += count - len(deferred_entries)
            self.total_outputs += getattr(result, "inserted", count)
        except WatcherQueuePublishError as error:
            # Storage failure applies to the entire flush. Leave all offsets
            # unconfirmed and try again in a later poll, without singleton writes
            # or poison-record quarantine.
            logger.error("Watcher queue publication failed (%d items): %s", count, type(error).__name__)
            self.queue_publish_failed = True
            self.total_failed_inputs += count
        except ArchiveCheckpointHeldError as error:
            self._hold_checkpoint(error, count)
            self.total_failed_inputs += count
        except Exception as e:
            logger.error("Batch flush failed (%d items), isolating inputs: %s", count, type(e).__name__)
            self.total_failed_inputs += self._isolate_failed_flush(batch, e)
        finally:
            # A whole-batch hold temporarily moves a retry out of failed_sources.
            if not self.batch_held and len(self._failure_details) > len(self.failed_sources):
                for source in self._failure_details.keys() - self.failed_sources.keys():
                    del self._failure_details[source]

    def _hold_checkpoint(self, error: ArchiveCheckpointHeldError, count: int) -> None:
        """Keep the batch as it is: a later entry of the same file must not confirm past the refused one.

        It is not a poison record, so it does not count toward quarantine.
        """
        logger.error("Watcher checkpoint held (%d items): %s", count, type(error).__name__)
        self.checkpoint_held = error

    def linkage_holds(self) -> dict[str, float]:
        """{source file: earliest hold start} for entries the flush deferred for T3 linkage.

        Only the last flush's deferral tag counts: the bridge clears it on every attempt, so an
        entry deferred for any other reason (an unreadable T3 runtime, a failed write) is not here.
        """
        from .t3_provenance import T3_LINKAGE_HOLD_KEY

        holds: dict[str, float] = {}
        with self._lock:
            for item in self._deferred:
                started = item.get(T3_LINKAGE_HOLD_KEY)
                source = item.get("_source_file")
                if isinstance(source, str) and isinstance(started, (int, float)) and math.isfinite(started):
                    holds[source] = min(holds.get(source, started), started)
        return holds

    def retained_failed_input_count(self) -> int:
        """Return currently retained flush-failed inputs without counting retry attempts."""
        with self._lock:
            return sum(map(len, self.failed_sources.values())) + (len(self._buffer) if self.batch_held else 0)

    def held_file_failures(self) -> list[dict]:
        with self._lock:
            return [
                {**self._failure_details[source], "retained_count": len(items)}
                for source, items in self.failed_sources.items()
                if source[0]
            ]

    def flush_failure_health(self) -> dict:
        """Called under the flush lock too. Never expose a failed input or exception message."""
        with self._lock:
            counts: Counter[str] = Counter()
            for (path, *_), items in self.failed_sources.items():
                if path:
                    counts[path] += len(items)
            if self.batch_held:
                counts.update(item["_source_file"] for item in self._buffer if item.get("_source_file"))
        if not counts:
            return {}
        return {
            "flush_failure_count": len(counts),
            "flush_failures": [
                {"file_path": path, "retained_count": count}
                for path, count in counts.most_common(_MAX_HEALTH_FAILURE_DETAILS)
            ],
        }

    def _deferred_entries(self, batch: list[dict], result: dict[str, int] | None) -> list[dict]:
        requested = getattr(result, "deferred_entries", None)
        if not requested:
            return []
        batch_ids = {id(item) for item in batch}
        requested_ids = {id(item) for item in requested}
        if not requested_ids.issubset(batch_ids):
            raise ValueError("flush callback deferred an entry outside the current batch")
        return [item for item in batch if id(item) in requested_ids]

    def _confirmed_watermarks(
        self,
        batch: list[dict],
        result: dict[str, int] | None,
        deferred_entries: list[dict] | None = None,
    ) -> dict[str, int]:
        if isinstance(result, dict):
            deferred_sources = {
                str(item["_source_file"])
                for item in deferred_entries or []
                if isinstance(item.get("_source_file"), str)
            }
            return {
                str(source_file): int(offset)
                for source_file, offset in result.items()
                if str(source_file) not in deferred_sources
            }
        return {}

    def _isolate_failed_flush(self, batch: list[dict], batch_error: Exception) -> int:
        # The transcript is the durable retry source. Never write unmasked text to quarantine.
        failed: dict[tuple, list[dict]] = {}
        errors: dict[tuple, str] = {}
        waiting: set[tuple] = set()
        deferred: list[dict] = []
        confirmed_items: list[dict] = []
        confirmed: dict[str, int] = {}
        outputs = fallbacks = 0
        for item in batch:
            source = _entry_source(item)
            # Publish only the uninterrupted prefix of each source. Leave other files free
            # to make progress, even when one record fails on every retry.
            if source in failed:
                failed[source].append(item)
                continue
            if source in waiting:
                deferred.append(item)
                continue
            if len(batch) == 1:
                failed[source] = [item]
                errors[source] = type(batch_error).__name__
                continue
            try:
                result = self.on_flush([item])
            except WatcherQueuePublishError as error:
                logger.error("Watcher queue publication failed during flush isolation: %s", type(error).__name__)
                self.queue_publish_failed = True
                return len(batch)
            except ArchiveCheckpointHeldError as error:
                self._hold_checkpoint(error, len(batch))
                return len(batch)
            except Exception as exc:
                failed[source] = [item]
                errors[source] = type(exc).__name__
                continue
            fallbacks += getattr(result, "fallbacks", 0)
            deferred_entries = self._deferred_entries([item], result)
            item_watermarks = self._confirmed_watermarks([item], result, deferred_entries)
            for source_file, offset in item_watermarks.items():
                confirmed[source_file] = max(confirmed.get(source_file, 0), offset)
            deferred.extend(deferred_entries)
            if deferred_entries:
                waiting.add(source)
                outputs += getattr(result, "inserted", 0)
                continue
            confirmed_items.append(item)
            outputs += getattr(result, "inserted", 1)

        if confirmed and self.on_confirm_batch:
            self.on_confirm_batch(confirmed, confirmed_items)
        self.total_outputs += outputs
        self._park_deferred(deferred)
        self.total_fallbacks += fallbacks
        self.total_flushed += len(batch) - sum(map(len, failed.values())) - len(deferred)
        self._buffer = []
        for source, error_type in errors.items():
            first_seen = self._failure_details.get(source, {}).get("first_seen_at")
            if not first_seen:
                first_seen = datetime.now(timezone.utc).isoformat()
            self._failure_details[source] = {
                "file_path": source[0],
                "error_type": error_type,
                "first_seen_at": first_seen,
                "observed_at": first_seen,
            }
        self.failed_sources.update(failed)
        return len(failed)


# ── JSONL Watcher ────────────────────────────────────────────────────────────


class JSONLWatcher:
    """Watches a directory tree for .jsonl files and tail-follows them.

    Uses polling (os.scandir) rather than watchdog for simplicity in the
    prototype. The Swift DispatchSource version will use kqueue for sub-ms
    notification.

    Usage:
        watcher = JSONLWatcher(
            watch_dir="~/.claude/projects/",
            registry_path="~/.local/share/brainlayer/offsets.json",
            on_flush=my_callback,
        )
        watcher.start()  # blocking
    """

    def __init__(
        self,
        watch_dir: str | Path | None = None,
        registry_path: str | Path | None = None,
        on_flush: Callable[[list[dict]], dict[str, int] | None] | None = None,
        on_rewind: Callable[[str, str, int, int], None] | None = None,
        on_tick: Callable[[], None] | None = None,
        watch_roots: list[WatchRoot] | None = None,
        db_path: str | Path | None = None,
        # >=30s batching, per the R3 constraint: a discovery pass over the real corpus
        # measures ~1s and a steady-state poll ~2.4s, so the old 1.0s default meant the
        # loop never slept. 30s is the constraint's floor and the lowest-latency value that
        # satisfies it. (60s was tried to clear the <5% idle-CPU soak gate; it did not --
        # the shipping code measures 6.41% -- so the extra latency bought nothing and the
        # gate is left failing honestly rather than tuned around.)
        # Not clamped here: the in-process tests drive poll_once through a real loop at
        # 0.01-0.05s and a 30s floor in the constructor would stall the suite, not the
        # burn. The floor is enforced at the boundary a deployed value crosses -- the
        # `watch` command -- by enforce_min_poll_interval() above.
        poll_interval_s: float = MIN_WATCH_POLL_INTERVAL_S,
        batch_size: int = 10,
        flush_interval_ms: int = 100,
        registry_flush_interval_s: float = 5.0,
        health_path: str | Path | None = None,
        coverage_watchdog: CoverageWatchdog | None = None,
        max_lines_per_file: int = 100,
        catch_up_budget_s: float | None = None,
    ):
        from .codex_zst import zst_enabled, zst_limits

        self._zst_enabled = zst_enabled()
        self._zst_limits = zst_limits() if self._zst_enabled else (0, 0)
        if watch_roots is not None:
            self.watch_roots = [WatchRoot(root.provider, root.path, root.glob_pattern) for root in watch_roots]
        elif watch_dir is not None:
            self.watch_roots = [WatchRoot("claude", Path(watch_dir).expanduser())]
        else:
            self.watch_roots = default_watch_roots()
        self.watch_dir = self.watch_roots[0].resolved_path if self.watch_roots else Path(".")
        self.on_rewind = on_rewind
        self.on_tick = on_tick
        registry = (
            Path(registry_path).expanduser() if registry_path else Path.home() / ".local/share/brainlayer/offsets.json"
        )
        self.registry = OffsetRegistry(registry)
        self.indexer = BatchIndexer(
            on_flush=on_flush or (lambda _items: None),
            batch_size=batch_size,
            flush_interval_ms=flush_interval_ms,
            on_confirm_batch=self._advance_confirmed_batch,
            on_flush_start=self._before_flush,
        )
        self._poll_lock = threading.Lock()
        self._next_poll_activity_at: float | None = None
        self._poll_activity_written = False
        self._completed_health: str | None = None
        self._zero_write_alarm_sent = False
        self._unfinished_since: datetime | None = None
        self._last_confirmed_batch_at: datetime | None = None
        self.poll_interval_s = poll_interval_s
        self.registry_flush_interval_s = registry_flush_interval_s
        self.max_lines_per_file = max(1, max_lines_per_file)
        if catch_up_budget_s is None:
            self.catch_up_budget_s = _watch_catch_up_budget_s()
        elif math.isfinite(catch_up_budget_s):
            self.catch_up_budget_s = max(0.0, catch_up_budget_s)
        else:  # nan/inf would set no deadline at all: the env path's fallback, loudly
            logger.warning(
                "Invalid catch_up_budget_s=%r; using default %s", catch_up_budget_s, _DEFAULT_WATCH_CATCHUP_BUDGET_S
            )
            self.catch_up_budget_s = _DEFAULT_WATCH_CATCHUP_BUDGET_S
        self._catch_up_rounds = 0
        self._catch_up_s = 0.0
        self.max_read_bytes_per_file = _watch_read_window_bytes()
        self.max_record_bytes = _watch_max_record_bytes()
        self._tailers: dict[str, JSONLTailer] = {}
        self._file_providers: dict[str, str] = {}
        self._physical_files: dict[str, str] = {}
        self._codex_sessions: dict[str, tuple] = {}
        self._running = False
        self._codex_headers: dict = {}
        # (mtime, size, inode) per file, so an unchanged file costs nothing on the next
        # poll. Discovery already stats every file, so this is free to collect. The inode is
        # load-bearing, not decoration: rotation is only detected inside _ensure_tailer /
        # read_new_lines, which a skip never reaches, so without it a file replaced at the
        # same path with the same size and mtime would be skipped forever and its content
        # never ingested.
        self._current_file_stats: dict[str, tuple[float, int, int]] = {}
        self._observed_file_stats: dict[str, tuple[float, int, int]] = {}
        # The same stat in the tailer's exact (size, mtime_ns, inode) form, for proof checks.
        self._archive_stats: dict[str, tuple[int, int, int]] = {}
        self._refused_archives: dict[str, tuple[int, int, int]] = {}
        # Denylist verdicts memoised for the duration of one poll. is_denylisted() expands
        # globs and can read file content to attribute subagents; a warm sweep of the real
        # corpus costs ~0.8s, and poll_once was evaluating it four times per file. Cleared
        # every poll so a changed BRAINLAYER_INGEST_DENYLIST is still picked up promptly.
        self._denylist_memo: dict[str, bool] = {}
        self._denylist_dir_memo: dict[str, bool] = {}
        self._file_ingestion_failures: dict[str, dict[str, Any]] = {}
        self._failure_behind_hold: tuple[str, dict[str, Any]] | None = None
        self._quarantined_record_count_total = 0
        self._quarantined_records: list[dict[str, Any]] = []
        self._pending_quarantined_offsets: dict[str, list[tuple[int, int, int, int]]] = {}
        # {file: (read end, offset that must be confirmed first, inode, generation)}: a no-entry
        # tail whose checkpoint waits for the entries ahead of it (_retry_discarded_progress).
        self._pending_discarded_progress: dict[str, tuple[int, int, int, int]] = {}
        # Sources confirmed gone (lstat ENOENT). Their tailer and registry checkpoint are kept;
        # a path leaves the set when discovery sees it again (#732).
        self._vanished_sources: set[str] = set()
        self._vanished_source_count_total = 0
        # Claude Code fork copies (entries carrying forkedFrom) skipped because BrainLayer
        # already holds the parent session. Parent verdicts are cached for one poll only.
        self._fork_parent_held: dict[str, bool] = {}
        self._fork_copies_skipped_total = 0
        self._fork_copy_files: dict[str, dict[str, Any]] = {}
        self.log_destinations = {"stdout": describe_stream_destination(1), "stderr": describe_stream_destination(2)}
        self._stop = threading.Event()
        self._last_registry_flush = time.monotonic()
        self.health_path = Path(health_path).expanduser() if health_path else None
        self._growth = {}
        self._growth_backfill = {}
        if self.health_path and self.health_path.exists():
            try:
                restored = json.loads(self.health_path.read_text())
                prior = restored.get("source_growth", {})
                backfill = restored.get("growth_backfill", {})
                if isinstance(backfill, dict):
                    self._growth_backfill = {
                        k: v
                        for k, v in backfill.items()
                        if isinstance(k, str)
                        and isinstance(v, dict)
                        and ("compressed" not in v or isinstance(v["compressed"], bool))
                        and ("frontier_known" not in v or isinstance(v["frontier_known"], bool))
                        and ("physical_size" not in v or type(v["physical_size"]) is int and v["physical_size"] >= 0)
                        and all(
                            type(v.get(field)) is int and v[field] >= 0 for field in ("frontier", "inode", "generation")
                        )
                    }
                for provider in {r.provider for r in self.watch_roots} & _GROWTH_PROVIDERS:
                    state = prior.get(provider)
                    if (
                        isinstance(state, dict)
                        and _growth_timestamp(state.get("since"))
                        and _growth_timestamp(state.get("last_line_at", state.get("since")))
                        and isinstance(state.get("alerting"), bool)
                        and isinstance(state.get("samples"), list)
                        and all(
                            isinstance(s, list)
                            and len(s) == 2
                            and _growth_timestamp(s[0])
                            and type(s[1]) is int
                            and s[1] >= 0
                            for s in state["samples"]
                        )
                    ):
                        state.setdefault("last_line_at", max([state["since"], *[s[0] for s in state["samples"]]]))
                        self._growth[provider] = state
            except (OSError, ValueError, AttributeError):
                logger.warning("Could not restore source growth window", exc_info=True)
        self._growth_poll = {}
        self._growth_activity = {}
        self.db_path = Path(db_path).expanduser() if db_path else None
        self.coverage_watchdog = coverage_watchdog or CoverageWatchdog()
        self._health_window_started = time.monotonic()
        self._health_window_started_epoch = time.time()
        self._health_entries_seen = 0
        self._health_output_at_start = 0
        # A vanished root -> (monotonic time first seen gone, its newest offsets.json confirmation).
        self._root_missing: dict[str, tuple[float, float | None]] = {}
        self._db_probe_failed_since: float | None = None
        self.poll_count = 0
        self.last_poll_made_progress = False
        self._offset_prune_complete = False
        # An incomplete prune must back off rather than re-scan the registry every poll.
        # `last_prune_complete` is permanently False whenever the registry holds entries
        # whose parent directory is gone (8,744 of 21,529 on this machine), so gating only
        # on that flag meant a 10-12s full-filesystem scan on every poll, forever, pruning
        # nothing. Retrying on a timer keeps the volume-returns-later behaviour at ~0 cost.
        self.offset_prune_retry_interval_s = _watch_offset_prune_retry_interval_s()
        self._last_offset_prune_attempt = float("-inf")
        self._last_prune_parent_dirs: frozenset[str] | None = None

    def _retry_discarded_progress(self) -> None:
        """Confirm a remembered no-entry tail once every entry ahead of it is confirmed.

        Same rule as _checkpoint_discarded_progress, applied after a flush: nothing of the file
        still buffered, the confirmed offset at the last indexable line, and the same tailer, inode
        and generation that read the bytes. Never past the read end the tailer recorded.
        """
        for filepath, (read_end, required, inode, generation) in list(self._pending_discarded_progress.items()):
            tailer = self._tailers.get(filepath)
            if (
                tailer is None
                or self.registry.generation(filepath) != generation
                or tailer.observed_inode not in (0, inode)
                or tailer.offset < read_end
            ):
                self._pending_discarded_progress.pop(filepath, None)
                continue
            if (
                self.indexer.has_buffered_source(filepath)
                or self._pending_quarantined_offsets.get(filepath)
                or filepath in self._file_ingestion_failures
                or self.registry.get(filepath)[0] < required
            ):
                continue
            self._pending_discarded_progress.pop(filepath, None)
            self._advance_confirmed_offsets({filepath: (read_end, inode, generation)})

    def _advance_confirmed_offsets(self, confirmations: dict[str, tuple[int, int, int]]) -> None:
        advanced = False
        for filepath, (offset, source_inode, source_generation) in confirmations.items():
            current_offset, _current_inode = self.registry.get(filepath)
            fingerprint = self._confirmed_fingerprint(filepath, offset, source_inode)
            archive = self._confirmed_archive(filepath, offset)
            compressed = self._physical_files.get(filepath, filepath).endswith(".zst")
            # A recreated decoder cannot vouch for an older batch until replay catches up.
            # Keep the prior checkpoint; never turn a proven archive into a legacy entry.
            if (compressed and (fingerprint is None or archive is None)) or (
                self._zst_enabled and self.registry.archive(filepath) is not None and fingerprint is None
            ):
                continue
            if offset >= current_offset:
                self.registry.set(
                    filepath,
                    offset,
                    source_inode,
                    generation=source_generation,
                    fingerprint=fingerprint,
                    archive=archive,
                )
                if offset > current_offset and self.registry.get(filepath) == (offset, source_inode):
                    advanced = True
                self._advance_quarantined_offsets(filepath, source_inode, source_generation)
        if advanced:
            self._record_poll_progress()

    def _prune_persisted_growth_backfill(self) -> None:
        """Drop a plain file's backfill marker once offsets.json holds an offset past its frontier.

        Called right after a registry flush. The marker lives in watcher-health.json and the
        checkpoint in offsets.json, flushed on different clocks. Dropping the marker on a READ (or
        an unflushed confirmed) offset let a restart re-read from the on-disk offset with no marker,
        take the whole file as a fresh backfill, and miss every line after the original frontier
        (#1827 round 1; catch-up made a full read in one poll reachable for any file size).
        """
        for filepath, marker in list(self._growth_backfill.items()):
            # A known frontier is a logical (decoded) offset for both representations, the same
            # unit as the registry checkpoint. An unknown archive frontier is left to decoded EOF.
            if not marker.get("frontier_known", not marker.get("compressed", False)):
                continue
            if (
                self.registry.generation(filepath) == marker["generation"]
                and self.registry.get(filepath)[0] >= marker["frontier"]
            ):
                self._growth_backfill.pop(filepath, None)

    def _confirmed_fingerprint(self, filepath: str, offset: int, source_inode: int) -> str | None:
        tailer = self._tailers.get(filepath)
        if tailer is None or tailer.observed_inode != source_inode:
            return None
        fingerprint = tailer.fingerprint_at(offset)
        if fingerprint is None and hasattr(tailer, "decoder") and tailer.offset == offset and tailer.anchor is not None:
            fingerprint = _source_fingerprint(offset, tailer._head_hash.digest(), tailer.anchor)
        tailer.forget_fingerprints_below(offset)
        return fingerprint

    def _advance_confirmed_batch(self, watermarks: dict[str, int], batch: list[dict]) -> None:
        """Confirm only offsets produced by the file generation currently being tailed."""
        current_confirmations: dict[str, tuple[int, int, int]] = {}
        for filepath, reported_offset in watermarks.items():
            tailer = self._tailers.get(filepath)
            if tailer is None:
                continue
            current_inode = tailer.observed_inode
            current_generation = self.registry.generation(filepath)
            eligible_offsets = [
                item["_line_end_offset"]
                for item in batch
                if item.get("_source_file") == filepath
                and item.get("_source_inode") == current_inode
                and item.get("_source_generation") == current_generation
                and (
                    not hasattr(tailer, "_confirmation_epoch")
                    or item.get("_source_epoch") == tailer._confirmation_epoch
                )
                and isinstance(item.get("_line_end_offset"), int)
                and item["_line_end_offset"] <= reported_offset
            ]
            if eligible_offsets:
                current_confirmations[filepath] = (max(eligible_offsets), current_inode, current_generation)
        self._advance_confirmed_offsets(current_confirmations)

    def _advance_quarantined_offsets(self, filepath: str, source_inode: int, source_generation: int) -> None:
        """Advance over consecutive durably quarantined records after prior bytes confirm."""
        pending = self._pending_quarantined_offsets.get(filepath)
        if not pending:
            return
        current_offset, current_inode = self.registry.get(filepath)
        current_generation = self.registry.generation(filepath)
        if current_generation != source_generation or current_inode not in (0, source_inode):
            return
        remaining: list[tuple[int, int, int, int]] = []
        for start_offset, end_offset, pending_inode, pending_generation in sorted(pending):
            if (pending_inode, pending_generation) != (source_inode, source_generation):
                remaining.append((start_offset, end_offset, pending_inode, pending_generation))
                continue
            if current_offset < start_offset:
                remaining.append((start_offset, end_offset, pending_inode, pending_generation))
                continue
            if end_offset > current_offset:
                fingerprint = self._confirmed_fingerprint(filepath, end_offset, pending_inode)
                archive = self._confirmed_archive(filepath, end_offset)
                if self._physical_files.get(filepath, filepath).endswith(".zst") and (
                    fingerprint is None or archive is None
                ):
                    remaining.append((start_offset, end_offset, pending_inode, pending_generation))
                    continue
                self.registry.set(
                    filepath,
                    end_offset,
                    pending_inode,
                    generation=pending_generation,
                    fingerprint=fingerprint,
                    archive=archive,
                )
                current_offset = end_offset
        if remaining:
            self._pending_quarantined_offsets[filepath] = remaining
        else:
            self._pending_quarantined_offsets.pop(filepath, None)

    def provider_for_file(self, filepath: str) -> str:
        if self._denylisted(filepath):
            return "unknown"

        provider = self._file_providers.get(filepath)
        if provider:
            return provider

        path = Path(filepath).expanduser().resolve(strict=False)
        for root in self.watch_roots:
            root_path = root.resolved_path.resolve(strict=False)
            if path == root_path or path.is_relative_to(root_path):
                return root.provider
        return "unknown"

    def _discover_jsonl_files(self) -> list[str]:
        """Find all .jsonl files under each watched project, including nested session artifacts."""
        discovered: list[tuple[float, str, str]] = []
        self._file_providers = {}
        self._physical_files = {}
        include_zst = self._zst_enabled
        self._current_file_stats = {}
        self._archive_stats = {}
        self._denylist_memo = {}
        self._denylist_dir_memo = {}
        for root in self.watch_roots:
            root_path = root.resolved_path
            if not root_path.exists():
                continue
            try:
                bases = [root_path]
                if root.provider == "claude" and root.glob_pattern == "**/*.jsonl":
                    bases = [path for path in root_path.iterdir() if path.is_dir()]
                for base in bases:
                    entries = _iter_jsonl_files(
                        base,
                        root.glob_pattern,
                        skip_dir=self._denylisted_dir,
                        include_zst=include_zst and root.provider == "codex",
                    )
                    for physical, stat_file in entries:
                        if physical.endswith(".jsonl.zst") and not (include_zst and root.provider == "codex"):
                            continue
                        path = str(logical_jsonl_path(physical)) if include_zst else physical
                        if self._denylisted(physical):
                            continue
                        # Prefer the plain representation while Codex atomically publishes its sibling.
                        if include_zst:
                            if path in self._physical_files and physical != path:
                                continue
                            self._physical_files[path] = physical
                        if self._denylisted(path):
                            continue
                        try:
                            stat_result = stat_file()
                            mtime = stat_result.st_mtime
                        except OSError as e:
                            logger.debug("Skipping JSONL file during discovery after stat failure: %s: %s", path, e)
                            continue
                        self._current_file_stats[path] = (mtime, stat_result.st_size, stat_result.st_ino)
                        if include_zst:
                            self._archive_stats[path] = (
                                stat_result.st_size,
                                stat_result.st_mtime_ns,
                                stat_result.st_ino,
                            )
                        discovered.append((mtime, path, root.provider))
                        self._publish_poll_activity()
            except OSError:
                continue
        discovered.sort(key=lambda item: item[0], reverse=True)
        files = list(dict.fromkeys(path for _mtime, path, provider in discovered))
        self._file_providers = {path: provider for _mtime, path, provider in discovered}
        return files

    def _denylisted(self, filepath: str) -> bool:
        """Memoised is_denylisted() for one poll cycle. See _denylist_memo."""
        cached = self._denylist_memo.get(filepath)
        if cached is None:
            cached = is_denylisted(filepath)
            self._denylist_memo[filepath] = cached
        return cached

    def _denylisted_dir(self, dirpath: str) -> bool:
        """Memoised is_directory_denylisted() for one poll cycle; prunes discovery subtrees."""
        cached = self._denylist_dir_memo.get(dirpath)
        if cached is None:
            cached = is_directory_denylisted(dirpath)
            self._denylist_dir_memo[dirpath] = cached
        return cached

    def _can_skip_unchanged(self, filepath: str) -> bool:
        """Return whether this poll may skip a file whose bytes cannot have moved.

        Discovery already stats every file, so comparing (mtime, size) against the poll
        that last drained the file is free. Without this, every poll opened and read all
        ~12,700 tracked files; with it, an idle corpus costs only the discovery walk.

        The gate is deliberately conservative -- it refuses to skip whenever the file
        might still owe us bytes, because a false skip stalls a session silently:
          * no tailer yet, so the file has never been read at all;
          * the tailer is behind the file's size (a read capped by max_lines_per_file or
            max_read_bytes_per_file leaves the stat unchanged but the tailer short);
          * a complete line is still buffered from the previous read;
          * quarantined offsets or a recorded ingestion failure are still pending;
        """
        previous = self._observed_file_stats.get(filepath)
        current = self._current_file_stats.get(filepath)
        if previous is None or current is None or previous != current:
            return False
        tailer = self._tailers.get(filepath)
        _mtime, size, inode = current
        # One expression, evaluated in order: `tailer is not None` guards every attribute
        # access after it, exactly as the sequential early-returns did.
        #
        # `offset == size` and not `>= size`: a tailer AHEAD of EOF believes it read more
        # bytes than the file holds, which is the signature of a truncation. Skipping there
        # bypasses check_rewind -- the checkpoint-restore path that soft-archives reverted
        # chunks. Only a tailer exactly at EOF has provably nothing left to read.
        return (
            tailer is not None
            and not self.registry.is_tombstoned(filepath)
            and (tailer.decoded_eof and not tailer._buffer if hasattr(tailer, "decoded_eof") else tailer.offset == size)
            and tailer.observed_inode in (0, inode)
            and not tailer.has_complete_buffered_line()
            and (not hasattr(tailer, "decoder") or tailer._verified_archive_stat == self._archive_stats.get(filepath))
            and not self._pending_quarantined_offsets.get(filepath)
            and filepath not in self._file_ingestion_failures
        )

    def _failed_generation(self, filepath: str, tailer: JSONLTailer) -> bool:
        if not self.indexer.failed_sources:
            return False
        return (
            filepath,
            tailer.observed_inode,
            self.registry.generation(filepath),
            getattr(tailer, "_confirmation_epoch", None),
        ) in self.indexer.failed_sources

    def _catch_up_position(self, filepath: str) -> tuple[int, int] | None:
        """(offset, buffered bytes) when this file may take a catch-up round, else None.

        Only a plain JSONL file already read this poll, behind its discovered size or holding
        a complete buffered line, with nothing pending against it. Compressed archives keep their
        own per-poll admission budget (zst files/bytes) and never take catch-up rounds; a file
        with a recorded failure or quarantined offsets waits for its normal turn, so a file that
        fails every read cannot spin the budget.
        """
        tailer = self._tailers.get(filepath)
        stats = self._current_file_stats.get(filepath)
        if (
            tailer is None
            or stats is None
            or hasattr(tailer, "decoder")
            or self._physical_files.get(filepath, filepath).endswith(".zst")
            or tailer.filepath != self._physical_files.get(filepath, filepath)
            or filepath in self._file_ingestion_failures
            or self.indexer.has_deferred_source(filepath)
            or self._failed_generation(filepath, tailer)
            or self._pending_quarantined_offsets.get(filepath)
            or filepath in self._vanished_sources
            or self._denylisted(filepath)
        ):
            return None
        if tailer.offset < stats[1] or tailer.has_complete_buffered_line():
            return tailer.offset, len(tailer._buffer)
        return None

    def _poll_order(self, files: list[str]) -> Iterator[str]:
        """Every discovered file once, then catch-up rounds over only the files still behind.

        The first pass is the poll as it always was, so every file gets its turn before any
        file gets a second one. Then, while catch_up_budget_s lasts, each file still behind its
        discovered size gets one more max_lines_per_file slice per round, round-robin. No new
        discovery walk: admission to a round uses this poll's stats, so a live file stops taking
        rounds once it reaches the size it had at discovery. The last slice may still read records
        appended since (same slice code, same checkpoint rules, so they simply arrive early). A
        file whose round moved nothing leaves the rounds for this poll.

        A whole-batch hold stops all rounds. An isolated failure stops only that generation.
        """
        self._catch_up_rounds = 0
        self._catch_up_s = 0.0
        yield from files
        if self.catch_up_budget_s <= 0:
            return
        started = time.monotonic()
        deadline = started + self.catch_up_budget_s
        behind = files
        try:
            while True:
                behind = [f for f in behind if self._catch_up_position(f) is not None]
                if not behind or self.indexer.batch_held or self._stop.is_set():
                    return
                self._catch_up_rounds += 1
                moved = []
                for filepath in behind:
                    # stop() ends the rounds: the slice in flight finished, the final flush follows.
                    if time.monotonic() >= deadline or self.indexer.batch_held or self._stop.is_set():
                        return
                    before = self._catch_up_position(filepath)
                    if before is None:
                        continue
                    yield filepath
                    if self._catch_up_position(filepath) not in (before, None):
                        moved.append(filepath)
                behind = moved
        finally:
            self._catch_up_s = time.monotonic() - started

    def _normalize_lines(self, filepath: str, new_lines: list[dict]) -> list[dict]:
        provider = self.provider_for_file(filepath)
        compressed = provider == "codex" and self._physical_files.get(filepath, filepath).endswith(".zst")
        tailer = self._tailers.get(filepath)
        if compressed and tailer is not None and tailer.first_record is not None:
            self._codex_headers[filepath] = tailer.first_record
            if tailer.session_identity is not None:
                self._codex_sessions[filepath] = tailer.session_identity
        normalized = []
        for line in new_lines:
            if compressed and line.get("type") == "session_meta":
                payload = line.get("payload") or {}
                self._codex_sessions[filepath] = (payload.get("id"), payload.get("cwd"))
            entry = normalize_provider_entry(line, provider)
            if not entry and provider == "claude":
                entry = dict(line)
            if not entry:
                continue
            if compressed:
                native_id, cwd = self._codex_sessions.get(filepath, (None, None))
                entry["codex_native_session_id"] = native_id
                entry["cwd"] = cwd
                entry["_compressed_archive"] = True
                entry["_codex_header"] = self._codex_headers.get(filepath)
            entry["_source_file"] = filepath
            entry["_provider"] = provider
            entry["_ingest_observed_at"] = line.get("_ingest_observed_at", time.time())
            if isinstance(line.get("_line_end_offset"), int):
                entry["_line_end_offset"] = line["_line_end_offset"]
            model_provider = line.get("_author_model_provider")
            if model_provider:
                entry["_author_model_provider"] = model_provider
            model = line.get("_author_model")
            if model and entry.get("type") == "assistant" and isinstance(entry.get("message"), dict):
                entry["message"] = {**entry["message"], "model": model}
                entry["_author_model_source"] = line.get("_author_model_source")
            normalized.append(entry)
        return normalized

    def _parent_session_held(self, session_id: str) -> bool:
        """Whether the WATCHER already wrote rows for `session_id`; cached for the current poll.

        Only watcher rows count (source='realtime_watcher', or a recorded source_end_offset):
        the Stop hook writes a source='realtime' row for every session at every Stop, before
        the watcher has read a line of it, so any-row would vouch for a transcript never indexed.
        Read-only and fail-closed: no DB path, a missing table or column, a locked or unreadable
        DB all answer False, so the fork's copies are ingested as before. Never skip on a guess.
        """
        cached = self._fork_parent_held.get(session_id)
        if cached is not None:
            return cached
        held = False
        if self.db_path is not None:
            try:
                conn = sqlite3.connect(readonly_uri(self.db_path), uri=True, timeout=1)
                try:
                    held = (
                        conn.execute(
                            "SELECT 1 FROM chunks WHERE conversation_id = ?"
                            " AND (source = 'realtime_watcher' OR source_end_offset IS NOT NULL) LIMIT 1",
                            (session_id,),
                        ).fetchone()
                        is not None
                    )
                finally:
                    conn.close()
            except sqlite3.Error:
                logger.debug("Fork parent lookup failed for %s; ingesting its copies", session_id, exc_info=True)
                held = False
        self._fork_parent_held[session_id] = held
        return held

    def _parent_transcript_intact(self, parent_path: str) -> bool:
        """Whether the parent file on disk is still the one the registry has been reading.

        A parent rewritten, truncated or deleted before the watcher finished it no longer
        holds the turns its fork copied, so skipping those copies would lose them (red-team
        1828 R1; CodeRabbit r4617993065). Skip only when the parent is FULLY READ: its
        confirmed offset equals its current size, so every turn the fork copied is already
        indexed and a later loss of the parent takes nothing away. A partly read parent
        (behind, or a live one with new bytes) ingests the copies as before, and content
        dedupe merges them. Also refuse when a rewind generation was ever recorded for it
        (mark_rewind) or when the registry has no inode for it or a different one than this
        poll's stat (never registered, or replaced).
        """
        stats = self._current_file_stats.get(parent_path)
        if stats is None:
            return False
        confirmed_offset, registry_inode = self.registry.get(parent_path)
        return (
            self.registry.generation(parent_path) == 0
            and registry_inode != 0
            and registry_inode == stats[2]
            # Fully read: the copies then add nothing a later parent loss could take away.
            and confirmed_offset == stats[1]
        )

    def _fork_copy_skipper(self, filepath: str) -> Callable[[dict], bool] | None:
        """The skip_record predicate for a Claude transcript: drop copies of a held parent.

        Claude Code writes a fork (/side, a resumed fork) as the parent's entries copied under
        the new sessionId, each stamped forkedFrom={sessionId: <immediate parent>, messageUuid},
        followed by the fork's own entries without it. The copies are the parent's content,
        already in BrainLayer under the parent's conversation_id when the parent was indexed;
        reading them again only feeds content dedupe. A copy is skipped only when ALL hold:
        the parent transcript <fork dir>/<parent>.jsonl was discovered this poll and is not
        denylisted; it is still the file the registry has been reading AND the watcher has
        confirmed it to its current size (_parent_transcript_intact); and the watcher has
        written rows for the parent. Otherwise the copies ingest as before, so a fork that is
        the only remaining copy -- parent file gone, elsewhere, excluded, rewritten, or not yet
        fully read -- is never lost.
        """
        if self.provider_for_file(filepath) != "claude" or self.db_path is None:
            return None
        file_stem = Path(filepath).stem
        fork_dir = Path(filepath).parent

        def skip(entry: dict) -> bool:
            forked_from = entry.get("forkedFrom")
            if not isinstance(forked_from, dict):
                return False
            parent = forked_from.get("sessionId")
            if not isinstance(parent, str) or not UUID_RE.match(parent):
                return False
            # A record naming its own session as its parent is not a copy of another one.
            if parent in (entry.get("sessionId"), file_stem):
                return False
            # Discovery stat'd every live file this poll: membership is the per-poll stat.
            parent_path = str(fork_dir / f"{parent}.jsonl")
            if parent_path not in self._current_file_stats or self._denylisted(parent_path):
                return False
            if not self._parent_transcript_intact(parent_path):
                return False
            if not self._parent_session_held(parent):
                return False
            self._fork_copies_skipped_total += 1
            progress = self._fork_copy_files.setdefault(filepath, {"skipped": 0})
            progress["parent_session_id"] = parent
            progress["parent_path"] = parent_path
            progress["skipped"] += 1
            return True

        return skip

    def _fork_copy_health(self, files: list[str]) -> list[dict[str, Any]]:
        live = set(files)
        for filepath in [path for path in self._fork_copy_files if path not in live]:
            self._fork_copy_files.pop(filepath, None)
        rows = []
        for filepath, progress in sorted(self._fork_copy_files.items()):
            tailer = self._tailers.get(filepath)
            stats = self._current_file_stats.get(filepath)
            parent_path = progress.get("parent_path")
            parent_stats = self._current_file_stats.get(parent_path) if parent_path else None
            rows.append(
                {
                    "path": filepath,
                    "parent_session_id": progress.get("parent_session_id"),
                    "copies_skipped": progress.get("skipped", 0),
                    "offset": tailer.offset if tailer else self.registry.get(filepath)[0],
                    "size": stats[1] if stats else None,
                    # The skip relies on the watcher reading the parent in full: show how far it is.
                    "parent_path": parent_path,
                    "parent_confirmed_offset": self.registry.get(parent_path)[0] if parent_path else None,
                    "parent_size": parent_stats[1] if parent_stats else None,
                }
            )
        return rows[:_MAX_HEALTH_FORK_FILES]

    def _annotate_codex_author_context(
        self,
        filepath: str,
        tailer: "JSONLTailer",
        new_lines: list[dict],
        read_start_offset: int,
        source_inode: int,
    ) -> None:
        """Stamp each raw Codex record with the model context in force when it was written.

        The context lives on the tailer, keyed to the exact (inode, offset) it describes,
        so a read that does not continue precisely where the last one ended rebuilds it
        from the file instead of inheriting it. The stamp travels on the entry itself, so
        deferred and retried entries keep the author they were read with.
        """
        if self.provider_for_file(filepath) != "codex":
            return
        context = tailer.codex_turn_context
        if context is None or context.inode != source_inode or context.offset != read_start_offset:
            context = scan_codex_turn_context(filepath, read_start_offset, source_inode)
        for line in new_lines:
            context = fold_codex_turn_context(context, line)
            if context.model:
                line["_author_model"] = context.model
                line["_author_model_source"] = "codex_turn_context"
            if context.model_provider:
                line["_author_model_provider"] = context.model_provider
        tailer.codex_turn_context = CodexTurnContext(source_inode, tailer.offset, context.model, context.model_provider)

    def _checkpoint_discarded_progress(
        self,
        filepath: str,
        read_start_offset: int,
        read_end_offset: int,
        normalized_lines: list[dict],
        source_inode: int,
        source_generation: int,
    ) -> None:
        """Confirm intentionally discarded bytes without crossing indexable work.

        When entries ahead of these bytes are still unconfirmed (buffered for the next flush, or
        held for T3 linkage), the frontier is remembered and retried after a flush
        (_retry_discarded_progress) instead of dropped: a finished file's no-entry tail would
        otherwise never be confirmed, because a reader at EOF reads nothing more, and since #1827
        that tail counts as lag no catch-up round can drain. A later slice with no indexable line
        extends a contiguous remembered frontier; it never confirms past what the reader read.
        """
        slice_required = max(
            (line["_line_end_offset"] for line in normalized_lines if isinstance(line.get("_line_end_offset"), int)),
            default=None,
        )
        pending = self._pending_discarded_progress.pop(filepath, None)
        if slice_required is not None:
            required_confirmed_offset = slice_required
        elif (
            pending is not None and pending[0] == read_start_offset and pending[2:] == (source_inode, source_generation)
        ):
            required_confirmed_offset = pending[1]
        else:
            required_confirmed_offset = read_start_offset
        if read_end_offset <= required_confirmed_offset:
            return
        confirmed_offset, _confirmed_inode = self.registry.get(filepath)
        if self.indexer.has_buffered_source(filepath) or confirmed_offset < required_confirmed_offset:
            self._pending_discarded_progress[filepath] = (
                read_end_offset,
                required_confirmed_offset,
                source_inode,
                source_generation,
            )
            return
        self._advance_confirmed_offsets(
            {
                filepath: (
                    read_end_offset,
                    source_inode,
                    source_generation,
                )
            }
        )

    def _record_file_ingestion_failure(
        self,
        filepath: str,
        error: BaseException,
        extra_context: dict[str, Any] | None = None,
    ) -> None:
        """Raise once per distinct failure and retain it on the health surface."""
        tailer = self._tailers.get(filepath)
        confirmed_offset, confirmed_inode = self.registry.get(filepath)
        try:
            file_size = os.path.getsize(self._physical_files.get(filepath, filepath))
        except OSError:
            file_size = None
        context = {
            "file_path": self._physical_files.get(filepath, filepath),
            "error_type": type(error).__name__,
            "error": str(error),
            "confirmed_offset": confirmed_offset,
            "confirmed_inode": confirmed_inode,
            "read_offset": tailer.offset if tailer else confirmed_offset,
            "file_size_bytes": file_size,
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_context:
            context.update(extra_context)
        fingerprint = (
            context["error_type"],
            context["error"],
            context["confirmed_offset"],
            context["read_offset"],
            context.get("disposition"),
            context.get("quarantine_path"),
        )
        previous = self._file_ingestion_failures.get(filepath)
        self._file_ingestion_failures[filepath] = {**context, "_fingerprint": fingerprint}
        if previous and previous.get("_fingerprint") == fingerprint:
            return
        try:
            raise_alarm(
                "watcher_file_ingestion_failed",
                "watcher deferred a JSONL file because bytes could not be safely parsed",
                context,
            )
        except BrainLayerAlarm as alarm:
            logger.error("Watcher file-ingestion alarm emitted without stopping watcher: %s", alarm)

    def _report_checkpoint_hold(self) -> None:
        """Keep the held archive on the health surface exactly as long as the hold lasts."""
        held = self.indexer.checkpoint_held
        for filepath, failure in list(self._file_ingestion_failures.items()):
            if failure["error_type"] == ArchiveCheckpointHeldError.__name__:
                if held is None or filepath != held.source_file:
                    self._clear_file_ingestion_failure(filepath)
                    if self._failure_behind_hold and self._failure_behind_hold[0] == filepath:
                        self._file_ingestion_failures[filepath] = self._failure_behind_hold[1]
                        self._failure_behind_hold = None
        if held is None or held.source_file is None:
            self._failure_behind_hold = None
            return
        previous = self._file_ingestion_failures.get(held.source_file)
        if previous is not None and previous["error_type"] != ArchiveCheckpointHeldError.__name__:
            self._failure_behind_hold = (held.source_file, previous)
        self._record_file_ingestion_failure(held.source_file, held)

    def _clear_file_ingestion_failure(self, filepath: str) -> None:
        self._file_ingestion_failures.pop(filepath, None)

    @staticmethod
    def _source_is_gone(filepath: str) -> bool:
        """Confirm a deletion: only lstat ENOENT counts, never a permission or I/O error."""
        try:
            os.lstat(filepath)
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return False

    def _retire_vanished_source(self, filepath: str, tailer: JSONLTailer | None) -> None:
        """Record a confirmed-deleted source once, without alarming as a parse failure (#732).

        A deleted JSONL is not unparseable bytes, so it must not reach the parse alarm or keep
        health alerting. The tailer and registry checkpoint are kept: startup pruning retires the
        checkpoint with mount evidence, and if the path comes back the tailer's anchor check
        decides whether the old offset still applies (renamed back) or not (reused inode).
        """
        self._observed_file_stats.pop(filepath, None)
        self._clear_file_ingestion_failure(filepath)
        if tailer is not None:
            tailer.last_error = None
            tailer.failed_record = None
        if filepath in self._vanished_sources:
            return
        self._vanished_sources.add(filepath)
        self._vanished_source_count_total += 1
        logger.info(
            "Watcher source vanished (deleted or renamed away): %s at offset %d",
            filepath,
            tailer.offset if tailer is not None else self.registry.get(filepath)[0],
        )

    def _quarantine_failed_record(
        self,
        filepath: str,
        tailer: JSONLTailer,
        source_inode: int,
        source_generation: int,
    ) -> bool:
        """Durably preserve one malformed record, alarm, and advance over only those bytes."""
        if tailer.failed_record is None or not (
            isinstance(tailer.last_error, (json.JSONDecodeError, UnicodeDecodeError))
            or getattr(tailer, "terminal_failure", None) == "truncated_final_record"
        ):
            return False

        record = tailer.failed_record
        start_offset = tailer.offset
        end_offset = start_offset + len(record)
        digest = hashlib.sha256(record).hexdigest()
        quarantine_dir = Path(
            os.environ.get("BRAINLAYER_WATCHER_QUARANTINE_DIR", "~/.brainlayer/quarantine")
        ).expanduser()
        quarantine_path = quarantine_dir / (
            f"watcher-parse-{Path(filepath).stem}-{start_offset}-{digest[:16]}.jsonl.bad"
        )
        temp_path: Path | None = None
        try:
            mkdir_runtime_directory(quarantine_dir)
            if not quarantine_path.exists():
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=quarantine_dir,
                    prefix=f".{quarantine_path.name}.",
                    delete=False,
                ) as handle:
                    temp_path = Path(handle.name)
                    handle.write(record)
                    handle.flush()
                    os.fsync(handle.fileno())
                temp_path.replace(quarantine_path)
                temp_path = None
                directory_fd = os.open(quarantine_dir, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            elif quarantine_path.read_bytes() != record:
                raise OSError(f"quarantine collision at {quarantine_path}")
        except OSError as error:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            tailer.last_error = error
            tailer.failed_record = None
            return False

        parse_error = tailer.last_error
        event = {
            "file_path": self._physical_files.get(filepath, filepath),
            "reason": str(tailer.last_error),
            "start_offset": start_offset,
            "end_offset": end_offset,
            "record_bytes": len(record),
            "sha256": digest,
            "quarantine_path": str(quarantine_path),
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._quarantined_record_count_total += 1
        self._quarantined_records.append(event)
        self._quarantined_records = self._quarantined_records[-_MAX_HEALTH_QUARANTINE_DETAILS:]
        self._record_file_ingestion_failure(
            filepath,
            parse_error,
            {
                "disposition": "quarantined",
                "quarantine_path": str(quarantine_path),
                "quarantined_start_offset": start_offset,
                "quarantined_end_offset": end_offset,
            },
        )
        discarded = tailer.discard_failed_record()
        if discarded is None:
            raise RuntimeError("quarantined record no longer matches the tailer buffer")
        context = tailer.codex_turn_context
        if context is not None and context.inode == source_inode and context.offset == start_offset:
            tailer.codex_turn_context = CodexTurnContext(
                source_inode,
                end_offset,
                None if b"turn_context" in record else context.model,
                context.model_provider,
            )
        self._pending_quarantined_offsets.setdefault(filepath, []).append(
            (start_offset, end_offset, source_inode, source_generation)
        )
        self._advance_quarantined_offsets(filepath, source_inode, source_generation)
        return True

    def _max_offset_lag_bytes(self, files: list[str]) -> int:
        return max(self._offset_lags(files).values(), default=0)

    def _sample_archive_progress(self) -> None:
        """Sample once per completed poll. A replacement gets a fresh tailer and baseline."""
        for path, tailer in self._tailers.items():
            if not hasattr(tailer, "decoded_eof"):
                continue
            token = self._archive_stats.get(path)
            if tailer.decoded_eof or token is None or tailer.archive_token != token:
                tailer._replacement_token = token
                tailer._last_archive_position = None
                tailer._archive_stationary = False
                continue
            if getattr(tailer, "_archive_missed_turn", False):
                continue  # Keep the last finding until its next turn.
            # Prefix verification advances the decoder before it can advance a resumed offset.
            frontier = tailer.offset + len(tailer._buffer)
            decoded = tailer.decoder.position if tailer.decoder is not None else 0
            # Draining complete buffered records advances only the parsed offset.
            position = (frontier, decoded, tailer.offset)
            tailer._archive_stationary = decoded > 0 and position == getattr(tailer, "_last_archive_position", None)
            tailer._last_archive_position = position

    def _offset_lags(self, files: list[str]) -> dict[str, int]:
        """Backlog for each outstanding file, estimated for stationary archives.

        A plain file is measured from its CONFIRMED offset (the registry checkpoint), not the read
        offset: bytes read into memory whose writes fail are not progress, so a failing write path
        can never read as catching up (#1827 round 1). Moving archives count only parsed bytes:
        a large record can fill the decoder buffer for many polls without a write being due.
        """
        lags: dict[str, int] = {}
        for filepath in files:
            if self._physical_files.get(filepath, filepath).endswith(".zst"):
                if self._archive_complete(filepath):
                    continue
                confirmed = self.registry.get(filepath)[0]
                tailer = self._tailers.get(filepath)
                if tailer is None and confirmed and self.registry.archive(filepath) is None:
                    continue  # represented cold, reported separately as held_archives
                if not hasattr(tailer, "decoded_eof") or tailer.archive_token != self._archive_stats.get(filepath):
                    token = self._refused_archives.get(filepath)
                    lags[filepath] = token[0] if token and token == self._archive_stats.get(filepath) else 0
                    continue
                pending = max(0, tailer.offset - confirmed)
                if not tailer.decoded_eof and getattr(tailer, "_archive_stationary", False):
                    # The decoder exposes no compressed cursor. Use the cached physical size
                    # as a stall estimate without adding it to or masking parsed write lag.
                    pending = max(pending, tailer.archive_token[0])
                if pending or tailer._buffer or not tailer.decoded_eof:
                    lags[filepath] = pending
                continue
            # Discovery stat'd every one of these moments ago; re-statting the whole corpus
            # here would double the syscall cost of every poll for no new information.
            cached = self._current_file_stats.get(filepath)
            if cached is not None:
                size = cached[1]
            else:
                try:
                    size = os.path.getsize(filepath)
                except OSError:
                    continue
            offset = self.registry.get(filepath)[0]
            if size > offset:
                lags[filepath] = size - offset
        return lags

    def _split_linkage_holds(self, lags: dict[str, int]) -> tuple[dict[str, int], dict[str, int], dict[str, Any]]:
        """Take bytes held for T3 linkage out of the lag: (drainable lags, read offsets, held_for_linkage).

        A T3-origin Codex session T3 has not linked yet is read but deliberately left unconfirmed
        until T3 links it or its hold window (t3_linkage_hold_window_s) ends, when the flush
        indexes it as t3-unlinked. Inside the window those read bytes are not a stall: no catch-up
        round can drain them and nobody can act on them, so they are published as
        catch_up.held_for_linkage. A paused source reports its unread tail separately there.
        Otherwise the tail is lag measured from the read offset. A hold past its window is
        not taken out: whatever keeps it unconfirmed is a real fault and stays offset_lag.
        """
        from .t3_provenance import t3_linkage_hold_window_s

        window = t3_linkage_hold_window_s()
        wall_now = time.time()
        holds = self.indexer.linkage_holds()
        drainable = dict(lags)
        read_offsets: dict[str, int] = {}
        held_files = 0
        held_bytes = 0
        held_unread = 0
        oldest_age: float | None = None
        for filepath, started in holds.items():
            lag = drainable.get(filepath)
            tailer = self._tailers.get(filepath)
            if (
                lag is None
                or tailer is None
                or hasattr(tailer, "decoder")
                or self._physical_files.get(filepath, filepath).endswith(".zst")
                or wall_now - started > window
            ):
                continue
            confirmed = self.registry.get(filepath)[0]
            size = confirmed + lag  # a plain file's lag is measured from its confirmed offset
            read = min(max(tailer.offset, confirmed), size)
            held = read - confirmed
            if held <= 0:
                continue
            held_files += 1
            held_bytes += held
            age = max(0.0, wall_now - started)
            oldest_age = age if oldest_age is None else max(oldest_age, age)
            if size > read and not self.indexer.has_deferred_source(filepath):
                drainable[filepath] = size - read
                read_offsets[filepath] = read
            else:
                held_unread += size - read
                drainable.pop(filepath)
        summary = {
            "files": held_files,
            "bytes": held_bytes,
            "unread_bytes": held_unread,
            "oldest_age_s": round(oldest_age, 1) if oldest_age is not None else None,
            "window_s": window,
        }
        return drainable, read_offsets, summary

    def _db_realtime_inserts_since_window_start(self) -> int | None:
        if not self.db_path:
            return None
        try:
            conn = sqlite3.connect(readonly_uri(self.db_path), uri=True, timeout=1)
            try:
                window_started = int(self._health_window_started_epoch)
                # Liveness first. The drain writes one row per watcher chunk it persists,
                # the table is indexed on ingested_at, and whenever it holds rows for this
                # window they are the answer. The chunk count used to be computed before
                # this check and then discarded whenever liveness won -- 0.33s of every
                # poll on the real DB, spent on a number nobody read.
                if conn.execute(
                    """
                    SELECT 1 FROM sqlite_master
                    WHERE type = 'table'
                      AND name = 'watcher_liveness_events'
                    """
                ).fetchone():
                    liveness_row = conn.execute(
                        """
                        SELECT COUNT(*) FROM watcher_liveness_events
                        WHERE ingested_at >= ?
                        """,
                        (window_started,),
                    ).fetchone()
                    liveness_count = int(liveness_row[0]) if liveness_row else 0
                    if liveness_count > 0:
                        return liveness_count
                chunk_count = 0
                for sql, params in realtime_insert_probe_statements(window_started):
                    row = conn.execute(sql, params).fetchone()
                    chunk_count += int(row[0]) if row else 0
                return chunk_count
            finally:
                conn.close()
        except sqlite3.Error:
            return None

    def _root_offset_activity(self, root: WatchRoot) -> float | None:
        """Newest offsets.json confirmation under ``root``: its last real transcript activity.

        Prune keeps an unavailable root's offsets, so this survives a restart.
        """
        base = Path(os.path.abspath(root.resolved_path))
        latest = None
        for filepath in self.registry._data:
            confirmed = self.registry.checkpoint_mtime(filepath)
            if confirmed is not None and (latest is None or confirmed > latest):
                if Path(os.path.abspath(os.path.expanduser(filepath))).is_relative_to(base):
                    latest = confirmed
        return latest

    def _missing_roots(self, now: float) -> list[str]:
        """Providers whose root had transcript activity within ROOT_EXPECTED_FOR_S and has been gone
        for ``alert_after_s``. Presence alone is not activity: a stale root deleted on purpose never
        alarms, and a recently used one stops once its last activity is that old.
        """
        missing, wall = [], time.time()
        for root in self.watch_roots:
            if root.resolved_path.is_dir():
                self._root_missing.pop(root.provider, None)
                continue
            if root.provider not in self._root_missing:  # nothing new is confirmed under a missing root
                self._root_missing[root.provider] = (now, self._root_offset_activity(root))
            since, last = self._root_missing[root.provider]
            recent = last is not None and wall - last <= ROOT_EXPECTED_FOR_S
            if recent and now - since >= self.coverage_watchdog.alert_after_s:
                missing.append(root.provider)
        return sorted(missing)

    def _growth_frontier(self, filepath: str, inode: int, generation: int) -> int:
        marker = self._growth_backfill.get(filepath)
        current = self._current_file_stats.get(filepath)
        compressed = self._physical_files.get(filepath, filepath).endswith(".zst")
        if marker and marker["generation"] == generation:
            prior_compressed = marker.get("compressed", compressed)
            frontier_known = marker.get("frontier_known", not prior_compressed)
            representation_changed = prior_compressed != compressed
            physical_size = marker.get("physical_size", 0 if prior_compressed else marker["frontier"])
            same_source = marker["inode"] == inode and (current is None or current[1] >= physical_size)
            if representation_changed:
                # An unchanged generation verifies the representation transition. A known decoded
                # frontier survives both directions, independently of the current physical bytes.
                if not frontier_known and not compressed and current is not None:
                    marker["frontier"] = current[1]
                    frontier_known = True
                marker.update(inode=inode, compressed=compressed, frontier_known=frontier_known)
                if current is not None:
                    marker["physical_size"] = current[1]
            if representation_changed or same_source:
                return marker["frontier"] if frontier_known else (1 << 63) - 1
        self._growth_backfill.pop(filepath, None)
        return 0

    def _growth_snapshot(self) -> list[str]:
        # Keep 31 minutes of samples to include a boundary poll at the 30-minute age.
        # Wall time survives restarts; no source lines while asleep/idle can meet the count.
        now = time.time()
        reasons = []
        for provider in {r.provider for r in self.watch_roots} & _GROWTH_PROVIDERS:
            lines, recognised = self._growth_poll.get(provider, (0, 0))
            state = self._growth.setdefault(
                provider, {"since": now, "last_line_at": now, "samples": [], "alerting": False}
            )
            state["samples"] = [s for s in state["samples"] if now - 1860 <= s[0] <= now]
            if now - state["last_line_at"] >= 21600:
                state.update(since=now, samples=[], alerting=False)
            if self._growth_activity.get(provider, 0):
                state["last_line_at"] = now
            if recognised:
                state.update(since=now, samples=[], alerting=False)
            else:
                if lines:
                    if not state["samples"] and not state["alerting"]:
                        state["since"] = now
                    state["samples"].append([now, lines])
                if now - state["since"] >= 1800 and sum(s[1] for s in state["samples"]) >= 200:
                    state["alerting"] = True
            state["lines_read"] = lines
            state["recognised_lines"] = recognised
            if state["alerting"]:
                reasons.append(f"growth_not_indexed:{provider}")
        return sorted(reasons)

    def _write_health_file(self, snapshot: str) -> None:
        assert self.health_path is not None
        try:
            mkdir_runtime_directory(self.health_path.parent)
            tmp_path = self.health_path.with_suffix(".tmp")
            tmp_path.write_text(snapshot, encoding="utf-8")
            tmp_path.replace(self.health_path)
        except OSError:
            logger.debug("Failed to write watcher health snapshot", exc_info=True)

    def _before_flush(self) -> None:
        self._publish_poll_activity(first=True)

    def _record_poll_progress(self) -> None:
        if self._next_poll_activity_at is None:
            return
        first_progress = self._last_confirmed_batch_at is None
        self._last_confirmed_batch_at = datetime.now(timezone.utc)
        self._publish_poll_activity(force=first_progress)

    def _publish_poll_activity(self, *, first: bool = False, force: bool = False) -> None:
        """Publish activity without advancing the timestamp beyond a measured event."""
        if self.health_path is None or self._next_poll_activity_at is None:
            return
        progress = self._last_confirmed_batch_at
        if self._completed_health is None and progress is None:
            return
        now = time.monotonic()
        if not force and now < self._next_poll_activity_at and not (first and not self._poll_activity_written):
            return
        self._next_poll_activity_at = now + _POLL_ACTIVITY_INTERVAL_S
        self._poll_activity_written = True
        if self._completed_health is None:
            payload = {
                "alert_reasons": [],
                "last_completed_at": None,
                "source_growth": self._growth,
                "growth_backfill": self._growth_backfill,
                "log_destinations": self.log_destinations,
            }
        else:
            payload = json.loads(self._completed_health)
        assert self._unfinished_since is not None
        payload.update(
            poll_count=self.poll_count,
            poll_in_progress=True,
            unfinished_since=self._unfinished_since.isoformat(),
        )
        if progress is not None:
            payload["updated_at"] = progress.isoformat()
            payload["last_confirmed_batch_at"] = payload["updated_at"]
        if self.indexer.queue_publish_failed:
            payload.update(self.indexer.flush_failure_health())
        self._write_health_file(json.dumps(payload, sort_keys=True))

    def _health_alerts(self, watchdog: dict[str, Any]) -> dict[str, Any]:
        """Combine watchdog reasons with bounded file-failure details."""
        all_failure_payloads = [
            {key: value for key, value in failure.items() if key != "_fingerprint"}
            for _filepath, failure in sorted(self._file_ingestion_failures.items())
        ]
        all_failure_payloads.extend(self.indexer.held_file_failures())
        failure_payloads = all_failure_payloads[:_MAX_HEALTH_FAILURE_DETAILS]
        failure_overflow_count = len(all_failure_payloads) - len(failure_payloads)
        alert_reasons = list(watchdog.get("alert_reasons", [])) + self._growth_snapshot()
        if all_failure_payloads and "file_ingestion_failure" not in alert_reasons:
            alert_reasons.append("file_ingestion_failure")
        if self._quarantined_record_count_total and "quarantined_record" not in alert_reasons:
            alert_reasons.append("quarantined_record")
        return {
            **watchdog,
            "alerting": bool(alert_reasons)
            or bool(watchdog.get("alerting"))
            or bool(all_failure_payloads)
            or bool(self._quarantined_record_count_total),
            "alert_reasons": alert_reasons,
            "file_ingestion_failure_count": len(all_failure_payloads),
            "file_ingestion_failures": failure_payloads,
            "file_ingestion_failures_overflow_count": failure_overflow_count,
        }

    def _write_health_snapshot(self, files: list[str]):
        if not self.health_path:
            return

        now = time.monotonic()
        elapsed = max(now - self._health_window_started, 1.0)
        normalized_entries_per_min = self._health_entries_seen / elapsed * 60.0
        outputs_per_min = (self.indexer.total_outputs - self._health_output_at_start) / elapsed * 60.0
        failed_flush_inputs_per_min = self.indexer.retained_failed_input_count() / elapsed * 60.0
        active_entries_per_min = outputs_per_min + failed_flush_inputs_per_min
        db_inserts = self._db_realtime_inserts_since_window_start()
        db_probe_failed = self.db_path is not None and db_inserts is None
        if db_inserts is not None:
            db_inserts_per_min = db_inserts / elapsed * 60.0
        elif self.db_path is not None:
            db_inserts_per_min = None
        else:
            db_inserts_per_min = outputs_per_min
        watchdog_inserts_per_min = 0.0 if db_probe_failed else db_inserts_per_min
        if not db_probe_failed:
            self._db_probe_failed_since = None
        elif self._db_probe_failed_since is None:
            self._db_probe_failed_since = now
        db_probe_failed_for_s = now - self._db_probe_failed_since if db_probe_failed else 0.0
        roots_missing = self._missing_roots(now)
        # Bytes held for T3 linkage inside their window are not lag (see _split_linkage_holds).
        lags, held_read_offsets, held_for_linkage = self._split_linkage_holds(self._offset_lags(files))
        max_lag = max(lags.values(), default=0)
        # Measured progress: a plain file's confirmed offset and its registry generation. An
        # archive has no confirmed decoded checkpoint comparable to its physical size, so it gets
        # no entry and can never read as catching up. Parsed lag or a stopped decoder can
        # still raise offset_lag (#1827).
        # A partly read file held for linkage confirms nothing until its hold ends, so its
        # progress is its read offset: the unread bytes are what is still draining.
        progress = {
            filepath: (
                held_read_offsets.get(filepath, self.registry.get(filepath)[0]),
                self.registry.generation(filepath),
            )
            for filepath in lags
            if not self._physical_files.get(filepath, filepath).endswith(".zst")
        }
        watchdog = self.coverage_watchdog.evaluate(
            active_entries_per_minute=active_entries_per_min,
            realtime_inserts_per_minute=watchdog_inserts_per_min,
            max_offset_lag_bytes=max_lag,
            lag_by_file=lags,
            progress_by_file=progress,
        )
        # The honest catch-up surface (BrainBar: "catching up, about N minutes"): total bytes
        # behind, the estimate while the lag shrinks, and what this poll's catch-up rounds did.
        watchdog["catch_up"] = {
            **watchdog.get("catch_up", {}),
            "bytes_behind": sum(lags.values()),
            # files_behind includes unfinished archives even with zero known lag bytes.
            "files_behind": len(lags),
            **({"bytes_behind_is_lower_bound": True} if len(progress) < len(lags) else {}),
            "last_poll_rounds": self._catch_up_rounds,
            "last_poll_s": round(self._catch_up_s, 3),
            "budget_s": self.catch_up_budget_s,
            # Visible, never a stall: T3-origin sessions read and waiting for T3 to link them.
            "held_for_linkage": held_for_linkage,
            "deferred": self.indexer.deferred_health(),
        }
        watchdog = self._health_alerts(watchdog)
        coverage_degraded = (
            active_entries_per_min > 0
            and watchdog_inserts_per_min / active_entries_per_min < self.coverage_watchdog.coverage_ratio_threshold
        )
        durable_writes_per_min = watchdog_inserts_per_min
        zero_write_degraded = coverage_degraded and durable_writes_per_min <= 0
        completed_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "updated_at": completed_at,
            "last_completed_at": completed_at,
            "poll_count": self.poll_count,
            "poll_in_progress": False,
            "providers": sorted({root.provider for root in self.watch_roots}),
            "source_growth": self._growth,
            "growth_backfill": self._growth_backfill,
            "files_tracked": len(files),
            "active_jsonl_entries_per_minute": active_entries_per_min,
            "normalized_jsonl_entries_per_minute": normalized_entries_per_min,
            "db_probe_failed": db_probe_failed,
            "db_probe_failed_for_s": db_probe_failed_for_s,
            "roots_missing": roots_missing,
            "db_realtime_inserts_per_minute": db_inserts_per_min,
            "plain_text_fallbacks_total": self.indexer.total_fallbacks,
            "failed_flush_inputs_per_minute": failed_flush_inputs_per_min,
            **self.indexer.flush_failure_health(),
            "watcher_chunks_output_per_minute": outputs_per_min,
            "max_offset_lag_bytes": max_lag,
            "quarantined_record_count_total": self._quarantined_record_count_total,
            "quarantined_records": list(self._quarantined_records),
            "vanished_source_count_total": self._vanished_source_count_total,
            "checkpoint_refused_count_total": self.registry.checkpoint_refused_count_total,
            "fork_copies_skipped_total": self._fork_copies_skipped_total,
            "fork_copy_files": self._fork_copy_health(files),
            **({"held_archives": self.archive_status()["represented_cold"]} if self._zst_enabled else {}),
            "log_destinations": self.log_destinations,
            **watchdog,
        }
        self._completed_health = json.dumps(payload, sort_keys=True)
        self._write_health_file(self._completed_health)

        if not zero_write_degraded:
            self._zero_write_alarm_sent = False
        elif (
            not self._zero_write_alarm_sent
            and watchdog.get("alerting") is True
            and "coverage_drop" in watchdog.get("alert_reasons", [])
        ):
            self._zero_write_alarm_sent = True
            try:
                raise_alarm(
                    "watcher_zero_writes_while_active",
                    "watcher accepted indexable JSONL input but produced zero durable realtime writes",
                    {
                        "active_jsonl_entries_per_minute": active_entries_per_min,
                        "normalized_jsonl_entries_per_minute": normalized_entries_per_min,
                        "db_probe_failed": db_probe_failed,
                        "db_realtime_inserts_per_minute": db_inserts_per_min,
                        "durable_writes_per_minute": durable_writes_per_min,
                        "failed_flush_inputs_per_minute": failed_flush_inputs_per_min,
                        "files_tracked": len(files),
                        "max_offset_lag_bytes": max_lag,
                        "providers": payload["providers"],
                        "watcher_chunks_output_per_minute": outputs_per_min,
                        "watchdog_reasons": watchdog.get("alert_reasons", []),
                    },
                )
            except BrainLayerAlarm as alarm:
                logger.error("Watcher health alarm emitted without stopping watcher: %s", alarm)

        if elapsed >= 60.0 and not zero_write_degraded:
            self._health_window_started = now
            self._health_window_started_epoch = time.time()
            self._health_entries_seen = 0
            self._health_output_at_start = self.indexer.total_outputs

    def _ensure_tailer(self, filepath: str) -> JSONLTailer:
        """Get or create a tailer for a file, respecting stored offsets."""
        physical = self._physical_files.get(filepath, filepath)
        old = self._tailers.get(filepath)
        if not physical.endswith(".zst") and self.registry.revive(filepath):
            # A live tailer still carries the old timeline's frontier after pruning.
            # Preserve its shrink notification before replay replaces that evidence.
            if old is not None and old.filepath == physical and old.observed_inode == old.get_inode():
                if old.check_rewind():
                    self._handle_rewind(filepath, old.rewind_old_offset, old.rewind_new_offset, old.get_inode())
            self._drop_tailer(filepath)
            self._pending_quarantined_offsets.pop(filepath, None)
            old = None
        if physical.endswith(".jsonl.zst") or (old is not None and old.filepath != physical):
            from .codex_zst import ZstdTailer

            token = self._archive_stats.get(filepath)
            if old is not None and old.filepath == physical and getattr(old, "archive_token", None) == token:
                return old
            reconcile_through = getattr(old, "_archive_reconcile_through", 0)
            if old is not None:
                self._drop_tailer(filepath)
            self._archive_epoch_counter = getattr(self, "_archive_epoch_counter", 0) + 1
            self._pending_quarantined_offsets.pop(filepath, None)
            offset, _inode = self.registry.get(filepath)
            tailer_type = ZstdTailer if physical.endswith(".jsonl.zst") else JSONLTailer
            fingerprint = self.registry.fingerprint(filepath)
            tailer = tailer_type(
                physical,
                offset=offset,
                max_record_bytes=self.max_record_bytes,
                resume_fingerprint=fingerprint,
            )
            tailer._confirmation_epoch = self._archive_epoch_counter
            tailer._archive_reconcile_through = max(reconcile_through, offset)
            tailer.archive_token = self._archive_stats.get(filepath)
            self._tailers[filepath] = tailer
            # Representation changes preserve the decoded checkpoint and generation.
            if physical.endswith(".zst") and offset == 0:
                # A former plain-path prune may have tombstoned this now-live archive.
                self.registry.set(filepath, offset, Path(physical).stat().st_ino, fingerprint=fingerprint)
            archive = self.registry.archive(filepath) if physical.endswith(".zst") else None
            if archive and tuple(archive[k] for k in ("size", "mtime_ns", "ino")) != self._archive_stats.get(filepath):
                archive.pop("complete_offset", None)
            self.registry.set(
                filepath,
                offset,
                tailer.observed_inode,
                generation=self.registry.generation(filepath),
                fingerprint=fingerprint,
                archive=archive,
            )
            return tailer
        if filepath in self._tailers:
            tailer = self._tailers[filepath]
            # Check inode hasn't changed (file replaced)
            current_inode = tailer.get_inode()
            stored_offset, stored_inode = self.registry.get(filepath)
            inode_changed = current_inode != 0 and (
                (stored_inode != 0 and current_inode != stored_inode)
                or (tailer.observed_inode != 0 and current_inode != tailer.observed_inode)
            )
            if inode_changed:
                # File was replaced — reset offset
                self._pending_quarantined_offsets.pop(filepath, None)
                self.registry.mark_rewind(filepath, current_inode)
                tailer = JSONLTailer(filepath, offset=0, max_record_bytes=self.max_record_bytes)
                self._tailers[filepath] = tailer
            return tailer

        stored_offset, stored_inode = self.registry.get(filepath)
        tailer = JSONLTailer(
            filepath,
            offset=stored_offset,
            max_record_bytes=self.max_record_bytes,
            resume_fingerprint=self.registry.fingerprint(filepath),
            resume_checkpoint_mtime=None
            if self.registry.fingerprint(filepath)
            else self.registry.checkpoint_mtime(filepath),
        )

        if self._zst_enabled and self.registry.archive(filepath) is not None:
            tailer._archive_reconcile_through = stored_offset
            tailer._resume_checkpoint_mtime = None
        # Verify inode matches
        current_inode = tailer.get_inode()
        if stored_inode != 0 and current_inode != 0 and current_inode != stored_inode:
            self._pending_quarantined_offsets.pop(filepath, None)
            self.registry.mark_rewind(filepath, current_inode)
            tailer = JSONLTailer(filepath, offset=0, max_record_bytes=self.max_record_bytes)

        self._tailers[filepath] = tailer
        return tailer

    def _handle_rewind(
        self,
        filepath: str,
        old_offset: int,
        new_offset: int,
        inode: int,
    ) -> None:
        """Persist a rewind and notify archival consumers."""
        session_id = Path(filepath).stem
        self._pending_quarantined_offsets.pop(filepath, None)
        generation = self.registry.mark_rewind(filepath, inode)
        self.indexer.discard_rewound_failures(filepath, inode, generation)
        logger.warning(
            "Checkpoint restore: %s (offset %d → %d)",
            session_id,
            old_offset,
            new_offset,
        )
        try:
            from .telemetry import emit

            emit(
                "brainlayer-watcher",
                {
                    "_type": "rewind_detected",
                    "session_id": session_id,
                    "file_path": filepath,
                    "old_offset": old_offset,
                    "new_offset": new_offset,
                },
            )
        except Exception:
            pass

        if self.on_rewind:
            try:
                self.on_rewind(filepath, session_id, old_offset, new_offset)
            except Exception as e:
                logger.error("Rewind callback failed: %s", e)

    def _maybe_prune_offsets(self, files: list[str]) -> None:
        """Prune deleted offsets, retrying an incomplete prune without re-scanning every poll.

        An incomplete prune retries when the evidence that blocked it might have changed --
        a new parent directory among the discovered files can supply the live-parent proof
        a previously unmounted root was missing -- and otherwise backs off onto a timer.

        Both halves are load-bearing. Without the change-detector a returning volume would
        wait out the full interval (pinned by
        test_poll_retries_pruning_after_unavailable_startup_root). Without the timer, a
        registry holding entries whose roots are gone re-scans the whole filesystem on every
        poll forever: measured at 10-12s per poll, pruning nothing after the first pass.
        """
        if self._offset_prune_complete:
            return
        # str.rpartition, not os.path.dirname or Path.parent: this runs over every
        # discovered file on every poll. Measured on 12,000 paths -- rpartition 0.8ms,
        # os.path.dirname 2.4ms, Path(p).parent 24.9ms. Complying with the pathlib
        # lint here would have cost 22ms per poll in the loop this PR just optimised.
        parent_dirs = frozenset(filepath.rpartition(os.sep)[0] for filepath in files)
        timer_elapsed = time.monotonic() - self._last_offset_prune_attempt >= self.offset_prune_retry_interval_s
        if not timer_elapsed and self._last_prune_parent_dirs is not None:
            # A changed parent-dir set used to re-trigger the scan on its own. On a live machine
            # that is every new session directory -- another agent opening a worktree fired it
            # inside the first two minutes of the 600s soak, at 7.4 CPU-seconds on the
            # efficiency cores, more than eight steady polls. The only change that can make a
            # blocked entry prunable is a NEW directory the registry already holds an entry under
            # that is not among the live files (the returning volume). Anything else waits for
            # the timer -- and that includes SHRINKAGE of the set, deliberately: when a directory
            # loses its last live file, nothing under it can be pruned (the prune requires live
            # evidence in the entry's directory tree, which just disappeared), so a scan now
            # would find exactly what the next 900 s tick finds. An orphan created that way
            # waits at most one timer interval. The remembered set moves forward either way, so
            # each new directory is judged once, not on every poll until the timer fires.
            new_dirs = parent_dirs - self._last_prune_parent_dirs
            self._last_prune_parent_dirs = parent_dirs
            if not new_dirs or not self.registry.has_stale_entries_under(new_dirs, files):
                return

        self._last_offset_prune_attempt = time.monotonic()
        self._last_prune_parent_dirs = parent_dirs
        pruned = self.registry.prune_missing_files(
            [root.resolved_path for root in self.watch_roots],
            files,
            **({"physical_files": self._physical_files} if self._zst_enabled else {}),
        )
        if pruned:
            logger.info("Pruned %d deleted files from the offset registry", pruned)
        self._offset_prune_complete = self.registry.flush() and self.registry.last_prune_complete
        if not self._offset_prune_complete:
            logger.info(
                "Offset prune incomplete (entries whose roots are not currently mounted); retrying in %.0fs",
                self.offset_prune_retry_interval_s,
            )

    def poll_once(self) -> int:
        """Run one poll cycle. Returns number of new lines found."""
        with self._poll_lock:
            if self._unfinished_since is None:
                self._unfinished_since = datetime.now(timezone.utc)
            self._next_poll_activity_at = time.monotonic() + _POLL_ACTIVITY_INTERVAL_S
            self._poll_activity_written = False
            try:
                result = self._poll_once()
                if not self.indexer.queue_publish_failed:
                    self._unfinished_since = None
                    self._last_confirmed_batch_at = None
                return result
            finally:
                self._next_poll_activity_at = None

    def _reconcile_discovered_files(self, files: list[str]) -> None:
        """Prune poll-local errors and retire tailers for disappeared or excluded files."""
        live_files = {filepath for filepath in files if not self._denylisted(filepath)}
        self._refused_archives = {
            path: token
            for path, token in self._refused_archives.items()
            if path in live_files
            and self._archive_stats.get(path) == token
            and self._physical_files[path].endswith(".zst")
        }
        self._file_ingestion_failures = {
            filepath: failure for filepath, failure in self._file_ingestion_failures.items() if filepath in live_files
        }
        self._pending_quarantined_offsets = {
            filepath: pending
            for filepath, pending in self._pending_quarantined_offsets.items()
            if filepath in live_files
        }
        self._maybe_prune_offsets(files)

        for filepath, known_tailer in list(self._tailers.items()):
            if (
                filepath not in live_files
                and filepath not in self._vanished_sources
                and not self._denylisted(filepath)
                and self._source_is_gone(filepath)
            ):
                self._retire_vanished_source(filepath, known_tailer)

        for filepath in list(self._tailers):
            if filepath not in live_files:
                self._observed_file_stats.pop(filepath, None)
                if hasattr(self._tailers[filepath], "decoder"):
                    self._drop_tailer(filepath)
            if self._denylisted(filepath):
                self._vanished_sources.discard(filepath)
                self._drop_tailer(filepath)
                self._file_providers.pop(filepath, None)
                self._pending_quarantined_offsets.pop(filepath, None)
                self.registry.remove(filepath)
                # its persisted offset is gone, so the marker could never be pruned (#1827)
                self._growth_backfill.pop(filepath, None)

    def _admit_archive_read(self, filepath: str, remaining_files: int, remaining_bytes: int) -> bool:
        from .codex_zst import queue_has_capacity

        tailer = self._tailers.get(filepath)
        if tailer is not None:
            tailer.bytes_read = 0
            # The shared budget went to files ahead of this one: no turn, so no sign of a stop.
            tailer._archive_missed_turn = remaining_files <= 0 or remaining_bytes <= 0
        if self._archive_complete(filepath):
            return False
        # An old decoded offset is representation evidence, not completeness proof.
        # Cold represented sessions are held at zero decode cost for reconciliation.
        if tailer is None and self.registry.get(filepath)[0] > 0 and self.registry.archive(filepath) is None:
            return False
        failure = self._file_ingestion_failures.get(filepath, {})
        if getattr(tailer, "archive_token", None) == self._archive_stats.get(filepath):
            if getattr(tailer, "terminal_failure", None) or str(failure.get("error", "")).startswith(
                ("zstd decode failed", "compressed rollout ends before its decoded checkpoint")
            ):
                return False
        if self._can_skip_unchanged(filepath):
            return False
        if remaining_files <= 0 or remaining_bytes <= 0:
            return False
        if queue_has_capacity():
            # The queue is shared. One admission breaks the stall even for files
            # that will miss their turn, but each later read still needs capacity.
            self._queue_had_capacity = True
            self._refused_archives.clear()
            return True
        if self._queue_had_capacity:
            return False
        token = self._archive_stats.get(filepath)
        # A replaced decoder gets one fresh baseline before its successor can be stalled.
        if token and (tailer is None or getattr(tailer, "_replacement_token", None) == token):
            self._refused_archives[filepath] = token
        return False

    def _poll_once(self) -> int:
        total_new = 0
        files: list[str] = []
        self._queue_had_capacity = False
        self._growth_poll = {}
        self._growth_activity = {}
        self._fork_parent_held = {}
        self.last_poll_made_progress = False
        completed = False

        try:
            files = self._discover_jsonl_files()
            self._publish_poll_activity(first=self.poll_count == 0)
            self._reconcile_discovered_files(files)

            zst_files, zst_bytes = self._zst_limits
            if zst_files:
                # Drain active decoders before admitting newer archives; bound retained children.
                files.sort(
                    key=lambda path: (
                        not (
                            path in self._tailers
                            and self._physical_files.get(path, path).endswith(".zst")
                            and not getattr(self._tailers[path], "decoded_eof", False)
                        )
                    )
                )
            if self.indexer.batch_held or self.indexer.failed_sources:
                self.indexer.flush()
            for filepath in self._poll_order(files):
                if self.indexer.batch_held:
                    break
                self._publish_poll_activity()
                compressed = self._physical_files.get(filepath, filepath).endswith(".jsonl.zst")
                if compressed:
                    if not self._admit_archive_read(filepath, zst_files, zst_bytes):
                        continue
                if self._denylisted(filepath):
                    self._vanished_sources.discard(filepath)
                    self._drop_tailer(filepath)
                    self._file_providers.pop(filepath, None)
                    self._pending_quarantined_offsets.pop(filepath, None)
                    self.registry.remove(filepath)
                    self._growth_backfill.pop(filepath, None)  # see the retirement above (#1827)
                    continue
                self._vanished_sources.discard(filepath)
                if self._can_skip_unchanged(filepath):
                    continue
                tailer: JSONLTailer | None = None
                tailer_snapshot: tuple[int, bytes, bytes | None, Any, int] | None = None
                source_inode = 0
                source_generation = 0
                read_accepted = False
                try:
                    tailer = self._tailers.get(filepath)
                    drain_buffer = False
                    if (
                        tailer is not None
                        and not self.registry.is_tombstoned(filepath)
                        and tailer.filepath == self._physical_files.get(filepath, filepath)
                        and (
                            not compressed
                            or getattr(tailer, "archive_token", None) == self._archive_stats.get(filepath)
                        )
                        and tailer.has_complete_buffered_line()
                    ):
                        _registry_offset, registry_inode = self.registry.get(filepath)
                        current_inode = tailer.get_inode()
                        inode_changed = current_inode != 0 and (
                            (registry_inode != 0 and registry_inode != current_inode)
                            or (tailer.observed_inode != 0 and tailer.observed_inode != current_inode)
                        )
                        if not inode_changed and not tailer.check_rewind():
                            drain_buffer = True
                        elif tailer.rewound:
                            self._handle_rewind(
                                filepath,
                                tailer.rewind_old_offset,
                                tailer.rewind_new_offset,
                                tailer.get_inode(),
                            )
                            tailer.rewound = False

                    first_ingest = tailer is None and self.registry.get(filepath)[0] == 0
                    if not drain_buffer:
                        tailer = self._ensure_tailer(filepath)
                    # Notice replacements and rewinds even while the old generation is held.
                    # Paused archives consume no decode slot.
                    if self.indexer.has_deferred_source(filepath) or self._failed_generation(filepath, tailer):
                        if not compressed and tailer.check_rewind():
                            self._handle_rewind(
                                filepath, tailer.rewind_old_offset, tailer.rewind_new_offset, tailer.get_inode()
                            )
                            tailer.rewound = False
                        continue
                    if compressed:
                        zst_files -= 1
                    else:
                        tailer.skip_record = self._fork_copy_skipper(filepath)
                    lines_before = getattr(tailer, "lines_read_total", 0)
                    neutral_before = getattr(tailer, "neutral_lines_total", 0)
                    eligible_before = getattr(tailer, "growth_lines_total", 0)
                    eligible_neutral_before = getattr(tailer, "growth_neutral_total", 0)
                    read_start_offset = tailer.offset
                    tailer_snapshot = tailer.snapshot()
                    source_inode = tailer.observed_inode
                    source_generation = self.registry.generation(filepath)
                    if first_ingest:
                        self._growth_backfill.setdefault(
                            filepath,
                            {
                                "frontier": self._current_file_stats.get(filepath, (0, 0, 0))[1],
                                "compressed": compressed,
                                "frontier_known": not compressed,
                                "physical_size": self._current_file_stats.get(filepath, (0, 0, 0))[1],
                                "inode": source_inode,
                                "generation": source_generation,
                            },
                        )
                    tailer.growth_frontier = self._growth_frontier(filepath, source_inode, source_generation)
                    if drain_buffer:
                        new_lines = tailer.read_buffered_lines(max_lines=self.max_lines_per_file)
                    else:
                        new_lines = tailer.read_new_lines(
                            max_lines=self.max_lines_per_file,
                            max_bytes=min(self.max_read_bytes_per_file, zst_bytes)
                            if compressed
                            else self.max_read_bytes_per_file,
                        )

                    if compressed:
                        zst_bytes -= tailer.bytes_read
                        if tailer.bytes_read:
                            self.last_poll_made_progress = True
                    # Handle rewind detection (checkpoint restore)
                    if tailer.rewound:
                        read_start_offset = 0
                        self._handle_rewind(
                            filepath,
                            tailer.rewind_old_offset,
                            tailer.rewind_new_offset,
                            tailer.get_inode(),
                        )
                        tailer.rewound = False  # Reset flag
                        source_inode = tailer.observed_inode
                        source_generation = self.registry.generation(filepath)
                    elif tailer.replaced:
                        # Same inode, different bytes before the offset: a new file, not a
                        # checkpoint restore. Restart the generation like an inode change does.
                        read_start_offset = 0
                        tailer.replaced = False
                        # A later failure re-reads the new file from 0; never restore the old offset.
                        tailer_snapshot = JSONLTailer.origin_snapshot()
                        self._pending_quarantined_offsets.pop(filepath, None)
                        if not getattr(tailer, "_archive_reconcile_through", 0):
                            self.registry.mark_rewind(filepath, tailer.observed_inode)
                        source_inode = tailer.observed_inode
                        source_generation = self.registry.generation(filepath)

                    if new_lines:
                        self._annotate_codex_author_context(
                            filepath, tailer, new_lines, read_start_offset, source_inode
                        )
                    normalized_lines = self._normalize_lines(filepath, new_lines) if new_lines else []
                    provider = self.provider_for_file(filepath)
                    frontier = self._growth_frontier(filepath, source_inode, source_generation)
                    if frontier == tailer.growth_frontier:
                        raw_count = getattr(tailer, "growth_lines_total", 0) - eligible_before
                        blanks = getattr(tailer, "growth_neutral_total", 0) - eligible_neutral_before
                    else:  # The read detected a rewrite: count its new generation, not the obsolete frontier.
                        raw_count = getattr(tailer, "lines_read_total", 0) - lines_before
                        blanks = getattr(tailer, "neutral_lines_total", 0) - neutral_before
                    classes = [
                        growth_entry_class(line, provider)
                        for line in new_lines
                        if line.get("_line_end_offset", 0) > frontier
                    ]
                    self._growth_activity[provider] = self._growth_activity.get(provider, 0) + raw_count
                    read, recognised = self._growth_poll.get(provider, (0, 0))
                    self._growth_poll[provider] = (
                        read + raw_count - classes.count("neutral") - blanks,
                        recognised + classes.count("recognised"),
                    )
                    # A plain file's backfill ends only once a PERSISTED offset reaches its frontier
                    # (_prune_persisted_growth_backfill, after each registry flush), never at a read
                    # offset: a restart re-reads from offsets.json and must still find the original
                    # frontier (#1827 round 1).
                    # An archive whose decoded frontier is still unknown has no offset to compare,
                    # so it keeps the decoded-EOF rule.
                    marker = self._growth_backfill.get(filepath)
                    if (
                        marker is not None
                        and compressed
                        and not marker.get("frontier_known", False)
                        and tailer.decoded_eof
                        and not tailer._buffer
                    ):
                        self._growth_backfill.pop(filepath, None)
                    reconcile_through = getattr(tailer, "_archive_reconcile_through", 0)
                    if normalized_lines:
                        for line in normalized_lines:
                            line["_source_inode"] = source_inode
                            line["_source_generation"] = source_generation
                            if hasattr(tailer, "_confirmation_epoch"):
                                line["_source_epoch"] = tailer._confirmation_epoch
                            else:
                                line.pop("_source_epoch", None)  # only a tailer can start a new epoch
                            end_offset = line.get("_line_end_offset")
                            if isinstance(end_offset, int) and end_offset <= reconcile_through:
                                line["_archive_reconciliation"] = True
                        self.indexer.add(normalized_lines)
                        read_accepted = True
                        self._health_entries_seen += len(normalized_lines)
                        total_new += len(normalized_lines)
                    self._checkpoint_discarded_progress(
                        filepath,
                        read_start_offset,
                        tailer.offset,
                        normalized_lines,
                        source_inode,
                        source_generation,
                    )
                    if isinstance(tailer.last_error, FileNotFoundError) and self._source_is_gone(filepath):
                        self._retire_vanished_source(filepath, tailer)
                    elif tailer.last_error is not None:
                        if not self._quarantine_failed_record(
                            filepath,
                            tailer,
                            source_inode,
                            source_generation,
                        ):
                            self._record_file_ingestion_failure(filepath, tailer.last_error)
                    else:
                        self._clear_file_ingestion_failure(filepath)
                        # Discovery alone cannot certify a rewrite. Only a read from the file
                        # (not a drain of previously buffered lines) checked the live anchor.
                        if not drain_buffer and filepath in self._current_file_stats:
                            self._observed_file_stats[filepath] = self._current_file_stats[filepath]
                    if tailer_snapshot is not None and (
                        tailer.offset != tailer_snapshot[0] or tailer._buffer != tailer_snapshot[1]
                    ):
                        self.last_poll_made_progress = True
                    if compressed and tailer.decoded_eof and not tailer._buffer:
                        if self.registry.get(filepath)[0] == tailer.offset and not self.indexer.has_buffered_source(
                            filepath
                        ):
                            self._advance_confirmed_offsets(
                                {filepath: (tailer.offset, source_inode, source_generation)}
                            )
                    read_accepted = True
                except Exception as error:
                    if tailer is not None and tailer_snapshot is not None and not read_accepted:
                        tailer.restore_snapshot(tailer_snapshot)
                        tailer.last_error = error
                        tailer.failed_record = None
                    if isinstance(error, FileNotFoundError) and self._source_is_gone(filepath):
                        self._retire_vanished_source(filepath, tailer)
                        continue
                    logger.exception("Poll file error: %s", filepath)
                    self._record_file_ingestion_failure(filepath, error)

            if not self.indexer.batch_held:
                flushed = self.indexer.total_flushed
                self.indexer.tick()
                # A release can unblock the next slice even on a poll with no new reads.
                if self.indexer.total_flushed > flushed:
                    self.last_poll_made_progress = True
            self._report_checkpoint_hold()
            self._retry_discarded_progress()
            if self.on_tick:
                try:
                    self.on_tick()
                except Exception:
                    logger.exception("Watcher tick callback failed")
            completed = not self.indexer.queue_publish_failed
            return total_new
        finally:
            # Periodic registry flush
            now = time.monotonic()
            if now - self._last_registry_flush >= self.registry_flush_interval_s:
                if self.registry.flush():  # offsets.json now holds every in-memory checkpoint
                    self._prune_persisted_growth_backfill()
                self._last_registry_flush = now

            if self.indexer.queue_publish_failed:
                self._publish_poll_activity(force=True)
            if completed:
                self.poll_count += 1
                if self._zst_enabled:
                    self._sample_archive_progress()
                self._write_health_snapshot(files)

    def start(self):
        """Start the watcher loop (blocking). Call stop() from another thread."""
        logger.info("JSONL watcher started: %s", self.watch_dir)
        logger.info(
            "Watcher logs: stdout -> %s, stderr -> %s",
            self.log_destinations["stdout"],
            self.log_destinations["stderr"],
        )
        start_time = time.monotonic()

        # Emit startup telemetry
        try:
            from .telemetry import emit_watcher_error, emit_watcher_heartbeat, emit_watcher_startup

            initial_files = self._discover_jsonl_files()
            emit_watcher_startup(
                sessions_watched=len(initial_files),
                watcher_pid=os.getpid(),
            )
        except Exception:
            pass  # Telemetry must never block startup

        heartbeat_interval_s = 60.0
        last_heartbeat = time.monotonic()
        last_error_fingerprint: str | None = None
        repeated_error_count = 0
        try:
            livelock_threshold = int(os.environ.get("BRAINLAYER_WATCHER_LIVELOCK_ERROR_THRESHOLD", "5"))
        except ValueError:
            livelock_threshold = 5

        self._running = True
        try:
            while not self._stop.is_set():
                try:
                    self.poll_once()
                    last_error_fingerprint = None
                    repeated_error_count = 0
                except Exception as e:
                    logger.error("Poll cycle error: %s", e)
                    fingerprint = f"{type(e).__name__}:{e}"
                    if fingerprint == last_error_fingerprint:
                        repeated_error_count += 1
                    else:
                        last_error_fingerprint = fingerprint
                        repeated_error_count = 1
                    try:
                        emit_watcher_error("poll_cycle", str(e))
                    except Exception:
                        pass
                    if repeated_error_count > livelock_threshold:
                        logger.critical(
                            "Watcher live-locked on repeated poll error (%d): %s",
                            repeated_error_count,
                            fingerprint,
                        )
                        try:
                            from .telemetry import emit

                            emit(
                                "brainlayer-watcher",
                                {
                                    "_type": "watcher_live_locked",
                                    "error": fingerprint,
                                    "repeated_error_count": repeated_error_count,
                                },
                            )
                        except Exception:
                            pass

                # Periodic heartbeat
                now = time.monotonic()
                if now - last_heartbeat >= heartbeat_interval_s:
                    try:
                        emit_watcher_heartbeat(
                            sessions_tracked=len(self._tailers),
                            chunks_indexed_total=self.indexer.total_flushed,
                            uptime_seconds=now - start_time,
                        )
                    except Exception:
                        pass
                    last_heartbeat = now
                    counts = len(self._tailers), self.indexer.total_flushed
                    logger.info("Watcher alive: %d sessions tracked, %d chunks indexed", *counts)

                self._stop.wait(self.poll_interval_s)

        finally:
            self._running = False
            self._close_decoders()

        # Final flush
        self.indexer.flush()
        self.registry.flush()
        logger.info("JSONL watcher stopped. Total flushed: %d", self.indexer.total_flushed)

    def stop(self):
        """Signal a running loop; only its owner may close an in-use decoder."""
        self._stop.set()
        if not self._running:
            self._close_decoders()

    def _confirmed_archive(self, filepath, offset):
        tailer = self._tailers.get(filepath)
        proven = getattr(tailer, "_verified_archive_stat", None)
        if hasattr(tailer, "decoder") and proven is not None:
            marker = dict(zip(("size", "mtime_ns", "ino"), proven))
            if tailer.decoded_eof and not tailer._buffer and offset == tailer.offset:
                marker["complete_offset"] = offset
            return marker
        return None

    def _archive_complete(self, filepath):
        marker = self.registry.archive(filepath)
        fingerprint = self.registry.fingerprint(filepath)
        stat = self._archive_stats.get(filepath)
        return (
            marker is not None
            and fingerprint is not None
            and stat is not None
            and marker.get("complete_offset") == self.registry.get(filepath)[0]
            and tuple(marker[k] for k in ("size", "mtime_ns", "ino")) == stat
        )

    def archive_status(self):
        status = dict(represented_cold=0, unadmitted=0, incomplete=0, failed=0)
        for logical, physical in self._physical_files.items():
            if not physical.endswith(".jsonl.zst"):
                continue
            if self._archive_complete(logical):
                continue
            tailer = self._tailers.get(logical)
            if tailer is None:
                key = (
                    "represented_cold"
                    if self.registry.get(logical)[0] > 0 and self.registry.archive(logical) is None
                    else "unadmitted"
                )
            elif logical in self._file_ingestion_failures or tailer.terminal_failure:
                key = "failed"
            else:
                key = "incomplete"
            status[key] += 1
        return status

    def _drop_tailer(self, filepath):
        self._observed_file_stats.pop(filepath, None)
        tailer = self._tailers.pop(filepath, None)
        if tailer is not None and hasattr(tailer, "close"):
            tailer.close()
        self._codex_sessions.pop(filepath, None)
        self._codex_headers.pop(filepath, None)

    def _close_decoders(self):
        for tailer in self._tailers.values():
            if hasattr(tailer, "close"):
                tailer.close()
