"""Ingest-time duplicate detection and merge helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import apsw
import sqlite_vec

from .archive_lifecycle import lifecycle_active_clauses_present, lifecycle_active_sql
from .embeddings import embedding_input
from .paths import get_db_path

logger = logging.getLogger(__name__)

SIMHASH_BITS = 64
SIMHASH_THRESHOLD = 3
SHINGLE_WIDTH = 4
MIN_SIMHASH_TOKENS = 8
ALIAS_GRACE_DAYS = 90
BUSY_RETRY_ATTEMPTS = 5

_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ][0-2]\d:[0-5]\d:[0-5]\d(?:\.\d+)?(?:Z|[+-][0-2]\d:?[0-5]\d)?\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ASCII_ALNUM = re.compile(r"[a-zA-Z0-9]")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")
# SQLite trim defaults to ASCII space. Use the whitespace set of Python str.strip.
_STRIP_CHARS = (
    " \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0\u1680"
    + "".join(map(chr, range(0x2000, 0x200B)))
    + "\u2028\u2029\u202f\u205f\u3000"
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


@dataclass(frozen=True)
class DedupeFields:
    dedupe_hash: str
    simhash: str
    bands: tuple[str, str, str, str]


@dataclass(frozen=True)
class DuplicateHit:
    canonical_chunk_id: str
    mechanism: str
    hamming_distance: int
    near_query: _NearQuery | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BackfillResult:
    scanned: int
    merged: int
    hashed: int


@dataclass(frozen=True)
class ResimhashResult:
    scanned: int
    updated: int
    last_id: str | None
    complete: bool


def _exact_only(content: str) -> bool:
    """Keep every code point when ASCII tokenization would erase writing.

    Preserve the original scheme for ASCII words/numbers even with typographic
    punctuation. A sign-only message needs an identity of its own too.
    """
    if not content.isascii():
        for match in _NON_ASCII.finditer(content):
            # Emoji presentation, keycaps and the information sign are decoration.
            # Other numbers (fractions, superscripts, circled digits) are signs,
            # while decimal digits in another script are part of its writing.
            char = match[0]
            if char in "\ufe0e\ufe0f\u20e3ℹ":
                continue
            category = unicodedata.category(char)
            if category[0] in "LM" or category == "Nd":
                return True
        if "\u20e3" in content:
            content = re.sub(r"[0-9][\ufe0e\ufe0f]?\u20e3", "#", content)
    return not _ASCII_ALNUM.search(content) and bool(content.strip())


def normalize_for_dedupe(content: str) -> str:
    """Normalize text before SimHash tokenization."""
    if _exact_only(content):
        return content.strip()
    without_timestamps = _ISO_TIMESTAMP_RE.sub(" ", content.lower())
    tokens = [token for token in _TOKEN_RE.findall(without_timestamps) if token not in _STOPWORDS]
    return " ".join(tokens)


def _legacy_text(content: str) -> str:
    tokens = [token for token in _TOKEN_RE.findall(content.lower()) if token not in _STOPWORDS]
    return " ".join(tokens)


def normalize_for_exact_hash(content: str) -> str:
    """Keep spelling, case and marks together for scripts outside the old alphabet."""
    return content.strip() if _exact_only(content) else _legacy_text(content)


def _legacy_hash(content: str) -> str:
    return hashlib.sha256(_legacy_text(content).encode()).hexdigest()


def _numeric_tokens(content: str) -> set[str]:
    return set(re.findall(r"\d+", content.lower()))


def _numeric_tokens_conflict(left: str, right: str) -> bool:
    left_numbers = _numeric_tokens(left)
    right_numbers = _numeric_tokens(right)
    return bool(left_numbers or right_numbers) and left_numbers != right_numbers


def normalized_exact_hash(content: str) -> str:
    return hashlib.sha256(normalize_for_exact_hash(content).encode("utf-8", "surrogatepass")).hexdigest()


_WATCHER_ID = re.compile(r"(rt-[0-9a-fA-F]{8}|rt2-[0-9a-f]{12})-([0-9a-f]{16})(-queued)?")


def resolve_watcher_id(conn: Any, chunk_id: str, content: str, *, readonly: bool = False) -> str:
    """Handle both kinds of pre-upgrade watcher IDs without renaming stored rows."""
    match = _WATCHER_ID.fullmatch(chunk_id)
    if not match:
        return chunk_id
    changed = _exact_only(content)
    old_id = chunk_id
    if changed:
        old_suffix = _legacy_hash(content)[:16]
        new_suffix = normalized_exact_hash(content)[:16]
        if match[2] not in (old_suffix, new_suffix):
            return chunk_id  # Another producer reserved this name.
        old_id = f"{match[1]}-{old_suffix}{match[3] or ''}"
        chunk_id = f"{match[1]}-{new_suffix}{match[3] or ''}"

    # Consult the old primary key even for inactive rows. A direct owner wins
    # over an alias, as in the writer. Older read-only snapshots may lack aliases.
    active = _active_clause(conn) if changed else "1"
    sql = f"SELECT id, content, ({active}) FROM chunks WHERE id = ?1"
    if not readonly or conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_id_alias'").fetchone():
        sql += f""" UNION ALL SELECT id, content, ({active}) FROM chunks
                    WHERE id=(SELECT canonical_chunk_id FROM chunk_id_alias WHERE old_chunk_id=?1)"""
    owner = conn.execute(sql, (old_id,)).fetchone()
    if not owner:
        return chunk_id
    canonical_id, text, live = owner
    if not changed and not _exact_only(text):
        return chunk_id
    target = content.strip()
    if (not changed or not live) and _merged_content(text, target, outer=changed) == text:
        # The writer's own test, so numbered bodies from before 2 November count too.
        # A changed key alone does not name its note, and an inactive row hides what is
        # filed under it: there a list item inside an original is no evidence.
        return canonical_id if changed else old_id
    originals = _merged_originals(text)
    if text.strip() == target or any(part.strip() == target for part in originals):
        if changed and not live:
            # An inactive alias cannot win find_duplicate's active-only lookup.
            return canonical_id
        if changed and text.strip() != target:
            # Only split active originals that collided under this lossy key.
            # A mixed English/Unicode body alone is not evidence of two such notes.
            if any(
                part.strip() != target and _exact_only(part) and _legacy_hash(part)[:16] == old_suffix
                for part in originals
            ):
                return chunk_id
        return old_id
    return chunk_id if changed else chunk_id + "-latin"


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _week_bucket(created_at: str | None) -> str | None:
    parsed = _parse_datetime(created_at)
    if parsed is None:
        return None
    year, week, _ = parsed.isocalendar()
    return f"{year:04d}-W{week:02d}"


def _stable_u64(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


def _weighted_features(content: str, created_at: str | None = None) -> Iterable[tuple[str, float]]:
    if _exact_only(content):
        # A single whole-message feature also distinguishes a one-word edit
        # surrounded by arbitrarily many identical shingles.
        return [(f"text:{content.strip()}", 1.0)]
    tokens = normalize_for_dedupe(content).split()
    if not tokens:
        return []
    if len(tokens) < SHINGLE_WIDTH:
        return [(f"tok:{token}", 1.0) for token in tokens]
    return [
        (f"sh:{' '.join(tokens[index : index + SHINGLE_WIDTH])}", 1.0)
        for index in range(0, len(tokens) - SHINGLE_WIDTH + 1)
    ]


def simhash64(content: str, *, created_at: str | None = None) -> int:
    weights = [0.0] * SIMHASH_BITS
    for feature, weight in _weighted_features(content, created_at):
        hashed = _stable_u64(feature)
        for bit in range(SIMHASH_BITS):
            if hashed & (1 << bit):
                weights[bit] += weight
            else:
                weights[bit] -= weight
    fingerprint = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def _simhash_hex(value: int) -> str:
    return f"{value & ((1 << SIMHASH_BITS) - 1):016x}"


def _int_simhash(value: int | str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text, 16)
    except ValueError:
        return None


def _busy_retry_delay(attempt: int) -> float:
    return 0.05 * (2**attempt)


def hamming_distance(left: int | str, right: int | str) -> int:
    left_int = _int_simhash(left)
    right_int = _int_simhash(right)
    if left_int is None or right_int is None:
        return SIMHASH_BITS
    return (left_int ^ right_int).bit_count()


def is_near_duplicate(
    left: str,
    right: str,
    *,
    created_at_a: str | None = None,
    created_at_b: str | None = None,
    threshold: int = SIMHASH_THRESHOLD,
) -> bool:
    if normalized_exact_hash(left) == normalized_exact_hash(right):
        return True
    if _exact_only(left) or _exact_only(right) or _numeric_tokens_conflict(left, right):
        return False
    return (
        hamming_distance(simhash64(left, created_at=created_at_a), simhash64(right, created_at=created_at_b))
        <= threshold
    )


def compute_dedupe_fields(content: str, created_at: str | None = None) -> DedupeFields:
    fingerprint = simhash64(content, created_at=created_at)
    simhash = _simhash_hex(fingerprint)
    return DedupeFields(
        dedupe_hash=normalized_exact_hash(content),
        simhash=simhash,
        bands=(simhash[0:4], simhash[4:8], simhash[8:12], simhash[12:16]),
    )


def ensure_dedupe_schema(conn: Any) -> None:
    cursor = conn.cursor()
    cols = {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
    for col, typ in [
        ("half_life_days", "REAL DEFAULT 30.0"),
        ("archived", "INTEGER DEFAULT 0"),
        ("superseded_by", "TEXT"),
        ("archived_at", "TEXT"),
        ("aggregated_into", "TEXT"),
        ("seen_count", "INTEGER DEFAULT 1"),
        ("last_seen_at", "TEXT"),
        ("content_hash", "TEXT"),
        ("dedupe_hash", "TEXT"),
        ("simhash", "TEXT"),
        ("simhash_band_0", "TEXT"),
        ("simhash_band_1", "TEXT"),
        ("simhash_band_2", "TEXT"),
        ("simhash_band_3", "TEXT"),
    ]:
        if col not in cols:
            cursor.execute(f"ALTER TABLE chunks ADD COLUMN {col} {typ}")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS dedupe_audit (
            chunk_id_dropped TEXT NOT NULL,
            chunk_id_kept TEXT NOT NULL,
            mechanism TEXT NOT NULL,
            hamming_distance INTEGER,
            ts TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_dedupe_audit_ts ON dedupe_audit(ts)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_dedupe_audit_kept ON dedupe_audit(chunk_id_kept)")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunk_id_alias (
            old_chunk_id TEXT PRIMARY KEY,
            canonical_chunk_id TEXT NOT NULL,
            deprecated_at TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_id_alias_canonical ON chunk_id_alias(canonical_chunk_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_dedupe_hash ON chunks(dedupe_hash)")
    for index in range(4):
        cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_chunks_simhash_band_{index} ON chunks(simhash_band_{index})")


def _active_clause(conn: Any) -> str:
    cols = {row[1] for row in conn.cursor().execute("PRAGMA table_info(chunks)")}
    clauses = lifecycle_active_clauses_present(cols)
    return " AND ".join(clauses) if clauses else "1=1"


def _scope_key(project: Any, content_type: Any) -> tuple[str | None, str | None]:
    return (
        str(project) if project is not None else None,
        str(content_type) if content_type is not None else None,
    )


@dataclass(frozen=True)
class TurnSession:
    """The native Codex session survives a file move. Keep the file ID for rewinds."""

    conversation_id: str
    native_id: str | None = None

    def matches(self) -> tuple[str, list[Any]]:
        # Old metadata can be plain text. When a native ID is missing, use
        # the recorded conversation; an unscoped row retains legacy dedupe.
        native = """CASE WHEN json_valid(metadata)
                         THEN nullif(json_extract(metadata, '$.codex_native_session_id'), '') END"""
        legacy = "conversation_id IS NULL OR conversation_id = '' OR conversation_id = ?"
        if self.native_id:
            return f"coalesce(({native}) = ?, ({legacy} OR conversation_id = ?))", [
                self.native_id,
                self.conversation_id,
                self.native_id,
            ]
        return f"({legacy} OR ({native}) IS ?)", [self.conversation_id, self.conversation_id]


def turn_eligibility(conn: Any, values: dict[str, Any]) -> tuple[str, tuple[Any, ...]]:
    """Exact text and visibility shared by the writer and archive reader."""
    from .agent_provenance import resolve_source_class
    from .content_class import classify_content_class, normalize_content_class

    source = values.get("source", "realtime_watcher")
    source_class = resolve_source_class(
        values["source_file"],
        supplied_source_class=values.get("source_class"),
        provenance_class=values.get("provenance_class"),
        source=source,
    )
    visibility = normalize_content_class(
        values.get("content_class")
        or classify_content_class(
            values["content"],
            content_type=values.get("content_type"),
            tags=values.get("tags"),
            source=source,
            source_file=values["source_file"],
            project=values.get("project"),
        )
    )
    eligible = """content = ? AND source_class IS ?
                  AND CASE WHEN content_class = 'decision' THEN 'knowledge'
                           ELSE coalesce(content_class, 'knowledge') END = ?"""
    if any(column[1] == "invalid_at" for column in conn.execute("PRAGMA table_info(chunks)")):
        eligible += " AND invalid_at IS NULL"
    return eligible, (values["content"], source_class, "knowledge" if visibility == "decision" else visibility)


def moved_kept_turn(
    conn: Any, values: dict[str, Any], session: TurnSession, eligibility: tuple[str, tuple[Any, ...]]
) -> tuple[str, str] | None:
    """Kept turns have no hash keys. A native session can span several file IDs."""
    if not values.get("created_at") or not values.get("source_file"):
        return None
    eligible, params = eligibility
    if session.native_id:
        same, bindings = session.matches()
    else:
        same, bindings = "conversation_id = ?", [session.conversation_id]
    active = lifecycle_active_sql("target")
    if any(column[1] == "invalid_at" for column in conn.execute("PRAGMA table_info(chunks)")):
        active += " AND target.invalid_at IS NULL"
    # A later merge can move the target again. UNION visits each id once, even in a cycle.
    # Few notes share a time, while one conversation can hold tens of thousands. Without a hint
    # SQLite can choose source_class, reading every CLI turn.
    return conn.execute(
        f"""SELECT id, source_file FROM chunks INDEXED BY idx_chunks_created
            WHERE created_at = ? AND {same} AND source_file != ? AND source = 'realtime_watcher'
              AND conversation_id IS NOT NULL AND conversation_id != ''
              AND aggregated_into IS NOT NULL AND archived_at IS NULL AND status = 'superseded'
              AND project IS ? AND content_type IS ? AND {eligible}
              AND EXISTS (
                  WITH RECURSIVE lineage(id, parent, live) AS (
                      SELECT target.id, target.aggregated_into, {active}
                      FROM chunks target WHERE target.id = chunks.aggregated_into
                      UNION
                      SELECT target.id, target.aggregated_into, {active}
                      FROM lineage JOIN chunks target ON target.id = lineage.parent
                  )
                  SELECT 1 FROM lineage WHERE live
              )
            ORDER BY rowid LIMIT 1""",
        (
            values["created_at"],
            *bindings,
            values["source_file"],
            values.get("project"),
            values.get("content_type") or "assistant_text",
            *params,
        ),
    ).fetchone()


def _scope_clause(project: Any, content_type: Any, *, turn_session: TurnSession | None = None) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if project is None:
        clauses.append("project IS NULL")
    else:
        clauses.append("project = ?")
        params.append(str(project))
    if content_type is None:
        clauses.append("content_type IS NULL")
    else:
        clauses.append("content_type = ?")
        params.append(str(content_type))
    if turn_session:
        same, bindings = turn_session.matches()
        clauses.append(same)
        params.extend(bindings)
    return " AND ".join(clauses), params


def _visibility_clause(conn: Any, hidden: bool | None) -> str:
    """Keep dedupe on one side of the default-search line (#1824).

    ``hidden=None`` is the legacy, unscoped lookup. Otherwise a candidate must sit in
    the same visibility tier as the incoming row: a reply never folds into a hidden
    thinking row, and thinking is never appended into a visible one. A hidden write
    (thinking, desktop) matches only the opt-in tier, never an always-hidden
    brain-worker row, which the opt-in could not reach (#1824 re-check R2).
    """
    if hidden is None:
        return "1=1"
    if "source_class" not in {row[1] for row in conn.cursor().execute("PRAGMA table_info(chunks)")}:
        return "1=1"
    from .source_visibility import OPT_IN_HIDDEN_SOURCE_CLASSES, hidden_source_class_sql

    if hidden:
        return "source_class IN (" + ", ".join(f"'{value}'" for value in OPT_IN_HIDDEN_SOURCE_CLASSES) + ")"
    return hidden_source_class_sql("source_class")


def active_own_chunk_exists(conn: Any, chunk_id: str) -> bool:
    """Read identity belongs to an existing lifecycle-active row, before any alias."""
    active = _active_clause(conn)
    if "invalid_at" in {row[1] for row in conn.cursor().execute("PRAGMA table_info(chunks)")}:
        active += " AND invalid_at IS NULL"
    return conn.cursor().execute(f"SELECT 1 FROM chunks WHERE id=? AND {active}", (chunk_id,)).fetchone() is not None


def _existing_alias(conn: Any, chunk_id: str, *, schema_checked: bool = False) -> tuple | None:
    if (
        not schema_checked
        and not conn.cursor().execute("SELECT 1 FROM sqlite_master WHERE name='chunk_id_alias'").fetchone()
    ):
        return None
    return (
        conn.cursor()
        .execute("SELECT canonical_chunk_id,deprecated_at FROM chunk_id_alias WHERE old_chunk_id=?", (chunk_id,))
        .fetchone()
    )


def _exact_candidate(
    conn: Any, content: str, digest: str, chunk_id: str, scope: str, params: list[Any], *, indexed: bool
) -> str | None:
    """Probe the current key and, only for changed texts, the old key.

    Check both directions. Even an ordinary English key may still belong to
    an older mixed-language row. Never let that row hide a later valid match.
    """
    index = "INDEXED BY idx_chunks_dedupe_hash" if indexed else ""
    exact_only = _exact_only(content)
    keys = (digest, _legacy_hash(content)) if exact_only else (digest,)
    bindings = (chunk_id, *params)
    length_filter = ""
    if exact_only:
        # Filter before sorting the lossy legacy bucket. SQLite length(TEXT)
        # stops at embedded NUL, so leave those rows to the Python comparison.
        length_filter = "AND (length(trim(content, ?)) = ? OR instr(content, char(0)))"
        bindings += (_STRIP_CHARS, len(content.strip()))
    query = f"""
        SELECT id, content FROM chunks {index}
        WHERE dedupe_hash = ? AND id != ? AND {_active_clause(conn)} AND {scope}
        {length_filter}
        ORDER BY created_at ASC, id ASC
    """
    for key in keys:
        for candidate_id, text in conn.cursor().execute(query, (key, *bindings)):
            matches = text.strip() == content.strip() if exact_only else not _exact_only(text)
            if matches:
                return str(candidate_id)
    return None


def can_match_near(content: str) -> bool:
    return not _exact_only(content) and len(normalize_for_dedupe(content).split()) >= MIN_SIMHASH_TOKENS


def find_duplicate(
    conn: Any,
    *,
    chunk_id: str,
    content: str,
    created_at: str | None,
    project: Any = None,
    content_type: Any = None,
    hidden: bool | None = None,
    exclude_sources: tuple[str, ...] = (),
    exact_only: bool = False,
    alias_project: str | None = None,
    turn_session: TurnSession | None = None,
) -> tuple[DuplicateHit | None, DedupeFields]:
    """Find the canonical row a new chunk folds into.

    ``hidden`` is the incoming row's side of the default-search line
    (``agent_provenance.is_hidden_source_class``); writers pass it so a fold never
    crosses it. It composes with any other candidate filter.
    ``exclude_sources`` removes mirror sources from both exact and near matches;
    NULL sources remain eligible for ordinary legacy-session dedupe.
    A recovery reader with a conversation ID may skip a turn only in that
    session. A pre-existing redirect still identifies its original writer.
    """
    fields = compute_dedupe_fields(content, created_at)
    cursor = conn.cursor()
    schema = {
        row[0]
        for row in cursor.execute(
            "SELECT name FROM sqlite_master WHERE name='chunk_id_alias' OR "
            "(type='index' AND name='idx_chunks_dedupe_hash' AND tbl_name='chunks')"
        )
    }
    if "t3" in exclude_sources and "chunk_id_alias" in schema:
        alias = _existing_alias(conn, chunk_id, schema_checked=True)
        if alias is not None:
            if active_own_chunk_exists(conn, chunk_id):
                return None, fields
            scope, params = _scope_clause(project, content_type)
            # A watcher replay keeps its pre-upgrade ID. Only its existing
            # alias can use the former project, never a new text candidate.
            if alias_project is not None and alias_project != project:
                previous, bindings = _scope_clause(alias_project, content_type)
                scope = f"(({scope}) OR ({previous}))"
                params.extend(bindings)
            hit = (
                conn.cursor()
                .execute(
                    f"SELECT id FROM chunks WHERE id=? AND {_active_clause(conn)} AND {scope} "
                    f"AND {_visibility_clause(conn, hidden)} AND (source IS NULL OR source != 't3')",
                    (alias[0], *params),
                )
                .fetchone()
            )
            # Existing aliases are identity, not a reason to pick another text twin.
            return (DuplicateHit(str(hit[0]), "alias", 0) if hit else None), fields
    scope_sql, scope_params = _scope_clause(project, content_type, turn_session=turn_session)
    scope_sql = f"{scope_sql} AND {_visibility_clause(conn, hidden)}"
    if exclude_sources:
        placeholders = ", ".join("?" for _ in exclude_sources)
        scope_sql += f" AND (source IS NULL OR source NOT IN ({placeholders}))"
        scope_params.extend(exclude_sources)
    # Without statistics SQLite can scan the entire content-type index.
    # Every equal hash still needs a lifecycle/scope check and an age comparison.
    exact = _exact_candidate(
        conn,
        content,
        fields.dedupe_hash,
        chunk_id,
        scope_sql,
        scope_params,
        indexed="idx_chunks_dedupe_hash" in schema,
    )
    if exact:
        return DuplicateHit(exact, "sha256", 0), fields

    if exact_only or not can_match_near(content):
        return None, fields

    # The planner can prefer the project index over a multi-index OR and
    # sort an entire project's history. Probe only the covering band indexes.
    # For a very common band, switch to the installed UTC time index instead.
    # Keep the normal path below 4 * 4096 rowids. A week can contain far
    # more rows, so reserve the time scan for bands above this bound.
    band_queries = [f"SELECT rowid FROM chunks WHERE simhash_band_{i} = ?" for i in range(4)]
    parsed = _parse_datetime(created_at)
    window = "1=1"
    bounds: tuple[str, ...] = ()
    if parsed and 1 < parsed.year < 9999:
        monday = parsed.date() - timedelta(days=parsed.weekday())
        # SQLite may round fractional seconds up across midnight. Include
        # the upper endpoint and Python-only ISO formats, then check exactly.
        window = "(datetime(created_at) BETWEEN ? AND ? OR datetime(created_at) IS NULL)"
        bounds = (f"{monday} 00:00:00", f"{monday + timedelta(days=7)} 00:00:00")
    use_time = (
        bounds
        and any(
            cursor.execute(query + " LIMIT 1 OFFSET 4096", (band,)).fetchone()
            for query, band in zip(band_queries, fields.bands, strict=True)
        )
        and cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_chunks_observability_time'"
        ).fetchone()
    )
    if use_time:
        # Separate seeks also work when SQLite declines the OR optimization.
        index = "chunks INDEXED BY idx_chunks_observability_time"
        predicate = f"""rowid IN (
            SELECT rowid FROM {index} WHERE datetime(created_at) BETWEEN ? AND ?
            UNION ALL SELECT rowid FROM {index} WHERE datetime(created_at) IS NULL
        ) AND (simhash_band_0 = ? OR simhash_band_1 = ? OR simhash_band_2 = ? OR simhash_band_3 = ?)"""
    else:
        predicate = f"{window} AND rowid IN ({' UNION ALL '.join(band_queries)})"
    query = _NearQuery(
        f"""id != ?
          AND {_active_clause(conn)}
          AND {scope_sql}
          AND simhash IS NOT NULL
          AND {predicate}""",
        (chunk_id, *scope_params, *bounds, *fields.bands),
        fields.simhash,
        _week_bucket(created_at),
    )
    return query.best(conn, content), fields


@dataclass(frozen=True)
class _NearQuery:
    """Reuse the original band/time plan and scope if a turn rejects the global winner."""

    predicate: str
    params: tuple[Any, ...]
    simhash: str
    week: str | None

    def best(self, conn: Any, content: str, session: TurnSession | None = None) -> DuplicateHit | None:
        # The session retry reads text inline so it costs just one statement.
        same, bindings = session.matches() if session else ("1", [])
        payload = "content" if session else "rowid"
        candidates = conn.cursor().execute(
            f"""SELECT id, simhash, {payload}, created_at FROM chunks NOT INDEXED
                WHERE {self.predicate} AND {same} ORDER BY created_at ASC, id ASC""",
            (*self.params, *bindings),
        )
        best = None
        for candidate_id, fingerprint, value, created_at in candidates:
            if _week_bucket(created_at) != self.week:
                continue
            distance = hamming_distance(self.simhash, fingerprint)
            if distance > SIMHASH_THRESHOLD or (best is not None and distance >= best.hamming_distance):
                continue
            if not session:
                # Keep the ordered cursor open so this seek shares its read snapshot.
                (value,) = conn.cursor().execute("SELECT content FROM chunks WHERE rowid=?", (value,)).fetchone()
            if not _exact_only(str(value)) and not _numeric_tokens_conflict(content, str(value)):
                best = DuplicateHit(str(candidate_id), "simhash", distance, self)
                if distance == 0:
                    break
        return best


def _loads_tags(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, list):
        return {str(item) for item in value if str(item)}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [part.strip() for part in value.split(",")]
        if isinstance(parsed, list):
            return {str(item) for item in parsed if str(item)}
    return set()


def _tags_json_equivalent(left: Any, right: Any) -> bool:
    return _loads_tags(left) == _loads_tags(right)


def _max_optional_number(left: Any, right: Any) -> Any:
    values = []
    for value in (left, right):
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def _latest_timestamp(*values: Any) -> str:
    parsed = [(candidate, _parse_datetime(str(candidate))) for candidate in values if candidate]
    parsed = [(raw, dt) for raw, dt in parsed if dt is not None]
    if not parsed:
        return datetime.now(timezone.utc).isoformat()
    return max(parsed, key=lambda item: item[1])[0]


_MERGED_MARKER = "[Merged duplicate originals]"
_LEGACY_HEADING_RE = re.compile(r"(?:^|\n\n)(\d+)\. ")
_ORIGINAL_NUMBER_RE = re.compile(r"(\d+)\. ")
# Printable Control Pictures (U+241E, U+241B), never raw control bytes: every
# reader (previews, snippets, expand, exports, BrainBar) shows the stored body
# as-is, so the framing must already be readable and terminal-safe.
_RECORD_SEPARATOR = "␞"
_RECORD_ESCAPE = "␛"
_RECORD_BOUNDARY = "\n\n" + _RECORD_SEPARATOR + " "
_FRAMED_PREFIX = _MERGED_MARKER + _RECORD_BOUNDARY


def _is_legacy_merged(content: str) -> bool:
    return content.startswith(_MERGED_MARKER) and not content.startswith(_FRAMED_PREFIX)


def _whitespace_normalized(content: str) -> str:
    """Identity for "is this original already present?": exact text, whitespace collapsed.

    Case, punctuation, stopwords and non-Latin scripts stay significant, so two
    different texts are never treated as the same original.
    """
    return " ".join(content.split())


def _merged_originals(content: str) -> list[str]:
    """Read framed records, or best-effort legacy numbered originals.

    A framed body is the marker plus ``"\n\n␞ N. <original>"`` per record.
    Inside an original only U+241E and U+241B are escaped (as U+241B + ``R`` /
    ``E``), leaving normal text readable/searchable. No length/count metadata
    changes numeric facts used by duplicate lookup. Malformed framing is kept
    verbatim rather than losing text.
    """
    if content.startswith(_FRAMED_PREFIX):
        originals = []
        for record in content[len(_MERGED_MARKER) :].split(_RECORD_BOUNDARY)[1:]:
            frame = _ORIGINAL_NUMBER_RE.match(record)
            if frame is None or frame[1] != str(len(originals) + 1):
                return [content]
            escaped = record[frame.end() :]
            if _RECORD_SEPARATOR in escaped or re.search(_RECORD_ESCAPE + r"(?![ER])", escaped):
                return [content]
            originals.append(
                escaped.replace(_RECORD_ESCAPE + "R", _RECORD_SEPARATOR).replace(_RECORD_ESCAPE + "E", _RECORD_ESCAPE)
            )
        return originals or [content]
    if content.startswith(_MERGED_MARKER):
        numbered = content[len(_MERGED_MARKER) :].strip()
        headings = list(_LEGACY_HEADING_RE.finditer(numbered))
        if [heading[1] for heading in headings] != [str(index) for index in range(1, len(headings) + 1)]:
            # Internal numbering or previously fragmented text makes this body
            # ambiguous. Keep it verbatim inside one frame on a distinct merge.
            return [content]
        parts = re.split(r"(?:^|\n\n)\d+\. ", numbered)
        return [part.strip() for part in parts if part.strip()] or [content]
    return [content]


def _heading_number(digits: str) -> int:
    """A heading's place in the count. Python refuses to read thousands of digits; none is a place."""
    return int(digits) if len(digits) < 10 else -1


def _legacy_has_original(content: str, incoming: str, *, outer: bool = False) -> bool:
    """Match whole legacy originals even when their own numbered sections split.

    Legacy boundaries are ambiguous. Compare whitespace tokens of spans between
    candidate headings, keeping internal ``N.`` headings in the token stream.
    Only a span starting and ending at a candidate boundary counts, never a
    substring of an original. Empty incoming text never matches.

    The writer numbered whole originals 1, 2, 3 from the top. ``outer`` accepts
    only spans that can stand in that count: the number before was seen above,
    and the next heading, if any, carries the next number.
    """
    incoming_tokens = incoming.split()
    if not incoming_tokens:
        return False
    numbered = content[len(_MERGED_MARKER) :].strip()
    headings = list(_LEGACY_HEADING_RE.finditer(numbered))
    tokens: list[str] = []
    starts = []
    ends: dict[int, int | None] = {}  # token position -> number of the heading that follows
    counted = {0}
    for index, heading in enumerate(headings):
        tokens.append(f"{heading[1]}.")
        number = _heading_number(heading[1])
        following = headings[index + 1] if index + 1 < len(headings) else None
        if number - 1 in counted and (number > 1 or index == 0):
            counted.add(number)
            starts.append((len(tokens), number))
        elif not outer:
            starts.append((len(tokens), number))
        tokens.extend(numbered[heading.end() : following.start() if following else len(numbered)].split())
        ends[len(tokens)] = _heading_number(following[1]) if following else None
    size = len(incoming_tokens)
    return any(
        start + size in ends
        and tokens[start : start + size] == incoming_tokens
        and (not outer or ends[start + size] in (None, number + 1))
        for start, number in starts
    )


def _merged_content(existing: str, incoming: str, *, outer: bool = False) -> str:
    target = _whitespace_normalized(incoming)
    if not target or _whitespace_normalized(existing) == target:
        return existing
    if _is_legacy_merged(existing) and _legacy_has_original(existing, incoming, outer=outer):
        return existing
    originals = _merged_originals(existing)
    if any(_whitespace_normalized(original) == target for original in originals):
        return existing
    # Only record 1 can be an upgraded ambiguous legacy body. A later record that
    # merely starts with the marker is an ordinary original, matched exactly.
    if (
        len(originals) > 1
        and _is_legacy_merged(originals[0])
        and _legacy_has_original(originals[0], incoming, outer=outer)
    ):
        return existing
    originals.append(incoming)
    return _MERGED_MARKER + "".join(
        _RECORD_BOUNDARY
        + f"{index}. "
        + original.replace(_RECORD_ESCAPE, _RECORD_ESCAPE + "E").replace(_RECORD_SEPARATOR, _RECORD_ESCAPE + "R")
        for index, original in enumerate(originals, start=1)
    )


def _changed_merge_fields(
    *,
    existing_content: str,
    merged_content: str,
    existing_tags: Any,
    merged_tags: list[str],
    created_at: str | None,
    existing_fingerprints: tuple[Any, ...],
    has_content_hash: bool,
) -> dict[str, Any]:
    """Omit unchanged indexed columns: SQLite UPDATE OF fires even for equal values.

    Every content change also rewrites ``content_hash`` in the same UPDATE (#623):
    a stale stored hash made the drain reject fresh enrichment for the merged
    body forever. A no-op merge leaves ``content_hash`` exactly as it was.
    """
    fields = compute_dedupe_fields(merged_content, created_at)
    fingerprints = {
        "dedupe_hash": fields.dedupe_hash,
        "simhash": fields.simhash,
        "simhash_band_0": fields.bands[0],
        "simhash_band_1": fields.bands[1],
        "simhash_band_2": fields.bands[2],
        "simhash_band_3": fields.bands[3],
    }
    # An unchanged body can still have missing or stale lookup metadata.
    updates = {
        column: value
        for (column, value), existing in zip(fingerprints.items(), existing_fingerprints, strict=True)
        if value != existing
    }
    if (
        merged_content == existing_content
        and _exact_only(existing_content)
        and existing_fingerprints[0] == _legacy_hash(existing_content)
    ):
        # A repeat is not a migration. The old hash remains a valid lookup key.
        updates.pop("dedupe_hash", None)
    if merged_content != existing_content:
        updates.update(
            content=merged_content,
            char_count=len(merged_content),
        )
        if has_content_hash:
            # Lazy: chunk_write imports this module. One hash implementation only.
            from .chunk_write import canonical_content_hash

            updates["content_hash"] = canonical_content_hash(merged_content)
    merged_tags_json = json.dumps(merged_tags) if merged_tags else None
    # Legacy CSV must be rewritten: only valid JSON populates chunk_tags.
    # Exact representation equality also preserves canonical ordering/formatting.
    if existing_tags != merged_tags_json:
        updates["tags"] = merged_tags_json
    return updates


def record_dedupe_audit(
    conn: Any,
    *,
    dropped_id: str,
    kept_id: str,
    mechanism: str,
    hamming_distance_value: int | None,
    ts: str | None = None,
) -> None:
    now = ts or datetime.now(timezone.utc).isoformat()
    conn.cursor().execute(
        """
        INSERT INTO dedupe_audit(chunk_id_dropped, chunk_id_kept, mechanism, hamming_distance, ts)
        VALUES (?, ?, ?, ?, ?)
        """,
        (dropped_id, kept_id, mechanism, hamming_distance_value, now),
    )


def write_alias(
    conn: Any,
    *,
    old_chunk_id: str,
    canonical_chunk_id: str,
    deprecated_at: str | None = None,
    preserve_existing: bool = False,
) -> None:
    if old_chunk_id == canonical_chunk_id:
        return
    if preserve_existing and _existing_alias(conn, old_chunk_id) is not None:
        return
    conn.cursor().execute(
        """
        INSERT INTO chunk_id_alias(old_chunk_id, canonical_chunk_id, deprecated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(old_chunk_id) DO UPDATE SET
            canonical_chunk_id = excluded.canonical_chunk_id,
            deprecated_at = excluded.deprecated_at
        """,
        (old_chunk_id, canonical_chunk_id, deprecated_at or datetime.now(timezone.utc).isoformat()),
    )


def retarget_aliases(conn: Any, *, old_canonical_chunk_id: str, new_canonical_chunk_id: str) -> None:
    if old_canonical_chunk_id == new_canonical_chunk_id:
        return
    conn.cursor().execute(
        """
        UPDATE chunk_id_alias
        SET canonical_chunk_id = ?
        WHERE canonical_chunk_id = ?
          AND old_chunk_id != ?
        """,
        (new_canonical_chunk_id, old_canonical_chunk_id, new_canonical_chunk_id),
    )


def resolve_chunk_id(conn: Any, chunk_id: str) -> str:
    original = chunk_id
    visited = set()
    while chunk_id not in visited:
        visited.add(chunk_id)
        if active_own_chunk_exists(conn, chunk_id):
            return chunk_id
        try:
            row = _existing_alias(conn, chunk_id)
        except (apsw.SQLError, apsw.ReadOnlyError):
            return chunk_id
        if not row:
            return chunk_id
        deprecated_at = _parse_datetime(str(row[1]))
        if deprecated_at is not None and deprecated_at < datetime.now(timezone.utc) - timedelta(days=ALIAS_GRACE_DAYS):
            return chunk_id
        chunk_id = str(row[0])
    return original


def _rollback_failed_merge(cursor: Any, savepoint: str, original: Exception) -> bool:
    """Undo a merge if SQLite still has its savepoint; preserve the first error.

    SQLITE_INTERRUPT and RAISE(ROLLBACK) can end the transaction themselves. In that
    case ROLLBACK TO raises ``no such savepoint`` and must not replace the cause.
    A failed cleanup also makes a BusyError unsafe to retry on this connection.
    """
    try:
        cursor.execute(f"ROLLBACK TO {savepoint}")
        cursor.execute(f"RELEASE {savepoint}")
    except Exception as cleanup_error:
        original.add_note(f"{savepoint} cleanup failed: {cleanup_error}")
        return False
    return True


def _has_content_hash_column(cursor: Any) -> bool:
    return "content_hash" in {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}


def _invalidate_merged_vectors(cursor: Any, chunk_id: str) -> None:
    """Remove stale vectors within the merge savepoint."""
    for table in ("chunk_vectors", "chunk_vectors_binary"):
        if cursor.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
            cursor.execute(f"DELETE FROM {table} WHERE chunk_id = ?", (chunk_id,))


def merge_duplicate_chunk(
    conn: Any,
    *,
    canonical_id: str,
    duplicate_id: str,
    incoming: dict[str, Any],
    mechanism: str,
    hamming_distance_value: int | None,
    archive_existing_duplicate: bool = False,
    ensure_schema: bool = True,
    preserve_existing_alias: bool = False,
    keep_turn: bool = False,
) -> bool:
    if canonical_id == duplicate_id:
        return False
    if ensure_schema:
        ensure_dedupe_schema(conn)
    cursor = conn.cursor()
    row = cursor.execute(
        """
        SELECT content, tags, importance, half_life_days, COALESCE(seen_count, 1), last_seen_at, created_at,
               dedupe_hash, simhash, simhash_band_0, simhash_band_1, simhash_band_2, simhash_band_3
        FROM chunks WHERE id = ?
        """,
        (canonical_id,),
    ).fetchone()
    if not row:
        return False
    (
        existing_content,
        existing_tags,
        existing_importance,
        existing_half_life,
        existing_seen,
        existing_last,
        existing_created,
    ) = row[:7]
    incoming_seen = int(incoming.get("seen_count") or 1)
    merged_tags = sorted(_loads_tags(existing_tags) | _loads_tags(incoming.get("tags")))
    merged_importance = _max_optional_number(existing_importance, incoming.get("importance"))
    merged_half_life = _max_optional_number(existing_half_life, incoming.get("half_life_days"))
    merged_content = _merged_content(str(existing_content), str(incoming.get("content") or ""))
    content_changed = merged_content != str(existing_content)
    embedding_changed = content_changed and embedding_input(str(existing_content)) != embedding_input(merged_content)
    last_seen_at = _latest_timestamp(
        existing_last, existing_created, incoming.get("last_seen_at"), incoming.get("created_at")
    )

    updates: dict[str, Any] = {
        "seen_count": int(existing_seen or 1) + incoming_seen,
        "last_seen_at": last_seen_at,
    }
    updates.update(
        _changed_merge_fields(
            existing_content=str(existing_content),
            merged_content=merged_content,
            existing_tags=existing_tags,
            merged_tags=merged_tags,
            created_at=existing_created,
            existing_fingerprints=row[7:],
            has_content_hash=_has_content_hash_column(cursor),
        )
    )
    if merged_importance is not None:
        updates["importance"] = merged_importance
    if merged_half_life is not None:
        updates["half_life_days"] = merged_half_life
    assignments = ", ".join(f"{column} = ?" for column in updates)

    for attempt in range(BUSY_RETRY_ATTEMPTS):
        cursor.execute("SAVEPOINT dedupe_merge")
        try:
            cursor.execute(f"UPDATE chunks SET {assignments} WHERE id = ?", [*updates.values(), canonical_id])
            if embedding_changed:
                _invalidate_merged_vectors(cursor, canonical_id)
            if archive_existing_duplicate and not preserve_existing_alias:
                retarget_aliases(conn, old_canonical_chunk_id=duplicate_id, new_canonical_chunk_id=canonical_id)
            if keep_turn:
                # A redirect would send Python expansion back to the first session.
                # Count the sighting and keep its own origin in the same savepoint.
                from .chunk_write import insert_canonical_chunk

                insert_canonical_chunk(
                    conn,
                    dict(incoming, aggregated_into=canonical_id, status="superseded"),
                    on_conflict="error",
                )
            else:
                write_alias(
                    conn,
                    old_chunk_id=duplicate_id,
                    canonical_chunk_id=canonical_id,
                    preserve_existing=preserve_existing_alias,
                )
            record_dedupe_audit(
                conn,
                dropped_id=duplicate_id,
                kept_id=canonical_id,
                mechanism=mechanism,
                hamming_distance_value=hamming_distance_value,
            )
            if archive_existing_duplicate:
                now = datetime.now(timezone.utc).isoformat()
                kg_columns = [
                    row[1] for row in cursor.execute("PRAGMA table_info(kg_entity_chunks)") if row[1] not in {"rowid"}
                ]
                if {"entity_id", "chunk_id"}.issubset(set(kg_columns)):
                    column_sql = ", ".join(kg_columns)
                    select_sql = ", ".join("?" if column == "chunk_id" else column for column in kg_columns)
                    cursor.execute(
                        f"""
                        INSERT OR IGNORE INTO kg_entity_chunks ({column_sql})
                        SELECT {select_sql}
                        FROM kg_entity_chunks
                        WHERE chunk_id = ?
                        """,
                        (canonical_id, duplicate_id),
                    )
                    cursor.execute("DELETE FROM kg_entity_chunks WHERE chunk_id = ?", (duplicate_id,))
                has_status = "status" in {row[1] for row in cursor.execute("PRAGMA table_info(chunks)")}
                cursor.execute(
                    f"""
                    UPDATE chunks
                    SET archived_at = COALESCE(archived_at, ?),
                        superseded_by = COALESCE(superseded_by, ?)
                        {", status = 'superseded'" if has_status else ""}
                    WHERE id = ?
                    """,
                    (now, canonical_id, duplicate_id),
                )
                for table in ("chunk_vectors", "chunk_vectors_binary"):
                    if cursor.execute(
                        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (table,)
                    ).fetchone():
                        cursor.execute(f"DELETE FROM {table} WHERE chunk_id = ?", (duplicate_id,))
        except apsw.BusyError as error:
            if not _rollback_failed_merge(cursor, "dedupe_merge", error) or attempt == BUSY_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(_busy_retry_delay(attempt))
            continue
        except Exception as error:
            _rollback_failed_merge(cursor, "dedupe_merge", error)
            raise
        else:
            cursor.execute("RELEASE dedupe_merge")
            if content_changed and not embedding_changed:
                logger.info("Dedupe merge kept vector: skipped_invalidation=1 reason=unchanged_embedding_input")
            return content_changed
    return content_changed


def merge_existing_chunk_seen(
    conn: Any, *, chunk_id: str, incoming: dict[str, Any], ensure_schema: bool = True
) -> bool:
    """Merge a repost that generated the same chunk_id as the canonical row."""
    if ensure_schema:
        ensure_dedupe_schema(conn)
    cursor = conn.cursor()
    row = cursor.execute(
        """
        SELECT content, tags, importance, half_life_days, COALESCE(seen_count, 1), last_seen_at, created_at
        FROM chunks
        WHERE id = ?
        """,
        (chunk_id,),
    ).fetchone()
    if not row:
        return False
    (
        existing_content,
        existing_tags,
        existing_importance,
        existing_half_life,
        existing_seen,
        existing_last,
        existing_created,
    ) = row
    if normalize_for_exact_hash(str(existing_content)) != normalize_for_exact_hash(str(incoming.get("content") or "")):
        return False

    merged_tags = sorted(_loads_tags(existing_tags) | _loads_tags(incoming.get("tags")))
    merged_importance = _max_optional_number(existing_importance, incoming.get("importance"))
    merged_half_life = _max_optional_number(existing_half_life, incoming.get("half_life_days"))
    last_seen_at = _latest_timestamp(
        existing_last, existing_created, incoming.get("last_seen_at"), incoming.get("created_at")
    )
    merged_tags_json = json.dumps(merged_tags) if merged_tags else None
    updates: dict[str, Any] = {
        "seen_count": int(existing_seen or 1) + int(incoming.get("seen_count") or 1),
        "last_seen_at": last_seen_at,
    }
    if not _tags_json_equivalent(existing_tags, merged_tags_json):
        updates["tags"] = merged_tags_json
    if merged_importance is not None:
        updates["importance"] = merged_importance
    if merged_half_life is not None:
        updates["half_life_days"] = merged_half_life
    from .agent_provenance import normalize_source_class
    from .source_visibility import THINKING_SOURCE_CLASS

    incoming_source_class = normalize_source_class(incoming.get("source_class"))
    # A thinking write never relabels a row that already exists: on a same-id merge the
    # existing row (a reply, or a user's message with the same words) keeps its class.
    # Both writers meet here: the direct watcher path and the production drain.
    if incoming_source_class == THINKING_SOURCE_CLASS:
        incoming_source_class = None
    if incoming_source_class is not None and "source_class" in {
        row[1] for row in cursor.execute("PRAGMA table_info(chunks)")
    }:
        updates["source_class"] = incoming_source_class
    assignments = ", ".join(f"{column} = ?" for column in updates)

    for attempt in range(BUSY_RETRY_ATTEMPTS):
        cursor.execute("SAVEPOINT dedupe_seen")
        try:
            cursor.execute(f"UPDATE chunks SET {assignments} WHERE id = ?", [*updates.values(), chunk_id])
            record_dedupe_audit(
                conn,
                dropped_id=chunk_id,
                kept_id=chunk_id,
                mechanism="sha256_same_id",
                hamming_distance_value=0,
            )
        except apsw.BusyError as error:
            if not _rollback_failed_merge(cursor, "dedupe_seen", error) or attempt == BUSY_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(_busy_retry_delay(attempt))
            continue
        except Exception as error:
            _rollback_failed_merge(cursor, "dedupe_seen", error)
            raise
        else:
            cursor.execute("RELEASE dedupe_seen")
            return True
    return True


def merge_existing_chunk_content(
    conn: Any, *, chunk_id: str, incoming: dict[str, Any], ensure_schema: bool = True
) -> bool:
    """Merge a same-id content update without aliasing the chunk to itself."""
    if ensure_schema:
        ensure_dedupe_schema(conn)
    cursor = conn.cursor()
    row = cursor.execute(
        """
        SELECT content, tags, importance, half_life_days, COALESCE(seen_count, 1), last_seen_at, created_at,
               dedupe_hash, simhash, simhash_band_0, simhash_band_1, simhash_band_2, simhash_band_3
        FROM chunks
        WHERE id = ?
        """,
        (chunk_id,),
    ).fetchone()
    if not row:
        return False
    (
        existing_content,
        existing_tags,
        existing_importance,
        existing_half_life,
        existing_seen,
        existing_last,
        existing_created,
    ) = row[:7]
    incoming_content = str(incoming.get("content") or "")
    merged_content = _merged_content(str(existing_content), incoming_content)
    content_changed = merged_content != str(existing_content)
    embedding_changed = content_changed and embedding_input(str(existing_content)) != embedding_input(merged_content)
    merged_tags = sorted(_loads_tags(existing_tags) | _loads_tags(incoming.get("tags")))
    merged_importance = _max_optional_number(existing_importance, incoming.get("importance"))
    merged_half_life = _max_optional_number(existing_half_life, incoming.get("half_life_days"))
    last_seen_at = _latest_timestamp(
        existing_last, existing_created, incoming.get("last_seen_at"), incoming.get("created_at")
    )
    updates: dict[str, Any] = {
        "seen_count": int(existing_seen or 1) + int(incoming.get("seen_count") or 1),
        "last_seen_at": last_seen_at,
    }
    updates.update(
        _changed_merge_fields(
            existing_content=str(existing_content),
            merged_content=merged_content,
            existing_tags=existing_tags,
            merged_tags=merged_tags,
            created_at=existing_created,
            existing_fingerprints=row[7:],
            has_content_hash=_has_content_hash_column(cursor),
        )
    )
    if merged_importance is not None:
        updates["importance"] = merged_importance
    if merged_half_life is not None:
        updates["half_life_days"] = merged_half_life
    assignments = ", ".join(f"{column} = ?" for column in updates)

    for attempt in range(BUSY_RETRY_ATTEMPTS):
        cursor.execute("SAVEPOINT dedupe_same_id_content")
        try:
            cursor.execute(f"UPDATE chunks SET {assignments} WHERE id = ?", [*updates.values(), chunk_id])
            if embedding_changed:
                _invalidate_merged_vectors(cursor, chunk_id)
            record_dedupe_audit(
                conn,
                dropped_id=chunk_id,
                kept_id=chunk_id,
                mechanism="same_id_content_merge",
                hamming_distance_value=None,
            )
        except apsw.BusyError as error:
            if (
                not _rollback_failed_merge(cursor, "dedupe_same_id_content", error)
                or attempt == BUSY_RETRY_ATTEMPTS - 1
            ):
                raise
            time.sleep(_busy_retry_delay(attempt))
            continue
        except Exception as error:
            _rollback_failed_merge(cursor, "dedupe_same_id_content", error)
            raise
        else:
            cursor.execute("RELEASE dedupe_same_id_content")
            if content_changed and not embedding_changed:
                logger.info("Dedupe merge kept vector: skipped_invalidation=1 reason=unchanged_embedding_input")
            return content_changed
    return content_changed


def row_to_incoming(row: Any) -> dict[str, Any]:
    return {
        "id": row[0],
        "content": row[1],
        "created_at": row[2],
        "tags": row[3],
        "importance": row[4],
        "half_life_days": row[5],
        "seen_count": row[6],
        "last_seen_at": row[7],
        "project": row[8],
        "content_type": row[9],
    }


def _drop_backfill_index(
    chunk_id: str,
    *,
    seen_hashes: dict[tuple[str | None, str | None, str], str],
    band_index: dict[tuple[str | None, str | None, str | None, str], set[str]],
    fingerprints: dict[str, str],
    numeric_index: dict[str, set[str]],
) -> None:
    fingerprints.pop(chunk_id, None)
    numeric_index.pop(chunk_id, None)
    for hash_value, indexed_id in list(seen_hashes.items()):
        if indexed_id == chunk_id:
            seen_hashes.pop(hash_value, None)
    for indexed_ids in band_index.values():
        indexed_ids.discard(chunk_id)


def _add_backfill_index(
    chunk_id: str,
    content: str,
    created_at: str | None,
    *,
    project: Any,
    content_type: Any,
    seen_hashes: dict[tuple[str | None, str | None, str], str],
    band_index: dict[tuple[str | None, str | None, str | None, str], set[str]],
    fingerprints: dict[str, str],
    numeric_index: dict[str, set[str]],
) -> DedupeFields:
    fields = compute_dedupe_fields(content, created_at)
    scope = _scope_key(project, content_type)
    seen_hashes[(*scope, fields.dedupe_hash)] = chunk_id
    if _exact_only(content):
        return fields
    fingerprints[chunk_id] = fields.simhash
    numeric_index[chunk_id] = _numeric_tokens(content)
    week_bucket = _week_bucket(created_at)
    for band in fields.bands:
        band_index.setdefault((*scope, week_bucket, band), set()).add(chunk_id)
    return fields


def backfill_dedupe_database(
    db_path: str | Path,
    *,
    batch_size: int = 1000,
    allow_live: bool = False,
) -> BackfillResult:
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    path = Path(db_path).expanduser().resolve()
    if path == Path(get_db_path()).expanduser().resolve() and not allow_live:
        raise ValueError(
            "Refusing to dedupe-backfill the default live DB; run against a snapshot or pass allow_live=True"
        )

    conn = apsw.Connection(str(path))
    conn.setbusytimeout(10_000)
    conn.enableloadextension(True)
    conn.loadextension(sqlite_vec.loadable_path())
    conn.enableloadextension(False)
    try:
        ensure_dedupe_schema(conn)
        cursor = conn.cursor()
        cursor.execute("PRAGMA wal_checkpoint(FULL)")
        total = cursor.execute(f"SELECT COUNT(*) FROM chunks WHERE {_active_clause(conn)}").fetchone()[0]
        seen_hashes: dict[tuple[str | None, str | None, str], str] = {}
        band_index: dict[tuple[str | None, str | None, str | None, str], set[str]] = {}
        fingerprints: dict[str, str] = {}
        numeric_index: dict[str, set[str]] = {}
        merged = 0
        hashed = 0
        scanned = 0
        batch_number = 0
        last_created_at = ""
        last_id = ""
        while True:
            rows = cursor.execute(
                f"""
                    SELECT id, content, created_at, tags, importance, half_life_days,
                           COALESCE(seen_count, 1), last_seen_at, project, content_type
                FROM chunks
                WHERE {_active_clause(conn)}
                  AND (COALESCE(created_at, '') > ?
                       OR (COALESCE(created_at, '') = ? AND id > ?))
                ORDER BY COALESCE(created_at, '') ASC, id ASC
                LIMIT ?
                """,
                (last_created_at, last_created_at, last_id, batch_size),
            ).fetchall()
            if not rows:
                break
            batch_number += 1
            last_created_at = str(rows[-1][2] or "")
            last_id = str(rows[-1][0])
            for row in rows:
                scanned += 1
                incoming = row_to_incoming(row)
                chunk_id = str(incoming["id"])
                still_active = cursor.execute(
                    f"SELECT dedupe_hash FROM chunks WHERE id = ? AND {_active_clause(conn)}",
                    (chunk_id,),
                ).fetchone()
                if not still_active:
                    continue
                content = str(incoming["content"])
                fields = compute_dedupe_fields(content, incoming.get("created_at"))
                stored_hash = fields.dedupe_hash
                if _exact_only(content) and still_active[0] == _legacy_hash(content):
                    stored_hash = still_active[0]
                scope = _scope_key(incoming.get("project"), incoming.get("content_type"))
                incoming_numbers = _numeric_tokens(str(incoming["content"]))
                cursor.execute(
                    """
                    UPDATE chunks
                    SET dedupe_hash = ?, simhash = ?,
                        simhash_band_0 = ?, simhash_band_1 = ?, simhash_band_2 = ?, simhash_band_3 = ?
                    WHERE id = ?
                    """,
                    (stored_hash, fields.simhash, *fields.bands, chunk_id),
                )
                hashed += 1
                hit: DuplicateHit | None = None
                hash_key = (*scope, fields.dedupe_hash)
                if hash_key in seen_hashes:
                    hit = DuplicateHit(seen_hashes[hash_key], "sha256", 0)
                elif not _exact_only(content) and len(normalize_for_dedupe(content).split()) >= MIN_SIMHASH_TOKENS:
                    candidate_ids: set[str] = set()
                    week_bucket = _week_bucket(incoming.get("created_at"))
                    for band in fields.bands:
                        candidate_ids.update(band_index.get((*scope, week_bucket, band), set()))
                    best_id = None
                    best_distance = SIMHASH_BITS
                    for candidate_id in candidate_ids:
                        if numeric_index.get(candidate_id, set()) != incoming_numbers:
                            continue
                        distance = hamming_distance(fields.simhash, fingerprints.get(candidate_id))
                        if distance <= SIMHASH_THRESHOLD and distance < best_distance:
                            best_id = candidate_id
                            best_distance = distance
                    if best_id is not None:
                        hit = DuplicateHit(best_id, "simhash", best_distance)
                if hit is not None:
                    merge_duplicate_chunk(
                        conn,
                        canonical_id=hit.canonical_chunk_id,
                        duplicate_id=chunk_id,
                        incoming=incoming,
                        mechanism=hit.mechanism,
                        hamming_distance_value=hit.hamming_distance,
                        archive_existing_duplicate=True,
                    )
                    alias_row = cursor.execute(
                        """
                        SELECT 1 FROM chunk_id_alias
                        WHERE old_chunk_id = ? AND canonical_chunk_id = ?
                        """,
                        (chunk_id, hit.canonical_chunk_id),
                    ).fetchone()
                    if not alias_row:
                        canonical_row = cursor.execute(
                            "SELECT 1 FROM chunks WHERE id = ?",
                            (hit.canonical_chunk_id,),
                        ).fetchone()
                        if not canonical_row:
                            _drop_backfill_index(
                                hit.canonical_chunk_id,
                                seen_hashes=seen_hashes,
                                band_index=band_index,
                                fingerprints=fingerprints,
                                numeric_index=numeric_index,
                            )
                        _add_backfill_index(
                            chunk_id,
                            str(incoming["content"]),
                            incoming.get("created_at"),
                            project=incoming.get("project"),
                            content_type=incoming.get("content_type"),
                            seen_hashes=seen_hashes,
                            band_index=band_index,
                            fingerprints=fingerprints,
                            numeric_index=numeric_index,
                        )
                        continue
                    merged_row = cursor.execute(
                        "SELECT content, created_at FROM chunks WHERE id = ?",
                        (hit.canonical_chunk_id,),
                    ).fetchone()
                    if merged_row:
                        _drop_backfill_index(
                            hit.canonical_chunk_id,
                            seen_hashes=seen_hashes,
                            band_index=band_index,
                            fingerprints=fingerprints,
                            numeric_index=numeric_index,
                        )
                        _add_backfill_index(
                            hit.canonical_chunk_id,
                            str(merged_row[0]),
                            merged_row[1],
                            project=incoming.get("project"),
                            content_type=incoming.get("content_type"),
                            seen_hashes=seen_hashes,
                            band_index=band_index,
                            fingerprints=fingerprints,
                            numeric_index=numeric_index,
                        )
                        seen_hashes[hash_key] = hit.canonical_chunk_id
                    merged += 1
                else:
                    _add_backfill_index(
                        chunk_id,
                        str(incoming["content"]),
                        incoming.get("created_at"),
                        project=incoming.get("project"),
                        content_type=incoming.get("content_type"),
                        seen_hashes=seen_hashes,
                        band_index=band_index,
                        fingerprints=fingerprints,
                        numeric_index=numeric_index,
                    )
            logger.info("dedupe backfill progress: scanned=%d/%d merged=%d", scanned, total, merged)
            if batch_number % 3 == 0:
                cursor.execute("PRAGMA wal_checkpoint(FULL)")
        cursor.execute("PRAGMA wal_checkpoint(FULL)")
        return BackfillResult(scanned=scanned, merged=merged, hashed=hashed)
    finally:
        conn.close()


RESIMHASH_MIGRATION_NAME = "2026_06_11_content_only_simhash_v1"


def _ensure_resimhash_progress_schema(cursor: Any) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS dedupe_resimhash_progress (
            migration_name TEXT PRIMARY KEY,
            last_id TEXT,
            scanned INTEGER NOT NULL DEFAULT 0,
            updated INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        )
        """
    )


def resimhash_dedupe_database(
    db_path: str | Path,
    *,
    batch_size: int = 5000,
    checkpoint_every: int = 3,
    allow_live: bool = False,
    migration_name: str = RESIMHASH_MIGRATION_NAME,
) -> ResimhashResult:
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be a positive integer")
    path = Path(db_path).expanduser().resolve()
    if path == Path(get_db_path()).expanduser().resolve() and not allow_live:
        raise ValueError("Refusing to re-simhash the default live DB; stop enrichment and pass allow_live=True")

    conn = apsw.Connection(str(path))
    conn.setbusytimeout(30_000)
    try:
        cursor = conn.cursor()
        ensure_dedupe_schema(conn)
        _ensure_resimhash_progress_schema(cursor)
        cursor.execute("PRAGMA wal_checkpoint(FULL)")
        now = datetime.now(timezone.utc).isoformat()
        row = cursor.execute(
            """
            SELECT last_id, scanned, updated, completed_at
            FROM dedupe_resimhash_progress
            WHERE migration_name = ?
            """,
            (migration_name,),
        ).fetchone()
        if row and row[3]:
            return ResimhashResult(scanned=int(row[1]), updated=int(row[2]), last_id=row[0], complete=True)
        if row:
            last_id = str(row[0] or "")
            scanned = int(row[1] or 0)
            updated = int(row[2] or 0)
        else:
            last_id = ""
            scanned = 0
            updated = 0
            cursor.execute(
                """
                INSERT INTO dedupe_resimhash_progress(
                    migration_name, last_id, scanned, updated, started_at, updated_at
                )
                VALUES (?, '', 0, 0, ?, ?)
                """,
                (migration_name, now, now),
            )

        batches = 0
        while True:
            rows = cursor.execute(
                """
                SELECT id, content, created_at
                FROM chunks
                WHERE id > ?
                  AND content IS NOT NULL
                  AND simhash IS NOT NULL
                ORDER BY id ASC
                LIMIT ?
                """,
                (last_id, batch_size),
            ).fetchall()
            if not rows:
                break
            cursor.execute("BEGIN IMMEDIATE")
            try:
                for chunk_id, content, created_at in rows:
                    fields = compute_dedupe_fields(str(content), created_at)
                    cursor.execute(
                        """
                        UPDATE chunks
                        SET simhash = ?,
                            simhash_band_0 = ?,
                            simhash_band_1 = ?,
                            simhash_band_2 = ?,
                            simhash_band_3 = ?
                        WHERE id = ?
                        """,
                        (fields.simhash, *fields.bands, chunk_id),
                    )
                last_id = str(rows[-1][0])
                scanned += len(rows)
                updated += len(rows)
                cursor.execute(
                    """
                    UPDATE dedupe_resimhash_progress
                    SET last_id = ?, scanned = ?, updated = ?, updated_at = ?
                    WHERE migration_name = ?
                    """,
                    (last_id, scanned, updated, datetime.now(timezone.utc).isoformat(), migration_name),
                )
                cursor.execute("COMMIT")
            except Exception:
                cursor.execute("ROLLBACK")
                raise
            batches += 1
            logger.info("dedupe re-simhash progress: scanned=%d updated=%d last_id=%s", scanned, updated, last_id)
            if batches % checkpoint_every == 0:
                cursor.execute("PRAGMA wal_checkpoint(FULL)")

        completed_at = datetime.now(timezone.utc).isoformat()
        cursor.execute(
            """
            UPDATE dedupe_resimhash_progress
            SET completed_at = ?, updated_at = ?
            WHERE migration_name = ?
            """,
            (completed_at, completed_at, migration_name),
        )
        cursor.execute("PRAGMA wal_checkpoint(FULL)")
        return ResimhashResult(scanned=scanned, updated=updated, last_id=last_id or None, complete=True)
    finally:
        conn.close()


def resimhash_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recompute BrainLayer stored simhashes with content-only fingerprints."
    )
    parser.add_argument("--db", default=get_db_path(), help="SQLite DB path to process")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=3, help="WAL checkpoint every N batches")
    parser.add_argument("--allow-live", action="store_true", help="Allow processing the canonical live DB")
    args = parser.parse_args(argv)
    result = resimhash_dedupe_database(
        args.db,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
        allow_live=args.allow_live,
    )
    print(json.dumps(result.__dict__, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill BrainLayer dedupe fields and merge duplicate chunks.")
    parser.add_argument("--db", required=True, help="SQLite snapshot path to process")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--allow-live", action="store_true", help="Allow processing the canonical live DB")
    args = parser.parse_args(argv)
    result = backfill_dedupe_database(args.db, batch_size=args.batch_size, allow_live=args.allow_live)
    print(json.dumps(result.__dict__, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
