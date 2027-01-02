"""Search and retrieval methods for VectorStore (mixin)."""

import copy
import hashlib
import json
import logging
import math
import os
import re
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import apsw
import numpy as np

from . import fts_parts, fts_readers, fts_tagged, search_profile
from ._helpers import _escape_fts5_query, _is_sqlite_busy_error, escape_like, serialize_f32
from .agent_profiles import boost_weight, source_weight, validate_agent_profile
from .archive_lifecycle import lifecycle_active_clauses
from .chunk_origin import CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT, is_precompact_checkpoint_content
from .content_class import DEFAULT_CONTENT_CLASS, normalize_content_class
from .date_range import created_between
from .dedupe import resolve_chunk_id
from .ingest_guard import is_recursive_search_output
from .number_mask import mask_for_storage
from .scoping import ConsumerScope
from .source_visibility import THINKING_SOURCE_CLASS, hidden_source_class_sql, hidden_source_classes

_sleep = time.sleep

# Compare markers around each scan so failures in either KNN pass stay local to this execution context.
_last_knn_count_failure: ContextVar[object | None] = ContextVar("last_knn_count_failure", default=None)

# ── hybrid_search result cache ───────────────────────────────────────────────
# Caches identical (store, query_text, filters) → results for 60s.
# Warm repeated queries (e.g. hook firing on the same prompt twice) return
# instantly instead of re-running the full 303K-vector brute-force scan.
#
# Correctness constraints:
# - Store-scoped: different DB files must never share cached results.
# - Filter-scoped: all query-affecting filters belong in the cache key.
# - Copy-on-read: callers enrich and mutate result metadata after search.
_HYBRID_CACHE_TTL = 60.0  # seconds
_HYBRID_CACHE_MAX = 128  # max entries (LRU eviction)
RRF_VECTOR_ALPHA = 0.25
_MMR_CANDIDATE_LIMIT = 50
# Keep exact-word hits for short searches and give longer questions room for meaning-only matches.
_RERANK_MERGED = 20
_RERANK_CLOSEST = 10
_RERANK_MIN_WORDS = 5
# ettin-reranker-32m-v1, five or more words, best of five shown notes (2027-01-01).
# Flagged 30/35 absent subjects and 3/10 graded unanswered questions.
# With the right note shown, flagged 0/61 graded and 3/64 synthetic questions.
_RERANK_WEAK_MAX = 8.6
_RERANK_COPY_COSINE = 0.95
_DEFAULT_MMR_LAMBDA = 0.7
try:
    _MMR_LAMBDA = float(os.environ.get("BRAINLAYER_MMR_LAMBDA", str(_DEFAULT_MMR_LAMBDA)))
    if not math.isfinite(_MMR_LAMBDA):
        raise ValueError
    _MMR_LAMBDA = max(0.0, min(1.0, _MMR_LAMBDA))
except (TypeError, ValueError):
    _MMR_LAMBDA = _DEFAULT_MMR_LAMBDA
_FILTERED_KNN_MAX = 2000
# BrainBar helper requests need a bounded candidate scan so semantic results
# can beat the Swift fallback budget even when checkpoint/audit filters are large.
_BRAINBAR_HELPER_FAST_K = 400
# Primary and opening share one helper deadline. The other probes start their own clocks.
_BRAINBAR_HELPER_FTS_BUDGET_MS = 600.0
# Target rows per part. A large common question can start with a larger intersection.
_BRAINBAR_HELPER_FTS_PART_ROWS = 20_000
_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS = 50.0
# Up to this many rows with the words and the tag, a tagged search scores only those.
_TAGGED_FTS_MAX_ROWS = 200_000
_EXACT_TAG_ROWS = 1_000
# Up to this many notes in the range, a search with a date scores only those. On 180,000 to 250,000 invented notes
# common words were much faster below this number and slower with 18,000; rare words lose about 15 ms near it.
_DATED_FTS_MAX_ROWS = 10_000
# The same condition twice. The list costs a read per note with the tag, then almost nothing per row: right for a
# rare tag and many rows. The check costs one index seek per row, whatever the tag: right for few rows.
_TAG_LISTED_SQL = "c.id IN (SELECT chunk_id FROM chunk_tags WHERE tag = ?)"
_TAG_CHECKED_SQL = "EXISTS (SELECT 1 FROM chunk_tags has_tag WHERE has_tag.chunk_id = c.id AND has_tag.tag = ?)"
_WARM_OPENING_FTS_BUDGET_MS = 50.0
# sqlite-vec rejects vec0 KNN queries above this hard limit.
_SQLITE_VEC_MAX_K = 4096
META_NOISE_PATTERNS = [
    "brain_search(",
    "brain_entity(",
    "brain_recall(",
    "| # | Summary | Rating |",
    "| Summary shown | Tags | Quality |",
    "Grounding Results — Prompt",
]
META_NOISE_PATTERNS_CASEFOLDED = [pattern.casefold() for pattern in META_NOISE_PATTERNS]
_ALNUM_ONLY_RE = re.compile(r"[^a-z0-9]+")
_PRECOMPACT_TAG_MARKERS = frozenset(
    {
        "precompact",
        "precompactcheckpoint",
    }
)
_QUARANTINE_TAG_MARKERS = frozenset({"quarantine", "quarantined"})
_NOISE_CONTENT_PATTERNS = (
    "[precompact checkpoint]",
    "# precompact checkpoint",
    "session-restore",
    "# session-restore",
)
_NOISE_RERANK_DEMOTION = 0.05
_RECENCY_SINGLE_TERM_RE = re.compile(r"\b(?:current|latest|recent|today)\b", re.IGNORECASE)
_RECENCY_THIS_WEEK_RE = re.compile(r"\bthis\s+week\b", re.IGNORECASE)
_ENTITY_SURFACE_TOKEN_RE = re.compile(r"[/@]?[A-Za-z0-9][A-Za-z0-9_.@/-]*")
_ENTITY_SURFACE_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "before",
        "current",
        "decide",
        "decided",
        "detail",
        "details",
        "does",
        "from",
        "have",
        "implementation",
        "latest",
        "recent",
        "search",
        "that",
        "this",
        "today",
        "what",
        "when",
        "where",
        "which",
        "with",
        "work",
    }
)
AUDIT_RECURSION_TAG_PATTERNS = (
    "{tag_expr} = 'audit'",
    "{tag_expr} = 'audit-recursion'",
    "{tag_expr} = 'audit_recursion'",
    "{tag_expr} = 'meta-research'",
    "{tag_expr} = 'r0x'",
    "{tag_expr} = 'r02'",
    "{tag_expr} GLOB 'r0[0-9]'",
)

# Module-level LRU cache: {cache_key: (result, timestamp, reader_state)}.
# reader_state contains an application-owned per-connection token because
# PRAGMA data_version values from different SQLite connections are not
# comparable.
_hybrid_cache: "OrderedDict[tuple, tuple[dict, float, tuple[object, int] | None]]" = OrderedDict()


_FTS_HITS_FUNCTION = "brainlayer_fts_hits"
_fts_hits_connections: "weakref.WeakSet" = weakref.WeakSet()


def _knows_fts_hits(connection: Any) -> bool:
    """Whether this reader can report how often a row holds each word. Teaches it on first use."""
    register = getattr(connection, "register_fts5_function", None)  # APSW 3.47 and later.
    if register is None:
        return False
    if connection not in _fts_hits_connections:  # FTS5 keeps every copy, so only once.
        register(_FTS_HITS_FUNCTION, fts_parts.read_hits)
        _fts_hits_connections.add(connection)
    return True


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def _rrf_vector_alpha() -> float:
    raw = os.environ.get("BRAINLAYER_RRF_ALPHA")
    if raw is None:
        return RRF_VECTOR_ALPHA
    try:
        alpha = float(raw)
    except (TypeError, ValueError):
        return RRF_VECTOR_ALPHA
    if not math.isfinite(alpha):
        return RRF_VECTOR_ALPHA
    return max(0.0, min(1.0, alpha))


def _weighted_rrf_score(
    *,
    semantic_rank: int | None,
    fts_rank: int | None,
    k: int,
    alpha: float,
) -> float:
    score = 0.0
    if semantic_rank is not None:
        score += alpha / (k + semantic_rank)
    if fts_rank is not None:
        score += (1.0 - alpha) / (k + fts_rank)
    return score


def _has_recency_intent(query_text: str) -> bool:
    """Return true when recency words appear as terms, not substrings."""
    return bool(_RECENCY_SINGLE_TERM_RE.search(query_text) or _RECENCY_THIS_WEEK_RE.search(query_text))


def _page_opening_id(connection: apsw.Connection, query_text: str, rows: list[tuple]) -> str | None:
    """Match the same initial phrase as chunks_fts (default unicode61) without another scan."""
    tokenize = connection.fts5_tokenizer("unicode61")

    def tokens(text, mode):
        return tokenize(text.encode(), mode, None, include_offsets=False, include_colocated=False)

    phrase = tokens(query_text.replace('"', ""), apsw.FTS5_TOKENIZE_QUERY)
    if not phrase:
        return None
    for cid, _, content, *_ in rows:
        # Read past the last requested token so a clipped word cannot look like an exact hit.
        end = max(256, 2 * len(query_text))
        while True:
            prefix = tokens(content[:end], apsw.FTS5_TOKENIZE_DOCUMENT)
            if len(prefix) > len(phrase) or end >= len(content):
                if prefix[: len(phrase)] == phrase:
                    return cid
                break
            end *= 2
    return None


def _normalize_entity_surface(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _entity_single_token_signal(token: str) -> bool:
    value = token.strip()
    if not value:
        return False
    lowered = value.casefold()
    if lowered in _ENTITY_SURFACE_STOPWORDS:
        return False
    return (
        value.startswith(("/", "@"))
        or "." in value
        or any(character.isdigit() for character in value)
        or any(character.isupper() for character in value)
    )


def _kg_boost_query_surface_keys(query_text: str) -> tuple[set[str], set[str]]:
    tokens = _ENTITY_SURFACE_TOKEN_RE.findall(query_text or "")
    if not tokens:
        return set(), set()

    alias_keys: set[str] = set()
    fts_name_keys: set[str] = set()
    max_ngram = min(4, len(tokens))
    for size in range(1, max_ngram + 1):
        for start in range(0, len(tokens) - size + 1):
            surface = " ".join(tokens[start : start + size])
            key = _normalize_entity_surface(surface)
            if not key:
                continue
            alias_keys.add(key)
            if size > 1 or _entity_single_token_signal(tokens[start]):
                fts_name_keys.add(key)
    return alias_keys, fts_name_keys


def _kg_boost_entity_matches(store: Any, query_text: str, *, limit: int = 8) -> list[dict[str, str]]:
    """Resolve query-mentioned entities through kg_entities_fts plus exact aliases.

    The FTS query is a shortlist only; rows must still match a normalized query
    surface exactly so generic lower-case topic words do not trigger KG boosts.
    """
    alias_keys, fts_name_keys = _kg_boost_query_surface_keys(query_text)
    if not alias_keys and not fts_name_keys:
        return []

    fts_query = _escape_fts5_query(query_text, match_mode="or")
    if not fts_query:
        return []

    cursor = store._read_cursor()
    alias_values = sorted(alias_keys)
    alias_placeholders = ", ".join("?" for _ in alias_values)
    alias_normalizer = """
        LOWER(
            REPLACE(
                REPLACE(
                    REPLACE(
                        REPLACE(
                            REPLACE(
                                REPLACE(a.alias, '-', ''),
                            '_', ''),
                        '.', ''),
                    ' ', ''),
                '/', ''),
            '@', '')
        )
    """
    rows = list(
        cursor.execute(
            f"""
            WITH fts_matches AS (
                SELECT e.id, e.name, e.entity_type, NULL AS matched_alias, f.rank
                FROM kg_entities_fts f
                JOIN kg_entities e ON f.entity_id = e.id
                WHERE kg_entities_fts MATCH ?
                ORDER BY f.rank
                LIMIT ?
            ),
            alias_matches AS (
                SELECT e.id, e.name, e.entity_type, a.alias AS matched_alias, NULL AS rank
                FROM kg_entity_aliases a
                JOIN kg_entities e ON a.entity_id = e.id
                WHERE {alias_normalizer} IN ({alias_placeholders})
                ORDER BY e.name, e.id
                LIMIT ?
            )
            SELECT id, name, entity_type, matched_alias, rank FROM fts_matches
            UNION ALL
            SELECT id, name, entity_type, matched_alias, rank FROM alias_matches
            """,
            (fts_query, max(limit * 5, 20), *alias_values, max(limit * 5, 20)),
        )
    )

    matches: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for entity_id, name, entity_type, matched_alias, _rank in rows:
        name_key = _normalize_entity_surface(str(name))
        alias_key = _normalize_entity_surface(str(matched_alias)) if matched_alias else ""
        if not ((matched_alias and alias_key in alias_keys) or name_key in fts_name_keys):
            continue
        if entity_id in seen_ids:
            continue
        seen_ids.add(str(entity_id))
        matches.append({"id": str(entity_id), "name": str(name), "entity_type": str(entity_type)})
        if len(matches) >= limit:
            break
    return matches


def _optional_table_missing(store: Any, error: Exception, tables: tuple[str, ...]) -> bool:
    # SQLite uses generic SQLITE_ERROR for a missing table. Only inspect the schema
    # after that error, never for busy, interrupted or I/O failures.
    if not isinstance(error, apsw.SQLError):
        return False
    try:
        placeholders = ", ".join("?" for _ in tables)
        row = (
            store._read_cursor()
            .execute(f"SELECT count(*) FROM sqlite_schema WHERE type = 'table' AND name IN ({placeholders})", tables)
            .fetchone()
        )
        return row is not None and row[0] < len(tables)
    except apsw.Error:
        return False


def _kg_linked_chunk_ids_for_query(store: Any, query_text: str, *, entity_limit: int = 8) -> set[str]:
    matches = _kg_boost_entity_matches(store, query_text, limit=entity_limit)
    entity_ids = [match["id"] for match in matches]
    if not entity_ids:
        return set()

    cursor = store._read_cursor()
    placeholders = ", ".join("?" for _ in entity_ids)
    rows = list(
        cursor.execute(
            f"""
            SELECT DISTINCT chunk_id
            FROM kg_entity_chunks
            WHERE entity_id IN ({placeholders})
            """,
            entity_ids,
        )
    )
    return {str(row[0]) for row in rows}


def clear_hybrid_search_cache(store_key: Any = None) -> None:
    """Clear cached hybrid search results, optionally scoped to a single DB."""
    if store_key is None:
        _hybrid_cache.clear()
        return

    normalized_store_key = os.fspath(store_key)
    stale_keys = [key for key in _hybrid_cache if key and key[0] == normalized_store_key]
    for key in stale_keys:
        _hybrid_cache.pop(key, None)


def _hybrid_embedding_key(query_embedding: Optional[List[float]]) -> bytes:
    """Hash embeddings so cache keys stay stable across equivalent iterables."""
    if query_embedding is None:
        return b""
    embedding_bytes = serialize_f32([float(value) for value in query_embedding])
    return hashlib.sha256(embedding_bytes).digest()


def _hybrid_cache_key(
    store_key: str,
    query_text: str,
    query_embedding: Optional[List[float]],
    n_results: int,
    project_filter: Optional[str],
    content_type_filter: Optional[str],
    source_filter: Optional[str],
    sender_filter: Optional[str],
    language_filter: Optional[str],
    tag_filter: Optional[str],
    intent_filter: Optional[str],
    importance_min: Optional[float],
    date_from: Optional[str],
    date_to: Optional[str],
    sentiment_filter: Optional[str],
    entity_id: Optional[str],
    agent_id: Optional[str],
    k: int,
    include_archived: bool = False,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: Optional[str] = None,
    recency_rerank: bool = False,
    recency_decay: bool = False,
    importance_rerank: bool = False,
    warm_rrf: bool = False,
    rrf_vector_alpha: float = RRF_VECTOR_ALPHA,
) -> tuple:
    return (
        store_key,
        query_text,
        _hybrid_embedding_key(query_embedding),
        n_results,
        project_filter,
        content_type_filter,
        source_filter,
        sender_filter,
        language_filter,
        tag_filter,
        intent_filter,
        importance_min,
        date_from,
        date_to,
        sentiment_filter,
        entity_id,
        agent_id,
        k,
        include_archived,
        include_checkpoints,
        include_audit,
        include_operational,
        normalize_content_class(content_class_filter) if content_class_filter else None,
        recency_rerank,
        recency_decay,
        importance_rerank,
        warm_rrf,
        rrf_vector_alpha,
    )


def _content_class_where(
    column_expr: str,
    *,
    query_text: str | None = None,
    include_operational: bool = False,
    content_class_filter: str | None = None,
) -> tuple[str | None, list[Any]]:
    """Build SQL enforcing default operational/test/benchmark exclusion.

    NULL is treated as knowledge so pre-backfill rows remain visible.
    """
    if content_class_filter:
        return f"COALESCE({column_expr}, ?) = ?", [
            DEFAULT_CONTENT_CLASS,
            normalize_content_class(content_class_filter),
        ]
    del query_text
    if include_operational:
        return None, []
    return f"COALESCE({column_expr}, ?) NOT IN ('operational', 'test', 'benchmark', 'cold')", [DEFAULT_CONTENT_CLASS]


def _content_class_expr(store: Any, alias: str | None = None) -> str:
    if getattr(store, "_has_content_class", True):
        return f"{alias}.content_class" if alias else "content_class"
    return f"'{DEFAULT_CONTENT_CLASS}'"


def _source_class_where(
    store: Any,
    *,
    alias: str | None = None,
    include_hidden_source_classes: bool = False,
) -> str | None:
    """Build the unadvertised source-class visibility gate.

    Legacy NULL rows stay visible. The internal opt-in reveals desktop and
    agent-thinking rows, while brain-worker rows remain excluded even if a
    legacy leak exists.
    """
    if not getattr(store, "_has_source_class", False):
        return None
    column = f"{alias}.source_class" if alias else "source_class"
    return hidden_source_class_sql(column, include_hidden_source_classes=include_hidden_source_classes)


def _context_class_fields(source_class: Any) -> dict[str, Any]:
    """Label a context row's class: thinking is shown in expand, never passed off as said aloud."""
    return {"source_class": source_class, "thinking": source_class == THINKING_SOURCE_CLASS}


def _effective_project_filter(project_filter: Optional[str], consumer_scope: ConsumerScope | None) -> Optional[str]:
    if consumer_scope is not None:
        return consumer_scope.project_filter
    return project_filter


def _effective_project_filters(project_filter: Optional[str], consumer_scope: ConsumerScope | None) -> tuple[str, ...]:
    if consumer_scope is not None:
        if consumer_scope.project_filters:
            return consumer_scope.project_filters
        if consumer_scope.project_filter:
            return (consumer_scope.project_filter,)
        return ()
    return (project_filter,) if project_filter else ()


def _effective_source_filter(source_filter: Optional[str], consumer_scope: ConsumerScope | None) -> Optional[str]:
    if consumer_scope is not None and consumer_scope.source_filter is not None:
        return consumer_scope.source_filter
    return source_filter


def _effective_include_checkpoints(include_checkpoints: bool, consumer_scope: ConsumerScope | None) -> bool:
    if consumer_scope is not None:
        return include_checkpoints or consumer_scope.include_checkpoints
    return include_checkpoints


def _project_scope_where(
    column_expr: str,
    project_filter: Optional[str],
    consumer_scope: ConsumerScope | None,
) -> tuple[str | None, list[Any]]:
    if consumer_scope is not None and consumer_scope.deny_all:
        return "0 = 1", []

    effective_projects = _effective_project_filters(project_filter, consumer_scope)
    if not effective_projects:
        return None, []

    placeholders = ", ".join("?" for _ in effective_projects)
    if consumer_scope is not None and not consumer_scope.allow_null_project:
        return f"{column_expr} IN ({placeholders})", list(effective_projects)
    return f"({column_expr} IN ({placeholders}) OR {column_expr} IS NULL)", list(effective_projects)


def _metadata_matches_project_scope(
    metadata: dict[str, Any],
    project_filter: Optional[str],
    consumer_scope: ConsumerScope | None,
) -> bool:
    if consumer_scope is not None and consumer_scope.deny_all:
        return False

    effective_projects = _effective_project_filters(project_filter, consumer_scope)
    if not effective_projects:
        return True

    project = metadata.get("project")
    if project in effective_projects:
        return True
    if project is None:
        return consumer_scope is None or consumer_scope.allow_null_project
    return False


def _optional_chunk_expr(store: Any, column: str, alias: str | None = None, fallback: str = "NULL") -> str:
    attr = f"_has_{column}"
    if getattr(store, attr, False):
        return f"{alias}.{column}" if alias else column
    return f"{fallback} AS {column}"


def _temporal_current_clause(store: Any, alias: str | None = None) -> str | None:
    if not getattr(store, "_has_invalid_at", False):
        return None
    return f"{alias}.invalid_at IS NULL" if alias else "invalid_at IS NULL"


def _clone_hybrid_result(result: Dict[str, List]) -> Dict[str, List]:
    """Return a defensive deep copy of cached hybrid_search results."""
    return copy.deepcopy(result)


def _contains_meta_noise(content: Optional[str]) -> bool:
    if not content:
        return False
    content_folded = content.casefold()
    return any(pattern in content_folded for pattern in META_NOISE_PATTERNS_CASEFOLDED)


def _is_noise_tag(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = _ALNUM_ONLY_RE.sub("", value.casefold())
    return normalized in _PRECOMPACT_TAG_MARKERS or normalized in _QUARANTINE_TAG_MARKERS


def _contains_precompact_or_quarantined_meta(
    meta: dict[str, Any],
    content: str | None = None,
    *,
    include_checkpoints: bool = False,
) -> bool:
    if meta is None:
        return False

    has_precompact_signal = is_precompact_checkpoint_content(content)
    has_quarantine_signal = False

    tags = meta.get("tags", [])
    if isinstance(tags, list):
        for tag in tags:
            if _is_noise_tag(tag):
                normalized = _ALNUM_ONLY_RE.sub("", tag.casefold())
                if normalized in _QUARANTINE_TAG_MARKERS:
                    has_quarantine_signal = True
                else:
                    has_precompact_signal = True
    elif isinstance(tags, str):
        try:
            parsed = json.loads(tags)
        except (json.JSONDecodeError, TypeError):
            parsed = []
        if isinstance(parsed, list):
            for tag in parsed:
                if _is_noise_tag(tag):
                    normalized = _ALNUM_ONLY_RE.sub("", tag.casefold())
                    if normalized in _QUARANTINE_TAG_MARKERS:
                        has_quarantine_signal = True
                    else:
                        has_precompact_signal = True

    for key in ("quarantine", "quarantined", "is_quarantine", "is_quarantined"):
        value = meta.get(key)
        if isinstance(value, bool):
            if value:
                has_quarantine_signal = True
        elif isinstance(value, (int, float)):
            if bool(value):
                has_quarantine_signal = True
        elif isinstance(value, str):
            if value.casefold() in {"true", "1", "yes", "quarantine", "quarantined"}:
                has_quarantine_signal = True

    for key, value in meta.items():
        if isinstance(key, str) and _is_noise_tag(key):
            normalized = _ALNUM_ONLY_RE.sub("", key.casefold())
            if normalized in _QUARANTINE_TAG_MARKERS:
                has_quarantine_signal = True
            else:
                has_precompact_signal = True
        if isinstance(value, str) and _is_noise_tag(value):
            normalized = _ALNUM_ONLY_RE.sub("", value.casefold())
            if normalized in _QUARANTINE_TAG_MARKERS:
                has_quarantine_signal = True
            else:
                has_precompact_signal = True

    normalized_content = content.casefold() if content else ""
    if any(pattern in normalized_content for pattern in _NOISE_CONTENT_PATTERNS):
        has_precompact_signal = True

    return has_quarantine_signal or (has_precompact_signal and not include_checkpoints)


def _audit_recursion_tag_predicate(tag_expr: str) -> str:
    lowered = f"LOWER(CAST({tag_expr} AS TEXT))"
    return "(" + " OR ".join(pattern.format(tag_expr=lowered) for pattern in AUDIT_RECURSION_TAG_PATTERNS) + ")"


def _audit_recursion_exclusion_sql(
    chunk_id_expr: str,
    tags_expr: str,
    *,
    content_expr: str = "content",
    use_chunk_tags: bool = True,
) -> str:
    if use_chunk_tags:
        tag_filter = (
            "NOT EXISTS ("
            "SELECT 1 FROM chunk_tags audit_tags "
            f"WHERE audit_tags.chunk_id = {chunk_id_expr} "
            f"AND {_audit_recursion_tag_predicate('audit_tags.tag')}"
            ")"
        )
    else:
        tags_json = f"CASE WHEN json_valid({tags_expr}) THEN {tags_expr} ELSE '[]' END"
        tag_filter = (
            "NOT EXISTS ("
            f"SELECT 1 FROM json_each({tags_json}) audit_tags "
            f"WHERE {_audit_recursion_tag_predicate('audit_tags.value')}"
            ")"
        )

    content_expr = f"COALESCE(CAST({content_expr} AS TEXT), '')"
    compact_content_expr = (
        f"REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(LOWER({content_expr}), ' ', ''), char(9), ''), "
        "char(10), ''), char(11), ''), char(12), ''), char(13), '')"
    )
    # See _whole_protocol_output and BrainDatabase.factTextClause. Only candidate
    # rows need full JSON validation or the whitespace-insensitive box check.
    blanks = "char(9,10,11,12,13,32)"
    recursive_content_filter = f"""
        CASE
            WHEN instr({blanks} || '┌AaMm{{`', substr({content_expr}, 1, 1)) = 0 THEN 1
            WHEN substr(ltrim({content_expr}, {blanks}), 1, 1) = '┌' THEN
                NOT EXISTS (SELECT 1 FROM (SELECT {compact_content_expr} AS box LIMIT 1)
                    WHERE box GLOB '┌─brain_*:*' OR box LIKE '┌─entity:%' OR box LIKE '┌─entitysearch:%')
            WHEN substr(ltrim({content_expr}, {blanks}), 1, 1) IN ('A','a','M','m','{{','`') THEN
                NOT EXISTS (SELECT 1 FROM (
                    SELECT CASE
                        WHEN msg GLOB '```json*```' THEN trim(substr(msg, 8, length(msg)-10), {blanks})
                        WHEN msg GLOB '```*```' THEN trim(substr(msg, 4, length(msg)-6), {blanks})
                        ELSE msg END AS body
                    FROM (
                        SELECT CASE WHEN raw LIKE 'assistant:%' THEN ltrim(substr(raw, 11), {blanks})
                                    ELSE raw END AS msg
                        FROM (SELECT lower(trim({content_expr}, {blanks})) AS raw LIMIT 1) LIMIT 1
                    ) LIMIT 1
                ) WHERE body = 'mcp brainlayer memory: invalid json-rpc message'
                     OR (body LIKE 'mcp brainlayer memory: invalid json-rpc message:%'
                         AND instr(body, char(10)) = 0 AND instr(body, char(13)) = 0)
                     OR CASE WHEN json_valid(body) THEN json_extract(body, '$.jsonrpc') = '2.0' END)
            ELSE 1 END
    """
    return f"({tag_filter} AND {recursive_content_filter})"


def _is_audit_recursion_metadata(meta: dict, content: str | None = None) -> bool:
    if is_recursive_search_output(content):
        return True
    tags = meta.get("tags")
    if not isinstance(tags, list):
        return False
    for tag in tags:
        normalized = str(tag).casefold()
        if normalized in {"audit", "audit-recursion", "audit_recursion", "meta-research"}:
            return True
        if normalized in {"r02", "r0x"}:
            return True
        if len(normalized) == 3 and normalized[:2] == "r0" and normalized[2].isdigit():
            return True
    return False


def _precompact_content_exclusion_sql(content_expr: str) -> str:
    whitespace_chars = "char(9) || char(10) || char(11) || char(12) || char(13) || char(32)"
    normalized = f"LOWER(LTRIM(COALESCE(CAST({content_expr} AS TEXT), ''), {whitespace_chars}))"
    prefix = f"SUBSTR({normalized}, 1, 1024)"
    return (
        f"{normalized} NOT LIKE '[precompact checkpoint]%' "
        f"AND {normalized} NOT LIKE '# precompact checkpoint%' "
        f"AND {normalized} NOT LIKE 'session-restore%' "
        f"AND {normalized} NOT LIKE '# session-restore%' "
        f"AND {prefix} NOT LIKE '%content=\"[precompact checkpoint]%' "
        f"AND {prefix} NOT LIKE '%content=''[precompact checkpoint]%' "
        f'AND {prefix} NOT LIKE \'%"content": "[precompact checkpoint]%\' '
        f"AND {prefix} NOT LIKE '%''content'': ''[precompact checkpoint]%'"
    )


def _embeddings_by_id(rows: list[tuple]) -> Dict[str, np.ndarray]:
    return {chunk_id: np.frombuffer(blob, dtype=np.float32) for chunk_id, blob in rows if blob}


def _profiled_multiplier(base: float, profile: dict[str, Any] | None, feature: str) -> float:
    """Scale a multiplier's deviation from neutral by an agent profile weight."""
    weighted = 1.0 + (base - 1.0) * boost_weight(profile, feature)
    return min(max(weighted, 0.01), 100.0)


class SearchMixin:
    """Search and query methods, mixed into VectorStore."""

    def get_agent_profile(self, agent_id: str) -> dict[str, Any] | None:
        """Return a validated agent ranking profile, or None when absent/invalid."""
        return self._read_agent_profile(agent_id)[0]

    def _read_agent_profile(self, agent_id: str) -> tuple[dict[str, Any] | None, bool]:
        """Return the profile and whether the read failed. Invalid stored values are cacheable."""
        if not agent_id:
            return None, False
        for attempt in range(3):
            try:
                row = (
                    self._read_cursor()
                    .execute(
                        "SELECT profile_json, updated_at, notes FROM agent_profiles WHERE agent_id = ?",
                        (agent_id,),
                    )
                    .fetchone()
                )
                break
            except apsw.Error as exc:
                if _is_sqlite_busy_error(exc):
                    if attempt < 2:
                        _sleep(0.05 * (2**attempt))
                        continue
                    raise
                return None, not _optional_table_missing(self, exc, ("agent_profiles",))
        else:
            return None, False
        if row is None:
            return None, False
        try:
            profile = validate_agent_profile(json.loads(row[0]))
        except (json.JSONDecodeError, TypeError, ValueError):
            return None, False
        return {"agent_id": agent_id, "profile": profile, "updated_at": row[1], "notes": row[2]}, False

    def set_agent_profile(self, agent_id: str, profile: dict[str, Any], notes: str | None = None) -> dict[str, Any]:
        """Validate and persist an agent ranking profile."""
        if not agent_id or not agent_id.strip():
            raise ValueError("agent_id is required")
        normalized = validate_agent_profile(profile)
        updated_at = time.time()
        notes = mask_for_storage(notes) if notes else notes
        for attempt in range(3):
            try:
                self.conn.cursor().execute(
                    """
                    INSERT OR REPLACE INTO agent_profiles(agent_id, profile_json, updated_at, notes)
                    VALUES (?, ?, ?, ?)
                    """,
                    (agent_id, json.dumps(normalized, sort_keys=True), updated_at, notes),
                )
                break
            except apsw.Error as exc:
                if _is_sqlite_busy_error(exc) and attempt < 2:
                    _sleep(0.05 * (2**attempt))
                    continue
                raise
        clear_hybrid_search_cache(getattr(self, "db_path", None))
        return {"agent_id": agent_id, "profile": normalized, "updated_at": updated_at, "notes": notes}

    def _audit_recursion_exclusion_sql(self, chunk_id_expr: str, tags_expr: str, content_expr: str) -> str:
        return _audit_recursion_exclusion_sql(
            chunk_id_expr,
            tags_expr,
            content_expr=content_expr,
            use_chunk_tags=getattr(self, "_chunk_tags_available", True),
        )

    def _filtered_knn_population_bound(self) -> int:
        """Bound excluded rows without inspecting any content or tags.

        k cannot exceed sqlite-vec's 4096 limit. Counting at most that many
        entries in a covering index is a conservative bound for every exclusion
        count, even after writes. The real predicates still filter KNN results;
        an underfilled initial query still retries up to the hard k limit.
        """
        row = (
            self._read_cursor()
            .execute("SELECT COUNT(*) FROM (SELECT 1 FROM chunks LIMIT ?)", (_SQLITE_VEC_MAX_K,))
            .fetchone()
        )
        return int(row[0]) if row else 0

    def _audit_recursion_count(self) -> int:
        """Return a conservative population bound, not an exact exclusion count."""
        cached = getattr(self, "_audit_recursion_count_cache", None)
        state = self._reader_cache_state()
        if cached is not None and cached[0] == state:
            return cached[1]

        for attempt in range(3):
            try:
                audit_count = self._filtered_knn_population_bound()
                if state is not None:
                    self._audit_recursion_count_cache = (state, audit_count)
                return audit_count
            except apsw.Error as exc:
                if _is_sqlite_busy_error(exc) and attempt < 2:
                    _sleep(0.05 * (2**attempt))
                    continue
                _last_knn_count_failure.set(object())
                break
            except (TypeError, IndexError, ValueError):
                break
        if cached is not None and state is not None and cached[0][0] is state[0]:
            return cached[1]
        return 0

    def _checkpoint_exclusion_clause(self, table_alias: str | None = None) -> str | None:
        if not getattr(self, "_has_chunk_origin", True):
            return None
        column = f"{table_alias}.chunk_origin" if table_alias else "chunk_origin"
        content_column = f"{table_alias}.content" if table_alias else "content"
        return (
            f"(COALESCE({column}, 'unknown') != 'precompact_checkpoint' "
            f"AND {_precompact_content_exclusion_sql(content_column)})"
        )

    def _reader_cache_state(self) -> tuple[object, int] | None:
        """Return a connection-scoped token plus that connection's data version."""
        for attempt in range(3):
            try:
                # Resolve the cursor first: _get_read_conn() rotates the token when it creates a replacement connection.
                cursor = self._read_cursor()
                row = cursor.execute("PRAGMA data_version").fetchone()
                if not row:
                    return None
                local = getattr(self, "_local", None)
                if local is not None:
                    token = getattr(local, "reader_cache_token", None)
                    if token is None:
                        token = object()
                        local.reader_cache_token = token
                else:
                    connection = cursor.get_connection()
                    token = connection if connection is not None else cursor
                return token, int(row[0])
            except (apsw.Error, AttributeError, TypeError, IndexError, ValueError) as exc:
                if not isinstance(exc, apsw.Error) or not _is_sqlite_busy_error(exc) or attempt == 2:
                    return None
                _sleep(0.05 * (2**attempt))
        return None

    def _checkpoint_filtered_knn_k(
        self,
        n_results: int,
        include_checkpoints: bool,
        *,
        cap_filtered: bool = True,
    ) -> int:
        if include_checkpoints or not getattr(self, "_has_chunk_origin", True):
            return n_results

        cached = getattr(self, "_checkpoint_count_cache", None)
        state = self._reader_cache_state()
        if cached is not None and cached[0] == state:
            checkpoint_count = cached[1]
        else:
            checkpoint_count = 0
            for attempt in range(3):
                try:
                    checkpoint_count = self._filtered_knn_population_bound()
                    if state is not None:
                        self._checkpoint_count_cache = (state, checkpoint_count)
                    break
                except (apsw.Error, TypeError, IndexError) as exc:
                    if not isinstance(exc, apsw.Error) or not _is_sqlite_busy_error(exc) or attempt == 2:
                        if isinstance(exc, apsw.Error):
                            _last_knn_count_failure.set(object())
                        checkpoint_count = 0
                        break
                    _sleep(0.05 * (2**attempt))

        if checkpoint_count <= 0:
            return n_results
        expanded_k = n_results + checkpoint_count
        if not cap_filtered:
            return expanded_k
        return min(expanded_k, max(n_results, _FILTERED_KNN_MAX))

    def _audit_filtered_knn_k(self, n_results: int, include_audit: bool, *, cap_filtered: bool = True) -> int:
        if include_audit:
            return n_results
        audit_count = self._audit_recursion_count()
        if audit_count <= 0:
            return n_results
        expanded_k = n_results + audit_count
        if not cap_filtered:
            return expanded_k
        return min(expanded_k, max(n_results, _FILTERED_KNN_MAX))

    def _source_class_filtered_knn_k(
        self,
        n_results: int,
        include_hidden_source_classes: bool,
        *,
        cap_filtered: bool = True,
    ) -> int:
        if not getattr(self, "_has_source_class", False):
            return n_results
        visibility_key = "opt_in" if include_hidden_source_classes else "default"
        cache = getattr(self, "_source_class_count_cache", {})
        reader_state = self._reader_cache_state()
        cache_key = (visibility_key, reader_state[0]) if reader_state is not None else None
        cached = cache.get(cache_key)
        if cached is not None and reader_state is not None and cached[0] == reader_state[1]:
            hidden_count = int(cached[1])
        else:
            hidden_values = hidden_source_classes(include_hidden_source_classes=include_hidden_source_classes)
            placeholders = ",".join("?" for _ in hidden_values)
            hidden_count = 0
            for attempt in range(3):
                try:
                    row = (
                        self._read_cursor()
                        .execute(
                            f"SELECT COUNT(*) FROM chunks WHERE source_class IN ({placeholders})",
                            hidden_values,
                        )
                        .fetchone()
                    )
                    hidden_count = int(row[0]) if row else 0
                    cache = dict(cache)
                    if cache_key is not None and reader_state is not None:
                        cache[cache_key] = (reader_state[1], hidden_count)
                        setattr(self, "_source_class_count_cache", cache)
                    break
                except (apsw.Error, TypeError, IndexError, ValueError) as exc:
                    if not isinstance(exc, apsw.Error) or not _is_sqlite_busy_error(exc) or attempt == 2:
                        if isinstance(exc, apsw.Error):
                            _last_knn_count_failure.set(object())
                        hidden_count = 0
                        break
                    _sleep(0.05 * (2**attempt))
        if hidden_count <= 0:
            return n_results
        expanded_k = n_results + hidden_count
        if not cap_filtered:
            return expanded_k
        return min(expanded_k, max(n_results, _FILTERED_KNN_MAX))

    def _effective_knn_k(
        self,
        n_results: int,
        needs_overfetch: bool,
        include_checkpoints: bool,
        include_audit: bool,
        include_hidden_source_classes: bool = False,
        *,
        cap_filtered: bool = True,
    ) -> int:
        effective_k = n_results
        if needs_overfetch:
            effective_k = max(effective_k, min(n_results * 10, 1000))
        effective_k = self._checkpoint_filtered_knn_k(
            effective_k,
            include_checkpoints,
            cap_filtered=cap_filtered,
        )
        effective_k = self._audit_filtered_knn_k(effective_k, include_audit, cap_filtered=cap_filtered)
        effective_k = self._source_class_filtered_knn_k(
            effective_k,
            include_hidden_source_classes,
            cap_filtered=cap_filtered,
        )
        return min(effective_k, _SQLITE_VEC_MAX_K)

    def _load_chunk_embedding_rows(self, chunk_ids: List[str]) -> list[tuple]:
        """Use vec0's primary-key plan; IN currently scans every stored vector."""
        from . import vector_pages

        cursor = self._read_cursor()
        wanted = dict.fromkeys(chunk_ids)
        # vec0 walks about 470 pages to each vector. Skip that where the place is known.
        known = vector_pages.read(cursor, wanted)
        rows = []
        for chunk_id in wanted:
            if chunk_id in known:
                rows.append((chunk_id, known[chunk_id]))
                continue
            rows.extend(cursor.execute("SELECT chunk_id, embedding FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)))
        return rows

    def _load_chunk_embeddings(self, chunk_ids: List[str]) -> Dict[str, np.ndarray]:
        """Fetch float embeddings for the provided chunk IDs."""
        if not chunk_ids:
            return {}
        rows = self._load_chunk_embedding_rows(chunk_ids)
        return _embeddings_by_id(rows)

    def _mmr_rerank_scored_results(
        self,
        scored: List[tuple[float, str, str, Dict[str, Any], Any]],
        n_results: int,
        known_vectors: Optional[Dict[str, np.ndarray]] = None,
        near_copies: dict[str, set[str]] | None = None,
        copy_only: tuple[tuple[float, str, str, Dict[str, Any], Any], ...] = (),
    ) -> List[tuple[float, str, str, Dict[str, Any], Any]]:
        """Diversify the top candidate pool with MMR while preserving overall recall."""
        if len(scored) < 2:
            return scored
        if _MMR_LAMBDA >= 1.0 and near_copies is None:
            return scored

        candidate_limit = min(len(scored), _MMR_CANDIDATE_LIMIT)
        top_candidates = scored[:candidate_limit]
        tail_candidates = scored[candidate_limit:]

        # The exact distance stage has just read most of these. Each read walks a 4 MB block.
        raw_embeddings_by_id = dict(known_vectors or {})
        vector_pool = [*top_candidates, *copy_only] if copy_only else top_candidates
        missing = [candidate[1] for candidate in vector_pool if candidate[1] not in raw_embeddings_by_id]
        raw_embeddings_by_id.update(self._load_chunk_embeddings(missing))
        candidate_vectors: list[tuple[tuple[float, str, str, Dict[str, Any], Any], np.ndarray]] = []
        shape_counts: dict[tuple[int, ...], int] = {}
        shape_first_index: dict[tuple[int, ...], int] = {}
        for candidate_index, candidate in enumerate(vector_pool):
            embedding = raw_embeddings_by_id.get(candidate[1])
            if embedding is None:
                continue
            vector = np.asarray(embedding, dtype=np.float32)
            if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                continue
            shape = vector.shape
            candidate_vectors.append((candidate, vector))
            # Tail vectors must never change the shape chosen by MMR.
            shape_counts[shape] = shape_counts.get(shape, 0) + int(candidate_index < candidate_limit)
            shape_first_index.setdefault(shape, candidate_index)

        if not shape_counts:
            return scored

        expected_shape = max(shape_counts, key=lambda shape: (shape_counts[shape], -shape_first_index[shape]))
        embeddings_by_id = {
            candidate[1]: vector for candidate, vector in candidate_vectors if vector.shape == expected_shape
        }

        mmr_candidates = [candidate for candidate in vector_pool if candidate[1] in embeddings_by_id]
        if len(mmr_candidates) < 2:
            return scored

        pool_size = sum(row[1] in embeddings_by_id for row in top_candidates)
        relevance = np.array([row[0] for row in mmr_candidates[:pool_size]], dtype=np.float32)
        rel_max = float(relevance.max()) if relevance.size else 0.0
        normalized_relevance = relevance / rel_max if rel_max > 0.0 else np.ones_like(relevance)

        matrix = np.stack([embeddings_by_id[candidate[1]] for candidate in mmr_candidates]).astype(
            np.float64, copy=False
        )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        usable_rows = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0.0)
        if not np.all(usable_rows):
            mmr_candidates = [candidate for candidate, usable in zip(mmr_candidates, usable_rows) if usable]
            matrix = matrix[usable_rows]
            norms = norms[usable_rows]
            normalized_relevance = normalized_relevance[usable_rows[: len(relevance)]]

        if len(mmr_candidates) < 2:
            return scored

        normalized_matrix = matrix / np.maximum(norms, 1e-12)
        normalized_matrix = np.nan_to_num(normalized_matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        normalized_matrix = np.clip(normalized_matrix, -1.0, 1.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cosine = normalized_matrix @ normalized_matrix.T
        cosine = np.nan_to_num(cosine, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        cosine = np.clip(cosine, -1.0, 1.0)
        np.fill_diagonal(cosine, 0.0)
        # Reuse this matrix after cross-encoding. No second vector lookup.
        if near_copies is not None:
            for i, j in zip(*np.nonzero(cosine >= _RERANK_COPY_COSINE)):
                near_copies.setdefault(mmr_candidates[i][1], set()).add(mmr_candidates[j][1])
        if _MMR_LAMBDA >= 1.0:
            return scored

        if copy_only:
            mmr_candidates = mmr_candidates[: len(normalized_relevance)]
            if len(mmr_candidates) < 2:
                return scored
            cosine = cosine[: len(mmr_candidates), : len(mmr_candidates)]

        selected: list[int] = [int(np.argmax(normalized_relevance))]
        remaining = set(range(len(mmr_candidates))) - set(selected)
        target_count = min(len(mmr_candidates), max(n_results, 1))

        while remaining and len(selected) < target_count:
            remaining_indices = sorted(remaining)
            diversity_penalty = cosine[remaining_indices][:, selected].max(axis=1)
            mmr_scores = (_MMR_LAMBDA * normalized_relevance[remaining_indices]) - (
                (1.0 - _MMR_LAMBDA) * diversity_penalty
            )
            best_idx = remaining_indices[int(np.argmax(mmr_scores))]
            selected.append(best_idx)
            remaining.remove(best_idx)

        reranked_ids = {mmr_candidates[idx][1] for idx in selected}
        reranked = [mmr_candidates[idx] for idx in selected]
        reranked.extend(candidate for candidate in mmr_candidates if candidate[1] not in reranked_ids)

        mmr_candidate_ids = {candidate[1] for candidate in mmr_candidates}
        reranked_iter = iter(reranked)
        recombined = [
            next(reranked_iter) if candidate[1] in mmr_candidate_ids else candidate for candidate in top_candidates
        ]
        return recombined + tail_candidates

    def _queue_retrieval_strengthening(self, chunk_ids: List[str], now: Optional[float] = None) -> None:
        if getattr(self, "_readonly", False):
            return

        timestamp = time.time() if now is None else now
        with self._retrieval_strengthening_lock:
            for chunk_id in chunk_ids[:10]:
                pending = self._retrieval_strengthening_pending.setdefault(
                    chunk_id,
                    {
                        "retrieval_count_delta": 0,
                        "half_life_days_delta": 0.0,
                        "last_retrieved": timestamp,
                    },
                )
                pending["retrieval_count_delta"] += 1
                pending["half_life_days_delta"] += 3.0
                pending["last_retrieved"] = max(float(pending["last_retrieved"]), timestamp)
            self._retrieval_strengthening_query_count += 1
            should_flush = self._retrieval_strengthening_query_count >= self._retrieval_strengthening_flush_threshold

        if should_flush:
            self.flush_retrieval_strengthening_updates(now=timestamp)

    def _apply_retrieval_strengthening_updates(
        self,
        pending_updates: Dict[str, Dict[str, float]],
        now: Optional[float] = None,
    ) -> None:
        timestamp = time.time() if now is None else now
        cursor = self.conn.cursor()
        for chunk_id, payload in pending_updates.items():
            cursor.execute(
                """
                UPDATE chunks
                SET last_retrieved = ?,
                    retrieval_count = retrieval_count + ?,
                    half_life_days = MIN(COALESCE(half_life_days, 30.0) + ?, 365.0)
                WHERE id = ?
                """,
                (
                    timestamp,
                    int(payload["retrieval_count_delta"]),
                    float(payload["half_life_days_delta"]),
                    chunk_id,
                ),
            )

    def flush_retrieval_strengthening_updates(self, now: Optional[float] = None) -> None:
        if getattr(self, "_readonly", False):
            return

        with self._retrieval_strengthening_lock:
            if not self._retrieval_strengthening_pending:
                self._retrieval_strengthening_query_count = 0
                return
            pending_updates = self._retrieval_strengthening_pending
            self._retrieval_strengthening_pending = {}
            self._retrieval_strengthening_query_count = 0

        try:
            self._apply_retrieval_strengthening_updates(pending_updates, now=now)
        except apsw.BusyError:
            with self._retrieval_strengthening_lock:
                for chunk_id, payload in pending_updates.items():
                    current = self._retrieval_strengthening_pending.setdefault(
                        chunk_id,
                        {
                            "retrieval_count_delta": 0,
                            "half_life_days_delta": 0.0,
                            "last_retrieved": 0.0,
                        },
                    )
                    current["retrieval_count_delta"] += int(payload["retrieval_count_delta"])
                    current["half_life_days_delta"] += float(payload["half_life_days_delta"])
                    current["last_retrieved"] = max(float(current["last_retrieved"]), float(payload["last_retrieved"]))
            return

    def search(
        self,
        query_embedding: Optional[List[float]] = None,
        query_text: Optional[str] = None,
        n_results: int = 10,
        project_filter: Optional[str] = None,
        content_type_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        sender_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        tag_filter: Optional[str] = None,
        intent_filter: Optional[str] = None,
        importance_min: Optional[float] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        sentiment_filter: Optional[str] = None,
        entity_id: Optional[str] = None,
        include_archived: bool = False,
        include_checkpoints: bool = False,
        source_filter_like: Optional[str] = None,
        source_file_filter_like: Optional[str] = None,
        correction_category: Optional[str] = None,
        include_audit: bool = False,
        include_operational: bool = False,
        content_class_filter: Optional[str] = None,
        include_hidden_source_classes: bool = False,
        consumer_scope: ConsumerScope | None = None,
    ) -> Dict[str, List]:
        """Search chunks by embedding or text.

        Args:
            entity_id: If provided, only return chunks linked to this entity
                       via kg_entity_chunks. Used for per-person memory scoping.
            include_archived: If True, include superseded/aggregated/archived
                              chunks in results (history mode). Default: False.
        """

        cursor = self._read_cursor()
        project_filter = _effective_project_filter(project_filter, consumer_scope)
        source_filter = _effective_source_filter(source_filter, consumer_scope)
        include_checkpoints = _effective_include_checkpoints(include_checkpoints, consumer_scope)

        if query_embedding is not None:
            # Vector similarity search
            query_bytes = serialize_f32(query_embedding)

            where_clauses = []
            filter_params: list = []

            if entity_id:
                where_clauses.append("c.id IN (SELECT chunk_id FROM kg_entity_chunks WHERE entity_id = ?)")
                filter_params.append(entity_id)
            project_clause, project_params = _project_scope_where("c.project", project_filter, consumer_scope)
            if project_clause:
                where_clauses.append(project_clause)
                filter_params.extend(project_params)
            if content_type_filter:
                where_clauses.append("c.content_type = ?")
                filter_params.append(content_type_filter)
            if source_filter:
                where_clauses.append("c.source = ?")
                filter_params.append(source_filter)
            if sender_filter:
                where_clauses.append("c.sender = ?")
                filter_params.append(sender_filter)
            if language_filter:
                where_clauses.append("c.language = ?")
                filter_params.append(language_filter)
            if tag_filter:
                where_clauses.append(_TAG_CHECKED_SQL)
                filter_params.append(tag_filter)
            if intent_filter:
                where_clauses.append("c.intent = ?")
                filter_params.append(intent_filter)
            if importance_min is not None:
                where_clauses.append("c.importance >= ?")
                filter_params.append(importance_min)
            created_clauses, created_params = created_between("c.created_at", date_from, date_to)
            where_clauses.extend(created_clauses)
            filter_params.extend(created_params)
            if sentiment_filter:
                where_clauses.append("c.sentiment_label = ?")
                filter_params.append(sentiment_filter)
            if source_filter_like:
                where_clauses.append("c.source LIKE ?")
                filter_params.append(source_filter_like)
            if source_file_filter_like:
                where_clauses.append("c.source_file LIKE ? ESCAPE '\\'")
                filter_params.append(source_file_filter_like)
            if correction_category:
                where_clauses.append("c.id IN (SELECT chunk_id FROM chunk_tags WHERE tag LIKE ? ESCAPE '\\')")
                filter_params.append(f"correction:{escape_like(correction_category)}%")
            content_class_clause, content_class_params = _content_class_where(
                _content_class_expr(self, "c"),
                query_text=query_text,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
            )
            if content_class_clause:
                where_clauses.append(content_class_clause)
                filter_params.extend(content_class_params)
            source_class_clause = _source_class_where(
                self,
                alias="c",
                include_hidden_source_classes=include_hidden_source_classes,
            )
            if source_class_clause:
                where_clauses.append(source_class_clause)
            if not include_audit:
                where_clauses.append(self._audit_recursion_exclusion_sql("c.id", "c.tags", "c.content"))
            if not include_checkpoints:
                checkpoint_clause = self._checkpoint_exclusion_clause("c")
                if checkpoint_clause:
                    where_clauses.append(checkpoint_clause)
            temporal_clause = _temporal_current_clause(self, "c")
            if temporal_clause:
                where_clauses.append(temporal_clause)
            if not include_archived:
                where_clauses.extend(lifecycle_active_clauses("c"))

            where_sql = ""
            if where_clauses:
                where_sql = "AND " + " AND ".join(where_clauses)

            # sqlite-vec KNN: MATCH and k must bind before filter params.
            # Bump k to over-fetch when post-KNN filters may discard most results:
            # - entity_id: entity filter applied post-KNN, most candidates won't match
            # - non-default source: rare sources (youtube, whatsapp) are <0.01% of chunks
            needs_overfetch = (
                entity_id
                or (source_filter and source_filter != "claude_code")
                or source_filter_like
                or source_file_filter_like
                or correction_category
            )
            effective_k = self._effective_knn_k(
                n_results,
                bool(needs_overfetch),
                include_checkpoints,
                include_audit,
                include_hidden_source_classes,
            )
            params = [query_bytes, effective_k] + filter_params
            chunk_origin_expr = "c.chunk_origin" if getattr(self, "_has_chunk_origin", True) else "'unknown'"
            content_class_expr = _content_class_expr(self, "c")
            provenance_class_expr = _optional_chunk_expr(self, "provenance_class", "c")
            superseded_by_expr = _optional_chunk_expr(self, "superseded_by", "c")
            query = f"""
                SELECT c.id, c.content, c.metadata, c.source_file, c.project,
                       c.content_type, c.value_type, c.char_count,
                       v.distance,
                       c.summary, c.tags, c.importance, c.intent,
                       c.created_at, c.source, c.decay_score,
                       {chunk_origin_expr}, {content_class_expr} AS content_class,
                       {provenance_class_expr}, {superseded_by_expr}
                FROM chunk_vectors v
                JOIN chunks c ON v.chunk_id = c.id
                WHERE v.embedding MATCH ? AND k = ? {where_sql}
                ORDER BY v.distance
            """

            results = list(cursor.execute(query, params))
            if len(results) < n_results:
                retry_k = self._effective_knn_k(
                    n_results,
                    bool(needs_overfetch),
                    include_checkpoints,
                    include_audit,
                    include_hidden_source_classes,
                    cap_filtered=False,
                )
                if retry_k > effective_k:
                    results = list(cursor.execute(query, [query_bytes, retry_k] + filter_params))
            results = results[:n_results]

        elif query_text is not None:
            # Text search using LIKE
            where_clauses = ["content LIKE ? ESCAPE '\\'"]
            params = [f"%{escape_like(query_text)}%"]

            if entity_id:
                where_clauses.append("id IN (SELECT chunk_id FROM kg_entity_chunks WHERE entity_id = ?)")
                params.append(entity_id)
            project_clause, project_params = _project_scope_where("project", project_filter, consumer_scope)
            if project_clause:
                where_clauses.append(project_clause)
                params.extend(project_params)
            if content_type_filter:
                where_clauses.append("content_type = ?")
                params.append(content_type_filter)
            if source_filter:
                where_clauses.append("source = ?")
                params.append(source_filter)
            if sender_filter:
                where_clauses.append("sender = ?")
                params.append(sender_filter)
            if language_filter:
                where_clauses.append("language = ?")
                params.append(language_filter)
            if tag_filter:
                where_clauses.append("id IN (SELECT chunk_id FROM chunk_tags WHERE tag = ?)")
                params.append(tag_filter)
            if intent_filter:
                where_clauses.append("intent = ?")
                params.append(intent_filter)
            if importance_min is not None:
                where_clauses.append("importance >= ?")
                params.append(importance_min)
            created_clauses, created_params = created_between("created_at", date_from, date_to)
            where_clauses.extend(created_clauses)
            params.extend(created_params)
            if source_filter_like:
                where_clauses.append("source LIKE ?")
                params.append(source_filter_like)
            if source_file_filter_like:
                where_clauses.append("source_file LIKE ? ESCAPE '\\'")
                params.append(source_file_filter_like)
            if correction_category:
                where_clauses.append("id IN (SELECT chunk_id FROM chunk_tags WHERE tag LIKE ? ESCAPE '\\')")
                params.append(f"correction:{escape_like(correction_category)}%")
            content_class_clause, content_class_params = _content_class_where(
                _content_class_expr(self),
                query_text=query_text,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
            )
            if content_class_clause:
                where_clauses.append(content_class_clause)
                params.extend(content_class_params)
            source_class_clause = _source_class_where(
                self,
                include_hidden_source_classes=include_hidden_source_classes,
            )
            if source_class_clause:
                where_clauses.append(source_class_clause)
            if not include_audit:
                where_clauses.append(self._audit_recursion_exclusion_sql("id", "tags", "content"))
            if not include_checkpoints:
                checkpoint_clause = self._checkpoint_exclusion_clause()
                if checkpoint_clause:
                    where_clauses.append(checkpoint_clause)
            temporal_clause = _temporal_current_clause(self)
            if temporal_clause:
                where_clauses.append(temporal_clause)
            if not include_archived:
                where_clauses.extend(lifecycle_active_clauses())

            params.append(n_results)

            chunk_origin_expr = "chunk_origin" if getattr(self, "_has_chunk_origin", True) else "'unknown'"
            content_class_expr = _content_class_expr(self)
            provenance_class_expr = _optional_chunk_expr(self, "provenance_class")
            superseded_by_expr = _optional_chunk_expr(self, "superseded_by")
            query = f"""
                SELECT id, content, metadata, source_file, project,
                       content_type, value_type, char_count,
                       NULL as distance,
                       summary, tags, importance, intent,
                       created_at, source, decay_score,
                       {chunk_origin_expr}, {content_class_expr} AS content_class,
                       {provenance_class_expr}, {superseded_by_expr}
                FROM chunks
                WHERE {" AND ".join(where_clauses)}
                ORDER BY char_count DESC
                LIMIT ?
            """

            results = list(cursor.execute(query, params))
        else:
            raise ValueError("Either query_embedding or query_text must be provided")

        # Format results
        ids = []
        documents = []
        metadatas = []
        distances = []

        for row in results:
            ids.append(row[0])  # chunk id
            documents.append(row[1])  # content
            try:
                metadata = json.loads(row[2])  # metadata
            except (json.JSONDecodeError, TypeError):
                metadata = {}
            metadata.update(
                {
                    "source_file": row[3],
                    "project": row[4],
                    "content_type": row[5],
                    "value_type": row[6],
                    "char_count": row[7],
                }
            )
            # Enrichment fields (may be None if not yet enriched)
            if row[9]:
                metadata["summary"] = row[9]
            if row[10]:
                try:
                    metadata["tags"] = json.loads(row[10])
                except (json.JSONDecodeError, TypeError):
                    pass
            if row[11] is not None:
                metadata["importance"] = row[11]
            if row[12]:
                metadata["intent"] = row[12]
            # Temporal and source metadata
            if row[13]:
                metadata["created_at"] = row[13]
            if row[14]:
                metadata["source"] = row[14]
            if row[15] is not None:
                metadata["decay_score"] = row[15]
            if len(row) > 16 and row[16]:
                metadata["chunk_origin"] = row[16]
            if len(row) > 17:
                metadata["content_class"] = normalize_content_class(row[17])
            if len(row) > 18 and row[18]:
                metadata["provenance_class"] = row[18]
            if len(row) > 19 and row[19]:
                metadata["superseded_by"] = row[19]
            metadatas.append(metadata)
            distances.append(row[8])  # distance (None for text search)

        return {
            "ids": [ids],
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [distances],
        }

    def enrich_results_with_session_context(self, results: Dict[str, List]) -> Dict[str, List]:
        """Add session enrichment metadata to search results.

        For each result, if its session has been enriched, add session_summary,
        session_outcome, and session_quality_score to the metadata.
        """
        if not results.get("metadatas") or not results["metadatas"][0]:
            return results

        cursor = self._read_cursor()
        # Cache session lookups to avoid repeated queries
        session_cache: Dict[str, Any] = {}

        for meta in results["metadatas"][0]:
            source_file = meta.get("source_file", "")
            if not source_file:
                continue

            # Extract session ID from source_file
            session_id = os.path.splitext(os.path.basename(source_file))[0]
            if not session_id:
                continue

            if session_id not in session_cache:
                rows = list(
                    cursor.execute(
                        """SELECT session_summary, primary_intent, outcome,
                              session_quality_score
                       FROM session_enrichments WHERE session_id = ?""",
                        (session_id,),
                    )
                )
                if rows:
                    session_cache[session_id] = {
                        "session_summary": rows[0][0],
                        "session_intent": rows[0][1],
                        "session_outcome": rows[0][2],
                        "session_quality": rows[0][3],
                    }
                else:
                    session_cache[session_id] = None

            enrichment = session_cache[session_id]
            if enrichment:
                for k, v in enrichment.items():
                    if v is not None:
                        meta[k] = v

        return results

    def has_chunks(self) -> bool:
        """Whether there is any chunk. count() reads a whole index to answer that."""
        return bool(self._read_cursor().execute("SELECT EXISTS(SELECT 1 FROM chunks)").fetchone()[0])

    def count(self) -> int:
        """Get total number of chunks."""
        cursor = self._read_cursor()
        result = list(cursor.execute("SELECT COUNT(*) FROM chunks"))
        return result[0][0] if result else 0

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        count = self.count()

        if count == 0:
            return {"total_chunks": 0, "projects": [], "content_types": []}

        cursor = self._read_cursor()

        # Get unique projects and content types
        results = list(
            cursor.execute("""
            SELECT DISTINCT project, content_type
            FROM chunks
            WHERE project IS NOT NULL AND content_type IS NOT NULL
            LIMIT 100
        """)
        )

        projects = set()
        content_types = set()

        for project, content_type in results:
            projects.add(project)
            content_types.add(content_type)

        return {
            "total_chunks": count,
            "projects": list(projects),
            "content_types": list(content_types),
        }

    def get_all_chunks(self, limit: int = 10000) -> List[Dict[str, Any]]:
        """Get all chunks for BM25 fitting (limited for performance)."""
        cursor = self._read_cursor()
        results = list(
            cursor.execute(
                """
            SELECT id, content, metadata, source_file, project, content_type
            FROM chunks
            LIMIT ?
        """,
                (limit,),
            )
        )

        return [
            {
                "id": row[0],
                "content": row[1],
                "metadata": json.loads(row[2]) if row[2] else {},
                "source_file": row[3],
                "project": row[4],
                "content_type": row[5],
            }
            for row in results
        ]

    def _binary_search(
        self,
        query_embedding: List[float],
        n_results: int,
        query_text: Optional[str] = None,
        project_filter: Optional[str] = None,
        content_type_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        sender_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        tag_filter: Optional[str] = None,
        intent_filter: Optional[str] = None,
        importance_min: Optional[float] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        sentiment_filter: Optional[str] = None,
        entity_id: Optional[str] = None,
        include_archived: bool = False,
        include_checkpoints: bool = False,
        source_filter_like: Optional[str] = None,
        source_file_filter_like: Optional[str] = None,
        correction_category: Optional[str] = None,
        include_audit: bool = False,
        include_operational: bool = False,
        content_class_filter: Optional[str] = None,
        brainbar_helper_fast_profile: bool = False,
        include_hidden_source_classes: bool = False,
        consumer_scope: ConsumerScope | None = None,
        flat_scan: bool = False,
        page_size: int | None = None,
    ) -> Dict[str, List]:
        """Run KNN search against binary-quantized vectors."""
        cursor = self._read_cursor()
        query_bytes = serialize_f32(query_embedding)
        project_filter = _effective_project_filter(project_filter, consumer_scope)
        source_filter = _effective_source_filter(source_filter, consumer_scope)
        include_checkpoints = _effective_include_checkpoints(include_checkpoints, consumer_scope)

        where_clauses = []
        filter_params: list = []

        if entity_id:
            where_clauses.append("c.id IN (SELECT chunk_id FROM kg_entity_chunks WHERE entity_id = ?)")
            filter_params.append(entity_id)
        project_clause, project_params = _project_scope_where("c.project", project_filter, consumer_scope)
        if project_clause:
            where_clauses.append(project_clause)
            filter_params.extend(project_params)
        if content_type_filter:
            where_clauses.append("c.content_type = ?")
            filter_params.append(content_type_filter)
        if source_filter:
            where_clauses.append("c.source = ?")
            filter_params.append(source_filter)
        if sender_filter:
            where_clauses.append("c.sender = ?")
            filter_params.append(sender_filter)
        if language_filter:
            where_clauses.append("c.language = ?")
            filter_params.append(language_filter)
        if tag_filter:
            where_clauses.append(_TAG_CHECKED_SQL)
            filter_params.append(tag_filter)
        if intent_filter:
            where_clauses.append("c.intent = ?")
            filter_params.append(intent_filter)
        if importance_min is not None:
            where_clauses.append("c.importance >= ?")
            filter_params.append(importance_min)
        created_clauses, created_params = created_between("c.created_at", date_from, date_to)
        where_clauses.extend(created_clauses)
        filter_params.extend(created_params)
        if sentiment_filter:
            where_clauses.append("c.sentiment_label = ?")
            filter_params.append(sentiment_filter)
        if source_filter_like:
            where_clauses.append("c.source LIKE ?")
            filter_params.append(source_filter_like)
        if source_file_filter_like:
            where_clauses.append("c.source_file LIKE ? ESCAPE '\\'")
            filter_params.append(source_file_filter_like)
        if correction_category:
            where_clauses.append("c.id IN (SELECT chunk_id FROM chunk_tags WHERE tag LIKE ? ESCAPE '\\')")
            filter_params.append(f"correction:{escape_like(correction_category)}%")
        content_class_clause, content_class_params = _content_class_where(
            _content_class_expr(self, "c"),
            query_text=query_text,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
        )
        if content_class_clause:
            where_clauses.append(content_class_clause)
            filter_params.extend(content_class_params)
        source_class_clause = _source_class_where(
            self,
            alias="c",
            include_hidden_source_classes=include_hidden_source_classes,
        )
        if source_class_clause:
            where_clauses.append(source_class_clause)
        if not include_audit:
            where_clauses.append(self._audit_recursion_exclusion_sql("c.id", "c.tags", "c.content"))
        if not include_checkpoints:
            checkpoint_clause = self._checkpoint_exclusion_clause("c")
            if checkpoint_clause:
                where_clauses.append(checkpoint_clause)
        temporal_clause = _temporal_current_clause(self, "c")
        if temporal_clause:
            where_clauses.append(temporal_clause)
        if not include_archived:
            where_clauses.extend(lifecycle_active_clauses("c"))

        where_sql = ""
        if where_clauses:
            where_sql = "AND " + " AND ".join(where_clauses)

        needs_overfetch = (
            entity_id
            or (source_filter and source_filter != "claude_code")
            or source_filter_like
            or source_file_filter_like
            or correction_category
        )
        if brainbar_helper_fast_profile:
            effective_k = min(max(n_results, _BRAINBAR_HELPER_FAST_K), _SQLITE_VEC_MAX_K)
        else:
            effective_k = self._effective_knn_k(
                n_results,
                bool(needs_overfetch),
                include_checkpoints,
                include_audit,
                include_hidden_source_classes,
            )
        chunk_origin_expr = "c.chunk_origin" if getattr(self, "_has_chunk_origin", True) else "'unknown'"
        content_class_expr = _content_class_expr(self, "c")
        provenance_class_expr = _optional_chunk_expr(self, "provenance_class", "c")
        superseded_by_expr = _optional_chunk_expr(self, "superseded_by", "c")
        projection = f"""
                SELECT c.id, c.content, c.metadata, c.source_file, c.project,
                       c.content_type, c.value_type, c.char_count,
                       v.distance,
                       c.summary, c.tags, c.importance, c.intent,
                       c.created_at, c.source, c.decay_score,
                       {chunk_origin_expr}, {content_class_expr} AS content_class,
                       {provenance_class_expr}, {superseded_by_expr}
        """
        native = f"""
                {projection}
                FROM chunk_vectors_binary v
                JOIN chunks c ON v.chunk_id = c.id
                WHERE v.embedding MATCH vec_quantize_binary(?) AND k = ? {where_sql}
                ORDER BY v.distance
                """

        used_match = False

        def lookup(nearest=None, everything=False, *, remaining=None):
            nonlocal used_match
            used_match = nearest is None

            def fetch(k):
                if nearest is None:
                    return list(cursor.execute(native, [query_bytes, k, *filter_params]))
                # nearest() lists the candidates in vec0's own order: by distance, and
                # on a tie by place in the store. CROSS JOIN makes SQLite walk them in
                # that order, so it reads no note after the last one that is kept.
                flat = f"""
                    {projection}
                    FROM (
                        SELECT m.id AS chunk_id, CAST(j.value ->> 1 AS REAL) AS distance
                        FROM json_each(?) j CROSS JOIN main.chunk_vectors_binary_rowids m
                        ON m.rowid = (j.value ->> 0)
                    ) v
                    CROSS JOIN chunks c ON v.chunk_id = c.id
                    WHERE 1 {where_sql}
                    LIMIT ?
                """
                if remaining is not None and tag_filter:
                    # Reject an untagged candidate by its mapped id before reading the note.
                    flat = flat.replace(_TAG_CHECKED_SQL, _TAG_CHECKED_SQL.replace("c.id", "v.chunk_id"))
                limit = remaining if remaining is not None else n_results
                return list(cursor.execute(flat, [nearest(k), *filter_params, limit]))

            rows = fetch(effective_k)
            if everything or remaining is not None:
                return rows, False  # Selected rows and the final suffix each get a single SQL pass.
            source_class_filter_active = bool(getattr(self, "_has_source_class", False))
            if len(rows) < n_results and (not brainbar_helper_fast_profile or source_class_filter_active):
                retry_k = self._effective_knn_k(
                    n_results,
                    bool(needs_overfetch),
                    include_checkpoints,
                    include_audit,
                    include_hidden_source_classes,
                    cap_filtered=False,
                )
                if retry_k > effective_k:
                    return fetch(retry_k), True
            return rows, False

        if brainbar_helper_fast_profile or flat_scan:
            from . import flat_binary

            results, retried, scanned = flat_binary.search(
                cursor,
                query_bytes,
                lookup,
                tag=tag_filter,
                created=(date_from, date_to),
                n_results=n_results,
                page_size=page_size,
            )
            # MATCH looks at the nearest notes of every tag and day, so it can miss some that the scan finds.
            degraded = not scanned and bool(tag_filter or date_from or date_to)
        else:
            results, retried = lookup()
            degraded = False
        search_profile.observation("retry", int(retried))
        results = results[:n_results]

        ids = []
        documents = []
        metadatas = []
        distances = []

        for row in results:
            ids.append(row[0])
            documents.append(row[1])
            try:
                metadata = json.loads(row[2])
            except (json.JSONDecodeError, TypeError):
                metadata = {}
            metadata.update(
                {
                    "source_file": row[3],
                    "project": row[4],
                    "content_type": row[5],
                    "value_type": row[6],
                    "char_count": row[7],
                }
            )
            if row[9]:
                metadata["summary"] = row[9]
            if row[10]:
                try:
                    metadata["tags"] = json.loads(row[10])
                except (json.JSONDecodeError, TypeError):
                    pass
            if row[11] is not None:
                metadata["importance"] = row[11]
            if row[12]:
                metadata["intent"] = row[12]
            if row[13]:
                metadata["created_at"] = row[13]
            if row[14]:
                metadata["source"] = row[14]
            if row[15] is not None:
                metadata["decay_score"] = row[15]
            if row[16]:
                metadata["chunk_origin"] = row[16]
            if len(row) > 17:
                metadata["content_class"] = normalize_content_class(row[17])
            if len(row) > 18 and row[18]:
                metadata["provenance_class"] = row[18]
            if len(row) > 19 and row[19]:
                metadata["superseded_by"] = row[19]
            metadatas.append(metadata)
            distances.append(row[8])

        found = {
            "ids": [ids],
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [distances],
        }
        if degraded:
            found["degraded"] = True
            if used_match:
                found["native_fallback"] = True
            elif not (tag_filter and (date_from or date_to)):
                found["single_filter_prefix"] = True
        return found

    def _rerank_binary_results_with_float(
        self, query_embedding: List[float], semantic_results: Dict[str, List]
    ) -> Dict[str, List]:
        """Restore precision by reranking binary candidates with exact float distance."""
        ids = semantic_results.get("ids", [[]])[0]
        if not ids:
            return semantic_results

        rows = self._load_chunk_embedding_rows(ids)
        if not rows:
            return semantic_results

        vectors = _embeddings_by_id(rows)
        exact_distances = {}
        query = np.array(query_embedding, dtype=np.float64)
        for chunk_id, vector in vectors.items():
            size = min(len(query), len(vector))
            # float_power and sum() round like the plain loop they replace. x * x and np.sum do not.
            exact_distances[chunk_id] = sum(np.float_power(query[:size] - vector[:size], 2.0).tolist())

        order = sorted(
            range(len(ids)),
            key=lambda idx: (
                exact_distances.get(
                    ids[idx],
                    semantic_results["distances"][0][idx]
                    if semantic_results["distances"][0][idx] is not None
                    else float("inf"),
                ),
                idx,
            ),
        )

        return {
            "ids": [[semantic_results["ids"][0][idx] for idx in order]],
            "documents": [[semantic_results["documents"][0][idx] for idx in order]],
            "metadatas": [[semantic_results["metadatas"][0][idx] for idx in order]],
            "distances": [
                [
                    exact_distances.get(
                        semantic_results["ids"][0][idx],
                        semantic_results["distances"][0][idx],
                    )
                    for idx in order
                ]
            ],
            "vectors": vectors,
        }

    def hybrid_search(
        self,
        query_embedding: Optional[List[float]],
        query_text: str,
        fts_query_override: Optional[str] = None,
        n_results: int = 10,
        project_filter: Optional[str] = None,
        content_type_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        sender_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        tag_filter: Optional[str] = None,
        intent_filter: Optional[str] = None,
        importance_min: Optional[float] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        sentiment_filter: Optional[str] = None,
        entity_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        k: int = 60,
        include_archived: bool = False,
        include_checkpoints: bool = False,
        kg_boost: bool = False,
        source_filter_like: Optional[str] = None,
        source_file_filter_like: Optional[str] = None,
        correction_category: Optional[str] = None,
        filter_meta_noise: bool = True,
        include_audit: bool = False,
        include_operational: bool = False,
        content_class_filter: Optional[str] = None,
        include_hidden_source_classes: bool = False,
        profile_query_id: str | None = None,
        profile_scope: str = "search.repo",
        brainbar_helper_fast_profile: bool = False,
        consumer_scope: ConsumerScope | None = None,
        *,
        recency_rerank: bool = False,
        importance_rerank: bool = False,
        warm_rrf: bool = False,
        flat_scan: bool = False,
        scorer=None,
    ) -> Dict[str, List]:
        """Hybrid search combining semantic (vector) + keyword (FTS5) via Reciprocal Rank Fusion.

        Args:
            entity_id: If provided, only return chunks linked to this entity
                       via kg_entity_chunks. Used for per-person memory scoping.
            flat_scan: Take the semantic candidates from the helper's in-memory copy
                       with the primary word clock, without other fast options. They are
                       the same, but with a tag or a date the copy may also find notes
                       further away. Only the helper may ask, on the one thread it searches on.

        Result cache: identical (store + query_text + filters) calls within 60s
        return cached results, avoiding repeated brute-force 303K-vector scans.
        Cache is module-level LRU (128 entries) with defensive copy-on-read.
        """

        recency_decay = recency_rerank or _env_flag_enabled("BRAINLAYER_SCORE_RECENCY_DECAY")
        importance_rerank = importance_rerank or _env_flag_enabled("BRAINLAYER_SCORE_IMPORTANCE_BOOST")
        rrf_vector_alpha = _rrf_vector_alpha() if warm_rrf else RRF_VECTOR_ALPHA
        project_filter = _effective_project_filter(project_filter, consumer_scope)
        source_filter = _effective_source_filter(source_filter, consumer_scope)
        include_checkpoints = _effective_include_checkpoints(include_checkpoints, consumer_scope)
        if consumer_scope is not None and consumer_scope.deny_all:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        if not query_text or not query_text.strip() or _has_recency_intent(query_text):
            scorer = None
        # ── Cache lookup ─────────────────────────────────────────────────────
        store_key = os.fspath(getattr(self, "db_path", "<unknown-db>"))
        base_cache_key = _hybrid_cache_key(
            store_key,
            query_text,
            query_embedding,
            n_results,
            project_filter,
            content_type_filter,
            source_filter,
            sender_filter,
            language_filter,
            tag_filter,
            intent_filter,
            importance_min,
            date_from,
            date_to,
            sentiment_filter,
            entity_id,
            agent_id,
            k,
            include_archived,
            include_checkpoints,
            include_audit,
            include_operational,
            content_class_filter,
            recency_rerank,
            recency_decay,
            importance_rerank,
            warm_rrf,
            rrf_vector_alpha,
        ) + (
            fts_query_override,
            kg_boost,
            source_filter_like,
            source_file_filter_like,
            correction_category,
            filter_meta_noise,
            brainbar_helper_fast_profile,
            consumer_scope.cache_key() if consumer_scope is not None else None,
            include_hidden_source_classes,
            flat_scan,
            scorer is not None,
        )
        now = time.monotonic()
        reader_state_before_search = self._reader_cache_state()
        reader_cache_token = reader_state_before_search[0] if reader_state_before_search is not None else None
        cache_key = base_cache_key + (reader_cache_token,)
        if cache_key in _hybrid_cache:
            cached_result, cached_at, cached_reader_state = _hybrid_cache[cache_key]
            if (
                now - cached_at < _HYBRID_CACHE_TTL
                and reader_state_before_search is not None
                and cached_reader_state == reader_state_before_search
            ):
                _hybrid_cache.move_to_end(cache_key)  # LRU touch
                cached_clone = _clone_hybrid_result(cached_result)
                self._queue_retrieval_strengthening(cached_clone["ids"][0])
                search_profile.cache_hit()
                return cached_clone
            else:
                del _hybrid_cache[cache_key]

        # 1. Semantic search leg — prefer binary vectors, fall back to float vectors
        # when the binary index is unavailable (for example readonly live DBs).
        # A None embedding is an intentional FTS-only fallback: query embedding
        # must never block lexical reads.
        candidate_fetch_count = max(n_results * 3, _MMR_CANDIDATE_LIMIT)
        count_failure_before = _last_knn_count_failure.get()
        semantic_degraded = False
        native_fallback = False
        single_filter_prefix = False
        if query_embedding is None:
            semantic = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            search_profile.emit(
                profile_scope,
                "semantic_skip",
                profile_query_id,
                0.0,
                reason="missing_query_embedding",
            )
        elif getattr(self, "_binary_index_available", False):
            binary_started = search_profile.now()
            semantic = self._binary_search(
                query_embedding=query_embedding,
                n_results=candidate_fetch_count,
                project_filter=project_filter,
                content_type_filter=content_type_filter,
                source_filter=source_filter,
                sender_filter=sender_filter,
                language_filter=language_filter,
                tag_filter=tag_filter,
                intent_filter=intent_filter,
                importance_min=importance_min,
                date_from=date_from,
                date_to=date_to,
                sentiment_filter=sentiment_filter,
                entity_id=entity_id,
                query_text=query_text,
                include_archived=include_archived,
                include_checkpoints=include_checkpoints,
                source_filter_like=source_filter_like,
                source_file_filter_like=source_file_filter_like,
                correction_category=correction_category,
                include_audit=include_audit,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
                brainbar_helper_fast_profile=brainbar_helper_fast_profile,
                include_hidden_source_classes=include_hidden_source_classes,
                consumer_scope=consumer_scope,
                flat_scan=flat_scan,
                page_size=n_results,
            )
            search_profile.emit(
                profile_scope,
                "binary_knn",
                profile_query_id,
                search_profile.dur_ms(binary_started),
                binary_index_available=True,
                candidate_count=len(semantic.get("ids", [[]])[0]),
                brainbar_helper_fast_profile=brainbar_helper_fast_profile,
            )
            semantic_degraded = semantic.get("degraded", False)
            native_fallback = semantic.get("native_fallback", False)
            # A short global prefix for a single filter used to contribute its closest
            # notes. Keep that ranking even though the answer must no longer be cached.
            single_filter_prefix = semantic.get("single_filter_prefix", False)
            rerank_started = search_profile.now()
            semantic = self._rerank_binary_results_with_float(query_embedding, semantic)
            search_profile.emit(
                profile_scope,
                "float_rerank",
                profile_query_id,
                search_profile.dur_ms(rerank_started),
                candidate_count=len(semantic.get("ids", [[]])[0]),
            )
        else:
            float_started = search_profile.now()
            semantic = self.search(
                query_embedding=query_embedding,
                n_results=candidate_fetch_count,
                project_filter=project_filter,
                content_type_filter=content_type_filter,
                source_filter=source_filter,
                sender_filter=sender_filter,
                language_filter=language_filter,
                tag_filter=tag_filter,
                intent_filter=intent_filter,
                importance_min=importance_min,
                date_from=date_from,
                date_to=date_to,
                sentiment_filter=sentiment_filter,
                entity_id=entity_id,
                include_archived=include_archived,
                include_checkpoints=include_checkpoints,
                source_filter_like=source_filter_like,
                source_file_filter_like=source_file_filter_like,
                correction_category=correction_category,
                include_audit=include_audit,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
                include_hidden_source_classes=include_hidden_source_classes,
                consumer_scope=consumer_scope,
            )
            search_profile.emit(
                profile_scope,
                "float_search",
                profile_query_id,
                search_profile.dur_ms(float_started),
                binary_index_available=False,
                candidate_count=len(semantic.get("ids", [[]])[0]),
            )

        # A failed count can shrink the candidate pool just like an incomplete semantic scan.
        count_failed = _last_knn_count_failure.get() is not count_failure_before

        # Build semantic rank map: chunk_content -> rank
        semantic_ranks = {}
        for i, (doc, meta) in enumerate(zip(semantic["documents"][0], semantic["metadatas"][0])):
            key = meta.get("source_file", "") + "|" + doc[:100]
            semantic_ranks[key] = i

        # 2. FTS5 keyword search
        cursor = self._read_cursor()
        # FTS5 MATCH requires escaped query text. Special chars like
        # '.', '*', '"', '(', ')' cause syntax errors if passed raw.
        # Wrap each term in double quotes to treat as literal strings.
        fts_query = fts_query_override or _escape_fts5_query(query_text)
        fts_results = []
        opening_id = None
        trigram_fts_results = []
        primary_incomplete = False
        fts_incomplete = False
        tag_is_common = False
        fts_timeout_ms = _BRAINBAR_HELPER_FTS_BUDGET_MS if brainbar_helper_fast_profile or flat_scan else None
        fts_started = search_profile.now()
        if fts_query:
            fts_extra = []
            fts_filter_params: list = []
            entity_join = ""
            if entity_id:
                entity_join = "JOIN kg_entity_chunks ec ON c.id = ec.chunk_id"
                fts_extra.append("AND ec.entity_id = ?")
                fts_filter_params.append(entity_id)
            project_clause, project_params = _project_scope_where("c.project", project_filter, consumer_scope)
            if project_clause:
                fts_extra.append(f"AND {project_clause}")
                fts_filter_params.extend(project_params)
            if source_filter:
                fts_extra.append("AND c.source = ?")
                fts_filter_params.append(source_filter)
            if sender_filter:
                fts_extra.append("AND c.sender = ?")
                fts_filter_params.append(sender_filter)
            if language_filter:
                fts_extra.append("AND c.language = ?")
                fts_filter_params.append(language_filter)
            if tag_filter:
                fts_extra.append(f"AND {_TAG_LISTED_SQL}")
                fts_filter_params.append(tag_filter)
            if intent_filter:
                fts_extra.append("AND c.intent = ?")
                fts_filter_params.append(intent_filter)
            if importance_min is not None:
                fts_extra.append("AND c.importance >= ?")
                fts_filter_params.append(importance_min)
            created_clauses, created_params = created_between("c.created_at", date_from, date_to)
            fts_extra.extend(f"AND {clause}" for clause in created_clauses)
            fts_filter_params.extend(created_params)
            if sentiment_filter:
                fts_extra.append("AND c.sentiment_label = ?")
                fts_filter_params.append(sentiment_filter)
            if source_filter_like:
                fts_extra.append("AND c.source LIKE ?")
                fts_filter_params.append(source_filter_like)
            if source_file_filter_like:
                fts_extra.append("AND c.source_file LIKE ? ESCAPE '\\'")
                fts_filter_params.append(source_file_filter_like)
            if correction_category:
                fts_extra.append("AND c.id IN (SELECT chunk_id FROM chunk_tags WHERE tag LIKE ? ESCAPE '\\')")
                fts_filter_params.append(f"correction:{escape_like(correction_category)}%")
            content_class_clause, content_class_params = _content_class_where(
                _content_class_expr(self, "c"),
                query_text=query_text,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
            )
            if content_class_clause:
                fts_extra.append(f"AND {content_class_clause}")
                fts_filter_params.extend(content_class_params)
            source_class_clause = _source_class_where(
                self,
                alias="c",
                include_hidden_source_classes=include_hidden_source_classes,
            )
            if source_class_clause:
                fts_extra.append(f"AND {source_class_clause}")
            if not include_audit:
                fts_extra.append(f"AND {self._audit_recursion_exclusion_sql('c.id', 'c.tags', 'c.content')}")
            if not include_checkpoints:
                checkpoint_clause = self._checkpoint_exclusion_clause("c")
                if checkpoint_clause:
                    fts_extra.append(f"AND {checkpoint_clause}")
            temporal_clause = _temporal_current_clause(self, "c")
            if temporal_clause:
                fts_extra.append(f"AND {temporal_clause}")
            if filter_meta_noise:
                for pattern in META_NOISE_PATTERNS_CASEFOLDED:
                    fts_extra.append("AND LOWER(c.content) NOT LIKE ? ESCAPE '\\'")
                    fts_filter_params.append(f"%{escape_like(pattern)}%")
            if not include_archived:
                for clause in lifecycle_active_clauses("c"):
                    fts_extra.append(f"AND {clause}")

            # Wrong-type hits must not consume the candidate budget on any lexical route.
            if content_type_filter:
                untyped_filters = " ".join(fts_extra)
                overflow_params = [fts_query, *fts_filter_params, n_results]
                # Unary + keeps SQLite from rerunning MATCH for each row of the type index.
                fts_extra.append("AND +c.content_type = ?")
                fts_filter_params.append(content_type_filter)

            chunk_origin_expr = "c.chunk_origin" if getattr(self, "_has_chunk_origin", True) else "'unknown'"
            content_class_expr = _content_class_expr(self, "c")
            provenance_class_expr = _optional_chunk_expr(self, "provenance_class", "c")
            superseded_by_expr = _optional_chunk_expr(self, "superseded_by", "c")
            note_columns = f"""
                           c.content, c.metadata, c.source_file, c.project,
                           c.content_type, c.value_type, c.char_count,
                           c.summary, c.tags, c.importance, c.intent,
                           c.created_at, c.source, c.sender, c.language, c.decay_score,
                           {chunk_origin_expr}, {content_class_expr} AS content_class,
                           {provenance_class_expr}, {superseded_by_expr}"""

            def _fts_deadline(timeout_ms: float | None) -> float | None:
                return time.monotonic() + timeout_ms / 1000.0 if timeout_ms is not None else None

            def _reader_connection():
                for accessor_name in ("get_connection", "getconnection", "connection"):
                    accessor = getattr(cursor, accessor_name, None)
                    if accessor is None:
                        continue
                    connection = accessor() if callable(accessor) else accessor
                    if connection is not None:
                        return connection
                return None

            def _set_fts_progress_handler(deadline: float):
                connection = _reader_connection()
                if connection is None:
                    return None

                setter = getattr(connection, "set_progress_handler", None) or getattr(
                    connection, "setprogresshandler", None
                )
                if setter is None:
                    return None

                def _progress() -> int:
                    return 1 if time.monotonic() >= deadline else 0

                setter(_progress, 1000)
                return setter

            def _fetch_fts_rows(
                table_name: str,
                deadline: float | None = None,
                *,
                opening_match: str | None = None,
                match: str | None = None,
                limit: int | None = None,
            ) -> list[tuple] | None:
                """None means incomplete, distinct from a completed query with no hits."""
                is_opening = opening_match is not None
                params = [opening_match if is_opening else match or fts_query, *fts_filter_params]
                params.append(1 if is_opening else limit or candidate_fetch_count)
                filters = " ".join(fts_extra)
                if tag_is_common:
                    filters = filters.replace(_TAG_LISTED_SQL, _TAG_CHECKED_SQL)
                query_sql = f"""
                    SELECT f.chunk_id, f.rank, {note_columns}
                    FROM {table_name} f
                    JOIN chunks c ON f.chunk_id = c.id
                    {entity_join}
                    WHERE {table_name} MATCH ? {filters}
                    ORDER BY f.rank
                    LIMIT ?
                """
                return _run_fts(query_sql, params, deadline, needs_deadline=is_opening)

            def _run_fts(
                query_sql: str, params: list, deadline: float | None, *, needs_deadline: bool = False
            ) -> list[tuple] | None:
                progress_setter = _set_fts_progress_handler(deadline) if deadline is not None else None
                if needs_deadline and progress_setter is None:
                    return None  # Never start an optional scan without a working deadline.
                try:
                    return list(cursor.execute(query_sql, params))
                except apsw.InterruptError:
                    if deadline is not None:
                        search_profile.observation("ftsInterrupted", 1)
                        return None
                    raise
                except apsw.Error as exc:
                    if deadline is not None and "interrupted" in str(exc).lower():
                        search_profile.observation("ftsInterrupted", 1)
                        return None
                    raise
                finally:
                    if progress_setter is not None:
                        progress_setter(None, 0)

            @contextmanager
            def _one_snapshot():
                """Keep the primary ranking and its optional opening on the same WAL snapshot."""
                nonlocal split
                multi_statement = autocommit is not None and (primary_deadline is not None or tagged or in_dates)
                if not (multi_statement or opening_enabled):
                    yield
                elif autocommit is None:
                    # A wrapped reader can still run two single-statement lookups. A savepoint
                    # nests safely even when we cannot tell whether the caller owns a transaction.
                    cursor.execute("SAVEPOINT search_opening")
                    try:
                        yield
                    finally:
                        cursor.execute("RELEASE search_opening")
                elif not autocommit():
                    yield  # The caller owns this transaction.
                else:
                    group = getattr(self, "_fts_readers", None)
                    primary = _reader_connection()
                    if group is not None and primary_deadline is not None and hasattr(primary, "txn_state"):
                        split = fts_readers.Split(
                            group, self.conn, primary, lambda: time.monotonic() >= primary_deadline
                        )
                    try:
                        cursor.execute("BEGIN")
                        yield
                    finally:
                        # A pooled reader left in a transaction would hold back WAL checkpoints.
                        try:
                            if split is not None:
                                split.close()
                        finally:
                            if not autocommit():
                                cursor.execute("ROLLBACK")

            def _notes_sql(rowids: list[int]) -> tuple[str, list]:
                """The rows of the text index with these numbers that pass every filter."""
                # NULL holds the place of the rank, which nothing reads once the rows are in order.
                filters = " ".join(fts_extra).replace(_TAG_LISTED_SQL, _TAG_CHECKED_SQL)
                sql = f"""
                    SELECT f.chunk_id, NULL, {note_columns}, f.rowid
                    FROM json_each(?) j
                    CROSS JOIN chunks_fts f ON f.rowid = j.value
                    CROSS JOIN chunks c ON c.id = f.chunk_id
                    {entity_join}
                    WHERE 1 {filters}
                """
                return sql, [json.dumps(rowids), *fts_filter_params]

            def _fetch_tagged(match: str, limit: int, deadline: float | None) -> tuple[list[tuple], bool] | None:
                """The ranking inside the tag or the dates, and whether it is complete. None: rank as if without them."""
                if autocommit is None:
                    return None
                tag_words = tagged
                if tag_words:
                    index_sql = list(cursor.execute("SELECT sql FROM sqlite_master WHERE name = 'chunks_fts'"))
                    if not index_sql or not fts_tagged.index_supports_tags(index_sql[0][0]):
                        tag_words = None
                if not (tag_words or in_dates):
                    return None

                def _in_time(sql: str, params: list) -> list[tuple]:
                    out_of_time = deadline is not None and time.monotonic() >= deadline
                    rows = None if out_of_time else _run_fts(sql, params, deadline)
                    if rows is None:
                        search_profile.observation("ftsInterrupted", 1)
                        raise fts_parts.ClockStopped
                    return rows

                def _listed(table: str, chunk_id: str, where: str, params: list, cap: int) -> list[int] | None:
                    """The text index rows of these notes. None if there are more than cap or one is not found."""
                    # Bound the probe before looking up any pointers for a common tag or a long range.
                    probe = f"SELECT count(*) FROM (SELECT 1 FROM {table} WHERE {where} LIMIT ?)"
                    if _in_time(probe, [*params, cap + 1])[0][0] > cap or not _in_time(
                        "SELECT 1 FROM sqlite_master WHERE name = 'chunk_fts_rowids'", []
                    ):
                        return None
                    # Excluded classes have no primary pointer by design. Any unexplained
                    # missing pointer sends the entire query back through the word index.
                    sql = f"""
                        SELECT p.fts_rowid FROM {table}
                        LEFT JOIN chunk_fts_rowids p ON p.chunk_id = {chunk_id}
                        WHERE {where} AND (p.fts_rowid IS NOT NULL OR NOT EXISTS (
                            SELECT 1 FROM chunks c WHERE c.id = {chunk_id}
                            AND {content_class_expr} IN ('operational', 'test', 'benchmark', 'cold')
                        ))
                    """
                    pointers = [row[0] for row in _in_time(sql, params)]
                    return None if None in pointers else pointers

                def _matches(n: int) -> list[int] | None:
                    listed = None
                    if tag_words and getattr(self, "_chunk_tags_available", False):
                        cap = min(n - 1, _EXACT_TAG_ROWS)
                        listed = _listed("chunk_tags t", "t.chunk_id", "t.tag = ?", [tag_filter], cap)
                    if listed is None and in_dates:
                        listed = _listed("chunks d", "d.id", " AND ".join(in_dates), date_params, _DATED_FTS_MAX_ROWS)
                    if listed is not None or not tag_words:
                        return listed
                    sql = "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT ?"
                    return [row[0] for row in _in_time(sql, [f"({match}) AND {tag_words}", n])]

                def _scores(rowids: list[int]) -> list[tuple[float, int]]:
                    # The + keeps the word index in charge: one walk of its matches, scoring only these rows.
                    # The range lets that walk start at the first of them and stop after the last.
                    sql = """
                        SELECT rank, rowid FROM chunks_fts
                        WHERE chunks_fts MATCH ? AND +rowid IN (SELECT value FROM json_each(?))
                        AND rowid BETWEEN ? AND ?
                    """
                    return _in_time(sql, [match, json.dumps(rowids), min(rowids), max(rowids)])

                def _notes(rowids: list[int]) -> dict[int, tuple]:
                    sql, params = _notes_sql(rowids)
                    return {row[-1]: row[:-1] for row in _in_time(sql, params)}

                nonlocal tag_is_common
                ranked = fts_tagged.rank_tagged(
                    limit, _TAGGED_FTS_MAX_ROWS, matches=_matches, scores=_scores, notes=_notes
                )
                tag_is_common = tag_is_common or ranked is None
                return ranked

            def _fetch_in_parts(
                terms: list[str], limit: int, deadline: float, *, splits: bool
            ) -> tuple[list[tuple], bool]:
                """The ranking and whether it is complete. If not, it is what was ranked when the clock stopped."""

                def _in_time(sql: str, params: list, *, late: bool = False) -> list[tuple]:
                    if late:
                        return _run_fts(sql, params, None)
                    rows = _run_fts(sql, params, deadline) if time.monotonic() < deadline else None
                    if rows is None:
                        raise fts_parts.ClockStopped
                    return rows

                # Reuse the word counts the ranking already needs. The crossover on the
                # 2.2M-row fixture is around one full part. Never probe just to decide.
                common = set()

                def _large(match: str) -> bool:
                    return split is not None and any(term in match for term in common)

                def _first(match: str, cap: int) -> tuple[int, int]:
                    sql = """
                        SELECT count(*), max(rowid) FROM (
                            SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rowid LIMIT ?
                        )
                    """
                    size, last = _in_time(sql, [match, cap])[0]
                    if size > _BRAINBAR_HELPER_FTS_PART_ROWS:
                        common.add(match)
                    return size, last

                def _count(match: str, above: int, to: int | None) -> int:
                    if _large(match):
                        parts = split.scan(
                            "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid BETWEEN ? AND ?",
                            match,
                            above + 1,
                            to,
                        )
                        if parts is not None:
                            return sum(row[0] for row in parts)
                    # Without a LIMIT this takes half the time per row.
                    to_clause, to_params = ("AND rowid <= ?", [to]) if to is not None else ("", [])
                    sql = f"SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid > ? {to_clause}"
                    return _in_time(sql, [match, above, *to_params])[0][0]

                def _edge(match: str, n: int) -> int | None:
                    sql = "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rowid DESC LIMIT 1 OFFSET ?"
                    rows = _in_time(sql, [match, n - 1])
                    return rows[0][0] if rows else None

                def _rank(match: str, low: int | None, n: int) -> list[tuple[float, int]]:
                    # The + keeps FTS5 from sorting every match itself, which takes as long as scoring them.
                    if _large(match):
                        parts = split.scan(
                            """SELECT rank, rowid FROM chunks_fts WHERE chunks_fts MATCH ?
                               AND rowid BETWEEN ? AND ? ORDER BY +rank, rowid LIMIT ?""",
                            match,
                            low,
                            None,
                            n,
                        )
                        if parts is not None:
                            # Any global winner is among the first n in its own range.
                            return sorted(parts)[:n]
                    low_clause, low_params = ("AND rowid >= ?", [low]) if low is not None else ("", [])
                    sql = f"""
                        SELECT rank, rowid FROM chunks_fts
                        WHERE chunks_fts MATCH ? {low_clause}
                        ORDER BY +rank, rowid LIMIT ?
                    """
                    return _in_time(sql, [match, *low_params, n])

                def _notes(rowids: list[int], late: bool) -> dict[int, tuple]:
                    return {row[-1]: row[:-1] for row in _in_time(*_notes_sql(rowids), late=late)}

                def _hits(match: str, rowids: list[int]) -> list[fts_parts.Hits] | None:
                    if not _knows_fts_hits(_reader_connection()):
                        return None
                    sql = f"""
                        SELECT rowid, {_FTS_HITS_FUNCTION}(chunks_fts) FROM chunks_fts
                        WHERE chunks_fts MATCH ? AND rowid IN (SELECT value FROM json_each(?))
                    """
                    rows = _in_time(sql, [match, json.dumps(rowids)])
                    return [fts_parts.Hits(rowid, *json.loads(found)) for rowid, found in rows]

                def _rescore(match: str, rowids: list[int]) -> dict[int, float]:
                    # The + keeps the word index in charge: one walk of its matches, scoring only these rows.
                    encoded = json.dumps(rowids)
                    if rowids and _large(match):
                        parts = split.scan(
                            """SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ?
                               AND rowid BETWEEN ? AND ? AND +rowid IN (SELECT value FROM json_each(?))""",
                            match,
                            min(rowids),
                            max(rowids),
                            encoded,
                        )
                        if parts is not None:
                            return dict(parts)
                    sql = """
                        SELECT rowid, rank FROM chunks_fts
                        WHERE chunks_fts MATCH ? AND +rowid IN (SELECT value FROM json_each(?))
                    """
                    return dict(_in_time(sql, [match, encoded]))

                def _stream(match: str, n: int) -> list[tuple]:
                    rows = None
                    if time.monotonic() < deadline:
                        rows = _fetch_fts_rows("chunks_fts", deadline, match=match, limit=n)
                    if rows is None:
                        raise fts_parts.ClockStopped
                    return rows

                index = fts_parts.Index(
                    rows=lambda: _in_time("SELECT count(*) FROM chunks_fts_docsize", [])[0][0],
                    first=_first,
                    count=_count,
                    edge=_edge,
                    rank=_rank,
                    notes=_notes,
                    hits=_hits,
                    rescore=_rescore,
                    stream=_stream,
                )
                rows, complete = fts_parts.rank_in_parts(
                    terms, limit, _BRAINBAR_HELPER_FTS_PART_ROWS, index, splits=splits
                )
                if not complete:
                    search_profile.observation("ftsInterrupted", 1)
                return rows, complete

            def _fetch_primary_in_parts(deadline: float) -> tuple[list[tuple], bool]:
                # Only a plain any-word query can be split by word. Any other shape stays whole.
                words = [_escape_fts5_query(word) for word in query_text.split()]
                words = [word for word in words if word]
                splits = fts_query == " OR ".join(words)
                return _fetch_in_parts(words if splits else [fts_query], candidate_fetch_count, deadline, splits=splits)

            def _fetch_primary(deadline: float | None) -> tuple[list[tuple], bool]:
                ranked = _fetch_tagged(fts_query, candidate_fetch_count, deadline)
                if ranked is not None:
                    return ranked
                if deadline is not None and autocommit is not None:
                    return _fetch_primary_in_parts(deadline)
                rows = _fetch_fts_rows("chunks_fts", deadline)
                return rows or [], rows is not None

            def _fetch_opening(deadline: float | None) -> list[tuple] | None:
                # A skipped eligible lookup is incomplete, just like an interrupted one.
                if deadline is None:
                    deadline = _fts_deadline(_WARM_OPENING_FTS_BUDGET_MS)
                elif time.monotonic() >= deadline:
                    return None
                if content_type_filter and len(fts_results) <= n_results:
                    # Opening promotion historically required more than a page across all
                    # types. Stop at the first overflow row, within the opening deadline.
                    sql = f"""
                        SELECT 1 FROM chunks_fts f JOIN chunks c ON f.chunk_id = c.id
                        {entity_join}
                        WHERE chunks_fts MATCH ? {untyped_filters}
                        LIMIT 1 OFFSET ?
                    """
                    overflow = _run_fts(sql, overflow_params, deadline, needs_deadline=True)
                    if not overflow:
                        return overflow
                    if time.monotonic() >= deadline:
                        return None
                phrase = query_text.replace('"', "")
                opening_match = f'content : ^"{phrase}"'
                ranked = _fetch_tagged(opening_match, 1, deadline)
                if ranked is None and autocommit is not None:
                    ranked = _fetch_in_parts([opening_match], 1, deadline, splits=False)
                if ranked is None:
                    return _fetch_fts_rows("chunks_fts", deadline, opening_match=opening_match)
                return ranked[0] if ranked[1] else None

            primary_deadline = _fts_deadline(fts_timeout_ms)
            split = None
            autocommit = getattr(_reader_connection(), "getautocommit", None)
            tagged = fts_tagged.tag_match(tag_filter) if tag_filter else None
            in_dates, date_params = created_between("d.created_at", date_from, date_to, indexed=True)
            opening_enabled = (brainbar_helper_fast_profile or warm_rrf) and fts_query_override is None
            opening = None
            with _one_snapshot():
                fts_results, complete = _fetch_primary(primary_deadline)
                primary_incomplete = not complete
                fts_incomplete = primary_incomplete
                # BM25 can bury an exact opening even when every short hit matches every term.
                if opening_enabled and (len(fts_results) > n_results or (content_type_filter and len(fts_results) > 1)):
                    opening = _fetch_opening(primary_deadline)
                    fts_incomplete = fts_incomplete or opening is None
            if opening and (not content_type_filter or opening[0][6] == content_type_filter):
                opening_id = opening[0][0]
                other_hits = [row for row in fts_results if row[0] != opening[0][0]]
                fts_results = opening + other_hits[: candidate_fetch_count - 1]
            elif scorer is not None and opening_enabled and 0 < len(fts_results) <= n_results:
                # Even a single lexical hit can lose its slot to meaning-only matches.
                # Reserve its position for scoring without changing the original fusion ranks.
                opening_id = _page_opening_id(self._get_read_conn(), query_text, fts_results)
            if include_operational:
                operational_deadline = (
                    _fts_deadline(_BRAINBAR_HELPER_OPERATIONAL_FTS_BUDGET_MS) if brainbar_helper_fast_profile else None
                )
                operational = _fetch_fts_rows("chunks_fts_operational", operational_deadline)
                fts_incomplete = fts_incomplete or operational is None
                if operational is None and (tag_filter or date_from or date_to):
                    primary_incomplete = True  # Nothing else stands in for the notes it lost.
                fts_results.extend(operational or [])
            if getattr(self, "_trigram_fts_available", False) and not brainbar_helper_fast_profile and not warm_rrf:
                trigram_fts_results = _fetch_fts_rows("chunks_fts_trigram") or []
        search_profile.emit(
            profile_scope,
            "fts_merge",
            profile_query_id,
            search_profile.dur_ms(fts_started),
            fts_enabled=bool(fts_query),
            fts_count=len(fts_results),
            trigram_count=len(trigram_fts_results),
            fts_timeout_ms=fts_timeout_ms,
        )

        rank_started = search_profile.now()
        # Build FTS rank map
        fts_ranks = {}
        trigram_ranks = {}
        keyword_data = {}

        def _ingest_keyword_rows(rows: list[tuple], ranks: dict[str, int]) -> None:
            for i, row in enumerate(rows):
                chunk_id = row[0]
                ranks[chunk_id] = i
                keyword_data.setdefault(
                    chunk_id,
                    {
                        "content": row[2],
                        "metadata": json.loads(row[3]) if row[3] else {},
                        "source_file": row[4],
                        "project": row[5],
                        "content_type": row[6],
                        "value_type": row[7],
                        "char_count": row[8],
                        "summary": row[9],
                        "tags": row[10],
                        "importance": row[11],
                        "intent": row[12],
                        "created_at": row[13],
                        "source": row[14],
                        "sender": row[15],
                        "language": row[16],
                        "decay_score": row[17],
                        "chunk_origin": row[18],
                        "content_class": normalize_content_class(row[19] if len(row) > 19 else None),
                        "provenance_class": row[20] if len(row) > 20 else None,
                        "superseded_by": row[21] if len(row) > 21 else None,
                    },
                )

        _ingest_keyword_rows(fts_results, fts_ranks)
        _ingest_keyword_rows(trigram_fts_results, trigram_ranks)

        recency_intent = _has_recency_intent(query_text)
        if recency_rerank and recency_intent and not date_from:
            recent_extra = []
            recent_params: list = []
            project_clause, project_params = _project_scope_where("project", project_filter, consumer_scope)
            if project_clause:
                recent_extra.append(f"AND {project_clause}")
                recent_params.extend(project_params)
            if source_filter:
                recent_extra.append("AND source = ?")
                recent_params.append(source_filter)
            if sender_filter:
                recent_extra.append("AND sender = ?")
                recent_params.append(sender_filter)
            if language_filter:
                recent_extra.append("AND language = ?")
                recent_params.append(language_filter)
            if content_type_filter:
                recent_extra.append("AND content_type = ?")
                recent_params.append(content_type_filter)
            if entity_id:
                recent_extra.append("AND id IN (SELECT chunk_id FROM kg_entity_chunks WHERE entity_id = ?)")
                recent_params.append(entity_id)
            if tag_filter:
                recent_extra.append("AND id IN (SELECT chunk_id FROM chunk_tags WHERE tag = ?)")
                recent_params.append(tag_filter)
            if intent_filter:
                recent_extra.append("AND intent = ?")
                recent_params.append(intent_filter)
            if sentiment_filter:
                recent_extra.append("AND sentiment_label = ?")
                recent_params.append(sentiment_filter)
            created_clauses, created_params = created_between("created_at", None, date_to)
            recent_extra.extend(f"AND {clause}" for clause in created_clauses)
            recent_params.extend(created_params)
            if importance_min is not None:
                recent_extra.append("AND importance >= ?")
                recent_params.append(importance_min)
            if source_filter_like:
                recent_extra.append("AND source LIKE ?")
                recent_params.append(source_filter_like)
            if source_file_filter_like:
                recent_extra.append("AND source_file LIKE ? ESCAPE '\\'")
                recent_params.append(source_file_filter_like)
            if correction_category:
                recent_extra.append("AND id IN (SELECT chunk_id FROM chunk_tags WHERE tag LIKE ? ESCAPE '\\')")
                recent_params.append(f"correction:{escape_like(correction_category)}%")
            content_class_clause, content_class_params = _content_class_where(
                _content_class_expr(self),
                query_text=query_text,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
            )
            if content_class_clause:
                recent_extra.append(f"AND {content_class_clause}")
                recent_params.extend(content_class_params)
            source_class_clause = _source_class_where(
                self,
                include_hidden_source_classes=include_hidden_source_classes,
            )
            if source_class_clause:
                recent_extra.append(f"AND {source_class_clause}")
            if not include_audit:
                recent_extra.append(f"AND {self._audit_recursion_exclusion_sql('id', 'tags', 'content')}")
            if not include_checkpoints:
                checkpoint_clause = self._checkpoint_exclusion_clause()
                if checkpoint_clause:
                    recent_extra.append(f"AND {checkpoint_clause}")
            temporal_clause = _temporal_current_clause(self)
            if temporal_clause:
                recent_extra.append(f"AND {temporal_clause}")
            if filter_meta_noise:
                for pattern in META_NOISE_PATTERNS_CASEFOLDED:
                    recent_extra.append("AND LOWER(content) NOT LIKE ? ESCAPE '\\'")
                    recent_params.append(f"%{escape_like(pattern)}%")
            if not include_archived:
                for clause in lifecycle_active_clauses():
                    recent_extra.append(f"AND {clause}")

            chunk_origin_expr = "chunk_origin" if getattr(self, "_has_chunk_origin", True) else "'unknown'"
            content_class_expr = _content_class_expr(self)
            provenance_class_expr = _optional_chunk_expr(self, "provenance_class")
            superseded_by_expr = _optional_chunk_expr(self, "superseded_by")
            recent_query = f"""
                    SELECT id, content, metadata, source_file, project,
                           content_type, value_type, char_count,
                           summary, tags, importance, intent,
                           created_at, source, sender, language, decay_score,
                           {chunk_origin_expr}, {content_class_expr} AS content_class,
                           {provenance_class_expr}, {superseded_by_expr}
                    FROM chunks
                    WHERE datetime(created_at) >= datetime('now', '-7 days') {" ".join(recent_extra)}
                    ORDER BY created_at DESC
                    LIMIT ?
                    """
            recent_query_params = [*recent_params, min(candidate_fetch_count, 25)]
            for attempt in range(3):
                try:
                    recent_rows = list(cursor.execute(recent_query, recent_query_params))
                    break
                except apsw.Error as exc:
                    if not _is_sqlite_busy_error(exc) or attempt == 2:
                        raise
                    _sleep(0.05 * (2**attempt))
            # Recency fallback supplements lexical search, so append ranks after
            # existing FTS hits instead of tying the top exact match at rank 0.
            recent_rank_offset = max(fts_ranks.values(), default=-1) + 1
            for i, row in enumerate(recent_rows, start=recent_rank_offset):
                chunk_id = row[0]
                fts_ranks.setdefault(chunk_id, i)
                keyword_data.setdefault(
                    chunk_id,
                    {
                        "content": row[1],
                        "metadata": json.loads(row[2]) if row[2] else {},
                        "source_file": row[3],
                        "project": row[4],
                        "content_type": row[5],
                        "value_type": row[6],
                        "char_count": row[7],
                        "summary": row[8],
                        "tags": row[9],
                        "importance": row[10],
                        "intent": row[11],
                        "created_at": row[12],
                        "source": row[13],
                        "sender": row[14],
                        "language": row[15],
                        "decay_score": row[16],
                        "chunk_origin": row[17],
                        "content_class": normalize_content_class(row[18] if len(row) > 18 else None),
                        "provenance_class": row[19] if len(row) > 19 else None,
                        "superseded_by": row[20] if len(row) > 20 else None,
                    },
                )

        # 3. Reciprocal Rank Fusion — deduplicate by chunk_id
        # Build semantic rank map keyed by actual chunk_id
        semantic_by_id = {}
        for i in range(len(semantic["ids"][0])):
            cid = semantic["ids"][0][i]
            if cid and cid not in semantic_by_id:
                semantic_by_id[cid] = {
                    "rank": i,
                    "doc": semantic["documents"][0][i],
                    "meta": semantic["metadatas"][0][i],
                    "dist": semantic["distances"][0][i],
                }

        # Warm interactive RRF has exactly two legs. Other consumers keep the
        # legacy trigram candidate leg until they migrate independently.
        all_chunk_ids = set(semantic_by_id.keys()) | set(fts_ranks.keys())
        if not warm_rrf:
            all_chunk_ids |= set(trigram_ranks.keys())

        # A degraded single-leg search must retain that leg's rank signal even
        # when the configured fusion weight assigns it zero weight.
        fusion_alpha = rrf_vector_alpha
        if warm_rrf and not semantic_by_id:
            fusion_alpha = 0.0
        elif warm_rrf and not fts_ranks:
            fusion_alpha = 1.0

        scored = []
        match_features_by_id: dict[str, dict[str, bool]] = {}
        for cid in all_chunk_ids:
            score = 0.0
            sem_entry = semantic_by_id.get(cid)
            fts_rank = fts_ranks.get(cid)
            trigram_rank = trigram_ranks.get(cid)
            score = _weighted_rrf_score(
                semantic_rank=sem_entry["rank"] if sem_entry is not None else None,
                fts_rank=fts_rank,
                k=k,
                alpha=fusion_alpha,
            )
            if not warm_rrf and trigram_rank is not None:
                score += (1.0 - RRF_VECTOR_ALPHA) / (k + trigram_rank)

            # Get data — prefer semantic (has distance)
            if sem_entry is not None:
                doc = sem_entry["doc"]
                meta = sem_entry["meta"]
                dist = sem_entry["dist"]
            elif cid in keyword_data:
                data = keyword_data[cid]
                doc = data["content"]
                meta = data["metadata"].copy()
                meta.update(
                    {
                        "source_file": data["source_file"],
                        "project": data["project"],
                        "content_type": data["content_type"],
                        "value_type": data["value_type"],
                        "char_count": data["char_count"],
                    }
                )
                if data.get("summary"):
                    meta["summary"] = data["summary"]
                if data.get("tags"):
                    try:
                        meta["tags"] = json.loads(data["tags"])
                    except (json.JSONDecodeError, TypeError):
                        pass
                if data.get("importance") is not None:
                    meta["importance"] = data["importance"]
                if data.get("intent"):
                    meta["intent"] = data["intent"]
                if data.get("created_at"):
                    meta["created_at"] = data["created_at"]
                if data.get("source"):
                    meta["source"] = data["source"]
                if data.get("sender"):
                    meta["sender"] = data["sender"]
                if data.get("language"):
                    meta["language"] = data["language"]
                if data.get("decay_score") is not None:
                    meta["decay_score"] = data["decay_score"]
                if data.get("chunk_origin"):
                    meta["chunk_origin"] = data["chunk_origin"]
                meta["content_class"] = normalize_content_class(data.get("content_class"))
                if data.get("provenance_class"):
                    meta["provenance_class"] = data["provenance_class"]
                if data.get("superseded_by"):
                    meta["superseded_by"] = data["superseded_by"]
                dist = None
            else:
                continue

            if filter_meta_noise and _contains_meta_noise(doc):
                continue
            if not include_audit and _is_audit_recursion_metadata(meta, doc):
                continue
            if not _metadata_matches_project_scope(meta, project_filter, consumer_scope):
                continue

            # Apply filters to FTS-only results
            if fts_rank is not None and sem_entry is None:
                if source_filter and meta.get("source") != source_filter:
                    continue
                if content_type_filter and meta.get("content_type") != content_type_filter:
                    continue
                if sender_filter and meta.get("sender") != sender_filter:
                    continue
                if language_filter and meta.get("language") != language_filter:
                    continue

            match_features_by_id[cid] = {
                "vector": sem_entry is not None,
                "fts": fts_rank is not None,
            }
            if not warm_rrf:
                match_features_by_id[cid]["trigram"] = trigram_rank is not None
            scored.append((score, cid, doc, meta, dist))

        agent_profile = None
        profile_read_failed = False
        if agent_id:
            stored_profile, profile_read_failed = self._read_agent_profile(agent_id)
            if stored_profile:
                agent_profile = stored_profile["profile"]

        # Post-RRF boost: optional importance and recency adjustments
        now = datetime.now(timezone.utc)
        for i, (score, cid, doc, meta, dist) in enumerate(scored):
            boost = 1.0
            for feature, matched in match_features_by_id.get(cid, {}).items():
                if matched:
                    boost *= boost_weight(agent_profile, feature)

            # Importance boost: scale 0-10 → 1.0-1.5x multiplier
            imp = meta.get("importance")
            if importance_rerank and imp is not None and isinstance(imp, (int, float)):
                importance_boost = 1.0 + min(max(float(imp), 0), 10) / 20.0
                boost *= _profiled_multiplier(importance_boost, agent_profile, "importance")

            # Recency boost: exponential decay with 30-day half-life
            created = meta.get("created_at")
            if recency_decay and created and isinstance(created, str):
                try:
                    dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_days = max((now - dt).total_seconds() / 86400, 0)
                    recency = math.exp(-0.023 * age_days)  # ~0.5 at 30 days
                    # Base range: 0.7x (old) to 1.0x (fresh).
                    recency_boost = 0.7 + 0.3 * recency
                    boost *= _profiled_multiplier(recency_boost, agent_profile, "recency")
                    if recency_intent and age_days <= 7:
                        boost *= _profiled_multiplier(2.0, agent_profile, "recency_intent")
                except (ValueError, TypeError):
                    pass

            decay_score = meta.get("decay_score")
            if isinstance(decay_score, (int, float)):
                boost *= _profiled_multiplier(float(decay_score), agent_profile, "decay")

            boost *= source_weight(agent_profile, meta.get("source"))
            boost *= source_weight(agent_profile, meta.get("chunk_origin"))

            scored[i] = (score * boost, cid, doc, meta, dist)

        # KG boost: chunks linked to entities detected in the query get a score bump
        kg_boost_failed = False
        if kg_boost and query_text:
            try:
                kg_linked_ids = _kg_linked_chunk_ids_for_query(self, query_text)
                if kg_linked_ids:
                    KG_BOOST_FACTOR = 1.3
                    for i, (score, cid, doc, meta, dist) in enumerate(scored):
                        if cid in kg_linked_ids:
                            scored[i] = (
                                score * _profiled_multiplier(KG_BOOST_FACTOR, agent_profile, "kg"),
                                cid,
                                doc,
                                meta,
                                dist,
                            )
            except Exception as exc:
                kg_boost_failed = not _optional_table_missing(
                    self, exc, ("kg_entities_fts", "kg_entities", "kg_entity_aliases", "kg_entity_chunks")
                )

        # Penalize literal pre-compact or quarantined signals after all positive boosts.
        # This keeps them discoverable but deprioritizes them in normal ranking.
        noisy = set()
        for i, (score, cid, doc, meta, dist) in enumerate(scored):
            if _contains_precompact_or_quarantined_meta(meta, doc, include_checkpoints=include_checkpoints):
                noisy.add(cid)
                scored[i] = (score * _NOISE_RERANK_DEMOTION, cid, doc, meta, dist)

        # Sort by boosted RRF score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        # A stored profile explicitly chooses different weights. Keep its ordering.
        reranking = scorer is not None and agent_profile is None and not profile_read_failed and len(scored) > 1
        closest = {}
        copy_only = ()
        if (
            reranking
            and not count_failed
            and (single_filter_prefix or not (semantic_degraded or semantic.get("degraded")))
            and semantic_by_id
            and len(scored) > _RERANK_MERGED
            and len(query_text.split()) >= _RERANK_MIN_WORDS
        ):
            # A demoted note never jumps over the ordinary tail.
            eligible = {row[1]: row for row in scored if row[1] not in noisy}
            # semantic_by_id retains first occurrence order. At most 20 can overlap the merged head.
            for cid in semantic_by_id:
                if cid in eligible:
                    closest[cid] = eligible[cid]
                    if len(closest) == _RERANK_MERGED + _RERANK_CLOSEST:
                        break
            # MMR only permutes its first 50. At most ten rows outside it can enter the head.
            pool = {row[1] for row in scored[:_MMR_CANDIDATE_LIMIT]}
            copy_only = tuple(row for cid, row in closest.items() if cid not in pool)[:_RERANK_CLOSEST]

        near_copies = {}
        scored = self._mmr_rerank_scored_results(
            scored,
            n_results=max(_RERANK_MERGED, n_results) if reranking else n_results,
            known_vectors=semantic.get("vectors"),
            **({"near_copies": near_copies, "copy_only": copy_only} if reranking else {}),
        )
        search_profile.emit(profile_scope, "rank", profile_query_id, search_profile.dur_ms(rank_started))
        rerank_failed = False
        scores_by_id = {}
        if reranking:
            started = search_profile.now()
            try:
                head = scored[:_RERANK_MERGED]
                added = set()
                if closest:
                    merged = {row[1] for row in head}
                    for cid, row in closest.items():
                        if cid not in merged:
                            head.append(row)
                            added.add(cid)
                            if len(added) == _RERANK_CLOSEST:
                                break
                scores = scorer(query_text, [row[2] for row in head])
                if len(scores) != len(head) or not all(map(math.isfinite, scores)):
                    raise ValueError("Invalid reranker scores")

                def priority(index):
                    return head[index][1] in noisy, -scores[index]

                # Preserve the exact opening's position within its group.
                order = sorted(range(len(head)), key=priority)
                placed = {False: set(), True: set()}
                for index, row in enumerate(head):
                    if row[1] == opening_id:
                        noise = priority(index)[0]
                        placed[noise].add(opening_id)
                        start = sum(priority(j)[0] < noise for j in order)
                        offset = sum(priority(j)[0] == noise for j in range(index))
                        order.remove(index)
                        order.insert(start + offset, index)
                        break
                deferred = set()
                for j in order:
                    cid = head[j][1]
                    group = placed[cid in noisy]
                    if cid != opening_id and not group.isdisjoint(near_copies.get(cid, ())):
                        deferred.add(j)
                    else:
                        group.add(cid)
                # Stable partition within each noise class, leaving the opening slot fixed.
                movable = iter(
                    sorted(
                        (j for j in order if head[j][1] != opening_id), key=lambda j: (priority(j)[0], j in deferred)
                    )
                )
                ranked = [head[j] if head[j][1] == opening_id else head[next(movable)] for j in order]
                scored = ranked + [row for row in scored[_RERANK_MERGED:] if row[1] not in added]
                if len(query_text.split()) >= _RERANK_MIN_WORDS:
                    scores_by_id = {row[1]: score for row, score in zip(head, scores)}
            except Exception:
                # The helper records the cause once. Never cache a failed attempt.
                rerank_failed = True
            finally:
                search_profile.emit(
                    profile_scope, "rerank", profile_query_id, search_profile.dur_ms(started), failed=rerank_failed
                )

        ids = [s[1] for s in scored[:n_results]]
        documents = [s[2] for s in scored[:n_results]]
        metadatas = [s[3] for s in scored[:n_results]]
        distances = [s[4] for s in scored[:n_results]]

        result = {
            "ids": [ids],
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [distances],
        }

        # The notice speaks for the whole page, including any tail beyond the reranked head.
        if (
            scores_by_id
            and not primary_incomplete
            and not count_failed
            and not semantic_degraded
            and opening_id not in ids
            and max((scores_by_id.get(cid, math.inf) for cid in ids), default=math.inf) <= _RERANK_WEAK_MAX
        ):
            result["weak_match"] = True

        self._queue_retrieval_strengthening(ids)

        # ── Cache store ──────────────────────────────────────────────────────
        # Serve what an interrupted text lookup or a stand-in for the scan left, but never cache it:
        # a cached reply would hide that. A later request may rank it in full.
        if profile_read_failed or kg_boost_failed:
            logging.getLogger(__name__).debug("Skipping hybrid search cache after a ranking lookup failure")
        reader_state_after_search = self._reader_cache_state()
        if (
            not fts_incomplete
            and not rerank_failed
            and not count_failed
            and not semantic_degraded
            and not profile_read_failed
            and not kg_boost_failed
            and reader_state_before_search is not None
            and reader_state_after_search == reader_state_before_search
        ):
            _hybrid_cache[cache_key] = (
                _clone_hybrid_result(result),
                time.monotonic(),
                reader_state_after_search,
            )
            _hybrid_cache.move_to_end(cache_key)
            if len(_hybrid_cache) > _HYBRID_CACHE_MAX:
                _hybrid_cache.popitem(last=False)  # evict oldest

        # Only a cut primary ranking limits the answer, or with a tag or a date a cut among the
        # operational notes that were asked for. Optional probes can prevent caching too, but must
        # never trigger the user-facing notice.
        if primary_incomplete or count_failed:
            # For a combined search: this page, even an empty one, may lack notes.
            result["_primary_incomplete"] = True
        if primary_incomplete:
            search_profile.observation("primaryFtsIncomplete", 1)
        # The semantic leg asks for extra candidates. The words alone can still fill the page.
        if semantic_degraded and len(ids) < n_results:
            # MATCH can cover a small tag completely. Probe only one row past the
            # returned page, after ranking, without changing cache or rerank policy.
            complete_tag = False
            if native_fallback and tag_filter:
                try:
                    complete_tag = (
                        self._read_cursor()
                        .execute("SELECT 1 FROM chunk_tags WHERE tag = ? LIMIT 1 OFFSET ?", (tag_filter, len(ids)))
                        .fetchone()
                        is None
                    )
                except apsw.Error:
                    logging.getLogger(__name__).debug("Could not verify tag coverage", exc_info=True)
            if not complete_tag:
                result["degraded"] = True
        return result

    def _context_chunk_is_filtered(
        self,
        *,
        content: str | None,
        tags: Any,
        chunk_origin: str | None,
        include_checkpoints: bool,
        include_audit: bool,
    ) -> bool:
        if not include_checkpoints and (
            chunk_origin == CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT or is_precompact_checkpoint_content(content)
        ):
            return True
        if include_audit:
            return False
        parsed_tags = tags
        if isinstance(tags, str):
            try:
                parsed_tags = json.loads(tags)
            except (json.JSONDecodeError, TypeError):
                parsed_tags = []
        return _is_audit_recursion_metadata({"tags": parsed_tags if isinstance(parsed_tags, list) else []}, content)

    def get_context(
        self,
        chunk_id: str,
        before: int = 3,
        after: int = 3,
        *,
        include_checkpoints: bool = False,
        include_audit: bool = False,
        consumer_scope: ConsumerScope | None = None,
    ) -> Dict[str, Any]:
        """Get surrounding chunks from the same conversation."""
        read_conn = self._get_read_conn()
        cursor = read_conn.cursor()
        chunk_id = resolve_chunk_id(read_conn, chunk_id)
        # Expand shows hidden classes, as it always has for desktop rows; a thinking row
        # carries a label so it is never read as something the assistant said.
        source_class_select = "source_class" if getattr(self, "_has_source_class", False) else "NULL"

        # Get the target chunk's conversation_id and position
        target = list(
            cursor.execute(
                f"""
            SELECT conversation_id, position, content, metadata, content_type, tags, chunk_origin, project, source_file,
                   {source_class_select}
            FROM chunks WHERE id = ?
        """,
                (chunk_id,),
            )
        )

        if not target:
            return {"target": None, "context": [], "error": "Chunk not found"}

        (
            conv_id,
            position,
            content,
            metadata,
            content_type,
            tags,
            chunk_origin,
            project,
            source_file,
            source_class,
        ) = target[0]
        class_fields = _context_class_fields(source_class)
        if not _metadata_matches_project_scope({"project": project}, None, consumer_scope):
            return {"target": None, "context": [], "error": "Chunk not found"}
        if self._context_chunk_is_filtered(
            content=content,
            tags=tags,
            chunk_origin=chunk_origin,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
        ):
            return {"target": None, "context": [], "error": "Chunk not found"}

        if not conv_id or position is None:
            # Standalone chunks (for example, manual-* chunks created via brain_store)
            # have no conversation_id/position. They should still be expandable as a
            # single target chunk instead of being treated as missing.
            return {
                "target": {
                    "id": chunk_id,
                    "content": content,
                    "position": None,
                    "project": project,
                    "source_file": source_file,
                    **class_fields,
                },
                "context": [
                    {
                        "id": chunk_id,
                        "content": content,
                        "position": None,
                        "content_type": content_type,
                        "project": project,
                        "source_file": source_file,
                        "is_target": True,
                        **class_fields,
                    }
                ],
            }

        # Get surrounding chunks
        context_rows = list(
            cursor.execute(
                f"""
            SELECT id, content, position, content_type, tags, chunk_origin, project, source_file, {source_class_select}
            FROM chunks
            WHERE conversation_id = ?
              AND position BETWEEN ? AND ?
            ORDER BY position
        """,
                (conv_id, position - before, position + after),
            )
        )

        context = []
        for row in context_rows:
            row_project = row[6]
            if not _metadata_matches_project_scope({"project": row_project}, None, consumer_scope):
                continue
            if self._context_chunk_is_filtered(
                content=row[1],
                tags=row[4],
                chunk_origin=row[5],
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
            ):
                continue
            context.append(
                {
                    "id": row[0],
                    "content": row[1],
                    "position": row[2],
                    "content_type": row[3],
                    "project": row_project,
                    "source_file": row[7],
                    "is_target": row[0] == chunk_id,
                    **_context_class_fields(row[8]),
                }
            )

        return {
            "target": {
                "id": chunk_id,
                "content": content,
                "position": position,
                "project": project,
                "source_file": source_file,
                **class_fields,
            },
            "context": context,
        }
