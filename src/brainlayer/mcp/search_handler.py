"""Search and recall MCP handlers."""

from __future__ import annotations

import asyncio
import contextvars
import glob
import json
import math
import os
import platform
import re
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import apsw

from .. import search_profile, telemetry
from .._helpers import _escape_fts5_query, _is_sqlite_busy_error
from ..archive_lifecycle import lifecycle_active_clauses
from ..chunk_origin import CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT, is_precompact_checkpoint_content
from ..content_class import content_class_is_default_hidden, normalize_content_class
from ..date_range import created_between
from ..date_range import resolve as resolve_dates
from ..lexical_defense import _normalize_surface, load_effective_lexical_defense_dictionary
from ..question_record import note_failed, note_returned
from ..search_fanout import run_fan_out
from ..search_repo import (
    _is_audit_recursion_metadata,
    _metadata_matches_project_scope,
    _source_class_where,
    _temporal_current_clause,
)
from ..socket_hygiene import refuse_production_brainbar_socket, require_same_user
from ..source_visibility import is_hidden_source_class

if TYPE_CHECKING:
    from mcp.types import TextContent

# Retry settings for DB lock resilience on reads
_RETRY_MAX_ATTEMPTS = 3
_retry_delay = 0.1  # base delay in seconds (exposed for test patching)
_VALID_SEARCH_DETAILS = frozenset({"compact", "full"})
_VALID_SEARCH_ORDERS = frozenset({"relevance", "origin"})
_MAX_PUBLIC_NUM_RESULTS = 100
_MIN_PUBLIC_NUM_RESULTS = 1
_ORIGIN_CANDIDATE_LIMIT = 100
_ORIGIN_ORDER_SCOPE = "expanded_hybrid_candidates"
_ORIGIN_ORDER_LABEL = "- Order: origin (earliest among expanded hybrid candidates)"
_HELPER_SOCKET_GLOB = "/tmp/brainbar-hybrid-*.sock"
_HELPER_SOCKET_TIMEOUT_SECONDS = 2.0
_DEFAULT_EMBED_TIMEOUT_MS = 1000.0
_EMBED_IN_FLIGHT = threading.Lock()

from ._format import format_kg_search, format_recalled_context, format_search_results, format_stats
from ._shared import (
    _build_compact_result,
    _error_result,
    _extract_file_path,
    _get_embedding_model,
    _get_search_vector_store,
    _memory_to_dict,
    _normalize_project_name,
    _query_has_regression_signal,
    _query_signals_current_context,
    _query_signals_recall,
    _query_signals_think,
    _search_store_checkout,
    _text_content,
    logger,
)
from ._shared import (
    _get_vector_store as _get_rw_vector_store,
)


def _get_vector_store():
    """Compatibility hook for tests; search handlers use the readonly store by default."""
    return _get_search_vector_store()


_DEFAULT_GET_VECTOR_STORE = _get_vector_store


@contextmanager
def _vector_store_checkout():
    """Checkout a readonly search store while preserving test monkeypatch hooks."""
    if _get_vector_store is _DEFAULT_GET_VECTOR_STORE:
        with _search_store_checkout() as store:
            yield store
    else:
        yield _get_vector_store()


def _embed_timeout_ms() -> float:
    raw = os.environ.get("BRAINLAYER_EMBED_TIMEOUT_MS", str(_DEFAULT_EMBED_TIMEOUT_MS))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_EMBED_TIMEOUT_MS
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_EMBED_TIMEOUT_MS
    return min(value, 30_000.0)


def _origin_candidate_count(num_results: int) -> int:
    return min(_MAX_PUBLIC_NUM_RESULTS, max(num_results, _ORIGIN_CANDIDATE_LIMIT))


def _created_at_origin_key(meta: dict[str, Any], index: int) -> tuple[int, float | str, int]:
    created_at = meta.get("created_at") if isinstance(meta, dict) else None
    if isinstance(created_at, str) and created_at:
        try:
            parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return (0, parsed.timestamp(), index)
        except (TypeError, ValueError, OverflowError):
            return (1, created_at, index)
    return (2, "", index)


def _sort_hybrid_results_by_origin(results: dict[str, list], num_results: int) -> dict[str, list]:
    rows = [
        (index, chunk_id, document, metadata, distance)
        for index, (chunk_id, document, metadata, distance) in enumerate(
            zip(
                results.get("ids", [[]])[0],
                results.get("documents", [[]])[0],
                results.get("metadatas", [[]])[0],
                results.get("distances", [[]])[0],
            )
        )
    ]
    rows.sort(key=lambda row: _created_at_origin_key(row[3], row[0]))
    rows = rows[:num_results]

    ordered = dict(results)
    ordered["ids"] = [[row[1] for row in rows]]
    ordered["documents"] = [[row[2] for row in rows]]
    ordered["metadatas"] = [[row[3] for row in rows]]
    ordered["distances"] = [[row[4] for row in rows]]
    return ordered


def _is_sqlite_vec_knn_error(exc: Exception) -> bool:
    """Return true for sqlite-vec KNN errors that should not trigger a second hybrid scan."""
    if not isinstance(exc, apsw.SQLError):
        return False
    message = str(exc).lower()
    return "sqlite-vec" in message or ("knn" in message and ("limit" in message or "too large" in message))


def _row_matches_consumer_scope(row: dict[str, Any], project: str | None, consumer_scope: Any | None) -> bool:
    return _metadata_matches_project_scope({"project": row.get("project")}, project, consumer_scope)


def _filter_rows_for_consumer_scope(
    rows: list[dict[str, Any]],
    project: str | None,
    consumer_scope: Any | None,
) -> list[dict[str, Any]]:
    return [row for row in rows if _row_matches_consumer_scope(row, project, consumer_scope)]


def _filter_recall_result_for_consumer_scope(result: Any, project: str | None, consumer_scope: Any | None) -> Any:
    if consumer_scope is None:
        return result
    if hasattr(result, "file_history"):
        result.file_history = _filter_rows_for_consumer_scope(result.file_history, project, consumer_scope)
    if hasattr(result, "related_chunks"):
        result.related_chunks = _filter_rows_for_consumer_scope(result.related_chunks, project, consumer_scope)
    if hasattr(result, "session_summaries"):
        result.session_summaries = _filter_rows_for_consumer_scope(result.session_summaries, project, consumer_scope)
    return result


def _filter_regression_for_consumer_scope(
    result: dict[str, Any], project: str | None, consumer_scope: Any | None
) -> dict[str, Any]:
    if consumer_scope is None:
        return result
    filtered = dict(result)
    timeline = _filter_rows_for_consumer_scope(list(result.get("timeline") or []), project, consumer_scope)
    filtered["timeline"] = timeline
    last_success = result.get("last_success")
    filtered["last_success"] = (
        last_success
        if isinstance(last_success, dict) and _row_matches_consumer_scope(last_success, project, consumer_scope)
        else None
    )
    filtered["changes_after"] = _filter_rows_for_consumer_scope(
        list(result.get("changes_after") or []),
        project,
        consumer_scope,
    )
    return filtered


def _prefilter_project_for_consumer_scope(project: str | None, consumer_scope: Any | None) -> str | None:
    if consumer_scope is not None and (
        len(getattr(consumer_scope, "project_filters", ()) or ()) > 1
        or getattr(consumer_scope, "allow_null_project", False)
    ):
        return None
    return project


def _filter_think_result_for_consumer_scope(result: Any, project: str | None, consumer_scope: Any | None) -> Any:
    if consumer_scope is None:
        return result
    total = 0
    for field_name in ("decisions", "patterns", "bugs", "context"):
        if not hasattr(result, field_name):
            continue
        filtered = _filter_rows_for_consumer_scope(list(getattr(result, field_name) or []), project, consumer_scope)
        setattr(result, field_name, filtered)
        total += len(filtered)
    if hasattr(result, "total"):
        result.total = total
    return result


def _filter_current_context_for_consumer_scope(result: Any, project: str | None, consumer_scope: Any | None) -> Any:
    if consumer_scope is None:
        return result
    filtered_sessions = []
    if hasattr(result, "recent_sessions"):
        filtered_sessions = [
            session
            for session in result.recent_sessions
            if _row_matches_consumer_scope({"project": getattr(session, "project", None)}, project, consumer_scope)
        ]
        result.recent_sessions = filtered_sessions
        result.active_branches = sorted(
            {session.branch for session in filtered_sessions if getattr(session, "branch", None)}
        )
        scoped_files: list[str] = []
        for session in filtered_sessions:
            for file_path in getattr(session, "files_changed", []) or []:
                if file_path and file_path not in scoped_files:
                    scoped_files.append(file_path)
        result.recent_files = scoped_files
        result.active_plan = next((session.plan_name for session in filtered_sessions if session.plan_name), "")
    if hasattr(result, "active_projects"):
        result.active_projects = [
            active_project
            for active_project in result.active_projects
            if _row_matches_consumer_scope({"project": active_project}, project, consumer_scope)
        ]
    return result


def _filter_sessions_for_consumer_scope(
    sessions: list[Any], project: str | None, consumer_scope: Any | None
) -> list[Any]:
    if consumer_scope is None:
        return sessions
    if getattr(consumer_scope, "deny_all", False):
        return []
    return [
        session
        for session in sessions
        if _row_matches_consumer_scope({"project": getattr(session, "project", None)}, project, consumer_scope)
    ]


def _helper_sentinel_path() -> Path:
    return Path("~/.local/share/brainlayer/use-helper-socket").expanduser()


def _helper_route_enabled() -> bool:
    return os.environ.get("BRAINLAYER_MCP_USE_HELPER") == "1" or _helper_sentinel_path().exists()


def _kg_boost_enabled() -> bool:
    return os.environ.get("BRAINLAYER_KG_BOOST", "").strip().casefold() in {"1", "true", "yes", "on"}


def _warm_helper_socket_candidates() -> list[str]:
    candidates: list[tuple[float, str]] = []
    for path in glob.glob(_HELPER_SOCKET_GLOB):
        try:
            candidates.append((os.path.getmtime(path), path))
        except OSError:
            continue
    return [path for _mtime, path in sorted(candidates, reverse=True)]


def _find_warm_helper_socket() -> str | None:
    candidates = _warm_helper_socket_candidates()
    return candidates[0] if candidates else None


def _forward_to_helper(sock_path: str, query: str, **kwargs) -> dict[str, Any]:
    arguments = {"query": query, **{key: value for key, value in kwargs.items() if value is not None}}
    request = {"method": "brain_search", "arguments": arguments}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(_HELPER_SOCKET_TIMEOUT_SECONDS)
        refuse_production_brainbar_socket(sock_path)
        client.connect(sock_path)
        require_same_user(client, sock_path)
        client.sendall(json.dumps(request).encode("utf-8") + b"\n")
        buffer = b""
        while b"\n" not in buffer:
            chunk = client.recv(65536)
            if not chunk:
                break
            buffer += chunk
    if not buffer:
        raise ValueError("empty helper response")
    return json.loads(buffer.split(b"\n", 1)[0].decode("utf-8"))


def _should_try_helper_route(
    query: str,
    *,
    file_path: str | None,
    chunk_id: str | None,
    content_type: str | None,
    intent: str | None,
    date_from: str | None,
    date_to: str | None,
    sentiment: str | None,
    entity_id: str | None,
    source_filter: str | None,
    correction_category: str | None,
    include_checkpoints: bool,
    include_audit: bool,
) -> bool:
    if any(
        value is not None
        for value in (
            file_path,
            chunk_id,
            content_type,
            intent,
            date_from,
            date_to,
            sentiment,
            entity_id,
            source_filter,
            correction_category,
        )
    ):
        return False
    if include_checkpoints or include_audit:
        return False
    if _extract_file_path(query):
        return False
    return True


def _resolve_helper_project(project: str | None, *, entity_id: str | None, source: str | None) -> str | None:
    if project is not None or entity_id is not None or source in ("youtube", "whatsapp", "telegram", "all"):
        return project
    try:
        from ..scoping import resolve_project_scope

        return resolve_project_scope()
    except Exception:
        logger.debug("Project auto-scope failed for warm helper route, proceeding without scope")
        return project


def _helper_response_to_search_result(response: dict[str, Any], latency_ms: float):
    if not response.get("ok"):
        raise RuntimeError(str(response.get("error") or "helper returned ok=false"))
    if response.get("isError"):
        return _error_result(str(response.get("text") or "Helper search failed"))
    metadata = response.get("metadata") if isinstance(response.get("metadata"), dict) else {}
    structured = metadata.get("structuredContent") if isinstance(metadata.get("structuredContent"), dict) else {}
    structured = dict(structured)
    structured["via_helper"] = True
    structured["helper_latency_ms"] = round(latency_ms, 3)
    text = str(response.get("text") or "")
    return ([_text_content(text)], structured)


_CHUNK_ID_QUERY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)+$")


def _empty_exact_chunk_lookup_result(query: str) -> tuple[list[TextContent], dict]:
    structured: dict[str, Any] = {"query": query, "total": 0, "results": []}
    return ([_text_content(format_search_results(query, [], 0))], structured)


def _parsed_chunk_tags(chunk: dict[str, Any]) -> list[Any]:
    tags = chunk.get("tags")
    if not tags:
        return []
    if isinstance(tags, list):
        return tags
    if isinstance(tags, str):
        try:
            parsed = json.loads(tags)
        except (json.JSONDecodeError, TypeError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _quote_fts_phrase(value: str) -> str:
    return f'"{value.replace(chr(34), "")}"'


def _lexical_defense_variants(query: str) -> list[str]:
    dictionary = load_effective_lexical_defense_dictionary()
    variants: list[str] = [query]
    seen = {query.casefold().strip()}

    for candidate in {query, *query.split()}:
        entry = dictionary.lookup(candidate)
        if not entry:
            continue
        for surface in entry.all_surfaces:
            dedupe_key = surface.casefold().strip()
            if dedupe_key and dedupe_key not in seen:
                seen.add(dedupe_key)
                variants.append(surface)

    return variants


_SURFACE_SQL = "LOWER(REPLACE(REPLACE(REPLACE(REPLACE({col}, '-', ''), '_', ''), '.', ''), ' ', ''))"


def _known_surfaces(tokens: list[str], store: Any) -> set[str]:
    """The words that are an entity's name or alias, in one pass over the names instead of one per word."""
    name, alias = (_SURFACE_SQL.format(col=col) for col in ("name", "alias"))
    words = {_normalize_surface(token) for token in tokens}
    try:
        rows = store._read_cursor().execute(
            f"""
            WITH word AS MATERIALIZED (SELECT value FROM json_each(?))
            SELECT {name} FROM kg_entities WHERE {name} IN word
            UNION SELECT {alias} FROM kg_entity_aliases WHERE {alias} IN word
            """,
            (json.dumps(list(words)),),
        )
        return {row[0] for row in rows}
    except apsw.Error as exc:
        logger.debug("KG names not read in one pass, asking word by word: %s", type(exc).__name__)
        return words


def _kg_alias_variants(query: str, store: Any) -> list[str]:
    try:
        normalized_candidates = {_normalize_surface(query)}
        normalized_candidates.update(_normalize_surface(token) for token in query.split())
        normalized_candidates.discard("")
        if not normalized_candidates:
            return []

        cursor = store._read_cursor()
        placeholders = ", ".join("?" for _ in normalized_candidates)
        params = [*normalized_candidates, *normalized_candidates]
        entity_rows = list(
            cursor.execute(
                f"""
                SELECT DISTINCT e.id, e.name
                FROM kg_entities e
                LEFT JOIN kg_entity_aliases a ON a.entity_id = e.id
                WHERE {_SURFACE_SQL.format(col="e.name")} IN ({placeholders})
                   OR {_SURFACE_SQL.format(col="a.alias")} IN ({placeholders})
                """,
                params,
            )
        )
        if not entity_rows:
            return []

        variants: list[str] = []
        seen = set()
        entity_ids = []
        for entity_id, entity_name in entity_rows:
            entity_ids.append(entity_id)
            dedupe_key = entity_name.casefold().strip()
            if dedupe_key and dedupe_key not in seen:
                seen.add(dedupe_key)
                variants.append(entity_name)

        alias_placeholders = ", ".join("?" for _ in entity_ids)
        alias_rows = list(
            cursor.execute(
                f"SELECT alias FROM kg_entity_aliases WHERE entity_id IN ({alias_placeholders})",
                entity_ids,
            )
        )
        for (alias,) in alias_rows:
            dedupe_key = alias.casefold().strip()
            if dedupe_key and dedupe_key not in seen:
                seen.add(dedupe_key)
                variants.append(alias)

        return variants
    except apsw.BusyError as exc:
        logger.debug("KG alias expansion skipped on BusyError: %s", type(exc).__name__)
        return []
    except apsw.Error as exc:
        logger.debug("KG alias expansion skipped on APSW error: %s", type(exc).__name__)
        return []


def _expanded_fts_query(query: str, store: Any) -> str | None:
    token_clauses: list[str] = []
    expanded = False
    known = _known_surfaces(query.split(), store)

    for token in query.split():
        variants = _lexical_defense_variants(token)
        seen = {value.casefold().strip() for value in variants if value.strip()}
        for variant in _kg_alias_variants(token, store) if _normalize_surface(token) in known else ():
            dedupe_key = variant.casefold().strip()
            if dedupe_key and dedupe_key not in seen:
                seen.add(dedupe_key)
                variants.append(variant)

        escaped_variants = [_escape_fts5_query(variant) for variant in variants]
        escaped_variants = [variant for variant in escaped_variants if variant]
        if not escaped_variants:
            continue
        if len(escaped_variants) == 1:
            token_clauses.append(escaped_variants[0])
            continue

        expanded = True
        token_clauses.append(f"({' OR '.join(escaped_variants)})")

    if not expanded or not token_clauses:
        return None
    return " AND ".join(token_clauses)


def _exact_chunk_lookup_result(
    query: str,
    store: Any,
    detail: str,
    *,
    project: str | None = None,
    content_type: str | None = None,
    tag: str | None = None,
    importance_min: float | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    source: str | None = None,
    intent: str | None = None,
    sentiment: str | None = None,
    source_filter: str | None = None,
    source_file_filter_like: str | None = None,
    correction_category: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: str | None = None,
    consumer_scope: Any | None = None,
) -> tuple[list[TextContent], dict] | None:
    """Return an exact chunk hit for chunk-id shaped queries, or None on miss."""
    candidate = query.strip()
    if not candidate or " " in candidate or not _CHUNK_ID_QUERY_RE.fullmatch(candidate):
        return None

    chunk = store.get_chunk(candidate)
    if not chunk:
        return None
    if is_hidden_source_class(chunk.get("source_class")):
        return None
    if chunk.get("status") not in (None, "active"):
        return None
    if any(chunk.get(field) is not None for field in ("superseded_by", "aggregated_into", "archived_at")):
        return _empty_exact_chunk_lookup_result(query)
    if not include_checkpoints and (
        chunk.get("chunk_origin") == CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT
        or is_precompact_checkpoint_content(chunk.get("content"))
    ):
        return _empty_exact_chunk_lookup_result(query)
    effective_source = None if source == "all" else source
    if any(value is not None for value in (effective_source, intent, sentiment, source_filter, correction_category)):
        return None
    if consumer_scope is not None:
        if not _metadata_matches_project_scope({"project": chunk.get("project")}, project, consumer_scope):
            return _empty_exact_chunk_lookup_result(query)
    elif project is not None:
        chunk_project = _normalize_project_name(chunk.get("project")) or chunk.get("project")
        normalized_project = _normalize_project_name(project) or project
        if chunk_project not in (normalized_project, None):
            return _empty_exact_chunk_lookup_result(query)
    if content_type is not None and chunk.get("content_type") != content_type:
        return _empty_exact_chunk_lookup_result(query)

    parsed_tags = _parsed_chunk_tags(chunk)
    if tag is not None and tag not in (parsed_tags or []):
        return _empty_exact_chunk_lookup_result(query)
    if not include_audit and _is_audit_recursion_metadata({"tags": parsed_tags or []}, chunk.get("content")):
        return _empty_exact_chunk_lookup_result(query)
    chunk_class = normalize_content_class(chunk.get("content_class"))
    if content_class_filter and chunk_class != normalize_content_class(content_class_filter):
        return _empty_exact_chunk_lookup_result(query)
    if not include_operational and content_class_is_default_hidden(chunk_class):
        return _empty_exact_chunk_lookup_result(query)
    if importance_min is not None:
        chunk_importance = chunk.get("importance")
        if not isinstance(chunk_importance, (int, float)) or float(chunk_importance) < float(importance_min):
            return _empty_exact_chunk_lookup_result(query)
    clauses, params = created_between("created_at", date_from, date_to)
    if source_file_filter_like:
        clauses.append("source_file LIKE ? ESCAPE '\\'")
        params.append(source_file_filter_like)
    if clauses:
        # Let SQLite apply the same date and literal file rules as ordinary search.
        inside = f"SELECT 1 FROM (SELECT ? AS created_at, ? AS source_file) WHERE {' AND '.join(clauses)}"
        if not list(store._read_cursor().execute(inside, [chunk.get("created_at"), chunk.get("source_file"), *params])):
            return _empty_exact_chunk_lookup_result(query)

    item = {
        "score": 1.0,
        "chunk_id": chunk["id"],
        "project": _normalize_project_name(chunk.get("project")) or chunk.get("project") or "unknown",
        "content": chunk.get("content", ""),
        "source_file": chunk.get("source_file", "unknown"),
        "date": chunk.get("created_at", "")[:10] if chunk.get("created_at") else None,
        "importance": chunk.get("importance"),
        "summary": chunk.get("summary"),
    }
    if parsed_tags:
        item["tags"] = parsed_tags

    if detail == "compact":
        structured_results = [_build_compact_result(item)]
    else:
        structured_results = [item]

    structured = {"query": query, "total": 1, "results": structured_results}
    formatted_text = format_search_results(query, structured_results, 1, detail=detail)
    return ([_text_content(formatted_text)], structured)


def _detect_entities(query: str, store: Any) -> list[dict]:
    """Detect known KG entity names in a query string.

    Checks bigrams and individual capitalized words against kg_entities_fts.
    Returns list of matched entities with id, name, entity_type.
    """
    if not query or len(query) < 2:
        return []

    words = query.split()
    candidates: list[str] = []

    # Generate bigrams (most entity names are 2 words: "Rina Vale", "Alex Cohen")
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i + 1]}"
        # Only check bigrams where at least one word is capitalized or all-caps
        if words[i][0].isupper() or words[i + 1][0].isupper():
            candidates.append(bigram)

    # Single capitalized words (3+ chars to avoid false positives on "I", "A", etc.)
    for w in words:
        if len(w) >= 3 and w[0].isupper() and not w.isupper():
            candidates.append(w)

    # Also check all lowercase words ≥4 chars — handles "anthropic", "cantaloupe"
    for w in words:
        cleaned = w.strip("?.,!;:'\"")
        if (
            len(cleaned) >= 4
            and cleaned.islower()
            and cleaned
            not in ("what", "who", "how", "when", "where", "which", "does", "that", "this", "from", "with", "about")
        ):
            candidates.append(cleaned)

    if not candidates:
        return []

    try:
        cursor = store._read_cursor()
        matched = []
        seen_ids: set[str] = set()

        for candidate in candidates:
            # Exact name match first (case-insensitive)
            rows = list(
                cursor.execute(
                    """SELECT id, name, entity_type FROM kg_entities
                   WHERE LOWER(name) = LOWER(?) LIMIT 1""",
                    (candidate,),
                )
            )
            if rows:
                eid, name, etype = rows[0]
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    matched.append({"id": eid, "name": name, "entity_type": etype})
                continue

            # FTS fallback — fuzzy match on entity names
            from .._helpers import _escape_fts5_query

            fts_q = _escape_fts5_query(candidate)
            if not fts_q.strip():
                continue
            rows = list(
                cursor.execute(
                    """SELECT e.id, e.name, e.entity_type
                   FROM kg_entities_fts f
                   JOIN kg_entities e ON f.entity_id = e.id
                   WHERE kg_entities_fts MATCH ?
                   ORDER BY f.rank LIMIT 1""",
                    (fts_q,),
                )
            )
            if rows:
                eid, name, etype = rows[0]
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    matched.append({"id": eid, "name": name, "entity_type": etype})

        return matched
    except Exception as e:
        logger.debug("Entity detection failed: %s", type(e).__name__)
        return []


def _kg_facts_sql(
    store: Any,
    entity_name: str,
    *,
    entity_id: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_archived: bool = False,
    include_hidden_source_classes: bool = False,
) -> list[dict] | None:
    """Pure SQL KG fact lookup — no embeddings, no vector search.

    Returns typed relations for an entity, excluding co_occurs_with noise.
    For a detected ID, None means the lookup failed and [] means no facts.
    Legacy name-only callers always receive a list.
    """
    by_name = entity_id is None
    try:
        cursor = store._read_cursor()
        # Distinct entities can share a display name. Only resolve name-only callers.
        if by_name:
            row = list(
                cursor.execute(
                    "SELECT id FROM kg_entities WHERE LOWER(name) = LOWER(?) LIMIT 1",
                    (entity_name,),
                )
            )
            if not row:
                return []
            entity_id = row[0][0]

        # LEFT JOIN leaves unsourced facts visible. Apply the same predicates as
        # ranked search before LIMIT so hidden facts cannot crowd out visible ones.
        def visibility_filters(alias: str) -> list[str]:
            filters = [
                _source_class_where(store, alias=alias, include_hidden_source_classes=include_hidden_source_classes),
                _temporal_current_clause(store, alias),
            ]
            if not include_checkpoints and getattr(store, "_has_chunk_origin", True):
                filters.append(store._checkpoint_exclusion_clause(alias))
            if not include_audit:
                filters.append(store._audit_recursion_exclusion_sql(f"{alias}.id", f"{alias}.tags", f"{alias}.content"))
            return [f"({clause})" for clause in filters if clause]

        source_filters = visibility_filters("source_chunk")
        if not include_archived:
            # Dedupe retires the source without moving the relation. An alias can
            # replace its lifecycle check only, never its class or invalidation.
            active = " AND ".join(lifecycle_active_clauses("source_chunk"))
            if cursor.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_id_alias'").fetchone():
                kept = " AND ".join(lifecycle_active_clauses("kept") + visibility_filters("kept"))
                active = f"""({active}) OR EXISTS (
                    SELECT 1 FROM chunk_id_alias a JOIN chunks kept ON kept.id = a.canonical_chunk_id
                    WHERE a.old_chunk_id = r.source_chunk_id AND {kept}
                )"""
            source_filters.append(f"({active})")
        source_filter = ""
        if source_filters:
            source_filter = f"AND (source_chunk.id IS NULL OR ({' AND '.join(source_filters)}))"

        # Get all semantic relations (exclude co_occurs_with)
        facts_raw = list(
            cursor.execute(
                f"""SELECT r.relation_type, r.properties, r.confidence,
                          se.name as source_name, se.entity_type as source_type,
                          te.name as target_name, te.entity_type as target_type
                   FROM kg_relations r
                   JOIN kg_entities se ON r.source_id = se.id
                   JOIN kg_entities te ON r.target_id = te.id
                   LEFT JOIN chunks source_chunk ON r.source_chunk_id = source_chunk.id
                   WHERE (r.source_id = ? OR r.target_id = ?)
                     AND r.relation_type != 'co_occurs_with'
                     AND r.expired_at IS NULL
                     AND (r.valid_from IS NULL OR julianday(r.valid_from) <= julianday('now'))
                     AND (r.valid_until IS NULL OR julianday(r.valid_until) >= julianday('now'))
                     AND (se.expired_at IS NULL)
                     AND (te.expired_at IS NULL)
                     {source_filter}
                   ORDER BY r.confidence DESC
                   LIMIT 20""",
                (entity_id, entity_id),
            )
        )

        import json as _json

        result = []
        for rel_type, props_str, confidence, src_name, src_type, tgt_name, tgt_type in facts_raw:
            props = {}
            if props_str:
                try:
                    props = _json.loads(props_str)
                except (ValueError, TypeError):
                    pass
            desc = props.get("description") or props.get("fact") or ""
            result.append(
                {
                    "relation": rel_type,
                    "source": src_name,
                    "target": tgt_name,
                    "description": desc,
                    "score": confidence or 0.5,
                }
            )
        return result
    except Exception as exc:
        if by_name:
            logger.warning("SQL KG lookup failed: %s", type(exc).__name__)
            return []
        return None  # The implicit route reports the failure once, even without a card.


def _file_session_details(file_path: str, session_ids: list[str], project: str | None, consumer_scope: Any):
    """Add context only for the scoped history, independently of the filtered notes."""
    parts = []
    try:
        from ..engine import RecallResult, file_session_contexts

        with _vector_store_checkout() as store:
            summaries, incomplete = file_session_contexts(store, session_ids, tolerate_errors=True)
        summaries = _filter_rows_for_consumer_scope(summaries, project, consumer_scope)
        if summaries:
            parts.append(_text_content(RecallResult(target=file_path, session_summaries=summaries).format()))
    except Exception:
        logger.warning("Could not read file session details", exc_info=True)
        incomplete = True
    if incomplete:
        parts.append(_text_content("Could not read file session details. Try again for the full answer."))
    return parts


def _combined_answer(first: Any, notes: Any, missing_first: str):
    """Join successful text blocks, preserving the first error if neither lookup succeeded."""
    # Errors are PlainResult in the helper and CallToolResult in the library.
    # Success is a list (possibly empty) or a pair of that list and structured data.
    if isinstance(first, tuple):
        first = first[0]
    if isinstance(notes, tuple):
        notes = notes[0]
    if isinstance(first, list) and isinstance(notes, list):
        return [*first, *notes]
    if not isinstance(first, list) and not isinstance(notes, list):
        return first
    if isinstance(first, list):
        return [*first, _text_content("Could not retrieve related notes. Try again for the full answer.")]
    return [*notes, _text_content(f"{missing_first} Try again for the full answer.")]


# Only the helper binds this for the duration of one request, including nested routes.
helper_scorer: contextvars.ContextVar = contextvars.ContextVar("helper_scorer", default=None)


async def _brain_search(
    query: str,
    project: str | None = None,
    consumer: str | None = None,
    file_path: str | None = None,
    chunk_id: str | None = None,
    content_type: str | None = None,
    source: str | None = None,
    tag: str | None = None,
    intent: str | None = None,
    importance_min: float | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sentiment: str | None = None,
    entity_id: str | None = None,
    agent_id: str | None = None,
    num_results: int = 5,
    order: str = "relevance",
    before: int = 3,
    after: int = 3,
    max_results: int = 10,
    detail: str = "compact",
    source_filter: str | None = None,
    correction_category: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: str | None = None,
    profile_query_id: str | None = None,
    profile_scope: str = "search.mcp",
    allow_helper_route: bool = True,
    brainbar_helper_fast_profile: bool = False,
    fan_out: bool = False,
):
    """Unified search dispatcher -- routes to the right internal handler."""
    if tag == "":
        tag = None
    if search_profile.enabled() and profile_query_id is None:
        profile_query_id = search_profile.new_query_id()
    profile_started = search_profile.now()
    try:
        if (
            allow_helper_route
            and not fan_out
            and order == "relevance"
            and _helper_route_enabled()
            and _should_try_helper_route(
                query,
                file_path=file_path,
                chunk_id=chunk_id,
                content_type=content_type,
                intent=intent,
                date_from=date_from,
                date_to=date_to,
                sentiment=sentiment,
                entity_id=entity_id,
                source_filter=source_filter,
                correction_category=correction_category,
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
            )
        ):
            for sock_path in _warm_helper_socket_candidates():
                helper_started = time.perf_counter()
                try:
                    helper_project = _resolve_helper_project(project, entity_id=entity_id, source=source)
                    helper_kwargs = {
                        "project": helper_project,
                        "consumer": consumer,
                        "source": source,
                        "tag": tag,
                        "importance_min": importance_min,
                        "agent_id": agent_id,
                        "num_results": num_results,
                        "max_results": max_results,
                        "detail": detail,
                        "_profile_query_id": profile_query_id,
                    }
                    if include_operational:
                        helper_kwargs["include_operational"] = True
                    if content_class_filter:
                        helper_kwargs["content_class"] = content_class_filter
                    loop = asyncio.get_running_loop()
                    response = await loop.run_in_executor(
                        None,
                        lambda: _forward_to_helper(
                            sock_path,
                            query,
                            **helper_kwargs,
                        ),
                    )
                    latency_ms = (time.perf_counter() - helper_started) * 1000
                    return _helper_response_to_search_result(response, latency_ms)
                except Exception as exc:
                    logger.debug("Warm helper route failed for %s: %s", sock_path, type(exc).__name__)
        return await _brain_search_dispatch(
            query=query,
            project=project,
            consumer=consumer,
            file_path=file_path,
            chunk_id=chunk_id,
            content_type=content_type,
            source=source,
            tag=tag,
            intent=intent,
            importance_min=importance_min,
            date_from=date_from,
            date_to=date_to,
            sentiment=sentiment,
            entity_id=entity_id,
            agent_id=agent_id,
            num_results=num_results,
            order=order,
            before=before,
            after=after,
            max_results=max_results,
            detail=detail,
            source_filter=source_filter,
            correction_category=correction_category,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
            profile_query_id=profile_query_id,
            profile_scope=profile_scope,
            brainbar_helper_fast_profile=brainbar_helper_fast_profile,
            fan_out=fan_out,
        )
    finally:
        search_profile.emit(profile_scope, "brain_search", profile_query_id, search_profile.dur_ms(profile_started))


async def _brain_search_dispatch(
    query: str,
    project: str | None = None,
    consumer: str | None = None,
    file_path: str | None = None,
    chunk_id: str | None = None,
    content_type: str | None = None,
    source: str | None = None,
    tag: str | None = None,
    intent: str | None = None,
    importance_min: float | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sentiment: str | None = None,
    entity_id: str | None = None,
    agent_id: str | None = None,
    num_results: int = 5,
    order: str = "relevance",
    before: int = 3,
    after: int = 3,
    max_results: int = 10,
    detail: str = "compact",
    source_filter: str | None = None,
    correction_category: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: str | None = None,
    profile_query_id: str | None = None,
    profile_scope: str = "search.mcp",
    brainbar_helper_fast_profile: bool = False,
    fan_out: bool = False,
):
    if detail not in _VALID_SEARCH_DETAILS:
        return _error_result(f"Invalid detail='{detail}'. Must be one of: {sorted(_VALID_SEARCH_DETAILS)}")
    if order not in _VALID_SEARCH_ORDERS:
        return _error_result(f"Invalid order='{order}'. Must be one of: {sorted(_VALID_SEARCH_ORDERS)}")
    if num_results < _MIN_PUBLIC_NUM_RESULTS or num_results > _MAX_PUBLIC_NUM_RESULTS:
        return _error_result(
            f"num_results={num_results} must be between {_MIN_PUBLIC_NUM_RESULTS} and {_MAX_PUBLIC_NUM_RESULTS}"
        )
    try:
        date_from, date_to = resolve_dates(date_from, date_to)
    except ValueError as exc:
        return _error_result(str(exc))
    if fan_out and order != "relevance":
        return _error_result("fan_out requires order='relevance'")
    if fan_out and any(value is not None for value in (file_path, chunk_id, entity_id)):
        return _error_result("fan_out supports generic query search only; omit file_path, chunk_id, and entity_id")

    from ..scoping import resolve_consumer_role, resolve_consumer_scope

    consumer = resolve_consumer_role(consumer)  # Once, so an invalid role is warned about once.
    # The lookup starts git. These two roles never use its answer, only fan_out does.
    if project is None and (fan_out or consumer not in ("orchestrator", "coach")):
        try:
            from ..scoping import resolve_project_scope

            with search_profile.measure("scope"):
                project = resolve_project_scope()
        except Exception:
            logger.debug("Project auto-scope failed, proceeding without scope")
    requested_project = project

    consumer_scope = resolve_consumer_scope(project=project, consumer=consumer, include_checkpoints=include_checkpoints)
    project = consumer_scope.project_filter
    fan_out_project = project or _normalize_project_name(requested_project) or requested_project
    include_checkpoints = consumer_scope.include_checkpoints

    if entity_id is not None:
        return await _search(
            query=query,
            project=project,
            content_type=content_type,
            num_results=num_results,
            source=source,
            tag=tag,
            intent=intent,
            importance_min=importance_min,
            date_from=date_from,
            date_to=date_to,
            sentiment=sentiment,
            entity_id=entity_id,
            agent_id=agent_id,
            detail=detail,
            order=order,
            source_filter_like=source_filter,
            correction_category=correction_category,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
            profile_query_id=profile_query_id,
            profile_scope=profile_scope,
            brainbar_helper_fast_profile=brainbar_helper_fast_profile,
            consumer_scope=consumer_scope,
        )

    if chunk_id is not None:
        # Context reads a conversation window, not a filtered search result. Never
        # silently discard constraints on the target or the surrounding chunks.
        unsupported = {
            # These roles replace a caller's project with their own scope.
            "project": requested_project
            if consumer in ("orchestrator", "coach") and requested_project != project
            else None,
            "tag": tag,
            "date_from": date_from,
            "date_to": date_to,
            "importance_min": importance_min,
            "content_type": content_type,
            "source": None if source == "all" else source,
            "intent": intent,
            "sentiment": sentiment,
            "source_filter": source_filter,
            "correction_category": correction_category,
            "file_path": file_path,
        }
        conflicts = [name for name, value in unsupported.items() if value is not None]
        if conflicts:
            return _error_result(
                f"chunk_id context does not support {', '.join(conflicts)}. "
                "Use the ID as query and omit chunk_id to search with filters."
            )
        with _vector_store_checkout() as store:
            chunk = store.get_chunk(chunk_id)
        if content_class_filter and not isinstance(chunk, dict):
            return _empty_exact_chunk_lookup_result(query)
        if isinstance(chunk, dict) and not _metadata_matches_project_scope(
            {"project": chunk.get("project")},
            project,
            consumer_scope,
        ):
            empty = {"query": query, "total": 0, "results": []}
            return ([_text_content("No results found.")], empty)
        if (
            not include_checkpoints
            and isinstance(chunk, dict)
            and (
                chunk.get("chunk_origin") == CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT
                or is_precompact_checkpoint_content(chunk.get("content"))
            )
        ):
            empty = {"query": query, "total": 0, "results": []}
            return ([_text_content("No results found.")], empty)
        if (
            not include_audit
            and isinstance(chunk, dict)
            and _is_audit_recursion_metadata({"tags": _parsed_chunk_tags(chunk)}, chunk.get("content"))
        ):
            empty = {"query": query, "total": 0, "results": []}
            return ([_text_content("No results found.")], empty)
        if isinstance(chunk, dict):
            chunk_class = normalize_content_class(chunk.get("content_class"))
            if content_class_filter and chunk_class != normalize_content_class(content_class_filter):
                empty = {"query": query, "total": 0, "results": []}
                return ([_text_content("No results found.")], empty)
            if not include_operational and content_class_is_default_hidden(chunk_class):
                empty = {"query": query, "total": 0, "results": []}
                return ([_text_content("No results found.")], empty)
        return await _context(
            chunk_id=chunk_id,
            before=before,
            after=after,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            consumer_scope=consumer_scope,
        )

    # The routes below answer from session records or in groups, and know none of these filters. Rather
    # than leave a filter out, a search that has one is an ordinary search. Only a file asked for by path
    # keeps its timeline, which holds edits that no note names, unless there is a date.
    note_filters = (
        date_from,
        date_to,
        tag,
        importance_min,
        sentiment,
        content_type,
        intent,
        source_filter,
        correction_category,
        content_class_filter,
    )
    has_note_filter = any(value is not None for value in note_filters) or source not in (None, "all")
    allow_special_routes = order == "relevance" and not fan_out and not has_note_filter
    allow_file_route = order == "relevance" and not fan_out and date_from is None and date_to is None
    origin_file_path = file_path if order == "origin" or has_note_filter else None

    if allow_file_route and file_path is not None:
        session_ids: list[str] = []
        if _query_has_regression_signal(query):
            history = await _regression(
                file_path=file_path,
                project=project,
                consumer_scope=consumer_scope,
                omit_empty=True,
                session_ids=session_ids,
            )
            missing = "Could not check the file for regressions."
        else:
            history = await _file_timeline(
                file_path=file_path,
                project=project,
                limit=50,
                consumer_scope=consumer_scope,
                omit_empty=True,
                session_ids=session_ids,
            )
            missing = "Could not read the file's full history."

        if has_note_filter or include_checkpoints or include_operational:
            notes = await _search(
                query=file_path.rsplit("/", 1)[-1],
                project=project,
                content_type=content_type,
                num_results=max_results,
                source=source,
                tag=tag,
                intent=intent,
                importance_min=importance_min,
                date_from=date_from,
                date_to=date_to,
                sentiment=sentiment,
                agent_id=agent_id,
                detail=detail,
                order=order,
                source_filter_like=source_filter,
                correction_category=correction_category,
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
                profile_query_id=profile_query_id,
                profile_scope=profile_scope,
                brainbar_helper_fast_profile=brainbar_helper_fast_profile,
                consumer_scope=consumer_scope,
            )
            if isinstance(history, list) and history and session_ids:
                history.extend(_file_session_details(file_path, session_ids, project, consumer_scope))
        else:
            notes = await _recall(
                file_notes_only=True,
                has_file_history=isinstance(history, list) and bool(history),
                session_ids=session_ids,
                file_path=file_path,
                project=project,
                max_results=max_results,
                include_audit=include_audit,
                agent_id=agent_id,
                consumer_scope=consumer_scope,
                flat_scan=brainbar_helper_fast_profile,
            )
        return _combined_answer(history, notes, missing)

    extracted_file = None if fan_out else _extract_file_path(query)
    if extracted_file:
        if allow_special_routes:
            return await _brain_search(
                query=query,
                project=project,
                consumer=consumer,
                file_path=extracted_file,
                content_type=content_type,
                source=source,
                tag=tag,
                intent=intent,
                importance_min=importance_min,
                date_from=date_from,
                date_to=date_to,
                sentiment=sentiment,
                agent_id=agent_id,
                num_results=num_results,
                order=order,
                max_results=max_results,
                detail=detail,
                source_filter=source_filter,
                correction_category=correction_category,
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
                include_operational=include_operational,
                content_class_filter=content_class_filter,
                profile_query_id=profile_query_id,
                profile_scope=profile_scope,
                brainbar_helper_fast_profile=brainbar_helper_fast_profile,
            )
        if order == "origin":
            origin_file_path = origin_file_path or extracted_file

    if allow_special_routes and _query_signals_current_context(query):
        ctx = await _current_context(hours=24, project=project, consumer_scope=consumer_scope)
        think_result = await _think(
            context=query,
            project=project,
            max_results=max_results,
            include_audit=include_audit,
            agent_id=agent_id,
            consumer_scope=consumer_scope,
            flat_scan=brainbar_helper_fast_profile,
        )
        return _combined_answer(ctx, think_result, "Could not read recent activity.")

    if allow_special_routes and _query_signals_think(query):
        return await _think(
            context=query,
            project=project,
            max_results=max_results,
            include_audit=include_audit,
            agent_id=agent_id,
            consumer_scope=consumer_scope,
            flat_scan=brainbar_helper_fast_profile,
        )

    if allow_special_routes and _query_signals_recall(query):
        return await _recall(
            topic=query,
            project=project,
            max_results=max_results,
            include_audit=include_audit,
            agent_id=agent_id,
            consumer_scope=consumer_scope,
            flat_scan=brainbar_helper_fast_profile,
        )

    effective_source = None if source == "all" else source
    source_file_filter_like = _source_file_like_pattern(origin_file_path)
    with search_profile.measure("expand"), _vector_store_checkout() as store:
        exact_chunk_hit = _exact_chunk_lookup_result(
            query,
            store,
            detail,
            project=project,
            content_type=content_type,
            tag=tag,
            importance_min=importance_min,
            date_from=date_from,
            date_to=date_to,
            source=effective_source,
            intent=intent,
            sentiment=sentiment,
            source_filter=source_filter,
            source_file_filter_like=source_file_filter_like,
            correction_category=correction_category,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
            consumer_scope=consumer_scope,
        )
        if exact_chunk_hit is not None:
            return exact_chunk_hit
        fts_query_override = _expanded_fts_query(query, store)

    if fan_out:
        return await _fan_out_search(
            query=query,
            project=fan_out_project,
            content_type=content_type,
            source=source,
            tag=tag,
            intent=intent,
            importance_min=importance_min,
            date_from=date_from,
            date_to=date_to,
            sentiment=sentiment,
            agent_id=agent_id,
            num_results=num_results,
            detail=detail,
            fts_query_override=fts_query_override,
            source_filter_like=source_filter,
            source_file_filter_like=source_file_filter_like,
            correction_category=correction_category,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
            profile_query_id=profile_query_id,
            profile_scope=profile_scope,
            brainbar_helper_fast_profile=brainbar_helper_fast_profile,
            consumer_scope=consumer_scope,
        )

    # A detected name can add context, but only an explicit entity_id restricts notes.
    # Skip entity routing when additional filters are active.
    has_active_filters = any(
        [
            content_type,
            effective_source,
            tag,
            intent,
            importance_min,
            date_from,
            date_to,
            sentiment,
            source_filter,
            correction_category,
            content_class_filter,
            source_file_filter_like,
        ]
    )
    if has_active_filters:
        detected_entities = []
    else:
        with search_profile.measure("kg"), _vector_store_checkout() as store:
            detected_entities = _detect_entities(query, store)

    card = None
    if detected_entities:
        entity = detected_entities[0]
        with search_profile.measure("kg"), _vector_store_checkout() as store:
            facts = _kg_facts_sql(
                store,
                entity["name"],
                entity_id=entity["id"],
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
            )
        card = _EntityCard(entity["id"], entity["name"], facts)

    return await _search(
        query=query,
        project=project,
        content_type=content_type,
        num_results=num_results,
        source=source,
        tag=tag,
        intent=intent,
        importance_min=importance_min,
        date_from=date_from,
        date_to=date_to,
        sentiment=sentiment,
        detail=detail,
        order=order,
        fts_query_override=fts_query_override,
        source_filter_like=source_filter,
        source_file_filter_like=source_file_filter_like,
        correction_category=correction_category,
        include_checkpoints=include_checkpoints,
        include_audit=include_audit,
        include_operational=include_operational,
        content_class_filter=content_class_filter,
        agent_id=agent_id,
        profile_query_id=profile_query_id,
        profile_scope=profile_scope,
        brainbar_helper_fast_profile=brainbar_helper_fast_profile,
        consumer_scope=consumer_scope,
        card=card,
    )


@dataclass(frozen=True)
class _EntityCard:
    entity_id: str
    name: str
    facts: list[dict] | None  # None indicates a failed fact read, distinct from zero matches.

    def visible_links(self, results: list[dict]) -> set[str]:
        """Only a link to a visible note can support a card without facts."""
        if not results:
            return set()
        ids = [item["chunk_id"] for item in results]
        placeholders = ",".join("?" for _ in ids)
        with search_profile.measure("kg"), _vector_store_checkout() as store:
            rows = store._read_cursor().execute(
                f"SELECT chunk_id FROM kg_entity_chunks WHERE entity_id = ? AND chunk_id IN ({placeholders})",
                [self.entity_id, *ids],
            )
            return {row[0] for row in rows}

    def render(self, structured: dict, detail: str, order: str, *, error: Exception | None = None):
        """Augment the ranked result without starting a second retrieval."""
        reason = structured.get("kg_degrade_reason")
        if error is not None:
            if _is_sqlite_vec_knn_error(error):
                reason = "sqlite_vec_knn"
            elif isinstance(error, (RuntimeError, OSError, MemoryError)):
                reason = "embedding_or_model"
            else:
                reason = type(error).__name__
        elif not reason and structured.get("fallback_reason"):
            reason = "embedding_or_model"

        query = structured["query"]
        if reason:
            _report_kg_degrade(reason)
            if error is not None and not self.facts and reason != "sqlite_vec_knn":
                return _error_result(f"Search error (query='{query[:50]}...'): {error}")
            structured.update(kg_degraded=True, kg_degrade_reason=reason)

        facts = self.facts or []
        structured.update(entity=self.name, facts=facts)
        with search_profile.measure("format"):
            text = format_kg_search(self.name, structured["results"], facts, query, detail=detail)
        if order == "origin":
            structured.update(order=order, order_scope=_ORIGIN_ORDER_SCOPE)
            text += f"\n{_ORIGIN_ORDER_LABEL}"
        if reason:
            text += f"\n⚠ KG search degraded — reason={reason}"
            if error is not None:
                text += " — showing SQL-only results" if self.facts else " — skipping second hybrid search"
        if fallback := structured.get("fallback_reason"):
            text += f"\nSearch mode: FTS fallback ({fallback}); vector embedding was skipped."
        return _ranked_response(text, structured)


_WEAK_MATCH_NOTICE = "No strong match: none of these notes looks like an answer, so it may not be in the memory."
_INCOMPLETE_FILTER_NOTICE = "Results may be incomplete because the nearest notes may not cover every match, so try a narrower tag or date range."


def _ranked_response(text: str, structured: dict):
    if structured.get("weak_match"):
        if (
            not structured["results"]
            or structured.get("facts")
            or structured.get("degraded")
            or structured.get("kg_degraded")
            or structured.get("search_mode") == "fts_fallback"
        ):
            del structured["weak_match"]
        else:
            text += f"\n{_WEAK_MATCH_NOTICE}"
    if structured.get("session_enrichment_degraded"):
        text += "\n⚠ Session context unavailable."
    if notice := structured.get("notice"):
        text += f"\n{notice}"
    return ([_text_content(text)], structured)


def _report_kg_degrade(reason: str) -> None:
    logger.warning("KG hybrid search degraded: reason=%s", reason)
    if not os.environ.get("AXIOM_TOKEN"):
        return
    event = {
        "_type": "kg_degraded",
        "reason": reason,
        "timestamp": _utcnow_iso(),
        "mcp_host": platform.node(),
    }
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, telemetry.emit, "brainlayer-search-degrade", event)
    except Exception:
        pass


async def _fan_out_search(
    *,
    query: str,
    project: str | None,
    content_type: str | None,
    source: str | None,
    tag: str | None,
    intent: str | None,
    importance_min: float | None,
    date_from: str | None,
    date_to: str | None,
    sentiment: str | None,
    agent_id: str | None,
    num_results: int,
    detail: str,
    fts_query_override: str | None,
    source_filter_like: str | None,
    source_file_filter_like: str | None,
    correction_category: str | None,
    include_checkpoints: bool,
    include_audit: bool,
    include_operational: bool,
    content_class_filter: str | None,
    profile_query_id: str | None,
    profile_scope: str,
    brainbar_helper_fast_profile: bool,
    consumer_scope: Any | None,
):
    structured = await run_fan_out(
        search=_search,
        query=query,
        num_results=num_results,
        project=project,
        date_from=date_from,
        tag=tag,
        base_kwargs={
            "fan_out_scope": True,
            "project": project,
            "content_type": content_type,
            "source": source,
            "tag": tag,
            "intent": intent,
            "importance_min": importance_min,
            "date_from": date_from,
            "date_to": date_to,
            "sentiment": sentiment,
            "agent_id": agent_id,
            "detail": detail,
            "fts_query_override": fts_query_override,
            "source_filter_like": source_filter_like,
            "source_file_filter_like": source_file_filter_like,
            "correction_category": correction_category,
            "include_checkpoints": include_checkpoints,
            "include_audit": include_audit,
            "include_operational": include_operational,
            "content_class_filter": content_class_filter,
            "profile_query_id": profile_query_id,
            "profile_scope": profile_scope,
            "brainbar_helper_fast_profile": brainbar_helper_fast_profile,
            "consumer_scope": consumer_scope,
        },
    )
    text = format_search_results(query, structured["results"], structured["total"], detail=detail)
    if structured["degraded"]:
        # Keep the individual scopes in the structured reply, but warn once for the page.
        scopes = structured["degraded_scopes"]
        other = [item for item in scopes if item["reason"] != "incomplete_filter"]
        if other:
            reasons = "; ".join(f"{item['scope']}: {item['reason']}" for item in other)
            text += f"\n\n⚠ Fan-out degraded — {reasons}"
        if len(other) < len(scopes) and (tag or date_from or date_to) and structured["total"] < num_results:
            structured["notice"] = _INCOMPLETE_FILTER_NOTICE
    return _ranked_response(text, structured)


def _escape_like_pattern(value: str) -> str:
    """Escape user text for a literal SQLite LIKE pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _source_file_like_pattern(file_path: str | None) -> str | None:
    if not file_path:
        return None
    return f"%{_escape_like_pattern(file_path)}%"


async def _execute_resume_query_with_retry(store: Any, query: str, params: list[Any]) -> list:
    for attempt in range(_RETRY_MAX_ATTEMPTS):
        try:
            return list(store._read_cursor().execute(query, params))
        except apsw.Error as exc:
            if not _is_sqlite_busy_error(exc) or attempt == _RETRY_MAX_ATTEMPTS - 1:
                raise
            await asyncio.sleep(_retry_delay * (2**attempt))
    return []


async def _brain_resume(session_id: str | None = None, lookback_days: int = 7):
    """Return recent PreCompact checkpoints without polluting default search."""
    try:
        try:
            days = int(lookback_days)
        except (TypeError, ValueError):
            days = 7
        days = max(1, min(days, 90))

        now = datetime.fromisoformat(_utcnow_iso().replace("Z", "+00:00"))
        cutoff = (now - timedelta(days=days)).isoformat()

        where_clauses = [
            "COALESCE(chunk_origin, 'unknown') = ?",
            "(created_at IS NULL OR created_at >= ?)",
            "superseded_by IS NULL",
            "aggregated_into IS NULL",
            "archived_at IS NULL",
        ]
        params: list[Any] = [CHUNK_ORIGIN_PRECOMPACT_CHECKPOINT, cutoff]
        if session_id:
            where_clauses.append("(conversation_id = ? OR content LIKE ? ESCAPE '\\' OR metadata LIKE ? ESCAPE '\\')")
            session_like = f"%{_escape_like_pattern(session_id)}%"
            params.extend([session_id, session_like, session_like])
        params.append(20)

        with _vector_store_checkout() as store:
            if not getattr(store, "_has_chunk_origin", True):
                structured = {"session_id": session_id, "lookback_days": days, "total": 0, "results": []}
                return ([_text_content("No PreCompact checkpoints found.")], structured)

            rows = await _execute_resume_query_with_retry(
                store,
                f"""
                    SELECT id, content, source_file, project, content_type, created_at,
                           source, conversation_id, summary, importance
                    FROM chunks
                    WHERE {" AND ".join(where_clauses)}
                    ORDER BY COALESCE(created_at, '') DESC
                    LIMIT ?
                    """,
                params,
            )

        structured_results = [
            {
                "chunk_id": row[0],
                "content": row[1],
                "source_file": row[2],
                "project": _normalize_project_name(row[3]) or row[3] or "unknown",
                "content_type": row[4],
                "date": row[5][:10] if row[5] else None,
                "source": row[6],
                "session_id": row[7],
                "summary": row[8],
                "importance": row[9],
            }
            for row in rows
        ]
        structured = {
            "session_id": session_id,
            "lookback_days": days,
            "total": len(structured_results),
            "results": structured_results,
        }
        if not structured_results:
            return ([_text_content("No PreCompact checkpoints found.")], structured)

        output_parts = [f"## PreCompact Checkpoints ({len(structured_results)})"]
        for index, item in enumerate(structured_results, start=1):
            header = f"\n### Checkpoint {index}: {item['chunk_id']}"
            if item.get("date"):
                header += f" | {item['date']}"
            if item.get("session_id"):
                header += f" | session: {item['session_id']}"
            output_parts.append(header)
            output_parts.append(item["content"])
        return ([_text_content("\n".join(output_parts))], structured)
    except Exception as exc:
        return _error_result(f"Resume error: {exc}")


def _infer_recall_mode(arguments: dict) -> str:
    """Auto-infer recall mode from provided arguments."""
    if arguments.get("session_id") and not arguments.get("plan_name"):
        return "summary"
    if arguments.get("plan_name"):
        return "plan"
    if arguments.get("days") or arguments.get("limit"):
        return "sessions"
    return "context"


def _smart_detect_mode(query: str | None, mode: str | None) -> str:
    """Detect the best recall mode from query text when mode is not explicit.

    Heuristics:
    - "stats" / "how many" / "count" → stats
    - "context" / "right now" / "working on" → context
    - Capitalized proper-noun pattern (e.g. "BrainLayer", "Noa Example") → entity
    - Default → search
    """
    if mode is not None:
        return mode
    if not query:
        return "context"

    q_lower = query.lower().strip()

    # Stats signals
    if any(sig in q_lower for sig in ("stats", "how many", "count", "statistics", "total chunks")):
        return "stats"

    # Context signals
    if any(sig in q_lower for sig in ("what am i working on", "right now", "current context", "what's active")):
        return "context"

    # Entity signals: query is a short capitalized proper-noun phrase (1-3 words, all start uppercase)
    words = query.strip().split()
    if 1 <= len(words) <= 3 and all(w[0].isupper() for w in words if len(w) > 0):
        # Single-word common English words that aren't entities
        _COMMON_WORDS = frozenset(
            {
                "The",
                "How",
                "What",
                "When",
                "Where",
                "Why",
                "Who",
                "Which",
                "Find",
                "Search",
                "Get",
                "Show",
                "List",
                "Tell",
                "Give",
            }
        )
        if len(words) == 1 and words[0] in _COMMON_WORDS:
            return "search"
        return "entity"

    return "search"


async def _brain_recall(
    mode: str | None = None,
    project: str | None = None,
    consumer: str | None = None,
    hours: int = 24,
    days: int = 7,
    limit: int = 20,
    session_id: str | None = None,
    plan_name: str | None = None,
    # --- Phase 1 additions: search + entity mode params ---
    query: str | None = None,
    file_path: str | None = None,
    chunk_id: str | None = None,
    content_type: str | None = None,
    source: str | None = None,
    tag: str | None = None,
    intent: str | None = None,
    importance_min: float | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sentiment: str | None = None,
    entity_id: str | None = None,
    agent_id: str | None = None,
    num_results: int = 5,
    order: str = "relevance",
    before: int = 3,
    after: int = 3,
    max_results: int = 10,
    detail: str = "compact",
    entity_type: str | None = None,
    # --- T3 filter additions ---
    source_filter: str | None = None,
    correction_category: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: str | None = None,
    fan_out: bool = False,
):
    """Unified recall dispatcher -- routes to session/context/search/entity handlers.

    Phase 1 additions:
    - mode=search: delegates to _brain_search (hybrid semantic + keyword search)
    - mode=entity: delegates to _brain_entity (knowledge graph entity lookup)
    - Smart routing: auto-detects mode from query when mode is not explicit
    """
    # If mode is explicitly one of the new modes, use it directly.
    # If mode is explicitly one of the old modes, use old inference.
    # If mode is None, use smart detection when query is present,
    # otherwise fall back to old _infer_recall_mode.
    if mode in ("search", "entity"):
        resolved_mode = mode
    elif mode is not None:
        # Explicit old mode (context, sessions, operations, plan, summary, stats)
        resolved_mode = mode
    elif query is not None:
        # Smart detection from query text
        resolved_mode = _smart_detect_mode(query, None)
    else:
        # No query, no mode — old inference from other params
        resolved_mode = _infer_recall_mode(
            {
                "session_id": session_id,
                "plan_name": plan_name,
                "days": days if days != 7 else None,
                "limit": limit if limit != 20 else None,
            }
        )

    # Context needs the caller's project before role scoping. _brain_search
    # handles automatic scope for roles that need it.
    context_search = resolved_mode == "search" and chunk_id is not None
    if project is None and resolved_mode != "sessions" and not context_search:
        try:
            from ..scoping import resolve_project_scope

            project = resolve_project_scope()
        except Exception:
            logger.debug("Project auto-scope failed, proceeding without scope")
    requested_project = project
    from ..scoping import resolve_consumer_scope

    consumer_scope = resolve_consumer_scope(
        project=project,
        consumer=consumer,
        source_filter=source_filter,
        include_checkpoints=include_checkpoints,
    )
    project = consumer_scope.project_filter

    # --- New modes: search + entity ---

    if resolved_mode == "search":
        if not query:
            return _error_result("query is required for mode=search")
        return await _brain_search(
            query=query,
            project=requested_project if fan_out or context_search else project,
            consumer=consumer,
            file_path=file_path,
            chunk_id=chunk_id,
            content_type=content_type,
            source=source,
            tag=tag,
            intent=intent,
            importance_min=importance_min,
            date_from=date_from,
            date_to=date_to,
            sentiment=sentiment,
            entity_id=entity_id,
            agent_id=agent_id,
            num_results=num_results,
            order=order,
            before=before,
            after=after,
            max_results=max_results,
            detail=detail,
            source_filter=source_filter,
            correction_category=correction_category,
            include_checkpoints=include_checkpoints,
            include_audit=include_audit,
            include_operational=include_operational,
            content_class_filter=content_class_filter,
            fan_out=fan_out,
        )

    if resolved_mode == "entity":
        if not query:
            return _error_result("query is required for mode=entity")
        from .entity_handler import _brain_entity as _entity_handler

        return await _entity_handler(query=query, entity_type=entity_type, include_audit=include_audit)

    # --- Original modes ---

    if resolved_mode == "context":
        return await _current_context(hours=hours, project=project, consumer_scope=consumer_scope)
    elif resolved_mode == "sessions":
        return await _sessions(
            project=project,
            days=max(1, min(days, 365)),
            limit=max(1, min(limit, 100)),
            consumer_scope=consumer_scope,
        )
    elif resolved_mode == "operations":
        if not session_id:
            return _error_result("session_id required for mode=operations")
        return await _operations(session_id=session_id)
    elif resolved_mode == "plan":
        return await _plan_links(plan_name=plan_name, session_id=session_id, project=project)
    elif resolved_mode == "summary":
        if not session_id:
            return _error_result("session_id required for mode=summary")
        return await _session_summary(session_id=session_id)
    elif resolved_mode == "stats":
        stats_result = await _stats()
        projects_result = await _list_projects()
        merged_text = []
        if isinstance(stats_result, tuple):
            merged_text.extend(stats_result[0])
        else:
            merged_text.extend(stats_result)
        if isinstance(projects_result, list):
            merged_text.extend(projects_result)
        return merged_text
    else:
        return _error_result(f"Unknown recall mode: {resolved_mode}")


async def _search(
    query: str,
    project: str | None = None,
    content_type: str | None = None,
    num_results: int = 5,
    order: str = "relevance",
    source: str | None = None,
    tag: str | None = None,
    intent: str | None = None,
    importance_min: float | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sentiment: str | None = None,
    entity_id: str | None = None,
    agent_id: str | None = None,
    detail: str = "compact",
    fts_query_override: str | None = None,
    # Backward compat: accept old 'format' kwarg
    output_format: str | None = None,
    # --- T3 filter additions ---
    source_filter_like: str | None = None,
    source_file_filter_like: str | None = None,
    correction_category: str | None = None,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    include_operational: bool = False,
    content_class_filter: str | None = None,
    profile_query_id: str | None = None,
    profile_scope: str = "search.mcp",
    brainbar_helper_fast_profile: bool = False,
    consumer_scope: Any | None = None,
    card: _EntityCard | None = None,
    fan_out_scope: bool = False,
):
    """Execute a hybrid search query (semantic + keyword via RRF). Retries on BusyError."""
    fallback_reason = None
    session_enrichment_degraded = False
    incomplete_filter = False
    weak_match = False
    primary_incomplete = False

    def finish(text: str, structured: dict):
        if fan_out_scope and primary_incomplete:
            structured["_primary_incomplete"] = True
        if weak_match:
            structured["weak_match"] = True
        note_returned(structured["results"], fallback=bool(fallback_reason), cut=fallback_reason == "embed_timeout")
        if incomplete_filter and len(structured["results"]) < num_results:
            structured.update(degraded=True, degrade_reason="incomplete_filter", notice=_INCOMPLETE_FILTER_NOTICE)
        if session_enrichment_degraded:
            structured.update(degraded=True, session_enrichment_degraded=True)
        if card:
            linked = set()
            reason = "facts_unavailable" if card.facts is None else None
            try:
                if not card.facts or detail == "full":
                    linked = card.visible_links(structured["results"])
            except apsw.Error as exc:
                reason = "facts_and_links_unavailable" if card.facts is None else type(exc).__name__
            if reason:
                structured.update(kg_degraded=True, kg_degrade_reason=reason)
                if not card.facts and not linked:
                    _report_kg_degrade(reason)
                    text += f"\n⚠ KG search degraded — reason={reason}"
            if detail == "full":
                for item in structured["results"]:
                    if item["chunk_id"] in linked:
                        item["entity"] = card.name
            if card.facts or linked:
                return card.render(structured, detail, order)
        return _ranked_response(text, structured)

    try:
        # Backward compat: old 'format' kwarg overrides 'detail'
        if output_format is not None:
            detail = output_format

        if order not in _VALID_SEARCH_ORDERS:
            return _error_result(f"Invalid order='{order}'. Must be one of: {sorted(_VALID_SEARCH_ORDERS)}")

        if num_results < 1:
            num_results = 5
        elif num_results > 100:
            num_results = 100
        hybrid_n_results = _origin_candidate_count(num_results) if order == "origin" else num_results

        with _vector_store_checkout() as store:
            if not store.has_chunks():
                empty = {"query": query, "total": 0, "results": []}
                return finish("Knowledge base is empty. Run 'brainlayer index' to populate it.", empty)

        normalized_project = _normalize_project_name(project)
        loop = asyncio.get_running_loop()
        embed_started = search_profile.now()
        query_embedding = None
        search_mode = "hybrid"
        embed_timeout_ms = _embed_timeout_ms()
        if not _EMBED_IN_FLIGHT.acquire(blocking=False):
            search_mode = "fts_fallback"
            fallback_reason = "embed_busy"
            search_profile.emit(
                profile_scope,
                "embed",
                profile_query_id,
                search_profile.dur_ms(embed_started),
                error="EmbedBusy",
                fallback="fts_fallback",
            )
        else:
            embed_state = {"started": False, "released": False}
            embed_state_lock = threading.Lock()

            def release_embed_lock_once() -> None:
                should_release = False
                with embed_state_lock:
                    if not embed_state["released"]:
                        embed_state["released"] = True
                        should_release = True
                if should_release:
                    _EMBED_IN_FLIGHT.release()

            def release_if_embed_never_started() -> None:
                should_release = False
                with embed_state_lock:
                    if not embed_state["started"] and not embed_state["released"]:
                        embed_state["released"] = True
                        should_release = True
                if should_release:
                    _EMBED_IN_FLIGHT.release()

            def embed_query_guarded() -> list[float] | None:
                with embed_state_lock:
                    if embed_state["released"]:
                        return None
                    embed_state["started"] = True
                try:
                    return _get_embedding_model().embed_query(query)
                finally:
                    release_embed_lock_once()

            try:
                try:
                    # copy_context is shallow. Give the worker its own profile
                    # so it cannot write into a fallback after a timeout.
                    with search_profile.collect() as encode_stages:
                        embed_future = loop.run_in_executor(None, contextvars.copy_context().run, embed_query_guarded)
                except Exception:
                    release_embed_lock_once()
                    raise
                query_embedding = await asyncio.wait_for(embed_future, timeout=embed_timeout_ms / 1000.0)
            except asyncio.CancelledError:
                release_if_embed_never_started()
                raise
            except asyncio.TimeoutError as exc:
                release_if_embed_never_started()
                search_mode = "fts_fallback"
                fallback_reason = "embed_timeout"
                search_profile.emit(
                    profile_scope,
                    "embed",
                    profile_query_id,
                    search_profile.dur_ms(embed_started),
                    error=exc.__class__.__name__,
                    timeout_ms=embed_timeout_ms,
                    fallback="fts_fallback",
                )
            except Exception as exc:
                release_if_embed_never_started()
                search_mode = "fts_fallback"
                fallback_reason = f"embed_error:{exc.__class__.__name__}"
                search_profile.emit(
                    profile_scope,
                    "embed",
                    profile_query_id,
                    search_profile.dur_ms(embed_started),
                    error=exc.__class__.__name__,
                    fallback="fts_fallback",
                )
            else:
                search_profile.emit(profile_scope, "embed", profile_query_id, search_profile.dur_ms(embed_started))
                if query_embedding is not None:
                    for key in ("device", "presence"):
                        if key in encode_stages:
                            search_profile.observation(key, encode_stages[key])

        if source == "all":
            source_filter = None
        elif source:
            source_filter = source
        else:
            source_filter = (
                None  # AIDEV-NOTE: was "claude_code" — excluded brain_store ("manual") chunks. Default to all sources.
            )

        if entity_id and not source:
            source_filter = None

        # WAL reads can hit lock contention or an FTS constructor schema change
        # while a legacy writer publishes DDL. Retry the latter only once.
        results = None
        hybrid_started = search_profile.now()
        hybrid_error: str | None = None
        schema_change_retried = False
        try:
            for attempt in range(_RETRY_MAX_ATTEMPTS):
                try:
                    with _vector_store_checkout() as store:
                        results = store.hybrid_search(
                            query_embedding=query_embedding,
                            query_text=query,
                            fts_query_override=fts_query_override,
                            n_results=hybrid_n_results,
                            scorer=helper_scorer.get() if order == "relevance" else None,
                            project_filter=normalized_project,
                            content_type_filter=content_type,
                            source_filter=source_filter,
                            tag_filter=tag,
                            intent_filter=intent,
                            importance_min=importance_min,
                            date_from=date_from,
                            date_to=date_to,
                            sentiment_filter=sentiment,
                            entity_id=entity_id,
                            agent_id=agent_id,
                            source_filter_like=source_filter_like,
                            source_file_filter_like=source_file_filter_like,
                            correction_category=correction_category,
                            include_checkpoints=include_checkpoints,
                            include_audit=include_audit,
                            include_operational=include_operational,
                            content_class_filter=content_class_filter,
                            kg_boost=_kg_boost_enabled(),
                            profile_query_id=profile_query_id,
                            profile_scope=profile_scope,
                            brainbar_helper_fast_profile=brainbar_helper_fast_profile,
                            consumer_scope=consumer_scope,
                            warm_rrf=True,
                        )
                    break
                except Exception as e:
                    if (
                        isinstance(e, apsw.SchemaChangeError)
                        and "vtable constructor failed:" in str(e).lower()
                        and not schema_change_retried
                        and attempt < _RETRY_MAX_ATTEMPTS - 1
                    ):
                        schema_change_retried = True
                        logger.warning("Search FTS constructor schema change, retrying once")
                        continue
                    is_lock = isinstance(e, apsw.BusyError) or "locked" in str(e).lower() or "busy" in str(e).lower()
                    if is_lock and attempt < _RETRY_MAX_ATTEMPTS - 1:
                        delay = _retry_delay * (2**attempt)
                        logger.warning(
                            "Search BusyError (attempt %d/%d), retrying in %.2fs",
                            attempt + 1,
                            _RETRY_MAX_ATTEMPTS,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise  # Non-lock error or retries exhausted
        except Exception as exc:
            hybrid_error = exc.__class__.__name__
            raise
        finally:
            fields = {"error": hybrid_error} if hybrid_error else {}
            search_profile.emit(
                profile_scope,
                "hybrid_search",
                profile_query_id,
                search_profile.dur_ms(hybrid_started),
                **fields,
            )

        # Read before enrichment or origin ordering can replace the result dictionary.
        weak_match = results.get("weak_match")
        primary_incomplete = results.get("_primary_incomplete", False)
        incomplete_filter = bool((tag or date_from or date_to) and results.get("degraded"))
        if not results["documents"][0]:
            empty = {"query": query, "total": 0, "results": [], "search_mode": search_mode}
            text = "No results found."
            if fallback_reason:
                empty["fallback_reason"] = fallback_reason
                empty["degraded"] = True
                text = f"No results found. Search mode: FTS fallback ({fallback_reason}); vector embedding was skipped."
            return finish(text, empty)

        # Enrichment writes metadata in place. Publish it only after every read succeeds.
        try:
            with search_profile.measure("session"), _vector_store_checkout() as store:
                enriched = dict(results, metadatas=[[meta.copy() for meta in results["metadatas"][0]]])
                enriched = store.enrich_results_with_session_context(enriched)
        except (apsw.Error, UnicodeDecodeError):
            session_enrichment_degraded = True
        else:
            results = enriched
        if order == "origin":
            results = _sort_hybrid_results_by_origin(results, num_results)

        if detail == "compact":
            structured_results = []
            for cid, doc, meta, dist in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
            ):
                score = 1 - dist if dist is not None else 0
                item = _build_compact_result(
                    {
                        "score": round(score, 4),
                        "chunk_id": cid,
                        "project": _normalize_project_name(meta.get("project")) or meta.get("project", "unknown"),
                        "content": doc,
                        "source_file": meta.get("source_file", "unknown"),
                        "date": meta.get("created_at", "")[:10] if meta.get("created_at") else None,
                        "importance": meta.get("importance"),
                        "summary": meta.get("summary"),
                        "provenance_class": meta.get("provenance_class"),
                        "superseded_by": meta.get("superseded_by"),
                        "tags": [str(t) for t in meta["tags"][:5]]
                        if meta.get("tags") and isinstance(meta["tags"], list)
                        else None,
                    }
                )
                structured_results.append(item)
            structured = {
                "query": query,
                "total": len(structured_results),
                "results": structured_results,
                "search_mode": search_mode,
            }
            if fallback_reason:
                structured["fallback_reason"] = fallback_reason
                structured["degraded"] = True
            if order == "origin":
                structured["order"] = order
                structured["order_scope"] = _ORIGIN_ORDER_SCOPE
            with search_profile.measure("format"):
                formatted_text = format_search_results(
                    query,
                    structured_results,
                    len(structured_results),
                    order=order if order == "origin" else None,
                )
            if search_mode == "fts_fallback":
                formatted_text = (
                    f"{formatted_text}\n\nSearch mode: FTS fallback ({fallback_reason}); vector embedding was skipped."
                )
            return finish(formatted_text, structured)

        format_started = search_profile.now()
        output_parts = [f"## Search Results for: {query}\n"]
        if search_mode == "fts_fallback":
            output_parts.append(f"Search mode: FTS fallback ({fallback_reason}); vector embedding was skipped.")
        if order == "origin":
            output_parts.append(_ORIGIN_ORDER_LABEL)
        structured_results = []

        for i, (cid, doc, meta, dist) in enumerate(
            zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0])
        ):
            score = 1 - dist if dist is not None else 0
            item = {
                "score": round(score, 4),
                "chunk_id": cid,
                "project": _normalize_project_name(meta.get("project")) or meta.get("project", "unknown"),
                "content_type": meta.get("content_type", "unknown"),
                "content": doc,
                "source_file": meta.get("source_file", "unknown"),
            }
            if meta.get("created_at"):
                item["date"] = meta["created_at"][:10] if len(meta.get("created_at", "")) >= 10 else meta["created_at"]
            if meta.get("source") and meta["source"] != "claude_code":
                item["source"] = meta["source"]
            if meta.get("summary"):
                item["summary"] = meta["summary"]
            if meta.get("provenance_class"):
                item["provenance_class"] = meta["provenance_class"]
            if meta.get("superseded_by"):
                item["superseded_by"] = meta["superseded_by"]
            if meta.get("tags") and isinstance(meta["tags"], list):
                item["tags"] = [str(t) for t in meta["tags"][:5]]
            if meta.get("intent"):
                item["intent"] = meta["intent"]
            if meta.get("importance") is not None:
                item["importance"] = meta["importance"]
            if meta.get("session_summary"):
                item["session_summary"] = meta["session_summary"]
            if meta.get("session_outcome"):
                item["session_outcome"] = meta["session_outcome"]
            if meta.get("session_quality") is not None:
                item["session_quality"] = meta["session_quality"]
            structured_results.append(item)

            output_parts.append(f"\n### Result {i + 1} (score: {score:.3f})")
            # full detail exposes the chunk_id so it can be chained into
            # brain_update/brain_expand/brain_supersede/brain_archive.
            output_parts.append(f"- ID: {cid}")
            enrichment_parts = []
            if meta.get("intent"):
                enrichment_parts.append(f"Intent: {meta['intent']}")
            if meta.get("importance") is not None:
                enrichment_parts.append(f"Importance: {meta['importance']:.0f}/10")
            if meta.get("tags") and isinstance(meta["tags"], list):
                enrichment_parts.append(f"Tags: {', '.join(str(t) for t in meta['tags'][:5])}")
            project_display = item["project"]
            if project_display == "unknown" and meta.get("contact_name"):
                project_display = meta["contact_name"]
            header = f"**Project:** {project_display} | **Type:** {meta.get('content_type', 'unknown')}"
            if item.get("date"):
                header += f" | **Date:** {item['date']}"
            if item.get("source"):
                header += f" | **Source:** {item['source']}"
            output_parts.append(header)
            if enrichment_parts:
                output_parts.append(f"**{' | '.join(enrichment_parts)}**")
            if meta.get("summary"):
                output_parts.append(f"> {meta['summary']}")
            if meta.get("session_summary"):
                output_parts.append(f"**Session:** {meta['session_summary'][:200]}")
            output_parts.append(f"**File:** `{meta.get('source_file', 'unknown')}`\n")
            output_parts.append(doc)
            output_parts.append("\n---")

        structured = {
            "query": query,
            "total": len(structured_results),
            "results": structured_results,
            "search_mode": search_mode,
        }
        if fallback_reason:
            structured["fallback_reason"] = fallback_reason
            structured["degraded"] = True
        if order == "origin":
            structured["order"] = order
            structured["order_scope"] = _ORIGIN_ORDER_SCOPE
        search_profile.emit(profile_scope, "format", profile_query_id, search_profile.dur_ms(format_started))
        return finish("\n".join(output_parts), structured)

    except Exception as e:
        note_failed(e, cut=fallback_reason == "embed_timeout")
        if card:
            empty = {"query": query, "total": 0, "results": []}
            if fallback_reason:
                empty.update(search_mode="fts_fallback", fallback_reason=fallback_reason, degraded=True)
            return card.render(empty, detail, order, error=e)
        return _error_result(f"Search error (query='{query[:50]}...'): {str(e)}")


async def _stats():
    """Get knowledge base statistics."""
    try:
        store = _get_rw_vector_store()
        stats = store.get_stats()
        fts5_health = store.check_fts5_health()
        structured = {
            "total_chunks": stats["total_chunks"],
            "projects": stats["projects"],
            "content_types": stats["content_types"],
            "fts5_health": fts5_health,
        }
        output = format_stats(structured)
        output += (
            "\n"
            f"FTS5: {fts5_health['severity']} | chunks={fts5_health['chunk_count']:,} "
            f"| fts={fts5_health['fts_count']:,} | desync={fts5_health['desync_pct']:.2f}%"
        )
        return ([_text_content(output)], structured)
    except Exception as e:
        return _error_result(f"Stats error: {str(e)}")


async def _list_projects() -> list[TextContent]:
    """List all projects."""
    try:
        with _vector_store_checkout() as store:
            stats = store.get_stats()
        if not stats["projects"]:
            return [_text_content("No projects indexed yet.")]
        output = "## Indexed Projects\n\n"
        for proj in sorted(stats["projects"]):
            output += f"- {proj}\n"
        return [_text_content(output)]
    except Exception as e:
        return _error_result(f"Error listing projects: {str(e)}")


async def _context(
    chunk_id: str,
    before: int = 3,
    after: int = 3,
    *,
    include_checkpoints: bool = False,
    include_audit: bool = False,
    consumer_scope: Any | None = None,
) -> list[TextContent]:
    """Get surrounding conversation context for a chunk."""
    try:
        with _vector_store_checkout() as store:
            result = store.get_context(
                chunk_id,
                before=before,
                after=after,
                include_checkpoints=include_checkpoints,
                include_audit=include_audit,
                consumer_scope=consumer_scope,
            )
        if result.get("error"):
            return _error_result(f"Unknown chunk_id '{chunk_id[:20]}...'. Use chunk_id from brainlayer_search results.")
        if not result.get("context"):
            return [_text_content("No context available for this chunk.")]
        chunks = []
        for chunk in result["context"]:
            chunks.append(
                {
                    "chunk_id": chunk.get("id") or chunk.get("chunk_id"),
                    "source_file": chunk.get("source_file"),
                    "project": chunk.get("project"),
                    "content_type": chunk.get("content_type"),
                    "position": chunk.get("position"),
                    "is_target": chunk.get("is_target"),
                    "content": chunk.get("content", ""),
                }
            )
        return [_text_content(format_recalled_context(chunk_id, chunks))]
    except Exception as e:
        return _error_result(f"Context error: {str(e)}")


async def _file_timeline(
    file_path: str,
    project: str | None = None,
    limit: int = 50,
    consumer_scope: Any | None = None,
    *,
    omit_empty: bool = False,
    session_ids: list[str] | None = None,
) -> list[TextContent]:
    """Get interaction timeline for a file."""
    try:
        prefilter_project = _prefilter_project_for_consumer_scope(project, consumer_scope)
        with _vector_store_checkout() as store:
            interactions = store.get_file_timeline(file_path, project=prefilter_project, limit=limit)
        interactions = _filter_rows_for_consumer_scope(interactions, project, consumer_scope)
        if not interactions:
            return [] if omit_empty else [_text_content(f"No interactions found for '{file_path}'.")]
        if session_ids is not None:
            session_ids.extend(row["session_id"] for row in interactions if row.get("session_id"))
        output_parts = [f"## File Timeline: {file_path}\n", f"Found {len(interactions)} interactions:\n"]
        output_parts.append("### File History")
        for i, row in enumerate(interactions):
            ts = row.get("timestamp", "?")
            action = row.get("action", "?")
            session = (row.get("session_id") or "?")[:8]
            proj = row.get("project", "?")
            fp = row.get("file_path", file_path)
            output_parts.append(f"{i + 1}. **{action}** `{fp}` at {ts} (session: {session}, project: {proj})")
        return [_text_content("\n".join(output_parts))]
    except Exception as e:
        note_failed(e)
        return _error_result(f"File timeline error: {str(e)}")


async def _operations(session_id: str) -> list[TextContent]:
    """Get operations for a session."""
    try:
        with _vector_store_checkout() as store:
            ops = store.get_session_operations(session_id)
        if not ops:
            return [_text_content(f"No operations for session '{session_id[:8]}...'.")]
        output_parts = [f"## Operations: {session_id[:8]}...\n", f"Found {len(ops)} operations:\n"]
        for i, op in enumerate(ops):
            outcome = op.get("outcome", "unknown")
            ts = (op.get("started_at") or "?")[:19]
            output_parts.append(
                f"{i + 1}. **{op.get('operation_type', '?')}** -- {op.get('summary') or '?'} [{outcome}] at {ts}"
            )
        return [_text_content("\n".join(output_parts))]
    except Exception as e:
        return _error_result(f"Operations error: {str(e)}")


async def _regression(
    file_path: str,
    project: str | None = None,
    consumer_scope: Any | None = None,
    *,
    omit_empty: bool = False,
    session_ids: list[str] | None = None,
) -> list[TextContent]:
    """Analyze a file for regressions."""
    try:
        prefilter_project = _prefilter_project_for_consumer_scope(project, consumer_scope)
        with _vector_store_checkout() as store:
            result = store.get_file_regression(file_path, project=prefilter_project)
        result = _filter_regression_for_consumer_scope(result, project, consumer_scope)
        if not result["timeline"]:
            return [] if omit_empty else [_text_content(f"No interactions found for '{file_path}'.")]
        if session_ids is not None:
            session_ids.extend(row["session_id"] for row in result["timeline"][-20:] if row.get("session_id"))
        parts = [f"## Regression Analysis: {file_path}\n", f"Timeline: {len(result['timeline'])} interactions\n"]
        parts.append("### File History")
        for row in result["timeline"][-20:]:
            parts.append(f"**{row['action']}** at {row['timestamp']} (session: {(row.get('session_id') or '?')[:8]})")
        if result["last_success"]:
            ls = result["last_success"]
            parts.append(
                f"**Last success:** {ls['timestamp']} (session {(ls['session_id'] or '?')[:8]}, branch {ls.get('branch', '?')})\n"
            )
        else:
            parts.append("**No successful operations found**\n")
        if result["changes_after"]:
            parts.append(f"**Changes after last success:** {len(result['changes_after'])}\n")
            for i, c in enumerate(result["changes_after"][:15]):
                ts = (c["timestamp"] or "?")[:19]
                branch = c.get("branch") or "?"
                parts.append(f"{i + 1}. {c['action']} at {ts} (branch: {branch})")
        return [_text_content("\n".join(parts))]
    except Exception as e:
        note_failed(e)
        return _error_result(f"Regression error: {str(e)}")


async def _plan_links(
    plan_name: str | None = None, session_id: str | None = None, project: str | None = None
) -> list[TextContent]:
    """Query plan-linked sessions."""
    try:
        with _vector_store_checkout() as store:
            if session_id:
                ctx = store.get_session_context(session_id)
            else:
                ctx = None
        if session_id:
            if not ctx:
                return [_text_content(f"No context for session '{session_id[:8]}'.")]
            parts = [
                f"## Session {ctx['session_id'][:8]}\n",
                f"- Branch: {ctx.get('branch') or '?'}",
                f"- PR: #{ctx.get('pr_number') or '?'}",
                f"- Plan: {ctx.get('plan_name') or '(none)'}",
                f"- Phase: {ctx.get('plan_phase') or '(none)'}",
                f"- Story: {ctx.get('story_id') or '(none)'}",
            ]
            return [_text_content("\n".join(parts))]

        with _vector_store_checkout() as store:
            sessions = store.get_sessions_by_plan(plan_name=plan_name, project=project)
            stats = store.get_plan_linking_stats()
        if not sessions:
            msg = f"No sessions linked to plan '{plan_name}'." if plan_name else "No plan-linked sessions found."
            return [_text_content(msg)]

        title = plan_name or "All Plans"
        parts = [f"## Sessions: {title}\n"]
        for s in sessions[:30]:
            sid = (s["session_id"] or "")[:8]
            branch = s.get("branch") or "?"
            pr = f"#{s['pr_number']}" if s.get("pr_number") else ""
            phase = s.get("plan_phase") or ""
            plan = s.get("plan_name") or ""
            started = (s.get("started_at") or "")[:19]
            parts.append(f"- {sid} | {plan}/{phase} | {branch} {pr} | {started}")
        parts.append(f"\nTotal: {stats['linked_sessions']}/{stats['total_sessions']} linked")
        return [_text_content("\n".join(parts))]
    except Exception as e:
        return _error_result(f"Plan links error: {str(e)}")


async def _run_engine(search, flat_scan: bool):
    """Run one blocking engine search, off the event loop unless it reads the in-memory copy.

    That copy serves only the thread that loaded it. The helper answers one request
    at a time on one thread, so there a worker thread would only make this search, and
    the next one, load the whole copy again.
    """
    if not flat_scan:
        return await asyncio.get_running_loop().run_in_executor(None, contextvars.copy_context().run, search)
    try:
        return search()
    except apsw.SchemaChangeError as exc:
        # This thread's reader is long-lived, so it can meet a schema change. _search retries it once too.
        if "vtable constructor failed:" not in str(exc).lower():
            raise
        logger.warning("Search FTS constructor schema change, retrying once")
        return search()


async def _think(
    context: str,
    project: str | None = None,
    max_results: int = 10,
    include_audit: bool = False,
    agent_id: str | None = None,
    consumer_scope: Any | None = None,
    flat_scan: bool = False,
):
    """Execute think -- retrieve relevant memories for current task."""
    try:
        from ..engine import think

        model = _get_embedding_model()

        def _embed(text: str) -> list[float]:
            with search_profile.measure("embed"):
                return model.embed_query(text)

        normalized_project = _normalize_project_name(project)
        prefilter_project = _prefilter_project_for_consumer_scope(normalized_project, consumer_scope)
        with _vector_store_checkout() as store:
            result = await _run_engine(
                lambda: think(
                    context=context,
                    store=store,
                    embed_fn=_embed,
                    project=prefilter_project,
                    max_results=max_results,
                    include_audit=include_audit,
                    agent_id=agent_id,
                    consumer_scope=consumer_scope,
                    warm_rrf=True,
                    flat_scan=flat_scan,
                ),
                flat_scan,
            )
        result = _filter_think_result_for_consumer_scope(result, normalized_project, consumer_scope)
        note_returned([*result.decisions, *result.patterns, *result.bugs, *result.context])
        structured = {
            "query": result.query,
            "total": result.total,
            "decisions": [_memory_to_dict(i) for i in result.decisions],
            "patterns": [_memory_to_dict(i) for i in result.patterns],
            "bugs": [_memory_to_dict(i) for i in result.bugs],
            "context": [_memory_to_dict(i) for i in result.context],
        }
        return ([_text_content(result.format())], structured)
    except Exception as e:
        note_failed(e)
        return _error_result(f"Think error: {str(e)}")


async def _recall(
    file_path: str | None = None,
    topic: str | None = None,
    project: str | None = None,
    max_results: int = 10,
    include_audit: bool = False,
    agent_id: str | None = None,
    consumer_scope: Any | None = None,
    flat_scan: bool = False,
    file_notes_only: bool = False,
    has_file_history: bool = False,
    session_ids: list[str] | None = None,
):
    """Execute recall -- proactive context retrieval."""
    try:
        from ..engine import recall

        model = _get_embedding_model()
        normalized_project = _normalize_project_name(project)
        prefilter_project = _prefilter_project_for_consumer_scope(normalized_project, consumer_scope)

        def _embed(text: str) -> list[float]:
            with search_profile.measure("embed"):
                return model.embed_query(text)

        with _vector_store_checkout() as store:
            result = await _run_engine(
                lambda: recall(
                    file_notes_only=file_notes_only,
                    session_ids=session_ids,
                    store=store,
                    embed_fn=_embed,
                    file_path=file_path,
                    topic=topic,
                    project=prefilter_project,
                    max_results=max_results,
                    include_audit=include_audit,
                    agent_id=agent_id,
                    consumer_scope=consumer_scope,
                    warm_rrf=True,
                    flat_scan=flat_scan,
                ),
                flat_scan,
            )
        result = _filter_recall_result_for_consumer_scope(result, normalized_project, consumer_scope)
        note_returned(result.related_chunks)
        structured = {
            "target": result.target,
            "file_history": [
                {
                    "timestamp": (h.get("timestamp") or "")[:19],
                    "action": h.get("action", ""),
                    "session_id": h.get("session_id", ""),
                    "file_path": h.get("file_path", ""),
                }
                for h in result.file_history
            ],
            "related_chunks": [_memory_to_dict(c) for c in result.related_chunks],
            "session_summaries": [
                {
                    "session_id": s.get("session_id", ""),
                    "branch": s.get("branch", ""),
                    "plan_name": s.get("plan_name", ""),
                    "started_at": (s.get("started_at") or "")[:19],
                }
                for s in result.session_summaries
            ],
        }
        text = result.format()
        if has_file_history and not result.related_chunks:
            empty = "No related notes found."
            text = f"{text}\n\n{empty}" if result.session_summaries else empty
        return ([_text_content(text)], structured)
    except Exception as e:
        note_failed(e)
        return _error_result(f"Recall error: {str(e)}")


async def _sessions(
    project: str | None = None,
    days: int = 7,
    limit: int = 20,
    consumer_scope: Any | None = None,
) -> list[TextContent]:
    """List recent sessions."""
    try:
        from ..engine import format_sessions, sessions

        normalized_project = _normalize_project_name(project)
        prefilter_project = _prefilter_project_for_consumer_scope(normalized_project, consumer_scope)
        with _vector_store_checkout() as store:
            result = sessions(store=store, project=prefilter_project, days=days, limit=limit)
        result = _filter_sessions_for_consumer_scope(result, normalized_project, consumer_scope)
        return [_text_content(format_sessions(result, days=days))]
    except Exception as e:
        return _error_result(f"Sessions error: {str(e)}")


async def _session_summary(session_id: str):
    """Get enriched session summary."""
    try:
        with _vector_store_checkout() as store:
            enrichment = store.get_session_enrichment(session_id)
        if not enrichment:
            return [
                _text_content(
                    f"No saved summary for session '{session_id[:8]}...'. Session enrichment has been retired."
                )
            ]
        parts = [f"## Session Summary: {session_id[:8]}...\n"]
        if enrichment.get("session_summary"):
            parts.append(f"**Summary:** {enrichment['session_summary']}\n")
        if enrichment.get("primary_intent"):
            parts.append(f"**Intent:** {enrichment['primary_intent']}")
        if enrichment.get("outcome"):
            parts.append(f"**Outcome:** {enrichment['outcome']}")
        if enrichment.get("session_quality_score"):
            parts.append(f"**Quality:** {enrichment['session_quality_score']}/10")
        if enrichment.get("complexity_score"):
            parts.append(f"**Complexity:** {enrichment['complexity_score']}/10")
        if enrichment.get("duration_seconds"):
            mins = enrichment["duration_seconds"] // 60
            parts.append(f"**Duration:** {mins} min")
        parts.append(
            f"**Messages:** {enrichment.get('message_count', 0)} (user: {enrichment.get('user_message_count', 0)}, assistant: {enrichment.get('assistant_message_count', 0)})\n"
        )
        if enrichment.get("decisions_made"):
            parts.append("### Decisions")
            for d in enrichment["decisions_made"]:
                if isinstance(d, dict):
                    parts.append(f"- {d.get('decision', '?')} -- *{d.get('rationale', '')}*")
                else:
                    parts.append(f"- {d}")
        if enrichment.get("corrections"):
            parts.append("\n### Corrections")
            for c in enrichment["corrections"]:
                if isinstance(c, dict):
                    parts.append(f"- Wrong: {c.get('what_was_wrong', '?')} -> Wanted: {c.get('what_user_wanted', '?')}")
                else:
                    parts.append(f"- {c}")
        if enrichment.get("learnings"):
            parts.append("\n### Learnings")
            for l in enrichment["learnings"]:
                parts.append(f"- {l}")
        if enrichment.get("mistakes"):
            parts.append("\n### Mistakes")
            for m in enrichment["mistakes"]:
                parts.append(f"- {m}")
        if enrichment.get("what_worked"):
            parts.append(f"\n**What worked:** {enrichment['what_worked']}")
        if enrichment.get("what_failed"):
            parts.append(f"**What failed:** {enrichment['what_failed']}")
        if enrichment.get("topic_tags"):
            parts.append(f"\n**Tags:** {', '.join(enrichment['topic_tags'][:10])}")
        return [_text_content("\n".join(parts))]
    except Exception as e:
        return _error_result(f"Session summary error: {str(e)}")


async def _current_context(hours: int = 24, project: str | None = None, consumer_scope: Any | None = None):
    """Lightweight session awareness."""
    try:
        from ..engine import current_context

        with _vector_store_checkout() as store:
            result = current_context(store=store, hours=hours)
        result = _filter_current_context_for_consumer_scope(result, project, consumer_scope)
        structured = {
            "active_projects": result.active_projects,
            "active_branches": result.active_branches,
            "active_plan": result.active_plan,
            "recent_files": result.recent_files,
            "recent_sessions": [
                {
                    "session_id": s.session_id,
                    "project": s.project,
                    "branch": s.branch,
                    "started_at": s.started_at[:19] if s.started_at else "",
                    "plan_name": s.plan_name,
                }
                for s in result.recent_sessions
            ],
        }
        return ([_text_content(result.format())], structured)
    except Exception as e:
        note_failed(e)
        return _error_result(f"Current context error: {str(e)}")
