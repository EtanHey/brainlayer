"""Canonical chunk insert contract.

Every production writer must persist the same required columns. Writer-specific
fields (conversation/position/sender, watcher offsets) stay optional.
Enrichment-only fields are never required at insert time.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .agent_provenance import resolve_source_class
from .chunk_origin import detect_chunk_origin
from .content_class import classify_content_class, normalize_content_class
from .dedupe import DedupeFields, compute_dedupe_fields
from .number_mask import (
    MASKED_FIELDS_KEY,
    mask_for_storage,
    mask_metadata_for_storage,
    mask_tags_for_storage,
    mask_value_for_storage,
    masked_fields,
)

CANONICAL_INSERT_COLUMNS = frozenset(
    {
        "id",
        "content",
        "metadata",
        "source_file",
        "project",
        "content_type",
        "value_type",
        "char_count",
        "source",
        "created_at",
        "chunk_origin",
        "content_hash",
        "ingested_at",
        "seen_count",
        "last_seen_at",
        "content_class",
        "preview_text",
        "brick_id",
        "source_uri",
        "status",
        "dedupe_hash",
        "simhash",
        "simhash_band_0",
        "simhash_band_1",
        "simhash_band_2",
        "simhash_band_3",
    }
)

WRITER_SPECIFIC_COLUMNS = frozenset(
    {
        "conversation_id",
        "position",
        "sender",
        "source_end_offset",
        "source_last_queued_at",
        "source_class",
        "provenance_class",
        "tags",
        "importance",
        "half_life_days",
        "topic_cluster",
    }
)

ENRICHMENT_ONLY_COLUMNS = frozenset(
    {
        "summary",
        "intent",
        "key_facts",
        "resolved_query",
        "resolved_queries",
        "enriched_at",
        "enrich_status",
        "enrichment_model",
        "enrichment_backend",
        "enrichment_version",
        "epistemic_level",
        "version_scope",
        "debt_impact",
        "external_deps",
        "sentiment_label",
        "sentiment_score",
        "sentiment_signals",
        "primary_symbols",
        "raw_entities_json",
        "tag_confidence",
        "summary_v2",
    }
)

# Free text that may name a person's number. Paths, identifiers and hashes stay out.
NUMBER_MASK_COLUMNS = frozenset(
    {
        "content",
        "metadata",
        "tags",
        "summary",
        "summary_v2",
        "preview_text",
        "intent",
        "key_facts",
        "resolved_query",
        "resolved_queries",
        "primary_symbols",
        "raw_entities_json",
    }
)

_ISO_CANDIDATE_COLUMNS = (
    "created_at",
    "last_seen_at",
    "archived_at",
    "enriched_at",
    "valid_from",
    "invalid_at",
    "sys_period_start",
    "sys_period_end",
)


def _now_iso(now: datetime | None = None) -> str:
    stamp = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _preview_text(values: Mapping[str, Any]) -> str:
    summary = str(values.get("summary") or "").strip()
    content = str(values.get("content") or "").strip()
    source = summary or content
    return source.replace("\n", " ").replace("\r", " ").replace("\t", " ")[:220]


def _json_text(value: Any, *, default: str = "{}") -> str:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    text = str(value)
    return text if text else default


_SURROGATE = re.compile(r"[\ud800-\udfff]")


def sqlite_text(content: str) -> str:
    """SQLite TEXT cannot bind an unpaired JSON surrogate. Keep its visible escape."""
    if not content.isascii() and _SURROGATE.search(content):
        return content.encode("utf-8", "backslashreplace").decode("utf-8")
    return content


def canonical_content_hash(content: str) -> str:
    """The one content_hash contract: sha256 over the whitespace-stripped content.

    Repair (e) census found four schemes live in this column at once (64-char
    sha256, a 32-char scheme, 16-char truncations, and 52k rows with none).
    Rows hashed under different schemes can never group as duplicates even when
    byte-identical, which is why duplicates accrued faster than write-time
    dedupe removed them. Every writer routed through this module now emits one
    scheme, and a caller-supplied hash never overrides it.
    """
    return hashlib.sha256(str(content).strip().encode("utf-8", "surrogatepass")).hexdigest()


_LOOKUP_KEYS = ("dedupe_hash", "simhash", *(f"simhash_band_{i}" for i in range(4)))

# Back-compat alias for existing internal callers.
_content_hash = canonical_content_hash


def _table_columns(conn: Any, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in rows}


def scrub_chunk_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Scrub stored text before deriving hashes, previews or merge inputs.

    JSON fields are decoded/normalized before scanning so escaped credentials
    and mapping keys cannot bypass the at-rest policy. Quarantine remains
    metadata only. Already-scrubbed callers retain their findings.

    Labelled personal numbers are masked here when that setting is on, except in
    fields the caller lists under ``numbers_masked``. The result lists every field
    done so far, so the next pass over the same row skips them.
    """
    from .pipeline.cloud_scrub import normalize_json_strings
    from .pipeline.secret_scrub import merge_scrub_metadata, scrub_for_storage

    clean = dict(values)
    numbers_done = set(clean.pop(MASKED_FIELDS_KEY, None) or ())
    identity_fields = {"id", "brick_id", "conversation_id", "superseded_by", "aggregated_into"}
    findings: dict[str, Any] = {}
    body_findings: dict[str, Any] = {}
    for key, value in clean.items():
        structured = isinstance(value, (dict, list, tuple))
        if structured:
            value = json.dumps(value, ensure_ascii=False)
        if not isinstance(value, str):
            continue
        if key != "content" and key not in identity_fields:
            value = normalize_json_strings(value)
        text, found = scrub_for_storage(value, numbers=False)
        if key in identity_fields and text != value:
            raise ValueError("chunk identifier requires redaction; refusing to change identity")
        if key in NUMBER_MASK_COLUMNS and key not in numbers_done:
            masks = {
                "content": mask_for_storage,
                "metadata": mask_metadata_for_storage,
                "tags": mask_tags_for_storage,
            }
            text = masks.get(key, mask_value_for_storage)(text)
        clean[key] = json.loads(text) if structured else text
        # Quarantine count describes the body, not keys/derived placeholders.
        findings = merge_scrub_metadata(
            findings, {k: v for k, v in found.items() if k != "secret_scrub_quarantine_count"}
        )
        if key == "content":
            body_findings = found
    if findings or body_findings:
        metadata = clean.get("metadata")
        if metadata is None:
            metadata = {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except ValueError:
                metadata = {"value": metadata}
        if not isinstance(metadata, dict):
            metadata = {"value": metadata}
        if clean.get("content") == values.get("content") and (
            "secret_scrub_quarantine_count" in metadata or "secret_scrub_redactions" in metadata
        ):
            body_findings.pop("secret_scrub_quarantine_count", None)
        clean["metadata"] = merge_scrub_metadata(merge_scrub_metadata(metadata, findings), body_findings)
    if clean.get("content") != values.get("content"):
        clean["char_count"] = len(str(clean.get("content") or ""))
        # Caller-supplied dedupe fields describe the pre-scrub text. Recompute.
        for key in _LOOKUP_KEYS:
            clean.pop(key, None)
    return {**clean, **masked_fields(*sorted(numbers_done | (NUMBER_MASK_COLUMNS & clean.keys())))}


def prepare_canonical_insert(
    values: Mapping[str, Any],
    *,
    now: datetime | None = None,
    columns: Iterable[str] | None = None,
    ingested_at: int | None = None,
) -> dict[str, Any]:
    """Fill required insert columns. Does not write."""
    from .timestamp_iso import normalize_timestamp

    values = scrub_chunk_values(values)
    values.pop(MASKED_FIELDS_KEY, None)
    content = str(values.get("content") or "")
    if not content.strip():
        raise ValueError("content must be non-empty")
    chunk_id = str(values.get("id") or "").strip()
    if not chunk_id:
        raise ValueError("id is required")

    created_at = normalize_timestamp(values.get("created_at")) or _now_iso(now)
    last_seen_at = normalize_timestamp(values.get("last_seen_at")) or created_at
    source_file = values.get("source_file") or "unknown"
    source = values.get("source") or "unknown"
    tags = values.get("tags")
    content_class = normalize_content_class(values.get("content_class"))
    if values.get("content_class") in (None, ""):
        content_class = classify_content_class(
            content,
            content_type=values.get("content_type"),
            tags=tags,
            source=source,
            source_file=str(source_file),
            project=values.get("project"),
        )
    if (
        values.get("dedupe_hash") is not None
        and values.get("simhash") is not None
        and values.get("simhash_band_0") is not None
        and values.get("simhash_band_1") is not None
        and values.get("simhash_band_2") is not None
        and values.get("simhash_band_3") is not None
    ):
        fields = DedupeFields(
            dedupe_hash=str(values["dedupe_hash"]),
            simhash=str(values["simhash"]),
            bands=(
                str(values["simhash_band_0"]),
                str(values["simhash_band_1"]),
                str(values["simhash_band_2"]),
                str(values["simhash_band_3"]),
            ),
        )
    else:
        fields = compute_dedupe_fields(content, created_at)
    resolved_origin = detect_chunk_origin(content, values.get("chunk_origin"))
    source_class = resolve_source_class(
        str(source_file),
        supplied_source_class=values.get("source_class"),
        provenance_class=values.get("provenance_class"),
        source=str(source) if source is not None else None,
    )
    epoch = int(ingested_at if ingested_at is not None else time.time())
    if values.get("ingested_at") is not None:
        try:
            epoch = int(float(values["ingested_at"]))
        except (TypeError, ValueError):
            epoch = int(time.time())

    prepared: dict[str, Any] = dict(values)
    prepared.update(
        {
            "id": chunk_id,
            "content": content,
            "metadata": _json_text(values.get("metadata")),
            "source_file": source_file,
            "project": values.get("project"),
            "content_type": values.get("content_type") or "note",
            "value_type": values.get("value_type") or "high",
            "char_count": int(values.get("char_count") or len(content)),
            "source": source,
            "created_at": created_at,
            "chunk_origin": resolved_origin,
            "content_hash": canonical_content_hash(content),
            "ingested_at": epoch,
            "seen_count": int(values.get("seen_count") or 1),
            "last_seen_at": last_seen_at,
            "content_class": content_class,
            "preview_text": str(values.get("preview_text") or "").strip() or _preview_text(values),
            "brick_id": values.get("brick_id") or chunk_id,
            "source_uri": values.get("source_uri") or source_file,
            "status": values.get("status") or "active",
            "dedupe_hash": fields.dedupe_hash if values.get("dedupe_hash") is None else values["dedupe_hash"],
            "simhash": fields.simhash if values.get("simhash") is None else values["simhash"],
            "simhash_band_0": fields.bands[0] if values.get("simhash_band_0") is None else values["simhash_band_0"],
            "simhash_band_1": fields.bands[1] if values.get("simhash_band_1") is None else values["simhash_band_1"],
            "simhash_band_2": fields.bands[2] if values.get("simhash_band_2") is None else values["simhash_band_2"],
            "simhash_band_3": fields.bands[3] if values.get("simhash_band_3") is None else values["simhash_band_3"],
        }
    )
    if source_class is not None:
        prepared["source_class"] = source_class
    if prepared.get("tags") is not None and not isinstance(prepared["tags"], str):
        prepared["tags"] = json.dumps(prepared["tags"])
    if "valid_from" not in prepared or prepared.get("valid_from") in (None, ""):
        prepared["valid_from"] = created_at
    if "sys_period_start" not in prepared or prepared.get("sys_period_start") in (None, ""):
        prepared["sys_period_start"] = _now_iso(now)
    if "sys_period_end" not in prepared or prepared.get("sys_period_end") in (None, ""):
        prepared["sys_period_end"] = "9999-12-31T23:59:59.999999Z"
    for column in _ISO_CANDIDATE_COLUMNS:
        if column in prepared and prepared[column] not in (None, ""):
            prepared[column] = normalize_timestamp(prepared[column]) or prepared[column]
    if columns is not None:
        allowed = set(columns)
        prepared = {key: value for key, value in prepared.items() if key in allowed}
    return prepared


def insert_canonical_chunk(
    conn: Any,
    values: Mapping[str, Any],
    *,
    on_conflict: str = "ignore",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Insert a scrubbed chunk; hashes and dedupe fields describe stored text.

    Tokens of the same provider collapse to the same placeholder, so dedupe
    treats otherwise identical scrubbed memories as the same content. Existing
    unsanitized rows are not rewritten by this go-forward boundary.
    """
    columns = _table_columns(conn, "chunks")
    row = prepare_canonical_insert(values, now=now, columns=columns)
    if row.get("aggregated_into") is not None:
        # Never an original, so never a match. Without lookup keys it stays out of
        # their indexes, and a common text costs the same however often it is said.
        # Only here, where the row is stored with that column: upsert_chunks leaves it out.
        row.update(dict.fromkeys(row.keys() & {"content_hash", *_LOOKUP_KEYS}))
    names = [key for key in row if key in columns]
    placeholders = ", ".join("?" for _ in names)
    column_sql = ", ".join(names)
    if on_conflict == "ignore":
        sql = f"INSERT OR IGNORE INTO chunks ({column_sql}) VALUES ({placeholders})"
    else:
        sql = f"INSERT INTO chunks ({column_sql}) VALUES ({placeholders})"
    conn.execute(sql, [row[name] for name in names])
    return row
