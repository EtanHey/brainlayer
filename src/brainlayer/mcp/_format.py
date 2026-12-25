"""Beautiful terminal output formatting for MCP tool responses.

Uses Unicode box-drawing characters for clean, professional display.
No ANSI color codes (MCP tool output doesn't support them in Claude Code).
"""

import os

# The canonical brain_store outcome vocabulary, shared by the response text, the
# structured receipt, and the tool description. Both MCP paths (Python here and
# Swift in brain-bar/Sources/BrainBar/Formatters.swift) render the same words so
# an agent can branch on the outcome without knowing which server answered.
#
# MERGED is reachable only on the Python path today: BrainBar deliberately
# writes NULL simhash columns (see BrainDatabase.store), so it has no
# near-duplicate merge to report and its dedupe surfaces as DUPLICATE.
STORE_OUTCOMES = ("stored", "duplicate", "merged", "deferred", "rejected", "error")


def _truncate(text: str, max_len: int = 80) -> str:
    """Truncate text with ellipsis."""
    if not text:
        return ""
    text = text.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "\u2026"


def _pad(text: str, width: int, align: str = "left") -> str:
    """Pad text to width with alignment."""
    text = str(text) if text is not None else ""
    if len(text) > width:
        text = text[: width - 1] + "\u2026"
    if align == "right":
        return text.rjust(width)
    elif align == "center":
        return text.center(width)
    return text.ljust(width)


def _basename(value: str | None) -> str:
    if not value:
        return "unknown"
    normalized = str(value).strip().replace("\\", "/")
    return os.path.basename(normalized) or normalized or "unknown"


def _date_only(value: str | None) -> str:
    if not value:
        return "unknown"
    return str(value)[:10]


def _relation_target(rel: dict) -> str:
    target = rel.get("target")
    if isinstance(target, dict):
        return target.get("name", "")
    return rel.get("target_name") or rel.get("name") or target or ""


def _expired_date(rel: dict) -> str | None:
    raw = rel.get("expired_at") or rel.get("expiredAt")
    return str(raw)[:10] if raw else None


def _append_kv_section(lines: list[str], title: str, values: dict | None, *, skip: set[str] | None = None) -> None:
    if not isinstance(values, dict):
        return
    skip = skip or set()
    items = []
    for key, value in sorted(values.items()):
        if key in skip or value in (None, ""):
            continue
        items.append((key, value))
    if not items:
        return
    lines.extend(["", f"### {title}"])
    for key, value in items[:8]:
        lines.append(f"- {key}: {value}")


def format_search_results(
    query: str,
    results: list[dict],
    total: int,
    detail: str = "compact",
    order: str | None = None,
) -> str:
    """Format search results as labeled-field markdown.

    Each result dict should have: chunk_id, score, project, date, snippet, summary, importance.

    Only detail="full" exposes the chunk_id (as a "- ID:" line) so it can be chained
    into brain_update/brain_expand/brain_supersede/brain_archive. Compact (the default)
    intentionally hides it.
    """
    if total == 0:
        return f'## Search results for "{_truncate(query, 50)}" - 0 of 0 shown\n\nNo results found.'

    include_chunk_id = detail == "full"

    lines = []
    lines.append(f'## Search results for "{_truncate(query, 50)}" - {len(results)} of {total} shown')
    if order:
        if order == "origin":
            lines.append("- Order: origin (earliest among expanded hybrid candidates)")
        else:
            lines.append(f"- Order: {order}")

    for i, r in enumerate(results):
        summary = r.get("summary") or ""
        snippet = r.get("snippet") or r.get("content") or ""
        title = _truncate(summary or snippet or "Untitled result", 100)
        source = _basename(r.get("source_file") or r.get("project"))
        date = _date_only(r.get("date") or r.get("created_at"))
        preview = _truncate(snippet or summary, 200)

        lines.append("")
        lines.append(f"### {i + 1}. {title}")
        chunk_id = r.get("chunk_id")
        if include_chunk_id and chunk_id:
            lines.append(f"- ID: {chunk_id}")
        if r.get("fan_out_provenance"):
            lines.append(f"- Fan-out scopes: {', '.join(r['fan_out_provenance'])}")
        lines.append(f"- Source: {source}")
        lines.append(f"- Date: {date}")
        if detail == "full":
            lines.extend(["- Content:", "", str(r.get("content") or r.get("snippet") or summary)])
        else:
            lines.append(f"- Preview: {preview}")

    return "\n".join(lines)


def format_recalled_context(query: str, chunks: list[dict]) -> str:
    """Format recalled chunk context as labeled markdown."""
    lines = [f'## Recalled context for "{_truncate(query, 80)}"']
    if not chunks:
        lines.extend(["", "No context available."])
        return "\n".join(lines)

    for index, chunk in enumerate(chunks, start=1):
        source = _basename(chunk.get("source_file") or chunk.get("project"))
        content = (chunk.get("content") or chunk.get("snippet") or chunk.get("summary") or "").strip()
        lines.append("")
        lines.append(f"### Chunk {index} - {source}")
        meta_lines = []
        if chunk.get("position") is not None:
            meta_lines.append(f"- Position: {chunk['position']}")
        if chunk.get("content_type"):
            meta_lines.append(f"- Type: {chunk['content_type']}")
        if chunk.get("is_target"):
            meta_lines.append("- Target: yes")
        if meta_lines:
            lines.extend(meta_lines)
            lines.append("")
        if chunk.get("is_target"):
            lines.append(content)
        else:
            lines.append(_truncate(content, 200))
            if len(content) > 200 and chunk.get("chunk_id"):
                lines.append("")
                lines.append(f"Reference: {chunk['chunk_id']}")
    return "\n".join(lines)


def format_store_result(
    chunk_id: str | None,
    superseded: str | None = None,
    queued: bool = False,
    queued_reason: str = "DB_BUSY",
    outcome: str | None = None,
    reason: str | None = None,
) -> str:
    """Render one brain_store outcome so an agent cannot misread it.

    Every rendering states three things, because agents that could not tell a
    fresh write from a suppressed duplicate kept re-storing the same memory:

      (a) the OUTCOME WORD, in caps, first -- branchable without parsing prose;
      (b) the CANONICAL chunk_id the write resolved to, or an explicit
          "no chunk_id" for the outcomes that store nothing;
      (c) the INSTRUCTION -- above all, whether re-storing is right or wrong.

    Args:
        chunk_id: Canonical chunk the call resolved to. None for REJECTED/ERROR.
        superseded: Chunk id replaced by this store, when `supersedes` was used.
        queued: Back-compatible shorthand for outcome="deferred".
        queued_reason: Why the write was deferred (DB_BUSY, INTERACTIVE_PRIORITY, ...).
        outcome: One of STORE_OUTCOMES. Defaults to "stored".
        reason: Human-readable cause, required for REJECTED and ERROR.

    Raises:
        ValueError: On an outcome outside STORE_OUTCOMES. Falling back to
            "Stored" for an unrecognised outcome is exactly the silent
            ambiguity this contract exists to remove.
    """
    if queued and outcome is None:
        outcome = "deferred"
    outcome = outcome or "stored"
    if outcome not in STORE_OUTCOMES:
        raise ValueError(f"unknown store outcome {outcome!r}; expected one of {', '.join(STORE_OUTCOMES)}")

    if outcome == "deferred":
        reason_label = "DB busy" if queued_reason == "DB_BUSY" else queued_reason
        # The prefix stays "STORED (deferred)": Etan retired a bare "DEFERRED:" on
        # 2026-08-09 because it read as failure and agents re-stored on it. The
        # 2026-08-19 ask is satisfied by the explicit WILL-be-stored promise, not
        # by renaming the prefix back. Machines branch on the structured status
        # field, which is "DEFERRED".
        return (
            f"\u2502 \u2714 STORED (deferred): {reason_label} \u2192 {chunk_id} \u2500 durably queued; "
            "the drain persists it automatically \u2500 it WILL be stored under exactly this "
            "chunk_id. Do NOT re-store, do NOT retry, and do NOT save a fallback copy."
        )

    if outcome == "duplicate":
        return (
            f"\u2714 DUPLICATE \u2192 {chunk_id} \u2500 an identical memory was already stored; the "
            f"existing chunk was refreshed, not re-inserted. Do NOT re-store \u2500 reference {chunk_id}."
        )

    if outcome == "merged":
        return (
            f"\u2714 MERGED \u2192 {chunk_id} \u2500 a near-identical memory already existed and your "
            f"content was merged into it. Do NOT re-store \u2500 reference {chunk_id}."
        )

    if outcome == "rejected":
        return (
            f"\u2716 REJECTED: {reason or 'content is not eligible for storage'} \u2500 nothing was "
            "stored and there is no chunk_id. Do NOT retry the same content; rewrite it or drop it."
        )

    if outcome == "error":
        return (
            f"\u2716 ERROR: {reason or 'store failed'} \u2500 the memory was NOT stored and there is "
            "no chunk_id. Retry once; if it repeats, report it \u2500 do NOT save a fallback copy."
        )

    parts = [f"\u2714 STORED \u2192 {chunk_id} \u2500 new memory written"]
    if superseded:
        parts.append(f", superseding {superseded}")
    parts.append(". Nothing further to do.")
    return "".join(parts)


def format_entity_card(entity: dict) -> str:
    """Format entity lookup as a structured card.

    entity dict may have: entity_id, name, profile, relations, memories, etc.
    """
    name = entity.get("name", "Unknown")
    lines = [f"## Entity: {name}"]
    if entity.get("description"):
        lines.extend(["", _truncate(entity.get("description"), 200)])

    _append_kv_section(
        lines,
        "Profile",
        entity.get("profile"),
        skip={"hard_constraints", "preferences", "contact_info", "description"},
    )
    _append_kv_section(lines, "Constraints", entity.get("hard_constraints"))
    _append_kv_section(lines, "Preferences", entity.get("preferences"))
    _append_kv_section(lines, "Contact", entity.get("contact_info"))

    lines.extend(["", "### KG Facts"])
    relations = entity.get("relations", [])
    if relations:
        for rel in relations[:8]:
            if isinstance(rel, dict):
                rtype = rel.get("relation_type", "")
                line = f"- {rtype}: {_relation_target(rel)}"
                if expired := _expired_date(rel):
                    line += f" (expired {expired})"
                lines.append(line)
            else:
                lines.append(f"- {rel}")
    else:
        lines.append("- None")

    lines.extend(["", "### Recent context"])
    memories = entity.get("memories", [])
    if memories:
        for mem in memories[:5]:
            mcontent = _truncate(mem.get("content") or mem.get("summary") or "", 60)
            lines.append(f"- {mcontent}")
    else:
        lines.append("- None")

    lines.extend(["", "### Likely follow-ups"])
    followups = [_relation_target(rel) for rel in relations if isinstance(rel, dict) and _relation_target(rel)]
    lines.extend(f"- {target}" for target in followups[:5])
    if not followups:
        lines.append("- None")
    return "\n".join(lines)


def format_entity_simple(entity: dict) -> str:
    """Format a simple entity lookup result (from _brain_entity)."""
    if not entity:
        return ""

    name = entity.get("name", "Unknown")
    lines = [f"## Entity: {name}"]

    # Description from metadata or entity
    desc = entity.get("description") or ""
    if not desc:
        metadata = entity.get("metadata", {})
        if isinstance(metadata, dict):
            desc = metadata.get("description", "")
    if desc:
        lines.extend(["", _truncate(desc, 200)])

    # Relations from entity_lookup result (filter co_occurs_with)
    lines.extend(["", "### KG Facts"])
    facts = entity.get("facts", [])
    relations = entity.get("relations", [])
    semantic_rels = [r for r in relations if isinstance(r, dict) and r.get("relation_type") != "co_occurs_with"]
    if facts:
        for fact in facts[:10]:
            fact_text = fact.get("fact_text", "") if isinstance(fact, dict) else str(fact)
            frequency = int(fact.get("frequency") or 0) if isinstance(fact, dict) else 0
            suffix = f" (x{frequency})" if frequency > 1 else ""
            if fact_text:
                lines.append(f"- {_truncate(fact_text, 140)}{suffix}")
    if semantic_rels:
        for rel in semantic_rels[:10]:
            rtype = rel.get("relation_type", "related_to")
            line = f"- {rtype}: {_relation_target(rel)}"
            if expired := _expired_date(rel):
                line += f" (expired {expired})"
            lines.append(line)
    if not facts and not semantic_rels:
        lines.append("- None")

    provenance = entity.get("provenance_resolutions")
    if isinstance(provenance, dict) and provenance:
        lines.extend(["", "### Provenance Authority"])
        for attribute, resolution in sorted(provenance.items()):
            if not isinstance(resolution, dict):
                continue
            authoritative = resolution.get("authoritative")
            if isinstance(authoritative, dict):
                value = authoritative.get("value", "")
                provenance_class = authoritative.get("provenance_class", "")
                evidence = authoritative.get("evidence") or authoritative.get("chunk_id") or ""
                parts = ["AUTHORITATIVE"]
                if provenance_class:
                    parts.append(str(provenance_class))
                if evidence:
                    parts.append(str(evidence))
                lines.append(f"- {attribute}: {value} [{' · '.join(parts)}]")
            for superseded in resolution.get("superseded") or []:
                if not isinstance(superseded, dict):
                    continue
                value = superseded.get("value", "")
                provenance_class = superseded.get("provenance_class", "")
                chunk_id = superseded.get("chunk_id", "")
                details = ", ".join(str(part) for part in (provenance_class, chunk_id) if part)
                suffix = f" ({details})" if details else ""
                lines.append(f'  - superseded: "{value}"{suffix} — reversible')
            for pending in resolution.get("pending") or []:
                if not isinstance(pending, dict):
                    continue
                lines.append(
                    f"  - pending-confirm: {pending.get('value', '')} "
                    f"({pending.get('provenance_class', '')}, {pending.get('chunk_id', '')})"
                )

    # Chunks / memories
    lines.extend(["", "### Recent context"])
    chunks = entity.get("chunks", [])
    if chunks:
        for c in chunks[:5]:
            snippet = _truncate(c.get("content", ""), 150)
            lines.append(f"- {snippet}")
    else:
        lines.append("- None")

    lines.extend(["", "### Likely follow-ups"])
    followups = [_relation_target(rel) for rel in semantic_rels if _relation_target(rel)]
    lines.extend(f"- {target}" for target in followups[:5])
    if not followups:
        lines.append("- None")
    return "\n".join(lines)


def format_stats(stats: dict) -> str:
    """Format knowledge base stats."""
    total = stats.get("total_chunks", 0)
    projects = stats.get("projects", [])
    types = stats.get("content_types", [])

    lines = []
    lines.append("\u250c\u2500 BrainLayer Stats")
    lines.append(f"\u2502 Chunks: {total:,}")
    lines.append(f"\u2502 Projects: {', '.join(projects[:12])}{'...' if len(projects) > 12 else ''}")
    lines.append(f"\u2502 Types: {', '.join(types)}")
    lines.append("\u2514\u2500")
    return "\n".join(lines)


def format_digest_result(result: dict) -> str:
    """Format digest/enrich result."""
    mode = result.get("mode", "digest")

    if "attempted" in result:
        attempted = result.get("attempted", 0)
        enriched = result.get("enriched", 0)
        skipped = result.get("skipped", 0)
        failed = result.get("failed", 0)
        lines = [
            "\u250c\u2500 brain_digest (enrich)",
            f"\u2502 Attempted: {attempted}  Enriched: {enriched}  Skipped: {skipped}  Failed: {failed}",
            "\u2514\u2500",
        ]
        return "\n".join(lines)

    # digest / connect mode
    # For connect mode, stats are nested inside result["stats"]
    stats = result.get("stats", {})
    chunks = result.get("chunks_created", stats.get("chunks_created", result.get("chunks", 0)))
    entities = result.get("entities_created", stats.get("entities_found", result.get("entities", 0)))
    relations = result.get("relations_created", stats.get("relations_created", result.get("relations", 0)))

    lines = [
        f"\u250c\u2500 brain_digest ({mode})",
        f"\u2502 Chunks: {chunks}  Entities: {entities}  Relations: {relations}",
    ]

    # Action items - may be nested in "extracted" for connect mode
    extracted = result.get("extracted", {})
    actions = result.get("action_items", extracted.get("action_items", []))
    if actions:
        lines.append(f"\u251c\u2500 Action items ({len(actions)})")
        for a in actions[:5]:
            if isinstance(a, dict):
                lines.append(f"\u2502   \u2022 {_truncate(a.get('description', str(a)), 60)}")
            else:
                lines.append(f"\u2502   \u2022 {_truncate(str(a), 60)}")

    lines.append("\u2514\u2500")
    return "\n".join(lines)


def format_kg_search(
    entity_name: str, results: list[dict], facts: list[dict], query: str, *, detail: str = "compact"
) -> str:
    """Format entity-aware KG hybrid search results."""
    total = len(results)
    lines = [f'## Search results for "{_truncate(query, 50)}" - {total} of {total} shown']

    if facts:
        lines.append("")
        lines.append(f"### KG Facts for {entity_name}")
        for f in facts[:8]:
            src = f.get("source", "")
            rel = f.get("relation", "")
            tgt = f.get("target", "")
            desc = f.get("description", "")
            lines.append(f"- {src} {rel} {tgt}".strip())
            if desc:
                lines.append(f"  - {_truncate(desc, 120)}")

    for i, r in enumerate(results):
        snippet = r.get("snippet") or r.get("content", "")
        summary = r.get("summary") or snippet
        title = _truncate(summary.splitlines()[0] if summary else "Untitled result", 100)
        source = _basename(r.get("source_file") or r.get("project") or "unknown") or "unknown"
        date = _date_only(r.get("date") or r.get("created_at") or "unknown") or "unknown"
        lines.append("")
        lines.append(f"### {i + 1}. {title}")
        lines.append(f"- Source: {source}")
        lines.append(f"- Date: {date}")
        if detail == "full":
            lines.append(f"- ID: {r['chunk_id']}")
            lines.extend(["- Content:", "", r["content"]])
        else:
            lines.append(f"- Preview: {_truncate(snippet or summary, 200)}")
    return "\n".join(lines)
