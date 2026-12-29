# MCP Tools Reference

The agent-facing MCP server is **BrainBar** on `/tmp/brainbar.sock`. It defines **16 tools**
(`brain-bar/Sources/BrainBar/MCPRouter.swift`, `toolDefinitions`).

**A session boots into a core palette of 5**, not all 16: `brain_search`, `brain_store`,
`brain_recall`, `brain_expand`, and `expand_palette` — with short descriptions, so the boot payload
stays small. To get the rest, call `expand_palette`. It returns a status and the names of the added tools, an empty list the second time. Then ask for
`tools/list` again on the same connection: it now returns all 16 with descriptions, input schemas and
ToolAnnotations. `BRAINLAYER_MCP_PROFILE=full` on the server gives the full list from the start. The
short core definitions carry no ToolAnnotations, so treat annotations as hints that may be missing.
Calling a gated tool before expanding returns an error telling you to expand.
`brain_backup_vacuum_into` is the exception: it can be called at any time.

| Tool | Type | Core |
|------|------|:----:|
| `brain_search` | read | ● |
| `brain_store` | write | ● |
| `brain_recall` | read | ● |
| `brain_expand` | read | ● |
| `brain_entity` | read | |
| `brain_get_person` | read | |
| `brain_tags` | read | |
| `brain_digest` | write | |
| `brain_update` | write | |
| `brain_subscribe` | write | |
| `brain_unsubscribe` | write | |
| `brain_ack` | write | |
| `brain_backup_vacuum_into` | write | |
| `brain_maintenance_rebuild_trigram` | write | |
| `brain_supersede` | destructive | |
| `brain_archive` | destructive | |

The per-tool sections below document the main eight. For the remaining eight
(`brain_tags`, `brain_supersede`, `brain_archive`, `brain_subscribe`,
`brain_unsubscribe`, `brain_ack`, `brain_backup_vacuum_into`, `brain_maintenance_rebuild_trigram`),
`MCPRouter.toolDefinitions` carries the authoritative schema and description.

`brain_enrich` is retired and returns an unknown-tool error. Historical enrichment metadata
remains readable; `brain_digest` continues to digest content locally.
History: [retirement details](enrichment.md).

> **Which schema are these tables?** They document the **Python library handlers** under
> `src/brainlayer/mcp/`, whose parameter sets are wider than what BrainBar puts on the wire.
> For what an agent can actually send, `MCPRouter.toolDefinitions` is authoritative. Known
> divergences are called out inline below.

## brain_search

Semantic and keyword search. `query` is always required; the other parameters narrow or change the view.
By default it leaves out archived and replaced notes, and sources that are hidden from normal search.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `query` | string | Yes | Search query (semantic + keyword) |
| `file_path` | string | No | File to get timeline/history for. Python only, together with `query` |
| `chunk_id` | string | No | Chunk ID for surrounding context. Python only, together with `query` |
| `project` | string | No | Filter by project |
| `content_type` | string | No | Filter: `ai_code`, `stack_trace`, `user_message`, etc. |
| `num_results` | integer | No | Max results (default: 5, max: 100) |
| `source` | string | No | Filter: `claude_code`, `whatsapp`, `youtube`, `all` |
| `tag` | string | No | Filter by tag, including historical enrichment tags |
| `intent` | string | No | Filter: `debugging`, `designing`, `implementing`, etc. |
| `importance_min` | integer | No | Minimum importance (1-10) |
| `date_from`, `date_to` | string | No | Only notes created from / up to this day (`2026-12-20`) or time (`2026-12-20T14:30`). Both ends are included: `date_to` covers the whole day, minute, second or part of a second it names. Without a zone it is this Mac's clock; `Z` and `+02:00` work too. Anything else is an error, not an empty answer. |

To open one chunk by its ID alone, use `brain_expand` on BrainBar.

A bench or a test sets `params._meta["brainlayer/unrecorded"]` to JSON `true`, so the [record of agents' questions](configuration.md#record-the-questions-agents-ask) leaves it out; the answer is the same.

**Returns:** Markdown with matched chunks, context, or timeline depending on input.

**Annotations:** `readOnlyHint: true`

---

## brain_store

Persist a memory (idea, decision, learning, mistake, etc.) for future retrieval.

> **On the BrainBar wire** the parameters are `content` (required), `tags`, `importance` (default 5),
> `project` and `caller_model`. BrainBar does not work out a type or an importance from the text.
> Only the Python handler does that, when you leave them out.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `content` | string | Yes | The memory content to store |
| `type` | string | No | Memory type: idea, mistake, decision, learning, issue, todo, bookmark, note, journal (auto-detected if omitted) |
| `project` | string | No | Project to scope the memory |
| `tags` | array[string] | No | Tags for categorization |
| `importance` | integer | No | Importance score 1-10 (auto-detected if omitted) |
| `entity_id` | string | No | Link memory to a KG entity |
| `caller_model` | string | No | BrainBar only; the Python handler ignores it. Your own model ID, self-reported (max 128). Stored as `metadata.model` with `metadata.model_source = "caller_self_reported"` on direct, queued and replayed writes. Blank, control/format characters, `<synthetic>` or secret-shaped values are dropped and the memory is still stored. A non-string or over-long value is `REJECTED`. Never inferred, and unrelated to the enrichment columns. Advertised once the palette is expanded (or under the full profile); the core boot palette accepts it but does not list it, to stay inside the 1600-byte boot budget. |

Issue type supports lifecycle tracking: status (open→in_progress→done→archived), severity (critical/high/medium/low), and code references (file_path, function_name, line_number).

**Returns:** An explicit outcome word plus, on success, the chunk ID and related existing memories.

- `STORED`, `DUPLICATE`, `MERGED`, `DEFERRED` — **all four are success. Do not re-store.**
  `DEFERRED` means the write is queued and will be persisted. When BrainBar replays a repeat, it
  keeps a link from the receipt ID to the existing chunk. Use either ID with `brain_expand`.
  Different tag sets on the same queued note address separate deliveries.
- `REJECTED`, `ERROR` — nothing was stored. Both return **no `status` field and no `chunk_id`**.
  `REJECTED` includes content containing NUL (U+0000). Remove it before sending the note again.
  A busy queue still allows a direct SQLite write. If SQLite cannot take the note, BrainBar waits
  up to two seconds for the append lock. A timeout then means `ERROR` and nothing was kept. Retry once.

Once a row is committed the handler can no longer answer `REJECTED` or `ERROR`, so a durable write is
never reported as "nothing was stored" ([#725](https://github.com/EtanHey/brainlayer/pull/725)).

**Annotations:** write (`readOnlyHint: false`, `destructiveHint: false`)

**Use when:** An agent discovers something worth remembering for future sessions.

---

## brain_recall

Session context, session lists and statistics. For a topic or a date ("what was I working on
yesterday"), use `brain_search` with `date_from` and `date_to`.

> **On the BrainBar wire** the parameters are `mode`, `session_id` and `limit` (default 8, max 100).
> The modes are `stats` (default), `context`, which needs a `session_id`, and `injections`.

In Python, leave `mode` out and the other arguments decide it: `session_id` gives `summary`,
`plan_name` gives `plan`, a changed `days` or `limit` gives `sessions`, and nothing at all gives
`context`. With a `query`, its words decide between `search`, `entity`, `stats` and `context`.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `mode` | string | No | `search`, `entity`, `context`, `sessions`, `operations`, `plan`, `summary`, `stats` |
| `session_id` | string | No | Required for `summary` and `operations` |
| `plan_name` | string | No | For `plan` |
| `query` | string | No | Required for `search` and `entity` |
| `project` | string | No | Filter by project |
| `days` | integer | No | Days back for sessions (default: 7, max: 365) |
| `hours` | integer | No | Hours back for context (default: 24) |
| `limit` | integer | No | Max sessions (default: 20, max: 100) |

**Returns:** Structured summary of recent activity, session list, or session-level analysis.

**Annotations:** `readOnlyHint: true`

**Use when:** Starting a conversation, reviewing sessions, or understanding current state.

---

## brain_digest

Ingest raw content (transcripts, docs, articles, conversation blocks).

> **On the BrainBar wire** the parameters are `content` (required), `project` and `title`. BrainBar
> stores the text as one chunk and links the entities it already knows. It finds names, URLs and code
> references by fixed rules, and keeps names it does not know as candidates on the chunk. It finds no
> relations, sentiment or action items.

The Python handler also looks for relations, sentiment, action items, decisions and questions:

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `content` | string | Yes | Raw content to digest |
| `title` | string | No | Short title that says what the text is |
| `project` | string | No | Project to scope |
| `participants` | array[string] | No | Known participants for entity linking |
| `mode` | string | No | `digest` (default), or `connect`, which proposes links and stores nothing |

There is no `source` parameter. The source is always `digest`.

**Returns:** On BrainBar, counts and content-integrity metadata, no chunk ID and no names. In Python, a digest summary.

**Use when:** Ingesting meeting transcripts, long documents, or conversation logs. Batch 5-10 messages for short chat — don't call per-message.

---

## brain_entity

Look up a known entity in the knowledge graph. Returns entity type, relations, and evidence chunks.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `query` | string | Yes | Entity name or search query |
| `entity_type` | string | No | Filter by type. Python only |
| `action` | string | No | `lookup` (default), or `list`, which lists entities and needs no `query`. Python only |

There is no lookup by entity ID. **On the BrainBar wire** `query` is the only parameter.

**Returns:** Entity details (type, metadata), relations to other entities, and linked chunks.

**Annotations:** `readOnlyHint: true`

**Use when:** Looking up people, projects, or concepts in the knowledge graph.

---

## brain_expand

Expand a chunk_id with N surrounding chunks for full context. Useful when a search result is truncated and you need the surrounding conversation or code.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `chunk_id` | string | Yes | Chunk ID to expand around |
| `before` | integer | No | Number of chunks before it (default: 3) |
| `after` | integer | No | Number of chunks after it (default: 3) |

These are the BrainBar parameters. The Python handler no longer serves `brain_expand` and returns a
deprecation error. In Python, call `brain_search` with both `query` and `chunk_id`, or
`brainlayer_context` with `chunk_id`.

**Returns:** The target chunk plus N preceding and N following chunks in order.

**Annotations:** `readOnlyHint: true`

**Use when:** A search result is a fragment and you need the full surrounding context — e.g., the full function body, the full conversation turn, or the full stack trace.

---

## brain_update

Update, archive, or merge existing memories.

> **On the BrainBar wire, `brain_update` only changes `importance` and `tags`.** It takes
> `chunk_id` (required), `importance`, `tags` — no `action`, no `content`, no `merge_chunk_ids`,
> and it does not edit content. To replace content, store new content with `brain_store`; to hide a
> chunk, use `brain_archive` or `brain_supersede`. The `action`/`merge` form below is the Python
> library handler.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `action` | string | Yes | `update`, `archive`, or `merge` |
| `chunk_id` | string | Yes | Target chunk ID |
| `content` | string | No | New content (re-embeds if changed). For `update` action. |
| `tags` | array[string] | No | New tags. For `update` action. |
| `importance` | integer | No | New importance. For `update` action. |
| `merge_chunk_ids` | array[string] | No | Chunk IDs to archive (kept chunk = `chunk_id`). For `merge` action. |

**Returns:** Confirmation of the action taken.

**Use when:** Preferences change ("actually Sundays work now"), deduplicating similar memories, or soft-deleting outdated information.

---

## brain_get_person

Look up a person by name — returns entity details, recent interactions, preferences, and related memories. Optimized for real-time lookups (~200-500ms).

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `name` | string | Yes | Person's name |
| `context` | string | No | What you want to know, to rank the memories |
| `num_memories` | integer | No | Memories to return (default: 10; BrainBar allows up to 50) |

There is no project filter: the answer can hold memories from every project in the store. All agents
that use the store share it. The `project` filter of `brain_search` narrows a search; it does not
separate agents from each other.

**Returns:** Person entity with metadata, recent chunks, relations, and preferences.

**Use when:** Need quick context about a person before a meeting, during a conversation, or for personalization.

---

## Aliases

Old `brainlayer_*` names are still handled by the **Python library handlers** under
`src/brainlayer/mcp/`. They are **not** served by BrainBar, which is the agent transport — so an
agent connected over `/tmp/brainbar.sock` cannot call them. New wiring should use `brain_*`.

- `brainlayer_search` is the older form of `brain_search`, and `brainlayer_store` of `brain_store`. `brainlayer_store` requires both `content` and `type`.
- `brainlayer_current_context`, `brainlayer_sessions` and `brainlayer_session_summary` match the `context`, `sessions` and `summary` modes of `brain_recall`.
- The others are operations of their own, not other names for a search:

| Name | Input |
|------|-------|
| `brainlayer_context` | `chunk_id` |
| `brainlayer_file_timeline`, `brainlayer_regression` | `file_path` |
| `brainlayer_operations` | `session_id` |
| `brainlayer_plan_links` | `plan_name` or `session_id` |
| `brainlayer_think` | `context` |
| `brainlayer_recall` | `file_path` or `topic` |
| `brainlayer_stats`, `brainlayer_list_projects` | none |
