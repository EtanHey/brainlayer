# BrainLayer

<!-- mcp-name: io.github.etanhey/brainlayer -->

> Your AI has amnesia. BrainLayer fixes that.

[![PyPI](https://img.shields.io/pypi/v/brainlayer.svg)](https://pypi.org/project/brainlayer/)
[![CI](https://github.com/EtanHey/brainlayer/actions/workflows/ci.yml/badge.svg)](https://github.com/EtanHey/brainlayer/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-16%20tools-green.svg)](https://modelcontextprotocol.io)
[![Tests](https://img.shields.io/badge/tests-Python%20%2B%20Swift-brightgreen.svg)](#testing)
[![Website](https://img.shields.io/badge/site-brainlayer.etanheyman.com-d4956a.svg)](https://brainlayer.etanheyman.com)

Every architecture decision, every debugging session, every preference you've expressed — **gone between sessions.** You repeat yourself constantly. Your agents rediscover bugs they already fixed, and re-make choices the team already reasoned through.

BrainLayer gives any MCP-compatible AI agent persistent memory across conversations — and gives a whole **fleet** of agents a shared organizational memory: what one agent learns (a fix, a decision, what eroded and why) becomes experience the others inherit before they repeat the mistake. One SQLite file. No Docker. Indexing and search run on your Mac.

```text
"What approach did I use for auth last month?"     →  brain_search
"Remember this decision for later"                 →  brain_store
"What was I working on yesterday?"                 →  brain_search (with dates)
"Ingest this meeting transcript"                   →  brain_digest
"What do we know about this person?"               →  brain_get_person
```

## What stays on your Mac, and what can leave it

Indexing, search and the memory store are local. There is no BrainLayer server and no account.
These parts use the network:

| What | What is sent | When |
|------|--------------|------|
| Drive backup of the memory store | A compressed copy of the whole database, to your own Google Drive | Every night, once the background jobs are installed and BrainLayer has Drive access |
| Drive backup of raw sessions | Session files of Claude, Codex, Cursor and [other agent tools](docs/backup-strategy.md#agent-transcripts-which-sessions-are-backed-up) found on the Mac, including files BrainLayer does not index | The same |
| iCloud copy of raw sessions | The same session archive | Only if you set `BRAINLAYER_JSONL_BACKUP_ICLOUD_DIR`. The session backup job copies each archive there first, so this needs no Google sign-in and happens even when Drive fails. If iCloud syncs that folder, the copy leaves the Mac |
| Update check | A request to GitHub for version numbers. No memories | BrainBar does this at launch and every six hours |
| Model download | A request to Hugging Face for the search model. No memories | When a process first loads the model and cannot use the copy on disk. The optional reranker only when you fetch it |
| Telemetry, to Axiom | Counts, timings, versions, fixed status codes, process numbers and a short fixed hash of the Mac's name. No note text | Only if `AXIOM_TOKEN` is set and the `axiom-py` package is there, however it was installed. The watcher sends its first event at start |
| Search results | The text of the notes a search returns | Goes to the agent that asked, which may send it to its model provider |

Commands that fetch something for you, such as YouTube indexing, also use the network.

**The two backups are on in the settings file that `brainlayer setup` writes.** They run only once their
jobs are installed. A Drive upload also needs Drive access, which may already be there: if you use the
Google Drive MCP server, BrainLayer copies its saved sign-in once and does not ask again.
BrainLayer does not encrypt the files itself before it uploads them.

To keep both off, change these two lines in `~/.config/brainlayer/brainlayer.env` from `1` to `0` before
you install the jobs. The first also stops the local database snapshots. The second stops the session
backup to Drive and to the iCloud folder:

```ini
BRAINLAYER_LAUNCHD_BACKUP_DAILY_ENABLED=0
BRAINLAYER_LAUNCHD_JSONL_BACKUP_ENABLED=0
```

## Quick Start

Agents reach BrainLayer through **BrainBar**, its macOS app. On a new Mac with Homebrew, run these in
order:

```bash
brew install etanhey/layers/brainlayer
brainlayer setup
brainlayer bootstrap-db
brainlayer index
brew install --cask etanhey/layers/brainbar
brainlayer brainbar activate
```

They install the CLI and the MCP bridge, write the settings file, create the memory store, index your
Claude Code sessions, install the app that serves MCP, and start it. Leave out `brainlayer index` if
this Mac has no Claude Code sessions: without their folder it stops with an error.

Create the store before BrainBar first starts: `bootstrap-db` never replaces an existing file.
The first `index` downloads the search model. New sessions are not followed yet: that needs the
background jobs, a separate step below.

If you already have BrainLayer MCP entries, `brainlayer setup` backs those files up and moves the old
forms to the bridge. `brainlayer setup --no-migrate-mcp` leaves your client settings alone.

**Without Homebrew,** `pip install brainlayer` gives you the CLI, the Python library and
`brainlayer-mcp-stdio-bridge`. `setup`, `bootstrap-db`, `index` and `search` work. It does not install
or start BrainBar, so agents get no MCP tools from it alone. Once BrainBar runs and owns
`/tmp/brainbar.sock`, the bridge forwards MCP stdio to it.

Registry clients launch the package's `brainlayer` console script with
the fixed `mcp-stdio-bridge` subcommand: `uvx brainlayer==<version> mcp-stdio-bridge`.
Set `BRAINLAYER_MCP_SOCKET` only when BrainBar uses a different socket.

The configs below use the stable Homebrew bridge path. On Intel, replace
`/opt/homebrew/opt/brainlayer` with `/usr/local/opt/brainlayer`.

Add to your MCP config (`~/.claude.json` for Claude Code):

```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

Your agent can now search and store memories. BrainBar must be running and
owning `/tmp/brainbar.sock`; `brainlayer-mcp-stdio-bridge` ships with the package,
reconnects if BrainBar restarts, and uses an absolute path. Raw
`socat` wiring, `{"command": "socat", "args": ["STDIO", "UNIX-CONNECT:/tmp/brainbar.sock"]}`
exits on BrainBar restart and leaves persistent clients disconnected. Use `brainlayer setup --migrate-mcp`
to back up and upgrade owned legacy configs.
See [docs/mcp-config.md](docs/mcp-config.md).

<details>
<summary>Other editors (Cursor, Zed, VS Code)</summary>

**Cursor** (MCP settings):
```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

**Zed** (`settings.json`):
```json
{
  "context_servers": {
    "brainlayer": {
      "command": { "path": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge", "args": [] }
    }
  }
}
```

**VS Code** (`.vscode/mcp.json`):
```json
{
  "servers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

</details>

## Background jobs

This is a separate, optional step, after the Quick Start. `brainlayer setup --launchd` installs all jobs,
the two backups included, so read
[what can leave your Mac](#what-stays-on-your-mac-and-what-can-leave-it) first.

On a new Mac it stops before it installs any job and says `did not provide GOOGLE_API_KEY`. The installer
still checks the settings file for `GOOGLE_API_KEY` or `GOOGLE_GENERATIVE_AI_API_KEY`. The check is kept
for older installs; no current feature needs the key.

If your Google key is in 1Password, give its reference in the same command:

```bash
brainlayer setup --launchd --google-api-key-op-ref 'op://VAULT/ITEM/FIELD'
```

`--target NAME` installs one job instead of all, and does not make this check. To follow new sessions
you need three: `drain`, `watch` and `hotlane`. For example:

```bash
brainlayer setup --launchd --target watch
```

Without the jobs, search, storing notes, the MCP tools and `brainlayer index` work. These do not happen
by themselves: following new sessions (run `brainlayer index` again), adding vectors to notes that agents
store (keyword search still finds them), backups, and maintenance.

## MCP Tools (16)

The agent-facing MCP server is **BrainBar** on `/tmp/brainbar.sock`. It defines 16 tools. In the full
list each one carries [ToolAnnotations](https://modelcontextprotocol.io/specification/2025-03-26/server/tools#annotations),
hints that say which calls only read. The short core list leaves them out.

**Sessions boot into a core palette of 5.** By default `tools/list` returns `brain_search`,
`brain_store`, `brain_recall`, `brain_expand`, and `expand_palette` — with short descriptions, to
keep the boot payload small. To get all 16, call `expand_palette`, then
`tools/list` again on the same connection. `expand_palette` itself returns a status and the names of the
added tools, not their schemas. `BRAINLAYER_MCP_PROFILE=full` on the server gives all 16 from
the start. Calling a gated tool before expanding returns an error that tells you to expand, except for
`brain_backup_vacuum_into`, which always works.

| Tool | Type | Core | What it does |
|------|------|:----:|-------------|
| `brain_search` | read | ● | Semantic + keyword hybrid search across the indexed memories. Lifecycle-aware, MMR-deduped. |
| `brain_store` | write | ● | Persist decisions, corrections, bug causes, learnings. Importance is 5 unless you give one. |
| `brain_recall` | read | ● | Statistics by default, one session's context (needs its `session_id`), or injection events. |
| `brain_expand` | read | ● | Open one search result in full, with the chunks around it. |
| `brain_entity` | read | | Look up a person, project, company, or tool in the knowledge graph and its relations. |
| `brain_get_person` | read | | One person's profile, relations, and linked memories in a single call. |
| `brain_tags` | read | | List tags in use with counts; filter by substring. |
| `brain_digest` | write | | Store a large raw block (transcript, doc, article) as one searchable chunk and link the entities the KG already knows. |
| `brain_update` | write | | Change an existing chunk's importance or tags. Does not edit content. |
| `brain_subscribe` | write | | Subscribe an agent to live notifications for given tags. |
| `brain_unsubscribe` | write | | Remove some or all of an agent's tag subscriptions. |
| `brain_ack` | write | | Acknowledge that an agent processed messages up to a chunk rowid. |
| `brain_backup_vacuum_into` | write | | Write a SQLite backup snapshot (`VACUUM INTO`) to a target path. |
| `brain_maintenance_rebuild_trigram` | write | | Operator-triggered rebuild of the trigram FTS table in lock-aware batches. |
| `brain_supersede` | destructive | | Replace an old memory with a newer one and hide the old. Safety gate on personal data. |
| `brain_archive` | destructive | | Hide a chunk from default search, recoverably. |

### `brain_store` outcomes

`brain_store` answers with an explicit outcome word, so an agent never has to guess whether a write
landed ([#725](https://github.com/EtanHey/brainlayer/pull/725)):

- `STORED`, `DUPLICATE`, `MERGED`, `DEFERRED` — **all four are success. Do not re-store.**
  (`DEFERRED` means the write is queued and *will* be persisted.)
- `REJECTED`, `ERROR` — nothing was stored. These return no `status` field and no `chunk_id`;
  `REJECTED` means the request itself cannot succeed as sent, `ERROR` is worth one retry.

Once a row is committed, the handler can no longer answer `REJECTED` or `ERROR` — a durable write
is never reported as "nothing was stored".

### Tool descriptions on the wire

The rules for agents using BrainLayer live in the tool descriptions, so `tools/list` never drops a
description to fit a transport limit ([#727](https://github.com/EtanHey/brainlayer/pull/727)). When
a response would exceed the frame budget, compaction runs as a ladder: first annotations and
inputSchema prose are dropped, and only if that still does not fit are descriptions *shortened* to
the largest budget that does — each marked `…[truncated]`, with a
`result._meta["brainlayer/descriptionsTruncated"]` notice naming every affected tool. Descriptions
are never removed outright; if even the floor does not fit, the response ships over the limit with
its contract intact and logs why. The shipped palettes are covered by a test that fails if a newly
added tool ever pushes them into truncation.

Legacy `brainlayer_*` names (`brainlayer_search`, `brainlayer_store`, `brainlayer_recall`, and 11
more) are still accepted by the Python library handlers under `src/brainlayer/mcp/`. They are **not**
served by BrainBar, which is the agent transport — new wiring should use the `brain_*` names.

## Architecture

```mermaid
graph LR
    A["Claude Code / Cursor / Zed"] -->|MCP| B["BrainLayer<br/>16 tools"]
    B --> C["Hybrid Search<br/>vector + FTS5"]
    C --> D["SQLite + sqlite-vec<br/>single .db file"]
    B --> KG["Knowledge Graph<br/>entities + relations"]
    KG --> D
    E["JSONL conversations"] --> W["Real-time Watcher<br/>≥30s poll interval"]
    W --> D
    I["BrainBar UI<br/>NSStatusItem + NSPopover"] -->|UDS /tmp/brainbar.sock| BB["BrainBarDaemon<br/>MCP + brain bus"]
    BB -->|MCP socket protocol| B
```

Memory indexing, search, and the local knowledge graph run on-device. For the parts that use the network, see [what can leave your Mac](#what-stays-on-your-mac-and-what-can-leave-it).

| Layer | Implementation |
|-------|---------------|
| **Storage** | SQLite + [sqlite-vec](https://github.com/asg017/sqlite-vec), WAL mode, single `.db` file |
| **Embeddings** | `bge-large-en-v1.5` (1024 dims, CPU/MPS) |
| **Search** | Vector similarity + FTS5, merged with Reciprocal Rank Fusion |
| **Watcher** | Real-time JSONL indexing (≥30s poll interval), 4-layer content filters, offset-persistent |
| **Knowledge Graph** | Entities, relations, co-occurrence extraction, person lookup |

## Why BrainLayer?

| | BrainLayer | Mem0 | Zep/Graphiti | Letta |
|---|:---:|:---:|:---:|:---:|
| **MCP tools** | 16 | 1 | 1 | 0 |
| **Local-first** | SQLite | Cloud-first | Cloud-only | Docker+PG |
| **What it needs** | macOS app for MCP | API key | API key | Docker |
| **Real-time indexing** | ≥30s poll interval | No | No | No |
| **Knowledge lifecycle** | Supersede/archive | Auto-dedup | No | No |
| **Open source** | Apache 2.0 | Apache 2.0 | Source-available | Apache 2.0 |

## BrainBar — macOS Companion

BrainBar is the native Swift app that serves BrainLayer to agents. MCP needs its daemon; the menu bar UI is optional. launchd manages the two processes:

```mermaid
flowchart LR
    UI["BrainBar<br/>LSUIElement UI"] -->|"watch-brain-bus + commands<br/>/tmp/brainbar.sock"| D["BrainBarDaemon<br/>headless MCP server"]
    D -->|"reads + writes"| DB["SQLite WAL<br/>~/.local/share/brainlayer/brainlayer.db"]
    D -->|"helper subprocess IPC"| H["Hybrid search helper"]
```

`BrainBarDaemon` owns the MCP server, `/tmp/brainbar.sock`, its own database writes, the `watch-brain-bus` stream, and helper subprocess lifecycle. `BrainBar` owns only the `NSStatusItem`, transient `NSPopover`, SwiftUI surfaces, hotkey routing, and a reconnecting socket subscriber. Killing the UI does not stop the daemon socket.

```bash
bash brain-bar/build-app.sh
```

The build script builds both `BrainBar` and `BrainBarDaemon`, embeds both binaries in `BrainBar.app`, then installs `com.brainlayer.brainbar.plist` and `com.brainlayer.brainbar-daemon.plist` with `ProcessType=Interactive`. It refuses non-canonical checkouts and dirty trees by default ([#265](https://github.com/EtanHey/brainlayer/pull/265)) and stamps each bundle with `GitCommit`, `GitDescribe`, and `BuildTimeUTC` in `Info.plist` ([#264](https://github.com/EtanHey/brainlayer/pull/264)) so a stale install is diagnosable in seconds.

## Writer Arbitration

Background producers run with `BRAINLAYER_ARBITRATED=1` and append writes to `~/.brainlayer/queue/`; `com.brainlayer.drain.plist` drains that queue every 500ms (sooner, for at most five rounds, while a clean backlog waits). BrainBar also writes to the database: it stores an agent's note directly, or queues it when it cannot. The weekly `com.brainlayer.repair-fts.plist` and a bare `brainlayer repair-fts` only compare the counts of the word-search index. `brainlayer repair-fts COPY.db` rebuilds it in an offline copy. See [docs/arbitration.md](docs/arbitration.md).

## Recent Hardening (2026-04-15 → 2026-05-17)

Historical two-week stability sprint. Every line below traces to a merged PR.
Enrichment work listed here is retired; history: [CHANGELOG](CHANGELOG.md).

**Search recall & dedup**
- FTS recall hardened across Python, Swift BrainBar, and the watcher pipeline ([#263](https://github.com/EtanHey/brainlayer/pull/263)).
- Lexical defense dictionary exports for fragile-token recovery ([#262](https://github.com/EtanHey/brainlayer/pull/262)).
- MMR post-retrieval dedup on `brain_search` ([#242](https://github.com/EtanHey/brainlayer/pull/242)).
- Legacy unique `content_hash` index dropped — was blocking re-enrichment writes ([#245](https://github.com/EtanHey/brainlayer/pull/245)).
- Swift `brain_store` queue fallback so BrainBar can persist when the daemon is mid-restart ([#261](https://github.com/EtanHey/brainlayer/pull/261)).

**BrainBar reliability & UX**
- MenuBarExtra(.window) rewrite with live-state sparklines and full-width hero ([#248](https://github.com/EtanHey/brainlayer/pull/248)).
- Dashboard UX overhaul ([#246](https://github.com/EtanHey/brainlayer/pull/246)).
- MCP `initialize` handshake preserved under backpressure ([#247](https://github.com/EtanHey/brainlayer/pull/247)).
- KG force-sim early-exit + `onAppear` timer reset — kills CPU pegging when the graph tab is idle ([#249](https://github.com/EtanHey/brainlayer/pull/249)).

**Phase B preventive infra (2026-05-01)** — one canonical artifact per environment
- `/post-merge-deploy-check` skill + initial `canonical-deploy-registry.json` ([orchestrator#60](https://github.com/EtanHey/orchestrator/pull/60)) cross-checks GitHub merge metadata, the registry, and the deployed app's `Info.plist` so a merged PR cannot be declared shipped while the local bundle still points at the wrong build.
- Canonical app paths corrected in the deploy registry schema ([orchestrator#58](https://github.com/EtanHey/orchestrator/pull/58)).
- Build-stamp + canonical-build guards land together so future BrainBar bundles carry provenance and refuse silent worktree overwrites ([#264](https://github.com/EtanHey/brainlayer/pull/264), [#265](https://github.com/EtanHey/brainlayer/pull/265)).

**Test gates** — pre-push gate is mandatory before any push to `main`
- Pre-push regression gate ([#257](https://github.com/EtanHey/brainlayer/pull/257)) plus exit-0 fix on the success path ([#260](https://github.com/EtanHey/brainlayer/pull/260)).
- `scripts/run_tests.sh` orchestrator unifies Python + Swift + isolation test runs ([#256](https://github.com/EtanHey/brainlayer/pull/256)).
- Stale-index regression fixture ([#255](https://github.com/EtanHey/brainlayer/pull/255)) and Deepchecks regression harness ([#259](https://github.com/EtanHey/brainlayer/pull/259)).

**Security**
- Every Swift `MCPRouter` tool exposed via BrainBar ships `ToolAnnotations` (cyberMaster H1) ([#253](https://github.com/EtanHey/brainlayer/pull/253)) — 11 tools at the time, 16 today.

**Reliability sprint (2026-05-02)** — [PR #251](https://github.com/EtanHey/brainlayer/pull/251), merged
- Restores the resizable dashboard panel via a floating `NSPanel` (`BrainBarDashboardPanelController`) instead of MenuBarExtra(.window).
- Adds trigram FTS5 (`chunks_fts_trigram`) with a startup-safety guard: synchronous backfill is skipped when the desynced trigram table exceeds 10K chunks, so BrainBar never blocks the live ~360K-chunk database before `/tmp/brainbar.sock` opens.
- KG atlas presentation (importance-based altitude filtering, region backdrops, deterministic seeding) and `AgentActivityMonitor` for live CLI presence on the dashboard.
- Pub/sub plane on `/tmp/brainbar.sock` is explicitly preserved (`brain_subscribe`, `brain_unsubscribe`, `notifications/claude/channel`) — agent MCP is BrainBar; Python keeps library handlers only.

**Phase 5 ship wave (2026-05-17)** — ingest hygiene + KG regression fix
- **Diagnostic + PreCompact noise rejection at ingest** ([#289](https://github.com/EtanHey/brainlayer/pull/289)) — `recursive_mcp_output_reason` now detects BrainLayer-MCP-unavailable diagnostics and PreCompact checkpoint payloads, rejecting them at the watcher / drain / store ingestion heads so tooling failures do not become durable memory. The hybrid reranker *demotes* (not removes) any chunk tagged with precompact/quarantine signals so explicit `include_checkpoints` callers still see them. Pre-push gate: `1995 passed, 9 skipped, 75 deselected, 1 xfailed`. A dry-run-first `scripts/quarantine_noise.py` is available for back-filling existing infra noise — live DB mutation requires explicit `--apply`.
- **Persist digest LLM entities** ([#290](https://github.com/EtanHey/brainlayer/pull/290)) — fixes a KG persistence regression where `brain_digest` silently skipped Gemini entity extraction because `process_chunk` passed `use_llm=llm_caller is not None` and the MCP/CLI path never sets `llm_caller`. Non-seed person entities were never materialized into `kg_entities` / `kg_entity_chunks`. The 2026-04-06 entity-recall recurrence root-caused to this code path. RED-first regression test (`test_digest_content_persists_llm_people_entities_for_lookup`) now guards the fix.
- **Enrichment LaunchAgent recovered** — `com.brainlayer.enrichment` was silently unloaded since 2026-05-15 11:50 IDT (no entity extraction running). Bootstrapped back on 2026-05-17 against the 56K-chunk backfill; throttled by Gemini 503s on flex tier but actively draining (verified via `launchctl list | grep enrichment` returning a live PID).

**June 2026 search & KG hardening** ([#433](https://github.com/EtanHey/brainlayer/pull/433)–[#445](https://github.com/EtanHey/brainlayer/pull/445))
- **Hook failures are now loud** ([#433](https://github.com/EtanHey/brainlayer/pull/433)) — BrainLayer hook DB failures raise clearly instead of silently swallowing errors.
- **Drain hardening** ([#435](https://github.com/EtanHey/brainlayer/pull/435)) — drain is now resilient to DB open locks under writer contention.
- **chunk_origin provenance** ([#436](https://github.com/EtanHey/brainlayer/pull/436), corrected in [#717](https://github.com/EtanHey/brainlayer/pull/717)) — `chunk_origin` is ingest provenance, not the enrichment model. Enrichment records the model in `metadata.enriched_by`; a backfill pass covers existing unknowns from ingest signals only.
- **MMR diversity is now on by default** ([#439](https://github.com/EtanHey/brainlayer/pull/439)) — `brain_search` applies Maximal Marginal Relevance post-retrieval dedup on every hybrid query. There is no opt-out parameter.
- **KG entity dedup tooling** ([#441](https://github.com/EtanHey/brainlayer/pull/441)–[#443](https://github.com/EtanHey/brainlayer/pull/443)) — new path-detector and APSW-safe dedup suggestions for cleaning duplicate KG entities; slash-command reclassify collisions also resolved ([#444](https://github.com/EtanHey/brainlayer/pull/444)).
- **KG boost reconnected to entity FTS** ([#445](https://github.com/EtanHey/brainlayer/pull/445)) — entity-aware ranking is now wired end-to-end through the FTS path.

## Data Sources

| Source | Indexer |
|--------|---------|
| Claude Code | `brainlayer index [DIR]` (JSONL, defaults to `~/.claude/projects/`) |
| Claude Code, Codex, Cursor and Antigravity (real-time) | `brainlayer watch` LaunchAgent (≥30s poll interval, 4-layer filters). It follows all four; `--source DIR` limits it to one folder |
| Codex CLI | `brainlayer ingest-codex` |
| T3 threads | `brainlayer ingest-t3` |
| YouTube | In a source checkout: `pip install '.[youtube]'`, then `python scripts/index_youtube.py VIDEO_URL --project NAME` |
| Manual | `brain_store` / `brain_digest` MCP tools |

`index` takes a source *directory* as a positional argument. Only `watch` has a
`--source` flag.
Claude Desktop, WhatsApp, and Markdown have extractors in `src/brainlayer/pipeline/`
(`extract_claude_desktop.py`, `extract_whatsapp.py`, `extract_markdown.py`) but no CLI subcommand
wired to them yet.

## Enrichment (retired)

LLM chunk and session enrichment is retired. Existing metadata remains readable;
indexing, search, offline evaluation, and the local knowledge graph remain available.
History: [CHANGELOG](CHANGELOG.md); [retirement details](docs/enrichment.md).

Installed hotlane jobs may still require the Google credential gate until the release
re-renders their plists; retain its configuration as described in [Configuration](docs/configuration.md).

## CLI Reference

### Backups

Run `brainlayer backup auth` once to authorize BrainLayer's Drive backups in your browser. It asks for
full access to your Google Drive, and it needs the client file of a Google desktop OAuth app first: put it at
`~/.config/google-drive-mcp/gcp-oauth.keys.json`, or name another path in `BRAINLAYER_DRIVE_CLIENT_PATH`.
If that folder already holds a saved Google Drive MCP sign-in, a backup copies it once and uploads
without asking you again.
The private token lives at `~/.config/brainlayer/drive-tokens.json`; `BRAINLAYER_DRIVE_TOKEN_PATH` overrides it.
BrainBar uses `brainlayer backup auth --status --json` to check and `brainlayer backup auth --json` to authorize.
See [backup retention and recovery](docs/backup-strategy.md) for the local/Drive policy and configuration.

### Commands

| Command | What it does |
|---------|--------------|
| `brainlayer setup` | Create `~/.config/brainlayer/brainlayer.env`, move old MCP entries to the bridge |
| `brainlayer setup --launchd` | The same, and install all launchd agents, backups included. See [Background jobs](#background-jobs) |
| `brainlayer init` | Show what is on this Mac. Writes no settings file |
| `brainlayer bootstrap-db` | Create the memory store on a new install |
| `brainlayer index` | Batch index Claude Code conversations |
| `brainlayer watch` | Real-time watcher (persistent, ≥30s poll interval). It queues what it reads; the drain writes it |
| `brainlayer search "query"` | Semantic + keyword search |
| `brainlayer stats` | Database statistics |
| `brainlayer brain-export` | Brain graph JSON. Needs the `brain` extra |
| `brainlayer export-obsidian` | Export to Obsidian vault |
| `brainlayer dashboard` | Interactive TUI (source checkout only) |

## Testing

```bash
pip install -e ".[dev]"
git config core.hooksPath .githooks
pytest tests/ -m "not integration and not live and not embedding_model"
ruff check src/ && ruff format src/
```

`git config` installs the repo's pre-push hook, once per clone. The marker expression leaves out the tests
that need a real store, a live setup or a real model; `pytest tests/` runs them all, and
`--collect-only -q` counts them. BrainBar's Swift tests run with `swift test` in `brain-bar`.

<details>
<summary>Configuration (environment variables)</summary>

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAINLAYER_DB` | `~/.local/share/brainlayer/brainlayer.db` | Database file path |
| `AXIOM_TOKEN` | (unset) | Axiom telemetry token (optional) |
| `BRAINLAYER_SANITIZE_EXTRA_NAMES` | (empty) | Names for the Python `Sanitizer` helper to redact. Indexed notes and backups keep them |

See [full configuration reference](https://etanhey.github.io/brainlayer/configuration/) for all options.

</details>

<details>
<summary>Optional extras</summary>

| Command | What it adds |
|---------|--------------|
| `pip install "brainlayer[brain]"` | Brain graph visualization + FAISS |
| `pip install "brainlayer[youtube]"` | YouTube transcript indexing |
| `pip install "brainlayer[ast]"` | AST-aware code chunking (tree-sitter) |
| `pip install "brainlayer[kg]"` | GliNER entity extraction (209M params) |
| `pip install "brainlayer[telemetry]"` | The `axiom-py` package for telemetry. It also needs `AXIOM_TOKEN` |
| `pip install "brainlayer[dev]"` | Development: pytest, ruff |

</details>

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for dev setup, testing, and PR guidelines.

## License

The optional [Ettin reranker](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1) is licensed under Apache 2.0 and downloaded separately.

Apache 2.0 — see [LICENSE](LICENSE).

## Part of Golems

BrainLayer is part of the [Golems](https://etanheyman.com) MCP agent ecosystem:

- **[BrainLayer](https://brainlayer.etanheyman.com)** — Persistent memory (this repo)
- **[VoiceLayer](https://voicelayer.etanheyman.com)** — Voice I/O for AI agents
- **[cmuxLayer](https://cmuxlayer.etanheyman.com)** — Terminal orchestration for AI agents

Originally developed as "Zikaron" (Hebrew: memory). Extracted into a standalone project because **every developer deserves persistent AI memory**.
