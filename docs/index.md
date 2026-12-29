# BrainLayer

> Persistent memory for AI agents. Search and recall what was said in the conversations it has indexed.

**Your AI agent forgets everything between sessions.** Every architecture decision, every debugging session, every preference you've expressed — gone.

BrainLayer fixes this. It's a **local-first memory layer** that gives any MCP-compatible AI agent the ability to remember, think, and recall across conversations.

## Key Features

- **16 MCP tools** — served by BrainBar on `/tmp/brainbar.sock`; a session boots into a core palette of 5 (`brain_search`, `brain_store`, `brain_recall`, `brain_expand`, `expand_palette`) and `expand_palette` exposes the rest
- **Local-first** — SQLite + sqlite-vec, single file, no Docker. Indexing and search run on your Mac. [What can leave it](https://github.com/EtanHey/brainlayer#what-stays-on-your-mac-and-what-can-leave-it): Drive backups once their jobs are installed and there is Drive access, a copy to an iCloud folder if you set one, update checks, model downloads, telemetry if you set it up, and the notes a search returns to your agent
- **Hybrid search** — semantic vectors + keyword, merged with Reciprocal Rank Fusion
- **Local knowledge graph** — entities, relations, co-occurrence extraction, and person lookup
- **Multi-source** — Claude Code (batch + real-time watcher), Codex CLI, T3 threads, YouTube, manual
- **Works with** — Claude Code, Codex, Cursor, Zed, VS Code, any MCP client on a Mac that runs BrainBar

The 14 old `brainlayer_*` names are still handled by the Python library handlers under
`src/brainlayer/mcp/`, but BrainBar — the agent transport — does not serve them. Use `brain_*`.

## Quick Example

On a new Mac with Homebrew:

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

New sessions are not followed yet: that needs the background jobs, a
[separate step](quickstart.md#background-jobs).

`pip install brainlayer` alone gives you the CLI and the Python library, not the MCP server.

Add to Claude Code (`~/.claude.json`):
```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

BrainBar must be running and owning `/tmp/brainbar.sock`. The bridge ships with the package and
reconnects across BrainBar restarts. The legacy raw-socket form,
`{"command": "socat", "args": ["STDIO", "UNIX-CONNECT:/tmp/brainbar.sock"]}`, exits on restart.
Upgrade owned configs with `brainlayer setup --migrate-mcp` — see
[MCP Config](mcp-config.md).

Your agent now has persistent memory. Ask it:

- *"What approach did I use for auth last month?"* → `brain_search`
- *"Open this result in full"* → `brain_expand`
- *"What was I working on yesterday?"* → `brain_search`, with dates
- *"Remember this for later"* → `brain_store`

## Architecture Overview

```mermaid
graph LR
    A["Claude Code / Cursor / Zed"] -->|MCP| B["BrainBar MCP Server<br/>16 tools"]
    B --> C["Hybrid Search<br/>semantic + keyword (RRF)"]
    C --> D["SQLite + sqlite-vec<br/>single .db file"]

    E["Conversations<br/>Claude Code JSONL / Codex / YouTube"] --> F["Pipeline"]
    F -->|extract → classify → chunk → embed| D
```

LLM enrichment is retired; existing metadata remains readable.
History: [retirement details](enrichment.md).

## Next Steps

- [Quick Start](quickstart.md) — full setup guide
- [MCP Tools Reference](mcp-tools.md) — the tool surface and the core palette
- [Configuration](configuration.md) — environment variables and options
- [Architecture](architecture.md) — how it works under the hood
