# Quick Start

## Installation

Agents reach BrainLayer through BrainBar, its macOS app. On a new Mac with Homebrew, run these in order:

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

Create the store before BrainBar first starts, because `bootstrap-db` never replaces an existing file.

Without Homebrew, `pip install brainlayer` gives you the CLI and the Python library. It includes the
MCP bridge but not BrainBar, so agents get no tools from it alone.

### Optional extras

| Command | What it adds |
|---------|--------------|
| `pip install "brainlayer[brain]"` | Brain graph visualization (Leiden + UMAP) |
| `pip install "brainlayer[youtube]"` | YouTube transcript indexing |
| `pip install "brainlayer[ast]"` | AST-aware code chunking (tree-sitter) |
| `pip install "brainlayer[kg]"` | GliNER entity extraction (209M params, EN+HE) |
| `pip install "brainlayer[style]"` | ChromaDB index for style analysis |

## Setup

```bash
brainlayer setup
```

This writes the settings file `~/.config/brainlayer/brainlayer.env`, without plaintext secrets. An
existing file stays as it is. It also looks for old BrainLayer MCP entries in your agents' settings,
backs those files up and moves the entries to the bridge. To leave your client settings alone, run
`brainlayer setup --no-migrate-mcp`.

`brainlayer init` is a short wizard that shows what it finds on this Mac. It writes no settings file
and creates no store.

For existing installed hotlane jobs, retain the 1Password-backed `GOOGLE_API_KEY`
and `BRAINLAYER_REQUIRE_GOOGLE_API_KEY` gate until the release re-renders their plists.
See [Configuration](configuration.md) for the env-run exit-78 compatibility gate.

## Index Your Conversations

On a new install, create the database once. It goes to `~/.local/share/brainlayer/brainlayer.db`:

```bash
brainlayer bootstrap-db
```

`brainlayer index` never creates a database; without one it stops with an error. Then:

```bash
brainlayer index
```

This parses your Claude Code conversations (JSONL files in `~/.claude/projects`, or in the folder you name), classifies content, chunks it, generates embeddings (bge-large-en-v1.5), and stores the result in the SQLite database. Noise and very short messages are left out. The first run downloads the embedding model.

`index` runs once. Run it again to add new sessions, or install the background jobs.

## Background Jobs

This is a separate, optional step, after the database exists. `brainlayer setup --launchd` installs all
launchd agents.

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

The full set includes two nightly backups: the database, and the raw sessions of the agent tools on this
Mac. Both upload to Google Drive when BrainLayer has Drive access, without client-side encryption. That
access may already exist: a saved Google Drive MCP sign-in is copied once. If you set
`BRAINLAYER_JSONL_BACKUP_ICLOUD_DIR`, the session archives also go to that folder, with or without Drive.
To keep all of this off, change `BRAINLAYER_LAUNCHD_BACKUP_DAILY_ENABLED` and
`BRAINLAYER_LAUNCHD_JSONL_BACKUP_ENABLED` from `1` to `0` in `~/.config/brainlayer/brainlayer.env`
before you install the jobs.

## Connect to Your Editor

MCP examples require the Homebrew BrainLayer bridge. On Intel, replace
`/opt/homebrew/opt/brainlayer` with `/usr/local/opt/brainlayer`.

### Claude Code, Cursor, and Gemini

Add to each agent's MCP settings under `mcpServers`:

```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

BrainBar must be running and owning `/tmp/brainbar.sock`. `brainlayer setup --migrate-mcp`
backs up and upgrades owned legacy entries to the bridge. Raw
`socat STDIO UNIX-CONNECT:/tmp/brainbar.sock` exits on restart; doctor reports this risk.

### Codex

Codex reads TOML. Add to `~/.codex/config.toml`:

```toml
[mcp_servers.brainlayer]
command = "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
```

### Zed

Add the same bridge command to `settings.json`:

```json
{
  "context_servers": {
    "brainlayer": {
      "command": {
        "path": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
      }
    }
  }
}
```

### VS Code

Add to `.vscode/mcp.json`:

```json
{
  "servers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

## Enrichment (retired)

LLM chunk and session enrichment is retired. Indexing, `brain_search`, and the local
knowledge graph remain available, and existing metadata remains readable.
History: [retirement details](enrichment.md).

## Verify

```bash
brainlayer stats
brainlayer search "auth"
brainlayer setup --no-migrate-mcp --verify-mcp
```

The first shows what the store holds, the second tests a search, the third tests the MCP connection
through the bridge.

## CLI Reference

| Command | What it does |
|---------|--------------|
| `brainlayer init` | Show what is on this Mac. Writes no settings file |
| `brainlayer bootstrap-db` | Create the database on a new install |
| `brainlayer index` | Index new conversations |
| `brainlayer search "query"` | Semantic + keyword search |
| `brainlayer stats` | Database statistics |
| `brainlayer brain-export` | Generate brain graph JSON. Needs the `brain` extra |
| `brainlayer export-obsidian` | Export to Obsidian vault |
| `brainlayer dashboard` | Interactive TUI dashboard (source checkout only) |
