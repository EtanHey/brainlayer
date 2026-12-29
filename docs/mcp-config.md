# MCP Configuration for BrainLayer

One MCP server: BrainBar on `/tmp/brainbar.sock`. Agents connect with the
shipped reconnecting `brainlayer-mcp-stdio-bridge` (no Homebrew `socat`
required; GUI hosts like Zed/VS Code/Claude Desktop do not have
`/opt/homebrew/bin` on PATH). `socat STDIO UNIX-CONNECT:/tmp/brainbar.sock`
exits when BrainBar restarts and leaves persistent clients with a closed transport.
The Python `brainlayer-mcp` entrypoint
is deleted — do not wire it.

Prerequisites:

- BrainBar is running and owns `/tmp/brainbar.sock`.
- `brainlayer-mcp-stdio-bridge` is installed at the stable Homebrew opt path (use `/usr/local/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge` on Intel).

Add this to Claude, Cursor, or Gemini MCP settings under `mcpServers`:

```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
    }
  }
}
```

Codex reads TOML. Add this to `~/.codex/config.toml`:

```toml
[mcp_servers.brainlayer]
command = "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
```

Legacy raw-socket form (doctor reports its restart risk; migrate persistent agent clients):

```json
{
  "mcpServers": {
    "brainlayer": {
      "command": "socat",
      "args": ["STDIO", "UNIX-CONNECT:/tmp/brainbar.sock"]
    }
  }
}
```

`brainlayer setup` does this migration by default; `--no-migrate-mcp` turns it off. It
backs up and upgrades owned legacy and raw-socat entries
to the absolute opt-path bridge shown above. Verification executes that same path. Setup refuses migration if the opt bridge is missing or
does not resolve to an executable inside the BrainLayer keg; install it with Homebrew first.
It preserves timeouts, disabled state, unrelated servers, and other environment variables.
For entries converted from socat, it removes `MCPLAYER_BRAINLAYER_FRONT`: socat ignored
that variable, but the bridge would use it to switch the entry from direct BrainBar access
to the mcplayer proxy. The original variable remains in the backup. Existing bridge
entries keep their environment and route. Doctor reports an explicit proxy route as info,
and reports bare, version-pinned or foreign
bridge targets with their resolved paths. Project `.mcp.json`
can override the base Codex config, so those owned files are included. A thread whose
transport has already closed needs a fresh MCP connection or session.

## Testing the MCP Server

1. Test the connection through the bridge:
   ```bash
   brainlayer setup --no-migrate-mcp --verify-mcp
   ```
   This starts the bridge, runs `initialize` and `tools/list`, and makes one real tool call. It prints
   the number of tools, or stops with the error. It leaves your client settings alone. Like every
   `setup` run, it writes the BrainLayer settings file if there is none.

2. In Claude Code, the **core palette** should appear — 5 tools, not all 16:
   - `brain_search` - Search memory by topic
   - `brain_store` - Persist decisions, corrections, learnings
   - `brain_recall` - Session context and stats
   - `brain_expand` - Open one search result in full, with surrounding chunks
   - `expand_palette` - Expose the other 12 tools for this session

   `expand_palette` returns a status and the names of the added tools, not their schemas. After it, `tools/list` on the same connection returns
   all 16 with their full descriptions. Starting the server with `BRAINLAYER_MCP_PROFILE=full` does so
   from the start. A gated tool called before expanding returns an error saying so, except
   `brain_backup_vacuum_into`, which can always be called.

Migrated socat entries retain a non-default UNIX-CONNECT target through `BRAINLAYER_MCP_SOCKET`.
If an existing socket override conflicts with that target, setup skips the entry and doctor names both targets.
