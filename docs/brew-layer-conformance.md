# BrainLayer — Robust Brew Layer Conformance

> LLM enrichment is retired. Its feature and run/resume instructions below are historical.
> Existing metadata, local pipelines, and legacy writer-stop checks remain available.
> History: [enrichment retirement](enrichment.md).

> Self-audit of BrainLayer against the cross-layer **Robust Brew Layer Standard**
> (`orchestrator/standards/robust-brew-layer.md`, owner: cmuxlayerClaude).
> Status as of **2026-06-21**, after the M1-clone (`happycampr`) friction sprint;
> §1 and §7 rows re-verified against the code at **1.5.9** (2026-08-20).
> Every ✅ below is verified either on the live M4 dev machine or the M1 clone
> end-to-end install (`brew install --cask brainbar` → working `1.3.0,1`).

## Headline (§0 / §0.1) — two-consumer split

BrainLayer is the standard's reference **two-consumer split**:

- **App / fleet (socket + daemon):** `BrainBarDaemon` serves `brain_search` over the
  **canonical socket `/tmp/brainbar.sock`** for the live BrainBar UI and for
  cross-repo fleet agents. This is the genuinely-needed daemon case (§0).
- **Agents (stdio MCP):** BrainBar on `/tmp/brainbar.sock` via the packaged
  `brainlayer-mcp-stdio-bridge` (preferred) or
  `{"command":"socat","args":["STDIO","UNIX-CONNECT:/tmp/brainbar.sock"]}` —
  the only supported BrainLayer memory transport after Python MCP retirement.

### Write-path invariant (§0.1 hard requirement)

The store runs in **WAL mode**. The concurrency invariant is preserved as follows:

- **Reads** (`brain_search`): served by BrainBar. SQLite WAL permits concurrent readers
  alongside writers. The stdio bridge never opens the database; it passes each call to BrainBar.
- **Agent writes** (`brain_store`): BrainBar commits a note directly, or puts it in the queue
  when it cannot.
- **Watcher writes**: go through the queue, which the `com.brainlayer.drain` job applies.
- SQLite lets one writer in at a time. The others wait (`busy_timeout`) and retry on
  `SQLITE_BUSY`.

So the drain is not the only writer. Before you replace database files, stop every writer:
BrainBar, the watcher, the drain, the hotlane and the scheduled jobs.

This satisfies §0.1: consumers are documented (socket = app/fleet, stdio = agents),
and the write-path invariant is stated.

## Conformance matrix

| § | Class | Status | Evidence |
|---|---|---|---|
| 0 / 0.1 | stdio-preferred / split + write-path invariant documented | ✅ | This doc; BrainBar socket via the stdio bridge; BrainBar writes directly or queues, the drain applies the queue |
| 1 | account-rename self-heal (no interactive sudo) | ⚠️ **partial** | Cask `preflight` self-heals dangling `localaiengine`-tainted Caskroom symlinks (account-agnostic via `start_with?`, user-owned only, no sudo) — **M1-verified**. `brainlayer doctor --read-only` inspects health without the write probe or alarm emission. **Gap:** it has no `--fix`, so the §1 MUST form is still unmet. |
| 2 | sudo-free cask uninstall / upgrade | ✅ | brainbar installs **user** LaunchAgents (`gui/$uid`), no privileged helper → uninstall needs no sudo; `zap` stanza present; caveats document the two genuine sudo edge-cases (root-owned leftover after rename; clone-upgrade heuristic) |
| 3 | tap-add + trust documented | ✅ (shared runbook, orc-owned) | M1 install succeeded → tap trusted; brainbar resolves as `etanhey/layers/brainbar` |
| 4 | venv-python everywhere | ✅ | Daemon resolves the formula venv python via `resolveHomebrewVenvPython` (PR #528) before any bare-python fallback; hooks self-resolve src via `sys.path.insert` + degrade gracefully under `except` guards (never hard-fail on bare `python3`) |
| 5 | headless serve + daemon integrity | ✅ | **5a** canonical `/tmp/brainbar.sock`, zero stale `mcplayer-*` aliases in the bundle. **5b** `BrainBarDaemon` LaunchAgent (`RunAtLoad`/`KeepAlive`) brings the socket up headless. **5c** cask `postflight` re-bootstraps the daemon+UI LaunchAgents on reinstall (PR #525 / cask) — **M1-verified auto-bootstrap, PID assigned, no `setup --launchd` needed**. **5d** daemon is its own executable + LaunchAgent, not a GUI-app child |
| 6 | declared deps + correct cask names + adopt | ✅ | Agent MCP is **stdio** → structurally immune to the socat 3-address footgun; fleet socket access verified **connecting** on M1 (`brain_search` 5 results, no `-32000`) |
| 7 | read-only commands stay read-only | ⚠️ **review** | Action-verbs mutate appropriately (`reconcile-launchd`, `watch`, `wal-checkpoint`, `drain`, `repair-fts`). Default `doctor` runs a database write probe and may emit alarms. Use `doctor --read-only` for inspection. (`serve` no longer exists — the FastAPI daemon was removed.) **Open:** `setup` ("create brainlayer.env…") and `init` (interactive wizard) mutate — but both are the **documented install entrypoints** (formula caveat: "Run setup after install"), not surprise-mutating inspect-verbs. Needs standard-owner ruling on whether documented-`setup`-as-install must be renamed `install`. |

## Remaining work

1. **§1 — `brainlayer doctor --fix` (the one real MUST gap).**
   `brainlayer doctor --read-only` provides a read-only health gate, and the *friction* is functionally fixed
   and M1-verified (cask preflight heals the reinstall case). What is still missing is the healing
   half of the standard's non-interactive CLI:
   detect stale Caskroom artifacts (account-agnostic), `--fix` heals without bare
   sudo (`sudo -n` probe), root-owned → `STOP:` + distinct exit code, idempotent,
   SHOULD scan the sibling manifest (brainbar, karabiner-elements, aldente,
   wispr-flow, codex). The detection logic already exists in the cask preflight and
   would be lifted into `doctor --fix`. **Scoped follow-on; the M1 already works without it.**

2. **§7 — read-only ruling.** Confirm with the standard owner whether `setup`/`init`
   may remain the documented install entrypoints or must move mutation behind an
   explicit `install` subcommand.

Everything else (§0, §2, §3, §4, §5, §6) is conformant and M1-clone-verified.
