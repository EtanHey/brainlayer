# Configuration

BrainLayer uses one shell-compatible config file as the local source of truth:

```text
~/.config/brainlayer/brainlayer.env
```

Launchd templates source this file through `brainlayer-env-run.sh` before they
exec their service command. API keys stay out of rendered LaunchAgent plists.

## Environment Variables

### Core

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAINLAYER_DB` | `~/.local/share/brainlayer/brainlayer.db` | Database file path. Set to override the default location. |

### Automatic entity cards

Create `~/.config/brainlayer/entity-cards-off` to hide automatic entity cards starting with the next prompt. Remove it to restore them.
`BRAINLAYER_ENTITY_CARDS=on` or `off` overrides the file. Keyword snippets and reminders stay unchanged.
Detection and linked chunk lookup still run at the same cost to record what would have appeared.
`~/.local/share/brainlayer/entity-card-events.jsonl` (override with `BRAINLAYER_ENTITY_CARD_LOG`) grows without rotation.
It records time, session ID, prompt hash, switch state, and entity and chunk IDs only, with no prompt or card text.

### Launchd environment

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAINLAYER_SYSTEM_ENABLED` | `1` | Global launchd gate. Set to `0`/`false`/`off` to disable launchd-managed BrainLayer jobs. |
| `BRAINLAYER_ENV_FILE` | `~/.config/brainlayer/brainlayer.env` | Override the config file sourced by launchd templates. |
| `BRAINLAYER_DISABLED_SLEEP_SECONDS` | `3600` | Sleep duration for disabled KeepAlive jobs to avoid restart loops. Use `0` in tests. |
| `BRAINLAYER_SUPERVISOR_SOCKET` | unset | Opt in to owner-only Unix component control for health/watchdog checks; leave unset until consolidated installer migration. |
| `BRAINLAYER_SUPERVISOR_READY_GRACE_S` | `90` | Export for `install.sh consolidate`: readiness, service-exit and custody waits use this integer budget (10–900 seconds; invalid values abort). Exit waits retain two extra seconds. Polls remain 0.1 seconds, with progress on stderr about every 10 seconds; readiness timeout still rolls back. |
| `BRAINLAYER_PAUSE_SENTINEL` | existing `pause.sentinel` | Override the shared hold path for standalone watchdog adapters; explicit health-check configuration takes precedence. |

Control defaults to `~/.local/share/brainlayer/supervisor/control.sock`; the environment override is resolved identically by supervisor and adapters. Read-only health never connects to control. Healing with unavailable or malformed control returns a critical `supervisor_control_unavailable` result, preserves badge/canary checks, and records failed heals. Mutations wait for the advertised component exit grace plus five seconds.
The staged supervisor uses a 15-second shutdown cap; its future plist must allow at least 25 seconds.

In-place reconciliation requires `StartCalendarInterval` to be present in both maintenance plists.
It accepts a dictionary or a nonempty list of dictionaries. Each entry must contain only integer
`Hour` (0–23) and `Minute` (0–59). Invalid schedules stop reconciliation and journal replay before
either can publish a plist. The packaged maintenance template requires a single daily 14:00 schedule.

On every successful migrated result, including recovery and same-keg reruns, `install.sh consolidate`
refreshes existing supervisor script copies in
`~/.local/lib/brainlayer` from the package, preserving each copy's mode. It reports
old/new SHA-256 prefixes for refreshed copies and custody refusals. Unchanged and
missing copies are silent; all results are saved in `script-copy-refresh.json`
in that directory. Refresh errors are reported under the `script-copy-refresh`
job alert without changing the migration's result, and the next consolidate retries.
Refresh runs once after migration returns its final successful outcome, outside
the daemon restart window. That restart runs through a `brainlayer-env-run.sh`
the preflight has already proved byte-identical to the package; other refreshed
copies apply from their next job start. Failed migrations, restart
fallbacks and explicit rollback never refresh. The shared environment runner and calendar helpers retain their
strict byte-identity and 0755 preflight checks. Unrendered payloads are refused.
The refresh does not create absent scripts. Consolidation still creates its
required environment, calendar and launcher helpers on first installation.
Symlinks, hard links, non-regular files and files owned by another user are refused.
`brainlayer doctor` reports when a copy differs from the installed package.
Missing-count comparisons accept ticks at least 240 seconds apart. A slow healthy hotlane during big ingest can still look stalled when arrivals outrun embeddings; net counts alone cannot distinguish overload from a wedge.

### Doctor

Use `brainlayer doctor --read-only` for inspection without the database write
probe or alarm emission. It still reports diagnostic warnings and failures and
exits nonzero for fatal findings. The database diagnostics use one locked SQLite
read snapshot through the Unix VFS and keep scratch tables in memory. On a live
WAL database the snapshot includes committed WAL transactions. Run doctor as the
database owner without sudo. It requires readable WAL sidecars and does not
create them. If SQLite cannot open a snapshot under
these constraints, doctor leaves the DB metrics unset and continues with the
other diagnostics. `read_only_db_unmeasured` makes the exit status nonzero.
In `--json` output, `roundtrip_latency_seconds` is `null` and the
`roundtrip_vector_probe_skipped` issue records `reason: read_only`. Plain
output also reports that the probe was skipped.

Without `--read-only`, doctor runs the store-to-hybrid vector probe and emits
alarms for eligible findings. With queued work, a flat 10-second sample of the
drained count warns. Doctor reports stalls using the drain's five-minute
heartbeat and progress gates. Watcher polls describe intake activity.

### Enrichment (retired)

LLM chunk and session enrichment is retired. Provider, backend, model, concurrency,
and rate controls are no longer activation instructions.
History: [retirement details](enrichment.md).

### Google credential compatibility gate

Older installed hotlane plists can still set `BRAINLAYER_REQUIRE_GOOGLE_API_KEY=1`.
The installed `brainlayer-env-run.sh` then exits **78** before exec if neither a
`GOOGLE_API_KEY`/`GOOGLE_GENERATIVE_AI_API_KEY` value nor a Google key declaration
in the env file is present. Keep the 1Password-backed `GOOGLE_API_KEY` configuration,
the require-key flag, and this exit-78 gate until the release re-renders the installed
hotlane plists. Retirement alone does not authorize deleting or bypassing them.

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | empty | Retained Google key configuration for the installed-hotlane compatibility gate. Prefer a 1Password `op read` reference. |
| `BRAINLAYER_REQUIRE_GOOGLE_API_KEY` | `0` in env-run | When an installed plist sets `1`, require Google key configuration before executing its command. |

### Launchd Toggles

Each install-managed plist in `scripts/launchd/` sources the config file and
checks its own `BRAINLAYER_LAUNCHD_*_ENABLED` gate before exec.

| Variable | Default | Controls |
|----------|---------|----------|
| `BRAINLAYER_LAUNCHD_HOTLANE_ENABLED` | `1` | Gates `com.brainlayer.hotlane-brainbar`. |
| `BRAINLAYER_LAUNCHD_DECAY_ENABLED` | `1` | `com.brainlayer.decay` |
| `BRAINLAYER_LAUNCHD_DRAIN_ENABLED` | `1` | `com.brainlayer.drain` |
| `BRAINLAYER_LAUNCHD_WATCH_ENABLED` | `1` | `com.brainlayer.watch` |
| `BRAINLAYER_LAUNCHD_INDEX_ENABLED` | `1` | `com.brainlayer.index` |
| `BRAINLAYER_LAUNCHD_BACKUP_DAILY_ENABLED` | `1` | `com.brainlayer.backup-daily` |
| `BRAINLAYER_LAUNCHD_JSONL_BACKUP_ENABLED` | `1` | `com.brainlayer.jsonl-backup` |
| `BRAINLAYER_LAUNCHD_MAINTENANCE_NIGHTLY_ENABLED` | `1` | `com.brainlayer.maintenance-nightly` |
| `BRAINLAYER_LAUNCHD_MAINTENANCE_WEEKLY_ENABLED` | `1` | `com.brainlayer.maintenance-weekly` |
| `BRAINLAYER_LAUNCHD_REPAIR_FTS_ENABLED` | `1` | `com.brainlayer.repair-fts` |
| `BRAINLAYER_LAUNCHD_WAL_CHECKPOINT_ENABLED` | `1` | `com.brainlayer.wal-checkpoint` |

### Hotlane CPU budget

On macOS the hotlane sets its own CPU nice value to 20, without changing disk I/O policy.
`BRAINLAYER_HOTLANE_THREADS` caps torch and BLAS threads (default 1 on Apple M1, 2 otherwise).
`BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD` sets the one-minute load ceiling (default twice the performance-core count).
The scheduled index checks this ceiling before embedding each batch. It saves its place and
checks later files when busy, allowing one batch every five minutes under sustained high load.
Unknown load or `hotlane.pause` beside the database prevents even that batch. Batches with all
vectors present still record sightings. The job rechecks until its work deadline and returns
75 for load only if it consumed nothing. In the `INDEX_VECTORS` line, `current` counts exact text matches
with a vector and `watcher_current` counts the watcher subset. Divide by `checked` for
the share of inspected inputs, including any deferred batch. The interactive index is unchanged.

`BRAINLAYER_HOTLANE_BACKLOG_FLOOR_SECONDS` (default 300) requests a backlog batch after
continuous high load. A load dip resets that timer. The existing escape also remains: no more
than 300 seconds since the last backlog turn, regardless of load. Longer floor overrides are
clamped to 300; shorter overrides run more often. `BRAINLAYER_HOTLANE_BACKLOG_MAX_WAIT_SECONDS`
remains the fallback setting when FLOOR_SECONDS is unset.

At forced turns, at most once per `BRAINLAYER_HOTLANE_BACKLOG_COUNT_INTERVAL_SECONDS`
(default 900), the daemon measures active unvectored chunks through the rowid index, read-only.
After `BRAINLAYER_HOTLANE_BACKLOG_STALL_SECONDS` (default 900) without falling below the window minimum, forced turns
run consecutive normal batches for `BRAINLAYER_HOTLANE_BACKLOG_BUDGET_SECONDS` (default 120).
This mode persists until the queue empties. Each batch keeps the same nice/thread settings;
extra batches suppress hot work and preserve store-queue backpressure. Queue depths are rechecked
between batches; growth of the durable high-priority queue yields the remaining burst. The daemon checks the
pause marker between batches, stops on no progress, and admits another batch only while its
last measured duration fits the remaining budget. An in-flight batch can overrun if it slows down.
Any exception while counting is logged; the normal forced batch still runs.
A daemon restart resets the in-memory window minimum and stall clock.
A `hotlane.pause` file beside the resolved database also pauses backlog embedding; removing it resumes work.
The pause marker overrides minimum duty completely.
Hot embedding continues during these pauses unless store-queue backpressure suppresses it.
Fresh CPU evidence reports the next forced-batch time in the machine-load health note.
Startup records the applied settings in `hotlane-budget.json`
beside that database and in the log.

The daemon also writes `hotlane-cpu.json` beside the resolved database. It records a rolling ten-minute
CPU-time delta, backlog vectors actually encoded, and current running/yield/pause state, with no full-DB scans.
For the budget, it separately sums `backlog_cpu_seconds` and `backlog_wall_seconds` only around
completed cycles that encode backlog vectors. Yielded intervals contribute to neither sum;
only complete cycles wholly within the rolling window are retained.
The ratchet table automatically reads this file on a Mac and verifies its live installed PID with `ps`.
`BRAINLAYER_HOTLANE_CPU_BUDGET_PERCENT` defaults to 60% of one core and compares against
`100 * backlog_cpu_seconds / backlog_wall_seconds`. Less than 30 seconds of active backlog work,
an incomplete window, or a current pause marker is `n/a`, never GREEN. High load after a minimum-duty
batch does not dilute its measured CPU rate or invalidate sufficient active evidence.
The budget is unmeasured until installed; hosted CI cannot produce installed-Mac evidence.
An optional independent `ps` audit remains available via
`python scripts/hotlane_cpu_ratchet.py --pid PID --db DB --out REPORT.json` and the table's
`--hotlane-cpu-report REPORT.json` override. A `ps`-only report is diagnostic `n/a` for the budget:
without active-cycle CPU/wall timing, it cannot certify a pass or an overrun.

### Privacy

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAINLAYER_SANITIZE_EXTRA_NAMES` | (empty) | Comma-separated names for the `Sanitizer` helper to redact |
| `BRAINLAYER_SANITIZE_USE_SPACY` | `true` | Let the `Sanitizer` helper find names with spaCy NER |

These two settings only affect Python code that calls `Sanitizer.from_env()`. Indexing does not call
it, so names stay in the memory index and in the backups.

## Database Location

The database path is resolved in this order:

1. `BRAINLAYER_DB` environment variable (highest priority)
2. Canonical path `~/.local/share/brainlayer/brainlayer.db` (default)

### First run: an absent database

The scheduled (calendar) `brainlayer index` pass never creates a database. When the resolved path
does not exist it prints `INDEX_BOOTSTRAP_REQUIRED db=<path> run="brainlayer bootstrap-db"` and
exits 78, writing nothing. A dangling symlink at the path prints `INDEX_DB_UNAVAILABLE` and exits 1.
An existing database is never bootstrapped: a partial, foreign or unwritable file still fails the
runtime schema check. Interactive `brainlayer index` keeps the writer's own refusal.

`brainlayer bootstrap-db` is the explicit first-run creator. It builds the canonical schema in a
sibling temp file, verifies the runtime schema fingerprint, and publishes it only if nothing is at
the path. Any existing path, including one created by a concurrent run, is refused unchanged
(`BOOTSTRAP_REFUSED`, exit 1).

## Data Sources

BrainLayer reads from these locations by default:

| Source | Location |
|--------|----------|
| Claude Code conversations (`index` and `watch`) | `~/.claude/projects/` |
| Codex sessions (`watch`) | `~/.codex/sessions/` |
| Cursor sessions and agent transcripts (`watch`) | `~/.cursor/sessions/` and `~/.cursor/projects/` |
| Antigravity transcripts (`watch`) | `~/.gemini/antigravity-cli/brain/` |
| Daemon socket | `/tmp/brainbar.sock` |
| Historical enrichment lock | `/tmp/brainlayer-enrichment.lock` (legacy safety/cleanup only) |

`brainlayer watch` follows all of these. To limit it, name the folder yourself, for example
`brainlayer watch --source ~/.claude/projects`. Repeat `--source` for more than one.

### T3 projection selection

`ingest-t3` automatically prefers `~/.t3/userdata/statev2.sqlite` with the V2
projection reader. It also ingests `state.sqlite` when that file carries
projections, deduplicating shared thread/message IDs with the newer file winning.
Without V2, it falls back to `state.sqlite`. Both sources open read-only and
schema or payload failures remain fatal. An explicit `--state-db` selects only
that source and detects V2 from its projection tables when no version is supplied.
`--projection-version` overrides detection when deliberate selection is needed:

```bash
brainlayer ingest-t3 --state-db ~/.t3/userdata/statev2.sqlite --projection-version 2 --dry-run
```

V2 reads settled user/assistant messages from their JSON payloads and retains
all projects, stable message IDs, source timestamps, and `t3-thread` provenance.
Streaming messages become eligible when settled. Missing schema or invalid
payloads raise an alarm; the reader never falls back to legacy tables. When V2
succeeds, an unavailable legacy source does not block its import, but health stays
alerting with `legacy_source_failure`. Dry-run
writes the health file but does not write the destination database.

`ingest-t3` never loads the embedding model. It writes new and edited chunks
without a vector (an edit replaces the body and metadata on the same id and
drops the stale vector), and the hotlane daemon's backlog lane embeds every
vectorless active row, as it does for watcher rows. T3 history rows (archived,
superseded, or aggregated) are also embedded so edits remain searchable with
`include_archived=True`; embedding preserves their lifecycle and default-search
exclusion. Keyword search finds the rows at
once; the vector arm finds them once the hotlane fills them in. Each run writes
at most 200 changed chunks and holds the rest for the next run, which bounds
that backlog. Health reports `embed_ms` as 0 with `embed_deferred_to: hotlane`.

The packaged T3 LaunchAgent runs every 300 seconds and resolves default sources
on every invocation. To override the source and interval durably, add these
settings to the private BrainLayer env file, then rerender with the installed
`scripts/launchd/install.sh t3-ingest`:

```dotenv
BRAINLAYER_T3_INGEST_STATE_DB=/Users/example/.t3/userdata/statev2.sqlite
BRAINLAYER_T3_INGEST_PROJECTION_VERSION=2
BRAINLAYER_T3_INGEST_INTERVAL_SECONDS=60
```

An explicit projection-version override (V1 or V2) requires an absolute source path. The importer reads all
projects. The renderer pins `--db` to the configured `BRAINLAYER_DB` (or canonical
DB) and `--health-path` beside that DB.
`BRAINLAYER_T3_INGEST_HEALTH_PATH` may explicitly override health placement.
Invalid configuration fails before the installed plist is replaced.
The public ingest and health-check CLIs and direct health-check configuration
share this path resolver; explicit `--health-path`/`--t3-health-path` options
take precedence over the environment. Rerender the job after changing its DB
or health selection so the loaded importer and scheduled consumer agree.

The optional interval accepts 60–86400 seconds; unset restores 300 seconds.
`RunAtLoad` remains enabled. launchd runs one instance of this label, and the existing DB writer arbitration still
applies. Freshness is the interval plus import runtime and any
writer contention, so five minutes is a scheduling target rather than a hard
searchability guarantee. Semantic search finds new text only after the hotlane has
embedded it. Writer contention exits cleanly for the next interval
and records alerting `writer_busy` health. For each source file the importer
checks for changes and writes them in one hold of the writer. Other indexing failures
still fail. Indexed chunks with unchanged scrubbed content are not written again,
so repeat runs do not increment seen counts or add dedupe audit rows.
Each run writes at most 200 changed chunks across both source files. Within each
source, changed chunks are ordered newest first before applying the cap; V2
remains the preferred source. CLI output
and health report `chunks_deferred` for the remainder, which later intervals
continue using stable IDs. First V2 execution imports historical settled messages
across as many bounded runs as needed. Verify loaded argv,
schedule, health and exact persisted message IDs after a reviewed deployment.

These settings select the SQLite importer. `BRAINLAYER_T3_STATE_DB` configures
watcher provider linkage separately. Without overrides, provider linkage uses
the same automatic source selection and unions linked session IDs across files.

## Config File

Create the config file with:

```bash
brainlayer setup
```

An existing file is kept. `brainlayer init` does not write it.

Secure 1Password-backed form:

```bash
GOOGLE_API_KEY="$(op read 'op://Private/Google AI/Gemini API key')"
BRAINLAYER_SYSTEM_ENABLED=1
```

Plaintext Google keys are intentionally not supported in generated BrainLayer
env files. Existing configs retain the credential reference for the compatibility
gate; it does not enable the retired enrichment feature. See
`scripts/launchd/brainlayer.env.example` for the packaged schema and launchd job gates.

## Personal lexical aliases (optional)

The packaged `lexical_defense_dictionary.json` holds only public product terms. Personal
search aliases (names, nicknames, private spellings) go in a file that is never shipped:
`~/.config/brainlayer/lexical_defense.local.json`, or the absolute path in
`BRAINLAYER_LEXICAL_DEFENSE_LOCAL`. Nothing creates this file for you.

```json
{"version": 1, "entries": [{"canonical": "Zorbleth", "aliases": ["zbx"], "split_forms": ["zor bleth"]}]}
```

`brain_search` expands a query token that matches any surface of an entry into that entry's
surfaces. Both search paths read the file: the hybrid helper (`lexical_defense.py`) and the
BrainBar native fallback (`LexicalDefenseUserAliases.swift`).

| Case | Policy |
|---|---|
| File missing | No user aliases. Search behaves exactly as without the feature. |
| Over 64 KiB, not UTF-8 JSON, wrong `version`, unknown keys, more than 256 entries, more than 16 `aliases`+`split_forms` per entry, or a surface that is empty, longer than 64 characters, or has no letter or digit | The **whole file** is ignored, with one warning per file version (Python logger / BrainBar `NSLog`). |
| An entry whose surface is already claimed by a packaged entry, or by an earlier user entry (compared by letters and digits only, case-folded) | That entry is skipped whole and logged. Packaged entries never change. |
| Cycles (`A→B` plus `B→A`) | The second entry conflicts, so it is skipped. Expansion is one hop and never transitive. |
| Freshness | The file is `stat()`ed on every search and re-read only when its mtime or size changes. Edits apply to the next search, with no restart. |

User entries never set `protect_from_split`, so they stay out of the grammar, prompt and
VoiceLayer exports, which read only the packaged dictionary.

## Scheduled Tasks (macOS)

On a consolidated installation, `brainlayer schedule list --schema 2 --json` returns each
job's saved local time, On/Off state, cadence, ISO weekday, next occurrence and revision.
Jobs and Backups share the `backup-daily` and `jsonl-backup` records. Weekly jobs default to
Sunday. The scheduler manages the daily index and P0 counter. Watch, hotlane and drain run
continuously. The separate 15-minute WAL safety probe continues when the planned tidy is Off.

Save one row using its last measured revision. A time-only edit preserves On/Off. Off keeps
the time and weekday. Use `--default` with the revision to reset one row.

```sh
brainlayer schedule set jsonl-backup --schema 2 --time 18:45 --on --if-revision "$revision" --json
brainlayer schedule set maintenance-weekly --schema 2 --weekday 7 --time 04:10 --off --if-revision "$weekly_revision" --json
```

The maintenance LaunchAgent checks for due work every minute and retains the database
backup's daily calendar trigger. Sleep or writer contention can delay a job. The
`due_at`, `execution_state` and `last_attempt` fields report due work and dispatch outcomes.
Database backup requires a verified local snapshot before upload.

A job cut off by a restart, a kill or a stop signal is due again for the same occurrence, under the
same reservation and quiet-window rules as any late run. The one exception is `index`: a second pass
can count the same notes twice, so it waits for its next scheduled time. The rule applies when `last_attempt.state` is
`stopped`, or `running` with a recorded process that no longer exists. A live process, or one that
cannot be identified, still blocks. Each occurrence allows up to two interruption retries, counted in
`last_attempt.interruptions`. After that the job waits for its next scheduled time, and a killed
run keeps `execution_state` `interrupted`. The hourly transcript and upload recoveries keep their own rules.
BrainLayer versions before this rule do not keep `last_attempt.interruptions`: if one of them replaces
the entry, the count starts again from zero after the next upgrade.

On Macs without five-minute snapshot recovery, each database backup allows three snapshot starts
(`last_attempt.snapshot_attempts`), excluding temporary deferrals. After a failure the calendar waits
15 minutes, then 60 minutes, shortening either wait to the last usable minute before local midnight.
With the defaults this is 23:18 (2,400 seconds of work, 60 for the receipt and 16 for shutdown and margin).
If the last chance has passed or all three starts are spent, a new snapshot waits for the next scheduled backup.

On all Macs, if the snapshot child still lacks space after asking macOS to free it, the calendar
defers the snapshot without spending a try. It waits 15 minutes after the first such refusal for
that occurrence and 60 minutes after each later one, shortening the wait to fit before midnight.
The dispatcher records `snapshot_room_refusals` and `retry_at` in `last_attempt`. On Macs with
five-minute recovery, the dated snapshot record keeps the wait instead. A busy gate or a low-space
check at the gate still allows another attempt at the next wake. Only a verified receipt counts
as a backup for health checks.

Only the scheduled snapshot step accepts today's verified archive beyond six hours. The manual full backup keeps its six-hour limit.

For the database backup, the step that was cut off decides what happens:

- During the snapshot, by a stop signal or a kill: the retry takes a new snapshot if a start remains.
- During the upload, by a stop signal: `last_attempt.upload_pending` is set. The dispatcher does not run the
  job again. The hourly upload recovery sends the kept archive.
- During the upload, by a kill: the retry above goes straight to the upload, but only if the archive still has
  the exact bytes of its receipt, and that receipt names the machine and Drive folder in use now. On the Mac
  with the five-minute snapshot recovery, the folder is not part of this check. Otherwise the retry needs another
  available snapshot start.

The snapshot step never replaces an archive of the same day. If that archive is damaged, the step refuses, the
file stays where it is, and the day shows an unfinished backup. The day also stays unfinished if the machine
name or Drive folder changes while that day's archive still waits for the old place.

The nightly check-up and weekly clean check for queue writes in the last
three minutes before pausing other jobs and again after the pause. If the settings file is
ambiguous or unreadable, the calendar skips the queue check and the job decides for itself
whether to proceed. A busy queue can keep draining while the job waits. Word-search repair
only counts rows, so it takes the hold without waiting for a quiet queue. All three jobs
normally wait nine minutes after a deferral, including when another job owns the hold.
The dispatcher records `last_attempt.retry_at` for that occurrence. For inherited schedules
it can shorten the delay to leave a last chance at 05:48, with at least two minutes between
attempts. That last try has only two minutes before the 05:50 hold cutoff.

Consolidation preserves the work the shared trigger could run. The nightly check-up, weekly clean,
and word-search repair inherit the old writer quiet window. A shared 14:00 trigger leaves those
three rows Off at 14:00. An enabled pre-04:00 trigger gives them a 04:00 start. A shared 05:20
trigger keeps them On at 05:20, with holds ending by 05:50. A legacy Off setting keeps every
row Off and retains its saved time. The remaining jobs inherit the shared time and switch.

For those three rows, `legacy_quiet_window` is true until an explicit per-job Save. For example,
turning one On at 14:00 authorizes a bounded daytime writer hold for that row. Resetting the row
to its shipped default restores the inherited quiet-window policy. The unversioned
`schedule list` and `schedule set backup` retain the 1.6.23 contract while the schedule is
shared. After an independent edit, the aggregate is read-only. A stale Save returns the
current row and exits 1. Review its saved fields before submitting another edit.
If the database schedule commits and the subsequent execution-state read fails, v2 returns
`code=unavailable`, `committed=true` and a refresh instruction. Reload Jobs before editing again.

BrainLayer includes launchd plist templates for automated operation:

| Service | Schedule | Description |
|---------|----------|-------------|
| `com.brainlayer.index` | Nightly | Incremental indexing of new conversations |
| `com.brainlayer.watch` | KeepAlive watcher | Watch and queue new conversation writes |
| `com.brainlayer.drain` | Starts at load, stays alive | Apply queued writes to the database. BrainBar also writes directly |
| `com.brainlayer.decay` | Weekly | Refresh decay metadata |
| `com.brainlayer.repair-fts` | Weekly | Read-only FTS row-count check |
| `com.brainlayer.wal-checkpoint` | Daily 09:30 | Checkpoint the WAL |
| `com.brainlayer.backup-daily` | Daily | Snapshot the BrainLayer DB and upload it to Google Drive |
| `com.brainlayer.jsonl-backup` | Daily | Upload the raw sessions of all supported agent tools to Google Drive |
| `com.brainlayer.maintenance-nightly` | Nightly | Light maintenance |
| `com.brainlayer.maintenance-weekly` | Weekly | Full maintenance |

The transcript job covers more than Claude: Codex and Cursor sessions, Cursor plans, Antigravity
databases, images and video, and the other tools listed in
[Backup Strategy](backup-strategy.md#agent-transcripts-which-sessions-are-backed-up). It does not use
the indexing filters, so it also uploads sessions that are not indexed. Both backup jobs are on by
default. A Drive upload needs Drive access, which may already exist: a saved Google Drive MCP sign-in is
copied once. Setting `BRAINLAYER_JSONL_BACKUP_ICLOUD_DIR` adds a copy of each transcript archive in that
folder. It is made before the Drive step, so it needs no Google sign-in and stays if Drive fails.
`BRAINLAYER_LAUNCHD_JSONL_BACKUP_ENABLED=0` turns off both, `BRAINLAYER_LAUNCHD_BACKUP_DAILY_ENABLED=0`
the database backup.

Backup admission settings, including all `BRAINLAYER_BACKUP_HEAVY_*` knobs and the
private `BRAINLAYER_BACKUP_UPLOAD_LOCK_PATH` and `BRAINLAYER_BACKUP_UPLOAD_LOG_PATH`, are documented in
[Backup Strategy](backup-strategy.md#admission-and-one-run-overrides).
The M4 host reserve defaults to 40 GiB. A one-run override is
`BRAINLAYER_BACKUP_HEAVY_HOST_FREE_GIB=20 /opt/homebrew/opt/brainlayer/libexec/venv/bin/python -m brainlayer.backup_daily`;
it does not edit the installed default. macOS admission counts reclaimable capacity
while retaining a separate free-now peak plus 2 GiB check. Upload-only admission
uses its private lock and disk check without the shared heavy slot or load/swap check.

The automatic M4 calendar starts with `backup-snapshot`, then indexes and runs the other
maintenance steps. Other calendar runs start with indexing. The calendar ends with
`backup-daily` in upload-only mode. Both phases use the calendar process-group supervisor.
`BRAINLAYER_BACKUP_PHASE=snapshot` writes a durable local
receipt after raw SQLite checks and archive verification; `upload` drains retained snapshots
newest first from those same bytes, preserving resumable sessions and retrying completed-session
verification. The default `all` phase keeps the combined daily command.

Five minutes before the configured M4 backup, Golems withholds its primary heavy-work slot from
new jobs. The current holder finishes its child and releases its lock normally. The reservation
ends when the calendar confirms a snapshot for that local date or the day closes. A schedule
change takes effect when the change commits. The upload retains its separate lock. The installed
probe is `python -I -m brainlayer.backup_priority --check` with the keg interpreter. Exit 0 means
the slot is open, 75 means reserved, and 2 means the schedule or proof is unavailable.

The resident supervisor checks for an outstanding snapshot every five minutes. A deferred
snapshot stays eligible until midnight. A retry can reuse a verified snapshot captured earlier
that same local date. The calendar records the capture time and tracks Drive verification
separately. If Drive verification is still unconfirmed at midnight, the next reconciliation
publishes the missed date and available evidence through BrainBar job alerts.

Set `BRAINLAYER_BACKUP_MISSED_INBOX` in the deployment's private BrainLayer env file to also
append a dated line to its existing, owner-controlled fleet inbox. Use an absolute path.
With the setting unset, BrainBar receives the alert. The writer retries unavailable inbox
delivery and suppresses duplicate lines for the same machine and date.

On a staging filesystem that passes the macOS hole-punch probe, every raw snapshot must pass
full `integrity_check` and sentinel validation before compression. Compression hashes the raw
stream and writes durable independent 64 MiB chunks (`zstd -3 -T1 --check` frames, or gzip -6
members), then punches the consumed raw extents. Each punch must reduce the raw file's allocated
blocks. For full chunks, volume free space is sampled up to five times over a two-second window
and must increase by at least 32 MiB against the same pre-punch reading. This allows delayed
macOS accounting while retaining a bounded safety check on a busy volume. A persistent deficit
aborts with `raw_reclaim_unconfirmed` and records the chunk, block counts, free-space samples,
deltas, threshold and window. It does not establish a snapshot pin. Unrelated disk usage between
punches does not accumulate against this check. The 2 GiB
raw-free-space floor remains enforced before writes and after punches. The archive is decoded
as a stream and SHA-256-compared with the checked raw before publication. Subsequent local and
Drive verification use the same SHA-256 proof; full Drive verification also compares compressed
MD5. Drive reads use 8 MiB requests and the upload path's bounded transient-network retry policy.

Drive uploads use 64 MiB chunks on a reused HTTP session. Each PUT has a total deadline of
`max(120 seconds, chunk bytes / 32 KiB per second)`, capped by the remaining backup run budget
with five seconds reserved for the receipt. Override the floor or rate with
`BRAINLAYER_DRIVE_UPLOAD_DEADLINE_FLOOR_SECONDS` or
`BRAINLAYER_DRIVE_UPLOAD_MIN_BYTES_PER_SECOND`. Ambiguous network writes are probed before
retransmission. Private resumable receipts are fsynced at session creation, every confirmed
advance/retry, and every 30 seconds while waiting for a PUT. They include `bytes_confirmed`,
`upload_rate_bps` (newly confirmed bytes per elapsed upload second, excluding an existing resumed
prefix), `retries`, `upload_probes`, `upload_requests`, `upload_deadline_exceeded`,
`upload_bytes_attempted` (scheduled bytes, including retries; not measured wire traffic), and
`upload_updated_at`. A long unconfirmed chunk can show zero confirmed rate while bytes are in flight.

This path reserves raw size + one 64 MiB chunk + at most 64 KiB expansion per frame, plus the
2 GiB floor and 1 MiB margin. For a 22 GB database this is about 24.24 GB. If the staging probe
cannot reclaim blocks, the log names the reason and selects the legacy pipeline and its larger
raw-plus-compressed/restore/download peak budget. That fallback uses `quick_check` on ordinary
nightly runs, full `integrity_check` for snapshot/full-verification runs, a single `zstd -3 -T0`
process (or gzip), and the existing on-disk restore verifier. Older receipts without a raw hash
also retain that restore verifier. A runtime reclamation failure aborts; it never switches to an
unbudgeted fallback after consuming raw bytes.

Consumed raws live only in job-owned attempt directories. Before the first punch, an inode-bound
`.consumed` marker and the raw's move are fsynced. At the next run's start, before capacity
admission, only a marked consumed raw with the matching inode is deleted. Unmarked/unconsumed
raws, links, foreign files and archives are retained. A failed consuming attempt needs a fresh
snapshot; legacy failures retain their untouched raw.

An M1 keeps its newest three verified compressed snapshots and an M4 keeps one; any other Mac keeps all of them. An older archive is
removed only when Drive is shown to hold that same file, with matching name, size and MD5. A weekly pin
protects its snapshot until the pin is removed or replaced. A pin that cannot be read stops the cleanup.
An explicit removal opt-out is honored. The full rule is in [Backup Strategy](backup-strategy.md).

Snapshots use `YYYY-MM-DD.db.zst` by default. `BRAINLAYER_BACKUP_COMPRESSOR=gzip` selects
`.db.gz`; any other value is refused. The zstd binary is resolved from
`BRAINLAYER_BACKUP_ZSTD_PATH` (absolute and executable, or the run fails), then
`/opt/homebrew/bin/zstd`, `/usr/local/bin/zstd`, then `PATH`, because launchd jobs run with
`PATH=/usr/bin:/bin`. If zstd is absent, gzip is selected and `compressor_fallback` is recorded.
Standard zstd/gzip decoders accept the concatenated frames/members. Every reader (verify,
restore, raw cleanup, resume, retention, observability, the weekly gate and BrainBar's local-copy
listing) accepts both formats. Database backups on Drive are never removed for you: retention there
only reports which copies a rule would keep, and no setting turns removal on. In that report
"verified" means the exact Drive file ID's latest backup-log receipt says `uploaded` and
`verified` (no `verification_error` or MD5 mismatch). Each zstd chunk child
runs in the backup's process group, so the calendar's process-group stop reaches it. A child
failure stops consumption and cleans the attempt; the legacy streaming child is also killed and
reaped on timeout, stop or free-space floor breach.

Weekly VACUUM first reads the freelist/page-count ratio through a read-only connection. Below
`BRAINLAYER_VACUUM_FREELIST_RATIO` (default **0.10**, range 0–1), VACUUM is `not_needed`: the rest
of full maintenance completes with exit **0**, clears the maintenance alert, and advances the weekly
calendar marker. The calendar still takes its snapshot before maintenance for the final upload-only step.

When needed, weekly VACUUM requires a local verified snapshot of the same database, created since local midnight
and at most `BRAINLAYER_BACKUP_LOCAL_MAX_AGE_HOURS` old (default **6**, shared by snapshot reuse and
the maintenance gate). Only the latest receipt for each snapshot counts, with raw `integrity_check: ok`.
The receipt binds SHA-256, size and path; missing, altered, unverified, failed remote verification,
future or yesterday's copies cannot authorize VACUUM. Remote upload is not part of that gate.
Calendar runs without that proof defer VACUUM with exit **75**. A standalone full run may create a
local snapshot under the daily supervisor within the remaining quiet window. A held backup lock
still waits up to two hours in a standalone run; a calendar step, whose writers are already paused,
never waits and defers VACUUM with exit **75**. Snapshot failures, timeouts and holds too short to
start VACUUM also defer it, preserving the reason and clearing a stale `maintenance-full` alert.
Deferred runs leave the weekly marker unchanged, so the next night retries; the calendar retains
its existing notice threshold for consecutive deferrals. VACUUM errors, expiry during VACUUM and
full-maintenance restore failures remain failures with exit **76** and an alert.
Quiet-window, queue-idle and writer checks run again after backup;
post-backup gate failure skips service bootout and all DB maintenance with exit **76**.

`python -m brainlayer.maintenance` exit codes (#1040): **0** ok; **75** (`EX_TEMPFAIL`) only for a
deliberate, retryable deferral (a quiet-window, queue-idle or writer gate, a refused window-bound
hold, or an optional VACUUM step skipped for backup custody); **70** (`EX_SOFTWARE`) for a genuine
failure — services that could not be resumed (light/burn), a burn drain that failed, pathological
search latency, a quiesce or watchdog-hold failure, or any abort that does not declare itself a
deferral; **76** for a weekly full-pass failure; **77** when the maintenance lock timed out. A
deferral that then cannot restore its services exits **70** (**76** in a full pass), never 75. Every
terminal record the run prints, and its row in the maintenance log, carries `status`, `outcome`
(`ok`/`deferred`/`failed`), `exit_code`, a UTC `ts` and `run_id`. Under the calendar, `run_id` is the
`maintenance_run_id` on that step's `spawn` and `finished` records (passed in
`BRAINLAYER_MAINTENANCE_RUN_ID`), so readers correlate on the record, not on a log's mtime; a manual
run gets a fresh id. Readers fall back to the reason allowlist only for older records without `outcome`.

Every writer pause (a supervisor `MaintenanceHold`) is bounded. It lasts at most
`BRAINLAYER_MAINTENANCE_HOLD_MAX_S` (default **3600**). A calendar or scheduled maintenance hold is
also window-bound: it starts only inside the quiet window and ends 10 minutes before the window closes
(05:50 for the default window). A held step with no time left, including calendar FTS repair after
05:50, defers with exit **75** (`maintenance-window`) and the rest of the plan still runs. Manual FTS
repair keeps only the cap. The deadline is measured on a boot-scoped elapsed clock, not the wall clock,
so changing the system time neither extends nor shortens a hold. Suspend counts toward it, so a hold
that ran out while the Mac slept ends on wake. The hold clock is Darwin `CLOCK_MONOTONIC` or Linux
`CLOCK_BOOTTIME`.

The ordering is fixed on that one clock:
1. VACUUM is interrupted (SQLite rolls it back) 30 s before the deadline.
2. The calendar cuts the step at the deadline.
3. 60 s after the deadline, the supervisor sends TERM to the hold's owner, then KILL 30 s after a
   delivered TERM.

Only VACUUM unwinds itself; the checkpoints around it rely on the cut and the watchdog. The journal
records the hold generation: owner token, PID, kernel birth time and boot session. The supervisor
revalidates that same generation (lease still held, journal unchanged) immediately before each signal,
and never signals a dead, reused or previous-boot PID. A hold is refused when its owner identity cannot
be read. Escalation state sits beside the journal, so a supervisor restart does not grant a fresh TERM
cycle. On each tick the supervisor restores a hold whose owner has died.

An older copy that never reached Drive stays on disk. A newer upload does not release it, so it can hold
up the next backup when space is short; capacity errors list retained archives. Weekly maintenance holds the archive lock across quiesce/VACUUM
and pins its exact snapshot for the rest of that local date. Missing or changed pending copies become
terminal `abandoned` receipts with `local_verified: false` and one durable alert; later runs can progress.
An empty upload drain exits successfully without appending a receipt or clearing the snapshot alert.

Observability keeps `backups.db_snapshot` at the last offsite uploaded-and-verified receipt, preserving
existing BrainBar behavior. Schema v2 adds the optional sibling `backups.local_snapshot` with
`local_verified`, `uploaded`, `upload_state`, `upload_error` and local integrity evidence. Upload failures
still set `backups.error_type`. BrainBar shows a fresh verified local snapshot with a pending or
in-progress upload as “Upload queued” or “Upload in progress” alongside the green last offsite copy,
only while that offsite copy is also within `threshold_hours` (normally 36 hours). A stale offsite
copy turns red even if each nightly job produces a new local copy. Failed or abandoned
uploads remain red and show `upload_error`; missing/unverified/stale local proof remains red. A
`nothing_pending` state makes both local snapshot and freshness rows red with an action to run
backup-daily or check the snapshot job; current producers do not emit this state. Schema v1 is frozen.

Schema v2 also exposes optional `backups.transcript_attempt` evidence (`at`, `status: "no-op"`,
`verified: true`, `uploaded: false`) only for a valid fresh verified no-op receipt. BrainBar presents
that idle state neutrally under “Transcript coverage”, showing the last upload date and relative check
time with the caller’s calendar/locale; the actual archive ID and count remain in details.
Unrelated DB, Drive and weekly job failures retain their own attention lines without blaming transcript
coverage. Only transcript attempt errors, retention or freshness invalidate the idle evidence.
Missing, stale, failed or unverified attempt evidence never enables the idle presentation. Job failures,
expired Drive access and retention failures still require attention. Older documents without these
optional fields keep their previous presentation.

The snapshot step has a separate timeout (`BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS`). By default it is
sized from the database file: **200 s per GB**, rounded up to five minutes, with a 45-minute floor and a
90-minute ceiling (21 GB gets 70 minutes). The 2026-10-20 MBP run needed at least 2843 s for 20.75 GB
(VACUUM INTO, full integrity check, live gzip, verify) and was killed by the old flat 45 minutes. The
ceiling still leaves weekly maintenance about a 35-minute hold after a 03:45 snapshot start. An explicit
override replaces the sized default. The step is also clipped to finish its process-group cleanup
before 06:00, and the backup's own deadline is set up to 60 s inside the calendar budget so its
timeout receipt is written before the calendar stops the process group. Both phases honor the existing
`BRAINLAYER_LAUNCHD_BACKUP_DAILY_ENABLED` gate; snapshot failures have their own alert key.
`--full --dry-run` reports a held backup lock without starting backup work.

Scheduled FTS row-count checks use a read-only connection and do not acquire the maintenance writer lock. Full FTS rebuilds require an explicit offline database copy path.

`brainlayer setup --launchd` creates the settings file if needed and installs all packaged jobs
without requiring a Google API key. It keeps existing settings. See [Quick Start](quickstart.md#background-jobs)
for how to install one job at a time.

The install-managed plists in `scripts/launchd/` render without embedding
`GOOGLE_API_KEY`. Their ProgramArguments call the installed
`brainlayer-env-run.sh` loader, which sources `~/.config/brainlayer/brainlayer.env`
and then execs the service command.

Configuration precedence is:

1. Existing process environment.
2. Simple assignments in `~/.config/brainlayer/brainlayer.env`.
3. Built-in defaults.

The shared Python config loader ignores the repo-root `.env`. The installer checks that the
settings file can be read and never runs it. The launchd env runner reads simple `KEY=value` lines and
skips command substitutions such as `GOOGLE_API_KEY="$(op read 'op://...')"`.

Migration for an existing hardcoded LaunchAgent: move the existing key value into
`~/.config/brainlayer/brainlayer.env` as a 1Password `op read` reference, using
`brainlayer setup --google-api-key-op-ref 'op://VAULT/ITEM/FIELD'` with your own reference, then have the
deployment lead reinstall the repo-generated plist. Do not paste the key into
shell history, logs, PRs, or chat.


## Manual credential cleanup

`brainlayer scrub-at-rest --providers google_oauth --db /path/to/offline-copy.db --dry-run`
reports matched row counts per table, column and provider. Provider modes are
`google_oauth` (the default), `context7`, and `exa_labeled`. EXA cleanup requires
a label with an `exa` segment and `key`; separators (`_`, `.`, `-`) or a
camelCase capital can end the segment. Labels like `example_key` and bare UUIDs
are preserved. Use the same mode for the survey and apply. Remove `--dry-run` to
apply to an offline copy; `--batch-size` defaults to 100. An explicit database path
is required. A live dry run is read-only and needs no opt-in. Live apply, including
symlink/hardlink aliases, refuses without `--allow-live-db` and `--expect-rows N`.
Use the sum of **all** table row counts from the preceding dry run for N (including
FTS/history copies, not just chunks). Apply re-surveys after quiescence and refuses
if the current total differs.

The guarded mode holds the maintenance lock, requires an active enrichment pause
sentinel and a verified backup receipt for that DB no older than 24 hours, and
reuses VACUUM's quiet-window (04:00–06:00 local), idle-queue and writer gates.
`--wait-for-backup-seconds N` (default 0) lets guarded live apply poll at intervals of up to 30 seconds
for a qualifying receipt before taking the lock or quiescing services. Dry runs and
offline applies ignore it. Poll intervals shorten near the deadline. Waiting ends
at N seconds or when only 20 minutes remain in the quiet window, reserving that
time for the guarded run. A refusal after sleeping reports `verified-backup-timeout`;
if no wait is possible before the first sleep, it reports `verified-backup-required`,
as does the default. Receipt freshness uses `snapshot_created_at` (the snapshot's VACUUM time), not `attempted_at`.
It quiesces the fleet/throughput/tier-0 watchdogs, health-check healer, BrainBar UI/daemon,
hotlane, watcher, drain, index, tier-3 ingest, decay and enrichment using maintenance's service helpers. It checks
that jobs remain unloaded, BrainBar processes are gone and no writable database
descriptors remain before applying. Any failed gate aborts before writing.
Service restoration runs in `finally`; services previously down or deliberately
paused remain down, and resume failures are reported by count. Refusal JSON adds
`cause` (a fixed category such as `maintenance-abort`, `sqlite-busy`, `os-error`,
`scrub-refusal`, or `unknown`) and `gate` (`quiet-window`, `queue-idle`, `lsof-writers`,
`maintenance-lock`, or null); neither ever carries exception text. Proof and rehearsal
must use copies and synthetic service stubs; canonical execution belongs to the
deployment lead's maintenance window.

The schema survey includes logical tables, FTS and repair/history copies, including
text stored in numeric-affinity columns. Only the selected provider spans change;
assignment/quarantine and other providers stay intact. Selected provider regexes
see full values so window boundaries cannot truncate spans. Changed chunk content
gets canonical hashes, SimHash bands and character counts; summaries/previews retain
all unmatched text. Existing chunk/KG/git FTS triggers run, and session FTS refreshes
explicitly. Bitemporal preimage capture and preview regeneration are transactionally
suppressed during chunk redaction and restored verbatim; independent previews keep
their unmatched text and existing history is scrubbed. Identity/reference
matches appear in dry counts but refuse apply. Unsupported virtual/external-content
index layouts refuse rather than silently skip. Unique-index collisions caused by
redaction (for example in KG entities/facts or git memories) abort the current
batch rather than deleting or merging rows. A failed batch rolls back; earlier committed batches may remain,
so rerun after resolving the error. Writer/maintenance locks serialize apply, with
bounded busy retries and checkpoints on the same writer connection before/after.
The final survey must find zero selected matches. This is logical redaction, not
physical erasure of old WAL/free pages, embeddings, source transcripts or backups.
During the entire command, SQLite diagnostics log only error codes/classes, including
file handlers; the process's normal SQLite callback is restored after stores close.
Failures retain value-free causal error categories and cleanup notes.

### Mask chosen values in place

`brainlayer mask-at-rest` replaces keys, tokens and passwords with `[REDACTED:...]` in the
store itself, everywhere the same value stands, with or without a label. It is separate
from `scrub-at-rest`: rows are chosen by value, vectors change too, and it can be undone.

```bash
brainlayer mask-at-rest prepare --db /path/to/copy.db --plan plan.json --undo-file undo.json
brainlayer mask-at-rest apply   --db /path/to/copy.db --plan plan.json --undo-file undo.json
brainlayer mask-at-rest apply   --db /path/to/copy.db --plan plan.json --undo-file undo.json --apply --expect-rows N
brainlayer mask-at-rest verify  --db /path/to/copy.db --undo-file undo.json
brainlayer mask-at-rest undo    --db /path/to/copy.db --undo-file undo.json
brainlayer mask-at-rest undo    --db /path/to/copy.db --undo-file undo.json --apply --expect-rows M
brainlayer mask-at-rest forget-undo --undo-file undo.json --apply --owner-approval "who, when, where"
```

- **What is chosen.** A value in the form of a known provider's key is chosen wherever it
  stands, without a label. Any other value needs a label that names a secret (`api_key=`,
  `password:`) and has to look random. Placeholders and examples stay: a key with fewer than
  8 different characters after its start, a typed row such as `12345678`, or one made of
  words only.
- **Signed web tokens (JWT)** are chosen by the role in their own readable part:
  `service_role` always, `anon` never, because every page that uses it shows it. With another
  role, or a part that cannot be read, only a label that names a secret can tell.
- **Public values stay**, also with a label: Stripe's publishable keys (`pk_live_`,
  `pk_test_`), Supabase's `sb_publishable_`, PostHog's `phc_`, Mapbox's `pk.eyJ`, and the
  `service_role` token of the issuer `supabase-demo`, which Supabase prints in its docs. A
  Stripe test-mode secret key is masked: it opens the test account.
- **Leaving a value out.** `prepare` numbers the values and lists each one's kind and how many
  places it has per table (`numbered_values`), never the value. `apply --leave-out 3` keeps
  value 3 readable; repeat it for more, in the dry run and in the real one. A place that
  another chosen value shares is still masked. Blocked rows are worked out again for the
  values that remain: a tag list blocked only because two values would become one entry is
  masked when one of them is left out. A row whose id holds a left-out value is masked too,
  and no output shows that id.

- **prepare** only reads, in short pages, so services can keep running. The plan holds row
  ids, positions, shapes, counts and keyed hashes, never a value. The key is a separate
  file, `undo.json.key`, and apply needs it. JSON and URL-encoded forms count as the
  value, and a longer copy of a value is masked to its end. A value cut off at the very
  end of a field counts when at least 8 characters are there after the public start that
  every token of that provider shares (`sk-proj-`, `github_pat_`, the first part of a JWT).
  A shorter start, or a value cut off elsewhere, is not found.
- **Personal numbers stay readable beside a password.** A whole copy of a value is always
  replaced whole, also if it holds a number. What hangs on a whole copy goes with it, except a
  row that looks like a number: an IBAN (its country and its length, however few digits it
  holds), or at least six digits, also after two capital letters. Single spaces, dashes, dots
  or slashes may stand inside, and `+` where a form writes a space. A letter or digit directly
  beside the row makes it a part of the password, so digits glued to a password go with it,
  however many. Only this shape counts, never a label, a checksum or
  `BRAINLAYER_MASK_PERSONAL_NUMBERS`. A cut-off copy counts only if it holds
  something a number cannot hold: digits, spaces, dashes, dots and slashes alone are never
  proof of a password. It is replaced to its end, except such a row at its very start.
  `number_places_left` in the reports of `prepare`, of the dry run and of `apply` counts the
  places left for this reason, as a number only.
  The limits of this rule: a password that starts with six or more digits and is cut off
  inside them stays readable. So does a row of six or more digits behind a whole password,
  also if it is the rest of a longer password. A number of up to five digits directly behind
  a password is masked with it. A dot, slash or colon that the password itself does not hold
  ends the masking there, so what follows it is neither replaced nor counted, and an encoded
  dot (`%2E`) always does.
- **Blocked rows** are listed by table, column and row id, with the reason: the value is
  inside an id, masking would break a JSON field, or two entries (JSON keys, tags or
  names) would become one. Apply then refuses the whole plan. Repair those rows first, or leave out the value.
- **apply** and **undo** report what they would do unless given `--apply`. `N` and `M` are
  the `expect_rows` of that report: the rows that match now. Any other number at the time
  of the write refuses. New embeddings are computed before any service stops.
- **apply** changes, in one transaction, the rows whose text still has the planned hash,
  with their hashes, search documents, repair copies and both vectors. A chunk, its tags
  and its search documents change together or are skipped together. SQLite's own samples
  of the changed tables (`sqlite_stat4`) are cleared. Any other write, a second write to a
  planned row or a change to another column aborts all of it. `--drop-vectors` removes the
  vectors of changed chunks instead, for the pending-embed job to fill. A vector stays as
  it is when the value stands after the start of the text that is embedded.
- **Rows known only by a number.** A new row can get the number of a deleted one. For every
  row whose key is made of numbers only, the plan therefore also holds a keyed hash of its
  other columns, and apply skips and names a row where any of them differs. This goes by the
  kind of key, so it covers injection events, index-repair copies, chunk history, session
  enrichments and every other table of that kind. Search documents and tags name their chunk
  or entity, and that is compared instead. A row that was only updated since prepare is
  skipped too. Two such tables are updated in normal use: `session_enrichments`, when a
  session is analysed again, and an internal clock that holds no text to mask.
- **What arrived after prepare** is not masked. Apply reads the rows with a higher number than
  the plan's, once more while nothing else can write, and reports `rows_since_prepare`,
  `new_rows_with_a_value` per table and `values_not_in_plan`. These counts are a minimum:
  SQLite gives the number of a deleted last row to the next new row, which then stands among
  the old ones. Rows edited after prepare and tables without row numbers are not counted
  either, and `store_rebuilt_since_prepare` says when the numbers mean nothing at all.
  `whole_plan_applied` says only that no planned row was skipped. Apply never says that
  nothing is left; only a new `prepare` can tell.
- **undo** puts a row back only if it still stands as apply left it. A chunk that was
  edited, archived, superseded, merged or lost its vectors since is skipped as a whole and
  named by its id, with what changed. Undo works on the store that apply changed. For a
  masked store that was put back from a backup, add `--restored-store`. Undo brings back every
  row and every vector exactly, but not SQLite's statistics samples (`sqlite_stat4`), which
  apply cleared; the next `ANALYZE` makes new ones.
  Before it writes, undo checks every saved vector against its SHA-256 in the undo file and
  refuses the whole file if one differs (`invalid-undo-vectors`). An undo file from 1.6.44 or
  older has no such checksums: undo still works, warns, and answers `vectors_checked: false`.
  1.6.44 and older cannot read an undo file made by 1.6.45, so undo a masking before you go
  back a version.
- **The undo file holds the old values in readable form.** It is on disk before the
  commit, and apply names it in its output (`undo_file`), also if the run is refused after
  that. Nothing deletes it by itself. `forget-undo` shows what would go, and removes the file,
  its key and its plan with `--apply --owner-approval "who, when, where"`. After that neither
  undo nor verify can run for this masking. The plan goes only if it lies in the same folder and
  is the plan that was applied, by its checksum. If several files there hold it, none of them
  goes. Every other file there stays and is only counted (`other_files`), and so does a key
  or plan that changes while the command runs (exit 1). If the undo file itself changes, nothing
  goes. If the command stops halfway, `removed` names what is gone; a
  second run cannot start without the undo file, so the owner removes the rest by hand.
- Plan, key and undo file are mode 0600 and are refused where git could pick them up.
- **verify** only reads. It searches every text column and SQLite's own samples for the
  values in the undo file, with two separate matchers, and exits 1 unless neither finds one.
- **The live store** is refused without `--live-approval "who, when, where"`. With it,
  apply and undo pass the same gates as `scrub-at-rest` (maintenance lock, backup no older
  than 24 hours, quiet window, services stopped and resumed) and also hold the backup lock.
  Apply also refuses while memories still wait to be stored and says how many files do
  (`queue_files_waiting`).
- **Under the supervisor**, name its socket in `BRAINLAYER_SUPERVISOR_SOCKET`; without it the
  live run is refused. The supervisor is asked about its own parts, launchd about BrainBar's
  two jobs, which are stopped after the pause begins and started again before it ends. A
  service that no table names an owner for is refused before anything stops.
- **After a crash.** Before each stop, the run writes the BrainBar job it is about to stop into
  the supervisor's maintenance journal. If the run is killed or its terminal closes, the running
  supervisor starts those jobs again by itself, normally within a few seconds. If the supervisor
  is down as well, nothing starts BrainBar until the supervisor runs again or the next maintenance
  run begins; both read the journal. A job that did not run before, or that someone disabled or
  paused in between, is not started.
- **If a job did not come back**, the refusal has a `jobs_waiting` part: which jobs, that a journal
  is waiting, that the supervisor tries again by itself, and the command that tries now,
  `brainlayer jobs recover` (with `BRAINLAYER_SUPERVISOR_SOCKET` set). Until those jobs are known
  to run, later maintenance runs are refused with the same words. A job is started only when
  launchd says that it is gone and that nobody disabled it. If a stop got no clear answer, a job
  that still looks loaded is believed only 45 seconds after the first look that followed.

Limits:

- This removes values from what the store returns, not from every byte on disk: free pages
  and the search index can still hold old bytes.
- Source transcripts and existing backups keep the old text, so prepare and apply again
  after restoring an older backup. A queued memory or a session file that is read again
  can bring back a copy that has no label beside it.
- The vector of a renamed entity (`kg_vec_entities`) stays as it was.
- A value stored as a blob is not read.
- Two tokens can share more than their public start, as JWTs with the same first fields
  do. A cut-off copy of one is then masked, and reported by verify, as the other.

Replace a working credential at its provider first.

### Mask labelled personal numbers in stored text

`BRAINLAYER_MASK_PERSONAL_NUMBERS` is off by default. Set it to `labelled` in
`~/.config/brainlayer/brainlayer.env` to replace labelled ID and bank account numbers with
`[personal-number]` when new text is stored. Any other value leaves it off. An empty value, `0`,
`false`, `no` and `off` are quiet; an unknown value logs a warning. A typo never turns it on, because
a stored number cannot be unmasked.

What stays as it is:

- bare numbers, IBANs, and payment cards, also right after a bank label;
- calendar dates and times after a bank label, and accounts named as a public site's
  (`GitHub account 1234567`), unless a bank word (`bank`, `branch`, `בנק`, `סניף`) comes before the
  site in the same sentence with at most three words between (`Bank Leumi X account 1234567` is
  masked). A bank word counts with Hebrew prefixes, vowel points or a hyphen (`מהבנק`,
  `bank-account`); in English it has to start the word, so `riverbank` is none. `!`, `?` and `.` end a
  sentence, except a dot after a digit, inside a word (`bank.com`, `N.Y.`) or after `Ltd`, `no`, `Inc`,
  `Co`, `Corp`, `St` or `בע"מ`. A word joined by a dot, a hyphen or a quote mark counts as one. The rule
  sees 64 characters before the number. If no sentence starts there, the number is masked when three
  words or fewer are in view before the site, or four when the first one may be cut short. A Unix time
  after a bank label looks like an account and is masked;
- an ID with a space or hyphen and another number right after it (`ID 123456782 42`). The digits are
  read as one number, so most of these stay. If the joined digits pass as an ID, both are masked;
- a number in one tag when its label is not in the same tag or the one right before it. A tag of more
  than 64 characters is not a label for the next one;
- a tag that is only a real year-first date with separators (`2026-10-04`), also right after an ID label.
  Eight digits without separators can be an old ID, so `20261004` is still checked as one;
- JSON keys. Only values are masked, because two keys masked to the same text would lose a value;
- metadata fields that point somewhere, at any depth: ids, paths, links, hashes, project and branch
  names. `POINTER_FIELDS` in `src/brainlayer/number_mask.py` lists them. One value or a list of values
  stays; an object under such a field is masked field by field;
- names that identify something: entity names and aliases, projects, plan names, file names.

**To turn it on**, keep this order. Otherwise a reread can put a full number back into a row that is
already masked, and text that arrives in between is stored unmasked.

1. Stop the writers: BrainBar, the watcher, the drain and the scheduled jobs. Close coding sessions,
   because their hooks write too.
2. Mask the rows that are already stored.
3. Set `BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled` in the env file.
4. Start everything again.

The env file wins over the process environment wherever it names the setting, in the Python writers,
in BrainBar and in jobs started by `brainlayer-env-run.sh`. A file that exists but cannot be read is
logged, and the process environment decides. A Python process reads the file once and, where the file
does not name the setting, looks at its own environment at each write. BrainBar decides once, the first
time it needs the value, and keeps that until it restarts. So restart BrainBar, the watcher and the
other jobs after a change. `brainlayer doctor` shows the value it reads itself. It also says whether the
file changed after BrainBar started, even if the file no longer names the setting, or "unknown" when
the file or the process list cannot be read. It cannot see the environment BrainBar was started with.

The mask runs on the text that the watcher, index, T3 ingest (thread titles too), write queue, digest,
`brain_store`, hooks, enrichment fields, git memories and knowledge graph descriptions store. It runs
after the credential scrub and before hashes and dedupe. Facts and links derived from stored rows copy
what those rows hold.

`tests/fixtures/personal_numbers/writers.json` records whether each file masks what it writes to each
table. Its test searches the text of `*.py` under `src/brainlayer`, `hooks` and `scripts`, and `*.swift`
under `brain-bar/Sources/BrainBar`, for `INSERT INTO`, `REPLACE INTO` and `UPDATE ... SET`, in any case and
with quoted table names, and fails when a count per file and table changes. That is a reminder, not a
proof for each statement. It does not see SQL assembled from parts, other folders or file types, or an
existing statement that starts to carry other text.

BrainBar stores memories without Python and has its own copy of the
rule; both sides assert the same fixtures. JSON stays valid (a masked JSON number becomes a string),
and the words around a number stay searchable. A tag list keeps its count and order. A number item that
is masked becomes the text `[personal-number]`, and every other item keeps its type. Masking tags a second
time can mask more, because a masked tag can be shorter than the 64 characters a label may have.

If the mask itself fails, the raw text is not stored:

- a compaction chapter is stored with `[summary withheld: the number mask failed]` in place of its
  summary. Claude Code keeps the summary in the session's own transcript, for as long as that file is
  kept;
- the Stop hook refuses the turn before publication and reports the failure on stderr. The drain still reads legacy `hook_refused` lines, but new refusals never reach its log;
- a prompt telemetry row is dropped;
- every other writer passes the error to its caller, which still has the text.

The first three log a line without the text. For the last one, logging is up to the caller.

With masking off, turn ids and `id_digest` stay the same, even when the writer removes a
credential. With masking on, new hook turns use the masked text for both values. The drain
also updates the hash in a queued watcher id when it masks the text. With masking on,
a broken character (an unpaired surrogate) in a Claude Code answer is stored as a visible
escape such as `\ud800`; with it off, as `�`.

Turning masking on leaves existing rows, session files, backups and the prompt route log
unchanged. Other rows point to the old ids, so even a row masked in place keeps its id and
any old `id_digest`. Those values can still reveal a number by checking guesses against them.
The watcher, index, T3 and queue can find that masked row again under its old id. If you
reread a session before masking its old rows, an unmasked row can stay beside the new one.
Two memories that differ only in a masked number merge. The Python queue can hold unmasked
text until the drain runs. It masks tags before writing the file.

### Record the questions agents ask

Off by default. It keeps a sample of agents' real `brain_search` questions for a few days, on one Mac, so
a search change can be tested on them. Add both lines to `~/.config/brainlayer/brainlayer.env`:

```bash
BRAINLAYER_RECORD_QUESTIONS=on
BRAINLAYER_RECORD_QUESTIONS_UNTIL=2027-01-11
```

`BRAINLAYER_RECORD_QUESTIONS` takes `on`, `1`, `true` or `yes`; anything else is off. The second line is the
last day recorded, as `YYYY-MM-DD` on that Mac's clock. Without a valid last day nothing is recorded, and
after it recording stops by itself. The search helper looks at the file again for every search, so a change
needs no restart. BrainBar is started without these names in its environment, so the env file is the place
for them; it also wins over the environment. An env file that is missing or cannot be read means off.

**What is kept.** One JSON line per search in `question-record/questions.ndjson` beside the store: a number,
the time the search arrived, the question, the filters (project, tag, source, content class, lowest
importance, dates) and what is known of the answer. Never the text of a note or of an answer.

| Field | Meaning |
|---|---|
| `answer` | `answered`, `failed` or `timed out`. One failed lookup of two behind an answer is enough for `failed` |
| `returned`, `returned_known` | How many notes came back. When that is not known: `null` and `false`, never 0 |
| `ids`, `ids_left_out` | The notes' ids. A value without the shape of a note id is only counted |
| `cut` | The clock stopped a part of the search; `null` when not known |
| `degraded` | A part was missing for any reason, such as the vector half with a busy model; `null` when it failed |
| `describes` | The row is about the helper's answer. Whether it reached the agent is not known |

**The recorder omits the whole row for questions it classifies as private.** The rule does not guess
whether the word after a label is a value. It has two lists:

| Words | The row goes |
|---|---|
| Real secrets and personal numbers: password, passphrase, passcode, PIN, secret, credential, API or private key, ID number, passport, bank, account number, IBAN, credit card, CVV; the same in Hebrew | when one stands anywhere in the question or a filter, so `where is the password policy` goes too |
| Words that are ordinary in this work: token, key, code, ID, bearer, and the Hebrew ones | when a sign, a line end or a quote follows the word, when something that looks like a value does (`login code 000000`), or when the question ends in the word and a filter is set |

`why the token is not accepted`, `the cache key` and `exit code 75` stay. A private key, a login in an address
and a number after an ID or account label cost the row as well. In a question that stays, provider keys and
long random-looking tokens are replaced, whatever `BRAINLAYER_MASK_PERSONAL_NUMBERS` says. If the check or the
cleaning fails, the search joins the group without a row. The rule has limits: plain words right
after a word of the second list stay, and so do names of people and other private words. Treat the file as
private.

**Searches without a row.** While recording, the helper counts all missing rows together in memory.
That includes private questions, requests to skip recording, recorder failures, queue overflow, the
size limit and torn rows. It deliberately omits the reason. It counts how searches ended
(`answered`, `fallback` for a degraded answer, `failed`, `timed out` or `not known`), how many notes
came back (`none`, `1-2`, `3-5`, `more` or `not known`) and whether the clock cut the search short
(`yes`, `no` or `not known`). The counts carry no question, filters, note IDs or time of day.

At each full local hour the writer adds the group to the period ending today in
`question-record/without-row.json` if at least five searches are waiting. Smaller groups wait,
even across days and even if today's period exists. The period starts on the day of the first
search in the pool. Once the file exists the writer replaces it every hour while recording,
even when the counts stay the same. Status includes the old totals from `counts.json` as unknown
endings and the periods from `private-ends.json`. Both old files stay unchanged. Status warns
about unreadable counts and still includes the files it can read. Damage to the new file blocks
updates until repaired.
Stopping the helper, editing the env file or reaching the end of the last day loses pending counts,
including groups of fewer than five that may have waited for days. Write failures can extend that gap.

**Only while it is on.** A search is recorded only if it arrived after the env file's last change, so nothing
that was asked before you switched it on gets in. Any other edit of that file costs the few searches that
wait at that moment. The switch, the last day and that change are checked again before the folder is made and,
under the folder's lock, right before the line and the counts are written. That last check admits the line,
also at midnight: a line that passed it may reach the disk a moment after the end.

**Never in the way.** The answer leaves first; a thread of its own reads the settings, checks, cleans and
writes. The search itself does no file work for the record. That thread starts when the helper begins
serving. While recording is off it checks the env file each hour and on each search and forgets the question.
At most 64 searches wait, and more are dropped and counted; a helper that stops loses the ones that wait. A
crash can leave half a line: the next successful append removes it and counts an unknown ending. The file stops at 50 MB. The
folder is `0700` and the file `0600`, links are refused, and neither Time Machine, the nightly backup nor the
watcher picks them up.

**What is missing.** Only searches that reach the search helper are seen. Searches with `agent_id`,
`subscriber_id`, `unread_only` or `include_hidden_source_classes`, and those BrainBar answers itself while the
helper starts, is busy or updates, are not in the file. When BrainBar answers itself after asking the helper
(the helper was too slow or found nothing), the line describes the helper's answer, not the one the agent got.
Someone comparing BrainBar's log with the rows can still see when a search has no row. A rare
ending may also match a log entry. The pooled counts do not say which gaps were private.

Benches and tests are left out when they send [`brainlayer/unrecorded`](mcp-tools.md#brain_search) or ask for
timings. `scripts/sprint_gate.py`, `scripts/harness_probe.py`, both `scripts/smoke/` clients and the health
check send it. The search the harness probe has an agent ask is known by its text.

`brainlayer questions-record status` (or `--json`) shows the recording state, last day, file size,
any problem, whole rows written and one total without a row, broken down by ending. It never
prints a question. To delete the record, turn it off and remove the `question-record` folder.

### Stop hook and the write queue

- Install and restart the drain with the Hebrew deduplication fix and Stop fields on both Macs before merging the hook. The root checkout activates it immediately. Only marked Stop turns may quote JSON-RPC or report BrainLayer outages without triggering those two filters.
- For a scratch store, set `BRAINLAYER_QUEUE_DIR` as well as `BRAINLAYER_DB`. Stop uses only the queue setting.
- Before masking stored data, close sessions or set `BRAINLAYER_HOOKS_DISABLED=1` in them and drain the queue. A new turn can otherwise cause `queue-not-empty` even with services stopped.

### Filter command output before sharing

Pipe output through `brainlayer-scrub` to apply the existing provider and labelled-secret
patterns and exact matches from a local known-value index. Both match the raw text;
overlapping matches are redacted as a union, preserving full coverage of punctuation-bearing
credentials and longer provider tokens. It streams and flushes each
line; non-UTF-8 bytes round-trip unchanged.

The filter also replaces labelled Israeli IDs, recognized payment cards, IBANs and
labelled bank account numbers with `[personal-number]`. It checks the ID, card and
IBAN check digits. A labelled ID with a space and another number after it is read as one number and
usually stays. Dates and times after a bank label stay. So do accounts named as a public
site's, such as GitHub, unless a bank word comes at most three words before the site in the same
sentence (see [the full rule](#mask-labelled-personal-numbers-in-stored-text)).
Use `--all-numbers` for outgoing packets to also mask standalone
runs of seven or more digits, including spaces and hyphens, except year-first dates.
This option also masks day-first dates and all-digit short commit IDs of at least
seven digits. Masked numbers inside JSON become strings. A line with just a number
is treated as plain text. Review the output before sharing, since shapes can miss
unusual formats or match unrelated identifiers.

In default mode a card that fills a run of digits can use any grouping. Within
a longer row the filter looks for an unbroken card number or a printed layout
with single spaces or single hyphens throughout. It checks the remaining
numbers separately, so `account 873461` immediately before a card still becomes
`account [personal-number]`. Rows of four-digit columns can look exactly like
printed cards. The filter masks matching columns, even a year that completes
a second overlapping card with a valid issuer prefix, length and checksum.

Run `brainlayer-scrub --index` to build the index from local env files
(`~/.config/golems/*.env`, `*.env.*`, and `~/.config/brainlayer/*.env`), Claude MCP env/headers,
project `*/.mcp.json` files under `~/Gits`, including per-project Claude servers, and Codex MCP env/http_headers in `~/.codex/config.toml`.
Repeated `--source PATH` arguments replace those defaults and require `--index`. Output lists source ordinals,
counts and variable/header names, never values or anchors. Values must have at least 16
characters and a secret label (including credential or pat), or match a provider pattern.
Labels match whole segments split at `_`, `-`, `.`, and camelCase boundaries:
key, token, secret, password, api, auth, access, credential, pat, authorization.
The long words token, secret, password, passwd and credential also match within
segments, except the non-secret word tokenizer. The apikey header is an explicit alias.
Env values contribute both their first decoded word (the runtime consumer form) and
full decoded text, preserving spaces. An unquoted hash starts a comment only at the
start of the value or after whitespace; mid-word hashes remain literal. Malformed quoted
assignments are skipped individually and counted.
Version dates and numbers are skipped. Slash-prefixed and other path-like values
remain eligible under secret labels, since credentials can contain slashes. Secret-labelled
capability/webhook URLs are indexed. Multiline values contribute each line of at least
16 characters; authorization headers also contribute the token after Bearer, Basic or token.
Each value is limited to 1024 characters and each anchor to 32 distinct lengths; skipped
values are counted. Unreadable or malformed sources are reported by safe filename and
exception class and skipped; the build fails if no source is readable. Names outside
`[A-Za-z0-9_.-]{1,64}` or containing known values or provider-shaped tokens become
`<unprintable name>` in summaries and stored source labels.

The index at `~/.config/brainlayer/known-secret-hashes.json` holds SHA256 hashes and
matching metadata only: character lengths, four-character prefix anchors and source labels.
It never holds full values; anchors and labels are still sensitive metadata. It is written
atomically with mode 0600. `BRAINLAYER_SCRUB_INDEX` overrides its path;
`BRAINLAYER_SCRUB_PROJECT_ROOTS` overrides project roots (separated by `os.pathsep`).
Rebuild after rotating credentials. Known matches become `[REDACTED:known]`.

A missing or corrupt index warns once on stderr with the rebuild command and still applies
pattern filtering. `--strict` instead emits no stdout and exits 78. An empty index also warns, and is unusable under `--strict`. This filter does not change the storage pipeline
and cannot guarantee removal of unknown credential formats.

### Google Drive authorization lifetime

Google's token response determines the grant lifetime. Authorization and successful
refreshes store `refresh_expires_at`: an explicit UTC deadline when Google returns
`refresh_token_expires_in`; an authorization without that field stores `"permanent"`.
Older tokens without this metadata have an unknown lifetime until their next refresh;
`consented_at` is metadata and never implies a deadline. Status warns within two days
of a reported deadline. An actual `invalid_grant` requires reconnecting in BrainBar. A
stored deadline that has passed refuses nothing by itself, since the clock may have been
wrong: a check or a job asks Google, and a good answer replaces the stored deadline, or
removes it when Google names none. If Google cannot be reached, the status still says
expired and a job fails as offline.

`brainlayer backup auth --status` asks Google whether the sign-in still works, however
fresh the access token is. It answers without asking when the sign-in is missing or
unreadable. The deadline it reports is the one Google just gave. It saves the token file
only when Google names a first deadline, when the stored one has passed or is more than a
minute off, never for a new access token alone; a backup job always asks Google for its
own. With `--json`, `saved_inode` in a `valid` or `expiring` answer is the inode of the
file the check wrote, or `null`. BrainBar checks at launch, every 30 minutes, when a Drive view opens on an answer older than a
minute, and once after somebody else replaces the token file; it uses `saved_inode` to
skip the check's own save.

### Daily Drive upload recovery

`backup-daily` probes an interrupted resumable upload before retransmitting bytes.
Network failures use exponential delays (30 seconds up to 5 minutes), bounded by
`BRAINLAYER_DRIVE_UPLOAD_RETRY_BUDGET_SECONDS` (default **1200**, per period without
confirmed progress). An explicit `BRAINLAYER_DRIVE_UPLOAD_STALL_MAX_ATTEMPTS`
additionally caps attempts; without it, uploads allow 30 attempts. Metadata-read
retries retain their existing default of three attempts. HTTP 401/403 and other
client errors fail immediately; transient HTTP 429/5xx retain short bounded retries.
The whole-backup timeout still applies.

A stalled daily receipt records `resumable_upload` with the session URL,
destination folder ID, and the artifact's absolute path, byte count, and pre-upload
SHA-256. Receipts containing this private upload capability are restricted to mode 0600. The next upload run
requires the same DB, machine, target folder, provenance, and unchanged artifact,
then asks Drive for its current offset. A completed session goes through the usual
verification. An expired session (404/410) starts a fresh snapshot and upload.
See the [Drive resumable upload protocol](https://developers.google.com/workspace/drive/api/guides/manage-uploads#resume-upload).

After a newer snapshot is uploaded and verified on Drive in the same run,
reclamation only considers older dated `.db.zst` or `.db.gz` files
directly in the staging directory whose stalled receipt and current SHA-256 prove
ownership. Uploaded/verified paths, symlinks, hard links, changed bytes, malformed
receipts, and legacy receipts without identity evidence are retained. Each removal
is logged in `superseded_stalled_deleted`; uncertainty emits a warning. This does
not change Drive retention, successful-copy retention, or restore formats.
Insufficient snapshot capacity fails explicitly and names retained stalled files;
these files are never removed to make space.

Daily receipts record `snapshot_created_at` at VACUUM start; resumed receipts
preserve it. Verified-backup reuse and observability age the snapshot, rather
than its later upload attempt. Legacy dated snapshots use conservative UTC
midnight; unknown creation times fail closed. Resume requires an age below
`BRAINLAYER_BACKUP_RESUME_MAX_AGE_HOURS` (default **36**). The legacy combined-upload
reuse override remains supported for older callers; weekly local reuse uses the shared local-age knob above.

The upload session is checkpointed privately before sending bytes, so even a
supervisor exit retains a probeable session. Timeout, stop, and mid-upload auth
failures preserve its identity and confirmed offset. Recovery sleeps and request
timeouts share the remaining whole-run deadline, reserving five seconds to write
the receipt. Session-creation POST network failures use the same bounded backoff;
HTTP client/auth failures still stop immediately.

A fresh snapshot cannot overwrite a same-day stalled archive of either format. An expired or unsafe
session with such a collision fails explicitly and retains the existing file.
A later dated run can create a replacement without changing backup filenames.

Weekly maintenance rechecks local proof immediately before quiesce and VACUUM. Upload runs after
weekly maintenance and retains its independent remote verification contract.

### Transcript backup: old files of an added source

`BRAINLAYER_JSONL_BACKUP_WEEKLY_NOW=1` on a run by hand sends T3's database although its week is not over
([Backup Strategy](backup-strategy.md)). `BRAINLAYER_JSONL_BACKUP_BACKLOG_PART_BYTES` (default `1073741824`, 1 GiB before compression) bounds one
archive of old files that a newly added source brings along. See
[Backup Strategy](backup-strategy.md#old-files-of-an-added-source).

### Local JSONL archive retention

`BRAINLAYER_JSONL_BACKUP_LOCAL_RETENTION` defaults to `1`; `0` or `false`
disables local deletion. The separate `BRAINLAYER_JSONL_BACKUP_RETENTION`
controls ONLY optional Drive trash pruning (default off, latest 30 unchanged).
An existing Drive `=0` does not disable local retention. No env file is rewritten.

`BRAINLAYER_JSONL_BACKUP_LOCAL_RETENTION_DAYS` defaults to 14 (minimum 14).
Both archive mtime and the receipt's `verified_at` must be at least that old.
Invalid values and sweep failures log a warning and enter `local_retention_error`
in the run result; backup continues. `upload=False` never sweeps.

The sweep includes the configured staging directory and direct `release-*`
siblings under `jsonl-backups`, keeping the newest archive overall. Deletion
requires a durable verified exact-name/size/SHA-256/Drive-ID receipt, matching
local MD5, and that ID with matching MD5 in this run's live Drive inventory.
The receipt is verified only when Drive's uploaded `md5Checksum` equals the
local archive MD5. Missing checksum, legacy receipts, missing live objects or
listing failure authorize no deletion. Each unlink has a durable intent and
a confirmation event; completed sweeps report `local_retention_deleted`.

Each sweep adds at most one reporting line, `local_retention_summary`. Its `kept`
list describes every kept archive older than the configured retention period
with `name`, `bytes`, `first_reason`, and `eligible_at`. Keeping these details in
one row preserves BrainBar's transcript history, which reads the last 200 lines.
The date is null when eligibility depends on a missing receipt,
checksum, Drive object, or newest-archive protection. A dated verification-age
hold forecasts only when the age gate opens; deletion still requires all the
remaining checks. Reconciled receipts start their own full 14-day clock even
when the archive itself is much older.

The summary totals `bytes_held` past the retention
period, `bytes_young` below it, `bytes_eligible_next`, and `next_eligible_at`.
The next age gate includes young verified archives, even a currently protected
newest archive; newest protection is still checked before any deletion. Its message makes the
remaining receipt/Drive/hash checks explicit. These are forecasts from this
run's inventory, not promises of reclaimed space. The reporting neither changes
receipt dates nor performs any additional archive hashing or deletion.
Disabled sweeps and any global retention error (unavailable Drive inventory,
pending receipt revocation, or reconciliation failure) report `sweep_blocked`
with a null date; global-error reporting never enters the deletion function.
Reporting-only summary writes are best-effort and warn on stderr if they
fail; they cannot stop the sweep or hide its returned deleted list. The durable
deletion intent and confirmation retain their existing strict write contract.
The summary never carries `attempted_at`, `uploaded`, `verified`, `status`, or
`error`; backup history continues to select the terminal run-result rows without
treating reporting metadata as a lane error.

Drive pruning revokes receipts durably before trashing and restores survivors
afterward. An interrupted revoke is logged and raises a `jsonl-retention` job
note requiring reconciliation; while it is pending no receipt is built from a listing.
A wall-clock jump can advance both age measurements, and an external actor can
remove a final Drive copy after local deletion. The formal model documents and
demonstrates these limits; receipt age is not a trusted elapsed-time clock.

Archives staged before receipts existed have none, so the sweep could never retire them.
Each run with a live Drive inventory reconciles them: a local archive with no receipt gets
one only when the listing holds exactly one untrashed object of the same name, size and
`md5Checksum` as the local file. The receipt records `source: "reconciled"` and
`verified_at` set to the run's time, never earlier, so its 14-day clock starts at
reconciliation and it cannot delete anything in the run that writes it. An existing
receipt, including a legacy one, is never replaced. Runs report the names written in
`local_retention_reconciled`.

## Database Drive backup rule

See [Backup Strategy](backup-strategy.md#database-drive-backup-rule-read-only) for the rule, runtime settings and observability fields.

### Hybrid helper keep-warm

`BRAINLAYER_HYBRID_KEEP_WARM_S` sets the idle keep-warm interval (default 60 seconds,
jittered by 10%). The serial helper reads one vector by cached primary key between client
connections. It never runs a tick concurrently with a request. The tick no longer embeds a
query: pinging the model every minute held the MPS weights (~2.4 GB) resident forever, which
the idle tiers below replace.
`BRAINLAYER_HYBRID_KEEP_WARM_DEADLINE_S` bounds each tick (default 10 seconds);
a wedged tick exits with code 75 so BrainBar can respawn the helper. Tick failures are
logged; successful ticks record CPU and wall time in memory without logging.
After two consecutive tick overruns, helper respawns defer keep-warm for 5 minutes,
doubling on further overruns up to 15 minutes. A successful tick resets the streak.
Real requests keep their normal deadline during this cooldown. The small counter and
retry time persist per daemon socket under `$XDG_CACHE_HOME/brainlayer/` (default
`~/.cache/brainlayer/`), so a helper respawn cannot reset the backoff. Persistence failures
are logged. The vector read warms a bounded sample, not the whole binary KNN index;
the first tick selects its sample, subsequent ticks use a direct primary-key lookup.
Both settings require finite positive seconds; invalid values use the defaults.
On a search-canary timeout, health-check healing pings the daemon with the same configured
socket timeout as the canary, allowing for a busy serial request queue. A responsive daemon
keeps its connections while only its identified hybrid-helper child is recycled.

### One embedder per Mac (hybrid helper embed service)

The BrainBar hybrid helper is the Mac's one embedding service. After it listens, it publishes
a symlink `embed.sock` beside the resolved database (override with `BRAINLAYER_EMBED_SOCKET`)
pointing at its socket, and removes it on exit if it still points there. `brainlayer index`,
drain and the hotlane encode through it (`embed_passages` / `embed_query` requests, float32
little-endian base64 vectors), so they hold no model of their own. The vectors are
byte-identical to an in-process encode on the same device. `BRAINLAYER_EMBED_SERVICE=0`
turns routing off for a process. The client only talks to a socket (and pointer) owned by the
current user and not writable by group or others, and it rejects any response whose vectors are
not the model's dimension, contain a non-finite value or are all zero; a rejected response takes
the fallback below and is never stored.

When the service cannot be reached, the client encodes in-process behind a cross-process
advisory lock (`$XDG_CACHE_HOME/brainlayer/embed-fallback.lock`), so at most one fallback copy
exists per Mac. It logs `embed service unavailable (...)` at WARNING (rate-limited to one line
a minute with a suppressed count), retries the service every 5 seconds, and releases the
weights `BRAINLAYER_EMBED_FALLBACK_LINGER_S` after its last batch (default 30 seconds). The lock is
held for the whole in-process encode. A passage fallback encodes on the device the service uses
for passages (MPS when available), whatever device the caller asked for, so stored vectors do not
depend on whether the helper was up.

The helper can divide large full-text scans among up to four SQLite readers. Set
`BRAINLAYER_FTS_READERS` to 1–4 to choose the maximum, including the original reader.
The default is four, or two on Macs with fewer than eight performance cores or an
unavailable core count. On macOS a scan is shared by default only while the Mac has one
idle core for each reader; a value set here turns that check off. Set it to 1 to keep
all scans on the original reader.
The search pool shares one set of extra readers, opened on demand with 8 MiB of page
cache each, within the pool's cache limit. They close after `BRAINLAYER_HYBRID_IDLE_UNLOAD_S`
seconds without a split scan. If the readers cannot confirm the same snapshot, the
original reader runs the statement under the same deadline.

The helper keeps two tiers of the same fp32 bge-large weights. Idle, it holds a CPU copy whose
safetensors pages are file-backed (~0.4 GB footprint). The first query after idle is answered
on CPU (~110-170 ms), and the helper then loads the MPS copy between connections. The MPS copy
serves queries and every passage batch until `BRAINLAYER_HYBRID_IDLE_UNLOAD_S` (default 300
seconds) passes with no use, and then it is released. After a process's first load, every reload
reads the local model cache only and never the network; if that fails, the helper keeps serving
on the CPU tier, logs a warning and retries the promotion after 300 seconds. The health-check canary
(`agentopology`, one result, no filters) always runs a real encode on whichever tier is resident,
and it never promotes or resets the idle clock. A canary that falls back to FTS because the
embed failed is reported as `brain_search_canary_embed_failed`. Tier changes are logged to the
helper's stderr, which BrainBar inherits.

The MPS copy is only for a Mac someone is using. The helper reads the system user-idle time
(`HIDIdleTime` from `ioreg -c IOHIDSystem`, cached for 5 seconds and refreshed off the request
path). Once there has been no keyboard, mouse or trackpad input for
`BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S` (default 600 seconds, twice the idle-unload window), the Mac
counts as unattended: nothing promotes, queries and passage batches encode on the CPU copy, and a
loaded MPS copy is released at the next gap between connections. A headless Mac is always
unattended. If the idle time cannot be read, the helper treats the Mac as unattended and logs a
warning once. `BRAINLAYER_HYBRID_MPS_POLICY` overrides this: `auto` (default), `always` (the MPS
behaviour above regardless of presence) or `never` (CPU only). Passage vectors made on the CPU
copy are stored like MPS-made ones. Measured on an M1 Pro on 11 Dec 2026, on the shipped path:
3,000 real chunks were written once on CPU and once on MPS through `embed_chunks` and
`VectorStore.upsert_chunks` into separate DB copies (float and binary vector tables). The stored
vectors agreed to a minimum cosine of 0.99999999996. Then 60 real prompts went through the helper's
`brain_search` path (binary KNN candidates, float rerank, FTS fusion), each in a warmed process.
Every prompt returned the same top 10 in the same order, both for an MPS query against either
index and for all-CPU against all-MPS. A passage fallback still encodes on MPS when available.

`BRAINLAYER_MPS_MEMORY_CAP_GB` (default 4) is applied before the first MPS allocation as a
fraction of the recommended working set. A batch that hits the cap is split in half and retried,
and the MPS cache is emptied after every batch. `0` disables the cap.

PyTorch packs large MPS tensors into shared 1 GiB blocks of graphics memory. On supported builds,
BrainLayer gives each tensor of 10 MiB or more a block of its own size, so less stays unused.
Your `mps_large_alloc_threshold_mb` value in `PYTORCH_ALLOC_CONF` takes precedence, and other
allocator settings are preserved.

### Optional local reranking

Run `brainlayer rerank-model --fetch` to download the pinned public
[cross-encoder/ettin-reranker-32m-v1](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1)
(Apache 2.0, about 127 MB of weights) into the Hugging Face cache without a token.
`brainlayer rerank-model --check` verifies the files offline. The helper never downloads
anything. To disable reranking, put this line in `~/.config/brainlayer/brainlayer.env`
(or the file named by `BRAINLAYER_ENV_FILE`).

```sh
BRAINLAYER_RERANK=off
```

The change takes effect at the next search. Set the value to `on` to re-enable it.
The file wins over the process environment. If the file becomes unreadable, the
helper keeps the last setting and reports `settings_error` in its reranker status.

With the model installed, the helper reads each of the first 20 notes alongside the
question (256 tokens per pair) before cutting the list to the requested length.
For questions of five or more words, it also reads up to ten more eligible notes
closest in meaning. It uses the first 16,384 characters of the question to choose
a passage and sends the first 2,048 characters with each passage to the model.
It selects a passage by matching distinct question words, giving rare words more
weight. A passage can start at a match if that improves the score. Ties keep the
previous choice with its surrounding context. For notes over 32,768 characters
it examines the first and last 16,384 characters.

For questions of five words or more, search adds “No strong match” and `weak_match: true`
only when every note shown scored 8.6 or lower. Search skips the warning if it found an
exact opening on the page, the word or meaning search was incomplete, or the answer
includes stored facts or could not read them. The warning often catches a missing subject but can miss a familiar
subject whose answer is absent. The same notes still appear in the same order.

An exact opening keeps its position within its group even when only one note
matches the words. Near copies move back only within the same group. The helper
places quarantined notes behind ordinary notes. It treats checkpoints the same
way unless you explicitly request them. Later notes keep their order.

The helper skips reranking for origin order, stored agent ranking profiles and
recency questions. It recognizes the whole words and phrases `current`, `latest`, `recent`,
`today` and `this week`. They also trigger the same seven-day search and scoring rules when
recency ranking is enabled. Command-line searches skip the local model.

The helper warms a CPU copy at startup and keeps it when it loads an MPS copy
between requests. It drops the MPS copy when the embedder goes idle. A failed
device waits five minutes before retrying. If MPS fails, the same search can use
the CPU copy. Without a working model, search keeps its original order.
The helper's `status` reports the serving device and failures under `rerank`. `brainlayer doctor` checks
the local files and runs a small CPU example when the model is enabled and present.

### Vectors from another model (`brainlayer repair-vectors`)

Vector search compares vectors, so every stored vector must come from the indexing model. Another
model's vectors can have the same length and look valid, but search cannot find those notes. Two
old one-off scripts could cause this. Both now refuse a BrainLayer store before they change anything
in it, and so does `reembed-backfill` with any other model. The offline ChromaDB importer embeds
such vectors again; a text that cannot be embedded is imported without a vector and counted.
`reembed-backfill` fills missing vectors only, so it does not repair these.

The test needs no model: it compares each vector with a fixed reference direction. It is a heuristic
that separates the models seen so far, not proof of who wrote a vector. The refusals go by the
model's name, which does not prove its weights either; `run` also tests every vector it is about to
write.

- **`brainlayer doctor`** is the cheap check. It warns with `foreign_vectors` when BINARY vectors
  fail the test, and reads only that table: about 260 MB for 2 million notes, 1 to 9 seconds
  depending on how busy the disk is. It does not see a wrong float vector beside good bits, a pair
  that does not match, or a missing row. A store without a binary table is not checked.
- **`brainlayer repair-vectors check`** reads both tables (about 8 GB more) and counts every kind:
  `foreign_float`, `wrong_binary` (another model's bits, or bits that are not the float vector's),
  `missing_float` and `missing_binary` (one of the two rows is gone). `bad` is their sum. A note with
  no vector at all is not counted: that is `reembed-backfill`'s job.

`census` lists what `check` counts, and `run` repairs all of it.

| Step | Command | Writes to the store |
| --- | --- | --- |
| List the notes | `brainlayer repair-vectors census --file ~/.local/share/brainlayer/vector-repair/<name>.db` | no |
| Dry run | `brainlayer repair-vectors run --file <file>` | no |
| Repair | `brainlayer repair-vectors run --file <file> --apply [--limit N]` | yes |
| Count what is left | `brainlayer repair-vectors check` | no |
| Undo | `brainlayer repair-vectors undo --file <file> [--apply]` | with `--apply` |

- **The file** (mode 0600) holds the row list and, once notes are repaired, their old vectors.
  Allow about 5 KB per note. Keep it for as long as you may want to undo. It holds ids, hashes and
  vectors, no note text. Keep a second copy of the file after the last run. If `run --apply` finds
  markers for this repair missing from the file, it stops. Resume with the newest copy.
- **Stopping is safe.** Each write replaces the float and binary vectors of up to 16 notes
  (`--write-batch`) in one transaction. Run the same command again to continue.
- **Whose write it was** is recorded in the store: each repair adds a marker row to the table
  `vector_repair_marks` in the same transaction (the repair file's random id, the note's id, and the
  row ids and hashes of both new vectors). The first repaired note makes the table; census, check and
  dry runs never do. Undo removes the markers, except those counted in `markers_kept`, and, with the
  last one, the table. It takes about
  200 bytes per repaired note until then, and nothing else reads it.
- **Backups and replaced stores.** A copy of the store carries its markers, so undo works on a backup
  taken after the repair. Before restoring anything, undo checks every saved pair against its census
  hash and requires a saved pair and census entry for every marker with this repair ID. A damaged pair
  or an incomplete copy stops undo with all markers intact. Extra saved pairs from interrupted writes
  are allowed. On a store without this file's markers `undo` changes nothing: it reports the
  notes that already hold their old vectors, or refuses. `run` compares every note with the census first.
- **One at a time.** A second `run --apply` or `undo --apply` on the same store is refused. The lock
  is the empty file `<store>.repair-vectors.lock`; leave it in place.
- **Changes from outside.** The command stops, with whole pairs written, when the store file is
  replaced or a vector table is made or removed while it runs.
- **Mass change:** `run --apply` refuses when the census lists more than 15% of the active notes that
  have a vector. Pass `--allow-mass-change` if you mean it.
- **Disk space** is checked before encoding and again before each write batch of `run` or `undo`.
  Each disk must have 2 GiB free plus about 5 KB per remaining note for each file it holds
  (the store and the repair file).
- **Other writers** get the store between writes (`--pause-ms`, default 50). No lock is held while
  the model runs.
- **Skipped notes:** a note whose text or vector changed after the census is counted as `changed`
  and left alone. Make a new census to pick it up. Archived, superseded and aggregated notes
  (`inactive`), notes without text and doctor's own probe notes are never repaired.
- **A text the model cannot embed** is counted as `rejected` and skipped. After 64 in a row the run
  stops, because then the model is the problem. On `run --apply`, only successful repairs count
  toward `--limit`. A dry run counts eligible notes without loading the model.
- **Undo** restores the vectors from just before each write, byte for byte, and only where the note has
  this file's marker, is active, and its text, both vectors and their rows are still as the run left
  them. Before writing, `undo --apply` checks the repair file with SQLite's `integrity_check`.
  A dry run does not do this check, so test the second copy with
  `sqlite3 <copy> 'PRAGMA integrity_check'`.
  A changed note counts as `changed`. If only the text hash differs, undo keeps the marker and
  reports it in `markers_kept`. If the hash in the file was damaged, retry with an intact copy.
  A note without a marker is `not_ours`. After a crash, run the same command again.
- **Counts:** `run --apply` and `undo --apply` print the rows written per table and the number of bad
  notes before and after. Each of those two counts is a full `check`.
- **Memory:** `run --apply` loads its own copy of the model, under `BRAINLAYER_MPS_MEMORY_CAP_GB`.
