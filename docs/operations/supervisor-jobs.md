# Consolidated daemon command manifest

Status: source wiring only. Installation and migration activate this in PR5; importing
these modules never starts jobs or changes LaunchAgents.

Run `python -m brainlayer.supervisor_jobs --manifest /absolute/jobs.json` under the
installed keg interpreter. `--socket /absolute/control.sock` overrides the shared
`BRAINLAYER_SUPERVISOR_SOCKET` resolver. TERM/INT/HUP invoke the existing bounded
shutdown and custody guard.

The manifest is a private regular file (0600), keyed by legacy launchd label. Each
record has `enabled` (boolean), `plist` (the rendered plist dictionary), and optional
`run_timeout` (positive seconds). Example shape:

```json
{"com.brainlayer.watch":{"enabled":false,"plist":{"Label":"com.brainlayer.watch","ProgramArguments":["/absolute/env-run","/absolute/brainlayer","watch"]}}}
```

PR5 records operator/configuration state before archiving plists. The daemon preserves
argv, environment gates, output/error paths, working directory and exit grace from
that snapshot. It adds the control socket path to child environments, enabling the
existing dual-mode heal adapters. Calendar and retired labels are refused here.

Resident children retain monotonic crash backoff. `StartInterval` children pair their
monotonic deadlines with wall-clock deadlines from their last start, including time asleep
on macOS. Either clock reaching its deadline makes the run due, so a backwards wall-clock
adjustment cannot postpone it. An overdue job runs once
on resume without replaying missed ticks, and never overlaps its previous group. An exit
first observed after wake does not postpone the overdue run by another interval.
Process and cleanup bounds remain monotonic. A run deadline terminates and reaps its owned group, leaving sibling children
running. Exit 75 is deferred rather than counted as failed. Status retains the last exit
code and start time, and supplies the next deadline as an epoch timestamp.

Overdue or blocked periodic runs emit `interval-delayed` to `operation-events.jsonl` and
a warning to the daemon log, naming the component, delay and reason (scheduler gap,
pause/OFF state, startup, prior run, cleanup/backoff, or maintenance lease). Identical
blockers repeat at most once per minute; successful starts reset that suppression.

Child policy is established after custody registration and before exec: file limits,
nice priority, Darwin background state and disk I/O policy. Standard children clear
inherited background state. Jobs that can hold the store's write lock, and the watcher, are
Standard with normal disk I/O and give way through nice only. Unknown plist keys or unsupported policy values are errors;
BrainBar bundle association belongs to the consolidated launcher, not a child process.
Each child's crash backoff preserves its ThrottleInterval. The supervisor launcher must
start at nice 0 so children can adopt their own nice values without privileged elevation.
Children receive HOME/USER/LOGNAME/SHELL/TMPDIR/encoding plus a safe PATH, then explicit
plist environment and control endpoint; arbitrary supervisor variables are excluded.

Intervals use monotonic time: elapsed-time ticks resume after wake, run once when due,
and schedule the next run without catch-up. They do not promise wall-clock cadence while
asleep. Timeout failure history resets only after a successful/deferred interval exit.
Disabled/paused intervals have no next-run deadline; cleanup refusal retains custody,
records an error and retries without stopping the supervisor or spawning duplicates.

Child startup (including log opens, process creation and durable custody registration)
and custody removal run in executor workers, with one shared journal writer. Status
does not advertise a gated startup PID as ready. Pause and shutdown wait for an
in-flight startup before acknowledging group quiescence. Cancelling a worker's waiter
does not release the journal lock while its write is still running.

Heartbeats remain on the event loop with a 120-second guard timeout, shared by the daemon
and the maintenance calendar. `BRAINLAYER_SUPERVISOR_GUARD_TIMEOUT_SECONDS` (env file or
environment, 10–900) overrides it; any other value fails startup instead of falling back.
It was 30 seconds until background jobs under host load stalled 31–36 seconds and the
guard SIGKILLed live parents. A dead parent is still reaped at once on pipe EOF. Slow
I/O can finish without starving loop progress. Each executor operation has a
120-second budget; while an operation is overdue the supervisor withholds heartbeats,
so a permanently stuck worker also triggers the guard, one guard timeout later. A wedged event loop cannot
send heartbeats at all. The guard retains group custody and the existing bounded
quiescence/EOF cleanup protocol in both cases.

Guard readiness allows 30 seconds after process creation for interpreter/import
startup, independently of the heartbeat timeout. Timeout, EOF and an unexpected
readiness byte report distinct startup errors with parent and guard PIDs. Expected
control-client disconnects during reply/close are ignored without replaying mutations.

## CLI consumers

`brainlayer daemon --manifest /absolute/jobs.json` starts the daemon. The command
`maintenance-calendar [--date YYYY-MM-DD]` passes CalendarPlan directly to its singleton with separate custody,
sibling keg CLI and packaged wrappers. Override `--lib-dir`/`--state-dir`/`--logs-dir`; set `BRAINLAYER_SUPERVISOR_SOCKET`.
`jobs component NAME status|restart|env|logs` uses legacy plists until archival, then owner-only control;
`--socket`/`--manifest` select fixtures. Restart honors OFF/disable/pause; env/log actions return paths only.
JSON traces the legacy label, evidence source and definition; live keg verification remains separate.

The calendar's `runs.jsonl` publishes an interim summary as `event: "progress"`
before each child starts. It carries `status: "running"`, `complete: false`, the
`running_step`, its Unix `step_started_at`, the attempt's `runner_started_at` and
`scheduled_date`, and a `results` map of finished steps. While a backup upload
runs, a health reader may report those completed results and the running backup
instead of requiring a terminal summary; no reader shows them yet (BrainBar and
the observability producer skip `progress` rows). Progress is an observation at
that time, not a liveness heartbeat or proof of upload completion: a failed
progress write is logged and never changes the night. Only `event: "summary"`
ends the attempt; its existing fields and completion rules are unchanged.

The macOS daemon adds an hourly `transcript-backup-recovery` component when its
manifest contains the configured observability environment. It runs
`maintenance-calendar --recover-transcripts` with the same calendar custody directory.
Under that lock, a verified upload or verified no-op receipt less than 24 hours old
skips recovery. Missing, invalid, future, failed and local-only receipts do not.
Otherwise only `jsonl-backup` runs; indexing, maintenance and database backup are
excluded. Existing disable/pause gates still apply. Failed uploads retain failure
receipts and retry on a later interval; recovery does not replace nightly coverage
in the calendar journal. Reinstall/restart the consolidated daemon after upgrading
to activate this component; an unchanged manifest needs no rewrite.

Full calendar invocations reserve priority before acquiring custody. If recovery
is already running, the full invocation waits for its bounded runtime and shutdown
instead of losing that scheduled opportunity. Further recovery attempts and duplicate
full invocations cannot pass the reservation. Waiting happens before any calendar
step starts, so it never replays completed indexing, maintenance or backups.
The wait uses a suspend-aware elapsed deadline derived from the transcript step
and the recovery supervisor's runtime/exit bounds, plus guard startup/shutdown.
An exhausted wait records `calendar-admission-timeout` and exits nonzero without
starting workers; unresolved custody never permits concurrent work. This follows
the actual calendar invocation without assuming a particular launchd schedule.


BrainBar cask recovery is a formula-supervised `brainbar-activation` interval worker.
The cask upgrade stops BrainBar; the supervisor re-activates it automatically after brew exits.
It attempts each Info.plist GitCommit/version once, with durable failure suppression and a
visible `brainbar-activation` job alert. Manual retry: `brainlayer brainbar activate`.
See [activation and deploy-local-prod](brainbar-service-install.md#supervisor-recovery-and-deploy-local-prod-step).
