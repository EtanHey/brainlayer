# BrainBar updates

BrainBar checks the latest GitHub release and the `etanhey/layers` formula and
cask at launch and every six hours. Settings can check on demand. All three
versions must match before an offer appears. A failed check stays in Settings.
The offer persists across launches until installed or superseded. Later hides
the header offer for the current session; Settings retains it.

The Update button copies the installed `brainlayer/launchd/brainbar-update.sh`
resource outside the keg and bootstraps an independent one-shot launchd job
(`RunAtLoad`, `LaunchOnlyOnce`, unique label per launch). Release workers
can run that same shipped script with `VERSION OPERATION_ID`. Each operation
uses one version-independent lock in `~/Library/Application Support/BrainBar`.
A Ruby supervisor and its Bash child share an inherited OS file lock for the
whole attempt, including stale mkdir-lock recovery. Killing only the supervisor
does not release custody while the installer still runs. Its permanent lock file must not be unlinked.
The helper refreshes Homebrew metadata and rechecks both tap versions immediately
before the formula upgrade. It never pulls a source checkout or takes release
receipts. Homebrew runs noninteractively, with stdin closed and askpass disabled.

The UI refuses while the consolidated maintenance calendar or its backup,
upload, nightly or weekly job observations show
work running. The helper rechecks the fresh UI snapshot and the release installer's
maintenance/backup process sample before mutation. Busy work is allowed to finish;
the offer retries at the next scheduled six-hour check, using the same operation
and copied helper. The watcher flush is not fenced.

This is a preflight sample, not an admission lease. Work can start after the
last sample and encounter the same supervisor restart as a release installation.
A separate BrainLayer protected-operation admission follow-up is required to
close that race; see the UI overhaul phase-14 lead decision 2.

The helper stops BrainBar and drains its children before the formula upgrade.
It verifies the installed keg and consolidates services before saving the
LaunchAgent plists and backing up the old app. After the cask reinstall, it checks
the plists, verifies the bundle signature and Gatekeeper assessment, and carries
the old approval. The final activation verifies a real MCP handshake. The helper
then checks the installed bundle version.

A formula, signature, or consolidation failure leaves the old app bundle in
place. If the helper stopped BrainBar before that failure, the receipt requires
recovery. Verify the installed keg and finish consolidation before activation.

**Stop first.** The helper records existing BrainBar descendants by PID and start
time while it holds update custody. It boots out `com.brainlayer.brainbar` and `com.brainlayer.brainbar-daemon`, sends
SIGTERM to every process whose executable (argv[0], as launchd starts it) is inside
`BrainBar.app` (a process that only names a bundle path, such as `tail`, is left
alone), waits up to
`BRAINBAR_UPDATE_STOP_TIMEOUT` seconds (default 30), and sends SIGKILL only after
that. It never relies on Homebrew's quit: that is an AppleScript request that needs
Automation access, which a launchd job never has (on 24 Nov 2026 it failed with
"did not quit", the running bundle was moved, and the M1's socket stayed down).
The helper waits for the recorded descendants to exit before it starts Homebrew.
If a child stays alive past the deadline, the helper leaves the formula in place,
activates the old app, and reports that the child is still running. Before moving
the bundle, the helper checks both job labels and app processes again. Every
process scan's exit status counts: if `ps` or `launchctl print` fails, the process
state is unknown, nothing more is moved, nothing is activated, and the attempt ends
`recovery-required` with the activation command.

**Plists.** The cask uninstall trashes both LaunchAgent plists and its postflight
writes new ones. The helper copies both plists into
`Backups.noindex/LaunchAgents-<operation>` before the cask step and puts back any plist
the cask did not write, so the single `brainlayer brainbar activate --verify` call
always finds both. The copy is removed after a successful update. If putting a plist
back fails, activation cannot recreate it: the attempt ends `recovery-required`
with the saved plist paths and the exact `cp -p … ~/Library/LaunchAgents/` and
activation commands.

**One activator.** `brainlayer brainbar activate` already serializes callers on
`~/Library/LaunchAgents/.brainbar-activation.lock`: a manual caller waits and then
finds the bundle running, and an automatic caller defers. That lock covers only the
activation itself; between the cask step and that call the helper restores plists
and carries approval. The formula supervisor's 5-second auto-activation tick
therefore also takes a SHARED non-blocking flock on
`~/Library/Application Support/BrainBar/update-custody.lock` and holds it from its
first check until the activation child exits. While an update holds its EXCLUSIVE
custody, the tick defers. While a tick holds the shared lock, an update cannot take
custody: it takes a shared lock long enough to atomically record `waiting` for
this operation, then exits successfully before mutation. The app retries at its
next scheduled check without another click, using the same operation and helper.
A separate `update-wait.lock` serializes shared-lock contenders. A different
operation's non-terminal state (including `waiting` and `recovery-required`) is
never overwritten. If another updater holds exclusive custody, the helper exits
75 without touching its state. The shared lock excludes installer state writes
throughout the waiting receipt's read and rename. A flock dies with its holder,
so a SIGKILLed or panicked updater never blocks activation. A deferral longer than
15 minutes raises the `brainbar-activation-update` job alert, cleared when the
deferral ends. The fence
starts in the resident supervisor before the Python bootstrap. The activation
child inherits the shared lock through bootstrap and exit. The UI and daemon
also use the lock to admit keg subprocesses and defer when the update receipt
is unsettled. Drive auth, maintenance retry, job probes, and hybrid search
report the deferral. BrainBar uses its local database for search while hybrid
startup is deferred. The activation and fleet watchdogs defer recovery from
an unsettled mutation. A waiting receipt can be cancelled from BrainBar.

**Approval.** After the cask step the helper runs the same gates as the release
installer (`brainlayer-update-brainbar.sh`): `codesign --verify --deep --strict` and
a Gatekeeper assessment that reports `accepted` and `Notarized Developer ID`. A
failure rolls back. When the old app carried the user's approval flag (0x40) and the
signing identity is unchanged, the flag is written onto the new quarantine value;
quarantine provenance is kept, never stripped. Otherwise the first launch asks.

**Rollback** uses the same order: stop whatever runs from the replacement, move it
aside, restore the saved bundle and any missing plist, then activate and verify
again before pruning older failed bundles. Retention failures are non-fatal. A
failed restore leaves custody and its recovery instruction in `update-state`; it
never silently retries an unsettled attempt.

**Handoff to the new release.** The app copies the helper from the INSTALLED keg,
so the copy is always the old release's script. After `brew upgrade --formula`,
the helper execs the new keg's `brainlayer/launchd/brainbar-update.sh` with
`--custody-held --handoff VERSION OPERATION_ID` when that file differs and carries
the `# brainbar-update-handoff: 1` marker. `exec` keeps the pid, so the inherited
custody flock, `update.lock/pid` and the state file carry over; the new script
refuses unless the lock names its own pid and operation, and resumes at the
signature step. The installed version must already contain the pre-formula
quiescence and supervisor admission fixes for an in-app update to exercise both.
A helper that only takes over after the formula step cannot protect that step.
The live gate is an M1 update from an installation with those fixes. Compare the
Python crash report inventory across the update and require zero new reports.

Cancellation is accepted before the helper stops BrainBar. Once the stop starts,
the helper continues to completion or recovery. The state file contains operation
identity, last step and outcome. `update.log` contains command output. Dead lock
owners can be reaped, but their unsettled state still refuses a new install.
After an interrupted swap, inspect the recorded step and saved bundle before
manually settling state. The activation recovery command is:

```sh
/opt/homebrew/bin/brainlayer brainbar activate --verify --timeout 90
```

Formula rollback is outside v1. A restored app runs with the upgraded formula.
The previous keg is retained by `HOMEBREW_NO_INSTALL_CLEANUP=1`; its rollback and
compatibility remain a release operator responsibility. A restoration failure
is reported, not represented as a healthy old daemon.

Tests inject feed, clock, launcher, brew, process sampling, app root and keg.
They never install software, restart services or connect to production data.
The opt-in `BRAINBAR_UPDATE_NETWORK_PROBE=1` test checks only the public feed.
Offscreen renders use invented versions and no windows. Installed update proof
belongs to the release mission.

The shared script must remain executable in git, the wheel and the installed
package. The app resolves and checks it off the main thread before showing Update.
Backups and one retained failed replacement live under `Backups.noindex`.

A pid-less lock or unknown contents in `update.lock` require operator inspection;
neither is assumed stale. A failed reap releases the reaper lock. Interrupted
mutation remains refused until the release operator verifies bundle, cask ledger
and daemon identity and settles the attempt. An automated `--settle` mode is
deferred from v1. Never clear custody merely because the PID is gone.

Release acceptance must prove the detached helper survives bootout of the running
app LaunchAgent and completes activation end to end. Unit tests do not establish
that process-group behavior.

The updater render regression covers resting, transient up-to-date, checking,
offer, pressed offer, Later-hidden, waiting for a job, unknown job status,
pre-mutation install, installing, cancelling, long recovery, installer unavailable,
tap pending and failed check. It renders the 440 pt Settings row and 900 pt header
in dark and light, plus the 480 pt Settings content for recovery.
