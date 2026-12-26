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

The UI waits while maintenance or backup work is running. The helper also
checks the job snapshot and process list. The app retries a waiting update
after 60 seconds once the busy check clears. It uses the same operation
and copied helper.

Once the installer has exclusive custody, it asks the resident supervisor to
drain its continuous jobs. It refuses to proceed while an interval job is
still active. The helper then stops BrainBar and drains its children before
the formula upgrade.
The helper saves the current LaunchAgent plists before the formula upgrade.
After signature verification and consolidation, it saves the current plists
again for the cask reinstall and backs up the old app. After the cask reinstall, it checks
the plists, verifies the bundle signature and Gatekeeper assessment, and carries
the old approval. The final activation verifies a real MCP handshake. The helper
then checks the installed bundle version.

If the formula upgrade fails, the helper compares the resolved Homebrew keg
path and inode with its pre-upgrade snapshot. It reactivates the old app and
records `failed` if the same keg passes signature verification. A moved keg,
failed signature verification, or failed consolidation requires recovery.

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

**Launch admission.** The supervisor takes a shared, nonblocking
`update-custody.lock` before each keg Python bootstrap. Interval jobs inherit
the lock until exit. Continuous jobs release their copy after registration and
the installer drains these jobs before the swap. Their scheduler checks
admission again before restarting. After signatures pass, an owner-bound receipt
allows the verified replacement supervisor to start its continuous jobs for
consolidation readiness. The existing activation lock is unchanged.

The Swift launchers, Python job admission, and fleet watchdog check
the same kernel flock. When the shared lock is available, launch can proceed
even if an old receipt names a PID now used by another process. The supervisor
requires both exclusive custody and a live PID for owner-bound operations.
An `update-state` receipt records progress and recovery information.

Drive auth, maintenance retry, and job probes report an in-progress update
when a launch is deferred. Hybrid search reports the deferral and returns local
database results. A waiting update can also be cancelled in BrainBar.

**Approval.** After the cask step the helper runs the same gates as the release
installer (`brainlayer-update-brainbar.sh`): `codesign --verify --deep --strict` and
a Gatekeeper assessment that reports `accepted` and `Notarized Developer ID`. A
failure rolls back. When the old app carried the user's approval flag (0x40) and the
signing identity is unchanged, the flag is written onto the new quarantine value;
quarantine provenance is kept, never stripped. Otherwise the first launch asks.

**A copy outside the LaunchAgent.** `brew upgrade --cask` opens an app again
through LaunchServices, but only an app whose cask says it quits, as BrainBar's
does (25 Dec 2026, on the M1, from `brainlayer-update-brainbar.sh`).
`brew reinstall --cask`, which this helper runs, does not reopen it. BrainBar
exits when another copy runs, so activation used to fail with "running
executables do not match" and unload the daemon as well.
`brainlayer brainbar activate`, run by hand, by the release script or by this
helper, now looks for such a copy before it changes any job. The supervisor's
automatic activation (`--automatic`) does not: a person may have opened that app,
so it is never asked to quit. The look reads the process table through libproc and
picks only this user's processes whose executable path is the installed
`Contents/MacOS/BrainBar` and whose PID is not the job's. It checks the process,
its path and the installed file again, sends SIGTERM, and waits. Everything
together takes at most 10 seconds. It never sends SIGKILL. The receipt lists the
PIDs whose exit is confirmed in `stray_copies_ended`. If a process or launchd's
answer cannot be read, or the installed file changes during the look, nothing is
stopped, the receipt says why in `stray_copies_unknown`, and activation goes on as
before. If the exit is not confirmed in time, activation fails at stage
`stray_copy` and leaves both jobs as they are. A copy that did not quit is named
by its PID: quit it, then activate again.

**Rollback** stops the replacement, stages it, and moves the saved bundle back
into place. The helper re-registers the restored app with LaunchServices,
restores any missing plists, and verifies activation before archiving the failed
replacement. Custody releases when the installer exits. If restoration fails,
the recovery instruction in `update-state` prevents an automatic retry.

**Retention.** The old app is staged in a hidden `.pending` directory under
`Backups.noindex`. The helper attempts LaunchServices unregistration when it
stages a copy and after deleting one. It retains the previous app after success
and failed replacements after rollback, normally as ZIPs. If archiving fails,
the retained copy stays staged and the verified app keeps running. If pruning
fails, the pending record keeps each new copy queued for a later cleanup attempt.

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
The live gate is the M1 in-app update from 1.6.19 to 1.6.20. Compare the
Python crash report inventory before and after and require zero new reports.
The 1.6.18 to 1.6.19 hop starts with the older supervisor and uses its installed
helper. Release workers must use that helper for this hop. The 1.6.19 helper
requires the new supervisor's drain command.

Cancellation is accepted before the helper stops BrainBar. Once the stop starts,
the helper continues to completion or recovery. The state file contains operation
identity, last step and outcome. `update.log` contains command output. Dead lock
owners can be reaped, but their unsettled state still refuses a new install.

**Interrupted update recovery.** Inspect the recorded step and confirm the
installer has exited before intervening. The supervisor drain is tied to the
installer's exclusive custody and has no separate resume command. If the
attempt reached the formula step and stopped before consolidation finished,
verify the installed keg's signatures and finish consolidation before trying
activation. Keep any existing LaunchAgent plists. Restore missing ones with
`cp -p` from `Backups.noindex/LaunchAgents-<operation>` for a cask interruption
or `Backups.noindex/LaunchAgents-before-formula-<operation>` for an earlier
interruption.

Check the installed BrainBar version. If it is the new version and activation
with `brainlayer brainbar activate --verify --timeout 90` succeeds, keep the
installed app. If recovery needs the old app, check the `Rollback copy:` path in
`update-state` or `update.log`. For a completed update that kept a staged
backup, append `/bundle` to the directory recorded in `last-backup`. If backup
cleanup is pending, the last line of `last-backup.new` identifies the newest copy.
If the staged bundle exists, stop both BrainBar services and move any resident
bundle aside. Set `staged_bundle` to the saved bundle path, then restore and
verify activation.

```sh
mv "$staged_bundle" /Applications/BrainBar.app
/opt/homebrew/bin/brainlayer brainbar activate --verify --timeout 90
```

For manual recovery from a retained ZIP, use an empty scratch directory on the
Applications volume. The archive carries resource forks and extended attributes.
With the services stopped and the resident bundle moved aside, verify the
extracted bundle and move it into place.

```sh
ditto -x -k --rsrc --extattr --qtn "$backup_zip" "$scratch"
codesign --verify --deep --strict "$scratch/bundle"
mv "$scratch/bundle" /Applications/BrainBar.app
/opt/homebrew/bin/brainlayer brainbar activate --verify --timeout 90
```

A pid-less lock or unknown contents in `update.lock` require operator inspection;
neither is assumed stale. A failed reap releases the reaper lock. Interrupted
mutation remains refused until the release operator verifies bundle, cask ledger
and daemon identity and settles the attempt. An automated `--settle` mode is
deferred from v1. Never clear custody merely because the PID is gone.

Formula rollback is outside v1. After a successful formula upgrade, a restored
app runs with the upgraded formula. `HOMEBREW_NO_INSTALL_CLEANUP=1` retains the
previous keg. Keg rollback and compatibility remain the release operator's
responsibility.

Tests inject feed, clock, launcher, brew, process sampling, app root and keg.
They never install software, restart services or connect to production data.
The opt-in `BRAINBAR_UPDATE_NETWORK_PROBE=1` test checks only the public feed.
Offscreen renders use invented versions and no windows. Installed update proof
belongs to the release mission.

The shared script must remain executable in git, the wheel and the installed
package. The app resolves and checks it off the main thread before showing Update.

Release acceptance must prove the detached helper survives bootout of the running
app LaunchAgent and completes activation end to end. Unit tests do not establish
that process-group behavior.

The updater render regression covers resting, transient up-to-date, checking,
offer, pressed offer, Later-hidden, waiting for a job, unknown job status,
pre-mutation install, installing, cancelling, long recovery, installer unavailable,
tap pending and failed check. It renders the 440 pt Settings row and 900 pt header
in dark and light, plus the 480 pt Settings content for recovery.
