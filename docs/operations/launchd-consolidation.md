# Explicit launchd consolidation

Install the release containing migration, revert and wiring before activation.
Run installed `brainlayer/launchd/install.sh consolidate` for BrainLayer Daemon and Maintenance. Signatures, Spotlight layout, interpreter, rendered plists and helper syntax are checked first.
Same-keg replay with unchanged helpers leaves writers running. A changed keg or a helper upgrade
restarts the supervisor. Consolidation replaces recognized release copies and refuses local edits.
On macOS, a first consolidation takes each component's resource policy from this release's templates, not from
the plists it replaces. A `Nice`, `LowPriorityIO`, `ProcessType` or `SoftResourceLimits` that an operator edited
by hand is replaced too. A disabled job stays disabled, and a revert still restores those plists byte for byte. A changed keg also reconciles existing components' `Nice`, `LowPriorityIO`, `ProcessType` and
`SoftResourceLimits` from its templates. Commands, environment, paths, schedules and enabled states
retain their journaled values. The restart journal records old/new manifest hashes and the policy
diff; successful changes print to stderr and remain in `policy_reconciliations` in `migration.json`.
Interrupted restarts accept only the two journaled manifest versions; failed restarts restore the
old policy before verifying the fallback supervisor. Unrelated manifest edits still refuse.
Components with no keg template retain their journal-pinned policy and log
`<label>: policy unchanged: no keg template`; other components still reconcile.
A template with a different label remains a hard refusal.
Off macOS, each component retains its complete journal-pinned policy and logs
`<label>: policy unchanged: non-Darwin platform <platform>`; launchd templates
can contain resource settings that the non-Darwin supervisor child cannot apply.
Use `install.sh consolidation-rollback` to restore journaled legacy definitions, markers and runtime states; the journal remains. Interrupts print recovery guidance and return nonzero.
Legacy targets (`all`, individual jobs, `load`, `unload`, `remove`, watchdog commands) refuse supervisor-owned or unknown phases and share installer/migration custody. They reopen after `reverted` or `rolled_back`.
Activation requires review, merged prerequisites and real serving/sleep-wake proof on both Macs. Scratch tests do not establish installed or native acceptance.

## Returning to an older release after a helper change

An older installer may refuse newer helper bytes. While the current release is still installed
and maintenance is idle, run its `brainlayer/launchd/install.sh consolidation-rollback` first.
This restores the journaled legacy jobs and helper copies. Stop if rollback fails. Save any
local edits and follow the reported recovery instructions before retrying. Once rollback succeeds,
install the older release, run its `install.sh consolidate` and verify the supervisor as below.
If a failed upgrade already reported a successful automatic fallback, the previous keg's
helper copies were restored with it. Verify that keg and supervisor before proceeding.

## Upgrade order on consolidated Macs

1. Before the formula can move `opt/brainlayer`, confirm the maintenance calendar is idle:

   ```bash
   launchctl print "gui/$(id -u)/com.brainlayer.maintenance"
   ```

   Require a successful print of the loaded job with no `pid = ...` line. Any PID means the calendar is active: wait for it to finish and check again; do not interrupt its backup upload. A failed print is unknown, not idle: stop and reconcile it. Recheck immediately before the formula upgrade. This snapshot does not reserve the maintenance window; if a calendar run can start before consolidation finishes, defer the upgrade.
2. Before upgrading, record the Homebrew Node path and its `--version` result. Check
   `$(brew --prefix)/bin/node`, falling back to `$(brew --prefix)/opt/node/bin/node` for an
   unlinked Node keg. Record a startup failure as pre-existing, absence if neither is
   installed, or an unmeasured baseline if no check ran. Continue the BrainLayer upgrade
   with the recorded baseline. Explicitly upgrade the formula with
   `brew upgrade --formula etanhey/layers/brainlayer`.
3. Immediately run the installed `brainlayer/launchd/install.sh consolidate`. Its signature/interpreter
   preflight must pass before any restart. A keg change re-pins the daemon interpreter and restarts
   the supervisor onto the new keg. Do not start another maintenance task in between. If consolidation
   refuses because the calendar became active, stop the deploy.

   With #1316, the post-flip/pre-consolidate window intentionally shows critical `job_scan_failed` ("keg mapping unavailable"), with no restarts; consolidate clears the ambiguity, and kickstarting the daemon is not a remedy.

   If the daemon's `runs` count climbs with exit 0 after the flip (inspect `launchctl print "gui/$(id -u)/com.brainlayer.daemon"`), stop the deploy and repoint opt to the prior installed Cellar keg that matches the receipt. Replace `<prior>` with that version:

   ```bash
   ln -sfn "../Cellar/brainlayer/<prior>" /opt/homebrew/opt/brainlayer
   ```

   Never kickstart the daemon. Leave the calendar/upload untouched and reconcile the failed deploy before retrying.
4. Verify actual installed keg signatures/imports and the new supervisor: the lifecycle health scan must have `scan_error: null`, and `brainlayer jobs component watch status` must report `source: supervisor`. Confirm the receipt names the new keg, resolving a relative `keg` against the parent of `opt/brainlayer`. Stop on any gate failure.
5. **Required harness gate, after installed verification and before the cask.** From a trusted
   BrainLayer worktree at the release commit, with the operator's normal login environment, run:

   ```bash
   /opt/homebrew/opt/brainlayer/libexec/venv/bin/python scripts/harness_probe.py --output "$HOME/harness-probe-$(date -u +%Y%m%dT%H%M%SZ)"
   ```

   Require exit 0 and all six required rows PASS. Any FAIL, missing harness, missing app/T3 adapter,
   partial selection, or missing ingest proof blocks the cask and the convergence claim. Preserve
   the private `results.json` and `table.md` in the release receipt; never publish raw harness logs.
   Run first on the MBP, then over `ssh m1` in that user's normal login environment. This runs fresh
   sessions with real user config and tiny tagged stores; it must not change services or config.
   See [the receipt template](release-receipt-template.md) for proof limits and required fields.
6. Upgrade the cask only after verification and the harness gate pass. Complete the normal
   activation checks. For a formula-only release, use the verified supervisor as the service check.
7. Record the installed Node result after Homebrew and service verification finish:

   ```bash
   keg="$(brew --prefix etanhey/layers/brainlayer)"
   verifier="$(find -H "$keg" -path '*/brainlayer/launchd/release-verify-signatures.sh' -print -quit)"
   node_status=0
   bash "$verifier" --homebrew-node "$keg" || node_status=$?
   printf 'Homebrew Node probe exit: %s\n' "$node_status"
   ```

   Compare the result with the baseline. If working Node now fails to start or an installed Node
   disappeared, withhold release acceptance and leave the verified BrainLayer services running.
   A healthy baseline also requires a successful final probe. If the final probe cannot measure
   Node, keep BrainLayer running and withhold acceptance until the installed probe confirms startup.
   Report a continuing baseline failure as pre-existing. An unmeasured baseline cannot establish
   when a break began. A clean machine needs no Node installation.

On a first install, record the same Node baseline before `brew install --formula etanhey/layers/brainlayer`
or a cask install that pulls the formula. Run the installed Node check after Homebrew returns.

`brainlayer jobs restart --all --verify` skips `com.brainlayer.daemon` and `com.brainlayer.maintenance` while the migration journal phase is `migrating`, `migrated` or `reverting`, with reason `supervisor-owned: keg changes go through install.sh consolidate`. It does not restart or verify those labels. A skip receipt does not prove supervisor health or a successful keg upgrade; consolidation and the preceding gates own that proof.
With no journal, or `reverted` / `rolled_back`, legacy restart behavior remains. An unreadable journal or unknown phase refuses restart before commands. Other jobs retain their restart and verification checks.
