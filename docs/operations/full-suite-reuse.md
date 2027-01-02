# Local full-suite evidence reuse

`scripts/run_tests.sh` reuses the full local pre-push **unit pytest invocation**
when a previous complete gate passed for the same Git tree and execution context.
The normal pre-push hook remains the entry point; no flag waives a gate.

The receipt is shared across linked worktrees through the Git common directory:
`brainlayer-full-suite-v1/<identity digest>.json`. A commit with a different SHA
but an identical tree can qualify, including a detached release worktree.
Changing the tree, marker expression, ignore arguments, Python version, installed
distribution versions, Python executable, host/platform or relevant environment
causes a miss. Checkout-relative paths normalize across worktrees. Other
environment values are represented only by a hash; their contents are never saved.
A fresh venv qualifies only if its context is equivalent; a mismatch runs the suite.
The full pytest command uses the receipt helper's exact `sys.executable -m pytest`.
The non-uv path cannot accidentally execute a different interpreter through a
same-directory pytest shebang. The normal uv path prepares its environment once
before coordination, then keeps that selected Python for receipt operations.

Only a clean checkout with the committed `tests/` root qualifies. Caller-provided
tree names and pytest selector/plugin environment overrides disable reuse.
Untracked files make a checkout dirty unless Git ignores them. This mechanism
assumes trusted local test execution and installed dependencies; it does not
sandbox code running as the owner or defend against a compromised owner account.

Receipts carry a passing result, exact identity and completion timestamp. They
expire after 24 hours; future timestamps, malformed, unsigned, tampered,
incompatible and non-owner-only evidence are rejected. Authentication uses a
repository-specific, owner-only random key under
`~/.cache/brainlayer/suite-keys/`, outside every checkout. Receipts are published
atomically only after the full unit invocation **and every remaining runner gate**
pass and the context is revalidated. Failure or interruption before promotion
cannot publish reusable evidence. Old timestamp-only `.full.ok` files never qualify.
Cache problems are reported and execute the suite normally.

Equivalent callers acquire one context-specific OS file lock before the unit
invocation. The gate process holds it through registration, isolated, Bun and
shell checks and receipt promotion. A waiting caller revalidates its context,
then reuses only a published success and runs all its own ancillary checks.
Independent contexts use separate locks and can run concurrently. Failure or
death before publication leaves no reusable success; the surviving waiter can
become producer. In-progress evidence never qualifies. Tests and helpers do not
inherit the gate's lock descriptor, so an orphan cannot retain ownership after
the gate dies. Lock files stay in place; their contents or PID timestamps never
establish ownership. The kernel releases ownership when the holder dies.

Admission order remains heavy slot, selected deadline, then context lock. The
coordinator re-enters only the runner and never reacquires a heavy slot or starts
a nested deadline. Darwin's changing `XPC_SERVICE_NAME` and heavy admission IDs
identify orchestration processes and are excluded from the environment digest;
ordinary test-affecting environment changes still invalidate evidence.

Key creation uses a short, separate OS lock and atomic replacement. Only an
owner-only regular key shorter than 32 bytes can recover from an interrupted
old direct write; missing keys are created normally. A valid key is preserved.
Symlink, non-private and oversized key paths are rejected, with tests executed
without caching. Regenerating a truncated key invalidates its old signatures.

A hit skips only the full unit invocation. MCP registration, isolated eval/hook
routing, Bun and regression shell gates run again. A changed-only targeted run
never creates a full-suite receipt. A changed-only release-tag range with an
empty, unmapped or no-target selection escalates to the full invocation and may
produce or consume equivalent evidence. A targeted tag range retains its checks.

## Local execution on a miss

For a full pre-push selection on macOS the runner uses four pytest processes
when it sees at least 12 logical CPUs, 32 GiB physical memory and one-minute
load at most 1.5 times the CPU count. Unknown capacity, other platforms,
CI, alternate test roots and pytest environment overrides use serial execution.
Set `BRAINLAYER_PREPUSH_SERIAL=1` to force serial execution on a miss. The
switch does not invalidate a receipt. A serial miss prints its reason. A new
receipt records `parts` as `4` or `"serial"` in its signed payload, outside
the identity. Receipts without this field still qualify. Targeted runs keep
the original path.

The first process collects the ordinary unit selection independently and exits.
Four parts then each collect with the same Python, markers, ignores, conftest
guards and 300-second thread timeout. The CI plugin assigns whole files by
`scripts/ci/suite_times.json` and records completed pytest node IDs, including
parameters and skips. The supervisor requires successful exits, one receipt
per part, exact file assignments and complete, unique ID coverage before the
usual pending receipt can be written. It checks for stray build files once
all parts have stopped. Per-process SQLite guards still run in every part.
The existing pre-push deadline still applies. A private process group stops
surviving workers on failure or loss
of the supervisor. Each part has its own temporary cache. A failed or interrupted
gate prints the last test started in each part and keeps the logs under
`.build.noindex/pytest/parts-*/`, even if only an ancillary step failed.
Success removes them. The selected pre-push budget starts before the receipt
gate. Only a direct full pre-push invocation without budget selection needs
the supervisor's own 5,400-second fallback.

On interruption the supervisor snapshots each live part's descendants, sends
TERM and allows one second for pytest teardown before killing survivors.
It checks detached children's start times before escalating. A child already
reparented before the snapshot, a new session created after it, or a detached
child missed when process inspection fails can escape. Abrupt supervisor
death leaves the pipe watchdog to stop only the private group.

The capacity check assumes room for four independent Python import sets and
their test subprocesses. Physical RAM is only a proxy for available memory.
For a comparison use a clean checkout and separate new owner-only
`BRAINLAYER_PREPUSH_CACHE_DIR` paths for the two cold runs. Keep the normal
heavy admission and deadline. Record `uptime`, `vm_stat` and
`ps -axo pid,ppid,etime,pcpu,rss,comm` before and during each run. Sum RSS
for the process tree at each sample (shared pages can count more than once)
and compare peak totals, page-outs, wall time and unit counts. Confirm the
four-part verification line before interpreting a timing as parallel. Repeat
with the same cache for a hit and check all ancillary gates still ran.

## Release boundaries

| Stage | Evidence and disposition |
| --- | --- |
| Local branch/main full pre-push | Can produce/consume owner-local evidence for an equivalent clean tree. |
| Detached tag worktree | Uses the same common-directory cache; equivalent local context required. |
| Hosted PR and main CI | Cannot produce/consume these receipts (`CI`/`GITHUB_ACTIONS` disables reuse). Linux CI uses `not integration and not live and not crash_sweep`, warms models, and does not exclude the two real-DB files as local pre-push does. It is not equivalent to Darwin pre-push. |
| Release crash sweep | Exact-SHA `verify-release` remains before runner invocation and in publication/release workflows. It never consumes this cache. |
| Artifact/build/signing | Unchanged. A pytest receipt says nothing about these gates. |
| Installed M1 and M4 | Both installed artifact/signature/live gates remain required; each Mac has a distinct trust key and platform identity. |

This first slice removes redundant equivalent local full-suite execution, not the
entire release critical path. It does not import hosted CI evidence or establish
merge-to-installed timing. Measure that span through the later of the two installed
gates on the next applicable release. Hosted rollout remains unverified until the
candidate is reviewed, pushed through the protected hook and exercised by CI.
