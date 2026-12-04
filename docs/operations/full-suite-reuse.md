# Local full-suite evidence reuse

`scripts/run_tests.sh` reuses the full local pre-push **unit pytest invocation**
when a previous complete gate passed for the same Git tree and execution context.
The normal pre-push hook remains the entry point; no flag waives a gate.

The receipt is shared across linked worktrees through the Git common directory:
`brainlayer-full-suite-v1/<identity digest>.json`. A commit with a different SHA
but an identical tree can qualify, including a detached release worktree.
Changing the tree, marker expression, ignore arguments, Python version, installed
distribution versions, pytest launcher, host/platform or relevant environment
causes a miss. Checkout-relative paths normalize across worktrees. Other
environment values are represented only by a hash; their contents are never saved.
A fresh venv qualifies only if its context is equivalent; a mismatch runs the suite.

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
Concurrent cache misses can both execute; in-progress evidence is never reusable.

A hit skips only the full unit invocation. MCP registration, isolated eval/hook
routing, Bun and regression shell gates run again. A changed-only targeted run
never creates a full-suite receipt. A tag range that requires the full invocation
can consume matching evidence; a targeted tag range retains its existing checks.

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
