#!/usr/bin/env bash
# Install BrainLayer launchd plists for auto-indexing and maintenance jobs.
#
# Usage:
#   ./scripts/launchd/install.sh consolidate # Explicit migration to named launchers
# Consolidation optionally calls $GOLEMS_ROOT/launchd/job-app-program.mjs (default ~/Gits/golems)
# through brainlayer.job_app_program; missing/failing Golems keeps the original plist.
#   ./scripts/launchd/install.sh consolidation-rollback # Restore journaled legacy jobs
#   ./scripts/launchd/install.sh              # Install all legacy jobs
#   ./scripts/launchd/install.sh index        # Install indexing only
#   ./scripts/launchd/install.sh watch        # Install watcher only
#   ./scripts/launchd/install.sh drain        # Install queue drain only
#   ./scripts/launchd/install.sh decay        # Install decay only
#   ./scripts/launchd/install.sh load watch
#   ./scripts/launchd/install.sh unload watch
#   ./scripts/launchd/install.sh checkpoint   # Install WAL checkpoint only
#   ./scripts/launchd/install.sh repair-fts   # Install weekly read-only FTS check
#   ./scripts/launchd/install.sh backup       # Install daily DB backup only
#   ./scripts/launchd/install.sh jsonl-backup # Install daily JSONL backup only
#   ./scripts/launchd/install.sh maintenance  # Install recurring maintenance jobs
#   ./scripts/launchd/install.sh health-check # Install stability health check only
#   ./scripts/launchd/install.sh log-cap      # Bound BrainLayer LaunchAgent logs every five minutes
#   ./scripts/launchd/install.sh observability # Install observability producer only
#   ./scripts/launchd/install.sh tier0-watchdog # Install /bin/sh meta-watchdog only
#   ./scripts/launchd/install.sh throughput-watchdog # Install watcher throughput watchdog only
#   ./scripts/launchd/install.sh fleet-watchdog # Install com.brainlayer.* revival watchdog only
#   ./scripts/launchd/install.sh fleet-watchdog-quiesce # Disable + bootout the fleet watchdog (upgrades)
#   ./scripts/launchd/install.sh fleet-watchdog-resume  # Re-enable + bootstrap the fleet watchdog
#   ./scripts/launchd/install.sh hotlane      # Install BrainBar local hotlane embedding daemon only
#   ./scripts/launchd/install.sh p0-counter   # Install daily P0 longitudinal counter only
#   ./scripts/launchd/install.sh t3-ingest    # Install T3 thread ingestion only
#   ./scripts/launchd/install.sh remove       # Unload and remove all
#
# Operator disable is a standing order. Any reviver of a com.brainlayer.* label
# (this installer, throughput-watchdog.py, fleet watchdogs) checks
# `launchctl print-disabled gui/$UID` FIRST and leaves a `=> disabled` label
# alone: no enable, no bootstrap, no kickstart. Re-arm explicitly with
# `launchctl enable gui/$UID/<label>`. (w11, 2026-09-02: com.brainlayer.watch
# was disabled for burning a core and two revivers kept fighting the disable.)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Set by load_plist when an operator-disabled label was left alone (callers skip runtime verification).
LOAD_PLIST_SKIPPED=0
BRAINLAYER_INSTALL_TEMP=""
cleanup_install_temp() {
    if [ -n "$BRAINLAYER_INSTALL_TEMP" ]; then
        rm -f "$BRAINLAYER_INSTALL_TEMP"
        BRAINLAYER_INSTALL_TEMP=""
    fi
}
trap cleanup_install_temp EXIT

stable_brainlayer_path() {
    local value="${1:-}"
    local prefix
    local after_cellar
    local after_version

    if [ -z "$value" ]; then
        printf "%s" "$value"
        return 0
    fi

    case "$value" in
        */Cellar/brainlayer/*)
            prefix="${value%%/Cellar/brainlayer/*}"
            after_cellar="${value#*/Cellar/brainlayer/}"
            after_version="${after_cellar#*/}"
            if [ "$after_version" = "$after_cellar" ]; then
                printf "%s/opt/brainlayer" "$prefix"
            else
                printf "%s/opt/brainlayer/%s" "$prefix" "$after_version"
            fi
            ;;
        *)
            printf "%s" "$value"
            ;;
    esac
}

# Installed kegs run this script from site-packages/brainlayer/launchd, so the keg
# root is an ancestor of SCRIPT_DIR, never BRAINLAYER_DIR. Source checkouts have no keg.
find_brainlayer_keg() {
    local dir="$SCRIPT_DIR"
    while [ "$dir" != "/" ] && [ -n "$dir" ]; do
        if [ -d "$dir/libexec/venv" ]; then
            printf "%s" "$dir"
            return 0
        fi
        dir="$(dirname "$dir")"
    done
    case "$SCRIPT_DIR" in
        */Cellar/brainlayer/*|*/opt/brainlayer/*)
            if command -v brew >/dev/null 2>&1; then
                brew --prefix brainlayer
                return 0
            fi
            ;;
    esac
    return 1
}

LAUNCH_DIR="$HOME/Library/LaunchAgents"
LOG_DIR="$HOME/Library/Logs"
BRAINLAYER_LOG_DIR="$HOME/.local/share/brainlayer/logs"
BRAINLAYER_LIB_DIR="$HOME/.local/lib/brainlayer"
BRAINLAYER_DIR="$(stable_brainlayer_path "$(cd "$SCRIPT_DIR/../.." && pwd)")"
BRAINLAYER_LAUNCHD_DIR="$(stable_brainlayer_path "${BRAINLAYER_LAUNCHD_DIR:-$SCRIPT_DIR}")"
# Resolved once, before any path default, because "am I inside a keg?" decides whether the
# rendered plists follow `brew upgrade` or freeze onto whatever a checkout happens to hold.
# Two forms on purpose: BRAINLAYER_KEG is the keg exactly as found, and the release-signature gate
# verifies that -- a one-shot check where naming the version is the precise thing to do.
# BRAINLAYER_KEG_STABLE routes through the `opt/` symlink and is what may reach a plist, because a
# plist outlives the keg it was rendered against.
BRAINLAYER_KEG="$(find_brainlayer_keg || true)"
BRAINLAYER_KEG_STABLE="$(stable_brainlayer_path "$BRAINLAYER_KEG")"
BRAINLAYER_CURRENT_KEG=""
if [ -n "$BRAINLAYER_KEG_STABLE" ]; then
    BRAINLAYER_CURRENT_KEG="$(readlink "$BRAINLAYER_KEG_STABLE" 2>/dev/null || printf '%s' "$BRAINLAYER_KEG")"
fi
BRAINLAYER_KEG_PYTHON=""
BRAINLAYER_KEG_CLI=""
if [ -n "$BRAINLAYER_KEG_STABLE" ]; then
    for candidate in "$BRAINLAYER_KEG_STABLE/libexec/venv/bin/python" "$BRAINLAYER_KEG_STABLE/libexec/bin/python3"; do
        if [ -x "$candidate" ]; then
            BRAINLAYER_KEG_PYTHON="$candidate"
            break
        fi
    done
    for candidate in "$BRAINLAYER_KEG_STABLE/bin/brainlayer" "$BRAINLAYER_KEG_STABLE/libexec/venv/bin/brainlayer"; do
        if [ -x "$candidate" ]; then
            BRAINLAYER_KEG_CLI="$candidate"
            break
        fi
    done
    case "${1:-}" in
        consolidate|consolidation-rollback)
            if [ -n "${BRAINLAYER_HOOK_PYTHON:-}" ]; then
                PYTHON_BIN="$BRAINLAYER_HOOK_PYTHON"
            fi
            ;;
    esac
    # Fail closed. Falling back to PATH here would re-open the exact hole this change closes: a keg
    # is present, so PATH's answer (framework python, a checkout .venv) is the wrong one by
    # definition, and baking it into a plist is what left eight M4 jobs unversioned. An explicit
    # override is still honoured -- only the silent PATH fallback is refused.
    if [ -z "${PYTHON_BIN:-}" ] && [ -z "$BRAINLAYER_KEG_PYTHON" ]; then
        echo "ERROR: keg at $BRAINLAYER_KEG_STABLE has no usable python" >&2
        echo "  looked for: $BRAINLAYER_KEG_STABLE/libexec/venv/bin/python, $BRAINLAYER_KEG_STABLE/libexec/bin/python3" >&2
        echo "  refusing to fall back to PATH; reinstall the formula or set PYTHON_BIN explicitly" >&2
        exit 1
    fi
    if [ -z "${BRAINLAYER_BIN:-}" ] && [ -z "$BRAINLAYER_KEG_CLI" ]; then
        echo "ERROR: keg at $BRAINLAYER_KEG_STABLE has no usable brainlayer CLI" >&2
        echo "  looked for: $BRAINLAYER_KEG_STABLE/bin/brainlayer, $BRAINLAYER_KEG_STABLE/libexec/venv/bin/brainlayer" >&2
        echo "  refusing to fall back to PATH; reinstall the formula or set BRAINLAYER_BIN explicitly" >&2
        exit 1
    fi
fi
# Same reasoning as PYTHON_BIN below: `which brainlayer` answers with whatever the AUTHORING shell's
# PATH happens to front. On the M4 that is the framework Python's `brainlayer`, and installing from a
# source checkout fronts `~/Gits/brainlayer/.venv/bin/brainlayer` -- neither of which any release moves.
BRAINLAYER_BIN="$(stable_brainlayer_path "${BRAINLAYER_BIN:-${BRAINLAYER_KEG_CLI:-$(which brainlayer 2>/dev/null || echo "$HOME/.local/bin/brainlayer")}}")"
# Capture only caller intent before PYTHON_BIN receives its legacy PATH fallback.
BRAINLAYER_PYTHON_REQUESTED="${BRAINLAYER_PYTHON:-}"
# In a keg, an unset PYTHON_BIN must NOT fall through to `command -v python3`: on a Mac whose PATH
# puts /Library/Frameworks/Python.framework first, that renders a framework interpreter that never
# sees the keg's site-packages, and no release can move it. An explicit override still wins.
PYTHON_BIN="$(stable_brainlayer_path "${PYTHON_BIN:-${BRAINLAYER_KEG_PYTHON:-$(command -v python3)}}")"
# The backup wrappers import BrainLayer itself, so a source install must not inherit
# `command -v python3`: on the M4 that is the framework interpreter whose global
# .pth injects the mutable root checkout. Explicit overrides remain explicit; a keg
# uses its stable opt/ path; otherwise reuse hook_python's ARM/Intel-aware resolver
# and fail closed when neither Homebrew prefix exists.
BRAINLAYER_PYTHON="$(stable_brainlayer_path "${BRAINLAYER_PYTHON:-$PYTHON_BIN}")"

resolve_jsonl_backup_python() {
    if [ -n "$BRAINLAYER_KEG_PYTHON" ] && [ -z "$BRAINLAYER_PYTHON_REQUESTED" ] && [ -z "${BRAINLAYER_HOOK_PYTHON:-}" ]; then
        BRAINLAYER_PYTHON="$(stable_brainlayer_path "$BRAINLAYER_KEG_PYTHON")"
        return 0
    fi

    HOOK_PYTHON_RESOLVER="$BRAINLAYER_DIR/src/brainlayer/hook_python.py"
    if [ ! -f "$HOOK_PYTHON_RESOLVER" ]; then
        HOOK_PYTHON_RESOLVER="$BRAINLAYER_DIR/brainlayer/hook_python.py"
    fi
    if [ ! -f "$HOOK_PYTHON_RESOLVER" ]; then
        echo "ERROR: hook_python.py not found; refusing a PATH-derived BrainLayer interpreter" >&2
        return 1
    fi

    # `python hook_python.py` would put brainlayer/ itself on sys.path, where
    # brainlayer/types.py shadows the stdlib `types` module under Apple's Python.
    # run_path keeps the resolver executable as a standalone stdlib-only script
    # without adding its package directory to import resolution.
    if [ -n "$BRAINLAYER_PYTHON_REQUESTED" ]; then
        BRAINLAYER_PYTHON="$(BRAINLAYER_HOOK_PYTHON="$BRAINLAYER_PYTHON_REQUESTED" /usr/bin/python3 -c 'import runpy, sys; path = sys.argv.pop(1); runpy.run_path(path, run_name="__main__")' "$HOOK_PYTHON_RESOLVER" --print-interpreter)" || return 1
    else
        BRAINLAYER_PYTHON="$(/usr/bin/python3 -c 'import runpy, sys; path = sys.argv.pop(1); runpy.run_path(path, run_name="__main__")' "$HOOK_PYTHON_RESOLVER" --print-interpreter)" || return 1
    fi
    BRAINLAYER_PYTHON="$(stable_brainlayer_path "$BRAINLAYER_PYTHON")"
}
BRAINLAYER_ENV_FILE="${BRAINLAYER_ENV_FILE:-$HOME/.config/brainlayer/brainlayer.env}"
BRAINLAYER_ENV_RUN="$BRAINLAYER_LIB_DIR/brainlayer-env-run.sh"
TIER0_WATCHDOG_DST="$BRAINLAYER_LIB_DIR/tier0-watchdog.sh"
THROUGHPUT_WATCHDOG_DST="$BRAINLAYER_LIB_DIR/throughput-watchdog.py"
FLEET_WATCHDOG_DST="$BRAINLAYER_LIB_DIR/fleet-watchdog.sh"
# Namespaced com.etanhey.* on purpose: the fleet watchdog globs com.brainlayer.*.plist, so a
# com.brainlayer.* label would land in its own revival glob and in BrainLayer's maintenance pause.
FLEET_WATCHDOG_LABEL="com.etanhey.brainlayer-fleet-watchdog"
FLEET_WATCHDOG_PLIST_NAME="$FLEET_WATCHDOG_LABEL.plist"
# The hotlane daemon ships INSIDE the keg (pyproject force-includes it into brainlayer/launchd),
# so in a keg the plist points straight at the packaged file through the stable `opt/` symlink and
# `brew upgrade` moves it for free. The `~/.local/lib` copy is the source-checkout path only: it is
# refreshed by `install.sh hotlane`, which `brew install` never runs, and that is exactly what left
# the M1 executing a Jul-24 daemon while its keg said 1.5.12.
if [ -n "$BRAINLAYER_KEG_STABLE" ] && [ -f "$BRAINLAYER_LAUNCHD_DIR/hotlane_brainbar_daemon.py" ]; then
    HOTLANE_BRAINBAR_DST="$BRAINLAYER_LAUNCHD_DIR/hotlane_brainbar_daemon.py"
    HOTLANE_BRAINBAR_KEG_PINNED=1
else
    HOTLANE_BRAINBAR_DST="$BRAINLAYER_LIB_DIR/hotlane_brainbar_daemon.py"
    HOTLANE_BRAINBAR_KEG_PINNED=0
fi

if [ -z "$PYTHON_BIN" ]; then
    echo "ERROR: python3 not found in PATH"
    echo "Install Python 3 or set PYTHON_BIN=/path/to/python3"
    exit 1
fi

if [ ! -x "$BRAINLAYER_BIN" ]; then
    echo "ERROR: brainlayer binary not found at $BRAINLAYER_BIN"
    echo "Install with: pip install -e . (from brainlayer repo)"
    echo "Or set BRAINLAYER_BIN=/path/to/brainlayer"
    exit 1
fi

BRAINLAYER_INSTALL_ACTION="${1:-all}"
launchd_install_usage() {
    echo "Usage: $0 [consolidate|consolidation-rollback|index|t3-ingest|watch|decay|drain|hotlane|hotlane-brainbar|repair-fts|load <name>|unload <name>|checkpoint|backup|jsonl|jsonl-backup|maintenance|maintenance-nightly|maintenance-weekly|health-check|log-cap|observability|tier0|tier0-watchdog|throughput-watchdog|fleet-watchdog|fleet-watchdog-quiesce|fleet-watchdog-resume|p0-counter|all|remove]"
}

case "$BRAINLAYER_INSTALL_ACTION" in
    consolidate|consolidation-rollback|index|t3-ingest|t3-audit|watch|decay|drain|hotlane|hotlane-brainbar|repair-fts|load|unload|checkpoint|backup|jsonl|jsonl-backup|maintenance|maintenance-nightly|maintenance-weekly|health-check|log-cap|observability|tier0|tier0-watchdog|throughput-watchdog|fleet|fleet-watchdog|fleet-watchdog-quiesce|fleet-watchdog-resume|p0-counter|all|remove)
        ;;
    *)
        launchd_install_usage
        exit 1
        ;;
esac

case "$BRAINLAYER_INSTALL_ACTION" in
    consolidate|consolidation-rollback)
        if [ -z "$BRAINLAYER_KEG" ]; then
            echo "ERROR: consolidation requires an identified keg for signature verification" >&2
            exit 1
        fi
        ;;
esac

# A journal includes unfinished/reverting states: fail closed before any legacy mutation.
case "$BRAINLAYER_INSTALL_ACTION" in
    consolidate|consolidation-rollback) ;;
    *)
        BRAINLAYER_MIGRATION_JOURNAL="$HOME/.local/share/brainlayer/supervisor/migration.json"
        if [ -e "$BRAINLAYER_MIGRATION_JOURNAL" ] || [ -L "$BRAINLAYER_MIGRATION_JOURNAL" ]; then
            if ! /usr/bin/python3 -c '
import json, os, stat, sys
from pathlib import Path
path = Path(sys.argv[1])
if path.resolve() != path.absolute():
    raise SystemExit("linked journal path refused")
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, "rb") as stream:
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_mode & 0o077:
        raise SystemExit("journal custody refused")
    if json.load(stream).get("phase") not in {"reverted", "rolled_back"}:
        raise SystemExit("supervisor-owned or unknown journal phase")
' "$BRAINLAYER_MIGRATION_JOURNAL"; then
                echo "ERROR: supervisor migration owns or cannot verify these jobs; use consolidate or consolidation-rollback" >&2
                exit 1
            fi
        else
            BRAINLAYER_ARCHIVE_PATTERN='^\.archive-[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}$'
            for artifact in "$HOME/.local/share/brainlayer/supervisor/jobs.json" \
                "$HOME/Library/LaunchAgents"/com.brainlayer.{daemon,maintenance}{.plist,.plist.loaded-keg,.loaded-keg} \
                "$HOME/Library/LaunchAgents"/.archive-*; do
                if [[ "${artifact##*/}" == .archive-* ]] && ! [[ "${artifact##*/}" =~ $BRAINLAYER_ARCHIVE_PATTERN ]]; then
                    continue
                fi
                if [ -e "$artifact" ] || [ -L "$artifact" ]; then
                    echo "ERROR: missing migration journal with supervisor artifact $artifact; restore the journal for consolidation-rollback or use manual recovery" >&2
                    exit 1
                fi
            done
        fi
        ;;
esac

case "$BRAINLAYER_INSTALL_ACTION" in
    consolidate|consolidation-rollback) ;;
    *)
# Serialize legacy mutations with migration/revert, and re-enter so the phase guard
# runs again under HOME-directory custody, plus the migration lock when present.
# Directory locking avoids creating runtime roots during legacy teardown.
if [ -z "${BRAINLAYER_LEGACY_INSTALL_FD:-}" ]; then
    exec /usr/bin/python3 - "$0" "$@" <<'PY_GUARD'
import fcntl, os, stat, subprocess, sys
from pathlib import Path
home = Path.home()
if home.resolve() != home.absolute():
    raise SystemExit("linked installer custody refused")
fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
info = os.fstat(fd)
if info.st_uid != os.getuid() or info.st_mode & 0o022:
    raise SystemExit("installer HOME custody refused")
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("migration busy; legacy installer refused")
inherited = [fd]
control = home / ".local/share/brainlayer/supervisor"
if control.exists():
    if control.resolve() != control.absolute() or control.stat().st_mode & 0o077:
        raise SystemExit("migration custody refused")
    lock = os.open(control / "migration.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(lock)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_mode & 0o077:
        raise SystemExit("migration lock custody refused")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("migration busy; legacy installer refused")
    inherited.append(lock)
env = dict(os.environ, BRAINLAYER_LEGACY_INSTALL_FD=str(fd))
raise SystemExit(subprocess.call(["/bin/bash", *sys.argv[1:]], env=env, pass_fds=tuple(inherited)))
PY_GUARD
fi
/usr/bin/python3 - "$BRAINLAYER_LEGACY_INSTALL_FD" <<'PY_GUARD'
import fcntl, os, stat, sys
from pathlib import Path
path = Path.home()
fd = int(sys.argv[1])
info, current = os.fstat(fd), os.stat(path, follow_symlinks=False)
if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino) or not stat.S_ISDIR(info.st_mode):
    raise SystemExit("inherited migration lock changed")
if info.st_uid != os.getuid() or info.st_mode & 0o022:
    raise SystemExit("inherited migration lock custody refused")
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
PY_GUARD

    ;;
esac

find_release_verify_script() {
    local candidate
    for candidate in "$SCRIPT_DIR/release-verify-signatures.sh" "$SCRIPT_DIR/../release-verify-signatures.sh"; do
        if [ -f "$candidate" ]; then
            printf "%s" "$candidate"
            return 0
        fi
    done
    return 1
}

case "$BRAINLAYER_INSTALL_ACTION" in
    remove|unload)
        ;;
    *)
        if [ -n "$BRAINLAYER_KEG" ]; then
            if ! BRAINLAYER_RELEASE_VERIFY="$(find_release_verify_script)"; then
                echo "ERROR: release-verify-signatures.sh not found beside or above $SCRIPT_DIR" >&2
                exit 1
            fi
            "$BRAINLAYER_RELEASE_VERIFY" "$BRAINLAYER_KEG"
        fi
        ;;
esac

case "$BRAINLAYER_INSTALL_ACTION" in
    remove|unload|load|consolidation-rollback)
        ;;
    *)
        if [ "$(uname -s)" = "Darwin" ]; then
            if [ -d "$BRAINLAYER_DIR/src/brainlayer" ]; then
                BRAINLAYER_PREFLIGHT_PYTHONPATH="$BRAINLAYER_DIR/src"
            else
                BRAINLAYER_PREFLIGHT_PYTHONPATH="$BRAINLAYER_DIR"
            fi
            if [ -x "$PYTHON_BIN" ]; then
                BRAINLAYER_PREFLIGHT_PYTHON="$PYTHON_BIN"
            else
                BRAINLAYER_PREFLIGHT_PYTHON="$(command -v python3)"
            fi
            PYTHONPATH="$BRAINLAYER_PREFLIGHT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" \
                "$BRAINLAYER_PREFLIGHT_PYTHON" -c \
                '
import os
from pathlib import Path
from brainlayer.spotlight import ensure_spotlight_excluded_layout

env_file = Path(os.environ["BRAINLAYER_ENV_FILE"]) if os.environ.get("BRAINLAYER_ENV_FILE") else None
try:
    ensure_spotlight_excluded_layout(env_file=env_file)
except RuntimeError as exc:
    raise SystemExit(
        f"ERROR: {exc}; run docs/operations/spotlight-exclusion-migration.md before installing launchd jobs"
    ) from None
'
        else
            # Darwin's Spotlight preflight creates these roots before the children.
            mkdir -p -m 700 "$HOME/.local/share/brainlayer" "$HOME/.brainlayer"
        fi
        mkdir -p "$LAUNCH_DIR" "$LOG_DIR" "$LOG_DIR/brainlayer" "$BRAINLAYER_LOG_DIR" "$BRAINLAYER_LIB_DIR"
        mkdir -p "$HOME/.brainlayer/logs" "$HOME/.brainlayer/queue"
        ;;
esac

# Use the installed interpreter, never PATH's editable checkout. Signature verification above
# also gates rollback; a broken native library must not start legacy writers either.
case "$BRAINLAYER_INSTALL_ACTION" in
    consolidate|consolidation-rollback)
        consolidation_python="${BRAINLAYER_HOOK_PYTHON:-$BRAINLAYER_KEG_PYTHON}"
        if [ -z "$consolidation_python" ] || [ ! -x "$consolidation_python" ]; then
            echo "ERROR: consolidation requires keg python or an explicit BRAINLAYER_HOOK_PYTHON" >&2
            exit 1
        fi
        if [ "$BRAINLAYER_INSTALL_ACTION" = consolidation-rollback ]; then
            exec "$consolidation_python" -m brainlayer.launchd_install consolidation-rollback --home "$HOME" \
                --domain "${BRAINLAYER_LAUNCHD_DOMAIN:-gui/$UID}"
        fi
        BRAINLAYER_ENV_FILE="$BRAINLAYER_ENV_FILE" BRAINLAYER_SKIP_DISABLE_GATES=1 \
            /bin/bash "$SCRIPT_DIR/brainlayer-env-run.sh" "$consolidation_python" \
            -m brainlayer observability --ensure-indexes || {
                ensure_status=$?
                echo "WARN: observability ensure failed (rc=$ensure_status; see error above); continuing consolidate; producer retains its bounded unmeasurable fallback" >&2
            }
        exec "$consolidation_python" -m brainlayer.launchd_install consolidate --home "$HOME" \
            --domain "${BRAINLAYER_LAUNCHD_DOMAIN:-gui/$UID}" --templates "$SCRIPT_DIR" \
            --env-file "$BRAINLAYER_ENV_FILE" --python "$consolidation_python" --keg "$BRAINLAYER_CURRENT_KEG"
        ;;
esac

install_env_runner() {
    local src="$SCRIPT_DIR/brainlayer-env-run.sh"

    if [ ! -f "$src" ]; then
        echo "ERROR: $src not found"
        return 1
    fi

    install -m 0755 "$src" "$BRAINLAYER_ENV_RUN" || return 1
    echo "Installed: $BRAINLAYER_ENV_RUN"
}

job_display_name() {
    case "$1" in
        backup-daily) echo "BrainLayer DB Backup" ;;
        decay) echo "BrainLayer Decay" ;;
        drain) echo "BrainLayer Queue Drain" ;;
        enrich|enrichment) echo "BrainLayer Enrichment" ;;
        health-check) echo "BrainLayer Health Check" ;;
        hotlane-brainbar) echo "BrainLayer Hotlane" ;;
        index) echo "BrainLayer Index" ;;
        jsonl-backup) echo "BrainLayer Transcript Backup" ;;
        log-cap) echo "BrainLayer Log Cap" ;;
        maintenance-nightly) echo "BrainLayer Nightly Maintenance" ;;
        maintenance-weekly) echo "BrainLayer Weekly Maintenance" ;;
        observability) echo "BrainLayer Observability" ;;
        p0-counter) echo "BrainLayer P0 Counter" ;;
        repair-fts) echo "BrainLayer FTS Repair" ;;
        t3-ingest) echo "BrainLayer T3 Ingest" ;;
        t3-audit) echo "BrainLayer T3 Audit" ;;
        throughput-watchdog) echo "BrainLayer Throughput Watchdog" ;;
        wal-checkpoint) echo "BrainLayer WAL Checkpoint" ;;
        watch) echo "BrainLayer Watcher" ;;
        *) echo "ERROR: no display name for launchd job $1" >&2; return 1 ;;
    esac
}

install_job_wrapper() {
    local display_name
    local wrapper_tmp
    display_name="$(job_display_name "$1")" || return 1
    BRAINLAYER_JOB_WRAPPER="$BRAINLAYER_LIB_DIR/$display_name"
    cleanup_install_temp
    wrapper_tmp="$(mktemp "${BRAINLAYER_JOB_WRAPPER}.tmp.XXXXXX")" || return 1
    BRAINLAYER_INSTALL_TEMP="$wrapper_tmp"
    printf '%s\n' \
        '#!/bin/sh' \
        'set -eu' \
        'runner_dir=$(CDPATH= cd "$(dirname "$0")" && pwd)' \
        'exec "$runner_dir/brainlayer-env-run.sh" "$@"' > "$wrapper_tmp" || return 1
    chmod 0755 "$wrapper_tmp" || return 1
    if [ -f "$BRAINLAYER_JOB_WRAPPER" ] && cmp -s "$wrapper_tmp" "$BRAINLAYER_JOB_WRAPPER"; then
        rm -f "$wrapper_tmp"
    else
        mv "$wrapper_tmp" "$BRAINLAYER_JOB_WRAPPER" || return 1
    fi
    BRAINLAYER_INSTALL_TEMP=""
    echo "Installed: $BRAINLAYER_JOB_WRAPPER"
}

remove_job_wrapper() {
    local display_name
    display_name="$(job_display_name "$1" 2>/dev/null)" || return 0
    rm -f "$BRAINLAYER_LIB_DIR/$display_name"
}

install_rendered_plist() {
    local rendered="$1"
    local destination="$2"
    local reload_marker="${destination}.reload-pending"
    PLIST_CHANGED=1
    if [ -f "$destination" ] && cmp -s "$rendered" "$destination"; then
        rm -f "$rendered"
        if [ -f "$reload_marker" ]; then
            echo "Reload pending: $destination"
        else
            PLIST_CHANGED=0
            echo "Unchanged: $destination"
        fi
    else
        : > "$reload_marker" || return 1
        chmod 0644 "$rendered" || return 1
        mv "$rendered" "$destination" || return 1
        echo "Installed: $destination"
    fi
    BRAINLAYER_INSTALL_TEMP=""
}

verify_gemini_env_file() {
    if [ ! -f "$BRAINLAYER_ENV_FILE" ]; then
        echo "ERROR: BrainLayer Gemini env file not found at $BRAINLAYER_ENV_FILE"
        echo "Run 'brainlayer init' or create it from scripts/launchd/brainlayer.env.example"
        return 1
    fi

    if ! BRAINLAYER_ENV_FILE="$BRAINLAYER_ENV_FILE" /bin/sh -c '
        set -a
        . "$BRAINLAYER_ENV_FILE"
        set +a
        test -n "${GOOGLE_API_KEY:-${GOOGLE_GENERATIVE_AI_API_KEY:-}}"
    ' >/dev/null 2>/dev/null; then
        echo "ERROR: $BRAINLAYER_ENV_FILE did not provide GOOGLE_API_KEY"
        return 1
    fi
}

verify_config_file() {
    if [ ! -f "$BRAINLAYER_ENV_FILE" ]; then
        echo "ERROR: BrainLayer config file not found at $BRAINLAYER_ENV_FILE"
        echo "Run 'brainlayer init' or create it from scripts/launchd/brainlayer.env.example"
        return 1
    fi
}

# 0 = disabled, 1 = enabled, 2 = state unreadable (callers must fail closed: never enable/bootstrap).
label_disabled_by_operator() {
    local label="$1"
    local listing=""
    local rc=0
    listing="$(launchctl print-disabled "gui/$UID" 2>/dev/null)" || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "ERROR: could not read launchd disabled state for $label (launchctl print-disabled rc=$rc); refusing to load" >&2
        return 2
    fi
    case "$listing" in
        *"\"$label\" => disabled"*|*"\"$label\" => true"*) return 0 ;;
    esac
    return 1
}

is_resident_keepalive_job() {
    case "$1" in
        drain|hotlane-brainbar|watch) return 0 ;;
        *) return 1 ;;
    esac
}

loaded_keg_changed() {
    local state_file="${1}.loaded-keg"
    [ -n "$BRAINLAYER_CURRENT_KEG" ] \
        && [ -f "$state_file" ] \
        && [ "$(cat "$state_file")" != "$BRAINLAYER_CURRENT_KEG" ]
}

record_loaded_keg() {
    local state_file="${1}.loaded-keg"
    if [ -n "$BRAINLAYER_CURRENT_KEG" ]; then
        printf '%s\n' "$BRAINLAYER_CURRENT_KEG" > "$state_file"
    fi
}

load_plist() {
    local name="$1"
    case "$name" in
        enrich|enrichment)
            echo "ERROR: enrichment is retired; refusing to load com.brainlayer.$name" >&2
            return 1
            ;;
    esac
    local plist_changed="${2:-0}"
    local dst="$LAUNCH_DIR/com.brainlayer.${name}.plist"
    local label="com.brainlayer.${name}"
    local domain="gui/$UID/$label"
    local enable_error=""
    local retry_enable_after_bootstrap=0
    local unload_attempts="${BRAINLAYER_LAUNCHD_UNLOAD_ATTEMPTS:-}"
    local unload_interval="${BRAINLAYER_LAUNCHD_UNLOAD_INTERVAL:-0.1}"
    local unload_attempt=1
    local bootout_succeeded=0
    local confirmed_unloaded=0
    local supervisor_managed=0
    local supervisor_reloaded=0
    local initially_unloaded=0
    local initial_output=""
    local initial_pid=""
    local unload_output=""
    local current_pid=""
    local plist_exit_timeout=""

    if [ -f "${dst}.reload-pending" ]; then
        plist_changed=1
    fi

    case "$name" in
        hotlane-brainbar|watch|drain|health-check)
            supervisor_managed=1
            ;;
    esac
    if [ "$name" = "hotlane-brainbar" ] && [ -z "$unload_attempts" ]; then
        unload_attempts="${BRAINLAYER_HOTLANE_UNLOAD_ATTEMPTS:-}"
    fi
    if [ -z "$unload_attempts" ]; then
        plist_exit_timeout="$(
            "$PYTHON_BIN" -c '
import plistlib
import sys

with open(sys.argv[1], "rb") as plist_file:
    value = plistlib.load(plist_file).get("ExitTimeOut")
if isinstance(value, (int, float)) and value >= 0:
    print(value)
' "$dst" 2>/dev/null || true
        )"
        if [ -n "$plist_exit_timeout" ]; then
            if ! unload_attempts="$(
                awk -v timeout="$plist_exit_timeout" -v interval="$unload_interval" '
                    BEGIN {
                        if (interval <= 0 || timeout < 0) {
                            exit 1
                        }
                        quotient = timeout / interval
                        attempts = int(quotient)
                        if (attempts < quotient) {
                            attempts += 1
                        }
                        print attempts + 1
                    }
                '
            )"; then
                unload_attempts=""
            fi
        fi
    fi
    unload_attempts="${unload_attempts:-20}"
    case "$unload_attempts" in
        *[!0-9]*)
            echo "ERROR: unload attempts must be a positive integer for $label; got '$unload_attempts'" >&2
            return 1
            ;;
    esac
    if [ "$unload_attempts" -lt 1 ]; then
        echo "ERROR: unload attempts must be a positive integer for $label; got '$unload_attempts'" >&2
        return 1
    fi
    # Operator-disable check runs only after argument/override validation, so a rejected
    # invocation exits before any launchctl call.
    LOAD_PLIST_SKIPPED=0
    local disabled_rc=0
    label_disabled_by_operator "$label" || disabled_rc=$?
    case "$disabled_rc" in
        0)
            echo "SKIP: $label disabled by operator (launchctl enable gui/$UID/$label to re-arm)"
            LOAD_PLIST_SKIPPED=1
            return 0
            ;;
        1) ;;
        *) return 1 ;;
    esac

    if initial_output="$(launchctl print "$domain" 2>/dev/null)"; then
        if [ "$plist_changed" -eq 0 ]; then
            if is_resident_keepalive_job "$name" && loaded_keg_changed "$dst"; then
                if ! launchctl kickstart -k "$domain"; then
                    echo "ERROR: launchctl kickstart failed for $label after keg change" >&2
                    return 1
                fi
                record_loaded_keg "$dst"
                echo "  Restarted for new keg: $label"
                return 0
            fi
            echo "  Unchanged and loaded: $label"
            return 0
        fi
        if [ "$supervisor_managed" -eq 1 ]; then
            initial_pid="$(
                printf '%s\n' "$initial_output" \
                    | awk -F'= ' '/^[[:space:]]*pid = [0-9]+$/ { print $2; exit }'
            )"
        fi
    else
        initially_unloaded=1
    fi
    if launchctl bootout "$domain" 2>/dev/null; then
        bootout_succeeded=1
    fi
    while [ "$unload_attempt" -le "$unload_attempts" ]; do
        if ! unload_output="$(launchctl print "$domain" 2>/dev/null)"; then
            confirmed_unloaded=1
            break
        fi
        unload_attempt=$((unload_attempt + 1))
        if [ "$unload_attempt" -le "$unload_attempts" ]; then
            sleep "$unload_interval"
        fi
    done
    if [ "$confirmed_unloaded" -ne 1 ] && [ "$supervisor_managed" -eq 1 ]; then
        current_pid="$(
            printf '%s\n' "$unload_output" \
                | awk -F'= ' '/^[[:space:]]*pid = [0-9]+$/ { print $2; exit }'
        )"
        # A supervisor win is safe only if the label was initially absent or
        # our successful bootout is followed by a fresh loaded PID.
        if [ "$initially_unloaded" -eq 1 ] \
            || {
                [ "$bootout_succeeded" -eq 1 ] \
                    && [ -n "$initial_pid" ] \
                    && [ -n "$current_pid" ] \
                    && [ "$current_pid" != "$initial_pid" ]
            }; then
            confirmed_unloaded=1
            supervisor_reloaded=1
            echo "WARN: $label was reloaded before the unload poll; continuing with runtime verification" >&2
        fi
    fi
    if [ "$confirmed_unloaded" -ne 1 ]; then
        echo "ERROR: $label did not unload before replacement; refusing to enable or bootstrap" >&2
        return 1
    fi
    if ! enable_error="$(launchctl enable "gui/$UID/$label" 2>&1)"; then
        if grep -qi "could not find service" <<<"$enable_error"; then
            echo "WARN: launchctl enable could not find $label before bootstrap; retrying after bootstrap" >&2
            retry_enable_after_bootstrap=1
        else
            printf "%s\n" "$enable_error" >&2
            echo "ERROR: launchctl enable failed for $label" >&2
            return 1
        fi
    fi
    if [ "$supervisor_reloaded" -ne 1 ]; then
        if ! launchctl bootstrap "gui/$UID" "$dst"; then
            if [ "$name" = "hotlane-brainbar" ] \
                && [ "$confirmed_unloaded" -eq 1 ] \
                && launchctl print "$domain" >/dev/null 2>&1; then
                echo "WARN: launchctl bootstrap raced with another supervisor for $label; service is loaded" >&2
            else
                echo "ERROR: launchctl bootstrap failed for $label" >&2
                return 1
            fi
        fi
    fi
    if [ "$retry_enable_after_bootstrap" -ne 0 ]; then
        if ! launchctl enable "gui/$UID/$label"; then
            echo "ERROR: launchctl enable failed for $label after bootstrap" >&2
            return 1
        fi
    fi
    if ! launchctl print "$domain" >/dev/null; then
        echo "ERROR: launchctl print failed for $label after bootstrap" >&2
        return 1
    fi
    rm -f "${dst}.reload-pending"
    record_loaded_keg "$dst"
    echo "  Loaded: com.brainlayer.${name}"
}

unload_plist() {
    local name="$1"
    local dst="$LAUNCH_DIR/com.brainlayer.${name}.plist"
    local label="com.brainlayer.${name}"
    local domain="gui/$UID/$label"
    local attempts="${BRAINLAYER_LAUNCHD_UNLOAD_ATTEMPTS:-20}"
    local interval="${BRAINLAYER_LAUNCHD_UNLOAD_INTERVAL:-0.1}"
    local attempt=1

    case "$attempts" in
        *[!0-9]*|'')
            echo "ERROR: unload attempts must be a positive integer for $label; got '$attempts'" >&2
            return 1
            ;;
    esac
    if [ "$attempts" -lt 1 ]; then
        echo "ERROR: unload attempts must be a positive integer for $label; got '$attempts'" >&2
        return 1
    fi
    if [ "${2:-}" != "--wait-only" ]; then
        launchctl unload "$dst" 2>/dev/null || true
    fi
    while [ "$attempt" -le "$attempts" ]; do
        if ! launchctl print "$domain" >/dev/null 2>&1; then
            echo "  Unloaded: $label"
            return 0
        fi
        attempt=$((attempt + 1))
        if [ "$attempt" -le "$attempts" ]; then
            sleep "$interval"
        fi
    done
    echo "ERROR: $label did not unload; refusing to remove its plist or executable" >&2
    return 1
}

install_hotlane_brainbar_daemon() {
    local script_src="$SCRIPT_DIR/hotlane_brainbar_daemon.py"

    if [ "$HOTLANE_BRAINBAR_KEG_PINNED" -eq 1 ]; then
        # No copy: the plist points at the keg's own file, so `brew upgrade` moves the daemon the
        # same way it moves every other packaged thing. A copy here is what versions can outrun.
        if [ ! -f "$HOTLANE_BRAINBAR_DST" ]; then
            echo "ERROR: keg-pinned hotlane daemon missing at $HOTLANE_BRAINBAR_DST" >&2
            return 1
        fi
        echo "Keg-pinned: $HOTLANE_BRAINBAR_DST"
        return 0
    fi

    if [ ! -f "$script_src" ]; then
        script_src="$SCRIPT_DIR/../hotlane_brainbar_daemon.py"
    fi
    if [ ! -f "$script_src" ]; then
        echo "ERROR: hotlane_brainbar_daemon.py not found beside or above $SCRIPT_DIR" >&2
        return 1
    fi

    install -m 0755 "$script_src" "$HOTLANE_BRAINBAR_DST" || return 1
    echo "Installed: $HOTLANE_BRAINBAR_DST"
}

verify_hotlane_runtime() {
    local label="com.brainlayer.hotlane-brainbar"
    local domain="gui/$UID/$label"
    local attempts="${BRAINLAYER_LAUNCHD_VERIFY_ATTEMPTS:-10}"
    local interval="${BRAINLAYER_LAUNCHD_VERIFY_INTERVAL:-1}"
    local attempt=1
    local output=""
    local pid=""
    local process_command=""
    local process_name=""
    local process_matches=0
    local previous_pid=""
    local stable_samples=0

    # Success requires two running samples with the same PID, Python process,
    # and packaged daemon argument; this rejects disabled env-runner sleepers.
    while [ "$attempt" -le "$attempts" ]; do
        output="$(launchctl print "$domain" 2>&1 || true)"
        pid="$(
            printf '%s\n' "$output" \
                | awk -F'= ' '/^[[:space:]]*pid = [0-9]+$/ { print $2; exit }'
        )"
        process_command=""
        process_name=""
        process_matches=0
        if [ -n "$pid" ]; then
            process_command="$(ps -ww -p "$pid" -o command= 2>/dev/null || true)"
            process_name="$(
                ps -ww -p "$pid" -o ucomm= 2>/dev/null \
                    | awk '{$1=$1; print}' \
                    || true
            )"
            case "$process_name" in
                python*|Python*)
                    case "$process_command" in
                        *" $HOTLANE_BRAINBAR_DST"|*" $HOTLANE_BRAINBAR_DST "*)
                            process_matches=1
                            ;;
                    esac
                    ;;
            esac
        fi

        if grep -Eq '^[[:space:]]*state = running$' <<<"$output" \
            && [ -n "$pid" ] \
            && [ "$process_matches" -eq 1 ]; then
            if [ "$pid" = "$previous_pid" ]; then
                stable_samples=$((stable_samples + 1))
            else
                previous_pid="$pid"
                stable_samples=1
            fi
            if [ "$stable_samples" -ge 2 ]; then
                echo "  Verified running: $label (pid $pid)"
                return 0
            fi
        else
            previous_pid=""
            stable_samples=0
        fi

        attempt=$((attempt + 1))
        if [ "$attempt" -le "$attempts" ]; then
            sleep "$interval"
        fi
    done

    echo "ERROR: hotlane runtime verification failed after $attempts attempts" >&2
    printf '%s\n' "$output" >&2
    if [ -n "$pid" ] && [ "$process_matches" -ne 1 ]; then
        echo "ERROR: pid $pid process does not match packaged hotlane daemon: name=$process_name command=$process_command" >&2
    fi
    launchctl bootout "$domain" >/dev/null 2>&1 || true
    return 1
}

render_t3_ingest_selection() {
    # Read the same private env file as the job. Never source it as shell code.
    # Modify only the temporary plist; invalid selection leaves the installed job intact.
    BRAINLAYER_SKIP_DISABLE_GATES=1 "$BRAINLAYER_ENV_RUN" "$BRAINLAYER_PYTHON" - "$1" <<'PY'
import os
import plistlib
import sys
from pathlib import Path
from brainlayer.paths import resolve_t3_health_path

def absolute_path(value, key):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise SystemExit(f"ERROR: {key} must be an absolute path")
    return str(path)

version = os.environ.get("BRAINLAYER_T3_INGEST_PROJECTION_VERSION")
if version is not None and version not in {"1", "2"}:
    raise SystemExit("ERROR: BRAINLAYER_T3_INGEST_PROJECTION_VERSION must be 1 or 2")
state = os.environ.get("BRAINLAYER_T3_INGEST_STATE_DB")
if version and not state:
    raise SystemExit("ERROR: projection version requires explicit BRAINLAYER_T3_INGEST_STATE_DB")
state = absolute_path(state, "BRAINLAYER_T3_INGEST_STATE_DB") if state else None
destination = absolute_path(os.environ.get("BRAINLAYER_DB") or "~/.local/share/brainlayer/brainlayer.db", "BRAINLAYER_DB")
health = absolute_path(str(resolve_t3_health_path(destination)), "BRAINLAYER_T3_INGEST_HEALTH_PATH")
interval = os.environ.get("BRAINLAYER_T3_INGEST_INTERVAL_SECONDS")
if interval is not None and (not interval.isdecimal() or int(interval) < 60 or int(interval) > 86400):
    raise SystemExit("ERROR: BRAINLAYER_T3_INGEST_INTERVAL_SECONDS must be an integer from 60 to 86400")
path = Path(sys.argv[1])
with path.open("rb") as handle:
    plist = plistlib.load(handle)
if state:
    plist["ProgramArguments"] += ["--state-db", state]
if version:
    plist["ProgramArguments"] += ["--projection-version", version]
plist["ProgramArguments"] += ["--db", destination, "--health-path", health]
if interval is not None and "t3-audit" not in plist["ProgramArguments"]:
    plist.pop("StartCalendarInterval", None)
    plist["StartInterval"] = int(interval)
with path.open("wb") as handle:
    plistlib.dump(plist, handle)
PY
}

install_plist() {
    local name="$1"
    local src="$SCRIPT_DIR/com.brainlayer.${name}.plist"
    local dst="$LAUNCH_DIR/com.brainlayer.${name}.plist"

    if [ ! -f "$src" ]; then
        echo "ERROR: $src not found"
        return 1
    fi

    if [ "$name" = "hotlane-brainbar" ]; then
        install_hotlane_brainbar_daemon || return 1
    fi

    install_env_runner || return 1
    install_job_wrapper "$name" || return 1
    verify_config_file || return 1

    # XML-escape the interpreter path, then escape sed replacement metacharacters.
    # `&` is legal in a filename but means "the matched placeholder" to sed.
    local brainlayer_python_xml
    local brainlayer_python_sed
    local job_wrapper_sed
    local rendered_plist
    cleanup_install_temp
    rendered_plist="$(mktemp "${dst}.tmp.XXXXXX")" || return 1
    BRAINLAYER_INSTALL_TEMP="$rendered_plist"
    brainlayer_python_xml="$(printf '%s' "$BRAINLAYER_PYTHON" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g')" || return 1
    brainlayer_python_sed="$(printf '%s' "$brainlayer_python_xml" | sed -e 's/[\\&|]/\\&/g')" || return 1
    job_wrapper_sed="$(printf '%s' "$BRAINLAYER_JOB_WRAPPER" | sed -e 's/[\\&|]/\\&/g')" || return 1

    # Replace placeholders
    sed \
        -e "s|__HOME__|$HOME|g" \
        -e "s|__BRAINLAYER_BIN__|$BRAINLAYER_BIN|g" \
        -e "s|__BRAINLAYER_DIR__|$BRAINLAYER_DIR|g" \
        -e "s|__BRAINLAYER_LAUNCHD_DIR__|$BRAINLAYER_LAUNCHD_DIR|g" \
        -e "s|__PYTHON_BIN__|$PYTHON_BIN|g" \
        -e "s|__BRAINLAYER_PYTHON__|$brainlayer_python_sed|g" \
        -e "s|__REPO_ROOT__|$BRAINLAYER_DIR|g" \
        -e "s|__BRAINLAYER_ENV_FILE__|$BRAINLAYER_ENV_FILE|g" \
        -e "s|__BRAINLAYER_ENV_RUN__|$job_wrapper_sed|g" \
        -e "s|__HOTLANE_BRAINBAR_DAEMON__|$HOTLANE_BRAINBAR_DST|g" \
        "$src" > "$rendered_plist" || return 1

    if [ "$name" = "t3-ingest" ] || [ "$name" = "t3-audit" ]; then
        render_t3_ingest_selection "$rendered_plist" || return 1
    fi
    install_rendered_plist "$rendered_plist" "$dst" || return 1
    echo "  Logs: $LOG_DIR/ and $BRAINLAYER_LOG_DIR/"

    if [ "$name" = "health-check" ]; then
        BRAINLAYER_SKIP_DISABLE_GATES=1 "$BRAINLAYER_JOB_WRAPPER" "$BRAINLAYER_PYTHON" -m brainlayer.badge_state || return 1
    fi

    if ! load_plist "$name" "$PLIST_CHANGED"; then
        return 1
    fi
    if [ "$name" = "hotlane-brainbar" ] && [ "$LOAD_PLIST_SKIPPED" -ne 1 ] && ! verify_hotlane_runtime; then
        return 1
    fi
}

install_many() {
    local failures=0
    local name

    for name in "$@"; do
        if ! install_plist "$name"; then
            echo "ERROR: failed to install/load com.brainlayer.${name}" >&2
            failures=$((failures + 1))
        fi
    done

    if [ "$failures" -ne 0 ]; then
        echo "ERROR: failed to install/load $failures launchd service(s)" >&2
        return 1
    fi
}

install_backup_script() {
    local src="$SCRIPT_DIR/backup-daily.sh"
    local dst="$BRAINLAYER_LIB_DIR/backup-daily.sh"
    local escaped_brainlayer_dir

    if [ ! -f "$src" ]; then
        echo "ERROR: $src not found"
        return 1
    fi

    escaped_brainlayer_dir="$(printf '%s' "$BRAINLAYER_DIR" | sed 's/[\\&|]/\\&/g')" || return 1
    sed \
        -e "s|__BRAINLAYER_DIR_VALUE__|$escaped_brainlayer_dir|g" \
        "$src" > "$dst" || return 1
    chmod 755 "$dst" || return 1
    echo "Installed: $dst"
}

install_jsonl_backup_script() {
    local src="$SCRIPT_DIR/jsonl-backup.sh"
    local dst="$BRAINLAYER_LIB_DIR/jsonl-backup.sh"
    local escaped_brainlayer_dir

    if [ ! -f "$src" ]; then
        echo "ERROR: $src not found"
        return 1
    fi

    resolve_jsonl_backup_python || return 1

    escaped_brainlayer_dir="$(printf '%s' "$BRAINLAYER_DIR" | sed 's/[\\&|]/\\&/g')" || return 1
    sed \
        -e "s|__BRAINLAYER_DIR_VALUE__|$escaped_brainlayer_dir|g" \
        "$src" > "$dst" || return 1
    chmod 755 "$dst" || return 1
    echo "Installed: $dst"
}

install_tier0_watchdog() {
    local script_src="$SCRIPT_DIR/tier0-watchdog.sh"
    local plist_src="$SCRIPT_DIR/com.brainlayer.tier0-watchdog.plist"
    local plist_dst="$LAUNCH_DIR/com.brainlayer.tier0-watchdog.plist"
    local escaped_home
    local escaped_tier0_watchdog_dst
    local rendered_plist
    cleanup_install_temp
    rendered_plist="$(mktemp "${plist_dst}.tmp.XXXXXX")" || return 1
    BRAINLAYER_INSTALL_TEMP="$rendered_plist"

    if [ ! -f "$script_src" ]; then
        script_src="$SCRIPT_DIR/../tier0-watchdog.sh"
    fi
    if [ ! -f "$script_src" ]; then
        echo "ERROR: tier0-watchdog.sh not found beside or above $SCRIPT_DIR"
        return 1
    fi
    if [ ! -f "$plist_src" ]; then
        echo "ERROR: $plist_src not found"
        return 1
    fi

    escaped_home="$(
        printf '%s' "$HOME" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_tier0_watchdog_dst="$(
        printf '%s' "$TIER0_WATCHDOG_DST" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1

    install -m 0755 "$script_src" "$TIER0_WATCHDOG_DST" || return 1
    sed \
        -e "s|__HOME__|$escaped_home|g" \
        -e "s|__TIER0_WATCHDOG_SCRIPT__|$escaped_tier0_watchdog_dst|g" \
        "$plist_src" > "$rendered_plist" || return 1
    install_rendered_plist "$rendered_plist" "$plist_dst" || return 1

    echo "Installed: $TIER0_WATCHDOG_DST"
    echo "  Logs: $LOG_DIR/ and $BRAINLAYER_LOG_DIR/"
    load_plist tier0-watchdog "$PLIST_CHANGED"
}

install_throughput_watchdog() {
    local script_src="$SCRIPT_DIR/throughput-watchdog.py"
    local plist_src="$SCRIPT_DIR/com.brainlayer.throughput-watchdog.plist"
    local plist_dst="$LAUNCH_DIR/com.brainlayer.throughput-watchdog.plist"
    local escaped_env_file
    local escaped_env_run
    local escaped_home
    local escaped_python_bin
    local escaped_watchdog_dst
    local rendered_plist
    cleanup_install_temp
    rendered_plist="$(mktemp "${plist_dst}.tmp.XXXXXX")" || return 1
    BRAINLAYER_INSTALL_TEMP="$rendered_plist"

    if [ ! -f "$script_src" ]; then
        echo "ERROR: throughput-watchdog.py not found in $SCRIPT_DIR"
        return 1
    fi
    if [ ! -f "$plist_src" ]; then
        echo "ERROR: $plist_src not found"
        return 1
    fi

    install_env_runner || return 1
    install_job_wrapper throughput-watchdog || return 1
    verify_config_file || return 1

    escaped_home="$(
        printf '%s' "$HOME" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_env_file="$(
        printf '%s' "$BRAINLAYER_ENV_FILE" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_env_run="$(
        printf '%s' "$BRAINLAYER_JOB_WRAPPER" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_watchdog_dst="$(
        printf '%s' "$THROUGHPUT_WATCHDOG_DST" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_python_bin="$(
        printf '%s' "$PYTHON_BIN" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1

    install -m 0755 "$script_src" "$THROUGHPUT_WATCHDOG_DST" || return 1
    sed \
        -e "s|__HOME__|$escaped_home|g" \
        -e "s|__BRAINLAYER_ENV_FILE__|$escaped_env_file|g" \
        -e "s|__BRAINLAYER_ENV_RUN__|$escaped_env_run|g" \
        -e "s|__PYTHON_BIN__|$escaped_python_bin|g" \
        -e "s|__THROUGHPUT_WATCHDOG_SCRIPT__|$escaped_watchdog_dst|g" \
        "$plist_src" > "$rendered_plist" || return 1
    install_rendered_plist "$rendered_plist" "$plist_dst" || return 1

    echo "Installed: $THROUGHPUT_WATCHDOG_DST"
    echo "  Logs: $LOG_DIR/ and $BRAINLAYER_LOG_DIR/"
    load_plist throughput-watchdog "$PLIST_CHANGED"
}

# The fleet watchdog carries a com.etanhey.* label, so the generic load/unload/remove
# helpers (which hardcode com.brainlayer.${name}.plist) cannot drive it. These four
# functions are its explicit-path equivalents, modelled on install_tier0_watchdog.
load_fleet_watchdog() {
    local plist_changed="${1:-0}"
    local plist_dst="$LAUNCH_DIR/$FLEET_WATCHDOG_PLIST_NAME"
    local domain="gui/$UID/$FLEET_WATCHDOG_LABEL"
    local disabled_rc=0
    local unload_attempts="${BRAINLAYER_LAUNCHD_UNLOAD_ATTEMPTS:-}"
    local unload_interval="${BRAINLAYER_LAUNCHD_UNLOAD_INTERVAL:-0.1}"
    local unload_attempt=1
    local confirmed_unloaded=0
    local plist_exit_timeout=""

    if [ -f "${plist_dst}.reload-pending" ]; then
        plist_changed=1
    fi

    if [ -z "$unload_attempts" ]; then
        plist_exit_timeout="$(
            "$PYTHON_BIN" -c '
import plistlib
import sys

with open(sys.argv[1], "rb") as plist_file:
    value = plistlib.load(plist_file).get("ExitTimeOut")
if isinstance(value, (int, float)) and value >= 0:
    print(value)
' "$plist_dst" 2>/dev/null || true
        )"
        if [ -n "$plist_exit_timeout" ]; then
            if ! unload_attempts="$(awk -v timeout="$plist_exit_timeout" -v interval="$unload_interval" '
                BEGIN {
                    if (interval <= 0 || timeout < 0) exit 1
                    quotient = timeout / interval
                    attempts = int(quotient)
                    if (attempts < quotient) attempts++
                    print attempts + 1
                }
            ')"; then
                unload_attempts=""
            fi
        fi
    fi
    unload_attempts="${unload_attempts:-20}"

    case "$unload_attempts" in
        *[!0-9]*)
            echo "ERROR: unload attempts must be a positive integer for $FLEET_WATCHDOG_LABEL; got '$unload_attempts'" >&2
            return 1
            ;;
    esac
    if [ "$unload_attempts" -lt 1 ]; then
        echo "ERROR: unload attempts must be a positive integer for $FLEET_WATCHDOG_LABEL; got '$unload_attempts'" >&2
        return 1
    fi

    LOAD_PLIST_SKIPPED=0
    label_disabled_by_operator "$FLEET_WATCHDOG_LABEL" || disabled_rc=$?
    case "$disabled_rc" in
        0)
            echo "SKIP: $FLEET_WATCHDOG_LABEL disabled by operator ($0 fleet-watchdog-resume to re-arm)"
            LOAD_PLIST_SKIPPED=1
            return 0
            ;;
        1) ;;
        *) return 1 ;;
    esac

    if [ "$plist_changed" -eq 0 ] && launchctl print "$domain" >/dev/null 2>&1; then
        echo "  Unchanged and loaded: $FLEET_WATCHDOG_LABEL"
        return 0
    fi

    launchctl bootout "$domain" 2>/dev/null || true
    while [ "$unload_attempt" -le "$unload_attempts" ]; do
        if ! launchctl print "$domain" >/dev/null 2>&1; then
            confirmed_unloaded=1
            break
        fi
        unload_attempt=$((unload_attempt + 1))
        if [ "$unload_attempt" -le "$unload_attempts" ]; then
            sleep "$unload_interval"
        fi
    done
    if [ "$confirmed_unloaded" -ne 1 ]; then
        echo "ERROR: $FLEET_WATCHDOG_LABEL did not unload before replacement; refusing to enable or bootstrap" >&2
        return 1
    fi
    launchctl enable "$domain" 2>/dev/null || true
    if ! launchctl bootstrap "gui/$UID" "$plist_dst"; then
        echo "ERROR: launchctl bootstrap failed for $FLEET_WATCHDOG_LABEL" >&2
        return 1
    fi
    if ! launchctl print "$domain" >/dev/null; then
        echo "ERROR: launchctl print failed for $FLEET_WATCHDOG_LABEL after bootstrap" >&2
        return 1
    fi
    rm -f "${plist_dst}.reload-pending"
    echo "  Loaded: $FLEET_WATCHDOG_LABEL"
}

install_fleet_watchdog() {
    local script_src="$SCRIPT_DIR/fleet-watchdog.sh"
    local plist_src="$SCRIPT_DIR/$FLEET_WATCHDOG_PLIST_NAME"
    local plist_dst="$LAUNCH_DIR/$FLEET_WATCHDOG_PLIST_NAME"
    local escaped_home
    local escaped_fleet_watchdog_dst
    local rendered_plist
    cleanup_install_temp
    rendered_plist="$(mktemp "${plist_dst}.tmp.XXXXXX")" || return 1
    BRAINLAYER_INSTALL_TEMP="$rendered_plist"

    if [ ! -f "$script_src" ]; then
        echo "ERROR: fleet-watchdog.sh not found in $SCRIPT_DIR"
        return 1
    fi
    if [ ! -f "$plist_src" ]; then
        echo "ERROR: $plist_src not found"
        return 1
    fi

    escaped_home="$(
        printf '%s' "$HOME" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1
    escaped_fleet_watchdog_dst="$(
        printf '%s' "$FLEET_WATCHDOG_DST" \
            | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' -e 's/[\\&|]/\\&/g'
    )" || return 1

    install -m 0755 "$script_src" "$FLEET_WATCHDOG_DST" || return 1
    sed \
        -e "s|__HOME__|$escaped_home|g" \
        -e "s|__FLEET_WATCHDOG_SCRIPT__|$escaped_fleet_watchdog_dst|g" \
        "$plist_src" > "$rendered_plist" || return 1
    install_rendered_plist "$rendered_plist" "$plist_dst" || return 1

    echo "Installed: $FLEET_WATCHDOG_DST"
    echo "  Logs: $LOG_DIR/brainlayer/"
    echo "  NOTE: while this watchdog runs, 'launchctl bootout' on a com.brainlayer.* label does"
    echo "        NOT hold -- it is re-bootstrapped within 300s. Quiesce for upgrades with:"
    echo "          $0 fleet-watchdog-quiesce"
    load_fleet_watchdog "$PLIST_CHANGED"
}

# fd 9 stays open in this shell through the disable/enable and bootout/bootstrap.
# The maintenance owner uses the same lock when it releases or recovers a hold.
guard_watchdog_command() {
    local root="$HOME/.local/share/brainlayer"
    mkdir -p "$root"
    exec 9<>"$root/fleet-watchdog-hold.lock"
    /usr/bin/python3 - "$1" <<'PY_HOLD'
import fcntl, json, os, stat, sys, tempfile
from pathlib import Path
action = sys.argv[1]
marker = Path.home() / ".local/share/brainlayer/fleet-watchdog-hold.json"
lock = os.stat(marker.with_suffix(".lock"), follow_symlinks=False)
if not stat.S_ISREG(lock.st_mode) or not os.path.samestat(lock, os.fstat(9)):
    raise SystemExit("invalid maintenance hold lock")
try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("maintenance hold changing; retry the watchdog command")
if marker.exists() or marker.is_symlink():
    if action == "fleet-watchdog-resume" or marker.is_symlink():
        import subprocess
        refusal = "maintenance hold present; cannot resume the fleet watchdog"
        try:
            if marker.is_symlink():
                raise ValueError
            owner = json.loads(marker.read_text())
            kernel_start = owner.get("pid_kernel_start")
            pid, start = owner["pid"], kernel_start or owner["pid_start_time"]
            if type(pid) is not int or pid <= 0 or not isinstance(start, str) or not start:
                raise ValueError
            # Match maintenance's owner identity, including PID reuse.
            proc = Path(f"/proc/{pid}/stat")
            if kernel_start:
                # process_start.kernel_start_time: no time zone, no language.
                import ctypes, struct
                info = ctypes.create_string_buffer(136)
                size = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo(pid, 3, 0, info, 136)
                current = "kernel:%d:%d" % struct.unpack_from("QQ", info.raw, 120) if size == 136 else ""
            elif proc.exists():
                current = proc.read_text().rsplit(")", 1)[1].split()[19]
            else:
                result = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)],
                                        capture_output=True, text=True, timeout=2)
                current = " ".join(result.stdout.split())
        except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError):
            raise SystemExit(f"{refusal}. Check the damaged or unreadable marker at {marker}")
        if current == start:
            raise SystemExit(f"{refusal}. Maintenance is active; wait for it to finish.")
        raise SystemExit(f"{refusal}. Recover the stale hold with brainlayer health-check --heal")
    record = json.loads(marker.read_text())
    record["operator_disabled"] = True
    with tempfile.NamedTemporaryFile(dir=marker.parent, mode="w", delete=False) as out:
        json.dump(record, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, marker)
    directory = os.open(marker.parent, os.O_RDONLY)
    os.fsync(directory)
    os.close(directory)
    print("Maintenance hold will keep the fleet watchdog disabled.", file=sys.stderr)
PY_HOLD
}

# The only supported way to make a bootout hold across an upgrade. `launchctl bootout`
# alone is reverted within 300s (M1 false green, 2026-09-02: 1.5.11 installed, 1.5.10
# still served, every pid green). `launchctl disable` is what actually holds, because
# every reviver -- this installer, throughput-watchdog.py, fleet-watchdog.sh -- consults
# `launchctl print-disabled` first.
quiesce_fleet_watchdog() {
    local domain="gui/$UID/$FLEET_WATCHDOG_LABEL"
    local disabled_rc=0

    if ! launchctl disable "$domain"; then
        echo "ERROR: launchctl disable failed for $FLEET_WATCHDOG_LABEL" >&2
        return 1
    fi
    launchctl bootout "$domain" 2>/dev/null || true

    label_disabled_by_operator "$FLEET_WATCHDOG_LABEL" || disabled_rc=$?
    if [ "$disabled_rc" -ne 0 ]; then
        echo "ERROR: $FLEET_WATCHDOG_LABEL is not reported disabled after launchctl disable" >&2
        return 1
    fi
    echo "Quiesced: $FLEET_WATCHDOG_LABEL (disabled; bootout of com.brainlayer.* labels now holds)"
    echo "  Re-arm with: $0 fleet-watchdog-resume"
}

resume_fleet_watchdog() {
    local plist_dst="$LAUNCH_DIR/$FLEET_WATCHDOG_PLIST_NAME"
    local domain="gui/$UID/$FLEET_WATCHDOG_LABEL"

    # Existence first: enabling before this check would leave the label enabled but
    # unbootstrapped, i.e. neither quiesced nor running.
    if [ ! -f "$plist_dst" ]; then
        echo "ERROR: $plist_dst not found; run '$0 fleet-watchdog' first" >&2
        return 1
    fi
    if ! launchctl enable "$domain"; then
        echo "ERROR: launchctl enable failed for $FLEET_WATCHDOG_LABEL" >&2
        return 1
    fi
    launchctl bootout "$domain" 2>/dev/null || true
    if ! launchctl bootstrap "gui/$UID" "$plist_dst"; then
        echo "ERROR: launchctl bootstrap failed for $FLEET_WATCHDOG_LABEL" >&2
        return 1
    fi
    rm -f "${plist_dst}.reload-pending"
    echo "Resumed: $FLEET_WATCHDOG_LABEL"
}

remove_fleet_watchdog() {
    local plist_dst="$LAUNCH_DIR/$FLEET_WATCHDOG_PLIST_NAME"
    launchctl bootout "gui/$UID/$FLEET_WATCHDOG_LABEL" 2>/dev/null || true
    rm -f "$plist_dst"
    rm -f "${plist_dst}.reload-pending"
    rm -f "$FLEET_WATCHDOG_DST"
    echo "Removed: $FLEET_WATCHDOG_LABEL"
}

remove_plist() {
    local name="$1"
    local dst="$LAUNCH_DIR/com.brainlayer.${name}.plist"
    if [ ! -f "$dst" ]; then
        local domain="gui/$UID/com.brainlayer.$name"
        if launchctl print "$domain" >/dev/null 2>&1 && { ! launchctl bootout "$domain" || ! unload_plist "$name" --wait-only; }; then
            echo "ERROR: could not retire $domain without a plist; refusing to remove its executable" >&2
            return 1
        fi
    elif ! unload_plist "$name"; then
        return 1
    fi
    rm -f "$dst"
    rm -f "${dst}.reload-pending"
    rm -f "${dst}.loaded-keg"
    remove_job_wrapper "$name"
    echo "Removed: com.brainlayer.${name}"
}

case "${1:-all}" in
    index)
        install_plist index
        ;;
    enrich|enrichment)
        remove_plist enrichment
        remove_plist enrich
        echo "ERROR: enrichment is retired; old services removed; no service was installed" >&2
        exit 1
        ;;
    watch)
        install_plist watch
        ;;
    decay)
        install_plist decay
        ;;
    load)
        case "${2:-}" in
            ""|enrich|enrichment)
                echo "ERROR: load requires an explicit active service name; enrichment is retired" >&2
                exit 1
                ;;
        esac
        load_plist "$2"
        ;;
    unload)
        if [ -z "${2:-}" ]; then
            echo "ERROR: unload requires an explicit service name" >&2
            exit 1
        fi
        unload_plist "$2"
        ;;
    checkpoint)
        install_plist wal-checkpoint
        ;;
    drain)
        install_plist drain
        ;;
    repair-fts)
        install_plist repair-fts
        ;;
    backup)
        install_backup_script
        install_plist backup-daily
        ;;
    jsonl|jsonl-backup)
        install_jsonl_backup_script
        install_plist jsonl-backup
        ;;
    maintenance-nightly)
        install_plist maintenance-nightly
        ;;
    maintenance-weekly)
        install_plist maintenance-weekly
        ;;
    maintenance)
        install_many maintenance-nightly maintenance-weekly
        ;;
    health-check)
        install_plist health-check
        ;;
    log-cap)
        install_plist log-cap
        ;;
    observability)
        install_plist observability
        ;;
    tier0|tier0-watchdog)
        install_tier0_watchdog
        ;;
    throughput-watchdog)
        install_throughput_watchdog
        ;;
    fleet|fleet-watchdog)
        install_fleet_watchdog
        ;;
    fleet-watchdog-quiesce)
        guard_watchdog_command "$1" || exit 1
        quiesce_fleet_watchdog
        ;;
    fleet-watchdog-resume)
        guard_watchdog_command "$1" || exit 1
        resume_fleet_watchdog
        ;;
    hotlane|hotlane-brainbar)
        install_plist hotlane-brainbar
        ;;
    p0-counter)
        install_plist p0-counter
        ;;
    t3-ingest)
        echo "Installing T3 ingestion and its daily read-only t3-audit coverage check."
        install_many t3-ingest t3-audit
        ;;
    t3-audit)
        install_plist t3-audit
        ;;
    all)
        remove_plist enrichment
        remove_plist enrich
        install_env_runner
        verify_config_file
        verify_gemini_env_file
        failures=0
        if ! install_many index t3-ingest t3-audit drain watch hotlane-brainbar; then
            failures=1
        fi
        if ! install_many decay wal-checkpoint repair-fts; then
            failures=1
        fi
        if ! install_backup_script; then
            failures=1
        elif ! install_many backup-daily; then
            failures=1
        fi
        if ! install_jsonl_backup_script; then
            failures=1
        elif ! install_many jsonl-backup; then
            failures=1
        fi
        if ! install_many maintenance-nightly maintenance-weekly health-check log-cap observability p0-counter; then
            failures=1
        fi
        if ! install_tier0_watchdog; then
            failures=1
        fi
        if ! install_throughput_watchdog; then
            failures=1
        fi
        if ! install_fleet_watchdog; then
            failures=1
        fi
        if [ "$failures" -ne 0 ]; then
            exit 1
        fi
        ;;
    remove)
        remove_plist index
        remove_plist t3-ingest
        remove_plist t3-audit
        remove_plist enrich
        remove_plist enrichment
        remove_plist watch
        remove_plist decay
        remove_plist drain
        remove_plist wal-checkpoint
        remove_plist repair-fts
        remove_plist backup-daily
        remove_plist jsonl-backup
        remove_plist maintenance-nightly
        remove_plist maintenance-weekly
        remove_plist health-check
        remove_plist log-cap
        remove_plist observability
        remove_plist tier0-watchdog
        remove_plist throughput-watchdog
        remove_fleet_watchdog
        remove_plist hotlane-brainbar
        remove_plist p0-counter
        rm -f "$BRAINLAYER_LIB_DIR/backup-daily.sh"
        rm -f "$BRAINLAYER_LIB_DIR/jsonl-backup.sh"
        rm -f "$TIER0_WATCHDOG_DST"
        rm -f "$THROUGHPUT_WATCHDOG_DST"
        # NOT "$HOTLANE_BRAINBAR_DST": in a keg that variable names the keg's OWN shipped file, and
        # Homebrew owns it. Removing it would unlink a packaged file and make the next keg-pinned
        # install fail closed until someone reinstalls the formula. `remove` only ever unmakes what
        # this installer made, which is the ~/.local/lib copy -- named literally so that a future
        # change to what HOTLANE_BRAINBAR_DST MEANS cannot silently make this destructive again.
        rm -f "$BRAINLAYER_LIB_DIR/hotlane_brainbar_daemon.py"
        ;;
    *)
        launchd_install_usage
        exit 1
        ;;
esac

echo ""
echo "Done. Check logs at: $LOG_DIR/"
echo "Status: launchctl list | grep brainlayer"
