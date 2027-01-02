#!/usr/bin/env bash
# Build BrainBar as a proper macOS .app bundle.
#
# Usage: bash brain-bar/build-app.sh [--dry-run] [--force-worktree-build] [--force-dirty]
#
# Output: .build.noindex/build/BrainBar.app (override with BRAINBAR_APP_DIR)

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash brain-bar/build-app.sh [--dry-run] [--force-worktree-build] [--force-dirty]

Options:
  --dry-run               Validate guards and print the resolved app path without building
  --force-worktree-build  Allow non-canonical repo builds, but route them to a DEV app bundle
  --force-dirty           Allow builds from a dirty tree after explicit review
EOF
}

DRY_RUN=0
FORCE_WORKTREE_BUILD=0
FORCE_DIRTY=0
DEV_BUNDLE_BUILD=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            ;;
        --force-worktree-build)
            FORCE_WORKTREE_BUILD=1
            ;;
        --force-dirty)
            FORCE_DIRTY=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[build-app] ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PACKAGE_DIR="$SCRIPT_DIR"
BUNDLE_DIR="$SCRIPT_DIR/bundle"
SIGN_IDENTITY="${BRAINBAR_CODESIGN_IDENTITY:-Developer ID Application: Etan Heyman (PPN23G925Y)}"
BRAINBAR_NOTARY_PROFILE="${BRAINBAR_NOTARY_PROFILE:-${BRAINBAR_NOTARY_KEYCHAIN_PROFILE:-}}"
BRAINBAR_NOTARY_APPLE_ID="${BRAINBAR_NOTARY_APPLE_ID:-}"
BRAINBAR_NOTARY_PASSWORD="${BRAINBAR_NOTARY_PASSWORD:-}"
BRAINBAR_NOTARY_TEAM_ID="${BRAINBAR_NOTARY_TEAM_ID:-PPN23G925Y}"
BRAINBAR_NOTARY_KEY="${BRAINBAR_NOTARY_KEY:-}"
BRAINBAR_NOTARY_KEY_ID="${BRAINBAR_NOTARY_KEY_ID:-}"
BRAINBAR_NOTARY_ISSUER="${BRAINBAR_NOTARY_ISSUER:-}"
BRAINBAR_PROTECTED_APPLICATIONS_DIR="${BRAINBAR_PROTECTED_APPLICATIONS_DIR:-/Applications}"
# Rule 5 of the drift-proof contract: bare `brew` is not on a non-interactive ssh PATH.
# Set BRAINBAR_BREW_BIN explicitly to pin (or, with a bogus path, to disable) the lookup.
BRAINBAR_BREW_BIN="${BRAINBAR_BREW_BIN-}"
BRAINBAR_CASK_NAME="${BRAINBAR_CASK_NAME:-brainbar}"

UI_PLIST_LABEL="com.brainlayer.brainbar"
DAEMON_PLIST_LABEL="com.brainlayer.brainbar-daemon"
UI_PLIST_FILENAME="$UI_PLIST_LABEL.plist"
DAEMON_PLIST_FILENAME="$DAEMON_PLIST_LABEL.plist"
UI_PLIST_SRC="$BUNDLE_DIR/$UI_PLIST_FILENAME"
DAEMON_PLIST_SRC="$BUNDLE_DIR/$DAEMON_PLIST_FILENAME"
APP_ICON_SRC="$BUNDLE_DIR/AppIcon.icns"
UI_PLIST_DST="$HOME/Library/LaunchAgents/$UI_PLIST_FILENAME"
DAEMON_PLIST_DST="$HOME/Library/LaunchAgents/$DAEMON_PLIST_FILENAME"
LAUNCH_DOMAIN="gui/$(id -u)"
SOCKET_PATH="${BRAINBAR_SOCKET_PATH:-/tmp/brainbar.sock}"
PLIST_BUDDY="${BRAINBAR_PLIST_BUDDY:-/usr/libexec/PlistBuddy}"
LSREGISTER="${BRAINBAR_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister}"
CANONICAL_REPO_ROOT="${BRAINBAR_CANONICAL_REPO_ROOT:-$HOME/Gits/brainlayer}"
BRAINLAYER_LOG_DIR="$HOME/Library/Logs/brainlayer"

if [ -d "$CANONICAL_REPO_ROOT" ]; then
    CANONICAL_REPO_ROOT="$(cd "$CANONICAL_REPO_ROOT" && pwd -P)"
fi

CURRENT_REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || true)"
if [ -z "$CURRENT_REPO_ROOT" ]; then
    echo "[build-app] ERROR: build-app.sh must run from a git checkout" >&2
    exit 1
fi
CURRENT_REPO_ROOT="$(cd "$CURRENT_REPO_ROOT" && pwd -P)"

resolve_branch_name() {
    local branch
    branch="$(git -C "$CURRENT_REPO_ROOT" rev-parse --abbrev-ref HEAD)"
    if [ "$branch" = "HEAD" ]; then
        branch="detached-$(git -C "$CURRENT_REPO_ROOT" rev-parse --short HEAD)"
    fi
    printf '%s\n' "$branch"
}

sanitize_branch_name() {
    printf '%s' "$1" | sed 's#[[:space:]/]#-#g; s/[^A-Za-z0-9._-]/-/g'
}

dev_bundle_apps_dir() {
    printf '%s\n' "$HOME/Applications"
}

normalize_app_dir_path() {
    while [ "$APP_DIR" != "/" ] && [[ "$APP_DIR" == */ ]]; do
        APP_DIR="${APP_DIR%/}"
    done
}

canonical_compare_path() {
    local path="$1"
    local dir
    local base
    while [ "$path" != "/" ] && [[ "$path" == */ ]]; do
        path="${path%/}"
    done
    if [ -d "$path" ]; then
        (cd "$path" && pwd -P)
        return
    fi
    dir="$(dirname "$path")"
    base="$(basename "$path")"
    if [ -d "$dir" ]; then
        printf '%s/%s\n' "$(cd "$dir" && pwd -P)" "$base"
        return
    fi
    printf '%s\n' "$path"
}

protected_resident_app_path() {
    local apps_dir="$BRAINBAR_PROTECTED_APPLICATIONS_DIR"
    while [ "$apps_dir" != "/" ] && [[ "$apps_dir" == */ ]]; do
        apps_dir="${apps_dir%/}"
    done
    printf '%s\n' "$apps_dir/BrainBar.app"
}

app_dir_targets_protected_resident() {
    [ "$(canonical_compare_path "$APP_DIR")" = "$(canonical_compare_path "$(protected_resident_app_path)")" ]
}

brew_bin() {
    # An explicit setting is authoritative, but an unusable value is uncertainty,
    # not evidence that the protected resident app is unmanaged.
    if [ -n "$BRAINBAR_BREW_BIN" ]; then
        if [ -x "$BRAINBAR_BREW_BIN" ]; then
            printf '%s\n' "$BRAINBAR_BREW_BIN"
            return 0
        fi
        return 2
    fi
    if [ -x /opt/homebrew/bin/brew ]; then
        printf '%s\n' /opt/homebrew/bin/brew
        return 0
    fi
    command -v brew 2>/dev/null || return 2
}

brew_manages_cask() {
    local brew casks cask
    brew="$(brew_bin)" || return 2
    [ -n "$brew" ] || return 2
    casks="$("$brew" list --cask 2>/dev/null)" || return 2
    while IFS= read -r cask; do
        [ "$cask" = "$BRAINBAR_CASK_NAME" ] && return 0
    done <<< "$casks"
    return 1
}

# Contract rule 7 -- stop the drift at its source.
#
# VoiceBar lost eight weeks to exactly this: build-app.sh wrote a fresh bundle into
# /Applications in place, brew was never told, and its ledger kept claiming the old
# version. The next `brew upgrade --cask` then ran the OLD version's uninstall recipe
# (`delete:` -> `sudo rm`), which has no TTY over ssh, aborted, and destroyed the
# LaunchAgents without ever reinstalling.
#
# So: refuse to write over a brew-managed BrainBar.app. Never re-register silently --
# a build script that mutates Homebrew's ledger is a second source of truth.
refuse_brew_managed_app_dir() {
    local brew_status
    app_dir_targets_protected_resident || return 0
    if brew_manages_cask; then
        brew_status=0
    else
        brew_status=$?
    fi
    if [ "$brew_status" -eq 1 ]; then
        return 0
    fi
    if [ "$brew_status" -ne 0 ]; then
        echo "[build-app] ERROR: could not determine whether Homebrew manages $BRAINBAR_CASK_NAME" >&2
        echo "[build-app] using ${BRAINBAR_BREW_BIN:-brew discovery}; refusing to overwrite $APP_DIR." >&2
        echo "[build-app] Build elsewhere with BRAINBAR_APP_DIR=\"\$PWD/.build.noindex/build/BrainBar.app\"." >&2
        exit 1
    fi

    echo "[build-app] ERROR: refusing to build over the Homebrew-managed app at $APP_DIR" >&2
    echo "[build-app] Homebrew has $BRAINBAR_CASK_NAME registered; writing here in place creates" >&2
    echo "[build-app] silent drift, and the next 'brew upgrade --cask' destroys the install." >&2
    echo "[build-app] Do one of these instead:" >&2
    echo "[build-app]   * update from the cask:  bash scripts/brainlayer-update-brainbar.sh" >&2
    echo "[build-app]   * build somewhere else:  BRAINBAR_APP_DIR=\"\$PWD/.build.noindex/build/BrainBar.app\" bash brain-bar/build-app.sh" >&2
    exit 1
}

notary_credentials_available() {
    if [ -n "$BRAINBAR_NOTARY_PROFILE" ]; then
        return 0
    fi
    if [ -n "$BRAINBAR_NOTARY_APPLE_ID" ] && [ -n "$BRAINBAR_NOTARY_PASSWORD" ] && [ -n "$BRAINBAR_NOTARY_TEAM_ID" ]; then
        return 0
    fi
    if [ -n "$BRAINBAR_NOTARY_KEY" ] && [ -n "$BRAINBAR_NOTARY_KEY_ID" ] && [ -n "$BRAINBAR_NOTARY_ISSUER" ]; then
        return 0
    fi
    return 1
}

protect_notarized_resident_before_rebuild() {
    local resident_path
    if ! app_dir_targets_protected_resident || [ ! -d "$APP_DIR" ]; then
        return 0
    fi
    resident_path="$(protected_resident_app_path)"

    if ! spctl --assess --type execute "$resident_path" >/dev/null 2>&1; then
        if ! notary_credentials_available; then
            echo "[build-app] WARNING: Notary credentials not configured; resident rebuild will install an unnotarized app." >&2
        fi
        return 0
    fi

    if notary_credentials_available; then
        return 0
    fi

    echo "[build-app] ERROR: Refusing to replace notarized $(protected_resident_app_path) with an unnotarized local rebuild." >&2
    echo "[build-app] Set BRAINBAR_NOTARY_PROFILE=notary-layers or install from the cask:" >&2
    echo "[build-app]   bash scripts/brainlayer-update-brainbar.sh" >&2
    echo "[build-app] (Do not run 'brew reinstall'/'brew upgrade' by hand: both execute the OLD" >&2
    echo "[build-app]  installed version's uninstall recipe, which can shell to sudo and abort.)" >&2
    return 1
}

PROTECTED_RESIDENT_STAGED_BUILD=0
PROTECTED_RESIDENT_FINAL_APP_DIR=""
PROTECTED_RESIDENT_STAGING_ROOT=""

cleanup_protected_resident_staging() {
    if [ -n "$PROTECTED_RESIDENT_STAGING_ROOT" ] && [ -d "$PROTECTED_RESIDENT_STAGING_ROOT" ]; then
        rm -rf "$PROTECTED_RESIDENT_STAGING_ROOT"
    fi
}

stage_protected_resident_rebuild() {
    if [ "$DRY_RUN" -eq 1 ] || ! app_dir_targets_protected_resident || ! notary_credentials_available; then
        return 0
    fi

    local tmp_parent="$CURRENT_REPO_ROOT/.build.noindex"
    mkdir -p "$tmp_parent"
    PROTECTED_RESIDENT_STAGED_BUILD=1
    PROTECTED_RESIDENT_FINAL_APP_DIR="$(protected_resident_app_path)"
    PROTECTED_RESIDENT_STAGING_ROOT="$(mktemp -d "${tmp_parent%/}/brainbar-resident-rebuild.XXXXXX")"
    APP_DIR="$PROTECTED_RESIDENT_STAGING_ROOT/BrainBar.app"
    trap cleanup_protected_resident_staging EXIT
    echo "[build-app] Protected resident rebuild will stage at $APP_DIR before replacing $PROTECTED_RESIDENT_FINAL_APP_DIR"
}

recover_protected_resident() {
    local final="$1" work="$2"
    if [ -e "$work/old" ] || [ -L "$work/old" ]; then
        if [ -e "$final" ] || [ -L "$final" ] || ! mv "$work/old" "$final"; then
            echo "[build-app] ERROR: Cannot restore automatically. Original retained at $work/old" >&2
            return 1
        fi
    fi
    if [ -e "$final" ] || [ -L "$final" ]; then
        echo "[build-app] ERROR: Promotion failed. Original kept at $final" >&2
    else
        echo "[build-app] ERROR: Promotion failed. No resident at $final" >&2
    fi
}

promote_protected_resident_rebuild() {
    if [ "$PROTECTED_RESIDENT_STAGED_BUILD" -ne 1 ]; then
        return 0
    fi

    echo "[build-app] Replacing protected resident app after successful signing and notarization..."
    local final="$PROTECTED_RESIDENT_FINAL_APP_DIR" parent work
    local unchanged="No resident at $final"
    if [ -e "$final" ] || [ -L "$final" ]; then
        unchanged="Original kept at $final"
    fi
    # Finish any cross-volume transfer before moving the resident. The remaining
    # renames and rollback stay on the destination volume, outside the EXIT trap.
    if ! parent="$(dirname "$final")" || ! mkdir -p "$parent" ||
       ! work="$(mktemp -d "$parent/.brainbar-promote.XXXXXX")"; then
        echo "[build-app] ERROR: Cannot prepare destination. $unchanged" >&2
        return 1
    fi
    if ! mv "$APP_DIR" "$work/new"; then
        echo "[build-app] ERROR: Cannot transfer replacement. $unchanged" >&2
        rm -rf "$work"
        return 1
    fi
    if [ -e "$final" ] || [ -L "$final" ]; then
        # The script has only an EXIT trap. Protect the rename gap without replacing it.
        trap 'trap "" INT TERM HUP; recover_protected_resident "$final" "$work" || :; exit 1' INT TERM HUP
        if ! mv "$final" "$work/old"; then
            trap - INT TERM HUP
            echo "[build-app] ERROR: Original kept at $final. Replacement retained at $work/new" >&2
            return 1
        fi
    fi
    if ! mv "$work/new" "$final"; then
        trap '' INT TERM HUP
        if recover_protected_resident "$final" "$work"; then
            rm -rf "$work"
        fi
        trap - INT TERM HUP
        return 1
    fi
    trap - INT TERM HUP
    APP_DIR="$final"
    rm -rf "$work"
}

safe_branch_is_checked_out_anywhere() {
    local safe_branch="$1"
    local bundle_sha="${2:-}"
    local detached_sha=""
    case "$safe_branch" in
        detached-*)
            detached_sha="${safe_branch#detached-}"
            ;;
    esac

    local line
    local head_sha=""
    local has_branch=0
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            HEAD\ *)
                head_sha="${line#HEAD }"
                ;;
            branch\ refs/heads/*)
                has_branch=1
                local branch
                branch="${line#branch refs/heads/}"
                if [ "$(sanitize_branch_name "$branch")" = "$safe_branch" ]; then
                    return 0
                fi
                ;;
            "")
                if [ -n "$detached_sha" ] && [ "${head_sha#"$detached_sha"}" != "$head_sha" ]; then
                    return 0
                fi
                if [ "$has_branch" -eq 0 ] && [ -n "$bundle_sha" ] && [ "$head_sha" = "$bundle_sha" ]; then
                    return 0
                fi
                head_sha=""
                has_branch=0
                ;;
        esac
    done < <(git -C "$CURRENT_REPO_ROOT" worktree list --porcelain)

    if [ -n "$detached_sha" ] && [ "${head_sha#"$detached_sha"}" != "$head_sha" ]; then
        return 0
    fi
    if [ "$has_branch" -eq 0 ] && [ -n "$bundle_sha" ] && [ "$head_sha" = "$bundle_sha" ]; then
        return 0
    fi
    return 1
}

safe_branch_ref_exists() {
    local safe_branch="$1"
    local ref
    while IFS= read -r ref; do
        local branch
        case "$ref" in
            refs/heads/*)
                branch="${ref#refs/heads/}"
                ;;
            refs/remotes/origin/*)
                branch="${ref#refs/remotes/origin/}"
                ;;
            *)
                continue
                ;;
        esac
        if [ "$(sanitize_branch_name "$branch")" = "$safe_branch" ]; then
            return 0
        fi
    done < <(git -C "$CURRENT_REPO_ROOT" for-each-ref --format='%(refname)' refs/heads refs/remotes/origin 2>/dev/null)
    return 1
}

bundle_mtime_epoch() {
    local bundle="$1"
    stat -c %Y "$bundle" 2>/dev/null || stat -f %m "$bundle"
}

dev_bundle_age_days() {
    local bundle="$1"
    echo $(( ($(date +%s) - $(bundle_mtime_epoch "$bundle")) / 86400 ))
}

read_bundle_git_commit() {
    local bundle="$1"
    "$PLIST_BUDDY" -c "Print :GitCommit" "$bundle/Contents/Info.plist" 2>/dev/null || true
}

resolve_dev_bundle_branch() {
    local safe_branch="$1"
    local ref
    while IFS= read -r ref; do
        local branch
        case "$ref" in
            refs/heads/*)
                branch="${ref#refs/heads/}"
                ;;
            refs/remotes/origin/*)
                branch="${ref#refs/remotes/origin/}"
                ;;
            *)
                continue
                ;;
        esac
        if [ "$(sanitize_branch_name "$branch")" = "$safe_branch" ]; then
            printf '%s\n' "$branch"
            return 0
        fi
    done < <(git -C "$CURRENT_REPO_ROOT" for-each-ref --format='%(refname)' refs/heads refs/remotes/origin 2>/dev/null)

    printf '%s\n' "$safe_branch"
}

cleanup_stale_dev_bundles() {
    local apps_dir
    apps_dir="$(dev_bundle_apps_dir)"
    local stale_days="${BRAINBAR_DEV_STALE_DAYS:-14}"
    if ! [[ "$stale_days" =~ ^[0-9]+$ ]]; then
        echo "[build-app] WARNING: invalid BRAINBAR_DEV_STALE_DAYS='$stale_days', using 14" >&2
        stale_days=14
    fi
    local bundle
    local found=0

    for bundle in "$apps_dir"/BrainBar-DEV-*.app; do
        [ -d "$bundle" ] || continue
        found=1

        local name
        name="$(basename "$bundle")"
        local safe_branch
        safe_branch="${name#BrainBar-DEV-}"
        safe_branch="${safe_branch%.app}"
        local branch
        branch="$(resolve_dev_bundle_branch "$safe_branch")"
        local sha
        sha="$(read_bundle_git_commit "$bundle")"
        local is_stale=0
        local reason=""

        if safe_branch_is_checked_out_anywhere "$safe_branch" "$sha"; then
            reason="bundle branch token '$safe_branch' or SHA is checked out in a worktree"
        elif [ -n "$sha" ] && git -C "$CURRENT_REPO_ROOT" merge-base --is-ancestor "$sha" origin/main 2>/dev/null; then
            is_stale=1
            reason="bundle SHA $sha is in origin/main"
        elif ! safe_branch_ref_exists "$safe_branch"; then
            is_stale=1
            reason="branch '$branch' not found locally or upstream"
        else
            local age_days
            age_days="$(dev_bundle_age_days "$bundle")"
            if [ "$age_days" -gt "$stale_days" ]; then
                is_stale=1
                reason="bundle age $age_days days exceeds threshold $stale_days"
            else
                reason="bundle age $age_days days is within threshold $stale_days"
            fi
        fi

        if [ "$DRY_RUN" -eq 1 ]; then
            if [ "$is_stale" -eq 1 ]; then
                echo "[build-app] Dry run: would clean stale DEV bundle: $name ($reason)"
            else
                echo "[build-app] Keeping DEV bundle: $name ($reason)"
            fi
        elif [ "$is_stale" -eq 1 ]; then
            echo "[build-app] Cleaning stale DEV bundle: $name ($reason)"
            rm -rf "$bundle"
        fi
    done

    if [ "$DRY_RUN" -eq 1 ] && [ "$found" -eq 0 ]; then
        echo "[build-app] Dry run: no DEV bundles found under $apps_dir"
    fi
}

if [ "$CURRENT_REPO_ROOT" != "$CANONICAL_REPO_ROOT" ] && [ "$FORCE_WORKTREE_BUILD" -ne 1 ]; then
    echo "[build-app] ERROR: refusing non-canonical build from $CURRENT_REPO_ROOT" >&2
    echo "[build-app] Re-run with --force-worktree-build to install a DEV bundle under .build.noindex/build" >&2
    exit 1
fi

if [ "$CURRENT_REPO_ROOT" != "$CANONICAL_REPO_ROOT" ]; then
    DEV_BUNDLE_BUILD=1
    SAFE_BRANCH_NAME="$(sanitize_branch_name "$(resolve_branch_name)")"
    APP_DIR="$CURRENT_REPO_ROOT/.build.noindex/build/BrainBar-DEV-$SAFE_BRANCH_NAME.app"
else
    APP_DIR="${BRAINBAR_APP_DIR:-$CURRENT_REPO_ROOT/.build.noindex/build/BrainBar.app}"
fi
normalize_app_dir_path
# Resolve symlinks and dot segments even when the destination's parents do not exist yet.
APP_DIR="$(python3 -I -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$APP_DIR")"
refuse_brew_managed_app_dir
case "$APP_DIR/" in
    /Applications/*|"$CURRENT_REPO_ROOT/.build.noindex/"*) ;;
    *)
        echo "[build-app] ERROR: build outputs outside /Applications must live under $CURRENT_REPO_ROOT/.build.noindex/: $APP_DIR" >&2
        exit 1
        ;;
esac

DIRTY_STATUS="$(git -C "$CURRENT_REPO_ROOT" status --porcelain --untracked-files=all)"
if [ -n "$DIRTY_STATUS" ] && [ "$FORCE_DIRTY" -ne 1 ]; then
    echo "[build-app] ERROR: refusing dirty build from $CURRENT_REPO_ROOT" >&2
    echo "[build-app] Re-run with --force-dirty once these changes are explicitly reviewed:" >&2
    printf '%s\n' "$DIRTY_STATUS" >&2
    exit 1
fi

protect_notarized_resident_before_rebuild
stage_protected_resident_rebuild

if [ "$DEV_BUNDLE_BUILD" -eq 0 ] && [ "$DRY_RUN" -eq 1 ]; then
    cleanup_stale_dev_bundles
fi

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[build-app] Dry run OK"
    echo "[build-app] Repo: $CURRENT_REPO_ROOT"
    echo "[build-app] App path: $APP_DIR"
    if [ "$DEV_BUNDLE_BUILD" -eq 1 ]; then
        echo "[build-app] LaunchAgents: skipped for DEV worktree build"
    else
        echo "[build-app] UI LaunchAgent: canonical install to $UI_PLIST_DST"
        echo "[build-app] Daemon LaunchAgent: canonical install to $DAEMON_PLIST_DST"
    fi
    exit 0
fi

git_commit() {
    git -C "$PACKAGE_DIR" rev-parse HEAD
}

git_describe() {
    git -C "$PACKAGE_DIR" describe --always --dirty
}

build_time_utc() {
    date -u +"%Y-%m-%dT%H:%M:%SZ"
}

git_build_number() {
    git -C "$PACKAGE_DIR" rev-list --count HEAD
}

validate_release_version() {
    local version="$1"
    if [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
        return 0
    fi
    echo "[build-app] ERROR: release version must match X.Y.Z or interim X.Y.Z.N (got '$version')" >&2
    return 1
}

bundle_short_version() {
    local version="$1"
    if [[ "$version" =~ ^([0-9]+\.[0-9]+\.[0-9]+)\.[0-9]+$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
        return
    fi
    printf '%s\n' "$version"
}

release_version() {
    local version
    if [ -n "${BRAINBAR_RELEASE_VERSION:-}" ]; then
        version="$BRAINBAR_RELEASE_VERSION"
        validate_release_version "$version" || return 1
        printf '%s\n' "$version"
        return 0
    fi

    local exact_tag
    exact_tag="$(git -C "$PACKAGE_DIR" describe --tags --exact-match 2>/dev/null || true)"
    if [[ "$exact_tag" =~ ^v([0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?)$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
        return 0
    fi

    version="$("$PLIST_BUDDY" -c "Print :CFBundleShortVersionString" "$BUNDLE_DIR/Info.plist" 2>/dev/null || printf '0.0.0\n')"
    validate_release_version "$version" || return 1
    printf '%s\n' "$version"
}

plist_set_string() {
    local plist_path="$1"
    local key="$2"
    local value="$3"

    if "$PLIST_BUDDY" -c "Print :$key" "$plist_path" >/dev/null 2>&1; then
        "$PLIST_BUDDY" -c "Set :$key \"$value\"" "$plist_path"
    else
        "$PLIST_BUDDY" -c "Add :$key string \"$value\"" "$plist_path"
    fi
}

check_brainlayer_package_installed() {
    local repo_root="$1"
    local python_path="$repo_root/.venv/bin/python"

    local python_exec="python3"
    if [ -x "$python_path" ]; then
        python_exec="$python_path"
    fi

    if ! "$python_exec" -c "import brainlayer" 2>/dev/null; then
        echo "[build-app] ERROR: brainlayer package not installed" >&2
        echo "" >&2
        echo "This build requires the brainlayer package to be installed." >&2
        echo "BrainBar and launchd services no longer use PYTHONPATH for imports." >&2
        echo "" >&2
        echo "Install with:" >&2
        echo "  cd $repo_root" >&2
        if [ -x "$python_path" ]; then
            echo "  $python_path -m pip install -e ." >&2
        else
            echo "  python3 -m pip install -e ." >&2
        fi
        echo "" >&2
        echo "For temporary source-tree fallback:" >&2
        echo "  export BRAINLAYER_SOURCE_FALLBACK=1" >&2
        echo "" >&2
        return 1
    fi

    echo "[build-app] brainlayer package is installed"
    return 0
}

configure_launchagent_environment() {
    local plist_path="$1"
    local repo_root="$2"
    local python_path="$repo_root/.venv/bin/python"

    if ! check_brainlayer_package_installed "$repo_root"; then
        exit 1
    fi

    local python_exec="python3"
    if [ -x "$python_path" ]; then python_exec="$python_path"; fi
    "$python_exec" -I - "$SCRIPT_DIR/install-services.py" "$plist_path" "$APP_DIR" "$HOME" "$repo_root" <<'PY_RENDER'
import os, plistlib, runpy, sys
helper, target, app, home, repo = sys.argv[1:]
env = {"BRAINLAYER_REPO_ROOT": repo}
python = repo + "/.venv/bin/python"
if os.access(python, os.X_OK):
    env["BRAINBAR_PYTHON"] = python
with open(target, "rb") as stream:
    result = runpy.run_path(helper)["render"](plistlib.load(stream), app, home, env)
with open(target, "wb") as stream:
    plistlib.dump(result, stream)
PY_RENDER
}

stamp_info_plist() {
    local plist_path="$1"
    local commit_sha="$2"
    local describe_ref="$3"
    local build_utc="$4"
    local release_version="$5"
    local build_number="$6"

    plist_set_string "$plist_path" "CFBundleShortVersionString" "$(bundle_short_version "$release_version")"
    plist_set_string "$plist_path" "CFBundleVersion" "$build_number"
    plist_set_string "$plist_path" "BrainLayerReleaseVersion" "$release_version"
    plist_set_string "$plist_path" "GitCommit" "$commit_sha"
    plist_set_string "$plist_path" "GitDescribe" "$describe_ref"
    plist_set_string "$plist_path" "BuildTimeUTC" "$build_utc"
}

bootout_launchagent() {
    launchctl bootout "$LAUNCH_DOMAIN/$UI_PLIST_LABEL" 2>/dev/null || true
    launchctl bootout "$LAUNCH_DOMAIN/$DAEMON_PLIST_LABEL" 2>/dev/null || true
    if [ -f "$UI_PLIST_DST" ]; then
        launchctl bootout "$LAUNCH_DOMAIN" "$UI_PLIST_DST" 2>/dev/null || true
    fi
    if [ -f "$DAEMON_PLIST_DST" ]; then
        launchctl bootout "$LAUNCH_DOMAIN" "$DAEMON_PLIST_DST" 2>/dev/null || true
    fi
}

wait_for_brainbar_exit() {
    for _ in $(seq 1 100); do
        if ! pgrep -x BrainBar > /dev/null 2>&1; then
            return 0
        fi
        sleep 0.2
    done
    return 1
}

wait_for_brainbar_daemon_exit() {
    for _ in $(seq 1 100); do
        if ! pgrep -x BrainBarDaemon > /dev/null 2>&1; then
            return 0
        fi
        sleep 0.2
    done
    return 1
}

wait_for_socket() {
    local path="$1"
    local attempts="${BRAINBAR_SOCKET_WAIT_ATTEMPTS:-300}"
    for _ in $(seq 1 "$attempts"); do
        if [ -S "$path" ]; then
            return 0
        fi
        sleep 0.2
    done
    return 1
}

notarytool_auth_args() {
    if [ -n "$BRAINBAR_NOTARY_PROFILE" ]; then
        printf '%s\0%s\0' "--keychain-profile" "$BRAINBAR_NOTARY_PROFILE"
        return 0
    fi
    if [ -n "$BRAINBAR_NOTARY_APPLE_ID" ] && [ -n "$BRAINBAR_NOTARY_PASSWORD" ] && [ -n "$BRAINBAR_NOTARY_TEAM_ID" ]; then
        printf '%s\0%s\0%s\0%s\0%s\0%s\0' \
            "--apple-id" "$BRAINBAR_NOTARY_APPLE_ID" \
            "--password" "$BRAINBAR_NOTARY_PASSWORD" \
            "--team-id" "$BRAINBAR_NOTARY_TEAM_ID"
        return 0
    fi
    if [ -n "$BRAINBAR_NOTARY_KEY" ] && [ -n "$BRAINBAR_NOTARY_KEY_ID" ] && [ -n "$BRAINBAR_NOTARY_ISSUER" ]; then
        printf '%s\0%s\0%s\0%s\0%s\0%s\0' \
            "--key" "$BRAINBAR_NOTARY_KEY" \
            "--key-id" "$BRAINBAR_NOTARY_KEY_ID" \
            "--issuer" "$BRAINBAR_NOTARY_ISSUER"
        return 0
    fi
    return 1
}

verify_spctl_assessment() {
    local phase="$1"
    local required="${2:-0}"
    if spctl -a -vvv "$APP_DIR"; then
        return 0
    fi
    if [ "$required" -eq 1 ]; then
        echo "[build-app] ERROR: spctl assessment failed after $phase" >&2
        return 1
    fi
    echo "[build-app] WARNING: spctl assessment failed before notarization; continuing to notary readiness/submit" >&2
    return 0
}

notarize_and_staple() {
    if ! notary_credentials_available; then
        echo "[build-app] Notary credentials not configured; skipping notarytool submit."
        echo "[build-app] Ready to submit with one of:"
        echo "  BRAINBAR_NOTARY_PROFILE=<keychain-profile>"
        echo "  BRAINBAR_NOTARY_APPLE_ID=<apple-id> BRAINBAR_NOTARY_PASSWORD=<app-specific-password> BRAINBAR_NOTARY_TEAM_ID=<team-id>"
        echo "  BRAINBAR_NOTARY_KEY=<api-key.p8> BRAINBAR_NOTARY_KEY_ID=<key-id> BRAINBAR_NOTARY_ISSUER=<issuer-id>"
        return 0
    fi

    local auth_args=()
    while IFS= read -r -d '' arg; do
        auth_args+=("$arg")
    done < <(notarytool_auth_args)

    local notary_zip_base
    local notary_zip
    local tmp_parent
    tmp_parent="$CURRENT_REPO_ROOT/.build.noindex"
    mkdir -p "$tmp_parent"
    notary_zip_base="$(mktemp "${tmp_parent%/}/brainbar-notary.XXXXXX")"
    notary_zip="$notary_zip_base.zip"
    rm -f "$notary_zip_base"
    ditto -c -k --keepParent "$APP_DIR" "$notary_zip"

    echo "[build-app] Submitting for notarization..."
    if xcrun notarytool submit "$notary_zip" "${auth_args[@]}" --wait; then
        rm -f "$notary_zip"
    else
        local submit_status=$?
        rm -f "$notary_zip"
        return "$submit_status"
    fi
    echo "[build-app] Stapling notarization ticket..."
    xcrun stapler staple "$APP_DIR"
    verify_spctl_assessment "notarization" 1
}

if [ "$DEV_BUNDLE_BUILD" -eq 0 ]; then
    # Stop LaunchAgents first so KeepAlive cannot race the rebuild and unlink the
    # freshly rebound socket from an older instance that is still terminating.
    echo "[build-app] Stopping LaunchAgents..."
    bootout_launchagent

    # Kill any running BrainBar instances before installing.
    if pgrep -x BrainBar > /dev/null 2>&1; then
        echo "[build-app] Stopping running BrainBar instances..."
        killall BrainBar 2>/dev/null || true
        if ! wait_for_brainbar_exit; then
            echo "[build-app] ERROR: BrainBar did not exit cleanly"
            pgrep -fl BrainBar || true
            exit 1
        fi
    fi
    if pgrep -x BrainBarDaemon > /dev/null 2>&1; then
        echo "[build-app] Stopping running BrainBarDaemon instances..."
        killall BrainBarDaemon 2>/dev/null || true
        if ! wait_for_brainbar_daemon_exit; then
            echo "[build-app] ERROR: BrainBarDaemon did not exit cleanly"
            pgrep -fl BrainBarDaemon || true
            exit 1
        fi
    fi
    cleanup_stale_dev_bundles
    rm -f "$SOCKET_PATH"
else
    echo "[build-app] DEV worktree build: preserving canonical LaunchAgent and socket"
fi

echo "[build-app] Building BrainBar and BrainBarDaemon (release)..."
swift build -c release --package-path "$PACKAGE_DIR" --scratch-path "$CURRENT_REPO_ROOT/.build.noindex/swift" --product BrainBar
swift build -c release --package-path "$PACKAGE_DIR" --scratch-path "$CURRENT_REPO_ROOT/.build.noindex/swift" --product BrainBarDaemon

# Find the built binary
BIN_DIR="$(swift build -c release --package-path "$PACKAGE_DIR" --scratch-path "$CURRENT_REPO_ROOT/.build.noindex/swift" --show-bin-path)"
BINARY="$BIN_DIR/BrainBar"
DAEMON_BINARY="$BIN_DIR/BrainBarDaemon"
if [ ! -f "$BINARY" ]; then
    echo "[build-app] ERROR: Binary not found at $BINARY"
    exit 1
fi
if [ ! -f "$DAEMON_BINARY" ]; then
    echo "[build-app] ERROR: Daemon binary not found at $DAEMON_BINARY"
    exit 1
fi

# Clean stale bundle
if [ -d "$APP_DIR" ]; then
    echo "[build-app] Removing old bundle..."
    rm -rf "$APP_DIR"
fi

echo "[build-app] Creating .app bundle at $APP_DIR..."
mkdir -p "$APP_DIR/Contents/MacOS"
mkdir -p "$APP_DIR/Contents/Resources"
mkdir -p "$APP_DIR/Contents/Resources/LaunchAgents"
mkdir -p "$BRAINLAYER_LOG_DIR"

cp "$BUNDLE_DIR/Info.plist" "$APP_DIR/Contents/"
cp "$APP_ICON_SRC" "$APP_DIR/Contents/Resources/AppIcon.icns"
cp "$SCRIPT_DIR/install-services.py" "$APP_DIR/Contents/Resources/install-services.py"
cp "$BINARY" "$APP_DIR/Contents/MacOS/BrainBar"
cp "$DAEMON_BINARY" "$APP_DIR/Contents/MacOS/BrainBarDaemon"
cp "$UI_PLIST_SRC" "$APP_DIR/Contents/Resources/LaunchAgents/$UI_PLIST_FILENAME"
cp "$DAEMON_PLIST_SRC" "$APP_DIR/Contents/Resources/LaunchAgents/$DAEMON_PLIST_FILENAME"

COMMIT_SHA="$(git_commit)"
DESCRIBE_REF="$(git_describe)"
BUILD_UTC="$(build_time_utc)"
BUILD_NUMBER="$(git_build_number)"
if ! RELEASE_VERSION="$(release_version)"; then
    exit 1
fi
stamp_info_plist "$APP_DIR/Contents/Info.plist" "$COMMIT_SHA" "$DESCRIBE_REF" "$BUILD_UTC" "$RELEASE_VERSION" "$BUILD_NUMBER"
echo "[build-app] Stamped Info.plist:"
echo "  ReleaseVersion=$RELEASE_VERSION"
echo "  BundleShortVersion=$(bundle_short_version "$RELEASE_VERSION")"
echo "  BundleBuildVersion=$BUILD_NUMBER"
echo "  BrainLayerReleaseVersion=$RELEASE_VERSION"
echo "  GitCommit=$COMMIT_SHA"
echo "  GitDescribe=$DESCRIBE_REF"
echo "  BuildTimeUTC=$BUILD_UTC"

# Developer signing keeps TCC permissions stable across rebuilds.
echo "[build-app] Signing..."
codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP_DIR"

echo "[build-app] Verifying signature..."
codesign --verify --deep --strict --verbose=4 "$APP_DIR"
if ! codesign -dv --verbose=4 "$APP_DIR" 2>&1 | grep -F "Authority=$SIGN_IDENTITY" >/dev/null; then
    echo "[build-app] ERROR: Installed app is not signed with $SIGN_IDENTITY"
    codesign -dv --verbose=4 "$APP_DIR" 2>&1
    exit 1
fi
verify_spctl_assessment "Developer ID signing"
notarize_and_staple
promote_protected_resident_rebuild

# Register URL scheme with Launch Services (ensures brainbar:// works after rebuild)
"$LSREGISTER" -R "$APP_DIR"

install_launchagent() {
    local source_plist="$1"
    local target_plist="$2"
    local label="$3"

    echo "[build-app] Installing LaunchAgent to $target_plist..."
    TMP_PLIST="$(mktemp)"
    trap 'rm -f "$TMP_PLIST"' EXIT
    cp "$source_plist" "$TMP_PLIST"
    configure_launchagent_environment "$TMP_PLIST" "$CURRENT_REPO_ROOT"
    mv "$TMP_PLIST" "$target_plist"
    trap - EXIT
    launchctl bootstrap "$LAUNCH_DOMAIN" "$target_plist"
    launchctl kickstart -k "$LAUNCH_DOMAIN/$label"
}

# Install LaunchAgents (expands path to actual APP_DIR)
if [ "$DEV_BUNDLE_BUILD" -eq 0 ]; then
    if [ -f "$DAEMON_PLIST_SRC" ]; then
        install_launchagent "$DAEMON_PLIST_SRC" "$DAEMON_PLIST_DST" "$DAEMON_PLIST_LABEL"
    fi
    if [ -f "$UI_PLIST_SRC" ]; then
        install_launchagent "$UI_PLIST_SRC" "$UI_PLIST_DST" "$UI_PLIST_LABEL"
    fi
    echo "[build-app] LaunchAgents installed — daemon and UI restart independently"
fi

if [ "$DEV_BUNDLE_BUILD" -eq 0 ]; then
    if ! wait_for_socket "$SOCKET_PATH"; then
        echo "[build-app] ERROR: BrainBar did not recreate $SOCKET_PATH"
        pgrep -fl BrainBar || true
        exit 1
    fi

    python3 "$SCRIPT_DIR/Scripts/brainbar_stdio_adapter.py" --socket "$SOCKET_PATH" --check-only
fi

echo "[build-app] Done: $APP_DIR"
if [ "$DEV_BUNDLE_BUILD" -eq 0 ]; then
    echo "[build-app] Socket: $SOCKET_PATH"
else
    echo "[build-app] Socket: unchanged (canonical service preserved)"
fi
echo "[build-app] DB: ~/.local/share/brainlayer/brainlayer.db"
