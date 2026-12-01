#!/bin/bash
# Read-only release gate. Both macOS indexes must resolve only the resident app.
set -euo pipefail
export LC_ALL=C

identifier=com.brainlayer.brainbar
expected=/Applications/BrainBar.app
mdfind=${BRAINBAR_MDFIND:-/usr/bin/mdfind}
lsregister=${BRAINBAR_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister}

without_trash() {
    awk -F / 'NF && index($0, ENVIRON["HOME"] "/.Trash/") != 1 &&
        !($1 == "" && $2 == "Volumes" && $4 == ".Trashes")' | sort -u
}

status=0
check_paths() {
    local index=$1 paths=$2
    if [ "$paths" != "$expected" ]; then
        printf '%s: expected exactly one BrainBar at %s. Found:\n%s\n' \
            "$index" "$expected" "${paths:-<none>}" >&2
        status=1
    fi
}

# The bundle swap can finish before Spotlight indexes the resident path.
for attempt in 1 2 3 4 5; do
    if ! spotlight=$("$mdfind" "kMDItemCFBundleIdentifier == '$identifier'" | without_trash); then
        echo "Spotlight: mdfind failed" >&2
        status=1
        break
    fi
    if grep -Fxq "$expected" <<<"$spotlight" || [ "$attempt" -eq 5 ]; then
        check_paths Spotlight "$spotlight"
        break
    fi
    printf 'Spotlight: resident BrainBar is not indexed yet (attempt %s/5). Retrying in 1s.\n' "$attempt" >&2
    sleep 1
done

# A dump includes URL claims and Info.plist entries for the same identifier.
# Read paths and exact identifiers only from bundle records.
if registered=$("$lsregister" -dump | awk -v identifier="$identifier" '
    function finish_bundle() {
        if (matches) print (path == "" ? "<bundle path unavailable>" : path)
        path = ""
        matches = 0
    }
    /^-+$/ || /^bundle id:[[:space:]]/ {
        finish_bundle()
        bundle = /^bundle id:/
    }
    bundle && /^path:[[:space:]]/ {
        path = $0
        sub(/^path:[[:space:]]+/, "", path)
        sub(/[[:space:]]+\(0x[[:xdigit:]]+\)[[:space:]]*$/, "", path)
    }
    bundle && /^identifier:[[:space:]]/ && $2 == identifier { matches = 1 }
    END { finish_bundle() }
' | without_trash); then
    check_paths LaunchServices "$registered"
else
    echo "LaunchServices: lsregister -dump failed" >&2
    status=1
fi

[ "$status" -eq 0 ] || exit "$status"
printf 'PASS: exactly one BrainBar (Spotlight and LaunchServices), at %s\n' "$expected"
