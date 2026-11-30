#!/bin/bash
# Read-only release gate. Both macOS indexes must resolve only the resident app.
set -euo pipefail
export LC_ALL=C

identifier=com.brainlayer.brainbar
expected=/Applications/BrainBar.app
mdfind=${BRAINBAR_MDFIND:-/usr/bin/mdfind}
lsregister=${BRAINBAR_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister}

status=0
check_paths() {
    local index=$1 paths=$2
    if [ "$paths" != "$expected" ]; then
        printf '%s: expected exactly one BrainBar at %s. Found:\n%s\n' \
            "$index" "$expected" "${paths:-<none>}" >&2
        status=1
    fi
}

if spotlight=$("$mdfind" "kMDItemCFBundleIdentifier == '$identifier'" |
    awk 'NF && index($0, ENVIRON["HOME"] "/.Trash/") != 1' | sort -u); then
    check_paths Spotlight "$spotlight"
else
    echo "Spotlight: mdfind failed" >&2
    status=1
fi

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
' | sort -u); then
    check_paths LaunchServices "$registered"
else
    echo "LaunchServices: lsregister -dump failed" >&2
    status=1
fi

[ "$status" -eq 0 ] || exit "$status"
printf 'PASS: exactly one BrainBar (Spotlight and LaunchServices), at %s\n' "$expected"
