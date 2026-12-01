#!/bin/bash
# Verify a release ZIP without leaving a second BrainBar in LaunchServices.
set -euo pipefail
umask 077

if [ "$#" -ne 2 ] && [ "$#" -ne 4 ]; then
    echo "Usage: $0 ZIP SCRATCH_PARENT [VERSION GIT_COMMIT]" >&2
    exit 64
fi
zip=$1
lsregister=${BRAINBAR_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister}
verify_dir=$(mktemp -d "$2/.brainbar-zip-verify.XXXXXX")
app="$verify_dir/BrainBar.app"

cleanup() {
    local rc=$?
    if [ -e "$app" ]; then
        "$lsregister" -u "$app" || echo "Could not unregister $app from LaunchServices (it may already be absent)" >&2
    fi
    ruby -rfileutils -e 'FileUtils.remove_entry_secure(ARGV.fetch(0))' "$verify_dir" || {
        echo "Could not remove release verification directory: $verify_dir" >&2
        [ "$rc" -ne 0 ] || rc=1
    }
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ditto -x -k "$zip" "$verify_dir"
codesign --verify --deep --strict --verbose=4 "$app"
xcrun stapler validate "$app"
spctl --assess --type execute --verbose=4 "$app"
if [ "$#" -eq 4 ]; then
    plist="$app/Contents/Info.plist"
    version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$plist")
    commit=$(/usr/libexec/PlistBuddy -c 'Print :GitCommit' "$plist")
    if [ "$version" != "$3" ] || [ "$commit" != "$4" ]; then
        printf 'BrainBar ZIP has version %s and commit %s. Expected %s and %s.\n' "$version" "$commit" "$3" "$4" >&2
        exit 1
    fi
fi
