#!/bin/bash
# Shipped installer shared by the app helper and release workers. Never invoke sudo.
# brainbar-update-handoff: 1
set -euo pipefail
umask 077
export PATH="${BRAINBAR_UPDATE_PATH:-/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin}"
export HOMEBREW_NO_INSTALL_CLEANUP=1 HOMEBREW_NO_AUTO_UPDATE=1
export SUDO_ASKPASS=/usr/bin/false NONINTERACTIVE=1
# flock is shared by the supervisor and installer for the entire attempt, including stale mkdir recovery.
# The file is permanent: unlinking it would let contenders lock different inodes.
if [ "${1:-}" != --custody-held ]; then
  custody_root=${BRAINBAR_UPDATE_ROOT:-"$HOME/Library/Application Support/BrainBar"}
  mkdir -p "$custody_root"
  exec /usr/bin/ruby -rtempfile -e '
    File.open(ARGV.shift, File::RDWR|File::CREAT, 0600) do |lock|
      unless lock.flock(File::LOCK_EX|File::LOCK_NB)
        # A shared lock proves no installer can write state while we publish deferral.
        # An exclusive holder is another updater: leave its receipt entirely alone.
        unless lock.flock(File::LOCK_SH|File::LOCK_NB)
          warn "Another update owns custody"; exit 75
        end
        version, operation = ARGV[1], ARGV[2]
        unless version && version.match?(/\A[0-9]+\.[0-9]+\.[0-9]+\z/) &&
               operation && operation.match?(/\A[A-Za-z0-9-]+\z/)
          exit 64
        end
        root = File.dirname(lock.path)
        # Serialize shared-lock contenders too; each receipt belongs to one operation.
        File.open(File.join(root, "update-wait.lock"), File::RDWR|File::CREAT, 0600) do |writer|
          writer.flock(File::LOCK_EX)
          path = File.join(root, "update-state")
          previous = File.exist?(path) ? File.readlines(path, chomp: true) : nil
          if previous && !%w[success failed cancelled].include?(previous[1]) &&
             !(previous[0] == operation && previous[1] == "waiting")
            warn "Another unsettled operation owns update-state"; exit 75
          end
          Tempfile.create("update-wait", root) do |state|
            state.write("#{operation}\nwaiting\nWill update when background jobs finish\n")
            state.close
            File.rename(state.path, path)
          end
        end
        exit 0
      end
      lock.close_on_exec = false
      system("/bin/bash", ARGV.shift, "--custody-held", *ARGV)
      exit($?.exitstatus || 1)
    end
  ' "$custody_root/update-custody.lock" "$0" "$@"
fi
shift
# After the formula upgrade, an older helper execs the new keg's copy with --handoff: same pid,
# same inherited custody flock, same lock directory and state file. It resumes at signatures.
HANDOFF=0
if [ "${1:-}" = --handoff ]; then HANDOFF=1; shift; fi
V=${1:?Usage: brainbar-update.sh VERSION OPERATION_ID}
OP=${2:?operation id required}
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ && "$OP" =~ ^[A-Za-z0-9-]+$ ]] || exit 64
ROOT=${BRAINBAR_UPDATE_ROOT:-"$HOME/Library/Application Support/BrainBar"}
APP=${BRAINBAR_UPDATE_APP:-/Applications/BrainBar.app}
PLIST=${BRAINBAR_UPDATE_PLIST:-/usr/libexec/PlistBuddy}
AGENTS=${BRAINBAR_UPDATE_AGENTS:-"$HOME/Library/LaunchAgents"}
LABELS="com.brainlayer.brainbar com.brainlayer.brainbar-daemon"
BACKUPS="$ROOT/Backups.noindex"
LSREGISTER=${BRAINBAR_LSREGISTER:-/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister}
mkdir -p "$BACKUPS"
LOCK="$ROOT/update.lock"
if [ "$HANDOFF" = 1 ]; then
  # Custody is proven only by our own pid in the lock, written by the helper this exec replaced.
  if [ "$(cat "$LOCK/pid" 2>/dev/null)" != "$$" ] || [ "$(cat "$LOCK/operation" 2>/dev/null)" != "$OP" ]; then
    echo 'Handoff without live custody; refusing.' >&2
    exit 75
  fi
# A dead controller's unsettled attempt is retained for recovery, never silently retried.
elif ! mkdir "$LOCK" 2>/dev/null; then
  REAPED=0
  if mkdir "$ROOT/update-reaper.lock" 2>/dev/null; then
   if [ -f "$LOCK/pid" ]; then
    owner=$(cat "$LOCK/pid")
    if [[ "$owner" =~ ^[0-9]+$ ]] && ! kill -0 "$owner" 2>/dev/null; then
      # Reap only our known lock files. Durable unsettled state below still blocks retries.
      rm -f "$LOCK/pid" "$LOCK/operation" "$LOCK/formula.json" "$LOCK/cask.json" "$LOCK/verified-keg" "$LOCK/verified-keg.new"
      if ! rmdir "$LOCK"; then
        rmdir "$ROOT/update-reaper.lock"
        echo 'Unknown lock contents; inspect update.lock before recovery.' >&2
        exit 75
      fi
      if mkdir "$LOCK" 2>/dev/null; then REAPED=1; fi
    fi
   fi
   rmdir "$ROOT/update-reaper.lock"
  fi
  if [ "$REAPED" = 0 ]; then
    echo 'Another update owns the lock; inspect update-state before recovery.' >&2
    exit 75
  fi
fi
printf '%s\n' "$$" > "$LOCK/pid"
printf '%s\n' "$OP" > "$LOCK/operation"
STEP=preflight
MUTATED=0
BACKUP=""
SAVED=""
FORMULA_SAVED="$ROOT/Backups.noindex/LaunchAgents-before-formula-$OP"
STOPPED=0
CONSOLIDATED=0
UNKNOWN=0
FAILURE=""
# Lines: operation, step, detail, version. `brainbar activate --verify` closes a finished recovery by version.
state() { printf '%s\n%s\n%s\n%s\n' "$OP" "$1" "${2:-}" "$V" > "$ROOT/update-state.new"; mv "$ROOT/update-state.new" "$ROOT/update-state"; }
cleanup() { rm -f "$LOCK/pid" "$LOCK/operation" "$LOCK/formula.json" "$LOCK/cask.json" "$LOCK/verified-keg" "$LOCK/verified-keg.new"; rmdir "$LOCK"; }
unregister_copy() {
  "$LSREGISTER" -u "$1" || {
    echo "Could not unregister $1 from LaunchServices (it may already be absent)" >&2
    return 1
  }
}
stage_copy() {
  local destination=$1 directory=${1%/*}
  mkdir "$directory" || return 1
  if ! mv "$APP" "$destination"; then
    rmdir "$directory"
    return 1
  fi
}
archive_copy() {
  local source=$1 archive=$2 temp
  [ ! -d "$archive" ] || return 1
  temp=$(mktemp "$BACKUPS/.zip-XXXXXX") || return 1
  # Include the bundle directory as an entry so ditto preserves its root xattrs.
  if ditto -c -k --rsrc --extattr --qtn --sequesterRsrc "${source%/*}" "$temp" &&
     [ -s "$temp" ] && mv -f "$temp" "$archive"; then
    return 0
  fi
  rm -f "$temp"
  return 1
}
prune_bundle_copy() {
  if ruby -rfileutils -e 'FileUtils.remove_entry_secure(ARGV[0]) if File.directory?(ARGV[0]) && !File.symlink?(ARGV[0])' "$1" &&
     [ ! -e "$1" ] && [ ! -L "$1" ]; then
    # Unregister only after the copy is gone so it cannot be registered again.
    unregister_copy "$2"
  else
    echo "Could not prune $1" >&2
    return 1
  fi
}
publish_copy_record() {
  local record=$1 kind=$2 keep=$3 previous="" name
  if [ -f "$record" ]; then previous=$(cat "$record") || return 1; fi
  if [ "$previous" != "$keep" ] && [ "${previous%/*}" = "$BACKUPS" ]; then
    name=${previous##*/}
    case "$name" in
      BrainBar."$kind"-*.app)
        # Also attempt stale registrations whose bundles have already gone.
        prune_bundle_copy "$previous" "$previous" || return 1
        ;;
      .BrainBar."$kind"-*.pending)
        prune_bundle_copy "$previous" "$previous/bundle" || return 1
        ;;
      BrainBar."$kind"-*.zip)
        rm -f "$previous" || { echo "Could not prune $previous" >&2; return 1; }
        ;;
    esac
  fi
  printf '%s\n' "$keep" > "$record.next" && mv -f "$record.next" "$record"
}
retain_copy() {
  local record=$1 kind=$2 keep=$3 candidate
  # Queue the latest copy before attempting cleanup, even if an earlier attempt failed.
  {
    if [ -f "$record.new" ]; then cat "$record.new" || return 1; fi
    printf '%s\n' "$keep"
  } > "$record.next" && mv -f "$record.next" "$record.new" || return 1
  while IFS= read -r candidate < "$record.new"; do
    # Publish first. A retry can safely replay the same candidate if interrupted here.
    publish_copy_record "$record" "$kind" "$candidate" || return 1
    sed '1d' "$record.new" > "$record.next" || return 1
    if [ ! -s "$record.next" ]; then
      rm -f "$record.next" "$record.new"
      return
    fi
    mv -f "$record.next" "$record.new" || return 1
  done
  return 1
}
# A BrainBar process is one whose executable (argv[0], as launchd starts it) is inside the bundle;
# a process that only names a bundle path in a later argument (tail, codesign, grep) is not.
app_pids() {
  # The prefix travels in the environment: macOS awk rewrites its argv, so an argument would match awk itself.
  ps -axo pid=,command= | BRAINBAR_EXE_PREFIX="$APP/Contents/MacOS/" awk '
    {p = ENVIRON["BRAINBAR_EXE_PREFIX"]; c = $0; sub(/^ *[0-9]+ +/, "", c)} index(c, p) == 1 {print $1}'
}
# Every scan's exit status counts: an unknown process state never permits a bundle move.
scan() { pids=$(app_pids) || { UNKNOWN=1; echo 'Could not list processes; BrainBar state is unknown' >&2; return 1; }; }
# Copies of the installed app that launchd does not own. List processes first: a job that restarts
# between the two reads is then missing from the list, never mistaken for a stray copy.
scan_reopened() {
  local job="" rc=0
  pids=$(ps -axo pid=,command= | BRAINBAR_EXE="$APP/Contents/MacOS/BrainBar" awk '
    {p = ENVIRON["BRAINBAR_EXE"]; c = $0; sub(/^ *[0-9]+ +/, "", c)} c == p || index(c, p " ") == 1 {print $1}') ||
    { UNKNOWN=1; echo 'Could not list processes; BrainBar state is unknown' >&2; return 1; }
  [ -n "$pids" ] || return 0
  job=$(launchctl print "gui/$(id -u)/com.brainlayer.brainbar" 2>/dev/null) || rc=$?
  if [ "$rc" != 0 ] && [ "$rc" != 113 ]; then
    UNKNOWN=1; echo "Could not inspect com.brainlayer.brainbar (launchctl $rc)" >&2; return 1
  fi
  job=$(awk '$1 == "pid" && $2 == "=" {print $3; exit}' <<< "$job")
  pids=$(JOB="$job" awk '$1 != ENVIRON["JOB"]' <<< "$pids")
}
# Stop BrainBar ourselves: Homebrew's AppleScript quit needs Automation access a launchd job never has.
stop_brainbar() {
  local label rc
  STOPPED=1
  for label in $LABELS; do
    rc=0
    launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1 || rc=$?
    if [ "$rc" = 0 ]; then
      launchctl bootout "gui/$(id -u)/$label" || { echo "Could not unload $label" >&2; return 1; }
    elif [ "$rc" != 113 ]; then
      UNKNOWN=1; echo "Could not inspect $label (launchctl $rc)" >&2; return 1
    fi
  done
  end_processes scan
}
# SIGTERM every process the given scan finds, then SIGKILL what outlives the stop timeout.
end_processes() {
  local find=$1 deadline pid
  "$find" || return 1
  [ -n "$pids" ] || return 0
  while IFS= read -r pid; do
    kill -TERM "$pid" 2>/dev/null || true
  done <<< "$pids"
  deadline=$((SECONDS + ${BRAINBAR_UPDATE_STOP_TIMEOUT:-30}))
  while [ "$SECONDS" -lt "$deadline" ]; do
    sleep 0.2
    "$find" || return 1
    [ -n "$pids" ] || return 0
  done
  while IFS= read -r pid; do
    kill -KILL "$pid" 2>/dev/null || true
  done <<< "$pids"
  sleep 1
  "$find" || return 1
  [ -n "$pids" ] || return 0
  echo 'BrainBar did not exit' >&2
  return 1
}
# Homebrew can reopen the app it closed, outside our LaunchAgent. Our own copy exits when another
# one runs, so end that copy first.
stop_reopened_app() {
  scan_reopened || return 1
  [ -n "$pids" ] || return 0
  echo "Stopping BrainBar reopened outside its LaunchAgent: ${pids//$'\n'/ }" >&2
  end_processes scan_reopened
}
activate_replacement() {
  stop_reopened_app || return 1
  if "$CLI" brainbar activate --verify --timeout 90; then return 0; fi
  # LaunchServices can start the reopened copy after the first look. Only then try once more.
  scan_reopened || return 1
  [ -n "$pids" ] || return 1
  stop_reopened_app || return 1
  "$CLI" brainbar activate --verify --timeout 90
}
# Capture descendants before launchd can reparent them. After stopping both
# launchers, wait out the same PID/start-time pairs and any separate groups.
quiesce_keg_launchers() {
  local children still_running deadline
  children=$(LC_ALL=C ps -axww -o pid=,ppid=,pgid=,lstart=,command= | BRAINBAR_EXE_PREFIX="$APP/Contents/MacOS/" awk '
    {
      parent[$1] = $2
      group[$1] = $3
      started[$1] = $4 " " $5 " " $6 " " $7 " " $8
      command = $0
      for (field = 1; field <= 8; field++) sub(/^[[:space:]]*[^[:space:]]+/, "", command)
      sub(/^[[:space:]]+/, "", command)
      if (index(command, ENVIRON["BRAINBAR_EXE_PREFIX"]) == 1) app[$1] = 1
    }
    END {
      for (pid in parent) {
        if (pid in app) continue
        for (ancestor = parent[pid]; ancestor > 1 && ancestor in parent; ancestor = parent[ancestor]) {
          if (ancestor in app) {
            print pid, started[pid], (group[pid] == group[ancestor] ? 0 : group[pid])
            break
          }
        }
      }
    }') || { UNKNOWN=1; return 1; }
  stop_brainbar || return 1
  [ -n "$children" ] || return 0
  deadline=$((SECONDS + ${BRAINBAR_UPDATE_STOP_TIMEOUT:-30}))
  while :; do
    still_running=$(LC_ALL=C ps -axww -o pid=,stat=,pgid=,lstart= | BRAINBAR_CHILDREN="$children" awk '
      BEGIN {
        count = split(ENVIRON["BRAINBAR_CHILDREN"], rows, "\n")
        for (i = 1; i <= count; i++) {
          split(rows[i], fields, " ")
          if (fields[7] > 1) groups[fields[7]] = 1
          sub(/ [0-9]+$/, "", rows[i])
          children[rows[i]] = 1
        }
      }
      $2 !~ /^Z/ && ($3 in groups || ($1 " " $4 " " $5 " " $6 " " $7 " " $8) in children) { print $1 }
    ') || { UNKNOWN=1; return 1; }
    [ -n "$still_running" ] || return 0
    if [ "$SECONDS" -ge "$deadline" ]; then
      FAILURE="BrainBar child is still running. Wait for it to finish, then retry."
      echo "$FAILURE" >&2
      return 1
    fi
    sleep 0.2
  done
}
# The resident supervisor owns these process groups. Its launch admission stays
# closed until this installer exits, so draining needs no durable pause/resume.
drain_supervisor() {
  local rc=0
  launchctl print "gui/$(id -u)/com.brainlayer.daemon" >/dev/null 2>&1 || rc=$?
  case "$rc" in
    113) return 0 ;;
    0) ;;
    *) return 1 ;;
  esac
  /usr/bin/ruby -rsocket -rjson -rtimeout -e '
    path, pid = ARGV
    directory = File.lstat(File.dirname(path))
    endpoint = File.lstat(path)
    abort "Supervisor socket is not private" unless
      directory.directory? && endpoint.socket? &&
      [directory, endpoint].all? { |info| info.uid == Process.uid && (info.mode & 077) == 0 }
    Timeout.timeout(120) do
      UNIXSocket.open(path) do |socket|
        abort "Supervisor peer uid differs" unless socket.getpeereid.first == Process.uid
        socket.puts(JSON.generate(action: "drain-for-update", owner: pid))
        reply = JSON.parse(socket.gets(65537))
        abort reply.fetch("error", "Unknown supervisor reply") unless reply["components"].is_a?(Hash)
      end
    end
  ' "${BRAINLAYER_SUPERVISOR_SOCKET:-$HOME/.local/share/brainlayer/supervisor/control.sock}" "$$"
}
keg_identity() {
  /usr/bin/ruby -e 'path=File.realpath(ARGV.fetch(0)); info=File.stat(path); puts [path,info.dev,info.ino].join("\n")' "$1"
}
verify_unchanged_keg() {
  local current
  [ "$STEP" = formula ] && [ -n "${OLD_KEG_ID:-}" ] || return 1
  current=$(keg_identity "$PREFIX/opt/brainlayer") && [ "$current" = "$OLD_KEG_ID" ] || return 1
  [ -f "$OLD_VERIFIER" ] && bash "$OLD_VERIFIER" "$OLD_KEG"
}
sample_homebrew_node() {
  local phase=$1 verifier=$2 keg=$3 output rc=0
  output=$(bash "$verifier" --homebrew-node "$keg") || rc=$?
  case "$rc:$output" in
    '0:Homebrew Node: absent') NODE_SAMPLE=absent ;;
    '0:Homebrew Node: '*) NODE_SAMPLE=healthy ;;
    1:*) NODE_SAMPLE=broken ;;
    *) NODE_SAMPLE=unmeasured ;;
  esac
  if [ -n "$output" ]; then printf '%s\n' "$output"; fi
  printf 'Homebrew Node %s the update: %s\n' "$phase" "$NODE_SAMPLE"
}
# A failed plist restore cannot be fixed by re-activation; say exactly how to put them back.
restore_or_recover() {
  restore_agents && return 0
  state recovery-required "Restore plists: cp -p '$SAVED/com.brainlayer.brainbar.plist' '$SAVED/com.brainlayer.brainbar-daemon.plist' '$AGENTS/' then run: $CLI brainbar activate --verify --timeout 90"
  exit 1
}
# Homebrew may remove both plists; put back the saved copy of any that postflight did not write.
restore_agents() {
  local label
  [ -n "$SAVED" ] || return 0
  for label in $LABELS; do
    [ -f "$AGENTS/$label.plist" ] || cp -p "$SAVED/$label.plist" "$AGENTS/$label.plist" || return 1
  done
}
# Same gates and flag as brainlayer-update-brainbar.sh: verify signature and notarization, then
# carry the user's approval (0x40) onto the new quarantine value. Provenance is kept, never stripped.
identity() { codesign -dv --verbose=4 "$1" 2>&1 | sed -n 's/^TeamIdentifier=//p; s/^Identifier=//p' | tr '\n' ';'; }
approve() {
  local assessment attributes old new before after flags
  codesign --verify --deep --strict "$APP" || return 1
  assessment=$(spctl -a -t exec -vv "$APP" 2>&1) || { echo "Gatekeeper refused: $assessment" >&2; return 1; }
  grep -Fxq "$APP: accepted" <<<"$assessment" && grep -Fxq 'source=Notarized Developer ID' <<<"$assessment" || return 1
  attributes=$(xattr "$APP") || return 1
  grep -Fxq com.apple.quarantine <<<"$attributes" || return 0
  old=$(xattr -p com.apple.quarantine "$BACKUP" 2>/dev/null) || old=""
  new=$(xattr -p com.apple.quarantine "$APP" 2>/dev/null) || new=""
  before=$(identity "$BACKUP") || before=""
  after=$(identity "$APP") || after=""
  if [[ ! "$old" =~ ^[[:xdigit:]]{1,8}\; || ! "$new" =~ ^[[:xdigit:]]{1,8}\; ]] || (( (16#${old%%;*} & 0x40) == 0 )) ||
     [[ ! "$before" =~ ^[A-Za-z0-9.-]+\;[A-Z0-9]+\;$ ]] || [ "$before" != "$after" ]; then
    echo 'Approval not carried; the first launch will ask the user.' >&2
    return 0
  fi
  flags=${new%%;*}
  printf -v flags '%0*x' "${#flags}" "$((16#$flags | 0x40))"
  find "$APP" ! -type l -print0 | xargs -0 xattr -w com.apple.quarantine "$flags;${new#*;}" ||
    echo 'Could not write the approval flag; the first launch will ask the user.' >&2
}
finish() {
  local rc=$? failed="" retained="" archive
  trap - EXIT
  if [ "$rc" -ne 0 ]; then
    if [ "$UNKNOWN" = 1 ]; then
      state recovery-required "BrainBar process state unknown; nothing more was moved. Check ps and launchctl, then run: $CLI brainbar activate --verify --timeout 90"
      exit 1
    fi
    if [ -n "$BACKUP" ] && [ -d "$BACKUP" ]; then
      # Same order as the update: stop whatever runs from the replacement before moving it.
      stop_brainbar || { state recovery-required "BrainBar did not stop or its state is unknown. Restore $BACKUP to $APP"; exit 1; }
      # Preserve the failed replacement rather than delete a bundle we did not create.
      if [ -e "$APP" ]; then
        failed="$BACKUPS/.BrainBar.failed-$OP.pending/bundle"
        if ! stage_copy "$failed"; then
          state recovery-required "Restore $BACKUP to $APP"
          exit 1
        fi
        unregister_copy "$failed" || true
      fi
      mv "$BACKUP" "$APP" || { state recovery-required "$BACKUP"; exit 1; }
      rmdir "${BACKUP%/*}" || echo "Could not prune ${BACKUP%/*}" >&2
      unregister_copy "$BACKUP" || true
      "$LSREGISTER" -f "$APP" || echo "Could not register $APP with LaunchServices" >&2
      restore_or_recover
      if ! "$CLI" brainbar activate --verify --timeout 90; then
        state recovery-required "Run: $CLI brainbar activate --verify --timeout 90"
        exit 1
      fi
      # Restoration and its real activation check take priority over retention cleanup.
      if [ -n "$failed" ]; then
        archive="$BACKUPS/BrainBar.failed-$OP.zip"
        if archive_copy "$failed" "$archive"; then
          retained="$archive"
          prune_bundle_copy "${failed%/*}" "$failed" || true
        else
          retained="${failed%/*}"
          echo "Could not archive $failed; retained the staged copy" >&2
        fi
        retain_copy "$ROOT/last-failed" failed "$retained" || echo "Could not finish retention for $retained" >&2
      fi
    elif [ "$STOPPED" = 1 ]; then
      if [ "$MUTATED" = 1 ] && [ "$CONSOLIDATED" = 0 ] && ! verify_unchanged_keg; then
        state recovery-required "Step $STEP failed after stopping BrainBar. Verify the installed keg and finish service consolidation before running: $CLI brainbar activate --verify --timeout 90"
        cleanup
        exit "$rc"
      fi
      if [ "$MUTATED" = 1 ] && [ "$CONSOLIDATED" = 0 ]; then
        FAILURE="Homebrew formula upgrade failed. BrainBar restarted from the verified installed keg. See update.log."
      fi
      # Stopped but never moved: bring the untouched app back.
      restore_or_recover
      if ! "$CLI" brainbar activate --verify --timeout 90; then
        state recovery-required "Run: $CLI brainbar activate --verify --timeout 90"
        exit 1
      fi
    fi
    if [ "$MUTATED" = 0 ]; then
      state failed "${FAILURE:-Update preflight failed. Check Homebrew and try again. See update.log.}"
    else
      state failed "${FAILURE:-Step $STEP failed. Run: $CLI brainbar activate --verify --timeout 90}"
    fi
  fi
  if [ -d "$FORMULA_SAVED" ]; then
    rm -f "$FORMULA_SAVED"/*.plist && rmdir "$FORMULA_SAVED" || echo "Could not prune $FORMULA_SAVED" >&2
  fi
  cleanup
  exit "$rc"
}
trap finish EXIT
trap 'if [ "$MUTATED" = 0 ] && [ "$STOPPED" = 0 ]; then state cancelled; exit 0; fi' TERM INT
if [ "$HANDOFF" = 0 ]; then
  if [ -f "$ROOT/update-state" ]; then
    previous=$(sed -n '2p' "$ROOT/update-state")
    case "$previous" in success|failed|cancelled|waiting) ;; *) echo 'Unsettled update requires recovery' >&2; cleanup; trap - EXIT; exit 75 ;; esac
  fi
  state preflight
fi
busy() {
  # App keeps this snapshot fresh until the first mutation. A release worker may omit it.
  if [ -n "${BRAINBAR_UPDATE_JOBS:-}" ]; then
    ruby -rjson -e 's=JSON.parse(File.read(ARGV[0])); exit 1 unless Time.now.to_f-s.fetch("at") < 10 && s.fetch("busy").empty?' "$BRAINBAR_UPDATE_JOBS" || return 0
  fi
  pgrep -fl 'maintenance-calendar|maintenance_calendar|backup_daily|backup-daily' | grep -vE 'pytest|\.worktrees/|/t3/worktrees/' | grep -q .
}
preflight() {
  if busy; then state waiting 'Will update when background jobs finish'; exit 0; fi
  if [ -e "$ROOT/cancel-$OP" ]; then rm -f "$ROOT/cancel-$OP"; state cancelled; exit 0; fi
}
# Homebrew reports some failures only through its exit code, so every step writes it to the log.
run_brew() {
  local rc=0
  brew "$@" </dev/null || rc=$?
  echo "brew $*: exit code $rc" >&2
  return "$rc"
}
# Homebrew release/tap metadata fetch; no model call.
fetch() { run_brew update; }
pin() {
  brew info --json=v2 --formula etanhey/layers/brainlayer > "$LOCK/formula.json"
  brew info --json=v2 --cask etanhey/layers/brainbar > "$LOCK/cask.json"
  ruby -rjson -e 'f=JSON.parse(File.read(ARGV[0])).fetch("formulae").fetch(0); c=JSON.parse(File.read(ARGV[1])).fetch("casks").fetch(0); abort "Tap versions changed; check again" unless f.fetch("versions").fetch("stable")==ARGV[2] && c.fetch("version")==ARGV[2]' "$LOCK/formula.json" "$LOCK/cask.json" "$V"
  rm -f "$LOCK/formula.json" "$LOCK/cask.json"
}
if [ "$HANDOFF" = 0 ]; then
  preflight
  fetch
  pin
fi
PREFIX=$(brew --prefix)
CLI="$PREFIX/bin/brainlayer"
CELLAR=$(brew --cellar brainlayer)
[[ "$CELLAR" = /* && -d "$CELLAR" ]]
CELLAR=$(cd "$CELLAR" && pwd -P)
K="$CELLAR/$V"
NODE_BEFORE=unmeasured
if [ "$HANDOFF" = 0 ]; then
  [ -w "$(dirname "$APP")" ] || { FAILURE="Homebrew needs permission. Run: brew upgrade --formula etanhey/layers/brainlayer; brew reinstall --cask etanhey/layers/brainbar"; echo "$FAILURE" >&2; exit 1; }
  pin
  preflight
  OLD_KEG_ID=$(keg_identity "$PREFIX/opt/brainlayer") || exit 1
  OLD_KEG=${OLD_KEG_ID%%$'\n'*}
  case "$OLD_KEG" in "$CELLAR/"*) ;; *) exit 1 ;; esac
  OLD_VERIFIER=$(find "$OLD_KEG" -path '*/brainlayer/launchd/release-verify-signatures.sh' -print -quit)
  if [ -n "$OLD_VERIFIER" ] && grep -qx '# brainlayer-homebrew-node-check: 1' "$OLD_VERIFIER"; then
    sample_homebrew_node before "$OLD_VERIFIER" "$OLD_KEG"
    NODE_BEFORE=$NODE_SAMPLE
    preflight
  else
    echo 'Homebrew Node before the update: unmeasured (current keg has no Node probe).'
  fi
  # Capture the old plists before stopping jobs or letting Homebrew mutate them.
  mkdir -p "$FORMULA_SAVED"
  for label in $LABELS; do
    [ ! -f "$AGENTS/$label.plist" ] || cp -p "$AGENTS/$label.plist" "$FORMULA_SAVED/$label.plist" || exit 1
  done
  SAVED="$FORMULA_SAVED"
  STEP=quiesce
  state "$STEP"
  if ! drain_supervisor; then
    FAILURE="Could not drain resident BrainLayer jobs. See update.log."
    exit 1
  fi
  quiesce_keg_launchers
  export BRAINBAR_UPDATE_QUIESCED=1
  STEP=formula
  state "$STEP"
  MUTATED=1
  run_brew upgrade --formula etanhey/layers/brainlayer
else
  STOPPED=${BRAINBAR_UPDATE_QUIESCED:-0}
  case "${BRAINBAR_UPDATE_NODE_BEFORE:-}" in
    absent|broken|healthy) NODE_BEFORE=$BRAINBAR_UPDATE_NODE_BEFORE ;;
  esac
  if [ -d "$FORMULA_SAVED" ]; then SAVED="$FORMULA_SAVED"; fi
  STEP=formula
  MUTATED=1
fi
INSTALL=$(find "$K" -path '*/brainlayer/launchd/install.sh' -print -quit)
[ -n "$INSTALL" ]
# The app copied its helper from the OLD keg; the rest of the update runs the new release's steps.
NEXT="$(dirname "$INSTALL")/brainbar-update.sh"
if [ "$HANDOFF" = 0 ] && [ -f "$NEXT" ] && ! cmp -s "$NEXT" "$0" && grep -qx '# brainbar-update-handoff: 1' "$NEXT"; then
  export BRAINBAR_UPDATE_NODE_BEFORE="$NODE_BEFORE"
  exec /bin/bash "$NEXT" --custody-held --handoff "$V" "$OP"
fi
STEP=signatures
state "$STEP"
bash "$(dirname "$INSTALL")/release-verify-signatures.sh" "$K"
# Consolidation verifies that the new supervisor has live continuous jobs.
# Only the exact keg that just passed signatures may start those jobs early.
verified=$(keg_identity "$K")
printf '%s\n%s\n%s\n' "$$" "$OP" "$verified" > "$LOCK/verified-keg.new"
mv "$LOCK/verified-keg.new" "$LOCK/verified-keg"
STEP=consolidate
state "$STEP"
bash "$INSTALL" consolidate
CONSOLIDATED=1
STEP=backup
state "$STEP"
OLD=$("$PLIST" -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")
[[ "$OLD" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
STAGED="$BACKUPS/.BrainBar.backup-$OLD-$OP.pending/bundle"
ARCHIVE="$BACKUPS/BrainBar.backup-$OLD-$OP.zip"
CASK_SAVED="$BACKUPS/LaunchAgents-$OP"
mkdir -p "$CASK_SAVED"
for label in $LABELS; do cp -p "$AGENTS/$label.plist" "$CASK_SAVED/$label.plist"; done
SAVED="$CASK_SAVED"
ROLLBACK_DETAIL="Rollback copy: $STAGED"
STEP=stop
state "$STEP" "$ROLLBACK_DETAIL"
stop_brainbar
# Never move a running bundle: the move happens only after every BrainBar process has exited.
stage_copy "$STAGED"
BACKUP="$STAGED"
echo "$ROLLBACK_DETAIL" >&2
unregister_copy "$BACKUP" || true
STEP=cask
state "$STEP" "$ROLLBACK_DETAIL"
run_brew reinstall --cask etanhey/layers/brainbar
[ -d "$APP" ]
restore_agents
STEP=approval
state "$STEP" "$ROLLBACK_DETAIL"
approve
# Activate after Homebrew has returned and both plists are in place.
STEP=activate
state "$STEP" "$ROLLBACK_DETAIL"
activate_replacement
STEP=health
state "$STEP" "$ROLLBACK_DETAIL"
[ "$("$PLIST" -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")" = "$V" ]
# Activation and version checks passed. Retention failures must leave the new app running.
BACKUP=""
STOPPED=0
# Both Homebrew steps are finished and the new app is healthy. A Node regression
# can withhold release success without triggering the BrainBar rollback.
sample_homebrew_node after "$(dirname "$INSTALL")/release-verify-signatures.sh" "$K"
NODE_DETAIL="Homebrew Node before the update: $NODE_BEFORE. After the update: $NODE_SAMPLE."
case "$NODE_BEFORE:$NODE_SAMPLE" in
  healthy:broken)
    FAILURE="BrainBar is running. Homebrew Node stopped working during the update. Restore a compatible Homebrew Node. See update.log." ;;
  healthy:unmeasured)
    FAILURE="BrainBar is running. The release check could not verify the previously working Homebrew Node. Repeat the installed Node probe before accepting the release. See update.log." ;;
  healthy:absent|broken:absent)
    FAILURE="BrainBar is running. Homebrew Node disappeared during the update. Restore the previous Homebrew Node installation. See update.log." ;;
  broken:broken)
    NODE_DETAIL="Homebrew Node already failed before the update and still fails. See update.log." ;;
  broken:healthy)
    NODE_DETAIL="Homebrew Node already failed before the update and now works." ;;
  unmeasured:*)
    NODE_DETAIL="The Homebrew Node baseline was unmeasured. After the update: $NODE_SAMPLE. See update.log." ;;
esac
RETAINED="$ARCHIVE"
if ! archive_copy "$STAGED" "$ARCHIVE"; then
  RETAINED="${STAGED%/*}"
  echo "Could not archive $STAGED; retained the staged copy" >&2
fi
if [ -z "$FAILURE" ]; then state success "$NODE_DETAIL"; fi
retain_copy "$ROOT/last-backup" backup "$RETAINED" || echo "Could not finish retention for $RETAINED" >&2
if [ "$RETAINED" = "$ARCHIVE" ]; then
  prune_bundle_copy "${STAGED%/*}" "$STAGED" || true
fi
rm -f "$SAVED"/*.plist && rmdir "$SAVED" || echo "Could not prune $SAVED" >&2
[ -z "$FAILURE" ]
