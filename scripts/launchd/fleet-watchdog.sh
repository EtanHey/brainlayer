#!/bin/sh
# BrainLayer fleet watchdog -- re-bootstraps active com.brainlayer.* LaunchAgents
# that were booted out (for example, after maintenance missed resume).
# Watch and drain keep capture moving; retired enrichment labels stay down.
# Idempotent; safe to run every 5 minutes.
# Authored by camprClaude (M1 worker) 2026-06-25; adopted into the repo 2026-09-03 (w11b).
#
# LABEL NAMESPACE: this job runs as com.etanhey.brainlayer-fleet-watchdog, NOT
# com.brainlayer.*, on purpose. The loop below globs
# "$HOME"/Library/LaunchAgents/com.brainlayer.*.plist, so a com.brainlayer.* label would
# (a) appear in its own revival glob and (b) fall under BrainLayer's own maintenance
# pause -- the watchdog would pause itself.
#
# WARNING -- `launchctl bootout` DOES NOT HOLD while this watchdog is loaded.
# It runs on StartInterval 300, so a booted-out com.brainlayer.* label is silently
# re-bootstrapped within five minutes. On 2026-09-02 that produced a real false green on
# the M1: 1.5.11 installed, the machine still serving the 1.5.10 keg, every pid green.
# Only a label that `launchctl print-disabled gui/$UID` reports as "=> disabled"
# (or "=> true") is left alone. To quiesce for an upgrade use ONE of:
#   scripts/launchd/install.sh fleet-watchdog-quiesce  # disable + bootout THIS watchdog
#   launchctl disable "gui/$(id -u)/com.brainlayer.<label>"  # holds per label, vs every reviver
# Re-arm with `scripts/launchd/install.sh fleet-watchdog-resume` (or `launchctl enable`).
#
# TWO deliberate-stop signals are honoured, because the fleet has two:
#   1. `launchctl disable` -- the operator signal, read via `launchctl print-disabled`.
#   2. the pause sentinel at ~/.local/share/brainlayer/pause.sentinel -- the AUTOMATED
#      signal. `brainlayer.maintenance` pauses services with a BARE bootout and no
#      `launchctl disable` (maintenance.py:_bootout_service), so mid-maintenance a label is
#      absent-and-not-disabled: exactly the state this loop reverses. Reviving watch or
#      drain mid-bulk-op breaks the maintenance writer-quiescence boundary and can grow the
#      WAL. So a label named by an unexpired sentinel is left down, the way
#      maintenance.py:_resume_services does it.
# Both checks fail CLOSED: an unreadable `print-disabled`, or a sentinel that exists but does
# not parse, means nothing is revived this tick. With no readable stop-signal an operator or
# maintenance pause is indistinguishable from a crash, and reviving a deliberately stopped
# service is the worse error. System Ruby parses the JSON and checks each job's deadline.
# BrainBar's two labels additionally share update-custody.lock with the in-app updater;
# exclusive update custody defers their revival until the next watchdog pass.

UID_="$(id -u)"
LOG_DIR="$HOME/Library/Logs/brainlayer"
LOG="$LOG_DIR/fleet-watchdog.log"
# Labels reported as operator-disabled on the previous run, one per line. Used only to
# keep a standing disable from appending an identical skip line every 300 seconds.
SKIP_STATE="$LOG_DIR/fleet-watchdog-skipped"
# Same hardcoded location src/brainlayer/pause.py resolves; it is HOME-relative, not
# BRAINLAYER_DATA_DIR-relative, and this script must look exactly where the writers write.
PAUSE_SENTINEL="$HOME/.local/share/brainlayer/pause.sentinel"
# Bound the label scan; a watchdog must not be able to spin on a malformed sentinel.
PAUSE_LABEL_LIMIT=256
NL='
'

mkdir -p "$LOG_DIR" 2>/dev/null

log() {
    printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >> "$LOG"
}

# Use the same parser for the initial skip list and the locked activation check.
pause_guard() {
    /usr/bin/ruby -rjson -rdate -rfileutils - "$PAUSE_SENTINEL" "$PAUSE_LABEL_LIMIT" "$@" <<'RUBY'
def deadline(value)
  return nil if value.nil?
  # As in pause.py, a missing zone means UTC. Reject partial timestamps.
  raise ArgumentError unless value.is_a?(String) &&
                             value.match?(/\A\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?\z/)
  DateTime.iso8601(value)
end

def held_labels(path, limit)
  begin
    info = File.lstat(path)
  rescue Errno::ENOENT
    return []
  end
  raise ArgumentError unless info.file?
  pause = JSON.parse(File.read(path))
  raise ArgumentError unless pause.is_a?(Hash)
  labels = pause.key?("labels") ? pause["labels"] : []
  raise ArgumentError unless labels.is_a?(Array) && labels.size <= limit.to_i &&
                labels.all? { |s| s.is_a?(String) && !s.strip.empty? && !s.match?(/[\r\n\0]/) }

  if pause.key?("label_expires_at")
    # Match pause.py:_ends. An indefinite hold has no overall deadline.
    raw = pause["label_expires_at"]
    raise ArgumentError unless raw.is_a?(Hash) && !labels.empty? && raw.keys.sort == labels.uniq.sort
    ends = raw.transform_values { |stamp| deadline(stamp) }
    latest = ends.values.include?(nil) ? nil : ends.values.max
    raise ArgumentError unless latest == deadline(pause["expires_at"])
  else
    # Legacy files use one clock. A missing or unreadable end keeps holding.
    begin
      overall = deadline(pause["expires_at"])
    rescue ArgumentError
      overall = nil
    end
    ends = Hash.new(overall)
  end
  now = DateTime.now
  labels.select { |label| ends[label].nil? || now <= ends[label] }
end

def activate(uid, label, plist)
  system("launchctl", "enable", "gui/#{uid}/#{label}", err: File::NULL)
  exit(system("launchctl", "bootstrap", "gui/#{uid}", plist, err: File::NULL) ? 0 : 1)
end

def revive_brainbar(uid, label, plist)
  root = ENV["BRAINBAR_UPDATE_ROOT"]
  root = File.join(Dir.home, "Library/Application Support/BrainBar") if root.nil? || root.empty?
  begin
    FileUtils.mkdir_p(root, mode: 0700)
    File.open(File.join(root, "update-custody.lock"), "a") do |custody|
      exit 75 unless custody.flock(File::LOCK_SH | File::LOCK_NB)
      activate(uid, label, plist)
    end
  rescue SystemCallError => error
    warn "BrainBar revival custody unavailable: #{error.class}"
    exit 1
  end
end

path, limit, uid, label, plist = ARGV
unless label
  puts held_labels(path, limit)
  exit 0
end

# pause.py replaces the sentinel, so lock its stable sibling through both children.
begin
  FileUtils.mkdir_p(File.dirname(path), mode: 0700)
  File.open(path + ".lock", "a") do |lock|
    exit 76 unless lock.flock(File::LOCK_EX | File::LOCK_NB)
    exit 77 if held_labels(path, limit).include?(label)
    if %w[com.brainlayer.brainbar com.brainlayer.brainbar-daemon].include?(label)
      revive_brainbar(uid, label, plist)
    else
      activate(uid, label, plist)
    end
  end
rescue SystemCallError, ArgumentError, JSON::ParserError
  exit 76
end
RUBY
}

# Fail closed: with no readable disable state we cannot tell an operator disable from a
# crash, and reviving a deliberately disabled label is the worse error.
if ! disabled_listing="$(launchctl print-disabled "gui/$UID_" 2>/dev/null)"; then
    log "ERROR could not read launchd disabled state; refusing to revive anything"
    exit 1
fi

# Read one generation of the sentinel. A concurrent CLI edit replaces the file,
# and a second open could pair one pause's labels with another pause's deadlines.
paused_labels=""
if [ -e "$PAUSE_SENTINEL" ] || [ -L "$PAUSE_SENTINEL" ]; then
    if ! paused_labels="$(pause_guard 2>/dev/null)"; then
        log "ERROR pause sentinel $PAUSE_SENTINEL is unreadable or inconsistent; refusing to revive anything"
        exit 1
    fi
    # Exact label matches only, including labels containing dots.
    paused_labels="$NL$paused_labels$NL"
fi

prev_skipped=""
if [ -f "$SKIP_STATE" ]; then
    prev_skipped="$NL$(cat "$SKIP_STATE" 2>/dev/null)$NL"
fi
new_skipped=""
custody_deferred=0

for plist in "$HOME"/Library/LaunchAgents/com.brainlayer.*.plist; do
    [ -f "$plist" ] || continue
    label="$(basename "$plist" .plist)"
    # If launchd has no record of the label in this GUI domain, it was booted out.
    launchctl print "gui/$UID_/$label" >/dev/null 2>&1 && continue

    skip_reason=""
    case "$disabled_listing" in
        *"\"$label\" => disabled"*|*"\"$label\" => true"*)
            skip_reason="disabled by operator"
            ;;
        *)
            case "$paused_labels" in
                *"$NL$label$NL"*)
                    skip_reason="pause sentinel is active"
                    ;;
            esac
            ;;
    esac
    if [ -n "$skip_reason" ]; then
        new_skipped="$new_skipped$skip_reason: $label$NL"
        case "$prev_skipped" in
            *"$NL$skip_reason: $label$NL"*) ;;
            *) log "skipped $label ($skip_reason)" ;;
        esac
        continue
    fi

    pause_guard "$UID_" "$label" "$plist"
    case "$?" in
        0) log "re-bootstrapped $label" ;;
        75)
            if [ "$custody_deferred" -eq 0 ]; then
                log "skipped BrainBar jobs (update custody held)"
                custody_deferred=1
            fi
            ;;
        76) log "skipped $label (pause lock busy or sentinel unreadable)" ;;
        77) log "skipped $label (pause sentinel is active)" ;;
        *)
            case "$label" in
                com.brainlayer.brainbar|com.brainlayer.brainbar-daemon)
                    log "FAILED to re-bootstrap $label (custody or activation failed)" ;;
                *) log "FAILED to re-bootstrap $label" ;;
            esac
            ;;
    esac
done

printf '%s' "$new_skipped" > "$SKIP_STATE" 2>/dev/null || true
