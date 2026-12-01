#!/usr/bin/env bash
# Source BrainLayer's private env file before execing a launchd-managed command.
set -euo pipefail

ENV_FILE="${BRAINLAYER_ENV_FILE:-$HOME/.config/brainlayer/brainlayer.env}"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$HOME/.local/bin:${PATH:-}"

# XPC_SERVICE_NAME is the launchd label. The service gate name is shared by
# other jobs (for example throughput-watchdog uses watch) and is not a run key.
# Write before the gates so exit 78 still points at the failed launch.
label="${XPC_SERVICE_NAME:-}"
if [[ "$label" =~ ^com[.]brainlayer[.][a-z0-9-]+$ ]]; then
    record_dir="$HOME/.local/share/brainlayer/job-runs"
    record_tmp="$record_dir/$label.started.$$"
    if mkdir -p "$record_dir" && date +%s > "$record_tmp"; then
        if ! mv -f "$record_tmp" "$record_dir/$label.started"; then
            echo "WARN: unable to record launch time for $label" >&2
            rm -f "$record_tmp" || true
        fi
    else
        echo "WARN: unable to record launch time for $label" >&2
        rm -f "$record_tmp" || true
    fi
fi

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: BrainLayer env file not found at $ENV_FILE" >&2
    echo "Run 'brainlayer init' or create it from scripts/launchd/brainlayer.env.example." >&2
    exit 78
fi

env_owner_uid="$(stat -c '%u' "$ENV_FILE" 2>/dev/null || stat -f '%u' "$ENV_FILE" 2>/dev/null || true)"
current_uid="$(id -u)"
if [ -z "$env_owner_uid" ] || { [ "$env_owner_uid" != "$current_uid" ] && [ "$env_owner_uid" != "0" ]; }; then
    echo "ERROR: BrainLayer env file must be owned by the current user or root: $ENV_FILE" >&2
    exit 78
fi

if [ -n "$(find "$ENV_FILE" -prune -perm -0002 -print 2>/dev/null)" ]; then
    echo "ERROR: BrainLayer env file must not be world-writable: $ENV_FILE" >&2
    exit 78
fi

valid_env_key() {
    case "$1" in
        ""|[0-9]*|*[!A-Za-z0-9_]*)
            return 1
            ;;
        *)
            return 0
            ;;
    esac
}

strip_matching_quotes() {
    local value="$1"
    if [[ "$value" == \"*\" && "$value" == *\" ]]; then
        printf '%s' "${value:1:${#value}-2}"
    elif [[ "$value" == \'*\' && "$value" == *\' ]]; then
        printf '%s' "${value:1:${#value}-2}"
    else
        printf '%s' "$value"
    fi
}

load_simple_env_file() {
    local raw_line line key value
    while IFS= read -r raw_line || [ -n "$raw_line" ]; do
        line="${raw_line#"${raw_line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        case "$line" in
            ""|\#*)
                continue
                ;;
            export\ *)
                line="${line#export }"
                ;;
        esac
        case "$line" in
            *=*) ;;
            *) continue ;;
        esac
        key="${line%%=*}"
        value="${line#*=}"
        key="${key%"${key##*[![:space:]]}"}"
        value="${value#"${value%%[![:space:]]*}"}"
        if ! valid_env_key "$key"; then
            continue
        fi
        case "$value" in
            *'$('*|*'`'*)
                continue
                ;;
        esac
        export "$key=$(strip_matching_quotes "$value")"
    done < "$ENV_FILE"
}

env_file_declares_google_key() {
    grep -Eq '^[[:space:]]*(export[[:space:]]+)?GOOGLE(_GENERATIVE_AI)?_API_KEY[[:space:]]*=' "$ENV_FILE"
}

load_simple_env_file

is_false() {
    case "${1:-}" in
        0|false|False|FALSE|no|No|NO|off|Off|OFF|disabled|Disabled|DISABLED) return 0 ;;
        *) return 1 ;;
    esac
}

sleep_then_exit_disabled() {
    local reason="$1"
    local sleep_seconds="${BRAINLAYER_DISABLED_SLEEP_SECONDS:-3600}"
    echo "BrainLayer launchd service ${BRAINLAYER_LAUNCHD_SERVICE:-unknown} disabled by config: $reason" >&2
    # Calendar steps record this deferral and continue; resident jobs retain their sleep gate.
    if [ "${BRAINLAYER_CALENDAR_STEP:-0}" = "1" ]; then exit 75; fi
    if [ "$sleep_seconds" != "0" ]; then
        sleep "$sleep_seconds"
    fi
    exit 0
}

if ! is_false "${BRAINLAYER_ENRICH_ENABLED:-1}"; then
    export BRAINLAYER_AUTO_ENRICH="1"
elif [ -n "${BRAINLAYER_ENRICH_ENABLED:-}" ]; then
    export BRAINLAYER_AUTO_ENRICH="0"
fi

if [ "${BRAINLAYER_SKIP_DISABLE_GATES:-0}" != "1" ]; then
    if is_false "${BRAINLAYER_SYSTEM_ENABLED:-1}"; then
        sleep_then_exit_disabled "BRAINLAYER_SYSTEM_ENABLED"
    fi

    if [ -n "${BRAINLAYER_LAUNCHD_SERVICE:-}" ]; then
        service_key="$(printf '%s' "$BRAINLAYER_LAUNCHD_SERVICE" | tr '[:lower:]-' '[:upper:]_')"
        # BrainBar exposes this job as Hotlane while its launchd label keeps the binary suffix.
        if [ "$BRAINLAYER_LAUNCHD_SERVICE" = "hotlane-brainbar" ]; then
            service_key="HOTLANE"
        fi
        service_enabled_var="BRAINLAYER_LAUNCHD_${service_key}_ENABLED"
        service_enabled="${!service_enabled_var:-1}"
        if is_false "$service_enabled"; then
            sleep_then_exit_disabled "$service_enabled_var"
        fi
        if [ "$BRAINLAYER_LAUNCHD_SERVICE" = "enrichment" ] && is_false "${BRAINLAYER_ENRICH_ENABLED:-1}"; then
            sleep_then_exit_disabled "BRAINLAYER_ENRICH_ENABLED"
        fi
    fi
fi

if [ "${BRAINLAYER_REQUIRE_GOOGLE_API_KEY:-0}" = "1" ] \
    && [ -z "${GOOGLE_API_KEY:-${GOOGLE_GENERATIVE_AI_API_KEY:-}}" ] \
    && ! env_file_declares_google_key; then
    echo "ERROR: GOOGLE_API_KEY not set by $ENV_FILE" >&2
    exit 78
fi

# Gate the scheduled entry before Python loads from the keg. A running calendar
# keeps the shared descriptor through exec, so the updater can only defer.
if [ "${BRAINLAYER_LAUNCHD_SERVICE:-}" = maintenance ] && [ "${BRAINLAYER_CALENDAR_STEP:-0}" != 1 ] &&
    [ "${2:-}" = -m ] && [ "${3:-}" = brainlayer ] && [ "${4:-}" = maintenance-calendar ]; then
    exec /usr/bin/ruby -rfileutils -rjson -rtempfile -rtime -e '
      root = ENV["BRAINBAR_UPDATE_ROOT"]
      root = File.join(Dir.home, "Library/Application Support/BrainBar") if root.nil? || root.empty?
      FileUtils.mkdir_p(root, mode: 0700)
      def calendar_record(directory, event, fields = {})
        FileUtils.mkdir_p(directory, mode: 0700)
        File.open(File.join(directory, "runs.lock"), "a") do |lock|
          lock.flock(File::LOCK_EX)
          File.open(File.join(directory, "runs.jsonl"), "a+") do |journal|
            if journal.size > 0
              journal.seek(-1, IO::SEEK_END)
              journal.write("\n") unless journal.read(1) == "\n"
            end
            journal.puts(JSON.generate(fields.merge(ts: Time.now.to_f, event: event)))
            journal.fsync
          end
        end
      end

      # Match the existing job-alert map and sibling timestamp file. The keg
      # interpreter is unavailable on this path because the swap is still live.
      def report_backup_miss(reason)
        db = ENV["BRAINLAYER_DB"]
        db = File.join(Dir.home, ".local/share/brainlayer/brainlayer.db") if db.nil? || db.empty?
        path = ENV["BRAINLAYER_JOB_ALERT_PATH"]
        path = File.join(File.dirname(db), "job-alerts.json") if path.nil? || path.empty?
        path = File.expand_path(path)
        directory = File.dirname(path)
        stem = File.basename(path, File.extname(path))
        FileUtils.mkdir_p(directory, mode: 0700)
        File.open(File.join(directory, stem + ".lock"), "a", 0600) do |lock|
          lock.flock(File::LOCK_EX)
          files = { File.join(directory, stem + ".times.json") => Time.now.utc.iso8601(6), path => reason }
          files.each do |destination, value|
            rows = File.exist?(destination) ? JSON.parse(File.read(destination)) : {}
            rows["backup-daily"] = value
            Tempfile.create("calendar-alert", directory) do |temp|
              temp.write(JSON.generate(rows) + "\n")
              temp.fsync
              temp.close
              File.rename(temp.path, destination)
            end
          end
        end
      end

      idx = ARGV.index("--state-dir")
      directory = (idx && ARGV[idx + 1]) || File.join(Dir.home, ".local/share/brainlayer/supervisor/calendar")
      wait = Integer(ENV.fetch("BRAINBAR_CALENDAR_UPDATE_WAIT_SECONDS", "1800")).clamp(0, 1800)
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + wait
      recorded = false
      loop do
        File.open(File.join(root, "update-custody.lock"), "a") do |lease|
          if lease.flock(File::LOCK_SH | File::LOCK_NB)
            live = begin
              raw = File.read(File.join(root, "update.lock", "pid")).strip
              pid = raw.match?(/\A[0-9]{1,10}\z/) ? raw.to_i : 0
              pid.between?(2, 2147483647) && Process.kill(0, pid) > 0
            rescue Errno::ENOENT, Errno::ESRCH, ArgumentError
              false
            rescue Errno::EPERM
              true
            end
            unless live
              lease.close_on_exec = false
              exec(*ARGV)
            end
          end
        end
        unless recorded
          calendar_record(directory, "update-lock-wait", reason: "BrainBar updating")
          recorded = true
        end
        remaining = deadline - Process.clock_gettime(Process::CLOCK_MONOTONIC)
        if remaining <= 0
          reason = "Database backup deferred because the BrainBar update lock did not clear before the calendar deadline"
          calendar_record(directory, "calendar-admission-deferred", status: "deferred", reason: reason)
          warn reason
          report_backup_miss(reason)
          exit 75
        end
        sleep [2, remaining].min
      end
    ' -- "$@"
fi

exec "$@"
