from __future__ import annotations

import json
import math
import os
import plistlib
import re
import subprocess
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from brainlayer import backup_daily, jsonl_backup
from brainlayer.backup_daily import _backup_log_path
from brainlayer.backup_deferral_alarm import is_alarm_key as is_deferral_alarm_key
from brainlayer.backup_retention_invariant import inspect_jsonl_retention_invariant
from brainlayer.backup_schedule import verified_off_receipt
from brainlayer.health_check import (
    DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS,
    _jsonl_backup_attempt_time,
    inspect_jsonl_backup_health,
)
from brainlayer.job_alerts import active_alerts, alert_path
from brainlayer.paths import get_db_path

LABEL = "com.brainlayer.jsonl-backup"
THRESHOLD_HOURS = DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS // 3600


def _path(env: Mapping[str, str], name: str, *, db_path: Path) -> Path:
    value = env.get(name)
    if value:
        return Path(value).expanduser()
    defaults = {
        "BRAINLAYER_OBSERVABILITY_JSONL_BACKUP_LOG": Path(
            env.get("BRAINLAYER_JSONL_BACKUP_LOG_PATH") or str(jsonl_backup.DEFAULT_LOG_PATH)
        ).expanduser(),
        "BRAINLAYER_OBSERVABILITY_BACKUP_DAILY_LOG": _backup_log_path(None, db_path=db_path, env=env),
        "BRAINLAYER_OBSERVABILITY_DISABLED_DIR": Path.home() / "Library" / "LaunchAgents" / ".disabled-retention-P0",
    }
    if name in defaults:
        return defaults[name]
    return Path(f"/__brainlayer_missing_input__/{name}")


def _read_json_lines(path: Path, *, mixed: bool) -> tuple[list[dict[str, Any]], str, int]:
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return [], "missing", 0
    except OSError:
        return [], "malformed", 0
    if size == 0:
        return [], "empty", 0
    records: list[dict[str, Any]] = []
    skipped = 0
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return [], "malformed", 0
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if mixed:
                skipped += 1
                continue
            return [], "malformed", 0
        if not isinstance(item, dict):
            if mixed:
                skipped += 1
                continue
            return [], "malformed", 0
        records.append(item)
    if not records:
        return [], "malformed", skipped
    return records, "read", skipped


def _coverage(records: list[dict[str, Any]], now: datetime) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    for record in reversed(records):
        archive_id = record.get("archive_id")
        attempted_at = _jsonl_backup_attempt_time(record)
        if record.get("verified") is True and isinstance(archive_id, str) and archive_id and attempted_at:
            age = max(0.0, (now.astimezone(UTC) - attempted_at).total_seconds() / 3600)
            return (
                {
                    "at": attempted_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                    "age_hours": round(age, 3),
                    "archive_id": archive_id,
                    "verified": True,
                },
                record,
            )
    return None, None


@lru_cache(maxsize=1)
def _inspect_retention(source: str, daily: str, inspect: Callable[..., list[str]]) -> str:
    return "FAIL" if inspect(source, backup_daily_source=daily) else "PASS"


def _retention_status() -> str:
    source = Path(jsonl_backup.__file__).resolve()
    sibling = source.with_name("backup_daily.py")
    try:
        return _inspect_retention(
            source.read_text(encoding="utf-8"),
            sibling.read_text(encoding="utf-8"),
            inspect_jsonl_retention_invariant,
        )
    except OSError:
        return "unknown"


RETAINED_STALL_CAPACITY_CODE = "retained_stalled_backup_capacity"
_SAFE_SNAPSHOT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.db\.(?:zst(?:\.age)?|gz)")


def _retained_stall_diagnostic(record: Mapping[str, Any]) -> str:
    """A fixed sentence naming the retained stalls and the one safe action (#1385).

    Only names shaped like a snapshot file are echoed; anything else is counted, never quoted,
    so a hostile or garbled file name cannot reach BrainBar. Legacy receipts carry the names only
    inside ``error_type``; newer ones in ``retained_stalled_backups``. Kept short: BrainBar trims
    a detail at 200 characters."""
    names = record.get("retained_stalled_backups")
    if not isinstance(names, list):
        match = re.fullmatch(r"RetainedStalledBackupCapacityError\[(.*)\]", str(record.get("error_type") or ""))
        names = [name for name in match.group(1).split(",") if name] if match else []
    safe = [name for name in names if isinstance(name, str) and _SAFE_SNAPSHOT_NAME.fullmatch(name)]
    shown, hidden = safe[:2], len(names) - min(len(safe), 2)
    if not shown:
        listed = f"{hidden} stalled {'backup' if hidden == 1 else 'backups'} kept" if hidden else "stalled backups kept"
    else:
        listed = f"stalled {'backup' if len(names) == 1 else 'backups'} kept: " + ", ".join(shown)
        listed += f" and {hidden} more" if hidden else ""
    them = "it" if len(names) == 1 else "them"
    return f"Not enough disk space; {listed}. Move {them} to another disk, then run the backup again."


def _daily_snapshot(records: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None, bool]:
    real = [
        record
        for record in records
        if record.get("backup_log_provenance") == "real" and record.get("error_type") != "BackupAlreadyRunningError"
    ]
    if not real:
        return None, None, False
    all_errors = all(record.get("error") or record.get("error_type") for record in real)
    latest = real[-1]
    error_type = str(latest["error_type"]) if latest.get("error_type") else None
    error_reason = latest.get("error") or latest.get("verification_error")
    source = latest
    if latest.get("verification_error") and error_type is None:
        error_type = "backup_verification_failed"
    latest_by_snapshot = {record["snapshot"]: record for record in real if isinstance(record.get("snapshot"), str)}
    if error_type is None:
        for pending in reversed(list(latest_by_snapshot.values())):
            if pending.get("upload_state") in {"failed", "abandoned"} and not (
                pending.get("uploaded") and pending.get("verified")
            ):
                error_type = str(pending.get("error_type") or pending.get("error_code") or "backup_error")
                error_reason = pending.get("error") or pending.get("verification_error")
                source = pending
                break
    if (
        error_type
        in {"BrainBarDatabaseIdentityError", "BrainBarDatabaseIdentityUnavailableError", "raw_reclaim_unconfirmed"}
        and error_reason
    ):
        error_type = f"{error_type}: {error_reason}"
    if error_type and error_type.startswith("RetainedStalledBackupCapacityError["):
        error_type = f"{RETAINED_STALL_CAPACITY_CODE}: {_retained_stall_diagnostic(source)}"
    if "google-drive-mcp/tokens.json" in str(latest.get("error", "")):
        error_type = "drive_credentials_missing"
    elif all_errors and error_type is None:
        error_type = "backup_error"
    for record in reversed(real):
        attempted_at = backup_daily._snapshot_created_time(record)
        drive_file = record.get("drive_file")
        if isinstance(drive_file, dict):
            destination = drive_file.get("name")
        elif isinstance(drive_file, str):
            destination = drive_file
        else:
            destination = None
        successful = record.get("verified") is True and record.get("uploaded") is True
        if attempted_at and successful and isinstance(destination, str) and destination:
            return (
                {
                    "last_at": attempted_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                    "destination": destination,
                    "verified": record.get("verified") is True
                    and ("drive_md5_match" not in record or record.get("drive_md5_match") is True),
                },
                error_type,
                all_errors,
            )
    return None, error_type, all_errors


def _db_snapshot_freshness(snapshot: dict[str, Any] | None, now: datetime) -> tuple[str, str | None]:
    """Judge the newest verified offsite DB copy against THRESHOLD_HOURS; never fresh by default."""
    threshold = f"(threshold {THRESHOLD_HOURS} h)"
    if snapshot is None:
        return "stale", f"db_snapshot_missing: no verified offsite DB copy on record {threshold}"
    destination = snapshot["destination"]
    if snapshot.get("verified") is not True:
        return "stale", f"db_snapshot_unverified: newest offsite DB copy {destination} failed verification"
    created = datetime.fromisoformat(snapshot["last_at"].replace("Z", "+00:00"))
    age_hours = (now.astimezone(UTC) - created).total_seconds() / 3600
    if age_hours < 0:
        return "unknown", f"db_snapshot_clock_skew: newest verified DB copy {destination} is dated after generated_at"
    if age_hours > THRESHOLD_HOURS:
        return "stale", f"db_snapshot_stale: newest verified DB copy {destination} is {age_hours:.1f} h old {threshold}"
    return "fresh", None


def _read_calendar(path: Path) -> tuple[list[dict[str, Any]], str, int]:
    """Retain complete evidence; a damaged append is a barrier, never an invisible join."""
    try:
        lines = path.read_bytes().splitlines(keepends=True)
    except FileNotFoundError:
        return [], "missing", 0
    except OSError:
        return [], "malformed", 0
    records, skipped = [], 0
    for line in lines:
        try:
            row = json.loads(line)
            if not line.endswith(b"\n") or not isinstance(row, dict):
                raise ValueError("incomplete calendar record")
        except ValueError:
            records.append({"event": "journal-gap"})
            skipped += 1
        else:
            records.append(row)
    return records, "read" if len(records) > skipped else "malformed" if lines else "empty", skipped


def _terminal_upload_error(local: dict[str, Any], calendar: Sequence[dict[str, Any]]) -> str | None:
    """Only an admitted receipt's unique invocation can bind a terminal result."""
    invocation = local.get("backup_invocation_id")
    if not isinstance(invocation, str) or not re.fullmatch(r"[0-9a-f]{32}", invocation):
        return None  # Legacy timestamps prove no ownership, including lock-losing contenders.
    started, seen = None, False
    outcome = None
    for row in calendar:
        if row.get("event") in {"runner", "journal-gap"} and started is not None and outcome is None:
            return None
        if row.get("backup_invocation_id") != invocation:
            continue
        if row.get("step") != "backup-daily":
            return None
        ts = row.get("ts")
        if type(ts) not in (int, float) or not math.isfinite(ts):
            return None
        if row.get("event") == "spawn":
            if seen:
                return None
            started, seen = ts, True
        elif row.get("event") == "finished":
            status, code = row.get("status"), row.get("returncode")
            if (
                started is None
                or outcome is not None
                or ts < started
                or status not in {"stopped", "failed", "ok"}
                or type(code) is not int
            ):
                return None
            outcome = f"Backup daily {status}, exit {code}; upload incomplete (no verified completion receipt)"
    return outcome


def _local_snapshot(records: list[dict[str, Any]], *, calendar: Sequence[dict[str, Any]] = ()) -> dict[str, Any] | None:
    real = [
        r
        for r in records
        if r.get("backup_log_provenance") == "real" and r.get("error_type") != "BackupAlreadyRunningError"
    ]
    latest = {r["snapshot"]: r for r in real if isinstance(r.get("snapshot"), str)}
    # Cleanup receipts for older copies cannot replace the newest snapshot's display.
    local = max(
        (r for r in latest.values() if "local_verified" in r),
        key=lambda r: backup_daily._snapshot_created_time(r) or datetime.min.replace(tzinfo=UTC),
        default=None,
    )
    if local is None:
        return None
    terminal_error = (
        _terminal_upload_error(local, calendar)
        if local.get("upload_state") in {"pending", "in_progress"} and not local.get("uploaded")
        else None
    )
    created = backup_daily._snapshot_created_time(local)
    return {
        "last_at": created.astimezone(UTC).isoformat().replace("+00:00", "Z") if created else None,
        "destination": Path(local["snapshot"]).name,
        "local_verified": local.get("local_verified") is True,
        "uploaded": local.get("uploaded") is True,
        "upload_state": "failed" if terminal_error else local.get("upload_state", "pending"),
        "upload_error": terminal_error or local.get("error") or local.get("verification_error"),
        "local_integrity": local.get("local_integrity"),
        "local_integrity_pragma": local.get("local_integrity_pragma"),
        # Existing backup-daily checkpoints, never elapsed-time estimates.
        **({"bytes_confirmed": value} if type(value := local.get("bytes_confirmed")) is int and value >= 0 else {}),
        **({"bytes_total": value} if type(value := local.get("bytes")) is int and value > 0 else {}),
        **({"verification_pending": True} if local.get("verification_pending") is True else {}),
        **({"bytes_confirmed_at": value} if isinstance(value := local.get("bytes_confirmed_at"), str) else {}),
        **({"sleep_note": value} if isinstance(value := local.get("sleep_note"), str) and value else {}),
        **{
            key: value
            for key in (
                "snapshot_slept_seconds",
                "snapshot_wall_seconds",
                "upload_slept_seconds",
                "upload_wall_seconds",
                "run_slept_seconds",
                "run_wall_seconds",
            )
            if type(value := local.get(key)) in (int, float) and math.isfinite(value) and value >= 0
        },
    }


def _drive_token_is_usable(path: Path) -> bool:
    """Check the on-disk token shape without refreshing it or contacting Drive."""
    try:
        token = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(token, dict):
        return False
    return all(isinstance(token.get(key), str) and token[key] for key in ("access_token", "refresh_token"))


def _surviving_archives_30d(records: list[dict[str, Any]], now: datetime) -> int:
    cutoff = now.astimezone(UTC).timestamp() - 30 * 24 * 3600
    archive_ids: set[str] = set()
    for record in records:
        archive_id = record.get("archive_id")
        attempted_at = _jsonl_backup_attempt_time(record)
        if (
            record.get("verified") is True
            and isinstance(archive_id, str)
            and archive_id
            and attempted_at is not None
            and cutoff <= attempted_at.timestamp() <= now.astimezone(UTC).timestamp()
        ):
            archive_ids.add(archive_id)
    return len(archive_ids)


def _unmeasurable(reason: str, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    return {"state": "unmeasurable", "reason": reason, "inputs": inputs}


def _maintenance_schedule_error(path: Path) -> str | None:
    """A loaded parent is usable schedule evidence only with a readable Hour/Minute calendar."""
    try:
        with path.open("rb") as handle:
            definition = plistlib.load(handle)
    except Exception as exc:
        reason = f"cannot read plist ({type(exc).__name__})"
    else:
        interval = definition.get("StartCalendarInterval") if isinstance(definition, dict) else None
        if (
            isinstance(interval, dict)
            and type(interval.get("Hour")) is int
            and 0 <= interval["Hour"] <= 23
            and type(interval.get("Minute")) is int
            and 0 <= interval["Minute"] <= 59
        ):
            return None
        reason = "expected plist dictionary with StartCalendarInterval Hour (0-23) and Minute (0-59)"
    return f"maintenance_schedule_unavailable: {path}: {reason}"


def build_drive_retention_section(
    *, env: Mapping[str, str], record_input: Callable[..., dict], now: datetime, inputs: list[dict]
) -> dict:
    """Expose current config and cached listing evidence without contacting Drive."""
    from .backup_retention_observation import drive_retention_observation

    db_path = Path(env["BRAINLAYER_DB"]).expanduser() if env.get("BRAINLAYER_DB") else get_db_path()
    path = _path(env, "BRAINLAYER_OBSERVABILITY_BACKUP_DAILY_LOG", db_path=db_path)
    records, status, skipped = _read_json_lines(path, mixed=True)
    evidence = record_input(path, status=status, rows_or_bytes=None, skipped_lines=skipped, in_section_inputs=False)
    if evidence not in inputs:
        inputs.append(evidence)
    current_machine = env.get(backup_daily.BACKUP_MACHINE_ID_ENV)
    if not current_machine:
        current_machine = next(
            (
                row["machine_id"]
                for row in reversed(records)
                if row.get("backup_log_provenance") == "real" and isinstance(row.get("machine_id"), str)
            ),
            "unknown",
        )
    input_error = None
    if evidence.get("status") in {"malformed", "future"}:
        input_error = "Drive selection receipt input is " + evidence["status"]
    return drive_retention_observation(
        records,
        env=env,
        now=now,
        machine_id=current_machine,
        writes_enabled=backup_daily._drive_retention_enabled(),
        input_error=input_error,
    )


def build_backups_section(
    *,
    env: Mapping[str, str],
    record_input: Callable[..., dict],
    now: datetime,
) -> dict[str, Any]:
    """Return the backup measurement with an optional v2 local snapshot sibling."""
    db_path = Path(env["BRAINLAYER_DB"]).expanduser().resolve() if env.get("BRAINLAYER_DB") else get_db_path()
    jsonl_path = _path(env, "BRAINLAYER_OBSERVABILITY_JSONL_BACKUP_LOG", db_path=db_path)
    daily_path = _path(env, "BRAINLAYER_OBSERVABILITY_BACKUP_DAILY_LOG", db_path=db_path)
    disabled_path = _path(env, "BRAINLAYER_OBSERVABILITY_DISABLED_DIR", db_path=db_path)

    jsonl_records, jsonl_status, _ = _read_json_lines(jsonl_path, mixed=False)
    jsonl_input = record_input(jsonl_path, status=jsonl_status, rows_or_bytes=None)
    daily_records, daily_status, skipped = _read_json_lines(daily_path, mixed=True)
    daily_input = record_input(daily_path, status=daily_status, rows_or_bytes=None, skipped_lines=skipped)

    launchd_override = env.get("BRAINLAYER_OBSERVABILITY_LAUNCHD_OUTPUT")
    observed_label, extra_inputs = LABEL, []
    launchd_not_loaded = False
    schedule_off = False
    schedule_error: str | None = None
    command_failure: str | None = None
    if launchd_override:
        launchd_path = Path(launchd_override).expanduser()
        try:
            launchd_text = launchd_path.read_text(encoding="utf-8")
            launchd_status = "empty" if not launchd_text else "read"
        except FileNotFoundError:
            launchd_text, launchd_status = "", "missing"
        except (OSError, UnicodeDecodeError):
            launchd_text, launchd_status = "", "malformed"
        launchd_not_loaded = "Could not find service" in launchd_text
        launchd_input = record_input(launchd_path, status=launchd_status, rows_or_bytes=None)
    else:
        argv = ["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"]
        launchd_text = ""
        launchd_status = "missing"
        exit_code: int | None = None
        command_stdout = b""
        command_stderr = b""
        try:
            completed = subprocess.run(argv, capture_output=True, text=False, timeout=5, check=False, shell=False)
            agents = Path.home() / "Library/LaunchAgents"
            missing_service = "Could not find service" in str(completed.stdout) + str(completed.stderr)
            if (
                completed.returncode == 113
                and missing_service
                and not os.path.lexists(agents / f"{LABEL}.plist")
                and (agents / "com.brainlayer.maintenance.plist").exists()
            ):
                for definition in (agents / f"{LABEL}.plist", agents / "com.brainlayer.maintenance.plist"):
                    extra_inputs.append(
                        record_input(
                            definition, status="read" if definition.exists() else "missing", rows_or_bytes=None
                        )
                    )
                extra_inputs.append(
                    record_input(
                        None,
                        kind="command",
                        argv=argv,
                        exit_code=completed.returncode,
                        stdout=completed.stdout or b"",
                        stderr=completed.stderr or b"",
                        status="read",
                    )
                )
                observed_label = "com.brainlayer.maintenance"
                schedule_error = _maintenance_schedule_error(agents / f"{observed_label}.plist")
                argv = ["launchctl", "print", f"gui/{os.getuid()}/{observed_label}"]
                completed = subprocess.run(argv, capture_output=True, text=False, timeout=5, check=False, shell=False)
            exit_code = completed.returncode
            command_stdout = completed.stdout or b""
            command_stderr = completed.stderr or b""
            if isinstance(command_stdout, str):
                command_stdout = command_stdout.encode("utf-8")
            if isinstance(command_stderr, str):
                command_stderr = command_stderr.encode("utf-8")
            launchd_text = (command_stdout + command_stderr).decode("utf-8", errors="replace")
            if observed_label == "com.brainlayer.maintenance" and exit_code == 0 and observed_label in launchd_text:
                from xml.parsers.expat import ExpatError

                from .job_schedules import observed_session_setting

                try:
                    session = observed_session_setting(Path.home(), launchd_text)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, ExpatError):
                    schedule_error = schedule_error or "maintenance_schedule_unavailable: dispatch record differs"
                else:
                    if session is not None:
                        receipt, enabled = session
                        schedule_error, schedule_off = None, not enabled
                        extra_inputs.append(record_input(receipt, status="read", rows_or_bytes=None))
                    elif schedule_error and (receipt := verified_off_receipt(Path.home(), launchd_text)) is not None:
                        extra_inputs.append(record_input(receipt, status="read", rows_or_bytes=None))
                        schedule_off = True
                        schedule_error = None
            if exit_code == 113 and "Could not find service" in launchd_text:
                launchd_status, launchd_not_loaded = "read", True
            elif exit_code == 0 and observed_label in launchd_text:
                launchd_status = "read"
            else:
                launchd_status = "malformed"
                command_failure = f"launchd command failed for argv {argv}: exit_code={exit_code}; unrecognized output"
        except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.SubprocessError, OSError) as exc:
            command_failure = (
                f"launchd command failed for argv {argv}: exit_code={exit_code}; {type(exc).__name__}: {exc}"
            )
        launchd_input = record_input(
            None,
            kind="command",
            argv=argv,
            exit_code=exit_code,
            stdout=command_stdout,
            stderr=command_stderr,
            status=launchd_status,
        )

    try:
        disabled_count = len(list(disabled_path.iterdir()))
        disabled_present, disabled_status = True, "read"
    except FileNotFoundError:
        disabled_count, disabled_present, disabled_status = None, False, "missing"
    except OSError:
        disabled_count, disabled_present, disabled_status = None, False, "malformed"
    disabled_input = record_input(
        disabled_path,
        status=disabled_status,
        rows_or_bytes=disabled_count,
        in_section_inputs=False,
    )
    inputs = [jsonl_input, daily_input, launchd_input, *extra_inputs]

    if command_failure:
        return _unmeasurable(command_failure, inputs)

    for item in [*inputs, disabled_input]:
        if item.get("status") == "future":
            return _unmeasurable(f"input mtime is later than generated_at: {item['path']}", inputs)
    jsonl_status = str(jsonl_input.get("status"))
    daily_status = str(daily_input.get("status"))
    launchd_status = str(launchd_input.get("status"))
    if jsonl_status == "missing":
        return _unmeasurable(f"required input missing: {jsonl_input['path']}", inputs)
    if jsonl_status == "malformed":
        return _unmeasurable(f"malformed JSON line in {jsonl_input['path']}", inputs)
    if jsonl_status == "empty":
        return _unmeasurable(f"required input empty: {jsonl_input['path']}", inputs)
    if daily_status != "read":
        return _unmeasurable(f"backup daily log is {daily_status}: {daily_input['path']}", inputs)
    if not any(record.get("backup_log_provenance") == "real" for record in daily_records):
        return _unmeasurable("backup daily log has no real-provenance receipts", inputs)
    if launchd_status != "read":
        return _unmeasurable(f"launchd output is {launchd_status}: {launchd_input['path']}", inputs)
    if observed_label not in launchd_text and "Could not find service" not in launchd_text:
        return _unmeasurable("launchd output is unrecognized", inputs)
    if disabled_input.get("status") == "malformed":
        return _unmeasurable(f"disabled launchd directory is unreadable: {disabled_input['path']}", inputs)

    last_upload, _ = _coverage(jsonl_records, now)
    health, health_issue = inspect_jsonl_backup_health(
        jsonl_path,
        now=now,
        max_age_seconds=DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS,
    )
    snapshot, error_type, all_daily_errors = _daily_snapshot(daily_records)
    local_snapshot = _local_snapshot(daily_records)
    if local_snapshot is not None and local_snapshot["upload_state"] in {"pending", "in_progress"}:
        control = Path(
            env.get("BRAINLAYER_SUPERVISOR_SOCKET") or Path.home() / ".local/share/brainlayer/supervisor/control.sock"
        ).expanduser()
        calendar_path = control.parent / "calendar/runs.jsonl"
        calendar, calendar_status, skipped = _read_calendar(calendar_path)
        calendar_input = record_input(calendar_path, status=calendar_status, rows_or_bytes=None, skipped_lines=skipped)
        inputs.append(calendar_input)
        if calendar_input.get("status") == "future":
            return _unmeasurable(f"input mtime is later than generated_at: {calendar_input['path']}", inputs)
        if calendar_status == "read":
            local_snapshot = _local_snapshot(daily_records, calendar=calendar)
    if error_type == "drive_credentials_missing" and _drive_token_is_usable(backup_daily.DEFAULT_TOKEN_PATH):
        error_type = "drive_credentials_restored_backup_pending"
    if error_type is None and health_issue is not None and health.state in {"invalid", "stale", "failed"}:
        error_type = health_issue.code
    resolved_alert_path = alert_path(env=env, db_path=db_path)
    job_alerts = active_alerts(resolved_alert_path)
    if job_alerts:
        # The generic DB job alert must not replace this attempt's measured diagnostic.
        reclaim_failure = (error_type or "").startswith(
            ("raw_reclaim_unconfirmed:", f"{RETAINED_STALL_CAPACITY_CODE}:")
        )
        generic_db_alerts = all(
            key in {"backup-daily", "backup-snapshot"} and reason == "Database backup failed; check the backup log"
            for key, reason in job_alerts.items()
        )
        if not (reclaim_failure and generic_db_alerts):
            # A live deferral alarm outranks everything (it is about now); then keep the dated
            # missed-day explanation, then today's Drive-late warning, on the Backups card when a
            # transient job alert is also active.
            alarm = next((job_alerts[key] for key in sorted(job_alerts) if is_deferral_alarm_key(key)), None)
            error_type = "job_alert:" + (
                alarm
                or job_alerts.get("backup-missed-day")
                or job_alerts.get("backup-drive-late")
                or next(iter(job_alerts.values()))
            )
        alert_input = record_input(resolved_alert_path, status="read", rows_or_bytes=None)
        inputs.append(alert_input)
        if alert_input.get("status") == "future":
            return _unmeasurable(f"input mtime is later than generated_at: {alert_input['path']}", inputs)
    if all_daily_errors or health.state in {"stale", "failed"}:
        transcript_freshness = "stale"
    elif health.state in {"no_op", "verified_bundle"}:
        transcript_freshness = "fresh"
    else:
        transcript_freshness = "unknown"
    # `freshness` is the DB + transcript verdict the UI labels it as: either copy stale is stale.
    db_freshness, db_reason = _db_snapshot_freshness(snapshot, now)
    if "stale" in {transcript_freshness, db_freshness}:
        freshness = "stale"
    elif transcript_freshness == db_freshness == "fresh":
        freshness = "fresh"
    else:
        freshness = "unknown"
    # A measured section's `reason` must stay empty (schema v1/v2), so the DB copy's own
    # explanation rides in error_type — only when nothing more specific already claimed it.
    if error_type is None and db_reason is not None:
        error_type = db_reason
    bootstrapped = not launchd_not_loaded and observed_label in launchd_text
    if schedule_error is not None:
        bootstrapped = False
        # Schedule uncertainty must not discard dated receipts or mask an existing failure.
        if not error_type:
            error_type = schedule_error

    # Optional evidence, never synthesized from a missing upload or a zero archive count.
    evidence: dict[str, Any] = {}
    latest = jsonl_records[-1]
    attempted_at = _jsonl_backup_attempt_time(latest)
    if (
        health.state == "no_op"
        and attempted_at is not None
        and 0 <= (now.astimezone(UTC) - attempted_at).total_seconds() <= DEFAULT_JSONL_BACKUP_MAX_AGE_SECONDS
        and latest.get("status") == "no-op"
        and latest.get("verified") is True
        and latest.get("uploaded") is False
    ):
        evidence["transcript_attempt"] = {
            "at": attempted_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "status": "no-op",
            "verified": True,
            "uploaded": False,
        }

    return {
        "state": "measured",
        "reason": "",
        "inputs": inputs,
        **evidence,
        "last_verified_upload": last_upload,
        "freshness": freshness,
        "threshold_hours": THRESHOLD_HOURS,
        "retention_invariant": _retention_status(),
        "surviving_archives_30d": _surviving_archives_30d(jsonl_records, now),
        "launchd": {
            "label": LABEL,
            "bootstrapped": bootstrapped,
            **({"schedule_state": "off"} if schedule_off else {}),
            "disabled_dir_present": disabled_present,
        },
        "db_snapshot": snapshot,
        **({"local_snapshot": local_snapshot} if local_snapshot is not None else {}),
        "error_type": error_type,
    }
