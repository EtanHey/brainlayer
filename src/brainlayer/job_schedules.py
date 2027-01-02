"""Committed local schedules and their occurrence identities for the consolidated calendar."""

import datetime as dt
import json
import os
import uuid
from pathlib import Path

from .backup_budget import SNAPSHOT_RECEIPT_RESERVE_SECONDS, expected_phase_seconds
from .backup_schedule import PLIST, ScheduleError, parse_time, read_setting, shipped_setting
from .launcher_policy_reconcile import dispatch_launcher
from .maintenance_control import DEFAULT_WINDOW, HOLD_WINDOW_RESERVE_S, hold_budget

SCHEDULES = "job_schedules_v2"
DATABASE = "backup-daily"
JOBS = {
    DATABASE: "Back up the database",
    "jsonl-backup": "Back up sessions",
    "maintenance-nightly": "Nightly check-up",
    "maintenance-weekly": "Weekly clean",
    "decay": "Fade old memories",
    "repair-fts": "Repair word search",
    "wal-checkpoint": "Tidy up storage",
    "index": "Index sessions",
    "p0-counter": "Count P0 items",
}
HELD_STEPS = frozenset({"maintenance-nightly", "maintenance-weekly", "repair-fts"})
WEEKLY = {"maintenance-weekly", "decay", "repair-fts"}
RESIDENT = {"watch": "Read", "hotlane": "Keep search ready", "drain": "Save queue"}
INTERNAL = {"index", "p0-counter"}
# Retries after a cut, per occurrence. The upload recovery uses it for attempts without progress.
RECOVERY_ATTEMPTS = 2
SNAPSHOT_RETRY_MINUTES = (15, 60)
# Not run again after a cut: a batch committed before its progress was saved would be counted twice.
NO_RETRY = {"index"}
INDEPENDENT_REASON = "Jobs have independent schedules. Use the updated Jobs page to change them."


def inherited_setting(name, setting, now):
    """Map a shared launcher trigger to the work that could actually acquire a writer hold."""
    if name not in HELD_STEPS:
        return setting
    values = setting | {"legacy_quiet_window": True}
    if values["enabled"]:
        start = max(parse_time(values["time"]), dt.time(DEFAULT_WINDOW[0]))
        values["time"] = start.strftime("%H:%M")
        values["enabled"] = hold_budget(dt.datetime.combine(now.date(), start, now.tzinfo)) > 0
    return values


def initial_rows(journal, now, *, legacy_calendar=None):
    setting = read_setting(journal)
    defaults = setting or shipped_setting()
    rows = {
        name: dict(
            **inherited_setting(name, defaults, now),
            weekday=7 if name in WEEKLY else None,
            source="setting" if setting else "default",
            revision=uuid.uuid4().hex,
            effective_at=now.isoformat(),
        )
        for name in JOBS
    }
    if legacy_calendar is not None:
        from .consolidation_plan import read_owned

        try:
            marker = json.loads(read_owned(legacy_calendar / "state.json")).get("last_weekly")
        except FileNotFoundError:
            marker = None
        sunday = now.date() - dt.timedelta(days=(now.weekday() + 1) % 7)
        if marker is not None and dt.date.fromisoformat(marker) >= sunday:
            sunday = dt.date.fromisoformat(marker) + dt.timedelta(weeks=1)
        effective = dt.datetime.combine(sunday, dt.time(), now.tzinfo)
        for name in WEEKLY:
            rows[name]["effective_at"] = effective.isoformat()
    return rows


def dispatch_installed(journal):
    import plistlib

    return dispatch_launcher(plistlib.loads(bytes.fromhex(journal["published_files"][PLIST])))


def records(journal):
    if journal.get("phase") != "migrated" or not dispatch_installed(journal):
        raise ScheduleError("The independent scheduler is unavailable.")
    rows = journal.get(SCHEDULES)
    if not isinstance(rows, dict) or rows.keys() != JOBS.keys():
        raise ScheduleError("The installed job schedules could not be verified.")
    for name, row in rows.items():
        parse_time(row["time"])
        day = row["weekday"]
        if (
            type(row["enabled"]) is not bool
            or (name in HELD_STEPS and type(row["legacy_quiet_window"]) is not bool)
            or (name in WEEKLY and (type(day) is not int or not 1 <= day <= 7))
            or (name not in WEEKLY and day is not None)
            or row["source"] not in {"setting", "default"}
            or not isinstance(row["revision"], str)
            or not row["revision"]
            or dt.datetime.fromisoformat(row["effective_at"]).tzinfo is None
        ):
            raise ScheduleError("The installed job schedule is invalid.")
    expected = read_setting(journal) or shipped_setting()
    if any(rows[DATABASE][k] != v for k, v in expected.items()):
        raise ScheduleError("The database reservation differs from the dispatch record.")
    return rows


def occurrence(row, now, *, future):
    """Most recent eligible occurrence, or the next one, once per local date (earlier DST fold)."""
    if not row["enabled"]:
        return None
    now = now if now.tzinfo else now.astimezone()
    effective = dt.datetime.fromisoformat(row["effective_at"]).timestamp()
    for offset in range(15):
        day = now.date() + dt.timedelta(days=offset if future else -offset)
        if row["weekday"] and row["weekday"] != day.isoweekday():
            continue
        wall = dt.datetime.combine(day, parse_time(row["time"]))
        due = wall.replace(tzinfo=now.tzinfo)
        stamp = due.timestamp()
        if dt.datetime.fromtimestamp(stamp, now.tzinfo).replace(tzinfo=None) != wall:
            continue
        if stamp < effective:
            if future:
                continue
            break
        if (stamp > now.timestamp()) == future:
            return due
    return None


def ledger(directory):
    from .consolidation_plan import read_owned

    try:
        entries = json.loads(read_owned(directory / "job-occurrences.json"))
    except FileNotFoundError:
        return {}
    if not isinstance(entries, dict):
        raise ScheduleError("The job occurrence record could not be read.")
    for name, event in entries.items():
        if name not in JOBS or event["state"] not in {"running", "ok", "deferred", "failed", "stopped"}:
            raise ScheduleError("The job occurrence record is invalid.")
        if dt.datetime.fromisoformat(event["due_at"]).tzinfo is None:
            raise ScheduleError("A job occurrence lacks its local offset.")
    return entries


def legacy_hold_eligible(row, now):
    # A missed weekly run could catch up at a later daily shared trigger inside the quiet window.
    return now.time() >= parse_time(row["time"]) and hold_budget(now) > 0


def hold_retry_at(row, now):
    """Give the drain three queue-grace periods. Leave room for a late dispatcher tick."""
    retry = (now.astimezone(dt.UTC) + dt.timedelta(minutes=9)).astimezone(now.tzinfo)
    if row["legacy_quiet_window"]:
        hour, minutes = DEFAULT_WINDOW
        start = now.replace(hour=hour, minute=0, second=0, microsecond=0)
        last = start + dt.timedelta(minutes=minutes - 2, seconds=-HOLD_WINDOW_RESERVE_S)
        # Shorten one interval for a final chance. Never fall back to retrying every tick.
        if now + dt.timedelta(minutes=2) <= last < retry:
            return last
    return retry


def owner_gone(entry):
    """True only if the runner that claimed this entry cannot still be alive. Unknown is False."""
    from .supervisor_guard import start_time

    pid, birth = entry.get("pid"), entry.get("birth")
    if type(pid) is not int or pid <= 0:
        return False
    try:
        actual = start_time(pid)
    except (OSError, RuntimeError):
        return False
    if actual is not None:
        return bool(birth) and actual != birth
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        # No such process, or one of another user: after a restart a root daemon can hold the
        # pid, and its birth is unreadable to us. The runner had our uid, so it is gone too.
        return True
    except (OSError, OverflowError):
        return False
    return False


def interrupted(entry):
    """The last attempt was cut off (restart, kill, stop signal) before it could finish."""
    return bool(entry) and (entry["state"] == "stopped" or (entry["state"] == "running" and owner_gone(entry)))


def _interruptions(entry):
    count = entry.get("interruptions", 0)
    return count if type(count) is int and count >= 0 else RECOVERY_ATTEMPTS  # Damage never adds attempts.


def _snapshot_attempts(entry, key="snapshot_attempts"):
    if key not in entry:
        return 0
    count = entry[key]
    return count if type(count) is int and count > 0 else len(SNAPSHOT_RETRY_MINUTES) + 1


def _retryable(name, last, date, *, upload_only=False):
    if last.get("upload_pending") or last.get("snapshot_pending") or last["due_at"] != date.isoformat():
        return False
    if name == DATABASE and not upload_only and _snapshot_attempts(last) > len(SNAPSHOT_RETRY_MINUTES):
        return False
    if last["state"] == "deferred":
        return True
    return name not in NO_RETRY and _interruptions(last) < RECOVERY_ATTEMPTS and interrupted(last)


def due_jobs(rows, entries, now):
    due = {}
    for name, row in rows.items():
        date = occurrence(row, now, future=False)
        # Database custody and its dated proof never borrow a different day's occurrence.
        if date is None or (name == DATABASE and date.date() != now.date()):
            continue
        if row.get("legacy_quiet_window") and not legacy_hold_eligible(row, now):
            continue
        last = entries.get(name)
        if last and dt.date.fromisoformat(last["due_at"][:10]) >= date.date() and not _retryable(name, last, date):
            continue
        due[name] = date
    return due


def interrupted_upload_due(rows, entries, now):
    """Only a verified upload can proceed once the snapshot budget is spent."""
    last = entries.get(DATABASE)
    if (
        not last
        or _snapshot_attempts(last) <= len(SNAPSHOT_RETRY_MINUTES)
        or last["state"] not in {"running", "stopped"}
    ):
        return None
    due = occurrence(rows[DATABASE], now, future=False)
    if due and due.date() == now.date() and _retryable(DATABASE, last, due, upload_only=True):
        return due
    return None


SNAPSHOT_TOO_LATE = "Too little time before midnight. Waiting for the next scheduled backup."


def snapshot_stop(due, shutdown_timeout):
    # Subtract elapsed time in UTC even when this local day changes offset.
    midnight = dt.datetime.combine(due.date() + dt.timedelta(days=1), dt.time(), due.tzinfo)
    return midnight.astimezone(dt.UTC) - dt.timedelta(seconds=shutdown_timeout + 1)


def last_snapshot_start(due, shutdown_timeout):
    return snapshot_stop(due, shutdown_timeout) - dt.timedelta(
        seconds=expected_phase_seconds("snapshot") + SNAPSHOT_RECEIPT_RESERVE_SECONDS
    )


# A launchd wake can fall anywhere in the minute. Leave another 15s for admission.
SNAPSHOT_DISPATCH_RESERVE = dt.timedelta(seconds=60 + 15)


def _snapshot_retry_at(due, failed, attempts):
    from .supervisor_jobs import CALENDAR_SHUTDOWN_TIMEOUT

    if not 1 <= attempts <= len(SNAPSHOT_RETRY_MINUTES):
        return None
    last = last_snapshot_start(due, CALENDAR_SHUTDOWN_TIMEOUT)
    start = failed.astimezone(dt.UTC)
    if start >= last:
        return None
    backoff = start + dt.timedelta(minutes=SNAPSHOT_RETRY_MINUTES[attempts - 1])
    return max(start, min(backoff, last - SNAPSHOT_DISPATCH_RESERVE)).astimezone(due.tzinfo)


def snapshot_room_retry(due, refused_at, previous):
    count = _snapshot_attempts(previous, "snapshot_room_refusals") + 1
    return count, _snapshot_retry_at(due, refused_at, min(count, len(SNAPSHOT_RETRY_MINUTES)))


def dated_room_wait(occurrence, now, shutdown_timeout):
    if "snapshot_room_refusals" not in occurrence:
        return False
    if now.astimezone(dt.UTC) >= last_snapshot_start(now, shutdown_timeout):
        return True
    try:
        remaining = dt.datetime.fromisoformat(occurrence["retry_at"]).timestamp() - now.timestamp()
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return False
    return 0 < remaining <= 60 * max(SNAPSHOT_RETRY_MINUTES)


def mark(
    directory,
    entries,
    name,
    due,
    status,
    reason=None,
    *,
    upload_pending=False,
    snapshot_pending=False,
    retry_at=None,
    claim_snapshot=False,
    snapshot_deferred=False,
    snapshot_room_at=None,
    snapshot_failed_at=None,
):
    from .drive_credentials import _atomic_write
    from .migration_journal import sync_directory
    from .supervisor_guard import start_time

    # Count a cut when its entry is replaced, by whatever comes next, so a deferral cannot reset it.
    last, interruptions, attempts = entries.get(name), 0, 0
    refusals = 0
    if last and last["due_at"] == due.isoformat():
        interruptions = _interruptions(last) + interrupted(last)
        attempts = _snapshot_attempts(last)
        if name == DATABASE:
            refusals = _snapshot_attempts(last, "snapshot_room_refusals")
    # Reserve before spawn so a restart cannot give back a start. Only a child
    # admission deferral returns its reservation. A pre-spawn guard never took one.
    if claim_snapshot:
        attempts += 1
    elif snapshot_deferred:
        attempts -= 1
        if snapshot_room_at is not None:
            refusals, retry_at = snapshot_room_retry(due, snapshot_room_at, last)
            if retry_at is None:
                status, reason = "failed", SNAPSHOT_TOO_LATE
    elif snapshot_failed_at is not None:
        retry_at = _snapshot_retry_at(due, snapshot_failed_at, attempts)
        if retry_at is None:
            status = "failed"
            if 1 <= attempts <= len(SNAPSHOT_RETRY_MINUTES):
                reason = SNAPSHOT_TOO_LATE
    entries[name] = {"due_at": due.isoformat(), "state": status, "reason": reason}
    if attempts:
        entries[name]["snapshot_attempts"] = attempts
    if refusals:
        entries[name]["snapshot_room_refusals"] = refusals
    if interruptions:
        entries[name]["interruptions"] = interruptions
    if retry_at is not None:
        entries[name]["retry_at"] = retry_at.isoformat()
    if name == DATABASE:
        from .backup_priority import database_identity

        entries[name]["database"] = database_identity()
    if snapshot_pending:
        entries[name]["snapshot_pending"] = True
    if upload_pending:
        entries[name]["upload_pending"] = True
    if status == "running":
        entries[name].update(pid=os.getpid(), birth=start_time(os.getpid()))
    _atomic_write(directory / "job-occurrences.json", entries)
    sync_directory(directory)


def dispatch_inputs(home, directory, now):
    from .backup_schedule import _definition, read_journal
    from .consolidation_plan import read_owned

    if directory.resolve() != directory_for(home).resolve():
        raise ScheduleError("The calendar directory differs from the installed dispatch record.")
    _, _, journal = read_journal(home)
    rows = records(journal)
    path, raw, _ = _definition(home, journal)
    if read_owned(path) != raw:
        raise ScheduleError("The installed maintenance launcher differs from its dispatch record.")
    entries = ledger(directory)
    return rows, entries, dispatch_due(rows, entries, now)


def dispatch_due(rows, entries, now):
    # Keep the Jobs view of delayed work intact. Only dispatch waits, and only for
    # this occurrence. Older ledgers without retry_at remain immediately eligible.
    due = due_jobs(rows, entries, now)
    for name in (HELD_STEPS | {DATABASE}).intersection(due):
        last = entries.get(name, {})
        if last.get("due_at") == due[name].isoformat() and last.get("retry_at"):
            try:
                retry = dt.datetime.fromisoformat(last["retry_at"]).timestamp()
            except (TypeError, ValueError, OverflowError, OSError):
                continue  # An unreadable optional delay must not block the other jobs.
            if name == DATABASE:
                from .supervisor_jobs import CALENDAR_SHUTDOWN_TIMEOUT

                if retry - now.timestamp() > 60 * max(SNAPSHOT_RETRY_MINUTES):
                    continue
                # Also admit a retry saved by an older runner at the rounded-down minute.
                last = last_snapshot_start(due[name], CALENDAR_SHUTDOWN_TIMEOUT)
                retry = min(retry, (last - SNAPSHOT_DISPATCH_RESERVE).timestamp())
            if now.timestamp() < retry:
                del due[name]
    return due


def selected_steps(plan, due):
    from dataclasses import replace

    candidates = {step.name: step for step in plan.candidates}
    names = [name for name in JOBS if name in due and name != DATABASE]
    if "maintenance-weekly" in names and "maintenance-nightly" in names:
        names.remove("maintenance-weekly")
        names.insert(names.index("maintenance-nightly"), "maintenance-weekly")
    if DATABASE in due:
        names = ["backup-snapshot", *names, DATABASE]
    result = [candidates[name] for name in names]
    return [
        replace(step, env=step.env | {"BRAINLAYER_BACKUP_PHASE": "upload"}) if step.name == DATABASE else step
        for step in result
    ]


def overlaps_database_slot(row, now, maximum_seconds):
    """A sibling cannot occupy calendar custody across the next primary reservation."""
    from .backup_priority import LEAD_TIME

    next_due = occurrence(row, now, future=True)
    return (
        next_due is not None and next_due.timestamp() - now.timestamp() <= maximum_seconds + LEAD_TIME.total_seconds()
    )


def overlaps_snapshot_retry(row, entries, now, maximum_seconds, shutdown_timeout):
    """Leave a wake for today's failed snapshot even while its backoff hides it from dispatch."""
    last = entries.get(DATABASE, {})
    if last.get("state") != "deferred" or not last.get("snapshot_attempts"):
        return False
    due = occurrence(row, now, future=False)
    if not due or due.date() != now.date() or not _retryable(DATABASE, last, due):
        return False
    remaining = last_snapshot_start(due, shutdown_timeout) - now.astimezone(dt.UTC)
    return dt.timedelta() < remaining <= dt.timedelta(seconds=maximum_seconds) + SNAPSHOT_DISPATCH_RESERVE


def scheduled_row(name, row, now, entries, due):
    next_date = occurrence(row, now, future=True)
    last = entries.get(name, {})
    if next_date and last and dt.date.fromisoformat(last["due_at"][:10]) >= next_date.date():
        # Moving an already attempted row later today does not create another occurrence.
        next_date = occurrence(row, next_date, future=True)
    state = last.get("state", "scheduled")
    if state == "running" and owner_gone(last):
        state = "interrupted"
    if not row["enabled"]:
        state = "off"
    elif name in due:
        state = (
            "delayed"
            if (last.get("due_at") == due[name].isoformat() or now.timestamp() - due[name].timestamp() >= 60)
            else "due"
        )
    return dict(
        id=name,
        title=JOBS[name],
        cadence="weekly" if name in WEEKLY else "daily",
        **{k: row[k] for k in ("weekday", "time", "enabled", "source", "revision")},
        next_run=next_date.isoformat() if next_date else None,
        editable=name not in INTERNAL,
        reason="Managed by the scheduler." if name in INTERNAL else "",
        execution_state=state,
        due_at=due[name].isoformat() if name in due else None,
        last_attempt=last or None,
        **({"legacy_quiet_window": row["legacy_quiet_window"]} if name in HELD_STEPS else {}),
    )


def resident_row(name, title):
    return dict(
        id=name,
        title=title,
        cadence="always-running",
        enabled=None,
        time=None,
        weekday=None,
        next_run=None,
        source=None,
        revision=None,
        editable=False,
        reason="This service runs continuously.",
    )


def directory_for(home: Path):
    return home / ".local/share/brainlayer/supervisor/calendar"


def observed_session_setting(home, report):
    """The backup health producer reports the sessions row, including when the DB row is Off."""
    from .backup_schedule import _definition, _dispatch_path, read_journal
    from .consolidation_plan import read_owned
    from .launchd_calendar import loaded_calendar

    path = home / "Library/LaunchAgents" / PLIST
    args = _dispatch_path(path)
    if not args:
        return None
    receipt, _, journal = read_journal(home)
    rows = records(journal)
    _, expected, daily = _definition(home, journal)
    if (
        read_owned(path) != expected
        or f"\tpath = {path}" not in report.splitlines()
        or loaded_calendar(report, dispatcher=args) != daily
    ):
        raise ScheduleError("The loaded sessions backup scheduler could not be verified.")
    return receipt, rows["jsonl-backup"]["enabled"]


def installation_uses_dispatch(home):
    from .backup_schedule import read_journal

    _, _, journal = read_journal(home)
    if not journal or journal.get("phase") in {"reverted", "rolled_back"}:
        return False
    if journal.get("phase") != "migrated":
        raise ScheduleError("Maintenance installation is incomplete.")
    return dispatch_installed(journal)


def recovery_due(rows, entries, name, now):
    due = occurrence(rows[name], now, future=False)
    last = entries.get(name, {})
    return (
        due is not None
        and (name == "jsonl-backup" or due.date() == now.date())
        and last.get("due_at") == due.isoformat()
        and last.get("state") in {"failed", "deferred", "stopped", "running"}
    )
