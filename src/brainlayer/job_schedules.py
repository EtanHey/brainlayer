"""Committed local schedules and their occurrence identities for the consolidated calendar."""

import datetime as dt
import json
import os
import uuid
from pathlib import Path

from .backup_schedule import PLIST, ScheduleError, _shipped_setting, parse_time, read_setting
from .launcher_policy_reconcile import dispatch_launcher
from .maintenance_control import DEFAULT_WINDOW, hold_budget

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


def initial_rows(journal, now):
    setting = read_setting(journal)
    defaults = setting or _shipped_setting()
    return {
        name: dict(
            **inherited_setting(name, defaults, now),
            weekday=7 if name in WEEKLY else None,
            source="setting" if setting else "default",
            revision=uuid.uuid4().hex,
            effective_at=now.isoformat(),
        )
        for name in JOBS
    }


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
    expected = read_setting(journal) or _shipped_setting()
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
        if last and dt.date.fromisoformat(last["due_at"][:10]) >= date.date():
            if (
                last.get("upload_pending")
                or last.get("snapshot_pending")
                or last["state"] != "deferred"
                or last["due_at"] != date.isoformat()
            ):
                continue
        due[name] = date
    return due


def mark(directory, entries, name, due, status, reason=None, *, upload_pending=False, snapshot_pending=False):
    from .drive_credentials import _atomic_write
    from .migration_journal import sync_directory
    from .supervisor_guard import start_time

    entries[name] = {"due_at": due.isoformat(), "state": status, "reason": reason}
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
    return rows, entries, due_jobs(rows, entries, now)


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


def verified_upload(due, now):
    """An upload subprocess can exit cleanly with nothing pending. Require today's actual proof."""
    from .backup_daily import read_dated_backup_receipts
    from .backup_occurrence import _recorded_by
    from .health_verdict import backup_facts
    from .paths import resolve_db_path

    try:
        dated = read_dated_backup_receipts(resolve_db_path())
    except FileNotFoundError:
        return False
    closed = due.date() < now.date()
    cutoff = dt.datetime.combine(due.date() + dt.timedelta(days=1), dt.time(), tzinfo=due.tzinfo) if closed else now
    receipts = [
        row
        for created, row in dated
        if created.astimezone(due.tzinfo).date() == due.date()
        and created <= now
        and _recorded_by(row, cutoff, closed=closed)
    ]
    return backup_facts(receipts, as_of=now).offsite_verified_at is not None


def scheduled_row(name, row, now, entries, due):
    next_date = occurrence(row, now, future=True)
    last = entries.get(name, {})
    if next_date and last and dt.date.fromisoformat(last["due_at"][:10]) >= next_date.date():
        # Moving an already attempted row later today does not create another occurrence.
        next_date = occurrence(row, next_date, future=True)
    state = last.get("state", "scheduled")
    if state == "running":
        from .supervisor_guard import start_time

        if not last.get("birth") or start_time(last["pid"]) != last["birth"]:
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
        and due.date() == now.date()
        and last.get("due_at") == due.isoformat()
        and last.get("state") in {"failed", "deferred", "stopped", "running"}
    )
