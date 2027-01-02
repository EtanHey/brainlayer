"""Version 2 CLI operations. Settings and conditional revisions share installer custody."""

import datetime as dt
import json
import uuid

from . import backup_schedule as backup
from . import job_schedules as jobs
from .consolidation_plan import read_owned
from .launchd_calendar import local_now
from .launchd_install import installer_lock
from .migration_custody import migration_lock, write_new_file
from .migration_journal import archive_replace, recover_staging


class RequestError(backup.ScheduleError):
    def __init__(self, code, reason, *, committed=False):
        super().__init__(reason)
        self.code = code
        self.committed = committed


ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError)


def error(code, reason, **fields):
    return dict(schema=2, status="error", code=code, reason=reason, **fields)


def measured(home, runtime):
    receipt, raw, journal = backup.read_journal(home)
    if backup.PENDING in journal and jobs.SCHEDULES in journal:
        raise RequestError(
            "unavailable", f"An interrupted database schedule change needs recovery. {backup.INDEPENDENT_RECOVERY}"
        )
    active = backup.current_schedule(home, runtime, journal)
    if not active["editable"]:
        raise RequestError("unavailable", active["reason"])
    rows = jobs.records(journal)
    entries = jobs.ledger(jobs.directory_for(home))
    now = local_now()
    due = jobs.due_jobs(rows, entries, now)
    view = {
        name: jobs.scheduled_row(name, rows[name], now, entries, due) for name in jobs.JOBS if name not in jobs.INTERNAL
    }
    view.update({name: jobs.resident_row(name, title) for name, title in jobs.RESIDENT.items()})
    view.update(
        {name: jobs.scheduled_row(name, rows[name], now, entries, due) for name in jobs.JOBS if name in jobs.INTERNAL}
    )
    return receipt, raw, journal, view


def list_jobs(home, runtime):
    try:
        with installer_lock(home, blocking=True):
            _, _, _, view = measured(home, runtime)
            return dict(
                schema=2,
                status="ok",
                jobs=list(view.values()),
                safeguards=[
                    dict(
                        id="wal-checkpoint-fallback",
                        interval_seconds=900,
                        reason="Checks WAL size independently of the scheduled tidy.",
                    )
                ],
            )
    except ERRORS as exc:
        return error(
            "unavailable",
            str(exc) if isinstance(exc, backup.ScheduleError) else "The active scheduler could not be read.",
        )


def _changed(name, row, *, time, on, off, weekday, default, revision):
    if not revision or on and off or (default and (time is not None or weekday is not None or on or off)):
        raise RequestError("invalid_request", "Supply one row revision and compatible change options.")
    if not (default or time is not None or weekday is not None or on or off):
        raise RequestError("invalid_request", "Choose a change to save.")
    if revision != row["revision"]:
        raise RequestError("stale_revision", "This schedule changed. Review the saved values before saving again.")
    if time is not None:
        try:
            backup.parse_time(time)
        except backup.ScheduleError as exc:
            raise RequestError("invalid_request", str(exc)) from exc
    if weekday is not None and (name not in jobs.WEEKLY or str(weekday) not in tuple("1234567")):
        raise RequestError("invalid_request", "Choose an ISO weekday from 1 to 7 for a weekly job.")
    if default:
        values = jobs.inherited_setting(name, backup.shipped_setting(), local_now()) | dict(
            source="default", weekday=7 if name in jobs.WEEKLY else None
        )
    else:
        values = dict(
            time=time if time is not None else row["time"],
            weekday=int(weekday) if weekday is not None else row["weekday"],
            enabled=(not off) if on or off else row["enabled"],
        )
        if name in jobs.HELD_STEPS:
            values["legacy_quiet_window"] = False
        if all(row[k] == value for k, value in values.items()):
            return row
        values["source"] = "setting"
    if all(row[k] == value for k, value in values.items()):
        return row
    effective = local_now()
    if name == jobs.DATABASE:
        # The dated snapshot reservation reconciles the current local day even
        # when a time is moved earlier or a backup is enabled after its due time.
        effective = effective.replace(hour=0, minute=0, second=0, microsecond=0)
    return row | values | dict(revision=uuid.uuid4().hex, effective_at=effective.astimezone(dt.UTC).isoformat())


def _save(home, runtime, name, control, options):
    from .launchd_consolidation import publication_paths

    receipt, raw, journal = backup.read_journal(home)
    if backup.PENDING in journal:
        recover_staging(receipt, control, destinations=publication_paths(home)[1:])
        with backup.schedule_idle(home, control):
            backup.recover_schedule(home, runtime, receipt, raw, journal)
    receipt, raw, journal, view = measured(home, runtime)
    if not view[name]["editable"]:
        raise RequestError("read_only", view[name]["reason"])
    rows = journal[jobs.SCHEDULES]
    row = _changed(name, rows[name], **options)
    if row == rows[name]:
        return view[name]
    rows = rows | {name: row}
    if name != jobs.DATABASE:
        # Keep the DB reservation readable throughout a sibling save. A single
        # atomic journal replacement changes only the dispatch record.
        committed = json.dumps(journal | {jobs.SCHEDULES: rows, "independent_schedules": True}).encode()
        archive = backup.schedule_archive(home, journal)
        with backup.schedule_idle(home, control):
            try:
                archive_replace(receipt, raw, committed, archive, write_new_file)
                _, saved, _, view = measured(home, runtime)
                if saved != committed:
                    raise RequestError("apply_failed", "Could not verify the committed dispatch record.")
                return view[name]
            except BaseException:
                if read_owned(receipt) == committed:
                    archive_replace(receipt, committed, raw, archive, write_new_file)
                raise
    database = rows[jobs.DATABASE]
    backup.set_schedule_locked(
        home,
        runtime,
        receipt,
        raw,
        journal,
        database["time"],
        not database["enabled"],
        False,
        database["source"] == "default",
        updated_rows=rows,
    )
    try:
        _, _, saved, view = measured(home, runtime)
        if saved[jobs.SCHEDULES] != rows:
            raise backup.ScheduleError("Dispatch record changed after commit.")
    except ERRORS as exc:
        raise RequestError(
            "unavailable", "The database schedule was saved. Refresh Jobs to read its current state.", committed=True
        ) from exc
    return view[name]


def save_job(home, runtime, name, **options):
    if name not in jobs.JOBS and name not in jobs.RESIDENT:
        return error("unknown_job", "This job is unknown.", job=None)
    with installer_lock(home, blocking=True):
        try:
            with migration_lock(home, blocking=True) as control:
                row = _save(home, runtime, name, control, options)
            return dict(schema=2, status="ok", job=row)
        except ERRORS as exc:
            try:
                row = measured(home, runtime)[3][name]
            except ERRORS:
                row = None
            code = exc.code if isinstance(exc, RequestError) else "apply_failed"
            reason = str(exc) if isinstance(exc, backup.ScheduleError) else "The job schedule could not be saved."
            if isinstance(exc, BlockingIOError) or "busy" in str(exc).lower() or "after maintenance finishes" in reason:
                code, reason = "busy", "Try again after maintenance finishes."
            if isinstance(exc, RequestError) and exc.committed:
                return error(exc.code, str(exc), job=row, committed=True)
            return error(code, reason, job=row)
