"""Custody, rendering and observation for the consolidated maintenance schedule."""

import datetime as dt
import hashlib
import json
import plistlib
import re
from contextlib import contextmanager
from pathlib import Path
from xml.parsers.expat import ExpatError

from .launcher_policy_reconcile import CALENDAR_KEY, dispatch_launcher, validate_calendar_interval

LABEL = "com.brainlayer.maintenance"
PLIST = f"{LABEL}.plist"
SETTING = "backup_schedule"
PENDING = "backup_schedule_pending"
INDEPENDENT_RECOVERY = (
    "Retry brainlayer schedule set backup-daily --schema 2 with the intended options "
    "and the original --if-revision value. If the revision is stale, "
    "review brainlayer schedule list --schema 2 --json before making another change."
)
SCHEDULE_CHANGED = "backup_schedule_changed_at"
SCHEDULE_HISTORY = "backup_schedule_history"


class ScheduleError(RuntimeError):
    """A schedule error safe to display to the caller."""


def parse_time(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise ScheduleError("Enter a local time in 24-hour HH:MM format.")
    return dt.time.fromisoformat(value)


def read_setting(journal):
    if SETTING not in journal:
        return None
    setting = journal[SETTING]
    if not isinstance(setting, dict) or set(setting) != {"time", "enabled"} or type(setting["enabled"]) is not bool:
        raise ScheduleError("The saved maintenance schedule is invalid.")
    parse_time(setting["time"])
    return setting


def read_schedule_history(journal) -> tuple[tuple[dt.date, dt.time | None], ...]:
    rows = journal.get(SCHEDULE_HISTORY, [])
    if not isinstance(rows, list):
        raise ScheduleError("Invalid maintenance schedule history.")
    revisions = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"date", "time"}:
            raise ScheduleError("Invalid maintenance schedule revision.")
        day = dt.date.fromisoformat(row["date"])
        if revisions and day <= revisions[-1][0]:
            raise ScheduleError("Maintenance schedule revisions are out of order.")
        revisions.append((day, parse_time(row["time"]) if row["time"] is not None else None))
    return tuple(revisions)


def _record_schedule_revision(journal, before, after, now):
    revisions = dict(read_schedule_history(journal))
    if not revisions and SCHEDULE_CHANGED in journal:
        previous = dt.datetime.fromisoformat(journal[SCHEDULE_CHANGED]).astimezone().date()
        revisions[previous] = before
    revisions[now.astimezone().date()] = after
    return [
        {"date": day.isoformat(), "time": daily.isoformat(timespec="minutes") if daily is not None else None}
        for day, daily in sorted(revisions.items())
    ]


def apply_setting(raw, setting):
    if setting is None:
        return raw
    document = plistlib.loads(raw)
    if setting["enabled"]:
        daily = parse_time(setting["time"])
        document[CALENDAR_KEY] = {"Hour": daily.hour, "Minute": daily.minute}
    else:
        document.pop(CALENDAR_KEY, None)
    return plistlib.dumps(document)


def schedule_templates():
    package = Path(__file__).parent
    return (package / "launchd" / PLIST, package.parents[1] / "scripts/launchd" / PLIST)


def shipped_setting():
    try:
        template = next(path for path in schedule_templates() if path.is_file())
        entry = plistlib.loads(template.read_bytes())[CALENDAR_KEY]
        validate_calendar_interval(entry)
        daily = dt.time(entry["Hour"], entry["Minute"])
    except (OSError, ValueError, TypeError, KeyError, StopIteration, ExpatError):
        raise ScheduleError("The shipped maintenance schedule could not be read.") from None
    return {"time": daily.isoformat(timespec="minutes"), "enabled": True}


def read_journal(home):
    from .consolidation_plan import read_owned

    path = home / ".local/share/brainlayer/supervisor/migration.json"
    if path.resolve() != path.absolute():
        raise ScheduleError("The maintenance migration journal is linked.")
    try:
        raw = read_owned(path)
    except FileNotFoundError:
        return path, None, {}
    if path.stat().st_mode & 0o077:
        raise ScheduleError("The maintenance migration journal must be private.")
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ScheduleError("The maintenance migration journal is invalid.")
    return path, raw, document


def schedule_archive(home, journal):
    from .migration_custody import migration_archive

    try:
        return migration_archive(home / "Library/LaunchAgents", journal)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        raise ScheduleError("Maintenance archive ownership could not be verified.") from None


def _definition(home, journal):
    """Check journal ownership and derive the calendar the old plist can restore."""
    agents = home / "Library/LaunchAgents"
    if agents.resolve() != agents.absolute():
        raise ScheduleError("The maintenance LaunchAgents directory is linked.")
    path = agents / PLIST
    raw = bytes.fromhex(journal["published_files"][PLIST])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != journal["published_sha256"][PLIST] or digest != journal["configuration_sha256"][LABEL]:
        raise ScheduleError("The maintenance definition differs from its migration journal.")
    document = plistlib.loads(raw)
    setting = read_setting(journal)
    return path, raw, _definition_time(document, setting)


def _definition_time(document, setting):
    if (
        document.get("Label") != LABEL
        or any(document.get(key) for key in ("RunAtLoad", "KeepAlive", "StartOnMount", "Disabled"))
        or ("StartInterval" in document and not dispatch_launcher(document))
        or set(document).intersection({"WatchPaths", "QueueDirectories", "LaunchEvents", "Sockets", "MachServices"})
    ):
        raise ScheduleError("The maintenance definition has unsupported activation settings.")
    if CALENDAR_KEY not in document and setting and not setting["enabled"]:
        return None
    try:
        entries = document[CALENDAR_KEY]
        validate_calendar_interval(entries)
        if isinstance(entries, list):
            (entries,) = entries
        daily = dt.time(entries["Hour"], entries["Minute"])
    except (KeyError, ValueError):
        raise ScheduleError("The installed maintenance definition has no single daily schedule.") from None
    if setting and (not setting["enabled"] or daily != parse_time(setting["time"])):
        raise ScheduleError("The maintenance definition differs from the saved schedule.")
    return daily


def verified_off_receipt(home, loaded_report):
    """Return the committed setting's evidence only for the matching, trigger-free service."""
    from .consolidation_plan import read_owned
    from .launchd_calendar import loaded_calendar

    try:
        path = home / "Library/LaunchAgents" / PLIST
        if (
            f"\tpath = {path}" not in loaded_report.splitlines()
            or loaded_calendar(loaded_report, dispatcher=_dispatch_path(path)) is not None
        ):
            return None
        receipt, _, journal = read_journal(home)
        if journal.get("phase") != "migrated" or PENDING in journal:
            return None
        setting = read_setting(journal)
        if setting and not setting["enabled"]:
            _, raw, daily = _definition(home, journal)
            if daily is None and read_owned(path) == raw:
                return receipt
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ExpatError):
        # An unverifiable Off setting leaves the producer's schedule error in place.
        pass
    return None


def _operator_disabled(runtime):
    return runtime.disabled_overrides().get(LABEL) == "disabled"


def _loaded_report(runtime, path):
    result = runtime.run(["launchctl", "print", f"{runtime.domain}/{LABEL}"])
    if result.returncode == 113 and "Could not find service" in result.stdout + result.stderr:
        return None
    if result.returncode:
        raise ScheduleError("Launchd could not report the maintenance schedule.")
    if f"\tpath = {path}" not in result.stdout.splitlines():
        raise ScheduleError("Launchd loaded maintenance from a different plist.")
    return result.stdout


def _dispatch_path(path):
    from .consolidation_plan import read_owned

    try:
        document = plistlib.loads(read_owned(path))
    except (ValueError, TypeError, AttributeError, ExpatError):
        raise ScheduleError("The installed maintenance plist could not be decoded.") from None
    if not isinstance(document, dict):
        raise ScheduleError("The installed maintenance plist is invalid.")
    if dispatch_launcher(document):
        args = document["ProgramArguments"]
        return args[args.index("-m") :]
    return None


def _observe(runtime, path):
    from .launchd_calendar import loaded_calendar

    disabled = _operator_disabled(runtime)
    report = _loaded_report(runtime, path)
    if disabled:
        if report is None:
            return False, None
        raise ScheduleError("Launchd reports maintenance as both loaded and disabled.")
    if report is None:
        raise ScheduleError("Launchd does not have the maintenance job loaded.")
    return True, loaded_calendar(report, dispatcher=_dispatch_path(path))


def _job(setting=None, *, enabled=True, daily=None, next_run=None, reason=""):
    return dict(
        id="backup",
        label=LABEL,
        title="Maintenance and backups",
        enabled=enabled,
        time=daily.isoformat(timespec="minutes")
        if daily is not None
        else setting["time"]
        if not enabled and setting
        else None,
        next_run=next_run,
        editable=not reason,
        source="setting" if setting is not None else "default",
        reason=reason,
    )


def _editability_reason(home, journal, daily):
    from .consolidation_plan import read_owned

    reason = ""
    if PENDING in journal:
        reason = (
            "An interrupted schedule change needs recovery. "
            "Retry brainlayer schedule set backup with the intended option."
        )
    elif journal.get("phase") != "migrated":
        reason = "A completed maintenance installation is required to edit its schedule."
    else:
        try:
            path, raw, expected = _definition(home, journal)
            if read_owned(path) != raw:
                reason = "The maintenance plist differs from its migration journal."
            elif daily != expected:
                reason = "The loaded maintenance schedule differs from its installed definition."
        except ScheduleError as failure:
            reason = str(failure)
        except (OSError, ValueError, TypeError, KeyError):
            reason = "The maintenance plist ownership could not be verified."
    return reason


def current_schedule(home, runtime, journal):
    from .launchd_calendar import local_now, next_occurrence

    setting = read_setting(journal)
    try:
        loaded, daily = _observe(runtime, home / "Library/LaunchAgents" / PLIST)
    except (ValueError, RuntimeError, OSError) as failure:
        reason = (
            str(failure)
            if isinstance(failure, (ScheduleError, ValueError))
            else "Launchd could not report the maintenance schedule."
        )
        return _job(setting, reason=reason)
    if not loaded:
        return _job(setting, enabled=False, reason="Maintenance was disabled directly in launchd.")
    intentionally_off = daily is None and setting is not None and not setting["enabled"]
    reason = _editability_reason(home, journal, daily)
    next_run = None
    if daily is not None:
        try:
            next_run = next_occurrence(daily, local_now()).isoformat()
        except (OSError, ValueError):
            reason = "The next local maintenance time could not be calculated."
    elif not intentionally_off and not reason:
        reason = "Launchd reports no daily maintenance trigger."
    return _job(setting, enabled=not intentionally_off, daily=daily, next_run=next_run, reason=reason)


def _expect(runtime, path, daily):
    if _observe(runtime, path) != (True, daily):
        raise ScheduleError("Launchd did not report the expected maintenance schedule.")


@contextmanager
def schedule_idle(home, control):
    from .consolidation_plan import read_owned
    from .launchd_consolidation import _acquire_maintenance_idle, _release_maintenance_locks
    from .supervisor_guard import Custody, group_exists

    directory = control / "calendar"
    if directory.resolve() != directory.absolute():
        raise ScheduleError("The maintenance calendar custody directory is linked.")
    try:
        read_owned(directory / "groups.json")
    except FileNotFoundError:
        pass
    locks = _acquire_maintenance_idle(home)
    try:
        with Custody(directory, reset_previous_boot=False) as custody:
            if any(
                type(item["pgid"]) is not int or item["pgid"] <= 1 or group_exists(item["pgid"])
                for item in custody.groups.values()
            ):
                raise ScheduleError("Try again after maintenance finishes.")
            yield
    except BlockingIOError:
        raise ScheduleError("Try again after maintenance finishes.") from None
    finally:
        _release_maintenance_locks(locks)


def _stop_idle(runtime, state):
    if state["pid"] is not None:
        raise ScheduleError("Try again after maintenance finishes.")
    runtime.stop(LABEL, expected=state)


def recover_schedule(home, runtime, receipt, expected, journal):
    """Roll back an interrupted change to the last committed setting."""
    from .consolidation_plan import read_owned
    from .migration_custody import write_launch_agent, write_new_file
    from .migration_journal import archive_replace, recover_staging

    if journal.get("phase") != "migrating":
        raise ScheduleError("The maintenance schedule recovery journal is invalid.")
    previous = {key: value for key, value in journal.items() if key != PENDING} | {"phase": "migrated"}
    requested = read_setting({SETTING: journal[PENDING]})
    path, old, daily = _definition(home, previous)
    archive = schedule_archive(home, previous)
    recover_staging(receipt, archive, destinations=(path,))
    new = apply_setting(old, requested)
    current = read_owned(path)
    if current not in {old, new}:
        raise ScheduleError("The maintenance plist changed during recovery.")
    if _operator_disabled(runtime):
        raise ScheduleError("Maintenance was disabled directly in launchd during recovery.")
    state = runtime.observe(LABEL)
    if state["loaded"]:
        if current != old:
            if _loaded_report(runtime, path) is None:
                raise ScheduleError("The loaded maintenance service changed during recovery.")
            _stop_idle(runtime, state)
        else:
            _expect(runtime, path, daily)
    if current != old:
        archive_replace(path, current, old, archive, write_launch_agent)
    if not runtime.observe(LABEL)["loaded"]:
        runtime.bootstrap(path)
    _expect(runtime, path, daily)
    archive_replace(receipt, expected, json.dumps(previous).encode(), archive, write_new_file)


def list_schedule(home, runtime):
    from .launchd_install import installer_lock

    with installer_lock(home, blocking=True):
        _, _, journal = read_journal(home)
        return {"schema": 1, "jobs": [_legacy_job(home, runtime, journal)]}


def _legacy_job(home, runtime, journal):
    from .job_schedules import INDEPENDENT_REASON

    current = current_schedule(home, runtime, journal)
    if journal.get("independent_schedules"):
        return current | dict(time=None, next_run=None, editable=False, reason=INDEPENDENT_REASON)
    return current


def _requested_setting(current_time, time, off, default):
    if default:
        return shipped_setting()
    return {"time": time if time is not None else current_time, "enabled": not off}


def _updated_journal(journal, new, settings, *, default, preserve_source):
    committed = dict(journal)
    if default:
        committed.pop(SETTING, None)
    elif not preserve_source:
        committed[SETTING] = settings
    digest = hashlib.sha256(new).hexdigest()
    committed.update(
        published_files=journal["published_files"] | {PLIST: new.hex()},
        published_sha256=journal["published_sha256"] | {PLIST: digest},
        configuration_sha256=journal["configuration_sha256"] | {LABEL: digest},
    )
    return committed


def _recover_write(home, runtime, receipt, archive, expected, committed_bytes, pending, pending_bytes):
    from .consolidation_plan import read_owned
    from .migration_custody import write_new_file
    from .migration_journal import archive_replace, sync_directory

    receipt_now = read_owned(receipt)
    if receipt_now == committed_bytes:
        # The verified schedule was published. Complete the directory sync if the
        # original publish failed after rename, preserving the committed state.
        try:
            sync_directory(receipt.parent)
        except OSError:
            archive_replace(receipt, committed_bytes, pending_bytes, archive, write_new_file)
            receipt_now = pending_bytes
        else:
            return True
    if receipt_now == pending_bytes:
        recover_schedule(home, runtime, receipt, pending_bytes, pending)
    elif receipt_now != expected:
        raise ScheduleError("The maintenance migration journal changed.")
    return False


def _confirmed_job(home, runtime, committed, settings):
    job = current_schedule(home, runtime, committed)
    observed = {"time": job["time"], "enabled": job["enabled"]}
    if not job["editable"] or observed != settings:
        raise ScheduleError("Launchd did not report the expected maintenance schedule.")
    return job


def set_schedule_locked(home, runtime, receipt, expected, journal, time, off, on, default, *, updated_rows=None):
    from .consolidation_plan import read_owned
    from .migration_custody import write_launch_agent, write_new_file
    from .migration_journal import archive_replace

    current = current_schedule(home, runtime, journal)
    if not current["editable"]:
        raise ScheduleError(current["reason"])
    settings = _requested_setting(current["time"], time, off, default)
    path, old, daily = _definition(home, journal)
    archive = schedule_archive(home, journal)
    saved = parse_time(settings["time"])
    target = saved if settings["enabled"] else None
    new = apply_setting(old, settings) if target != daily else old
    if read_owned(path) != old:
        raise ScheduleError("The maintenance plist changed before the schedule could be saved.")
    committed = _updated_journal(journal, new, settings, default=default, preserve_source=on and current["enabled"])
    from .job_schedules import SCHEDULES, initial_rows

    if updated_rows is not None:
        committed.update({SCHEDULES: updated_rows, "independent_schedules": True})
    elif SCHEDULES in journal and committed != journal:
        committed[SCHEDULES] = initial_rows(committed, dt.datetime.now(dt.UTC))
    pending = journal | {"phase": "migrating", PENDING: settings}
    pending_bytes = json.dumps(pending).encode()
    committed_bytes = json.dumps(committed).encode()
    with schedule_idle(home, receipt.parent):
        state = runtime.observe(LABEL)
        if state["pid"] is not None or not state["loaded"]:
            raise ScheduleError("Maintenance service state changed before the schedule could be saved.")
        _expect(runtime, path, daily)
        if committed == journal:
            return current
        try:
            archive_replace(receipt, expected, pending_bytes, archive, write_new_file)
            if new != old:
                _stop_idle(runtime, state)
                archive_replace(path, old, new, archive, write_launch_agent)
                runtime.bootstrap(path)
            job = _confirmed_job(home, runtime, committed, settings)
            if target != daily:
                changed = dt.datetime.now(dt.UTC)
                committed[SCHEDULE_CHANGED] = changed.isoformat()
                committed[SCHEDULE_HISTORY] = _record_schedule_revision(journal, daily, target, changed)
                committed_bytes = json.dumps(committed).encode()
            archive_replace(receipt, pending_bytes, committed_bytes, archive, write_new_file)
            return job
        except BaseException as failure:
            try:
                committed_on_disk = _recover_write(
                    home, runtime, receipt, archive, expected, committed_bytes, pending, pending_bytes
                )
            except Exception:
                guidance = (
                    INDEPENDENT_RECOVERY
                    if updated_rows is not None
                    else (
                        "Check brainlayer schedule list --json and retry brainlayer schedule set backup "
                        "with the intended option."
                    )
                )
                raise ScheduleError(f"Maintenance schedule recovery could not be confirmed. {guidance}") from failure
            if committed_on_disk and isinstance(failure, Exception):
                return _confirmed_job(home, runtime, committed, settings)
            raise


def set_schedule(home, runtime, job_id, *, time=None, off=False, on=False, default=False):
    from .launchd_consolidation import publication_paths
    from .launchd_install import installer_lock
    from .migration_custody import migration_lock
    from .migration_journal import recover_staging

    with installer_lock(home, blocking=True):
        try:
            if job_id != "backup":
                raise ScheduleError("Choose the backup schedule.")
            if sum((time is not None, off, on, default)) != 1:
                raise ScheduleError("Choose exactly one of --time, --off, --on, or --default.")
            if time is not None:
                parse_time(time)
            with migration_lock(home, blocking=True) as control:
                receipt, expected, journal = read_journal(home)
                if PENDING in journal:
                    recover_staging(receipt, control, destinations=publication_paths(home)[1:])
                    with schedule_idle(home, control):
                        recover_schedule(home, runtime, receipt, expected, journal)
                    receipt, expected, journal = read_journal(home)
                if journal.get("independent_schedules"):
                    from .job_schedules import INDEPENDENT_REASON

                    raise ScheduleError(INDEPENDENT_REASON)
                job = set_schedule_locked(home, runtime, receipt, expected, journal, time, off, on, default)
                return {"status": "ok", "job": job}
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as failure:
            try:
                job = _legacy_job(home, runtime, read_journal(home)[2])
            except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                job = _job(reason="The current maintenance schedule could not be verified.")
            reason = (
                str(failure) if isinstance(failure, ScheduleError) else "The maintenance schedule could not be saved."
            )
            return {"status": "error", "reason": reason, "job": job}
