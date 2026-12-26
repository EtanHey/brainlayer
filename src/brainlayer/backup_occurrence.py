"""Reconcile the calendar's dated snapshot and offsite proofs under its custody."""

from __future__ import annotations

import datetime as dt
import fcntl
import logging
import os
import stat
from pathlib import Path

from . import backup_daily as backup
from . import backup_priority as priority
from .config import configured_brainlayer_env_value, get_user_env_path
from .drive_credentials import _atomic_write
from .health_verdict import backup_facts
from .job_alerts import active_alerts, alert_path, report
from .migration_journal import sync_directory
from .paths import resolve_db_path

LOG = logging.getLogger(__name__)
INBOX_ENV = "BRAINLAYER_BACKUP_MISSED_INBOX"
ALERT = "backup-missed-day"
MISSED_LABEL = " database backup missed. "
NO_ATTEMPT = "No scheduled snapshot attempt completed"
# Same-day warning for a verified local snapshot whose Drive copy has not verified yet. The clock
# is the occurrence's own `drive_wait_since` (its first verified local snapshot), so a restarted
# process or a second snapshot never restarts it; midnight hands the day to `ALERT`.
DRIVE_LATE_ALERT = "backup-drive-late"
DRIVE_LATE_LABEL = " database backup: Drive copy late. "
DRIVE_LATE_HOURS_ENV = "BRAINLAYER_BACKUP_DRIVE_LATE_HOURS"
DEFAULT_DRIVE_LATE_HOURS = 6.0


def _save(directory: Path, occurrence: dict) -> None:
    _atomic_write(priority.occurrence_path(directory), occurrence)
    sync_directory(directory)


def _legacy_closed_receipt(row: dict, created: dt.datetime, occurrence: dict) -> dict:
    if "recorded_at" in row:
        return row
    # Creation dates the bytes. An open-day observation can also date legacy
    # Drive proof for this snapshot, before any later revocation.
    observed = occurrence["offsite_verified"] and occurrence.get("offsite_snapshot_created_at") == created.isoformat()
    return row | {"recorded_at": created.isoformat(), "verified": observed and row.get("verified") is True}


def _recorded_by(row: dict, cutoff: dt.datetime, *, closed: bool) -> bool:
    try:
        recorded = dt.datetime.fromisoformat(row.get("recorded_at", row.get("attempted_at")))
    except (TypeError, ValueError):
        return False
    if recorded.tzinfo is None:
        return False
    return recorded < cutoff if closed else recorded <= cutoff


def _for_destination(row: dict, context: dict) -> dict:
    """A receipt for another machine or Drive folder proves nothing about the backup in use now."""
    if all(row.get(key) == value for key, value in context.items()):
        return row
    return row | {"local_verified": False, "uploaded": False, "verified": False}


def _upload_receipts(due, now, snapshot_path=None):
    try:
        dated = backup.read_dated_backup_receipts(resolve_db_path())
    except FileNotFoundError:
        return []
    closed = due.date() < now.date()
    cutoff = dt.datetime.combine(due.date() + dt.timedelta(days=1), dt.time(), tzinfo=due.tzinfo) if closed else now
    context = backup.active_destination()
    return [
        _for_destination(row, context)
        for created, row in dated
        if created.astimezone(due.tzinfo).date() == due.date()
        and (snapshot_path is None or row.get("snapshot") == str(snapshot_path))
        and created <= now
        and _recorded_by(row, cutoff, closed=closed)
    ]


def verified_upload(due, now):
    """An upload subprocess can exit cleanly with nothing pending. Require dated Drive proof."""
    return backup_facts(_upload_receipts(due, now), as_of=now).offsite_verified_at is not None


def finished_snapshot(due, now):
    """Proof that an interrupted run already took this occurrence's snapshot, or None.

    The archive must hold the exact bytes of its receipt. The upload child checks them again.
    """
    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    try:
        receipts = [
            row for row in _upload_receipts(due, now) if dt.datetime.fromisoformat(row["snapshot_created_at"]) >= due
        ]
        facts = backup_facts(receipts, as_of=now)
        if facts.offsite_verified_at is not None:
            return {"snapshot_created_at": facts.offsite_verified_at.isoformat(), "offsite_verified": True}
        if facts.local_archive is None:
            return None
        path, created = Path(facts.local_archive[0]), facts.local_archive[1]
        receipt = next(row for row in reversed(receipts) if row.get("snapshot") == str(path))
        if backup.verify_dated_local_archive(receipt, staging) is None:
            return None
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        LOG.warning("Interrupted backup's snapshot could not be confirmed: %s", type(exc).__name__)
        return None
    return {"snapshot_created_at": created.isoformat(), "offsite_verified": False}


def recovered_upload_proof(entry, now, target):
    """Bind dedicated Drive recovery to the admitted DB and local date, even after a time edit."""
    if not entry or not target or entry.get("database") != priority.database_identity():
        return None, False
    if not entry.get("upload_pending") and entry.get("state") != "running":
        return None, False
    due = dt.datetime.fromisoformat(entry["due_at"])
    if due.astimezone(now.tzinfo).date() != now.date():
        return None, False
    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    receipts = _upload_receipts(due, now, staging.resolve() / target)
    if not receipts:
        return None, False
    return due, backup_facts(receipts, as_of=now).offsite_verified_at is not None


def _proof_receipts(
    receipts: list[tuple[dt.datetime, dict]], occurrence: dict, now: dt.datetime, *, closed: bool, context: dict
) -> tuple[list[dict], dict[tuple[str, dt.datetime], dict], dt.datetime | None]:
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    cutoff = dt.datetime.combine(day + dt.timedelta(days=1), dt.time()).astimezone(dt.UTC) if closed else now
    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    dated = []
    archives = {}
    # Snapshot archives are named by local date, so a later same-day snapshot replaces the earlier
    # file; the receipt row is what still dates the first verified local copy.
    earliest = None
    cached = occurrence.get("archive_checks", {})
    for created, row in receipts:
        if backup.local_backup_date(created) != day:
            continue
        if closed:
            row = _legacy_closed_receipt(row, created, occurrence)
        if not _recorded_by(row, cutoff, closed=closed):
            continue
        row = _for_destination(row, context)
        if row.get("local_verified") is True:
            earliest = created if earliest is None else min(earliest, created)
            path_name = row.get("snapshot")
            proof = cached.get(path_name) if isinstance(cached, dict) and isinstance(path_name, str) else None
            if (local := backup.verify_dated_local_archive(row, staging, cached=proof)) is None:
                row = row | {"local_verified": False}
            else:
                path, identity = local
                archives[row["snapshot"], created] = {
                    "path": str(path),
                    "identity": list(identity),
                    "created_at": created.isoformat(),
                    "artifact": row["local_artifact"],
                }
        dated.append(row)
    return dated, archives, earliest


def _bind_database(occurrence: dict, database: str) -> dict:
    if occurrence.get("database") == database:
        return occurrence
    # Old unbound observations must be replayed for this database before they can satisfy it.
    return occurrence | {
        "database": database,
        "snapshot_created_at": None,
        "offsite_verified": False,
        "offsite_snapshot_created_at": None,
        "local_archive": None,
        "archive_checks": {},
        "drive_wait_since": None,
    }


def _unconfirmed_receipts(occurrence: dict) -> dict:
    occurrence = _bind_database(occurrence, priority.database_identity())
    archive = occurrence.get("local_archive")
    if not priority.archive_proof_present(archive):
        archive = None
    return occurrence | {
        "cause": "The backup receipt journal was unavailable at rollover",
        "snapshot_created_at": archive["created_at"] if archive else None,
        "local_archive": archive,
        "offsite_verified": False,
        "offsite_snapshot_created_at": None,
    }


def _without_dated_receipts(occurrence: dict, *, closed: bool) -> dict:
    if occurrence["snapshot_created_at"] is None:
        return occurrence
    if closed:
        return _unconfirmed_receipts(occurrence)
    if priority.archive_proof_present(occurrence.get("local_archive")):
        return occurrence
    return occurrence | {
        "snapshot_created_at": occurrence.get("offsite_snapshot_created_at"),
        "local_archive": None,
    }


def _refresh_proof(occurrence: dict, now: dt.datetime, *, closed: bool = False) -> dict:
    db = resolve_db_path()
    occurrence = _bind_database(occurrence, priority.database_identity(db))
    try:
        receipts = backup.read_dated_backup_receipts(db)
        # A closed day keeps the proof of the place that was in use then.
        context = {} if closed else backup.active_destination()
    except (FileNotFoundError, backup.InvalidMachineIdError):
        return _without_dated_receipts(occurrence, closed=closed)
    dated, archives, earliest = _proof_receipts(receipts, occurrence, now, closed=closed, context=context)
    if not dated:
        return _without_dated_receipts(occurrence, closed=closed)
    proof = backup_facts(dated)
    refreshed = occurrence | {
        "snapshot_created_at": proof.local_verified_at.isoformat() if proof.local_verified_at else None,
        "offsite_verified": proof.offsite_verified_at is not None,
        "offsite_snapshot_created_at": proof.offsite_verified_at.isoformat() if proof.offsite_verified_at else None,
        "local_archive": archives.get(proof.local_archive),
        "archive_checks": {path: archive for (path, _), archive in archives.items()},
    }
    return _note_drive_wait(refreshed, earliest)


def _append_once(path: Path, marker: bytes, body: bytes) -> None:
    """One append per date/deployment, even after an interruption after fsync."""
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Backup missed-day inbox must be an absolute, unlinked path")
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r+b") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or info.st_mode & 0o022:
            raise ValueError("Unsafe backup missed-day inbox")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = marker + body
        for line in stream:
            if line == expected + b"\n":
                os.fsync(fd)
                return
            if line.startswith(marker) and expected.startswith(line):
                _write_inbox_row(fd, expected[len(line) :] + b"\n")
                os.fsync(fd)
                return
        end = os.lseek(fd, 0, os.SEEK_END)
        prefix = b"\n" if end and os.pread(fd, 1, end - 1) != b"\n" else b""
        _write_inbox_row(fd, prefix + expected + b"\n")
        os.fsync(fd)


def _write_inbox_row(fd: int, remaining: bytes) -> None:
    while remaining:
        written = os.write(fd, remaining)
        if not written:
            raise OSError("Incomplete backup missed-day inbox write")
        remaining = remaining[written:]


def _missed_message(occurrence: dict) -> str:
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    snapshot = occurrence["snapshot_created_at"]
    if snapshot:
        captured = dt.datetime.fromisoformat(snapshot).astimezone().isoformat(timespec="seconds")
        details = f"Snapshot verified (captured {captured}). Drive verification was not confirmed by midnight."
    else:
        details = f"{occurrence['cause']}. Snapshot unconfirmed. Drive verification unconfirmed."
    return f"{day}{MISSED_LABEL}{details}"


def _reconcile_missed_warning(pending: dict[str, str], verified_through: str) -> None:
    # Late inbox deliveries keep their history without reopening a recovered warning.
    newest = max((day for day in pending if day > verified_through), default="")
    current = active_alerts().get(ALERT, "")
    current_day, label, _ = current.partition(MISSED_LABEL)
    if newest and current < pending[newest]:
        report(ALERT, pending[newest], replace_reason=True)
    elif not newest and label and current_day < verified_through:
        report(ALERT, None)


def _deliver_missed(
    path: Path, pending: dict[str, str], verified_through: str, *, alerts_readable: bool = True
) -> set[str]:
    """Publish missed days; return the days still owed (kept in the outbox for a later tick)."""
    if not pending and not verified_through:
        return set()
    visible = alerts_readable
    if alerts_readable:
        try:
            _reconcile_missed_warning(pending, verified_through)
        except OSError as exc:
            LOG.warning("Missed backup BrainBar update deferred: %s", type(exc).__name__)
            visible = False
    if not pending:
        return set()
    env_file = Path(os.environ.get("BRAINLAYER_ENV_FILE", get_user_env_path()))
    try:
        inbox = os.environ.get(INBOX_ENV) or configured_brainlayer_env_value(INBOX_ENV, env_file)
        if inbox:
            machine = backup.resolve_machine_id()
            for day, message in pending.items():
                marker = f"- [brainlayer-backup-missed {machine} {day}] ".encode()
                _append_once(Path(inbox).expanduser(), marker, message.encode())
    except (OSError, ValueError, RuntimeError) as exc:
        LOG.warning("Missed backup inbox delivery deferred: %s", type(exc).__name__)
        return set(pending)
    if not visible:
        return set(pending)
    _atomic_write(path, {})
    sync_directory(path.parent)
    return set()


def _new(due: dt.datetime) -> dict:
    return {"due": due.isoformat(), "snapshot_created_at": None, "offsite_verified": False, "cause": NO_ATTEMPT}


def _read_outbox(outbox: Path) -> dict[str, str]:
    try:
        pending = priority.read_backup_state(outbox)
    except FileNotFoundError:
        return {}
    for day, message in pending.items():
        dt.date.fromisoformat(day)
        if not isinstance(message, str) or "\n" in message or "\r" in message:
            raise ValueError("Invalid missed backup delivery")
    return pending


def _read_verified_through(path: Path, database: str) -> str:
    try:
        proof = priority.read_backup_state(path)
    except FileNotFoundError:
        return ""
    return dt.date.fromisoformat(proof["date"]).isoformat() if proof["database"] == database else ""


def _for_day(day: dt.date, daily: dt.time | None) -> dict:
    occurrence = _new(dt.datetime.combine(day, daily if daily is not None else dt.time()))
    if daily is None:
        occurrence["disabled"] = True
    return occurrence


def _time_on_day(day: dt.date, revisions: tuple, fallback: dt.time | None) -> dt.time | None:
    return next((daily for effective, daily in reversed(revisions) if effective <= day), fallback)


def _close_day(outbox: Path, pending: dict[str, str], occurrence: dict, now: dt.datetime, day: dt.date) -> bool:
    try:
        closed = _refresh_proof(occurrence, now, closed=True)
    except (OSError, backup.BackupReceiptUnreadableError):
        closed = _unconfirmed_receipts(occurrence)
    if closed["offsite_verified"]:
        return True
    pending.setdefault(day.isoformat(), _missed_message(closed))
    _atomic_write(outbox, pending)
    sync_directory(outbox.parent)
    return False


def _roll_over(
    outbox: Path,
    pending: dict[str, str],
    occurrence: dict,
    now: dt.datetime,
    revisions: tuple[tuple[dt.date, dt.time | None], ...],
) -> tuple[dict, str]:
    directory = outbox.parent
    recovery = directory / "backup-verified-close.json"
    database = priority.database_identity()
    verified_through = _read_verified_through(recovery, database)
    if not occurrence:
        return occurrence, verified_through
    due = dt.datetime.fromisoformat(occurrence["due"])
    while due.date() < now.date():
        day = due.date()
        saved = None if occurrence.get("disabled") else due.time()
        daily = _time_on_day(day, revisions, saved)
        if daily != saved:
            occurrence = _for_day(day, daily)
            _save(directory, occurrence)
        day_key = day.isoformat()
        should_close = daily is not None and day_key != verified_through
        if should_close and _close_day(outbox, pending, occurrence, now, day) and day_key > verified_through:
            verified_through = day_key
            _atomic_write(recovery, {"date": verified_through, "database": database})
            sync_directory(directory)
        next_day = day + dt.timedelta(days=1)
        occurrence = _for_day(next_day, _time_on_day(next_day, revisions, daily))
        # Advance only after the day's miss or verified recovery is durable.
        _save(directory, occurrence)
        due = dt.datetime.fromisoformat(occurrence["due"])
    return occurrence, verified_through


def _schedule_today(directory: Path, occurrence: dict, now: dt.datetime, daily: dt.time | None) -> dict | None:
    if daily is None:
        if occurrence:
            disabled = _for_day(now.date(), None)
            if occurrence != disabled:
                _save(directory, disabled)
        return None
    wall = now.replace(tzinfo=None)
    due = dt.datetime.combine(wall.date(), daily)
    if occurrence.get("disabled") or occurrence.get("due") != due.isoformat():
        occurrence = _new(due)
    if wall >= due:
        occurrence = _refresh_proof(occurrence, now)
    if occurrence != priority.read_occurrence(directory):
        _save(directory, occurrence)
    return occurrence if wall >= due else None


def reconcile(directory: Path, now: dt.datetime) -> dict | None:
    """Retire closed occurrences and return today's due occurrence, if enabled."""
    daily, changed_at, revisions = priority.schedule_with_history(Path.home())
    occurrence = priority.read_occurrence(directory)
    if revisions and not occurrence and revisions[0][0] <= now.date():
        occurrence = _for_day(*revisions[0])
    if not revisions and changed_at is not None:
        revisions = ((changed_at.astimezone().date(), daily),)
    outbox = directory / "backup-missed-delivery.json"
    pending = _read_outbox(outbox)
    occurrence, verified_through = _roll_over(outbox, pending, occurrence, now, revisions)
    # `active_alerts` reads a damaged job-alert file as empty and `report` would then replace it, so
    # neither alert step may touch it: the missed day stays queued in the outbox for a later tick.
    alerts_readable = not _alerts_unreadable()
    if not alerts_readable:
        LOG.warning(
            "Job-alert file unreadable at %s; missed-day and Drive-late alarms neither raised nor cleared",
            alert_path(),
        )
    owed = _deliver_missed(outbox, pending, verified_through, alerts_readable=alerts_readable)
    today = _schedule_today(directory, occurrence, now, daily)
    if alerts_readable:
        # After the missed-day delivery: a closed day's warning is visible before its Drive-late one clears.
        _reconcile_drive_late(today, now, owed)
    return today


def _note_drive_wait(occurrence: dict, earliest: dt.datetime | None) -> dict:
    """Start the Drive-late clock at the occurrence's earliest verified local snapshot; never move it later.

    `earliest` is the first receipt that recorded a verified local copy for the day, even one whose
    archive a later same-day snapshot replaced; the saved clock only ever moves earlier.
    """
    snapshot = occurrence.get("snapshot_created_at")
    if not snapshot or occurrence["offsite_verified"]:
        return occurrence
    candidates = [dt.datetime.fromisoformat(snapshot)]
    if earliest is not None:
        candidates.append(earliest)
    if since := occurrence.get("drive_wait_since"):
        candidates.append(dt.datetime.fromisoformat(since))
    start = min(candidates).isoformat()
    return occurrence if start == since else occurrence | {"drive_wait_since": start}


def drive_late_hours() -> float:
    raw = os.environ.get(DRIVE_LATE_HOURS_ENV)
    if raw is None:
        return DEFAULT_DRIVE_LATE_HOURS
    try:
        hours = float(raw)
        # Also representable as a timedelta: 1e300 parses as a float but overflows the comparison.
        valid = hours > 0 and dt.timedelta(hours=hours) > dt.timedelta(0)
    except (ValueError, OverflowError):
        valid = False
    if not valid:
        # A bad setting must not stop the calendar run that owns the snapshot.
        LOG.warning(
            "%s=%r is not a usable positive number of hours; using %s",
            DRIVE_LATE_HOURS_ENV,
            raw,
            DEFAULT_DRIVE_LATE_HOURS,
        )
        return DEFAULT_DRIVE_LATE_HOURS
    return hours


def _drive_late_message(occurrence: dict, now: dt.datetime) -> str | None:
    if not occurrence or occurrence["offsite_verified"] or not occurrence.get("snapshot_created_at"):
        return None
    since = occurrence.get("drive_wait_since")
    if not since:
        return None
    hours = drive_late_hours()
    started = dt.datetime.fromisoformat(since)
    if now - started < dt.timedelta(hours=hours):
        return None
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    captured = started.astimezone().isoformat(timespec="seconds")
    return (
        f"{day}{DRIVE_LATE_LABEL}Snapshot verified (captured {captured}); "
        f"Drive verification still unconfirmed {hours:g} h later."
    )


def _alerts_unreadable() -> bool:
    """`active_alerts` reads a damaged file as empty; that must not look like 'no alarm showing'."""
    import json

    path = alert_path()
    try:
        return not isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def _reconcile_drive_late(occurrence: dict | None, now: dt.datetime, owed: set[str]) -> None:
    """Raise one Drive-late warning per occurrence; clear it once Drive verifies or the day is over.

    A closed day hands over to its missed-day warning, never to nothing: while that day's miss is
    still owed (in the outbox) and no missed-day warning for it or a later day is showing, the
    Drive-late warning stays. The caller has already checked that the job-alert file is readable.
    """
    message = _drive_late_message(occurrence, now)
    alerts = active_alerts()
    current = alerts.get(DRIVE_LATE_ALERT)
    if message == current:
        return
    if message is None and current:
        day = current.partition(DRIVE_LATE_LABEL)[0]
        missed_day, label, _ = alerts.get(ALERT, "").partition(MISSED_LABEL)
        if day < now.date().isoformat() and day in owed and not (label and missed_day >= day):
            LOG.warning("Drive-late alarm for %s kept: its missed-day warning is not visible yet", day)
            return
    try:
        report(DRIVE_LATE_ALERT, message, replace_reason=True)
    except OSError as exc:
        LOG.warning("Drive-late BrainBar update deferred: %s", type(exc).__name__)
        return
    if message is None:
        LOG.info("Drive-late alarm cleared: %s", current)
        return
    LOG.warning("Drive-late alarm raised: %s", message)
    if current is None or current.partition(DRIVE_LATE_LABEL)[0] != message.partition(DRIVE_LATE_LABEL)[0]:
        _post_drive_late(occurrence, message)


def _post_drive_late(occurrence: dict, message: str) -> None:
    """One inbox line per occurrence, only where `BRAINLAYER_BACKUP_ALARM_INBOX` is configured."""
    import platform

    from . import backup_deferral_alarm as deferral

    try:
        host = backup.resolve_machine_id()
    except (OSError, ValueError, RuntimeError) as exc:
        host = f"unknown ({type(exc).__name__})"

    def block() -> str:
        stamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %a %H:%M %Z")
        header = f"### brainlayer-backup -> @orc - {deferral.one_line(stamp)}"
        line = (
            f"BACKUP DRIVE LATE host={deferral.one_line(host)} ({deferral.one_line(platform.node())}) "
            f"occurrence={deferral.one_line(occurrence['due'])} {deferral.one_line(message, deferral.REASON_LIMIT)}"
        )
        return deferral.two_line_block(header, line)

    deferral.append_orc_block(block, host=host, label="backup Drive-late alarm")


def finish_snapshot(directory: Path, occurrence: dict, now: dt.datetime, code: int, reason: str | None) -> bool:
    """Keep pending if the child had no dated receipt, even if its exit status was zero."""
    proof = _refresh_proof(occurrence, now, closed=dt.datetime.fromisoformat(occurrence["due"]).date() < now.date())
    snapshot = proof["snapshot_created_at"]
    if snapshot:
        LOG.info("Scheduled backup snapshot verified: due=%s captured=%s", occurrence["due"], snapshot)
    else:
        proof["cause"] = _snapshot_failure(code, reason)
    _save(directory, proof)
    return snapshot is not None


def _snapshot_failure(code: int, reason: str | None) -> str:
    if reason == "disabled":
        return "The snapshot job was disabled"
    if reason == "supervisor-status-unavailable":
        return "The maintenance supervisor was unavailable"
    if reason == "maintenance-window":
        return "Too little time remained in the snapshot window"
    if code == 75:
        wait = active_alerts().get("backup-snapshot", "")
        if "lock held by another lane" in wait:
            return "The snapshot admission window expired while another lane held the heavy-work slot"
        return "The snapshot was deferred at admission"
    if code == 0:
        return "The snapshot exited without a verified receipt for its local date"
    return f"The snapshot stopped before confirmation (exit {code})"
