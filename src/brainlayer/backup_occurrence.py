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
from .job_alerts import active_alerts, report
from .migration_journal import sync_directory

LOG = logging.getLogger(__name__)
INBOX_ENV = "BRAINLAYER_BACKUP_MISSED_INBOX"
ALERT = "backup-missed-day"
NO_ATTEMPT = "No scheduled snapshot attempt completed"


def _save(directory: Path, occurrence: dict) -> None:
    _atomic_write(priority.occurrence_path(directory), occurrence)
    sync_directory(directory)


def _legacy_closed_receipt(row: dict, created: dt.datetime, occurrence: dict) -> dict:
    if "recorded_at" in row:
        return row
    # Creation dates the bytes. An open-day observation can also date legacy
    # Drive proof for this snapshot, before any later revocation.
    observed = occurrence["offsite_verified"] and occurrence["snapshot_created_at"] == created.isoformat()
    return row | {"recorded_at": created.isoformat(), "verified": observed and row.get("verified") is True}


def _recorded_by(row: dict, cutoff: dt.datetime, *, closed: bool) -> bool:
    try:
        recorded = dt.datetime.fromisoformat(row.get("recorded_at", row.get("attempted_at")))
    except (TypeError, ValueError):
        return False
    if recorded.tzinfo is None:
        return False
    return recorded < cutoff if closed else recorded <= cutoff


def _proof_receipts(
    receipts: list[tuple[dt.datetime, dict]], occurrence: dict, now: dt.datetime, *, closed: bool
) -> list[dict]:
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    cutoff = dt.datetime.combine(day + dt.timedelta(days=1), dt.time()).astimezone(dt.UTC) if closed else now
    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    dated = []
    for created, row in receipts:
        if backup.local_backup_date(created) != day:
            continue
        if closed:
            row = _legacy_closed_receipt(row, created, occurrence)
        if not _recorded_by(row, cutoff, closed=closed):
            continue
        if not closed and row.get("local_verified") is True and not _local_archive_present(row, staging):
            # The backup already performed its integrity/hash check. A missing or
            # moved artifact cannot release today's reservation as a local copy.
            row = row | {"local_verified": False}
        dated.append(row)
    return dated


def _refresh_proof(occurrence: dict, now: dt.datetime, *, closed: bool = False) -> dict:
    db = backup.get_db_path()
    try:
        receipts = backup.read_dated_backup_receipts(db)
    except FileNotFoundError:
        return occurrence
    dated = _proof_receipts(receipts, occurrence, now, closed=closed)
    if not dated:
        return occurrence
    proof = backup_facts(dated)
    return occurrence | {
        "snapshot_created_at": proof.local_verified_at.isoformat() if proof.local_verified_at else None,
        "offsite_verified": proof.offsite_verified_at is not None,
    }


def _local_archive_present(row: dict, staging: Path) -> bool:
    try:
        path = Path(row["snapshot"])
        artifact = row["local_artifact"]
        info = path.lstat()
        return (
            path.parent.resolve() == staging.resolve()
            and stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_size == artifact["size"]
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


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
                return
            if line == expected:
                os.write(fd, b"\n")
                os.fsync(fd)
                return
        end = os.lseek(fd, 0, os.SEEK_END)
        prefix = b"\n" if end and os.pread(fd, 1, end - 1) != b"\n" else b""
        row = prefix + expected + b"\n"
        if os.write(fd, row) != len(row):
            raise OSError("Incomplete backup missed-day inbox write")
        os.fsync(fd)


def _missed_message(occurrence: dict) -> str:
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    snapshot = occurrence["snapshot_created_at"]
    if snapshot:
        captured = dt.datetime.fromisoformat(snapshot).astimezone().isoformat(timespec="seconds")
        details = f"Snapshot verified (captured {captured}). Drive verification was not confirmed by midnight."
    else:
        details = f"{occurrence['cause']}. Snapshot unconfirmed. Drive verification unconfirmed."
    return f"{day} database backup missed. {details}"


def _deliver_missed(path: Path, pending: dict[str, str]) -> None:
    if not pending:
        return
    newest = pending[max(pending)]
    current = active_alerts().get(ALERT, "")
    # The single BrainBar row shows the most recent episode, even if an older
    # inbox delivery is retried after the newest one already landed.
    visible = True
    if current < newest:
        try:
            report(ALERT, newest, replace_reason=True)
        except OSError as exc:
            LOG.warning("Missed backup BrainBar delivery deferred: %s", type(exc).__name__)
            visible = False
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
        return
    if visible:
        _atomic_write(path, {})
        sync_directory(path.parent)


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


def _roll_over(
    outbox: Path,
    pending: dict[str, str],
    occurrence: dict,
    now: dt.datetime,
    daily: dt.time | None,
    change_day: dt.date | None,
) -> dict:
    if not occurrence:
        return occurrence
    directory = outbox.parent
    due = dt.datetime.fromisoformat(occurrence["due"])
    while due.date() < now.date():
        if change_day is not None and change_day <= due.date() and daily != due.time():
            if daily is None:
                _save(directory, {})
                return {}
            due = dt.datetime.combine(due.date(), daily)
            occurrence = _new(due)
            _save(directory, occurrence)
        try:
            closed = _refresh_proof(occurrence, now, closed=True)
        except (OSError, backup.BackupReceiptUnreadableError):
            # The day closed without independently readable receipt evidence.
            closed = occurrence | {"cause": "The backup receipt journal was unavailable at rollover"}
        if not closed["offsite_verified"]:
            pending.setdefault(due.date().isoformat(), _missed_message(closed))
            _atomic_write(outbox, pending)
            sync_directory(directory)
        due += dt.timedelta(days=1)
        occurrence = _new(due)
        # Advance only after the closed day's alert has entered the durable outbox.
        _save(directory, occurrence)
    return occurrence


def _schedule_today(directory: Path, occurrence: dict, now: dt.datetime, daily: dt.time | None) -> dict | None:
    if daily is None:
        if occurrence:
            _save(directory, {})
        return None
    wall = now.replace(tzinfo=None)
    due = dt.datetime.combine(wall.date(), daily)
    if occurrence.get("due") != due.isoformat():
        occurrence = _new(due)
    if wall >= due:
        occurrence = _refresh_proof(occurrence, now)
    if occurrence != priority.read_occurrence(directory):
        _save(directory, occurrence)
    return occurrence if wall >= due else None


def reconcile(directory: Path, now: dt.datetime) -> dict | None:
    """Retire closed occurrences and return today's due occurrence, if enabled."""
    daily, changed_at = priority.schedule(Path.home())
    change_day = changed_at.astimezone().date() if changed_at is not None else None
    occurrence = priority.read_occurrence(directory)
    outbox = directory / "backup-missed-delivery.json"
    pending = _read_outbox(outbox)
    occurrence = _roll_over(outbox, pending, occurrence, now, daily, change_day)
    _deliver_missed(outbox, pending)
    return _schedule_today(directory, occurrence, now, daily)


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
