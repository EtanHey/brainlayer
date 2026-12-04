"""Reconcile the calendar's dated snapshot and offsite proofs under its custody."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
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


def _receipt_proof(day: dt.date, now: dt.datetime, *, closed: bool) -> tuple[str | None, bool]:
    db = backup.get_db_path()
    log = backup._backup_log_path(None, db_path=db)
    try:
        receipts = backup._read_backup_receipts(log, strict=True)
    except FileNotFoundError:
        return None, False
    cutoff = dt.datetime.combine(day + dt.timedelta(days=1), dt.time()).astimezone(dt.UTC) if closed else now
    staging = Path(os.environ.get("BRAINLAYER_BACKUP_STAGING_DIR", str(backup.DEFAULT_STAGING_DIR))).expanduser()
    dated = []
    for row in receipts:
        if row.get("db") != str(db) or not row.get("snapshot_created_at"):
            continue
        created = backup._snapshot_created_time(row)
        if created is None or backup.local_backup_date(created) != day:
            continue
        if closed and "recorded_at" not in row:
            # Legacy receipts date the snapshot, but cannot date Drive verification.
            row = row | {"recorded_at": created.isoformat(), "verified": False}
        try:
            recorded = dt.datetime.fromisoformat(row.get("recorded_at", row.get("attempted_at")))
        except (KeyError, TypeError, ValueError):
            continue
        if recorded.tzinfo is None or recorded > cutoff or (closed and recorded == cutoff):
            continue
        if not closed and row.get("local_verified") is True and not _local_archive_present(row, staging):
            # The backup already performed its integrity/hash check. A missing or
            # moved artifact cannot release today's reservation as a local copy.
            row = row | {"local_verified": False}
        dated.append(row)
    proof = backup_facts(dated)
    return (
        proof.local_verified_at.isoformat() if proof.local_verified_at else None,
        proof.offsite_verified_at is not None,
    )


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


def _refresh_proof(occurrence: dict, now: dt.datetime, *, closed: bool = False) -> dict:
    day = dt.datetime.fromisoformat(occurrence["due"]).date()
    snapshot, offsite = _receipt_proof(day, now, closed=closed)
    return occurrence | {
        "snapshot_created_at": snapshot or occurrence["snapshot_created_at"],
        "offsite_verified": offsite or occurrence["offsite_verified"],
    }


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


def reconcile(directory: Path, now: dt.datetime) -> dict | None:
    """Retire closed occurrences and return today's due occurrence, if enabled."""
    wall = now.replace(tzinfo=None)
    daily, changed_at = priority.schedule(Path.home())
    change_day = changed_at.astimezone().date() if changed_at is not None else None
    previous = priority.read_occurrence(directory)
    occurrence = previous
    outbox = directory / "backup-missed-delivery.json"
    try:
        pending = json.loads(priority._read_owned(outbox))
    except FileNotFoundError:
        pending = {}
    for day, message in pending.items():
        dt.date.fromisoformat(day)
        if not isinstance(message, str) or "\n" in message or "\r" in message:
            raise ValueError("Invalid missed backup delivery")
    if previous:
        due = dt.datetime.fromisoformat(previous["due"])
        while due.date() < wall.date():
            if change_day is not None and change_day <= due.date() and daily != due.time():
                occurrence = _new(dt.datetime.combine(due.date(), daily)) if daily is not None else {}
                _save(directory, occurrence)
                if not occurrence:
                    break
                due = dt.datetime.fromisoformat(occurrence["due"])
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
    _deliver_missed(outbox, pending)
    if daily is None:
        if occurrence:
            _save(directory, {})
        return None
    due = dt.datetime.combine(wall.date(), daily)
    if occurrence.get("due") != due.isoformat():
        occurrence = _new(due)
    if wall >= due and not occurrence["offsite_verified"]:
        occurrence = _refresh_proof(occurrence, now)
    if occurrence != priority.read_occurrence(directory):
        _save(directory, occurrence)
    return occurrence if wall >= due else None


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
