"""How old the last verified backup is, and the one alarm for when it is too old.

The heavy-work gate can hold a backup back while the Mac is loaded. Its own window starts with the
process (or, on the M4, with the day's due time), so a job that keeps restarting could wait a day
while every single wait looked short. The age here comes from the backup log's own receipts, the
proof the health check reads, so neither a restart of the job nor of the Mac resets it.

Past `BRAINLAYER_BACKUP_OVERDUE_HOURS` the gate stops waiting for load and memory pressure and
raises `backup-overdue-deferral-alarm`. Disk space and another lane's lock are never waived; the
alarm then names what the run still waits for.

An age that cannot be proven counts as overdue. A needless run costs a slow hour; a needless wait
costs the day's only copy. That covers no log, a log without a verified backup, a log that cannot
be read, and receipts dated in the future.

There is no state file: the alert record is the "already raised" mark, and the date it names tells
one overdue episode from the next. It clears once a newer verified backup is in the log.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import backup_deferral_alarm as deferral
from . import job_alerts

LOG = logging.getLogger(__name__)

HOURS_ENV = "BRAINLAYER_BACKUP_OVERDUE_HOURS"
# A daily job plus two hours of slack, and four hours before the health check calls the copy late.
DEFAULT_HOURS = 26.0
ALERT = deferral.OVERDUE_ALERT
ALARM_CODE = "BACKUP_OVERDUE"
_DATED = "Backup overdue: the last verified backup is from "
_NOW_FREE = " Load and memory pressure no longer hold a run back."
_WAITING = " A run is still waiting: "


@dataclass(frozen=True)
class Age:
    verified_at: datetime | None  # None: no receipt proves a verified backup.
    problem: str | None
    seconds_left: float  # Until overdue; zero or less once it is.

    @property
    def overdue(self) -> bool:
        return self.seconds_left <= 0


def _now() -> datetime:
    return datetime.now(UTC)


def overdue_hours() -> float:
    raw = os.environ.get(HOURS_ENV)
    if raw is None:
        return DEFAULT_HOURS
    try:
        hours = float(raw)
    except ValueError:
        hours = 0.0
    if not math.isfinite(hours) or hours <= 0:
        # A typo here must not switch the protection off, nor stop the backup.
        LOG.warning("%s=%r is not a positive number of hours; using %g", HOURS_ENV, raw, DEFAULT_HOURS)
        return DEFAULT_HOURS
    return hours


def read_age(*, db_path: Path | None = None, log_path: Path | None = None) -> Age:
    """The age of the newest verified copy of this database, local or on Drive."""
    from . import backup_daily as backup
    from .health_verdict import backup_facts

    now = _now()
    try:
        db = db_path or backup.get_db_path()
        receipts = [
            row
            for row in backup._read_backup_receipts(backup._backup_log_path(log_path, db_path=db))
            if row.get("db") == str(db)
            and not ((created := backup._snapshot_created_time(row)) is not None and created > now)
        ]
        verified = backup_facts(receipts, as_of=now).local_verified_at
    except FileNotFoundError:
        return Age(None, "there is no backup log yet", 0)
    except Exception as exc:  # Any unreadable proof is no proof; see the module docstring.
        return Age(None, f"the backup log could not be read ({type(exc).__name__})", 0)
    if verified is None:
        return Age(None, "the backup log holds no verified backup", 0)
    return Age(verified, None, overdue_hours() * 3600 - (now - verified).total_seconds())


def _head(age: Age) -> str:
    if age.verified_at is None:
        return f"Backup overdue: no verified backup is on record; {age.problem}."
    stamp = age.verified_at.astimezone().isoformat(timespec="seconds")
    return f"{_DATED}{stamp}, more than {overdue_hours():g} h ago."


def _named(message: str) -> datetime | None:
    """The verified backup a showing alarm names; None when it named none."""
    if not message.startswith(_DATED):
        return None
    try:
        return datetime.fromisoformat(message.removeprefix(_DATED).partition(",")[0])
    except ValueError:
        return None


def _kind(cause: str) -> str:
    """A cause without its numbers and details, so a retry's new measurement is not a new message."""
    return re.split(r"[0-9:;,(]", cause, maxsplit=1)[0].strip()


def _message(age: Age, cause: str | None, showing: str) -> str:
    if cause is None:
        return _head(age) + _NOW_FREE
    before, separator, shown = showing.partition(_WAITING)
    if separator and before == _head(age) and _kind(shown) == _kind(cause):
        return showing
    return _head(age) + _WAITING + deferral.one_line(cause, deferral.REASON_LIMIT)


def raise_alarm(job_key: str, cause: str | None = None, *, keep_cause: bool = False) -> bool:
    """Show the alarm while the backup is overdue; return true only when an episode starts.

    `cause` is what the run still waits for, None when it goes ahead. `keep_cause` leaves the text
    of an alarm that already shows alone, for a caller that knows less than the gate did.
    """
    # The proof is read again under the lock `clear_if_verified` takes, so a backup another process
    # just verified can never be followed by a late alarm about the one before it.
    with deferral.locked_state():
        age = read_age()
        if not age.overdue:
            return False
        showing = job_alerts.active_alerts().get(ALERT)
        named = age.verified_at.replace(microsecond=0) if age.verified_at else None
        same = showing is not None and _named(showing) == named
        message = showing if same and keep_cause else _message(age, cause, showing if same else "")
        # Reported on every try: BrainBar treats an alert nobody has confirmed for a day as old.
        job_alerts.report(ALERT, message, replace_reason=True)
    if same:
        return False
    from .alarm import build_alarm, emit_alarm

    context = {"job": job_key, "last_verified": named.isoformat() if named else None, "waiting_for": cause}
    emit_alarm(build_alarm(ALARM_CODE, message, context, severity="error"))
    deferral.append_orc_block(lambda: _orc_block(job_key, message), host="this Mac", label="backup overdue alarm")
    return True


def _orc_block(job_key: str, message: str) -> str:
    import platform

    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %a %H:%M %Z")
    return deferral.two_line_block(
        f"### brainlayer-backup -> @orc - {deferral.one_line(stamp)}",
        f"BACKUP OVERDUE host={deferral.one_line(platform.node())} job={deferral.one_line(job_key)} "
        f"{deferral.one_line(message, 2 * deferral.REASON_LIMIT)}",
    )


def clear_if_verified(
    *, alert_file: Path | None = None, db_path: Path | None = None, log_path: Path | None = None
) -> bool:
    """Clear the alarm once a verified backup newer than the one it names is in the log."""
    with deferral.locked_state(alert_file):
        showing = job_alerts.active_alerts(alert_file).get(ALERT)
        if showing is None:
            return False
        age = read_age(db_path=db_path, log_path=log_path)
        if age.overdue or age.verified_at is None:
            return False
        named = _named(showing)
        if named is not None and age.verified_at.replace(microsecond=0) <= named:
            return False  # Only a looser hours setting in this process, not a new backup.
        return job_alerts.report(ALERT, None, path=alert_file)
