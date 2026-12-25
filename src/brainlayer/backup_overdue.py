"""How old the last verified backup is, and the one alarm for when it is too old.

The heavy-work gate can hold a backup back while the Mac is loaded. Its own window starts with the
process (or, on the M4, with the day's due time), so a job that keeps restarting could wait a day
while every single wait looked short. The age here comes from the backup log's own receipts, the
proof the health check reads, so neither a restart of the job nor of the Mac resets it.

Past `BRAINLAYER_BACKUP_OVERDUE_HOURS` the gate stops waiting for load and memory pressure and
raises `backup-overdue-deferral-alarm`. Disk space and another lane's lock are never waived; the
alarm then names what held the last try back, or why the last run failed.

An age that cannot be proven counts as overdue. A needless run costs a slow hour; a needless wait
costs the day's only copy. That covers no log, a log without a verified backup, a log that cannot
be read, receipts dated in the future, and receipts that name another Mac or none. The writer has
named the Mac since v1.5.30. A receipt that is no proof can still revoke one. This Mac's name is
looked up once per run; when it cannot be read, the alarm says that.

There is no state file: the alert record is the "already raised" mark, and the date it names tells
one overdue episode from the next. It clears once a newer verified backup is in the log.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import backup_deferral_alarm as deferral
from . import job_alerts

LOG = logging.getLogger(__name__)

HOURS_ENV = "BRAINLAYER_BACKUP_OVERDUE_HOURS"
# A daily job plus two hours of slack, and four hours before the health check calls the copy late.
DEFAULT_HOURS = 26.0
ALERT = deferral.OVERDUE_ALERT
ALARM_CODE = "BACKUP_OVERDUE"
_DATED = "Backup overdue: the last verified backup is from "
_NO_NAME = "this Mac's name could not be read"
_NOW_FREE = " Load and memory pressure no longer hold a run back."
_HELD = " The last try was held back: "
_FAILED = " The last run failed: "
# What a receipt that is no proof may still say about the copies of its snapshot.
_REVOKING = ("backup_log_provenance", "snapshot", "verification_error", "local_removed", "upload_state")

_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+\S+")
# From where an absolute path starts to its last slash. Folder names may hold spaces, so a second path
# in one clause is cut with the first: losing a word is better than showing half a folder name.
_FOLDERS = re.compile(r"(?:(?<![\w/~.])(?!(?<=:)//)|(?<=file:))~?/(?:[^\n'\":;,]*/)?")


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


def setting(name: str, default: float, *, zero_ok: bool = False) -> float:
    """A backup setting. A typo in one must not stop every backup, so it logs and uses the default."""
    raw = os.environ.get(name)
    if raw is None:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and (value > 0 or (zero_ok and value == 0)):
        return value
    LOG.warning("%s=%r is not a %s number; using %g", name, raw, "nonnegative" if zero_ok else "positive", default)
    return float(default)


def overdue_hours() -> float:
    return setting(HOURS_ENV, DEFAULT_HOURS)


@lru_cache(maxsize=1)
def _machine_ids(configured: str | None) -> frozenset[str]:
    """This Mac's names, looked up once per run so two reads cannot disagree. A failed lookup is not kept."""
    from . import backup_daily as backup

    return frozenset(backup._machine_ids(backup.resolve_machine_id()))


def new_run() -> None:
    _machine_ids.cache_clear()


def _evidence(row: Mapping[str, Any], *, db: str, machines: frozenset[str], now: datetime) -> dict[str, Any] | None:
    """The receipt as it counts for this Mac's database: whole, or only what it revokes, or not at all."""
    from .backup_daily import _snapshot_created_time
    from .health_verdict import _receipt_time

    machine = row["machine_id"] if isinstance(row.get("machine_id"), str) else None
    if row.get("db", db) != db or (machine is not None and machine not in machines):
        return None  # Another database's or another Mac's snapshot can share this one's path.
    at, created = _receipt_time(row), _snapshot_created_time(row)
    named = "db" in row and machine is not None
    if named and at is not None and at <= now and (created is None or created <= now):
        return dict(row)
    # Dates are set to say nothing: this one proves no backup and dates no other receipt's.
    revoking = {key: row[key] for key in _REVOKING if key in row}
    revoking |= {key: False for key in ("local_verified", "drive_md5_match") if row.get(key) is False}
    return revoking | {"attempted_at": now.isoformat(), "snapshot_created_at": None}


def read_age(*, db_path: Path | None = None, log_path: Path | None = None) -> Age:
    """The age of the newest verified copy of this database, local or on Drive."""
    from . import backup_daily as backup
    from .health_verdict import backup_facts

    now = _now()
    try:
        db = db_path or backup.get_db_path()
        rows = backup._read_backup_receipts(backup._backup_log_path(log_path, db_path=db))
        try:
            machines = _machine_ids(os.environ.get(backup.BACKUP_MACHINE_ID_ENV))
        except Exception as exc:
            return Age(None, f"{_NO_NAME} ({type(exc).__name__})", 0)
        counted = (_evidence(row, db=str(db), machines=machines, now=now) for row in rows)
        verified = backup_facts((row for row in counted if row is not None), as_of=now).local_verified_at
    except FileNotFoundError:
        return Age(None, "there is no backup log yet", 0)
    except Exception as exc:  # Any unreadable proof is no proof; see the module docstring.
        return Age(None, f"the backup log could not be read ({type(exc).__name__})", 0)
    if verified is None:
        return Age(None, "the backup log holds no verified backup of this Mac", 0)
    return Age(verified, None, overdue_hours() * 3600 - (now - verified).total_seconds())


def _head(age: Age) -> str:
    if age.verified_at is None:
        if (age.problem or "").startswith(_NO_NAME):
            return f"Backup overdue: {age.problem}, so no backup can be told to be its own."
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


def _clean(cause: str) -> str:
    """One bounded line that may leave this Mac: no secrets, and of a path only the last name."""
    from .backup_daily import _redact_upload_secrets
    from .pipeline.secret_scrub import scrub_secrets

    scrubbed = scrub_secrets(_redact_upload_secrets(cause))
    text = scrubbed.text
    for token in scrubbed.quarantine:  # Stored memories keep a token that only looks random; an alarm does not.
        if re.search(r"[0-9]", token.value):  # A long setting or error name has no digit, and is the cause.
            text = text.replace(token.value, "[REDACTED]")
    text = _BEARER.sub(r"\1 [REDACTED]", text)
    text = re.sub(re.escape(str(Path.home())) + r"(?![^\s'\":;,])", "~", text)  # Its last name is the user's.
    return deferral.one_line(_FOLDERS.sub("", text), deferral.REASON_LIMIT)


def _message(age: Age, cause: str | None, failed: bool, showing: str) -> str:
    if cause is None:
        # Why the last run failed stays true, and useful, while the next one runs.
        return showing if showing.startswith(_head(age) + _FAILED) else _head(age) + _NOW_FREE
    lead = _head(age) + (_FAILED if failed else _HELD)
    # A refusal repeats every few minutes with new numbers; each failure is its own news.
    if not failed and showing.startswith(lead) and _kind(showing.removeprefix(lead)) == _kind(cause):
        return showing
    return lead + cause


def raise_alarm(job_key: str, cause: str | None = None, *, failed: bool = False, keep_cause: bool = False) -> Age:
    """Show the alarm if the backup is overdue, and return the reading that decided it.

    `cause` is what held the run back, or why it `failed`; None when it goes ahead. `keep_cause` is
    for a caller that knows less than the gate did: a cause the gate already named stays.
    """
    cause = None if cause is None else _clean(cause)
    # The proof is read under the lock `clear_if_verified` takes, so a backup another process just
    # verified can never be followed by a late alarm about the one before it.
    with deferral.locked_state():
        age = read_age()
        if not age.overdue:
            return age
        showing = job_alerts.active_alerts().get(ALERT)
        named = age.verified_at.replace(microsecond=0) if age.verified_at else None
        same = showing is not None and _named(showing) == named
        named_by_gate = same and showing.startswith(_head(age) + _HELD)
        message = showing if keep_cause and named_by_gate else _message(age, cause, failed, showing if same else "")
        # Reported on every try: BrainBar treats an alert nobody has confirmed for a day as old.
        job_alerts.report(ALERT, message, replace_reason=True)
    if same:
        return age
    from .alarm import build_alarm, emit_alarm

    context = {"job": job_key, "last_verified": named.isoformat() if named else None, "cause": cause}
    emit_alarm(build_alarm(ALARM_CODE, message, context, severity="error"))
    deferral.append_orc_block(lambda: _orc_block(job_key, message), host="this Mac", label="backup overdue alarm")
    return age


def after_run(job_key: str, run_id: str, deferred: bool, problem: str) -> None:
    """Raise the alarm for a run that ended while the backup is overdue, whatever ended it.

    The error a failed run logged is named only when the receipt carries `run_id`: an upload or
    another Mac can write to the same log meanwhile. Without one, `problem` says how it ended.
    """
    if deferred:
        # The run's own alert says why. It can end before the gate's first try, or in the child.
        why = job_alerts.active_alerts().get(job_key, "the run was put off")
        raise_alarm(job_key, why, keep_cause=True)
        return
    from . import backup_daily as backup

    with suppress(OSError, ValueError, RuntimeError):  # The alarm itself says when the log cannot be read.
        db = backup.get_db_path()
        for row in backup._read_backup_receipts(backup._backup_log_path(None, db_path=db)):
            if row.get("run_id") == run_id:
                problem = str(row.get("error") or row.get("error_type") or problem)
    raise_alarm(job_key, problem, failed=True)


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
