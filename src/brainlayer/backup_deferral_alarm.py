"""Escalate a backup occurrence that keeps deferring into one persistent alarm.

The heavy-work gate reports each deferral as a quiet "Backup waiting" job alert. On the M4 the
calendar retries a due snapshot in a fresh process every few minutes, so each process starts its
own "since" clock and the quiet line never looks old (7-10 Dec 2026: 879 deferrals behind a dead
heavy-slot holder, BrainBar still saying "waiting ... since <five minutes ago>").

This module keeps the count and the first deferral time per occurrence in a small state file, so
the escalation survives process restarts. Once an occurrence has deferred `ALARM_COUNT` times or
waited `ALARM_HOURS` since its first deferral, it raises ONE alarm: a `<job>-deferral-alarm` job
alert that BrainBar and the health check render at alarm level, the loud `alarm.emit_alarm` path,
and one line addressed to @orc in the fleet inbox. Admission, or the occurrence ending, clears it.
"""

from __future__ import annotations

import fcntl
import logging
import math
import os
import platform
import stat
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import job_alerts

LOG = logging.getLogger(__name__)

STATE_ENV = "BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH"
COUNT_ENV = "BRAINLAYER_BACKUP_DEFERRAL_ALARM_COUNT"
HOURS_ENV = "BRAINLAYER_BACKUP_DEFERRAL_ALARM_HOURS"
INBOX_ENV = "BRAINLAYER_BACKUP_ALARM_INBOX"
# 144 deferrals: 36 min of the 15 s retry a due M4 snapshot uses inside one process (a storm a
# 10-20 min heavy job never reaches), ~12 h of the one-deferral-per-5-min recovery ticks, 24 h at
# the default 600 s retry. The 6 h clock fires first in the two slow cadences.
DEFAULT_COUNT = 144
DEFAULT_HOURS = 6.0
ALARM_CODE = "BACKUP_DEFERRAL_ESCALATED"
ALARM_SUFFIX = "-deferral-alarm"
PHASE_LABELS = {"snapshot": "database snapshot", "upload": "Drive upload", "all": "database backup"}


def alert_key(job_key: str) -> str:
    return f"{job_key}{ALARM_SUFFIX}"


def is_alarm_key(key: str) -> bool:
    return key.startswith("backup") and key.endswith(ALARM_SUFFIX)


def state_path() -> Path:
    configured = os.environ.get(STATE_ENV)
    if configured:
        return Path(configured).expanduser()
    return job_alerts.alert_path().with_name("backup-deferral-escalation.json")


def thresholds() -> tuple[int, float]:
    count = int(os.environ.get(COUNT_ENV, DEFAULT_COUNT))
    hours = float(os.environ.get(HOURS_ENV, DEFAULT_HOURS))
    if count < 1 or not math.isfinite(hours) or hours <= 0:
        raise ValueError(f"{COUNT_ENV} must be >= 1 and {HOURS_ENV} finite and positive")
    return count, hours


def occurrence_id(job_key: str, phase: str, due: str | None, started: datetime) -> str:
    """The calendar's dated occurrence when it names one, else this local day."""
    return f"{job_key}:{phase}:{due or started.date().isoformat()}"


def _wall() -> float:
    return time.time()


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _read(path: Path) -> dict:
    import json

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        # Unknown history restarts the count; it never suppresses a later alarm.
        LOG.warning("backup deferral state unreadable (%s); counting this occurrence afresh", type(exc).__name__)
        return {}
    return value if isinstance(value, dict) else {}


def _write(path: Path, state: dict) -> None:
    from .drive_credentials import _atomic_write

    _atomic_write(path, state)


def _local(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch).astimezone()


def _message(job_key: str, phase: str, entry: dict, now: float) -> str:
    hours = (now - entry["first_deferred_at"]) / 3600
    since = _local(entry["first_deferred_at"]).isoformat(timespec="seconds")
    label = PHASE_LABELS.get(phase, f"{job_key} backup")
    return (
        f"Backup alarm: the {label} has deferred {entry['count']} times over {hours:.1f} h behind the "
        f"heavy-work gate since {since}; last cause: {entry['last_reason']}"
    )


def record_deferral(job_key: str, occurrence: str, reason: str, *, host: str) -> bool:
    """Count one deferral; raise the alarm on the crossing. Return true only when it fires."""
    count_limit, hours_limit = thresholds()
    path = state_path()
    phase = occurrence.split(":", 2)[1]
    with _locked(path):
        state = _read(path)
        entry = state.get(job_key)
        now = _wall()
        if not isinstance(entry, dict) or entry.get("occurrence") != occurrence:
            if isinstance(entry, dict) and entry.get("escalated_at") is not None:
                job_alerts.report(alert_key(job_key), None)  # The old occurrence ended unrun.
            entry = {"occurrence": occurrence, "first_deferred_at": now, "count": 0, "escalated_at": None}
        entry["count"] = int(entry.get("count", 0)) + 1
        entry["last_reason"] = reason
        entry["last_deferred_at"] = now
        fire = entry.get("escalated_at") is None and (
            entry["count"] >= count_limit or now - float(entry["first_deferred_at"]) >= hours_limit * 3600
        )
        message = _message(job_key, phase, entry, now) if fire else None
        if fire:
            # Visible first: if this write fails, nothing is marked and the next deferral retries.
            job_alerts.report(alert_key(job_key), message, replace_reason=True)
            entry["escalated_at"] = now
        state[job_key] = entry
        _write(path, state)
    if not fire:
        return False
    from .alarm import build_alarm, emit_alarm

    context = {
        "host": host,
        "job": job_key,
        "occurrence": occurrence,
        "deferrals": entry["count"],
        "first_deferred_at": _local(entry["first_deferred_at"]).isoformat(timespec="seconds"),
        "last_reason": reason,
    }
    emit_alarm(build_alarm(ALARM_CODE, message, context, severity="error"))
    post_to_orc(host, job_key, entry)
    return True


def clear(job_key: str) -> bool:
    """Forget the occurrence's deferrals and clear its alarm; true when an alarm was showing."""
    path = state_path()
    with _locked(path):
        state = _read(path)
        if state.pop(job_key, None) is not None:
            _write(path, state)
        # Cleared even without a state row: a lost state file must not strand a live alarm.
        return job_alerts.report(alert_key(job_key), None)


def inbox_path() -> Path | None:
    """The process environment, else the BrainLayer env file (per Mac); empty disables delivery.

    The fleet inbox lives in a private repository, so its path is per-machine configuration and
    never a default written into this public one.
    """
    from .config import configured_brainlayer_env_value, get_user_env_path

    configured = os.environ.get(INBOX_ENV)
    if configured is None:
        env_file = Path(os.environ.get("BRAINLAYER_ENV_FILE", get_user_env_path()))
        configured = configured_brainlayer_env_value(INBOX_ENV, env_file)
    return Path(configured).expanduser() if configured else None


def post_to_orc(host: str, job_key: str, entry: dict) -> bool:
    """Append one `@orc` block to an existing inbox; never create, truncate or rewrite it.

    Fail soft: a missing or unsafe inbox is logged and the alarm already raised stands.
    """
    try:
        path = inbox_path()
    except RuntimeError as exc:  # An unreadable env file; the alarm already raised stands.
        LOG.warning("backup deferral alarm: orc inbox setting unreadable: %s", exc)
        return False
    if path is None:
        LOG.warning("backup deferral alarm: %s is not set on host %s; no orc inbox line", INBOX_ENV, host)
        return False
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %a %H:%M %Z")
    since = _local(entry["first_deferred_at"]).isoformat(timespec="seconds")
    body = (
        f"\n### brainlayer-backup -> @orc - {stamp}\n"
        f"BACKUP ALARM host={host} ({platform.node()}) job={job_key} occurrence={entry['occurrence']} "
        f"since={since} deferrals={entry['count']} last_reason={entry['last_reason']}\n"
    ).encode()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("orc inbox is not a regular file")
            while body:
                written = os.write(fd, body)
                if not written:
                    raise OSError("incomplete orc inbox write")
                body = body[written:]
        finally:
            os.close(fd)
    except OSError as exc:
        LOG.warning("backup deferral alarm: orc inbox delivery failed (%s): %s", type(exc).__name__, path)
        return False
    return True
