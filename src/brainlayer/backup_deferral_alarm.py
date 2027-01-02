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
import re
import stat
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import job_alerts

LOG = logging.getLogger(__name__)

STATE_ENV = "BRAINLAYER_BACKUP_DEFERRAL_STATE_PATH"
COUNT_ENV = "BRAINLAYER_BACKUP_DEFERRAL_ALARM_COUNT"
HOURS_ENV = "BRAINLAYER_BACKUP_DEFERRAL_ALARM_HOURS"
INBOX_ENV = "BRAINLAYER_BACKUP_ALARM_INBOX"
# At 15 s per check, 144 deferrals means 36 minutes on either Mac. Scheduled M1
# snapshots use only elapsed time by default, so faster checks never shorten the
# six-hour wait. An explicit count still applies alongside the clock on both Macs.
DEFAULT_COUNT = 144
DEFAULT_HOURS = 6.0
ALARM_CODE = "BACKUP_DEFERRAL_ESCALATED"
ALARM_SUFFIX = "-deferral-alarm"
# `backup_overdue`'s alarm. It shares the suffix so BrainBar shows it as red; its life follows the
# verified backup, never a gate occurrence, so `sweep` leaves it alone.
OVERDUE_ALERT = "backup-overdue" + ALARM_SUFFIX
PHASE_LABELS = {"snapshot": "database snapshot", "upload": "Drive upload", "all": "database backup"}


def alert_key(job_key: str) -> str:
    return f"{job_key}{ALARM_SUFFIX}"


def is_alarm_key(key: str) -> bool:
    return key.startswith("backup") and key.endswith(ALARM_SUFFIX)


def state_path(alert_file: Path | None = None) -> Path:
    configured = os.environ.get(STATE_ENV)
    if configured:
        return Path(configured).expanduser()
    return (alert_file or job_alerts.alert_path()).with_name("backup-deferral-escalation.json")


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f  ]+")
FIELD_LIMIT = 120
REASON_LIMIT = 300
BLOCK_LIMIT = 1024


def one_line(value: object, limit: int = FIELD_LIMIT) -> str:
    """One line, bounded: every control or line-separator run becomes a single space."""
    text = " ".join(_CONTROL.sub(" ", str(value)).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _entry_for(state: dict, job_key: str, occurrence: str, now: float) -> tuple[dict | None, dict]:
    """(previous row, row to count into). A corrupt row for this occurrence is repaired, never fatal."""
    entry = state.get(job_key)
    if not isinstance(entry, dict) or entry.get("occurrence") != occurrence or _wait_idle(entry, now):
        fresh = {"occurrence": occurrence, "first_deferred_at": now, "count": 0, "escalated_at": None}
        return (entry if isinstance(entry, dict) else None), fresh
    first, escalated, count = (
        _number(entry.get("first_deferred_at")),
        entry.get("escalated_at"),
        entry.get("count"),
    )
    valid_count = isinstance(count, int) and not isinstance(count, bool) and count >= 0
    valid_escalated = escalated is None or _number(escalated) is not None
    if first is not None and valid_count and valid_escalated:
        return None, entry
    LOG.warning(
        "backup deferral state row for %s is corrupt (first_deferred_at=%r count=%r escalated_at=%r); "
        "keeping what is readable and counting afresh",
        job_key,
        entry.get("first_deferred_at"),
        count,
        escalated,
    )
    repaired = {
        "occurrence": occurrence,
        "first_deferred_at": first if first is not None else now,
        "count": count if valid_count else 0,
        "escalated_at": escalated if valid_escalated else None,
    }
    return None, repaired


def thresholds() -> tuple[int, float]:
    count = int(os.environ.get(COUNT_ENV, DEFAULT_COUNT))
    hours = float(os.environ.get(HOURS_ENV, DEFAULT_HOURS))
    if count < 1 or not math.isfinite(hours) or hours <= 0:
        raise ValueError(f"{COUNT_ENV} must be >= 1 and {HOURS_ENV} finite and positive")
    return count, hours


UNDATED = "wait"


def occurrence_id(job_key: str, phase: str, due: str | None) -> str:
    """The calendar's dated occurrence when it names one, else the job's one undated deferral wait.

    An undated wait carries no day: local midnight is not the wait ending. It ends on admission,
    or once nothing has deferred for the alarm's own hours window (`_wait_idle`).
    """
    return f"{job_key}:{phase}:{due or UNDATED}"


def _wait_idle(entry: dict, now: float) -> bool:
    """An undated wait nobody has deferred for as long as the hours threshold is over."""
    if not str(entry.get("occurrence", "")).endswith(f":{UNDATED}"):
        return False
    last = _number(entry.get("last_deferred_at"))
    if last is None:
        last = _number(entry.get("first_deferred_at"))
    return last is not None and now - last >= thresholds()[1] * 3600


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


def locked_state(alert_file: Path | None = None):
    """The one lock every backup alarm is raised and cleared under."""
    return _locked(state_path(alert_file))


def _read_known(path: Path) -> dict | None:
    """The state, {} when there is none yet, or None when it exists but cannot be read."""
    import json

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read(path: Path) -> dict:
    state = _read_known(path)
    if state is None:
        # Unknown history restarts the count; it never suppresses a later alarm.
        LOG.warning("backup deferral state unreadable; counting this occurrence afresh")
        return {}
    return state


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
        f"heavy-work gate since {since}; last cause: {one_line(entry['last_reason'], REASON_LIMIT)}"
    )


def record_deferral(job_key: str, occurrence: str, reason: str, *, host: str) -> bool:
    """Count one deferral; raise the alarm on the crossing. Return true only when it fires."""
    count_limit, hours_limit = thresholds()
    scheduled_m1 = host == "m1" and job_key == "backup-snapshot" and not occurrence.endswith(f":{UNDATED}")
    use_count = not scheduled_m1 or COUNT_ENV in os.environ
    path = state_path()
    phase = occurrence.split(":", 2)[1]
    with _locked(path):
        state = _read(path)
        now = _wall()
        previous, entry = _entry_for(state, job_key, occurrence, now)
        if previous is not None and previous.get("escalated_at") is not None:
            job_alerts.report(alert_key(job_key), None)  # The old occurrence ended unrun.
        entry["count"] += 1
        entry["last_reason"] = reason
        entry["last_deferred_at"] = now
        fire = entry.get("escalated_at") is None and (
            (use_count and entry["count"] >= count_limit)
            or now - float(entry["first_deferred_at"]) >= hours_limit * 3600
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


def clear(job_key: str, *, unless: Callable[[], bool] = lambda: False) -> bool:
    """Forget the occurrence's deferrals and clear its alarm; true when an alarm was showing.

    `unless` is asked once the lock is held: a wait for it can outlast the caller's deadline, and
    then the occurrence is still waiting and keeps its count.
    """
    path = state_path()
    with _locked(path):
        if unless():
            return False
        state = _read(path)
        if state.pop(job_key, None) is not None:
            _write(path, state)
        # Cleared even without a state row: a lost state file must not strand a live alarm.
        return job_alerts.report(alert_key(job_key), None)


def _occurrence_ended(entry: dict, now: datetime) -> bool:
    """True once nothing is left to wait for: the dated occurrence is past, moved or disabled.

    An occurrence the calendar dated is revalidated against the live schedule; one that cannot be
    revalidated (an unreadable schedule) is kept, never guessed away. An undated wait ends when it
    goes idle; a day-keyed row written before undated waits existed ends with its day. An
    unparseable key cannot describe a current wait.
    """
    occurrence = entry.get("occurrence")
    parts = occurrence.split(":", 2) if isinstance(occurrence, str) else []
    if len(parts) != 3:
        return True
    token = parts[2]
    if token == UNDATED:
        return _wait_idle(entry, now.timestamp())
    if "T" not in token:
        try:
            return datetime.fromisoformat(token).date() < now.date()
        except ValueError:
            return True
    from . import backup_heavy_gate as gate

    try:
        gate._check_scheduled_due(token)
    except gate.BackupOccurrenceEnded:
        return True
    except gate.BackupGateDeferred:
        return False
    return False


def sweep(*, alert_file: Path | None = None, now: datetime | None = None) -> list[str]:
    """Clear alarms whose occurrence ended without another gate run; return the cleared keys.

    The health check calls this every tick, so an alarm never outlives its occurrence just
    because no later gate process came along to clear it (the schedule was disabled, the day
    ended, the calendar stopped retrying). An alarm with no state row at all is cleared too:
    nothing shows it is current.
    """
    now = now or datetime.now()
    path = state_path(alert_file)
    cleared = []
    # Read, decide and clear under the one lock `record_deferral` escalates under: a gate cannot
    # raise a new occurrence's alarm between this decision and its clear.
    with _locked(path):
        state = _read_known(path)
        if state is None:
            message = f"backup deferral state unreadable at {path}; no alarm cleared"
            LOG.warning(message)
            raise RuntimeError(message)  # The health check reports it as a warning issue.
        live = set()
        for job_key, entry in list(state.items()):
            if isinstance(entry, dict) and not _occurrence_ended(entry, now):
                live.add(job_key)
                continue
            state.pop(job_key)
            cleared.append(alert_key(job_key))
        for key in job_alerts.active_alerts(alert_file):
            if key == OVERDUE_ALERT:
                continue
            if is_alarm_key(key) and key.removesuffix(ALARM_SUFFIX) not in live and key not in cleared:
                cleared.append(key)
        if cleared:
            _write(path, state)
        for key in cleared:
            if job_alerts.report(key, None, path=alert_file):
                LOG.warning("backup deferral alarm %s cleared: its occurrence ended without a gate run", key)
    return cleared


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


def _bytes_capped(text: str, limit: int) -> str:
    """At most `limit` UTF-8 bytes, cut on a codepoint boundary, with an ellipsis when cut."""
    encoded = text.encode()
    if len(encoded) <= limit:
        return text
    return encoded[: limit - len("…".encode())].decode(errors="ignore") + "…"


def orc_block(host: str, job_key: str, entry: dict) -> str:
    """Exactly a header line and one body line: no field can add a line or grow it unbounded."""
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %a %H:%M %Z")
    since = _local(entry["first_deferred_at"]).isoformat(timespec="seconds")
    header = f"### brainlayer-backup -> @orc - {one_line(stamp)}"
    line = (
        f"BACKUP ALARM host={one_line(host)} ({one_line(platform.node())}) job={one_line(job_key)} "
        f"occurrence={one_line(entry['occurrence'])} since={one_line(since)} deferrals={one_line(entry['count'])} "
        f"last_reason={one_line(entry['last_reason'], REASON_LIMIT)}"
    )
    return two_line_block(header, line)


def post_to_orc(host: str, job_key: str, entry: dict) -> bool:
    """Append one `@orc` block to an existing inbox; never create, truncate or rewrite it.

    Fail soft: a missing or unsafe inbox is logged and the alarm already raised stands.
    """
    return append_orc_block(lambda: orc_block(host, job_key, entry), host=host, label="backup deferral alarm")


def two_line_block(header: str, line: str) -> str:
    """A header and one body line, bounded: no field can add a line or grow it past BLOCK_LIMIT."""
    line = _bytes_capped(line, BLOCK_LIMIT - len(header.encode()) - 3)
    block = f"\n{header}\n{line}\n"
    if block.strip("\n").count("\n") != 1 or len(block.encode()) > BLOCK_LIMIT:  # Unreachable by construction.
        raise ValueError("orc inbox block must be exactly two bounded lines")
    return block


def append_orc_block(build, *, host: str, label: str) -> bool:
    """Append `build()` to the configured inbox (`INBOX_ENV`); never a default path. Fail soft."""
    try:
        path = inbox_path()
    except RuntimeError as exc:  # An unreadable env file; the alarm already raised stands.
        LOG.warning("%s: orc inbox setting unreadable: %s", label, exc)
        return False
    if path is None:
        LOG.warning("%s: %s is not set on host %s; no orc inbox line", label, INBOX_ENV, host)
        return False
    body = build().encode()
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
        LOG.warning("%s: orc inbox delivery failed (%s): %s", label, type(exc).__name__, path)
        return False
    return True
