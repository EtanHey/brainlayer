"""Read daily wall-clock triggers from the loaded launchd service."""

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

from .launcher_policy_reconcile import validate_calendar_interval


def loaded_calendar(text, *, dispatcher=None):
    """Return a single daily trigger or None for a loaded, trigger-free agent."""
    lines = text.splitlines()
    if (
        not lines
        or not lines[0].endswith(" = {")
        or lines[-1] != "}"
        or not any(line.startswith("\tstate = ") for line in lines)
    ):
        raise RuntimeError("The loaded maintenance schedule could not be read.")
    if dispatcher and "\trun interval = 60 seconds" in lines:
        lines.remove("\trun interval = 60 seconds")
        periodic = True
    else:
        periodic = False
    if any(
        line.startswith(("\trun interval = ", "\tsockets = ", "\tendpoints = "))
        or line.startswith("\tproperties = ")
        and {"runatload", "keepalive", "startonmount"}.intersection(line.split(" = ", 1)[1].split(" | "))
        for line in lines
    ):
        raise ValueError("Maintenance has an activation trigger that Schedule cannot edit.")
    body = _calendar_trigger(lines)
    daily = None if body is None else _descriptor_time(body)
    if dispatcher:
        # Confirm the loaded command and its actual --state-dir, even when
        # the database trigger is Off and the shared minute tick remains.
        try:
            start = lines.index("\targuments = {") + 1
            end = lines.index("\t}", start)
            args = [line.removeprefix("\t\t") for line in lines[start:end]]
        except ValueError:
            args = []
        if not periodic or args[-len(dispatcher) :] != dispatcher:
            raise ValueError("Launchd does not report the installed per-job dispatcher.")
    return daily


def _calendar_trigger(lines):
    if "\tevent triggers = {" not in lines:
        if "\tevent channels = {" in lines:
            raise ValueError("Maintenance has an activation trigger that Schedule cannot edit.")
        return None
    body = lines[lines.index("\tevent triggers = {") + 1 :]
    try:
        body = body[: body.index("\t}")]
    except ValueError:
        raise RuntimeError("The loaded maintenance triggers could not be read.") from None
    if sum(line.startswith("\t\t") and not line.startswith("\t\t\t") and line.endswith(" => {") for line in body) != 1:
        raise ValueError("Maintenance must have exactly one trigger for Schedule to edit it.")
    if body.count("\t\t\tstream = com.apple.launchd.calendarinterval") != 1:
        raise ValueError("Maintenance must have a daily calendar trigger for Schedule to edit it.")
    return body


def _descriptor_time(body):
    try:
        start = body.index("\t\t\tdescriptor = {") + 1
        end = body.index("\t\t\t}", start)
    except ValueError:
        raise RuntimeError("The loaded maintenance calendar could not be read.") from None
    entry = {}
    for line in body[start:end]:
        match = re.fullmatch(r'\t{4}"([A-Za-z]+)" => ([0-9]+)', line)
        if not match or match[1] in entry:
            raise RuntimeError("The loaded maintenance calendar could not be read.")
        entry[match[1]] = int(match[2])
    try:
        validate_calendar_interval(entry)
    except ValueError:
        raise ValueError("Maintenance must have a daily hour and minute for Schedule to edit it.") from None
    return dt.time(entry["Hour"], entry["Minute"])


def local_now():
    # datetime.astimezone() on its own gives a fixed offset. Read the machine zone
    # rules so the next occurrence can cross a daylight-saving boundary.
    with Path("/etc/localtime").open("rb") as stream:
        return dt.datetime.now(ZoneInfo.from_file(stream))


def next_occurrence(time, now):
    """Compute the next existing local wall time, including either fold of a repeated hour."""
    current = now.astimezone(dt.UTC)
    for offset in range(3):
        wall_time = dt.datetime.combine(now.date() + dt.timedelta(days=offset), time)
        for fold in (0, 1):
            instant = wall_time.replace(tzinfo=now.tzinfo, fold=fold).astimezone(dt.UTC)
            candidate = instant.astimezone(now.tzinfo)
            if instant > current and candidate.replace(tzinfo=None) == wall_time:
                return candidate
    raise ValueError("The next local maintenance time could not be calculated.")
