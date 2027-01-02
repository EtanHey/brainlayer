"""The dates a search is limited to: what an agent may write, and which notes are inside.

A day is a day on this Mac's clock, and both ends are included, so ``date_to`` covers the whole day,
minute, second or part of a second it names. ``SearchDateRange.swift`` is the same rule for BrainBar's own
search; the two share the cases in ``tests/fixtures/date_range/cases.json``.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

_WRITTEN = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]{1,9}))?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?"
)

# The text of `created_at` cannot be compared as it is. Current writers store UTC ("...T10:00:00Z", with or
# without a fraction), older rows have an offset, SQLite's own default is UTC with a space, and rows of the old
# hooks and of WhatsApp hold this Mac's local time with a T and no zone. The whole seconds are compared as
# numbers. SQLite rounds a fraction, so that stays text: a zone after it sorts before every further digit, and
# ":" sorts after all of them. Only a dot starts one: without seconds the zone reaches this far. SQLite also
# reads 29 February of any year as a day; such a time is no time.
_TIME = (
    "(CASE WHEN substr({c}, 5, 1) <> '-' OR (substr({c}, 9, 2) > '28' "
    "AND date(substr({c}, 1, 10), '+0 days') <> substr({c}, 1, 10)) THEN NULL "
    "WHEN substr({c}, -1) = 'Z' THEN julianday(substr({c}, 1, 19)) "
    "WHEN length({c}) > 10 AND substr({c}, -6, 1) IN ('+', '-') "
    "THEN julianday(substr({c}, 1, min(19, length({c}) - 6)) || substr({c}, -6)) "
    "WHEN length({c}) > 10 AND substr({c}, -5, 1) IN ('+', '-') "
    "THEN julianday(substr({c}, 1, min(19, length({c}) - 5)) || substr({c}, -5, 3) || ':' || substr({c}, -2)) "
    "WHEN substr({c}, 11, 1) = ' ' THEN julianday(substr({c}, 1, 19)) "
    "ELSE julianday(substr({c}, 1, 19), 'utc') END, "
    "CASE WHEN substr({c}, 20, 1) = '.' THEN rtrim(substr({c}, 20), 'Z') ELSE '' END)"
)


def _instant(name: str, text: object, *, last: bool) -> str:
    """The first or last second of what was written, as UTC text, with the part of a second if one was written.

    Such text comes back unchanged: BrainBar reads the dates, and the helper reads what BrainBar made of them.
    """
    found = _WRITTEN.fullmatch(text) if isinstance(text, str) else None
    try:
        if found is None:
            raise ValueError
        year, month, day, hour, minute, second = (int(part or 0) for part in found.groups()[:6])
        fraction, zone = found[7] or "", found[8]
        # Any other year is an unfinished or mistyped date. In UTC the first and last day can reach one year further.
        if not 1900 - (zone == "Z") <= year <= 2999 + (zone == "Z"):
            raise ValueError
        if found[4] is None:
            start = date(year, month, day) + timedelta(days=last)
            moment = datetime(start.year, start.month, start.day).astimezone(timezone.utc)
            return _text(moment - timedelta(seconds=last))
        # An hour that the clock shows twice starts with its first pass and ends with its second.
        moment = datetime(year, month, day, hour, minute, second, fold=int(last))
        if zone:
            digits = zone[1:].replace(":", "")
            # SQLite reads no larger offset in a stored time, and no clock has one.
            if zone != "Z" and (int(digits[:2]) > 14 or int(digits[2:]) > 59):
                raise ValueError
            ahead = timedelta() if zone == "Z" else timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
            moment = moment.replace(tzinfo=timezone.utc) - (-ahead if zone[0] == "-" else ahead)
        moment = moment.astimezone(timezone.utc)  # First: adding to a local time forgets which pass it is.
        if last and not found[6]:
            moment += timedelta(seconds=59)
        # ".5" and ".500" are one start. As an end, each covers what begins with the digits that were written.
        return _text(moment, fraction if last else fraction.rstrip("0"))
    except (ValueError, OverflowError):
        raise ValueError(
            f'{name} must be a day (2026-12-20) or a time (2026-12-20T14:30), not "{str(text)[:40]}"'
        ) from None


def _text(moment: datetime, fraction: str = "") -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + (f".{fraction}Z" if fraction else "Z")


def resolve(date_from: str | None, date_to: str | None) -> tuple[str | None, str | None]:
    """Both ends as UTC text, or ValueError with a sentence an agent can act on."""
    first = _instant("date_from", date_from, last=False) if date_from is not None else None
    last = _instant("date_to", date_to, last=True) if date_to is not None else None
    # ``last`` stands for all of the unit it names, so the range is empty only when ``first`` is past that.
    if first and last and first[:-1] >= last[:-1] + ":":
        raise ValueError(f"date_from ({date_from}) is after date_to ({date_to})")
    return first, last


def created_between(
    column: str, date_from: str | None, date_to: str | None, *, indexed: bool = False
) -> tuple[list[str], list[str]]:
    """SQL conditions and their parameters. ``indexed`` adds a rough text range, for a walk along the index."""
    clauses, params = [], []
    for sign, name, value, after in ((">=", "date_from", date_from, ""), ("<", "date_to", date_to, ":")):
        if value is None:
            continue
        end = _instant(name, value, last=name == "date_to")
        clauses.append(f"{_TIME.format(c=column)} {sign} (julianday(?), ?)")
        params += [end[:19], end[19:-1] + after]
        if indexed:
            # No clock is a whole day away from UTC. The text only has to be right to that day.
            day = date.fromisoformat(end[:10])
            clauses.append(f"{column} {sign} ?")
            params.append((day - timedelta(days=1) if sign == ">=" else day + timedelta(days=2)).isoformat())
    return clauses, params
