"""What may leave this Mac's own checks about session coverage: public product names, and counts that are proven.

The coverage report names a tool by the folder it found, and a folder can be named after a person or an account.
The menu, the report for an agent and the text a person copies are read elsewhere, so they are built here only.
``brainlayer health-check`` on the Mac itself still prints the folder names.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from .session_coverage import (
    _CHAT_NAME,
    MAX_AGE_HOURS,
    PENDING,
    STUCK_RUNS,
    is_measurement,
    judge,
    new_gap_note,
    split_gaps,
)
from .session_stores import CHANGING, DAMAGED, LOGIN, NO_ROOM, TOO_LARGE, UNREADABLE

ANOTHER_TOOL = "another tool"
# Public name -> the exact names that mean it: the backup table's own, and the folders on disk. The public name is one too. BrainBar has the same names (``BrainBarPublicCoverage.publicTools``).
_SOURCES = {
    "Antigravity": (
        "antigravity",
        "antigravity app",
        "antigravity cli brain",
        "antigravity cli cache",
        "antigravity cli conversations",
        "antigravity cli implicit",
        "antigravity cli summaries",
    ),
    "Claude": (
        "claude",
        "claude archive",
        "claude-archive",
        "claude desktop",
        "claude second account",
        "claude-secondary",
        "claude transcripts",
    ),
    "Codex": ("codex", "codex app", "codex archived", "codex compressed"),
    "Cursor": (
        "cursor",
        "cursor acp sessions",
        "cursor app database",
        "cursor chats",
        "cursor plans",
        "cursor project databases",
        "cursor sessions",
        "cursor transcripts",
        "editor chats cursor",
    ),
    "Gemini": ("gemini", "gemini cli chats", "gemini sessions"),
    "Grok": ("grok",),
    "Kiro": ("kiro", "kiro-cli"),
    "OpenCode": ("opencode",),
    "T3 Code": ("t3", "t3 database", "t3 attachments", "t3 provider"),
    "Zed": ("zed",),
}
PUBLIC_TOOLS = tuple(_SOURCES)
_PUBLIC_NAME = {source: name for name, sources in _SOURCES.items() for source in (name.lower(), *sources)}
MAX_FILES = 10_000_000  # Above this it is a damaged number, not a count of session files.
_REASONS = frozenset({CHANGING, UNREADABLE, DAMAGED, LOGIN, NO_ROOM, TOO_LARGE})
_DAMAGED_REPORT = ["the session coverage file is damaged"]
_DAMAGE = (KeyError, TypeError, ValueError, AttributeError, OverflowError)


def public_tool(source: Any) -> str:
    """The product a source name means; ``ANOTHER_TOOL`` for every folder or key that is not on the list."""
    key = source.lower().removeprefix(".") if isinstance(source, str) else ""
    # A T3 provider's own folder is any name; the part before it is ours.
    return "T3 Code" if key.startswith("t3 provider ") else _PUBLIC_NAME.get(key, ANOTHER_TOOL)


def _in_order(names: Iterable[str]) -> list[str]:
    return sorted(set(names), key=lambda name: (name == ANOTHER_TOOL, name))


def _count(number: Any) -> int:
    if type(number) is not int or not 0 <= number <= MAX_FILES:
        raise ValueError("not a count")
    return number


def _per_tool(counts: Mapping[str, Any]) -> dict[str, int]:
    """Whole numbers per public name. A source with zero is left out."""
    totals: dict[str, int] = {}
    for source, number in dict(counts).items():
        if _count(number):
            name = public_tool(source)
            totals[name] = _count(totals.get(name, 0) + number)
    return totals


def _names(sources: Iterable[Any]) -> list[str]:
    if isinstance(sources, (str, bytes)):
        raise TypeError("not a list")
    return _in_order(public_tool(source) for source in sources)


def _public(document: Mapping[str, Any]) -> dict[str, Any]:
    """The report with nothing in it but fixed words, public names and proven counts. Raises on damage."""
    if error := document.get("error"):
        return {"error": error if isinstance(getattr(builtins, str(error), None), type) else "an error"}
    if not is_measurement(document):
        return {"first_started_at": document["first_started_at"]}
    backlog = document["backlog"]
    shown = {
        key: _per_tool(document[key])
        for key in ("uncovered", "overdue", "unchecked", "unread", "not_sqlite", "links_outside_home")
    }
    _count(sum(shown["uncovered"].values()) + sum(shown["overdue"].values()))
    faults, new = split_gaps(document)
    shown["uncovered"] = _per_tool(faults)
    shown["first_night"] = _per_tool(new)
    nights: dict[str, int] = {}
    for source, number in dict(document["nights_unfinished"]).items():
        nights[public_tool(source)] = max(nights.get(public_tool(source), 0), _count(number))
    left: dict[str, dict[str, int]] = {}
    for reason, counts in dict(document["left_for_later"]).items():
        row = left.setdefault(reason if reason in _REASONS else "for another reason", {})
        for name, number in _per_tool(counts).items():
            row[name] = row.get(name, 0) + number
    return {
        **shown,
        "stale": _names(document["stale"]),
        "incomplete": _names(document["incomplete"]),
        "nights_unfinished": nights,
        "left_for_later": left,
        # A table's name is its owner's word too: that there are some is enough here.
        "login_table_names": {
            public_tool(tool): ["chat tables"]
            for tool, names in document["login_table_names"].items()
            if any(_CHAT_NAME.search(str(name)) for name in names)
        },
        "decision_pending": {item.name: item.reason for item in PENDING if item.name in document["decision_pending"]},
        "drive_listed_at": document["drive_listed_at"],
        "drive_listing_failed": document["drive_listing_failed"],
        "measured_at": document["measured_at"],
        "backlog": {
            "files_waiting": _count(backlog["files_waiting"]),
            "runs_without_progress": _count(backlog["runs_without_progress"]),
            "problem": None,
            "archives_not_sent": _count(backlog["archives_not_sent"]),
            "archives_failed": _count(backlog["archives_failed"]),
            "oldest_not_sent_at": backlog["oldest_not_sent_at"],
        },
    }


def _hours_old(document: Mapping[str, Any], now: datetime) -> float:
    return (now - datetime.fromisoformat(document["measured_at"])).total_seconds() / 3600


def _fresh(hours: float) -> bool:
    """``judge``'s own limit. A date up to five minutes ahead is a measurement that ended during this check."""
    return -5 / 60 <= hours <= MAX_AGE_HOURS


def _undecided(shown: Mapping[str, Any]) -> list[str]:
    """``judge``'s words for the stores nobody has decided about yet. They are true at any age of the measurement."""
    return [f"not covered, decision pending: {name} ({why})" for name, why in sorted(shown["decision_pending"].items())]


def judge_in_public(document: Mapping[str, Any] | None, *, now: datetime | None = None) -> tuple[list[str], list[str]]:
    """``session_coverage.judge`` for a reader elsewhere: the same faults, without a private word or an old count."""
    now = now or datetime.now(UTC)
    try:
        shown = _public(document) if document is not None else None
        if shown and "measured_at" in shown and not _fresh(hours := _hours_old(shown, now)):
            when = f"was last measured {hours:.0f} hours ago" if hours > 0 else "has a date in the future"
            return [f"session coverage {when}"], _undecided(shown)
    except _DAMAGE:
        return list(_DAMAGED_REPORT), []
    red, notes = judge(shown, now=now, due=True)
    if shown and shown.get("first_night") and red != _DAMAGED_REPORT:
        # BrainBar accepts only proven lists and a few fixed sentences after the first list.
        notes.append(new_gap_note(shown["first_night"]))
    return red, notes


def missing_sessions(document: Mapping[str, Any] | None, now: datetime | None = None) -> dict[str, Any] | None:
    """How many session files are in no archive, and of which tools, for the menu's words.

    None when that is not proven: nothing is known to be missing (Drive not listed, files not opened), the
    measurement is older than ``judge`` accepts, or a number in it is no count. ``files`` is None when the
    report names a tool without a count. The older files that wait in line count only once the line has stopped
    moving, as in ``judge``. Their report carries no tool, so they are never added to a count beside tool names.
    """
    if document is None or not is_measurement(document):
        return None
    try:
        if document.get("error") or not _fresh(_hours_old(document, now or datetime.now(UTC))):
            return None
        shown = _public(document)
        backlog = shown["backlog"]
        waiting = backlog["files_waiting"] if backlog["runs_without_progress"] >= STUCK_RUNS else 0
        files = sum(shown["uncovered"].values()) + sum(shown["overdue"].values()) or waiting
        faults, _ = split_gaps(document)
        counted = {source for row in (faults, document["overdue"]) for source, n in row.items() if n}
        uncounted = [source for source in document["stale"] if source not in counted]
    except _DAMAGE:
        return None
    if not files and not uncounted:
        return None
    tools = _in_order([*shown["uncovered"], *shown["overdue"], *_names(uncounted)])
    return {"files": None if uncounted else files, "tools": tools}
