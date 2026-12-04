"""Read-only protocol for the fleet's primary snapshot slot."""

from __future__ import annotations

import datetime as dt
import json
import os
import stat
import sys
from pathlib import Path
from xml.parsers.expat import ExpatError

from .backup_schedule import LABEL, PENDING, PLIST, SCHEDULE_CHANGED, _definition_time, read_setting
from .paths import _guard_test_runtime_path

RESERVED = 75
UNVERIFIABLE = 2
LEAD_TIME = dt.timedelta(minutes=5)
CONTROL = Path(".local/share/brainlayer/supervisor")
OCCURRENCE_ENV = "BRAINLAYER_SCHEDULED_BACKUP_DUE"
RECOVERY_ENV = "BRAINLAYER_SNAPSHOT_RECOVERY"


def _read_owned(path: Path, *, private: bool = True) -> bytes:
    if path.resolve() != path.absolute():
        raise ValueError("Linked backup priority input")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & (0o077 if private else 0o022)
        ):
            raise ValueError("Unsafe backup priority input")
        return stream.read()


def schedule(home: Path) -> tuple[dt.time | None, dt.datetime | None]:
    """Read the committed, matching schedule without touching launchd or the DB."""
    import hashlib
    import plistlib

    control = _guard_test_runtime_path(home / CONTROL, source="backup priority")
    plist = home / "Library/LaunchAgents" / PLIST
    try:
        journal = json.loads(_read_owned(control / "migration.json"))
    except FileNotFoundError:
        try:
            plist.lstat()
        except FileNotFoundError:
            return None, None
        raise ValueError("Maintenance plist has no committed migration") from None
    if journal.get("phase") == "reverted" and not plist.exists():
        return None, None
    if journal.get("phase") != "migrated" or PENDING in journal:
        raise ValueError("Maintenance schedule transaction is unresolved")
    raw = _read_owned(plist, private=False)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != journal["configuration_sha256"][LABEL]:
        raise ValueError("Maintenance plist differs from its committed schedule")
    changed = journal.get(SCHEDULE_CHANGED)
    changed_at = dt.datetime.fromisoformat(changed) if changed is not None else None
    if changed_at is not None and changed_at.tzinfo is None:
        raise ValueError("Maintenance schedule revision lacks a timezone")
    try:
        return _definition_time(plistlib.loads(raw), read_setting(journal)), changed_at
    except ExpatError as exc:
        raise ValueError("Maintenance schedule plist is malformed") from exc


def occurrence_path(directory: Path) -> Path:
    return directory / "backup-occurrence.json"


def read_backup_state(path: Path) -> dict:
    """Decode a private backup state file after verifying ownership and links."""
    return json.loads(_read_owned(path))


def read_occurrence(directory: Path) -> dict:
    try:
        value = read_backup_state(occurrence_path(directory))
    except FileNotFoundError:
        return {}
    if value == {}:
        return {}
    due = dt.datetime.fromisoformat(value["due"])
    created = value["snapshot_created_at"]
    if (
        due.tzinfo is not None
        or (created is not None and dt.datetime.fromisoformat(created).tzinfo is None)
        or type(value["offsite_verified"]) is not bool
        or not isinstance(value["cause"], str)
    ):
        raise ValueError("Invalid dated backup occurrence")
    return value


def check(home: Path, now: dt.datetime) -> int:
    try:
        daily, _ = schedule(home)
        if daily is None:
            return 0
        wall = now.replace(tzinfo=None)
        today = dt.datetime.combine(wall.date(), daily)
        tomorrow = today + dt.timedelta(days=1)
        if wall >= tomorrow - LEAD_TIME:
            return RESERVED
        if wall < today - LEAD_TIME:
            return 0
        occurrence = read_occurrence(home / CONTROL / "calendar")
        if wall >= today and occurrence.get("due") == today.isoformat():
            if created := occurrence["snapshot_created_at"]:
                captured = dt.datetime.fromisoformat(created).astimezone()
                if captured.date() == today.date() and captured <= now:
                    return 0
        return RESERVED
    except (OSError, ValueError, RuntimeError, AttributeError, KeyError, TypeError):
        return UNVERIFIABLE


def main(argv: list[str]) -> int:
    if argv != ["--check"]:
        return UNVERIFIABLE
    return check(Path.home(), dt.datetime.now().astimezone())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
