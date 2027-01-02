"""Shared pause-sentinel parsing for launchd healing and queue drain."""

from __future__ import annotations

import fcntl
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_PAUSE_SENTINEL_PATH = Path("~/.local/share/brainlayer/pause.sentinel").expanduser()


@contextmanager
def pause_lock(path: Path, *, blocking: bool = True):
    """Lock a stable sibling because edits replace the sentinel inode."""
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def _deadline(value: Any) -> datetime | None:
    if value is None:
        return None  # Legacy holds without a deadline last until explicit resume.
    end = _parse_iso_datetime(value)
    if end is None:
        raise ValueError("invalid pause deadline")
    return end


def _latest(ends: dict[str, datetime | None]) -> datetime | None:
    deadlines = [end for end in ends.values() if end is not None]
    return max(deadlines) if len(deadlines) == len(ends) else None


def _ends(payload: dict) -> dict[str, datetime | None]:
    labels = payload.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) and x.strip() for x in labels):
        raise ValueError("expected a nonempty list of pause labels")
    end = _deadline(payload.get("expires_at"))
    if "label_expires_at" not in payload:
        return dict.fromkeys(labels, end)
    raw = payload["label_expires_at"]
    if not isinstance(raw, dict) or set(raw) != set(labels):
        raise ValueError("pause labels and deadlines disagree")
    ends = {label: _deadline(raw[label]) for label in labels}
    if _latest(ends) != end:
        raise ValueError("inconsistent overall pause deadline")
    return ends


def read_holds(path: Path) -> tuple[dict, dict[str, datetime | None]]:
    """Keep expired labels available for an explicit resume."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return {}, {}
    if not stat.S_ISREG(mode):
        raise ValueError("expected a regular pause file")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("expected a pause object")
    return payload, _ends(payload)


def write_holds(path: Path, payload: dict, ends: dict[str, datetime | None]) -> None:
    if not ends:
        path.unlink()
        return
    if len(ends) > 256:  # fleet-watchdog.sh PAUSE_LABEL_LIMIT
        raise ValueError("watchdog supports at most 256 pause labels")
    # Single-clock readers must never release a label early.
    latest = _latest(ends)
    payload["labels"] = list(ends)
    payload["label_expires_at"] = {k: v.isoformat() if v else None for k, v in ends.items()}
    if latest is None:
        payload.pop("expires_at", None)
    else:
        payload["expires_at"] = latest.isoformat()
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def pause_sentinel_state(
    path: Path,
    now: datetime | None = None,
    *,
    strict: bool = False,
) -> tuple[dict[str, Any], bool, bool]:
    try:
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except FileNotFoundError:
        if strict and os.path.lexists(path.expanduser()):
            raise OSError("pause sentinel unreadable")
        return {}, False, False
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        if strict:
            raise
        return {}, False, False
    if strict and not isinstance(payload, dict):
        raise ValueError("pause sentinel must be an object")
    if not isinstance(payload, dict) or not payload:
        return {}, False, False

    expires_at = _parse_iso_datetime(payload.get("expires_at"))
    current = now or datetime.now(UTC)
    stale = expires_at is not None and current > expires_at
    if "label_expires_at" in payload:
        try:
            ends = _ends(payload)
        except ValueError:
            if strict:
                raise
            # Fall back to the conservative legacy list on an invalid extension.
        else:
            if not stale:
                payload["labels"] = [label for label, end in ends.items() if end is None or current <= end]
    return payload, not stale, stale


def pause_applies_to_label(payload: dict[str, Any], label: str) -> bool:
    labels = payload.get("labels")
    if not isinstance(labels, list):
        return False
    return label in {str(item) for item in labels}


def queue_contains_only_enrichment(queue_dir: Path, expected_count: int) -> bool:
    """Fail closed on races or malformed files; names alone cannot prove pause safety."""
    if expected_count <= 0:
        return False
    try:
        paths = [path for path in queue_dir.expanduser().glob("*.jsonl") if path.is_file()]
        if len(paths) != expected_count:
            return False
        for path in paths:
            saw_event = False
            with path.open(encoding="utf-8") as queue_file:
                for line in queue_file:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    saw_event = True
                    if not isinstance(event, dict) or event.get("kind") != "enrichment_update":
                        return False
            if not saw_event:
                return False
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return True


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
