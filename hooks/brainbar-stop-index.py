#!/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
"""Hand the paired prompt and response to the single writer without opening SQLite."""

import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from brainlayer import number_mask
from brainlayer.note_project import claude_project, repository_project
from brainlayer.pipeline import secret_scrub
from brainlayer.queue_io import PublishedQueueSyncError, enqueue_jsonl

PENDING_DIR = Path.home() / ".brainlayer" / "pending"

# Minimum response length worth indexing (skip trivial "ok" responses)
MIN_RESPONSE_LENGTH = 30

logger = logging.getLogger(__name__)


def should_activate():
    """Conditional activation gate — skip hook when not needed."""
    if os.environ.get("BRAINLAYER_HOOKS_DISABLED") == "1":
        return False
    if os.environ.get("CLAUDE_NON_INTERACTIVE") == "1":
        return False
    return True


def main():
    if not should_activate():
        return

    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return

    session_id = payload.get("session_id", "")
    response_text = payload.get("last_assistant_message", "")

    if not session_id:
        return

    if not isinstance(session_id, str) or re.search(r"[/\x00\ud800-\udfff]", session_id):
        logger.error("Stop hook refused invalid session identifier")
        return 1
    pending_file = PENDING_DIR / f"{session_id}.txt"
    # Another tool's Stop hook can make Claude go on, and Stop then runs again in the same turn.
    same_turn = payload.get("stop_hook_active") is True
    again_file = PENDING_DIR / f"{session_id}.again"
    if not same_turn:
        discard_prompt(again_file, report_error=False)
    if not isinstance(response_text, str) or len(response_text) < MIN_RESPONSE_LENGTH:
        # Set the question of a skipped answer aside. Only a later Stop of this turn may use it.
        try:
            pending_file.replace(again_file)
        except FileNotFoundError:
            pass
        except OSError:
            discard_prompt(pending_file)
        return
    if same_turn and not os.path.exists(pending_file):
        pending_file = again_file

    try:
        prompt_text = pending_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return publish_turn(payload, session_id, response_text, None)
    except (OSError, UnicodeError) as exc:
        logger.warning("Stop hook cannot read pending prompt (%s). Queuing answer alone", type(exc).__name__)
        prompt_text = None

    # Pair only a question that could be taken away: one that stays may belong to an older turn,
    # because capture could not replace it either. No retry follows a failed Stop.
    if not discard_prompt(pending_file, report_error=prompt_text is not None):
        prompt_text = None
    return publish_turn(payload, session_id, response_text, prompt_text)


def discard_prompt(pending_file: Path, *, report_error: bool = True) -> bool:
    try:
        pending_file.unlink(missing_ok=True)
    except OSError as exc:
        if report_error:
            logger.error("Stop hook cannot remove pending prompt (%s). Check pending directory", type(exc).__name__)
        return False
    return True


def publish_turn(payload, session_id, response_text, prompt_text):
    cwd = payload.get("cwd", "")
    content = f"Assistant: {response_text}"
    if prompt_text:
        content = f"User: {prompt_text}\n\n{content}"

    now = time.time()
    try:
        marker = number_mask.masked_fields("content")
        if not marker:
            content = re.sub(r"[\ud800-\udfff]", "\ufffd", content)
        clean, findings = secret_scrub.scrub_for_storage(content)
        # Match sqlite_text without importing the database stack in the hook.
        if marker and not clean.isascii():
            clean = clean.encode("utf-8", "backslashreplace").decode("utf-8")
        # Keep the original turn id when only credentials were scrubbed.
        digest = hashlib.sha256((clean if marker else content).encode()).hexdigest()[:16]
        if secret_scrub.scrub_for_storage(session_id, numbers=False)[0] != session_id:
            raise ValueError("session identifier requires redaction")
        source_file = payload.get("transcript_path") or "realtime-hook"
        parts = Path(source_file).parts
        if "projects" in parts and parts.index("projects") + 2 < len(parts):
            project = claude_project(parts[parts.index("projects") + 1], cwd, source_file)
        else:
            project = repository_project(cwd)
        project = project or (Path(cwd.rstrip("/")).name if cwd else "unknown")
        entry = {
            "kind": "hook_chunk",
            "stop_turn": True,
            "chunk_id": f"rt-{session_id[:8]}-{digest}",
            "session_id": session_id,
            "content": clean,
            "content_hash": digest,
            "project": secret_scrub.scrub_for_storage(project, numbers=False)[0],
            "source_file": secret_scrub.scrub_for_storage(source_file, numbers=False)[0],
            "cwd": secret_scrub.scrub_for_storage(cwd, numbers=False)[0],
            "has_prompt": bool(prompt_text),
            "timestamp": now,
            "created_at": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
            "metadata": findings,
            **marker,
        }
    except Exception as exc:
        logger.error("Stop hook refused turn (%s). Check transcript", type(exc).__name__)
        return 1

    try:
        enqueue_jsonl(entry, source="stop-hook")
    except PublishedQueueSyncError:
        logger.error("Stop hook published the turn but could not confirm directory sync. Check queue and transcript")
        return 1
    except Exception as exc:
        logger.error("Stop hook could not queue turn (%s). Check transcript", type(exc).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())
