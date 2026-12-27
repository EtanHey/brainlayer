#!/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
"""Stop hook — pairs assistant response with pending prompt and indexes to BrainLayer.

Reads last_assistant_message from stdin payload, retrieves pending prompt
(if any), and stores the paired chunk in BrainLayer's SQLite database.

Falls back to queue file if DB is locked or unavailable.
Target latency: <200ms.
"""

import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from brainlayer import number_mask
from brainlayer.chunk_write import insert_canonical_chunk
from brainlayer.pipeline import secret_scrub

PENDING_DIR = Path.home() / ".brainlayer" / "pending"
QUEUE_DIR = Path.home() / ".brainlayer" / "queue"

# Minimum response length worth indexing (skip trivial "ok" responses)
MIN_RESPONSE_LENGTH = 30

logger = logging.getLogger(__name__)


def get_db_path() -> str:
    """Resolve BrainLayer DB path."""
    env_path = os.environ.get("BRAINLAYER_DB")
    if env_path:
        return env_path
    return str(Path.home() / ".local" / "share" / "brainlayer" / "brainlayer.db")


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
    cwd = payload.get("cwd", "")

    if not session_id or not response_text:
        return

    # Skip trivial responses
    if len(response_text) < MIN_RESPONSE_LENGTH:
        return

    # Retrieve pending prompt (if UserPromptSubmit captured one)
    prompt_text = None
    pending_file = PENDING_DIR / f"{session_id}.txt"
    if pending_file.exists():
        try:
            prompt_text = pending_file.read_text()
            pending_file.unlink()
        except Exception:
            pass

    # Build paired content
    if prompt_text:
        content = f"User: {prompt_text}\n\nAssistant: {response_text}"
    else:
        content = f"Assistant: {response_text}"

    # Truncated digest that NAMES the chunk (id suffix + queue key). It is not a
    # content hash: insert_canonical_chunk fills content_hash from the contract.
    id_digest = hashlib.sha256(content.encode()).hexdigest()[:16]
    chunk_id = f"rt-{session_id[:8]}-{id_digest}"
    project = Path(cwd.rstrip("/")).name if cwd else "unknown"

    # Store in DB (matches production schema: id, content, metadata, source, etc.)
    db_path = get_db_path()
    metadata = json.dumps(
        {
            "session_id": session_id,
            "id_digest": id_digest,
            "cwd": cwd,
            "has_prompt": prompt_text is not None,
        }
    )

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        conn.execute("PRAGMA busy_timeout = 5000")

        transcript = payload.get("transcript_path", "realtime-hook")
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        insert_canonical_chunk(
            conn,
            {
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "source_file": transcript,
                "source": "realtime",
                "project": project,
                "content_type": "assistant_text",
                "char_count": len(content),
                "conversation_id": session_id,
                "importance": 5,
                "created_at": created_at,
            },
            on_conflict="ignore",
        )
        if conn.total_changes > 0:
            conn.commit()

        conn.close()

    except Exception as exc:
        # Preserve the original identity for retries, but never persist the raw turn.
        try:
            clean, findings = secret_scrub.scrub_for_storage(content)
            clean_project, _ = secret_scrub.scrub_for_storage(project)
            entry = {
                "chunk_id": chunk_id,
                "session_id": session_id,
                "content": clean,
                "content_hash": id_digest,
                "project": clean_project,
                "timestamp": time.time(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "metadata": findings,
                **number_mask.masked_fields("content"),
            }
        except Exception as scrub_error:
            logger.warning("Stop hook refused turn (%s). Transcript retained as source", type(scrub_error).__name__)
            entry = {
                "kind": "hook_refused",
                "session_id": session_id,
                "length": len(content),
                "error": type(scrub_error).__name__,
            }
        else:
            logger.warning("Stop hook could not store the turn (%s). Queued for drain", type(exc).__name__)
        QUEUE_DIR.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        QUEUE_DIR.mkdir(exist_ok=True)
        queue_file = QUEUE_DIR / f"{session_id}.jsonl"
        with open(queue_file, "a") as f:
            f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
