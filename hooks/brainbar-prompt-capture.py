#!/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
"""UserPromptSubmit hook — captures user prompt for pairing with assistant response.

Reads prompt from stdin (Claude Code hook payload), stores in a lightweight
temp file keyed by session_id. The Stop hook reads this file to pair
prompt + response before indexing.

Target latency: <5ms.
"""

import json
import os
import sys
from pathlib import Path

PENDING_DIR = Path.home() / ".brainlayer" / "pending"


def without_surrogates(text):
    """JSON may carry an unpaired surrogate. Use the same replacement as Stop."""
    try:
        text.encode()
        return text
    except UnicodeEncodeError:
        return "".join("\ufffd" if "\ud800" <= char <= "\udfff" else char for char in text)


def forget(path):
    """Take a waiting question away, or empty it when its folder refuses."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        os.truncate(path, 0)


def main():
    if os.environ.get("BRAINLAYER_HOOKS_DISABLED") == "1" or os.environ.get("CLAUDE_NON_INTERACTIVE") == "1":
        return

    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return

    session_id = payload.get("session_id", "")
    if not session_id or not isinstance(session_id, str) or "/" in session_id or "\0" in session_id:
        return
    if without_surrogates(session_id) != session_id:
        return
    # UserPromptSubmit provides the user's input in the payload
    user_input = payload.get("user_message") or payload.get("prompt", "")
    try:
        replace_question(PENDING_DIR / f"{session_id}.txt", user_input)
    except OSError as exc:
        # The answer will be stored without its question. Never show the question itself here.
        print(f"BrainLayer could not save this question ({type(exc).__name__})", file=sys.stderr)


def replace_question(pending_file, user_input):
    # Every submission starts a new turn, so the older question goes first. If saving the new one
    # then fails or is killed, the answer is stored without a question, never with the wrong one.
    forget(pending_file)
    forget(pending_file.parent / f"{pending_file.stem}.again")
    if not isinstance(user_input, str) or not user_input.strip():
        return

    prompt = without_surrogates(user_input[:10000])
    PENDING_DIR.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    PENDING_DIR.mkdir(exist_ok=True)
    # Stop can see only a complete UTF-8 file, even if writing or closing fails. No running process
    # shares this process id, so a file of that name is the leftover of a killed one.
    temporary = PENDING_DIR / f"{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    try:
        # No tempfile here: its import alone takes about 2 ms.
        with open(os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as file:
            file.write(prompt)
        os.replace(temporary, pending_file)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
