"""Conservative, recomputed session ownership for T3 text."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timezone

from ..dedupe import _STOPWORDS, _legacy_text
from ..t3_thread_tables import ELIGIBLE_DRIVERS, plan_t3_thread_rows

GRACE_SECONDS = 30 * 60
WATERMARK_MARGIN_SECONDS = 5


@dataclass(frozen=True)
class SessionCoverage:
    high_water: float | None
    texts: Collection[str]
    fingerprint: dict
    extends_previous: bool


# Direction controls affect display, including inside a word. Emoji keycaps
# and the information symbol must not become digits or letters as evidence.
_DIRECTION = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_EMOJI = re.compile(r"[0-9]\ufe0f?\u20e3|ℹ")


def coverage_text(text):
    """Compare words across scripts without changing stored dedupe identities."""
    if text.isascii():
        return _legacy_text(text)

    text = _EMOJI.sub(" ", _DIRECTION.sub("", text))
    words = []
    word = []
    for char in unicodedata.normalize("NFC", text.casefold()):
        category = unicodedata.category(char)
        if category.startswith("L") or category == "Nd" or (word and category.startswith("M")):
            word.append(char)
        elif word:
            words.append("".join(word))
            word.clear()
    if word:
        words.append("".join(word))
    return " ".join(token for token in words if token not in _STOPWORDS)


def normalized_message_text(text):
    from ..pipeline.secret_scrub import scrub_for_storage
    from ..watcher_bridge import _strip_system_reminders

    return coverage_text(_strip_system_reminders(scrub_for_storage(text)[0]))


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (AttributeError, ValueError, OverflowError):
        return None


def _session_chunks(message):
    """Run the watcher's pure admission functions, including its thinking path.

    Exceptions are uncertainty: the caller must write rather than discard.
    """
    from ..pipeline.chunk import chunk_content
    from ..pipeline.classify import classify_content, classify_thinking
    from ..watcher_bridge import _strip_system_reminders, should_skip_entry
    from .t3 import _is_thinking_message

    block = (
        {"type": "thinking", "thinking": message.text}
        if _is_thinking_message(message)
        else {"type": "text", "text": message.text}
    )
    entry = {"type": message.role, "message": {"role": message.role, "content": [block]}}
    thinking = classify_thinking(entry)
    classified = None if should_skip_entry(entry) else classify_content(entry)
    for item in (classified, thinking):
        if item is not None:
            for chunk in chunk_content(item):
                yield _strip_system_reminders(chunk.content)


def session_admits(message):
    from ..watcher_bridge import should_skip_chunk_content

    return any(not should_skip_chunk_content(text) for text in _session_chunks(message))


def message_covered(message, needle, conversations):
    """Try the original text first, then require every retained piece in one conversation."""
    from ..chunk_write import sqlite_text
    from ..pipeline.secret_scrub import scrub_for_storage
    from ..watcher_bridge import should_skip_chunk_content
    from .t3_audit import _text_covered

    if any(_text_covered(needle, rows) for rows in conversations):
        return True
    if not needle:
        return False

    # The watcher can drop a short closing paragraph or join prose around code.
    # Require exact rows here so a fragment cannot stand in for a lost piece.
    pieces = []
    for text in _session_chunks(message):
        clean = sqlite_text(scrub_for_storage(text)[0])
        if not should_skip_chunk_content(clean):
            piece = coverage_text(clean)
            if not piece:
                return False
            pieces.append(piece)
    return bool(pieces) and any(all(piece in rows for piece in pieces) for rows in conversations)


def _session_evidence(conn, conversation, checkpoints):
    """Hash raw rows before the search index normalizes and collapses duplicates."""
    from .t3_audit import TextCoverageIndex

    digest = hashlib.sha256()
    prefixes = {0: digest.hexdigest()}
    count = 0

    def normalized():
        nonlocal count
        # Managed rows still prove storage. Never count a T3 row or alias.
        for rowid, chunk_id, content in conn.execute(
            "SELECT rowid, id, content FROM chunks WHERE conversation_id=? AND source != 't3' ORDER BY rowid",
            (conversation,),
        ):
            count += 1
            digest.update(rowid.to_bytes(8, "big", signed=True))
            for value in (chunk_id, content):
                data = (value or "").encode()
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
            if count in checkpoints:
                prefixes[count] = digest.hexdigest()
            yield coverage_text(content or "")

    texts = TextCoverageIndex(normalized())
    return texts, count, digest.hexdigest(), prefixes


def ownership_facts(conn, entries, previous=None):
    """Recompute ownership. A prior digest only determines how much to reread."""
    entries = list(entries)
    plan = plan_t3_thread_rows(conn, entries)
    water = {row[0]: timestamp(row[11]) for row in plan["threads"]}
    conversations = {row[0]: row[5] for row in plan["sessions"] if row[5]}
    # Several threads can share one conversation at different bookmark positions.
    previous = previous or {}
    checkpoints = {}
    for tid, conversation in conversations.items():
        key = previous.get(tid)
        if isinstance(key, dict) and type(key.get("count")) is int:
            checkpoints.setdefault(conversation, set()).add(key["count"])
    evidence = {}
    facts = {}
    for entry in entries:
        native = [p for p in entry.provider_threads if p.native_session_id]
        if len(native) != 1 or native[0].driver not in ELIGIBLE_DRIVERS:
            continue
        tid = entry.thread_id
        conversation = conversations.get(tid)
        if conversation not in evidence:
            evidence[conversation] = _session_evidence(conn, conversation, checkpoints.get(conversation, ()))
        texts, count, digest, prefixes = evidence[conversation]
        provider = native[0]
        identity = [provider.driver, provider.provider_thread_id, provider.native_session_id, conversation]
        session = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        high = water.get(tid)
        key = {"session": session, "water": high, "count": count, "digest": digest}
        old = previous.get(tid)
        # Coverage is monotone under appends. Held messages still force a full read.
        extends = (
            isinstance(old, dict)
            and old.get("session") == session
            and type(old.get("count")) is int
            and old["count"] in prefixes
            and prefixes[old["count"]] == old.get("digest")
            and "water" in old
            and (
                old["water"] is None
                or (type(old["water"]) in (int, float) and high is not None and high >= old["water"])
            )
        )
        facts[tid] = SessionCoverage(high, texts, key, extends)
    return facts


def message_owner(message, water, *, now=None):
    """Return covered, held, dropped, short_user, session_late, or uncertain."""
    try:
        admitted = session_admits(message)
    except Exception:
        return "uncertain"
    if message.role == "user" and len(message.text.strip()) < 20:
        return "short_user"
    if not admitted:
        return "dropped"
    created = timestamp(message.created_at)
    if created is None:
        return "uncertain"
    high_water = water.high_water if isinstance(water, SessionCoverage) else water
    if high_water is not None and created <= high_water + WATERMARK_MARGIN_SECONDS:
        texts = water.texts if isinstance(water, SessionCoverage) else ()
        if message_covered(message, normalized_message_text(message.text), (texts,)):
            return "covered"
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    return "held" if now - created < GRACE_SECONDS else "session_late"
