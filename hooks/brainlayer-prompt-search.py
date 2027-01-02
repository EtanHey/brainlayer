#!/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
"""
BrainLayer UserPromptSubmit Hook — auto-searches memories relevant to the user's prompt.

Uses adaptive injection:
  - Hybrid search (FTS5 + vector) when embeddings/sqlite-vec are available
  - Score-gated injection of 1-3 chunks based on RRF confidence
  - FTS-only fallback when hybrid search is unavailable

Output: plain text to stdout (injected as Claude context).
Target: <500ms total.
"""

# This file runs as a new process before every prompt, and the prompt waits for it. An import
# that only one route needs sits in that route's function, not here.
import time

_STARTED = time.monotonic()

import _thread
import itertools
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from _sha2 import sha256  # The same digest as hashlib's, without loading OpenSSL.
except ImportError:
    from hashlib import sha256

from brainlayer import paths
from brainlayer.archive_lifecycle import lifecycle_active_clauses_present
from brainlayer.classify import classify_prompt

try:
    from brainlayer.source_visibility import hidden_source_class_sql
except ImportError:  # A keg older than this hook: these files are copies, deployed on their own.

    def hidden_source_class_sql(column, *, include_hidden_source_classes=False):
        # Pinned to source_visibility.DEFAULT_HIDDEN_SOURCE_CLASSES by tests/test_source_visibility.py.
        return f"({column} IS NULL OR {column} NOT IN ('desktop', 'agent-thinking', 'brain-worker'))"


def visible_source_class_sql(conn, alias="c"):
    """Keep hidden classes (agents' thinking, desktop apps, brain-workers) out of injection.

    Injection is default search: it runs on every prompt, so it hides what search hides.
    """
    # list(), not .fetchall(): it works on a sqlite3 cursor, an apsw cursor, and a test fake's list.
    columns = {row[1] for row in list(conn.execute("PRAGMA table_info(chunks)"))}
    return hidden_source_class_sql(f"{alias}.source_class") if "source_class" in columns else "1=1"


# NOT imported at module scope: brainlayer.pipeline.correction_detection pulls
# brainlayer.pipeline/__init__, and with it vector_store -> numpy/sqlite_vec and
# requests -- ~105ms this hook pays on every prompt Claude Code submits. Loaded
# lazily below, after the skip gates, so a skipped prompt pays none of it.
#
# State lives in a dict rather than module globals for two reasons: the
# memoisation then needs no `global` statement, and the import's own cost stays
# measurable so it can be kept out of the DEADLINE_MS search budget.
_LAZY = {"detect_correction": None, "import_ms": 0.0}


def lazy_import_ms():
    """Wall time this process has spent inside deferred imports."""
    return _LAZY["import_ms"]


def _phonetic():
    """brainlayer.phonetic, loaded for a Hebrew word only: its abydos package takes about 30 ms."""
    started = time.monotonic()
    from brainlayer import phonetic

    _LAZY["import_ms"] += (time.monotonic() - started) * 1000
    return phonetic


def detect_correction(prompt):
    impl = _LAZY["detect_correction"]
    if impl is None:
        started = time.monotonic()
        from brainlayer.pipeline.correction_detection import detect_correction as _impl

        impl = _LAZY["detect_correction"] = _impl
        _LAZY["import_ms"] += (time.monotonic() - started) * 1000
    return impl(prompt)


DEADLINE_MS = 450
RRF_K = 60
HIGH_CONFIDENCE_THRESHOLD = 0.015
MODERATE_CONFIDENCE_THRESHOLD = 0.010
LIGHT_CONFIDENCE_THRESHOLD = 0.005
MAX_ADAPTIVE_INJECTION = 3
MAX_HYBRID_CANDIDATES = 8
DEGRADED_PREFIX = "⚠️ DEGRADED: BrainLayer"
DEFAULT_EMBED_TIMEOUT_MS = 1000.0
HYBRID_IN_FLIGHT = _thread.allocate_lock()  # What threading.Lock() returns.


def degraded_notice(reason):
    return f"{DEGRADED_PREFIX} memory unavailable this session ({reason}) - operating without long-term memory."


def emit_degraded(reason):
    print(degraded_notice(reason))


def embed_timeout_ms():
    import math

    raw = os.environ.get("BRAINLAYER_EMBED_TIMEOUT_MS", str(DEFAULT_EMBED_TIMEOUT_MS))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_EMBED_TIMEOUT_MS
    if not math.isfinite(value) or value <= 0:
        return DEFAULT_EMBED_TIMEOUT_MS
    return min(value, 30_000.0)


def run_with_timeout(func, timeout_ms, *args, **kwargs):
    import queue
    import threading

    if not HYBRID_IN_FLIGHT.acquire(blocking=False):
        raise TimeoutError("hybrid search already in progress")

    results = queue.Queue(maxsize=1)

    def target():
        try:
            results.put((True, func(*args, **kwargs)))
        except BaseException as exc:
            results.put((False, exc))
        finally:
            HYBRID_IN_FLIGHT.release()

    thread = threading.Thread(target=target, name="brainlayer-hook-hybrid", daemon=True)
    try:
        thread.start()
    except Exception:
        HYBRID_IN_FLIGHT.release()
        raise
    thread.join(timeout_ms / 1000.0)
    if thread.is_alive():
        raise TimeoutError(f"hybrid search exceeded {timeout_ms:.0f}ms")

    ok, payload = results.get_nowait()
    if ok:
        return payload
    raise payload


# Prompts shorter than this are probably greetings/commands — skip search
MIN_PROMPT_LENGTH = 15
HEBREW_CANDIDATE_RE = re.compile(r"[\u0590-\u05FF]{2,}")
ENTITY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[\u0590-\u05FF]+")
_ENTITY_CACHE = None
_ENTITY_CACHE_DB_PATH = None
LOW_CONFIDENCE_FALLBACK_THRESHOLD = 0.30
LOW_CONFIDENCE_FALLBACK_MESSAGE = "No high-confidence memories found. Use brain_search() for deeper retrieval."
_KG_ENTITY_CHUNKS_RELATION_TYPE_CACHE = {}
AMBIGUOUS_SINGLE_TOKEN_ENTITY_TYPES = {"technology", "tool"}
OPERATIONAL_NOISE_MARKERS = (
    "<task-notification",
    "<tool-use-id",
    "<tool-result",
    "</tool-result",
    "toolu_",
    "tool_result",
    '"tool_use_id"',
    "'tool_use_id'",
)
MONITOR_TICK_RE = re.compile(r"^\s*(fleet|monitor|cron|loop)\s+tick\b.*$", re.IGNORECASE | re.DOTALL)
OUTPUT_FILE_ONLY_RE = re.compile(
    r"^\s*(?:output[-_ ]?file|output_path|artifact_path)\s*[:=]\s*\S+\s*$",
    re.IGNORECASE,
)

# Machine relays that arrive on UserPromptSubmit but are not questions: a worker
# report ping, a pane-to-pane message, a slash-command envelope. Measured over
# 4,759 paired fires in a 30-day transcript window these are 12.0% of fires and
# 10.0% of injected chars, and none of them is a prompt memory can answer.
#
# A prefix alone is NOT enough to call something a relay -- a prompt may open by
# quoting one of these tokens while asking about it. Each shape therefore has to
# carry the structure that makes it a real envelope: a closing tag, an attribute,
# or the path the ping points at.
RELAY_CLOSING_TAGS = (
    ("<command-name", "</command-name>"),
    ("<local-command", "</local-command"),
    ("<system-reminder", "</system-reminder>"),
)
# `[report] changed — read /Users/.../report.md` -- the ping is only a ping if it
# names the file it wants read.
REPORT_RELAY_RE = re.compile(r"^\[report\]\s+\S+.*?[/\\]\S", re.DOTALL)
CROSS_SESSION_TAG = "<cross-session-message"
CROSS_SESSION_PREAMBLE = "another claude session sent a message:"
# The real cmux shape carries a `from=` attribute naming the sending socket.
CROSS_SESSION_ATTR_RE = re.compile(r"<cross-session-message\s[^>]*\bfrom=", re.DOTALL)
# How far into the payload a cross-session envelope may start. The real shape is
# a one-line preamble then the tag, so a short window keeps a human prompt that
# merely quotes the tag from being skipped.
CROSS_SESSION_WINDOW = 200


def is_relay_envelope(prompt: str) -> bool:
    """Return True only for a relay that carries its envelope structure."""
    normalized = prompt.strip().lower()

    for prefix, closing in RELAY_CLOSING_TAGS:
        if normalized.startswith(prefix):
            return closing in normalized

    if normalized.startswith("[report]"):
        return bool(REPORT_RELAY_RE.match(prompt.strip()))

    head = normalized[:CROSS_SESSION_WINDOW]
    if CROSS_SESSION_PREAMBLE in head:
        return CROSS_SESSION_TAG in normalized
    if CROSS_SESSION_TAG in head:
        return bool(CROSS_SESSION_ATTR_RE.search(normalized))

    return False


def is_operational_noise_prompt(prompt: str) -> bool:
    """Return True for hook payloads that are operational envelopes, not user prompts."""
    if not prompt:
        return False

    normalized = prompt.strip().lower()
    if not normalized:
        return False

    starts_like_envelope = normalized.startswith(("<task-notification", "<tool-result", "<tool-use-id"))
    if starts_like_envelope and any(marker in normalized for marker in OPERATIONAL_NOISE_MARKERS):
        return True

    if is_relay_envelope(prompt):
        return True

    if MONITOR_TICK_RE.fullmatch(normalized):
        return True

    if OUTPUT_FILE_ONLY_RE.match(prompt):
        return True

    return False


# A short prompt with almost no content words is conversational ("Nope.", "you
# closable?", "you forgot the -E") or a bare path handoff ("Read and follow
# /Users/..."). Neither is answerable from memory: over the same 30-day window
# these are 4.9% of fires and 4.8% of injected chars, and the entity rows they
# do produce match filesystem-path tokens (`etanheyman`, `gits`) rather than
# anything the prompt is about.
SHORT_PROMPT_MAX_WORDS = 12
SHORT_PROMPT_MAX_KEYWORDS = 1
# Routes that search short prompts on purpose and must not be swept up: follow_up
# rewrites the query from session context, entity_lookup and hebrew_query are
# already narrow.
SHORT_PROMPT_EXEMPT_ROUTES = frozenset({"follow_up", "entity_lookup", "hebrew_query"})


def is_low_signal_short_prompt(prompt: str, classification: str, keywords) -> bool:
    """Return True for a short prompt carrying too little to search on."""
    if classification in SHORT_PROMPT_EXEMPT_ROUTES:
        return False
    if len(prompt.split()) >= SHORT_PROMPT_MAX_WORDS:
        return False
    return len(keywords) <= SHORT_PROMPT_MAX_KEYWORDS


def get_session_context(conn, session_id: str, limit: int = 3) -> list[str]:
    """Get recent user message content from current session for query augmentation.

    Returns list of content strings from the most recent user messages,
    ordered newest-first.
    """
    if not session_id or not conn:
        return []
    try:
        rows = conn.execute(
            """SELECT content FROM chunks
               WHERE source_file LIKE ? AND content_type = 'user_message'
               ORDER BY created_at DESC LIMIT ?""",
            (f"%{session_id}%", limit),
        ).fetchall()
        return [row[0] for row in rows if row[0]]
    except Exception:
        return []


def extract_context_keywords(context_messages: list[str], max_keywords: int = 8) -> list[str]:
    """Extract meaningful keywords from recent session messages for query augmentation."""
    words = []
    for msg in context_messages:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", msg)
        for token in tokens:
            lowered = token.lower()
            if lowered not in STOP_WORDS:
                words.append(lowered)

    seen = set()
    unique = []
    for word in words:
        if word not in seen:
            seen.add(word)
            unique.append(word)
        if len(unique) >= max_keywords:
            break

    return unique


def should_activate():
    """Conditional activation gate — skip hook when not needed.

    Checks (in order, cheapest first):
    1. BRAINLAYER_HOOKS_DISABLED=1 env var → skip all BrainLayer hooks
    2. Non-interactive mode (--print) → skip memory search
    3. BRAINLAYER_HOOKS_LIGHT=1 → reduce to 2 results (overnight workers)

    Returns (activate: bool, light_mode: bool).
    """
    if os.environ.get("BRAINLAYER_HOOKS_DISABLED") == "1":
        return False, False

    if os.environ.get("CLAUDE_NON_INTERACTIVE") == "1":
        return False, False

    light = os.environ.get("BRAINLAYER_HOOKS_LIGHT") == "1"

    return True, light


# Trigger words that activate deep mode (more results)
DEEP_TRIGGERS = {
    "remember",
    "last time",
    "previous",
    "previously",
    "before",
    "history",
    "earlier",
    "we discussed",
    "we decided",
    "we talked",
    "recall",
    "forgot",
    "what was",
    "what were",
    "when did",
    "how did",
    "brainlayer",
}

# Keywords that signal assumption-prone prompts (personal facts, biography, specs)
# When detected: inject a search-before-assume reminder.
# Source: Phase 3 session mining — agents assumed M4 Max (wrong), tax history (wrong),
# Rina Tour (voice transcription error). All would have been caught by brain_search.
ASSUME_TRIGGERS = {
    "hardware",
    "laptop",
    "macbook",
    "machine",
    "specs",
    "ram",
    "cpu",
    "biography",
    "background",
    "tax",
    "salary",
    "income",
    "family",
    "partner",
    "wife",
    "girlfriend",
    "husband",
    "birthday",
    "age",
    "born",
    "address",
    "apartment",
    "city",
    "neighborhood",
    "research prompt",
    "research summary",
}

# Common English stop words to skip during keyword extraction
STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "it",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "and",
    "or",
    "but",
    "not",
    "with",
    "this",
    "that",
    "from",
    "by",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "can",
    "shall",
    "must",
    "need",
    "let",
    "me",
    "my",
    "i",
    "you",
    "your",
    "we",
    "our",
    "they",
    "them",
    "their",
    "he",
    "she",
    "his",
    "her",
    "its",
    "if",
    "then",
    "else",
    "when",
    "where",
    "how",
    "what",
    "which",
    "who",
    "why",
    "so",
    "just",
    "also",
    "very",
    "too",
    "up",
    "out",
    "about",
    "into",
    "over",
    "after",
    "some",
    "any",
    "all",
    "no",
    "yes",
    "ok",
    "okay",
    "please",
    "thanks",
    "thank",
    "hey",
    "hi",
    "hello",
    "sure",
    "right",
    "well",
    "now",
    "here",
    "there",
    "like",
    "want",
    "think",
    "know",
    "see",
    "look",
    "make",
    "take",
    "get",
    "go",
    "come",
    "use",
    "try",
    "help",
    "tell",
    "give",
    "show",
    "work",
    "call",
    "run",
    "set",
    "add",
    "put",
    "keep",
    "find",
    "read",
    "write",
    "create",
    "build",
    "check",
    "start",
    "stop",
    "change",
    "move",
    "open",
    "close",
    "new",
    "old",
    "good",
    "bad",
    "big",
    "small",
    "first",
    "last",
    "next",
    "more",
    "less",
    "much",
    "many",
    "each",
    "every",
    "other",
    "same",
    "different",
    "own",
    "still",
    "already",
    "again",
    "even",
    "really",
    "actually",
    "probably",
    "maybe",
    "file",
    "thing",
    "way",
    "something",
    "anything",
}

_CANONICAL_DB = os.path.expanduser("~/.local/share/brainlayer/brainlayer.db")


def get_db_path():
    env = os.environ.get("BRAINLAYER_DB")
    path = os.path.expanduser(env) if env else _CANONICAL_DB
    return path if os.path.isfile(path) else None


def is_deep_mode(prompt_lower):
    for trigger in DEEP_TRIGGERS:
        if trigger in prompt_lower:
            return True
    return False


def extract_keywords(prompt):
    """Extract meaningful keywords from the prompt for FTS5 search."""
    # Remove URLs, paths, code blocks
    text = re.sub(r"https?://\S+", "", prompt)
    text = re.sub(r"[/~]\S+", "", text)
    text = re.sub(r"`[^`]+`", "", text)

    # Extract words (keep hyphens for compound terms like "6pm-mini")
    words = re.findall(r"[a-zA-Z0-9][\w-]*", text.lower())

    # Filter out stop words and short words
    keywords = []
    seen = set()
    for w in words:
        if w not in STOP_WORDS and len(w) >= 2 and w not in seen:
            keywords.append(w)
            seen.add(w)

    return keywords[:8]  # Cap at 8 keywords for FTS5 performance


HEBREW_WORD_RE = re.compile(r"[\u0590-\u05FF]{2,}")
HEBREW_PREFIXES = set("בלמשהוכ")


def strip_hebrew_prefix(text):
    """Strip common Hebrew prefixes for alias-friendly matching."""
    if not text or len(text) < 3:
        return text
    if text[0] in HEBREW_PREFIXES:
        return text[1:]
    return text


def extract_hebrew_keywords(prompt):
    """Extract Hebrew tokens and prefix-stripped variants for recall."""
    keywords = []
    seen = set()
    for word in HEBREW_WORD_RE.findall(prompt):
        for candidate in (word, strip_hebrew_prefix(word)):
            if len(candidate) >= 2 and candidate not in seen:
                keywords.append(candidate)
                seen.add(candidate)
    return keywords[:8]


def truncate(text, max_chars=80):
    # Clean up multi-line content for compact display
    text = re.sub(r"\n+", " | ", text.strip())
    if len(text) <= max_chars:
        return text
    candidate = text[:max_chars]
    sentence_matches = list(re.finditer(r"[.!?](?=(?:\s|$))", candidate))
    if sentence_matches:
        return candidate[: sentence_matches[-1].end()] + "..."
    return candidate.rsplit(" ", 1)[0] + "..."


def search_elapsed_ms(start):
    """Elapsed ms measured against the DEADLINE_MS search budget.

    Deferred-import time is subtracted out. It is startup cost, not search cost,
    and before this hook deferred those imports the same milliseconds were spent
    at module load, where `start` -- captured inside main() -- never saw them.
    Charging them to the deadline would let one slow first import silently
    suppress entity detection and FTS, which is the one thing the deadline must
    not do.
    """
    return elapsed_ms(start) - lazy_import_ms()


def elapsed_ms(start):
    return (time.monotonic() - start) * 1000


def _get_connection_cache_key(conn):
    if conn is None:
        return str(paths.get_db_path())

    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        rows = []

    for row in rows:
        if len(row) >= 3 and row[2]:
            return row[2]

    return f"conn:{id(conn)}"


def _kg_entity_chunks_has_relation_type(conn):
    cache_key = _get_connection_cache_key(conn)
    cached = _KG_ENTITY_CHUNKS_RELATION_TYPE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(kg_entity_chunks)").fetchall()}
    except sqlite3.Error:
        columns = set()

    has_column = "relation_type" in columns
    _KG_ENTITY_CHUNKS_RELATION_TYPE_CACHE[cache_key] = has_column
    return has_column


INJECT_TYPES = ("person", "company", "agent", "project", "technology", "tool")
_TYPE_SLOTS = ", ".join("?" * len(INJECT_TYPES))
_ALL_ENTITIES_SQL = f"SELECT id, name, entity_type FROM kg_entities WHERE entity_type IN ({_TYPE_SLOTS})"
_ALL_ALIASES_SQL = f"""
    SELECT a.alias, e.id, e.name, e.entity_type
    FROM kg_entity_aliases a
    JOIN kg_entities e ON a.entity_id = e.id
    WHERE e.entity_type IN ({_TYPE_SLOTS})
"""
# When two entities share a name, the first row of the full read wins, and SQLite's choice of
# index decides which row that is. Each known choice, with the sort key that gives its order.
_ENTITY_ORDERS = {
    "SEARCH kg_entities USING INDEX idx_kg_entities_type (entity_type=?)": lambda row: (row[3], row[4]),
    "SCAN kg_entities": lambda row: row[4],
}
_ALIAS_ORDERS = {
    "SEARCH e USING INDEX idx_kg_entities_type (entity_type=?)"
    " | SEARCH a USING INDEX idx_kg_alias_entity (entity_id=?)": lambda row: (row[3], row[4], row[5]),
    "SCAN e | SEARCH a USING INDEX idx_kg_alias_entity (entity_id=?)": lambda row: (row[4], row[5]),
    "SCAN a USING COVERING INDEX sqlite_autoindex_kg_entity_aliases_1"
    " | SEARCH e USING INDEX sqlite_autoindex_kg_entities_1 (id=?)": lambda row: (row[0], row[1]),
}
# Every character str.split() cuts at, as index ranges: a stored name may start with one.
_SPACE_RANGES = (
    ("\t", "\x0e"),
    ("\x1c", "!"),
    ("\x85", "\x86"),
    ("\xa0", "\xa1"),
    ("\u1680", "\u1681"),
    ("\u2000", "\u200b"),
    ("\u2028", "\u202a"),
    ("\u202f", "\u2030"),
    ("\u205f", "\u2060"),
    ("\u3000", "\u3001"),
)
_NAME_START = 3
# Past this many different word starts (a pasted log), one full read is the cheaper look-up.
_MAX_NAME_STARTS = 500
_SQL_BATCH = 100


def _name_ranges(words):
    """Index ranges holding every stored name that starts with one of these lower-case words."""
    ranges = list(_SPACE_RANGES)
    for start in {word[:_NAME_START] for word in words}:
        # Outside ASCII only the Kelvin sign lowers to a character a prompt word can hold.
        cases = [{char, char.upper(), "\u212a"} if char == "k" else {char, char.upper()} for char in start]
        for chars in itertools.product(*cases):
            low = "".join(chars)
            ranges.append((low, low[:-1] + chr(ord(low[-1]) + 1)))
    return ranges


def _batches(items):
    for index in range(0, len(items), _SQL_BATCH):
        yield items[index : index + _SQL_BATCH]


def _rowids_named_with(conn, table, column, words):
    """Rows whose name uses only words of the prompt, read from the name index alone."""
    rowids = set()
    for batch in _batches(_name_ranges(words)):
        where = " OR ".join([f"({column} >= ? AND {column} < ?)"] * len(batch))
        for rowid, name in conn.execute(
            f"SELECT rowid, {column} FROM {table} WHERE {where}", [bound for pair in batch for bound in pair]
        ).fetchall():
            if words.issuperset(name.lower().split()):
                rowids.add(rowid)
    return list(rowids)


def _names_in_prompt(conn, words, sql, orders, table, column, columns):
    """The rows of the full read `sql` that this prompt can match, in the order it gives them.

    None when that order is not known: the caller then does the full read.
    """
    rows = []
    for batch in _batches(_rowids_named_with(conn, table, column, words)):
        slots = ", ".join("?" * len(batch))
        rows += conn.execute(
            columns.format(slots=slots, types=_TYPE_SLOTS),
            (*batch, *INJECT_TYPES),
        ).fetchall()
    if len({_normalize_name(row[0]) for row in rows}) < len(rows):
        plan = " | ".join(step[3] for step in conn.execute(f"EXPLAIN QUERY PLAN {sql}", INJECT_TYPES).fetchall())
        if plan not in orders:
            return None
        rows.sort(key=orders[plan])
    return rows


def _normalize_name(name):
    return " ".join(str(name).lower().split())


def _by_name(rows):
    """Group (stored name, id, name, type) rows by normalized name; also the longest name in words."""
    by_name = {}
    longest = 1
    for stored, entity_id, name, entity_type, *_ in rows:
        normalized = _normalize_name(stored)
        if not normalized:
            continue
        by_name.setdefault(normalized, []).append({"id": entity_id, "name": name, "entity_type": entity_type})
        longest = max(longest, len(normalized.split()))
    return by_name, longest


def _load_entity_cache(conn=None, words=None):
    """Entity and alias names by normalized name: all of them, or only those `words` can spell."""
    global _ENTITY_CACHE, _ENTITY_CACHE_DB_PATH

    db_key = _get_connection_cache_key(conn)
    if words is not None and len({word[:_NAME_START] for word in words}) > _MAX_NAME_STARTS:
        words = None
    cache_key = db_key if words is None else (db_key, words)
    if _ENTITY_CACHE is not None and _ENTITY_CACHE_DB_PATH in (db_key, cache_key):
        return _ENTITY_CACHE

    close_conn = False
    if conn is None:
        conn = sqlite3.connect(paths.get_db_path())
        close_conn = True

    try:
        entities = aliases = None
        if words is not None:
            entities = _names_in_prompt(
                conn,
                words,
                _ALL_ENTITIES_SQL,
                _ENTITY_ORDERS,
                "kg_entities",
                "name",
                "SELECT name, id, name, entity_type, rowid FROM kg_entities"
                " WHERE rowid IN ({slots}) AND +entity_type IN ({types})",
            )
        if entities is None:
            entities = [
                (name, entity_id, name, entity_type)
                for entity_id, name, entity_type in conn.execute(_ALL_ENTITIES_SQL, INJECT_TYPES).fetchall()
            ]

        alias_table_exists = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kg_entity_aliases' LIMIT 1"
            ).fetchall()
        )
        if not alias_table_exists:
            aliases = []
        elif words is not None:
            aliases = _names_in_prompt(
                conn,
                words,
                _ALL_ALIASES_SQL,
                _ALIAS_ORDERS,
                "kg_entity_aliases",
                "alias",
                "SELECT a.alias, e.id, e.name, e.entity_type, e.rowid, a.rowid"
                " FROM kg_entity_aliases a CROSS JOIN kg_entities e ON e.id = a.entity_id"
                " WHERE a.rowid IN ({slots}) AND +e.entity_type IN ({types})",
            )
        if aliases is None:
            aliases = conn.execute(_ALL_ALIASES_SQL, INJECT_TYPES).fetchall()

        entities_by_name, max_name_tokens = _by_name(entities)
        aliases_by_name, max_alias_tokens = _by_name(aliases)
        _ENTITY_CACHE = {
            "entities_by_name": entities_by_name,
            "aliases_by_name": aliases_by_name,
            "max_name_tokens": max_name_tokens,
            "max_alias_tokens": max_alias_tokens,
        }
        _ENTITY_CACHE_DB_PATH = cache_key
    except sqlite3.Error:
        _ENTITY_CACHE = {
            "entities_by_name": {},
            "aliases_by_name": {},
            "max_name_tokens": 1,
            "max_alias_tokens": 1,
        }
    finally:
        if close_conn:
            conn.close()

    return _ENTITY_CACHE


def _iter_prompt_tokens(prompt):
    return [(match.group(0), match.group(0).lower()) for match in ENTITY_TOKEN_RE.finditer(prompt)]


def _match_entity_spans(tokens, candidates_by_name, max_tokens, inject_types, seen_ids):
    matched = []
    index = 0

    while index < len(tokens):
        found = None
        max_span = min(max_tokens, len(tokens) - index)
        for span in range(max_span, 0, -1):
            normalized = " ".join(token[1] for token in tokens[index : index + span])
            for candidate in candidates_by_name.get(normalized, []):
                if candidate["entity_type"] not in inject_types or candidate["id"] in seen_ids:
                    continue
                if span == 1 and candidate["entity_type"] in AMBIGUOUS_SINGLE_TOKEN_ENTITY_TYPES:
                    continue
                found = candidate
                break
            if found:
                index += span
                break

        if found:
            seen_ids.add(found["id"])
            matched.append(found)
            continue

        index += 1

    return matched


def detect_entities_in_prompt(prompt, conn=None):
    """Detect known KG entity names in the prompt.

    Reads the KG entity names this prompt's words can spell and performs
    case-insensitive hash-table lookups over contiguous prompt token spans.
    Multi-word names are matched longest-first.
    """
    inject_types = set(INJECT_TYPES)
    tokens = _iter_prompt_tokens(prompt)
    if not tokens:
        return []

    cache = _load_entity_cache(conn, frozenset(token[1] for token in tokens))
    seen_ids = set()

    matched = _match_entity_spans(
        tokens,
        cache["entities_by_name"],
        cache["max_name_tokens"],
        inject_types,
        seen_ids,
    )
    alias_matches = _match_entity_spans(
        tokens,
        cache["aliases_by_name"],
        cache["max_alias_tokens"],
        inject_types,
        seen_ids,
    )
    matched.extend(alias_matches)

    hebrew_words = [candidate for candidate, _ in tokens if HEBREW_CANDIDATE_RE.search(candidate)]
    if conn is None or not hebrew_words:
        return matched

    try:
        phonetic_rows = conn.execute(
            """
            SELECT e.id, e.name, e.entity_type, a.alias
            FROM kg_entity_aliases a
            JOIN kg_entities e ON a.entity_id = e.id
            WHERE a.alias_type = 'phonetic'
            """
        ).fetchall()
    except sqlite3.Error:
        return matched

    phonetic = _phonetic()
    for candidate in hebrew_words:
        query_tokens = phonetic.phonetic_tokens(candidate)
        if not query_tokens:
            continue
        query_key = phonetic.phonetic_key(candidate)
        best_row = None
        best_score = 0.0
        for row in phonetic_rows:
            entity_id, name, entity_type, alias = row
            if entity_type not in inject_types or entity_id in seen_ids:
                continue
            alias_tokens = {token for token in str(alias).split() if token}
            if not alias_tokens:
                continue
            overlap = query_tokens & alias_tokens
            if not overlap:
                continue
            score = len(overlap) / len(query_tokens | alias_tokens)
            if alias == query_key:
                score = 1.0
            if score > best_score:
                best_score = score
                best_row = row
        if best_row:
            entity_id, name, entity_type, _ = best_row
            seen_ids.add(entity_id)
            matched.append({"id": entity_id, "name": name, "entity_type": entity_type})

    return matched


def _active_visible_chunk_sql(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
    clauses = lifecycle_active_clauses_present(columns, "c")
    if "source_class" in columns:
        clauses.append(hidden_source_class_sql("c.source_class"))
    return " AND ".join(clauses) or "1=1"


def get_entity_chunks(entity_id, conn, limit=3):
    """Get top linked chunk summaries for an entity."""
    try:
        relation_filter = ""
        if _kg_entity_chunks_has_relation_type(conn):
            relation_filter = "AND COALESCE(ec.relation_type, '') != 'co_occurs_with'"

        # Best link first, one note at a time: joining and then sorting read every note linked to
        # the entity, and a busy entity has thousands.
        links = conn.execute(
            f"""
            SELECT ec.chunk_id
            FROM kg_entity_chunks ec
            WHERE ec.entity_id = ?
              {relation_filter}
            ORDER BY ec.relevance DESC
            """,
            (entity_id,),
        )
        note_sql = f"""
            SELECT c.content, c.created_at, c.project, c.id
            FROM chunks c
            WHERE c.id = ?
              AND {_active_visible_chunk_sql(conn)}
              AND COALESCE(c.project, '') != 'eval-sandbox'
              AND COALESCE(c.tags, '') NOT LIKE '%"eval-test"%'
        """
        rows = []
        for (chunk_id,) in links:
            rows += conn.execute(note_sql, (chunk_id,)).fetchall()
            if len(rows) >= limit:
                break
        return rows[:limit]
    except sqlite3.Error:
        return []


def _parse_tags(tags):
    if tags is None:
        return []
    if isinstance(tags, list):
        return [str(tag) for tag in tags]
    if isinstance(tags, str):
        try:
            parsed = json.loads(tags)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(tag) for tag in parsed]
        return [part.strip() for part in tags.split(",") if part.strip()]
    return []


def filter_pollution_rows(rows):
    """Exclude eval/test chunks from prompt injection."""
    filtered = []
    for row in rows:
        if row.get("project") == "eval-sandbox":
            continue
        if "eval-test" in _parse_tags(row.get("tags")):
            continue
        filtered.append(row)
    return filtered


def strategic_reorder(rows):
    """Place best result first and second-best last for U-shaped attention."""
    if len(rows) < 3:
        return list(rows)
    ordered = list(rows)
    best = ordered[0]
    second = ordered[1]
    middle = ordered[2:]
    return [best, *middle, second]


def select_adaptive_injection_rows(rows, entity_count=0, light_mode=False):
    """Select 0-3 rows based on RRF score thresholds."""
    del entity_count  # Reserved for future tuning of entity-card budgets.

    filtered = filter_pollution_rows(rows)
    if not filtered:
        return []

    sorted_rows = sorted(filtered, key=lambda row: row.get("rrf_score", 0.0), reverse=True)
    top_score = sorted_rows[0].get("rrf_score", 0.0)

    if top_score < LIGHT_CONFIDENCE_THRESHOLD:
        return []

    if top_score > HIGH_CONFIDENCE_THRESHOLD:
        high_confidence = [row for row in sorted_rows if row.get("rrf_score", 0.0) > HIGH_CONFIDENCE_THRESHOLD]
        selected = high_confidence[:3]
        if len(selected) < 2:
            selected = sorted_rows[: min(2, len(sorted_rows))]
    elif top_score >= MODERATE_CONFIDENCE_THRESHOLD:
        selected = [row for row in sorted_rows if row.get("rrf_score", 0.0) >= MODERATE_CONFIDENCE_THRESHOLD][
            :MAX_ADAPTIVE_INJECTION
        ]
    else:
        selected = [sorted_rows[0]]

    if light_mode:
        selected = selected[:2]

    return strategic_reorder(selected[:MAX_ADAPTIVE_INJECTION])


def build_low_confidence_fallback(rows):
    if not rows:
        return LOW_CONFIDENCE_FALLBACK_MESSAGE

    top_row = rows[0]
    if isinstance(top_row, dict):
        relevance = top_row.get("relevance")
        if relevance is None:
            relevance = top_row.get("rrf_score")
    else:
        relevance = None

    if relevance is not None and relevance < LOW_CONFIDENCE_FALLBACK_THRESHOLD:
        return LOW_CONFIDENCE_FALLBACK_MESSAGE

    return None


def _ensure_src_on_syspath():
    src_path = Path(__file__).resolve().parents[1] / "src"
    if src_path.exists():
        src_str = str(src_path)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


def run_hybrid_search(prompt, db_path, keywords, limit):
    """Run hybrid search and return scored rows suitable for adaptive injection."""
    _ensure_src_on_syspath()

    from brainlayer._helpers import _escape_fts5_query
    from brainlayer.embeddings import get_embedding_model
    from brainlayer.vector_store import VectorStore

    query_text = " ".join(keywords) if keywords else prompt
    model = get_embedding_model()
    query_embedding = model.embed_query(prompt)

    store = VectorStore(Path(db_path), readonly=True)
    try:
        semantic_limit = limit * 3
        if getattr(store, "_binary_index_available", False):
            semantic = store._binary_search(query_embedding=query_embedding, n_results=semantic_limit)
            semantic = store._rerank_binary_results_with_float(query_embedding, semantic)
        else:
            semantic = store.search(query_embedding=query_embedding, n_results=semantic_limit)

        semantic_ranks = {}
        semantic_rows = {}
        for idx, chunk_id in enumerate(semantic["ids"][0]):
            if not chunk_id or chunk_id in semantic_ranks:
                continue
            meta = (semantic["metadatas"][0][idx] or {}).copy()
            semantic_ranks[chunk_id] = idx
            semantic_rows[chunk_id] = {
                "id": chunk_id,
                "content": semantic["documents"][0][idx],
                "importance": meta.get("importance"),
                "project": meta.get("project"),
                "tags": meta.get("tags"),
                "created_at": meta.get("created_at"),
            }

        fts_ranks = {}
        fts_rows = {}
        fts_query = _escape_fts5_query(query_text)
        if fts_query:
            cursor = store._read_cursor()
            visible_sql = visible_source_class_sql(cursor)
            fts_results = list(
                cursor.execute(
                    f"""
                    SELECT f.chunk_id, c.content, c.importance, c.project, c.tags, c.created_at
                    FROM chunks_fts f
                    JOIN chunks c ON c.id = f.chunk_id
                    WHERE chunks_fts MATCH ?
                      AND {visible_sql}
                      AND COALESCE(c.project, '') != 'eval-sandbox'
                      AND COALESCE(c.tags, '') NOT LIKE '%"eval-test"%'
                      AND c.superseded_by IS NULL
                      AND c.aggregated_into IS NULL
                      AND c.archived_at IS NULL
                    ORDER BY f.rank
                    LIMIT ?
                    """,
                    (fts_query, semantic_limit),
                )
            )
            for idx, row in enumerate(fts_results):
                chunk_id, content, importance, project, tags, created_at = row
                if chunk_id in fts_ranks:
                    continue
                fts_ranks[chunk_id] = idx
                fts_rows[chunk_id] = {
                    "id": chunk_id,
                    "content": content,
                    "importance": importance,
                    "project": project,
                    "tags": tags,
                    "created_at": created_at,
                }

        merged = []
        for chunk_id in set(semantic_ranks) | set(fts_ranks):
            score = 0.0
            if chunk_id in semantic_ranks:
                score += 1.0 / (RRF_K + semantic_ranks[chunk_id])
            if chunk_id in fts_ranks:
                score += 1.0 / (RRF_K + fts_ranks[chunk_id])

            row = semantic_rows.get(chunk_id, fts_rows.get(chunk_id))
            if row is None:
                continue
            merged.append(
                {
                    **row,
                    "rrf_score": score,
                }
            )

        return sorted(filter_pollution_rows(merged), key=lambda row: row["rrf_score"], reverse=True)
    finally:
        store.close()


def run_fts_search(db_path, keywords, limit):
    """Current FTS-only fallback path."""
    conn = sqlite3.connect(f"{Path(db_path).absolute().as_uri()}?mode=ro", uri=True, timeout=1)
    try:
        conn.execute("PRAGMA busy_timeout=1000")
        conn.execute("PRAGMA query_only=true")
        fts_query = " OR ".join(f'"{kw}"' for kw in keywords)
        rows = conn.execute(
            f"""
            SELECT c.id, c.content, c.importance, c.project, c.tags, c.created_at
            FROM chunks_fts f
            JOIN chunks c ON c.id = f.chunk_id
            WHERE chunks_fts MATCH ?
              AND {_active_visible_chunk_sql(conn)}
              AND COALESCE(c.project, '') != 'eval-sandbox'
              AND COALESCE(c.tags, '') NOT LIKE '%"eval-test"%'
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [
            {
                "id": chunk_id,
                "content": content,
                "importance": importance,
                "project": project,
                "tags": tags,
                "created_at": created_at,
                "rrf_score": 0.0,
            }
            for chunk_id, content, importance, project, tags, created_at in rows
        ]
    finally:
        conn.close()


def search_prompt_chunks(prompt, db_path, keywords, limit):
    """Search with hybrid first, then fall back to FTS-only behavior."""
    try:
        return run_with_timeout(run_hybrid_search, embed_timeout_ms(), prompt, db_path, keywords, limit), True
    except Exception:
        return run_fts_search(db_path, keywords, limit), False


def _ensure_injection_event_schema(conn):
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(injection_events)").fetchall()}
    for column_name, definition in (
        ("latency_ms", "INTEGER NOT NULL DEFAULT 0"),
        ("mode", "TEXT NOT NULL DEFAULT 'normal'"),
        ("entities_detected", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if column_name in existing_columns:
            continue
        try:
            conn.execute(f"ALTER TABLE injection_events ADD COLUMN {column_name} {definition}")
        except sqlite3.Error:
            pass


def record_injection_event(
    db_path,
    session_id,
    prompt,
    chunk_ids,
    token_count,
    *,
    latency_ms=0,
    mode="normal",
    entities_detected=0,
):
    """Best-effort write of an injection event for BrainBar's live viewer."""
    if not db_path or not session_id:
        return

    try:
        from brainlayer.number_mask import mask_for_storage
        from brainlayer.pipeline.secret_scrub import scrub_secrets
    except ImportError:
        return
    try:
        # Scan the complete prompt before truncation can sever a token shape.
        prompt = scrub_secrets(prompt).text
    except Exception:
        return  # Best-effort telemetry must fail closed without blocking a prompt.
    try:
        prompt = mask_for_storage(prompt)
    except Exception as exc:
        print(f"brainlayer-prompt-search: number mask failed ({type(exc).__name__}); event dropped", file=sys.stderr)
        return

    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=2)
        conn.execute("PRAGMA busy_timeout=2000")
        _ensure_injection_event_schema(conn)
        conn.execute(
            """
            INSERT INTO injection_events (
                session_id, query, chunk_ids, token_count, latency_ms, mode, entities_detected
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                prompt[:1000],
                json.dumps(chunk_ids or []),
                token_count,
                int(latency_ms),
                mode,
                int(entities_detected),
            ),
        )
        if hasattr(conn, "commit"):
            conn.commit()
    except (sqlite3.Error, AttributeError):
        pass
    finally:
        if conn is not None:
            conn.close()


def record_prompt_classification(session_id, prompt, classification):
    """Best-effort JSONL logging for route analysis without DB writes."""
    if not prompt:
        return

    record_prompt_event(prompt_log_path(), session_id, prompt, classification=classification)


def prompt_log_path():
    return os.environ.get(
        "BRAINLAYER_PROMPT_CLASSIFICATION_LOG",
        os.path.expanduser("~/.local/share/brainlayer/prompt_classification_events.jsonl"),
    )


def record_prompt_event(log_path, session_id, prompt, **fields):
    append_event(
        log_path,
        lambda: {"session_id": session_id, "prompt_hash": sha256(prompt.encode("utf-8")).hexdigest(), **fields},
    )


def append_event(log_path, fields):
    """Best-effort: `fields` is called in here, so a prompt that cannot be encoded only loses its row."""
    try:
        parent = Path(log_path).parent
        if hasattr(paths, "mkdir_runtime_directory"):
            paths.mkdir_runtime_directory(parent)
        else:  # A copied hook may run against the preceding keg.
            root = Path.home() / ".local/share/brainlayer"
            if parent == root or root in parent.parents:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
            parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({**fields(), "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n")
    except (OSError, ValueError, TypeError):
        pass


def entity_cards_enabled():
    override = os.environ.get("BRAINLAYER_ENTITY_CARDS")
    if override in {"on", "off"}:
        return override == "on"
    try:
        return not os.path.exists(os.path.expanduser("~/.config/brainlayer/entity-cards-off"))
    except (OSError, ValueError):
        return True


def build_fts_query(keywords):
    return " OR ".join(f'"{kw}"' for kw in keywords)


def fetch_matching_chunks(conn, fts_query, limit, date_from=None):
    active_sql = _active_visible_chunk_sql(conn)
    extra_sql = ""
    params = [fts_query]
    if date_from:
        extra_sql = "AND c.created_at >= ?"
        params.append(date_from)
    params.append(limit)

    return conn.execute(
        f"""
        SELECT c.id, c.content, c.importance, c.project, c.tags, c.created_at
        FROM chunks_fts f
        JOIN chunks c ON c.id = f.chunk_id
        WHERE chunks_fts MATCH ? AND {active_sql}
        {extra_sql}
        ORDER BY rank
        LIMIT ?
        """,
        params,
    ).fetchall()


def inject_entity_context(lines, prompt, conn, card_lines):
    entities = detect_entities_in_prompt(prompt, conn)
    for entity in entities[:2]:
        etype = entity["entity_type"]
        ename = entity["name"]
        card_lines[len(lines)] = ("entity", entity["id"])
        lines.append(f"[Entity: {ename} -- {etype}]")
        entity_chunks = get_entity_chunks(entity["id"], conn, limit=1)
        for content, created_at, project, chunk_id in entity_chunks:
            card_lines[len(lines)] = ("chunk", chunk_id)
            date = created_at[:10] if created_at else "?"
            proj = f" ({project})" if project else ""
            lines.append(f"- [{date}{proj}] {truncate(content, max_chars=120)}")
    return entities


def correction_notice(category):
    return (
        f"[Correction detected: {category}] "
        f"Store this correction with brain_store(tags=['correction', 'correction:{category}', 'auto-detected'])."
    )


# Ceiling on what one prompt may inject. The observed 30-day distribution already
# sits under this (p99 635, max 857 chars over 5,360 fires), so this is a bound
# against regression -- an entity or result-count change that grows output can no
# longer grow it without limit -- not a saving on today's traffic.
MAX_INJECTION_CHARS = 600
_CAP_NOTE = "[+{dropped} more in BrainLayer -- use brain_search for the rest]"
# The note's own length plus the newline that joins it, derived rather than
# written down: a hand-set reserve was one char short and let a full budget push
# the total to 602. Sized for a 4-digit count, far past the 5 lines this hook
# can produce.
_CAP_NOTE_RESERVE = len(_CAP_NOTE.format(dropped=9999)) + 1


def cap_injection(lines, max_chars=MAX_INJECTION_CHARS):
    """Hold injected output to max_chars, cutting only at line boundaries.

    Returns `(kept, dropped)` -- the lines to print, and how many original lines
    were cut. Callers need `dropped` because a result the agent never saw must
    not be registered as injected.

    Dropped lines are replaced by a one-line pointer, so the agent still knows
    more is there. The first line is always kept: a cap must never turn a search
    that found something into an injection of nothing.
    """
    if not lines:
        return list(lines), 0
    if len("\n".join(lines)) <= max_chars:
        return list(lines), 0

    budget = max_chars - _CAP_NOTE_RESERVE
    kept = [lines[0]]
    used = len(lines[0])
    for line in lines[1:]:
        if used + 1 + len(line) > budget:
            break
        kept.append(line)
        used += 1 + len(line)

    dropped = len(lines) - len(kept)
    kept.append(_CAP_NOTE.format(dropped=dropped))
    return kept, dropped


def inject_search_results(lines, rows, deep, label="auto"):
    chunk_ids = []
    briefs = []
    if not rows:
        return chunk_ids, briefs

    lines.append("BrainLayer memory available -- use brain_search before answering domain questions.")
    for chunk_id, content, importance, project, tags, created_at in rows:
        date = created_at[:10] if created_at else "?"
        proj = f" ({project})" if project else ""
        snippet = truncate(content)
        lines.append(f"- [{date}{proj}] {snippet}")
        chunk_ids.append(chunk_id)
        briefs.append(snippet)

    return chunk_ids, briefs


def main():
    start = time.monotonic()
    db_path = None
    prompt = ""
    session_id = ""
    telemetry_mode = "skip"
    new_chunk_ids = []
    new_briefs = []
    entities_detected = 0
    fallback_rows = []
    result_line_start = 0
    classification = None

    def finalize_and_exit(*, mode=None):
        final_mode = mode or telemetry_mode
        should_record = bool(new_chunk_ids) or final_mode == "degraded"
        store_write_ms = 0.0
        if should_record and session_id and prompt and db_path:
            token_estimate = sum(len(b) // 4 for b in new_briefs)
            store_write_started = time.monotonic()
            record_injection_event(
                db_path=db_path,
                session_id=session_id,
                prompt=prompt,
                chunk_ids=new_chunk_ids,
                token_count=token_estimate,
                latency_ms=elapsed_ms(start),
                mode=final_mode,
                entities_detected=entities_detected,
            )
            store_write_ms = elapsed_ms(store_write_started)
        if classification:
            # hook_ms runs from this file's first line: Python's own start comes before it.
            append_event(
                prompt_log_path(),
                lambda: {
                    "event": "hook_time",
                    "route": classification,
                    "hook_ms": round(elapsed_ms(_STARTED), 1),
                    "store_write_ms": round(store_write_ms, 1),
                },
            )
        sys.exit(0)

    try:
        hook_input = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, EOFError):
        sys.exit(0)

    prompt = hook_input.get("prompt", "")
    session_id = hook_input.get("session_id", "")
    db_path = get_db_path()

    activate, light_mode = should_activate()
    if not activate:
        finalize_and_exit(mode="skip")

    if not prompt:
        finalize_and_exit(mode="skip")

    if is_operational_noise_prompt(prompt):
        sys.exit(0)

    classification = classify_prompt(prompt)
    record_prompt_classification(session_id=session_id, prompt=prompt, classification=classification)
    if classification in {"command", "casual_chat"}:
        finalize_and_exit(mode="skip")

    prompt_lower = prompt.lower()
    correction_category = detect_correction(prompt)

    # Handoff detection: skip auto-search to avoid duplicate injection
    # (SessionStart already injected handoff context)
    try:
        from dedup_coordination import is_handoff_prompt

        if is_handoff_prompt(prompt):
            print("[BrainLayer: Handoff prompt detected. Skipping automatic search to avoid duplicate injection.]")
            finalize_and_exit(mode="skip")
    except ImportError:
        pass

    if not db_path:
        emit_degraded("DB not found")
        finalize_and_exit(mode="degraded")

    # Load already-injected chunk IDs from coordination file
    already_injected = set()
    try:
        from dedup_coordination import get_injected_ids

        if session_id:
            already_injected = get_injected_ids(session_id)
    except ImportError:
        pass

    try:
        conn = sqlite3.connect(f"{Path(db_path).absolute().as_uri()}?mode=ro", uri=True, timeout=1)
        # AIDEV-NOTE: Do NOT set journal_mode=WAL on readonly — it requires a write lock.
        # WAL is already set by the Python writer. Just set query_only for safety.
        conn.execute("PRAGMA busy_timeout=1000")
        conn.execute("PRAGMA query_only=true")
    except sqlite3.Error:
        emit_degraded("DB error")
        finalize_and_exit(mode="degraded")

    detected_entities = []
    context_keywords = []
    if classification == "knowledge_question":
        detected_entities = detect_entities_in_prompt(prompt, conn)
        entities_detected = len(detected_entities)
        classification = classify_prompt(prompt, detected_entities=detected_entities)
        record_prompt_classification(session_id=session_id, prompt=prompt, classification=classification)

    # Short prompt with no content words: nothing to search on. This gate sits
    # AFTER entity detection on purpose -- `classify_prompt` cannot return
    # entity_lookup until entities are known, so running it earlier made the
    # entity_lookup exemption dead code and skipped a one-word entity question
    # like "Etan?". A detected correction still gets its notice: short prompts
    # are where corrections live ("Nope.", "No, it's fine.").
    if is_low_signal_short_prompt(prompt, classification, extract_keywords(prompt)):
        conn.close()
        if correction_category:
            print(correction_notice(correction_category))
        finalize_and_exit(mode="skip")

    deep = is_deep_mode(prompt_lower)
    if classification == "entity_lookup":
        telemetry_mode = "entity"
    elif deep:
        telemetry_mode = "deep"
    else:
        telemetry_mode = "normal"

    if classification == "hebrew_query":
        keywords = extract_hebrew_keywords(prompt) or extract_keywords(prompt)
    else:
        keywords = extract_keywords(prompt)

    if classification == "follow_up":
        context_msgs = get_session_context(conn, session_id, limit=3)
        context_keywords = extract_context_keywords(context_msgs) if context_msgs else []
        if context_keywords:
            keywords = context_keywords + [kw for kw in keywords if kw not in context_keywords]

    if not keywords and classification != "entity_lookup":
        conn.close()
        finalize_and_exit(mode="skip")

    # Over-fetch to compensate for dedup removals
    # Light mode: cap at 2 results to reduce token cost for workers
    if light_mode:
        base_limit = 2
    else:
        base_limit = 5 if deep else 3
    limit = base_limit + len(already_injected) if already_injected else base_limit

    fts_query = build_fts_query(keywords)

    lines = []
    card_lines = {}
    if correction_category:
        lines.append(correction_notice(correction_category))
    try:
        if classification == "entity_lookup" and search_elapsed_ms(start) < DEADLINE_MS:
            detected_entities = inject_entity_context(lines, prompt, conn, card_lines)
            entities_detected = len(detected_entities)
        elif (
            classification in {"knowledge_question", "follow_up", "hebrew_query"}
            and search_elapsed_ms(start) < DEADLINE_MS
        ):
            if detected_entities and classification == "knowledge_question":
                inject_entity_context(lines, prompt, conn, card_lines)

            date_from = None
            label = "auto"
            if classification == "follow_up":
                date_from = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")
                label = "follow_up"
                if context_keywords:
                    augmented_keywords = context_keywords + [kw for kw in keywords if kw not in context_keywords]
                    fts_query = build_fts_query(augmented_keywords)
            elif classification == "hebrew_query":
                label = "hebrew"

            rows = fetch_matching_chunks(conn, fts_query, limit, date_from=date_from)
            filtered_rows = []
            for row in rows:
                chunk_id = row[0]
                if chunk_id not in already_injected:
                    filtered_rows.append(row)
                if len(filtered_rows) >= base_limit:
                    break

            if classification == "follow_up" and not filtered_rows:
                rows = fetch_matching_chunks(conn, fts_query, limit)
                for row in rows:
                    chunk_id = row[0]
                    if chunk_id not in already_injected:
                        filtered_rows.append(row)
                    if len(filtered_rows) >= base_limit:
                        break

            fallback_rows = [
                {
                    "id": chunk_id,
                    "content": content,
                    "importance": importance,
                    "project": project,
                    "tags": tags,
                    "created_at": created_at,
                    "rrf_score": 0.0,
                }
                for chunk_id, content, importance, project, tags, created_at in filtered_rows
            ]
            # inject_search_results adds one header line, then one line per row.
            result_line_start = len(lines) + 1
            new_chunk_ids, new_briefs = inject_search_results(lines, filtered_rows, deep, label=label)
    except sqlite3.Error:
        lines.append(degraded_notice("DB error"))
        telemetry_mode = "degraded"
    finally:
        conn.close()

    # Inject search-before-assume reminder when prompt contains assumption-prone keywords
    assume_detected = any(
        trigger in prompt_lower and re.search(r"\b" + re.escape(trigger) + r"\b", prompt_lower)
        for trigger in ASSUME_TRIGGERS
    )
    if assume_detected:
        lines.append(
            "⚠️ SEARCH-BEFORE-ASSUME: This prompt mentions personal/biographical facts. "
            "Run brain_search() to verify before stating any personal details (hardware, history, names)."
        )

    if not lines:
        fallback = build_low_confidence_fallback(fallback_rows)
        if fallback:
            lines.append(fallback)

    if lines:
        capped, dropped = cap_injection(lines)
        if dropped and new_chunk_ids:
            # A result the cap withheld was never shown to the agent, so it must
            # not land in the dedup file -- doing so would suppress that chunk
            # from every later prompt in the session, losing it silently. The
            # cap only truncates a suffix, so kept content lines keep their
            # index and the survivors are the leading slice.
            content_kept = len(capped) - 1
            survived = max(0, content_kept - result_line_start)
            new_chunk_ids = new_chunk_ids[:survived]
            new_briefs = new_briefs[:survived]
        # Hide cards after capping so keyword selection and dedup stay identical.
        if card_lines:
            enabled = entity_cards_enabled()
            kept = len(lines) - dropped
            visible = [entry for index, entry in card_lines.items() if index < kept]
            if visible:
                log_path = os.environ.get(
                    "BRAINLAYER_ENTITY_CARD_LOG",
                    os.path.expanduser("~/.local/share/brainlayer/entity-card-events.jsonl"),
                )
                record_prompt_event(
                    log_path,
                    session_id,
                    prompt,
                    state="on" if enabled else "off",
                    entity_ids=[item for kind, item in visible if kind == "entity"],
                    chunk_ids=[item for kind, item in visible if kind == "chunk"],
                )
            if not enabled:
                capped = [line for i, line in enumerate(lines[:kept]) if i not in card_lines]
                other_dropped = dropped - (len(card_lines) - len(visible))
                if other_dropped:
                    capped.append(_CAP_NOTE.format(dropped=other_dropped))
        if capped:
            print("\n".join(capped))

    # Register newly injected chunks in coordination file
    if session_id and new_chunk_ids:
        try:
            from dedup_coordination import register_chunks

            register_chunks(
                session_id=session_id,
                chunk_ids=new_chunk_ids,
                source_hook="UserPromptSubmit",
                briefs=new_briefs,
                token_estimate=sum(len(b) // 4 for b in new_briefs),
            )
        except Exception:
            pass  # Best-effort coordination

    finalize_and_exit()


if __name__ == "__main__":
    try:
        main()
    except SystemExit as done:
        if done.code:
            raise
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            raise done from None  # The reader went away, or there is no stdout: Python ends as it always did.
        # Everything is written and closed. Taking the modules apart would only hold the prompt.
        os._exit(0)
