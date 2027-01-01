"""Mask chosen stored values in place, one transaction, with an undo file.

Separate steps:

``prepare``  read-only, services running. Finds labelled values, then every place each of
             them stands. Writes a plan with row ids, positions, keyed hashes, shapes and
             counts, no value, and beside the future undo file the key of those hashes.
``apply``    changes exactly the planned rows whose text still has the planned hash.
``undo``     puts the old fields back where the row still stands as apply left it.
``verify``   read-only. Searches every text column for the values themselves.

The undo file is the only thing written that holds the values. ``forget_undo`` removes it,
its key and the plan beside it once the owner says so; nothing else does.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import time
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import apsw

from . import chunk_origin_wipe, maintenance
from .embeddings import embedding_input
from .index_completeness import POINTER_COLUMN
from .personal_numbers import _IBAN
from .pipeline.secret_scrub import (
    _HEX_RE,
    _LABEL_KEYWORD,
    _is_join_key_like,
    _is_readable_name,
    _shannon_entropy,
    provider_tokens,
    scrub_secrets,
    web_token_kind,
)
from .runtime_store import ReadonlyStore, WriterRuntimeStore
from .scrub_at_rest import (
    ScrubAtRestError,
    _checkpoint,
    _content_fields,
    _failure,
    _guarded_window,
    _live_requirements,
    _quote,
    _require_expected_rows,
    _runtime_path,
    _tables,
)
from .vector_store import serialize_f32, value_free_sqlite_logging

PLAN_FORMAT = "brainlayer-mask-plan-6"  # 5 could mask a personal number, or leave the end of a value
PLAN_FORMATS = tuple(f"brainlayer-mask-plan-{n}" for n in range(1, 7))  # apply takes the last, forget_undo all
LEGACY_UNDO_FORMAT = "brainlayer-mask-undo-2"
UNDO_FORMAT = "brainlayer-mask-undo-3"
UNDO_FORMATS = (LEGACY_UNDO_FORMAT, UNDO_FORMAT)
KEY_FORMAT = "brainlayer-mask-key-1"
UNDO_WARNING = (
    "THIS FILE HOLDS THE OLD VALUES IN READABLE FORM. Keep it private. "
    "Nothing deletes it for you: once the owner says the undo is no longer needed, "
    "remove it with `brainlayer mask-at-rest forget-undo`."
)
# A start this long, at the very end of a field, is a value that was cut off
# there (220-character previews, 1,000-character queries). Counted after the part
# of a token that is the same for everyone.
CUT_START_CHARS = 8
# Short commit IDs commonly share 7–12 digits with a longer hash.
HEX_CUT_START_CHARS = 16
# An ID, bank account, phone or card number can hold nothing else. A start of only these
# is never proof of a value: it stays readable.
_IN_A_NUMBER = frozenset("0123456789 -./")
_PUBLIC_PREFIX = re.compile(
    r"ctx7sk-|sk-ant-(?:[a-z]+[0-9]{2}-)?|sk-(?:proj-|svcacct-|admin-|org-)?|[sr]k_(?:live|test)_|whsec_"
    r"|A(?:KIA|SIA)|gh[opusr]_|github_pat_|xox[baprs]-|AIza(?:Sy)?|ya29\.(?:a0)?|1//0?|GOCSPX-|glpat-|sbp_"
    r"|sb_secret_|SG\.|gsk_|tskey-[a-z]+-|vc[kpi]_|ntn_|secret_"
    # Keep sk_ after Stripe's longer prefixes. A bare lin_api_ is already eight
    # characters, so ignoring this list would count the public start as proof.
    r"|sk_|fc-|hf_|npm_|lin_api_|pplx-|xai-|r8_"
    # A JWT's header names only the algorithm. Alone, without a dot, it is all public.
    r"|eyJ[A-Za-z0-9_-]*\.|eyJ(?:hbGciOi|0eXAiOi|raWQiOi)[A-Za-z0-9_-]*\Z"
)
MIN_APPROVAL_CHARS = 12
PAGE_ROWS = 1000
PAGE_TARGET_SECONDS = 5.0
PAGE_LIMIT_SECONDS = 55.0
PAGE_LIMIT_CHECK_STEPS = 100_000  # SQLite steps between two looks at the clock
_VECTOR_TABLES = ("chunk_vectors", "chunk_vectors_binary")
_PLACEHOLDER = re.compile(r"\[REDACTED:[a-z0-9_]+\]")


# ── Choosing values ─────────────────────────────────────────────────────

_LABEL_WORD = re.compile(_LABEL_KEYWORD, re.I)
# Necessary for any chosen value: a label word, a separator, then at least 20 value
# characters (the shortest provider token). Spares most text the full rule.
_VALUE_AFTER_SEPARATOR = re.compile(r"""[=:]\s*(?:\\*["'])?[A-Za-z0-9_./+=:-]{20}""")
# Consume the rest of the label even if there is no assignment. Retrying
# at each keyword in a long hyphenated name would rescan the same suffix.
_LABELLED_VALUE = re.compile(
    _LABEL_KEYWORD + r"""[A-Za-z0-9_.-]*+(?:(?:\\*["'])?\s*[=:]\s*(?:\\*["'])?([A-Za-z0-9_./+=:-]{20,}))?""",
    re.I,
)
# A run can itself contain a second assignment, e.g. inside a path.
_POSSIBLE_HEX = re.compile(r"(?:^|[=:])[0-9a-fA-F]{32,128}+(?![0-9a-fA-F])")
_LABEL_BEFORE = re.compile(r"""([A-Za-z0-9_.-]+)(?:\\*["'])?\s*[=:]\s*(?:\\*["'])?$""")
_REFERENCE = re.compile(
    r"example|placeholder|dummy|sample|changeme|redacted|fake|your[_-]|^op://|^https?://|^/|^\.{1,2}/|^~"
    r"|^test[-_]|^mock[-_]|^insert[_-]|^replace[_-]|^x{4}|xxxx|0123456789|abcdefghi|qwerty",
    re.I,
)
_CONSTANT_NAME = re.compile(r"[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){2,}")
_FILE_NAME = re.compile(r"\.(?:py|swift|md|json|tsx?|log|sql)$", re.I)
_STRONG_LABEL = re.compile(
    r"token|password|secret|api[_.-]?key|access[_.-]?key|auth[_.-]?key|private[_.-]?key|signing[_.-]?key|^key$|^auth$",
    re.I,
)
_IDENTIFIER_LABEL = re.compile(
    r"cache|stable|dedup|hash|slug|file|path|fingerprint|count|usage|session[_.-]?id|model|public|primary|foreign",
    re.I,
)
_WORDS_IN_VALUE = re.compile(r"[-_][a-z]{4,}[-_][a-z]{4,}")
# Made to be seen by everyone, whatever label stands before them: Stripe and Clerk
# publishable keys, Supabase publishable keys, PostHog project keys, Mapbox public tokens.
_PUBLIC_BY_DESIGN = re.compile(r"pk_(?:live|test)_|sb_publishable_|phc_|pk\.eyJ")
_TYPED_STAND_IN = re.compile(r"12345678|abcdef", re.I)
_ONLY_WORDS = re.compile(r"[a-z]+(?:[-_]+[a-z]+)*")
MIN_DIFFERENT_CHARS = 8


@dataclass(frozen=True)
class Selection:
    value: str
    provider: str
    label_word: str

    @property
    def placeholder(self) -> str:
        return f"[REDACTED:{self.provider}]"


def _public_chars(value: str) -> int:
    """How many characters at the start say only which provider made the token."""
    found = _PUBLIC_PREFIX.match(value)
    return found.end() if found else 0


def _head_chars(value: str) -> int:
    return HEX_CUT_START_CHARS if _HEX_RE.fullmatch(value) else _public_chars(value) + CUT_START_CHARS


def _proof_chars(value: str) -> int:
    """How much of the value must stand at the end of a text to say that it is the value."""
    public = _public_chars(value)
    letter = next((at for at in range(public, len(value)) if value[at] not in _IN_A_NUMBER), len(value))
    return max(_head_chars(value), letter + 1)


def _mixed(value: str) -> bool:
    return bool(re.search("[A-Z]", value) and re.search("[a-z]", value) and re.search("[0-9]", value))


def _is_stand_in(value: str, provider: str) -> bool:
    """A value of a provider's shape that somebody typed to show the shape, or a name in it."""
    rest = value[_public_chars(value) :]
    return bool(
        len(set(rest)) < MIN_DIFFERENT_CHARS
        or _TYPED_STAND_IN.search(rest)
        or _ONLY_WORDS.fullmatch(rest)
        or _WORDS_IN_VALUE.search("-" + rest)
        or _is_readable_name(rest)
        # A URL path can hold "1//" before an ordinary id.
        or (provider == "google_oauth_refresh" and _is_join_key_like(value.removeprefix("1//")))
    )


def _is_credential(value: str, label: str, provider: str) -> bool:
    """Chosen for masking? A provider's shape is enough; anything else needs a label that says secret.

    Leans towards keeping text where only a label speaks: weak labels and identifiers stay.
    """
    if _REFERENCE.search(value) or _CONSTANT_NAME.fullmatch(value) or _FILE_NAME.search(value):
        return False
    if _PUBLIC_BY_DESIGN.match(value) or web_token_kind(value) == "public":
        return False
    if len(value) - _public_chars(value) < CUT_START_CHARS:
        return False  # hardly more than a public start
    if provider == "exa_labeled":
        return True
    if provider == "assignment" and _HEX_RE.fullmatch(value):
        # Only scrub_secrets decides whether the full label warrants hex.
        # A bare number is too ambiguous to replace everywhere in the store.
        return not value.isdigit() and not _is_stand_in(value, provider)
    if provider != "assignment":
        # No label and no measure of randomness: real keys fail both (hex, short, in a URL).
        return not _is_stand_in(value, provider)
    return bool(
        _STRONG_LABEL.search(label)
        and not _IDENTIFIER_LABEL.search(label)
        and ":" not in value
        and not _WORDS_IN_VALUE.search(value)
        and _mixed(value)
        and _shannon_entropy(value) >= 4.2
    )


def _may_hold_a_labelled_value(text: str) -> bool:
    if not _VALUE_AFTER_SEPARATOR.search(text):  # by far the cheaper of the two
        return False
    for run in _LABELLED_VALUE.findall(text):
        if not run:
            continue
        if _mixed(run) or run.count("-") >= 4 or _POSSIBLE_HEX.match(run):
            return True
        if ("=" in run or ":" in run) and _POSSIBLE_HEX.search(run):
            return True
    return False


def select_credentials(text: str) -> list[Selection]:
    chosen, found = [], provider_tokens(text)
    if _may_hold_a_labelled_value(text):
        found += [r for r in scrub_secrets(text).redactions if r.provider in {"assignment", "exa_labeled"}]
    for item in found:
        before = _LABEL_BEFORE.search(text, max(0, item.start - 512), item.start)
        label = before[1] if before else ""
        word = _LABEL_WORD.search(label)
        if _is_credential(item.original, label, item.provider):
            chosen.append(Selection(item.original, item.provider, word[0].lower() if word else "none"))
    return chosen


# What a run may mask. A kind is a function from text to the labelled values in it, and
# each value is then masked wherever it stands. Labelled personal numbers belong here as
# a second kind, but nine digits are not unique enough for the "wherever it stands" rule,
# so that kind must bring its own limit.
KINDS = {"credentials": select_credentials}


def _shape(value: str) -> str:
    """Character classes, length band and entropy band. Never a character of the value."""
    classes = "".join(
        mark if present else "-"
        for mark, present in (
            ("U", bool(re.search("[A-Z]", value))),
            ("l", bool(re.search("[a-z]", value))),
            ("d", bool(re.search("[0-9]", value))),
            ("p", not value.isalnum()),
        )
    )
    band = "XL" if len(value) > 490 else "L" if len(value) > 64 else "M" if len(value) >= 32 else "S"
    return f"{classes}/{band}/{'high' if _shannon_entropy(value) >= 4.2 else 'low'}"


# ── Finding every place a value stands ──────────────────────────────────


def _is_plain(char: str) -> bool:
    return char.isalnum() or char in "-_.~"  # neither JSON nor URL encoding changes these


def _unit(char: str) -> str:
    """One character of a value as raw text, inside (nested) JSON, or URL-encoded."""
    if _is_plain(char):
        return re.escape(char)
    code = f"{ord(char):02x}"
    hex_code = "".join(f"[{c}{c.upper()}]" if c.isalpha() else c for c in code)
    return rf"(?:\\*{re.escape(char)}|%(?:25)*{hex_code}|\\+u00{hex_code})"


_CUT_UNIT = re.compile(r"\\+(?:u[0-9a-fA-F]{0,3})?|%(?:25)*[0-9a-fA-F]?")


class _Needle:
    def __init__(self, ref: int, chosen: Selection) -> None:
        self.ref, self.placeholder = ref, chosen.placeholder
        units = [_unit(c) for c in chosen.value]
        public = _public_chars(chosen.value)
        size = _head_chars(chosen.value)
        self.missing_proof = _proof_chars(chosen.value) - size
        head = chosen.value[:size]
        self.full = re.compile("".join(units))
        self.head = re.compile("".join(units[:size]))
        self.head_literal = head if all(map(_is_plain, head)) else None
        self.rest = [(re.compile(u), _is_plain(c)) for u, c in zip(units, chosen.value)][size:]
        # The chosen copy may itself be cut short, so a longer copy is masked to its end.
        # Punctuation belongs to the token only if the chosen part has it and more follows.
        inner = "|".join(_unit(c) for c in "./+=:" if c in chosen.value[public:])
        inner = f"|(?:{inner})(?=[A-Za-z0-9_-])" if inner else ""
        self.tail = re.compile(rf"(?:[A-Za-z0-9_-]{inner})*")

    def may_stand_in(self, text: str) -> bool:
        return self.head_literal in text if self.head_literal else bool(self.head.search(text))

    def cut_start(self, text: str) -> tuple[int, bool] | None:
        """Where the value begins if the text ends before the value does, and if that much is proof."""
        for found in self.head.finditer(text):
            at = found.end()
            for more, (unit, plain) in enumerate(self.rest):
                step = unit.match(text, at)
                if step is None:
                    if at == len(text) or (not plain and _CUT_UNIT.fullmatch(text, at)):
                        return found.start(), more >= self.missing_proof
                    break
                at = step.end()
        return None


@dataclass
class Span:
    start: int
    end: int
    refs: list[int]  # the values that stand here; the first one gives the kind
    kind: str  # "value" or "cut"; the plan marks an unencoded value "exact"
    placeholder: str


# ── Numbers that stay readable beside a value ────────────────────────────

_BACKSLASH = r"(?:\\|%(?:25)*5[Cc]){1,16}"
_ESCAPE = re.compile(
    rf"{_BACKSLASH}(?:u(?P<high>[dD][89abAB][0-9a-fA-F]{{2}}){_BACKSLASH}u(?P<low>[dD][c-fC-F][0-9a-fA-F]{{2}})"
    r"|u(?P<code>[0-9a-fA-F]{4})|(?P<short>[nrtbf\"'/]))"
    r"|(?P<bytes>%(?:25)*[c-fC-F][0-9a-fA-F](?:%(?:25)*[89abAB][0-9a-fA-F])+)"
    r"|%(?:25)*(?P<byte>[0-7][0-9a-fA-F])"
)
_SHORT_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}
_VALUE_MARK = "\u05d0"  # a letter that no number holds
_NOT_GLUED = r"(?<![^\W_])", r"(?![^\W_])"  # no letter or digit directly beside it
# Only the shape counts, never a label, a checksum or the setting. "+" is how a form writes a space.
_IBAN_BODY = _IBAN.pattern.removeprefix(r"(?<![\w-])").removesuffix(r"(?![\w-])").replace("[ -]?", "[ +-]?")
_IBAN_SHAPE = re.compile(f"(?ai:{_IBAN_BODY})".join(_NOT_GLUED))
_ROW_SHAPE = re.compile(r"(?:[A-Z]{2})?[0-9]+(?:[ ./+-][0-9]+)*".join(_NOT_GLUED))
_NUMBER_SHAPES = (_IBAN_SHAPE, _ROW_SHAPE)
_ROW_DIGITS = 6  # an IBAN can hold fewer: its country and its length are the shape


def _is_number(row: re.Match[str]) -> bool:
    return row.re is _IBAN_SHAPE or sum(map(str.isdigit, row[0])) >= _ROW_DIGITS


def _unescaped(match: re.Match[str]) -> str:
    if match["short"]:
        return _SHORT_ESCAPES.get(match["short"], match["short"])
    if match["high"]:  # JSON writes a character beyond the first 65,536 as a pair
        return chr(0x10000 + ((int(match["high"], 16) - 0xD800) << 10) + int(match["low"], 16) - 0xDC00)
    if match["bytes"]:
        return bytes.fromhex(re.sub("%(?:25)*", "", match["bytes"])).decode("utf-8", "replace")[0]
    return chr(int(match["code"] or match["byte"], 16))


class _Reading:
    """A text as a reader sees it: JSON and URL escapes decoded, every whole copy of a value one letter."""

    def __init__(self, text: str, whole) -> None:
        self.starts = array("q")  # where each character begins in the text
        parts: list[str] = []
        cursor = 0
        for start, end in [*sorted(whole), (len(text), len(text))]:
            for escape in _ESCAPE.finditer(text, cursor, max(cursor, start)):
                parts += [text[cursor : escape.start()], _unescaped(escape)]
                self.starts.extend(range(cursor, escape.start() + 1))
                cursor = escape.end()
            if cursor < start:
                parts.append(text[cursor:start])
                self.starts.extend(range(cursor, start))
            if start < end and cursor < end:
                parts.append(_VALUE_MARK)
                self.starts.append(max(cursor, start))
            cursor = max(cursor, end)
        self.text = "".join(parts)
        self.starts.append(len(text))

    def says_something(self, start: int, end: int) -> bool:
        """Is there a letter or a digit in this part of the original text?"""
        return any(map(str.isalnum, self.text[bisect_left(self.starts, start) : bisect_left(self.starts, end)]))

    def numbers(self, cut: int | None) -> list[tuple[int, int]]:
        """Every number-shaped row, as places in the original text.

        What follows ``cut``, where a cut-off value begins, belongs to that value. Only a row at
        its very start can be a number that the value merely begins with.
        """
        if cut is None:
            rows = [row for shape in _NUMBER_SHAPES for row in shape.finditer(self.text)]
        else:
            at = bisect_left(self.starts, cut)
            before = self.text[:at] + _VALUE_MARK
            rows = [row for shape in _NUMBER_SHAPES for row in shape.finditer(before)]
            rows += [row for shape in _NUMBER_SHAPES if (row := shape.match(self.text, at))]
        joined: list[list[int]] = []
        for start, end in sorted(row.span() for row in rows if _is_number(row)):
            if joined and start < joined[-1][1]:  # an IBAN can hold rows of digits
                joined[-1][1] = max(joined[-1][1], end)
            else:
                joined.append([start, end])
        return [(self.starts[start], self.starts[end]) for start, end in joined]


def _without_numbers(text: str, places, whole, cut: int | None) -> tuple[list[list], list[list]]:
    """For each place, the parts to replace and the numbers in it that stay readable.

    ``places`` are in order and do not overlap. ``whole`` are the whole copies of values: always
    replaced, whatever they hold. ``cut`` is where the first cut-off copy begins. Prepare, apply
    and verify all ask here, and each text is read once.
    """
    if set(whole).issuperset(places):  # almost every text: whole copies with nothing behind them
        return [[place] for place in places], [[] for _ in places]
    reading = _Reading(text, whole)
    numbers, first = reading.numbers(cut), 0
    replaced, kept = [], []
    for start, end in places:
        while first < len(numbers) and numbers[first][1] <= start:
            first += 1
        parts, inside, at = [], [], first
        while at < len(numbers) and numbers[at][0] < end:
            inside.append(numbers[at])
            parts.append((start, numbers[at][0]))
            start = numbers[at][1]
            at += 1
        parts.append((start, end))
        replaced.append([part for part in parts if part[0] < part[1] and reading.says_something(*part)])
        kept.append(inside)
    return replaced, kept


class KnownValues:
    """The chosen values of one run. Lives in memory only."""

    def __init__(self, chosen: list[Selection]) -> None:
        self.chosen = chosen
        self.needles = [_Needle(ref, item) for ref, item in enumerate(chosen)]

    def candidates(self, text: str) -> list[_Needle]:
        return [needle for needle in self.needles if needle.may_stand_in(text)]

    def spans(self, text: str, needles: list[_Needle] | None = None) -> list[Span]:
        """Every place a value stands, merged where places overlap so no tail is left."""
        return self.look(text, needles)[0]

    def look(self, text: str, needles: list[_Needle] | None = None) -> tuple[list[Span], list[list[int]]]:
        """The places to mask, and for each number left readable the values it was taken for."""
        found: list[Span] = []
        whole: list[tuple[int, int]] = []
        cuts: list[int] = []
        left: list[tuple[int, int, list[int]]] = []
        for needle in self.needles if needles is None else needles:
            for match in needle.full.finditer(text):
                whole.append(match.span())
                end = needle.tail.match(text, match.end()).end()
                found.append(Span(match.start(), end, [needle.ref], "value", needle.placeholder))
            cut = needle.cut_start(text)
            if cut and cut[1]:
                cuts.append(cut[0])
                found.append(Span(cut[0], len(text), [needle.ref], "cut", needle.placeholder))
            elif cut:
                left.append((cut[0], len(text), [needle.ref]))
        merged = self._merged(text, found)
        places = [(span.start, span.end) for span in merged]
        replaced, numbers = _without_numbers(text, places, whole, min(cuts, default=None))
        spans = [replace(span, start=a, end=b) for span, parts in zip(merged, replaced) for a, b in parts]
        if spans:  # an unproven start that is masked after all, as a part of another value
            left = [place for place in left if place[0] >= spans[-1].end]
        left += [(*number, span.refs) for span, inside in zip(merged, numbers) for number in inside]
        kept: list[tuple[int, int, list[int]]] = []
        for start, end, refs in sorted(left):
            if kept and start < kept[-1][1]:  # one number, taken for several values
                start, before, others = kept.pop()
                end, refs = max(before, end), sorted({*others, *refs})
            kept.append((start, end, refs))
        return spans, [refs for _, _, refs in kept]

    @staticmethod
    def _merged(text: str, found: list[Span]) -> list[Span]:
        if not found:
            return []
        # The value may stand inside a longer secret the public rule sees as one: mask all of it.
        longer = scrub_secrets(text).redactions  # in order, and they never overlap
        ends = [wider.end for wider in longer]
        for span in found:
            first, last = bisect_right(ends, span.start), bisect_left(longer, span.end, key=lambda w: w.start)
            if first < last:
                span.start, span.end = min(span.start, longer[first].start), max(span.end, longer[last - 1].end)
                span.placeholder = longer[last - 1].placeholder
        merged: list[Span] = []
        for span in sorted(found, key=lambda s: (s.start, -s.end, s.kind != "value")):
            if merged and span.start < merged[-1].end:
                merged[-1].end = max(merged[-1].end, span.end)
                merged[-1].refs += [ref for ref in span.refs if ref not in merged[-1].refs]
            else:
                merged.append(span)
        return merged


def _splice(text: str, spans) -> str:
    parts, cursor = [], 0
    for start, end, placeholder in spans:
        if not (cursor <= start < end <= len(text)) or not _PLACEHOLDER.fullmatch(placeholder):
            raise ScrubAtRestError("invalid plan span", reason="invalid-plan")
        parts += [text[cursor:start], placeholder]
        cursor = end
    return "".join([*parts, text[cursor:]])


# ── Reading ─────────────────────────────────────────────────────────────


def _encode(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def _mac(key: bytes, text: str) -> str:
    """Keyed, because a field can be exactly one value and a plain hash would confirm it."""
    return hmac.new(key, _encode(text), hashlib.sha256).hexdigest()


def _text_sql(column: str) -> str:
    # Bytes, so that text SQLite holds but UTF-8 does not allow survives a round trip.
    name = _quote(column)
    return f"CASE typeof({name}) WHEN 'text' THEN CAST({name} AS BLOB) END"


def _typed(conn, table, columns, where, params) -> list[dict]:
    """Rows as stored. Text is decoded like everywhere here, so invalid UTF-8 survives."""
    parts = "".join(
        f",typeof({c}),CASE typeof({c}) WHEN 'text' THEN CAST({c} AS BLOB) ELSE {c} END" for c in map(_quote, columns)
    )
    return [
        {c: _decode(row[2 * i + 2]) if row[2 * i + 1] == "text" else row[2 * i + 2] for i, c in enumerate(columns)}
        for row in conn.execute(f"SELECT 0{parts} FROM {_quote(table)} WHERE {where}", params)
    ]


def _columns(conn, table) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_xinfo({_quote(table)})") if not row[6]]


def _pages(conn, table, columns, keys, timing, last=None):
    """Rows in key order, after ``last``. Each page is its own read and is cut off at the limit."""
    size = PAGE_ROWS
    key_sql = ",".join(map(_quote, keys))
    select = f"SELECT {key_sql},{','.join(map(_text_sql, columns))} FROM {_quote(table)}"
    marks = ",".join("?" for _ in keys)
    while True:
        where = "" if last is None else f" WHERE ({key_sql}) > ({marks})"
        started = time.monotonic()
        conn.set_progress_handler(lambda: time.monotonic() - started > PAGE_LIMIT_SECONDS, PAGE_LIMIT_CHECK_STEPS)
        try:
            rows = list(conn.execute(f"{select}{where} ORDER BY {key_sql} LIMIT ?", (*(last or ()), size)))
        except apsw.InterruptError:
            if size == 1:
                raise ScrubAtRestError("one row exceeds the read limit", reason="read-limit") from None
            size = max(1, size // 8)
            continue
        finally:
            conn.set_progress_handler(None)
        seconds = time.monotonic() - started
        timing["longest_read_seconds"] = round(max(timing.get("longest_read_seconds", 0.0), seconds), 3)
        size = max(1, size // 2) if seconds > PAGE_TARGET_SECONDS else min(PAGE_ROWS, size * 2)
        if not rows:
            return
        last = rows[-1][: len(keys)]
        yield [(row[: len(keys)], [None if raw is None else _decode(raw) for raw in row[len(keys) :]]) for row in rows]


def _scan(conn, timing, progress):
    for table, columns, _, keys in _tables(conn):
        rows = 0
        for page in _pages(conn, table, columns, keys, timing):
            rows += len(page)
            yield table, columns, keys, page
        if progress:
            progress(f"{table}: {rows} rows")


def _marks(conn) -> dict:
    """The newest row number of every table. A row above it is new; one below it can be new too."""
    newest = {}
    for table, _, _, keys in _tables(conn):
        if keys == ["_rowid_"]:
            row = conn.execute(f"SELECT _rowid_ FROM {_quote(table)} ORDER BY _rowid_ DESC LIMIT 1").fetchone()
            newest[table] = row[0] if row else 0
    return {"newest": newest, "schema_version": _schema_version(conn)}


def _schema_version(conn) -> int:
    """Changes with every VACUUM, which may hand out all row numbers anew."""
    return conn.execute("PRAGMA schema_version").fetchone()[0]


def _varint(raw: bytes, at: int) -> tuple[int, int]:
    value = 0
    for step in range(8):
        byte = raw[at + step]
        value = value << 7 | byte & 127
        if byte < 128:
            return value, at + step + 1
    return value << 8 | raw[at + 8], at + 9


def _record_texts(raw: bytes) -> list[str]:
    """The text and blob fields of one SQLite record, which is how a sample is kept."""
    try:
        header_end, at = _varint(raw, 0)
        body, texts = header_end, []
        while at < header_end:
            kind, at = _varint(raw, at)
            size = (kind - 12) // 2 if kind >= 12 else (0, 1, 2, 3, 4, 6, 8, 8, 0, 0, 0, 0)[kind]
            if kind >= 12:
                texts.append(_decode(raw[body : body + size]))
            body += size
        return texts
    except IndexError:
        return [_decode(raw)]


def _has_samples(conn) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_schema WHERE name='sqlite_stat4'").fetchone())


def _samples(conn):
    """SQLite's own samples of indexed values: ordinary rows that no table scan sees."""
    if _has_samples(conn):
        for table, sample in conn.execute("SELECT tbl,sample FROM sqlite_stat4"):
            if isinstance(sample, bytes):
                yield table, _record_texts(sample)


# ── Prepare ─────────────────────────────────────────────────────────────


def _is_identity(column: str) -> bool:
    return column == "id" or column.endswith("_id")


# Rows that go together: a row, its search documents and its tags, named by the owner's id.
_OWNER = {
    "chunks": ("chunks", "id"),
    "chunk_tags": ("chunks", "chunk_id"),
    **{table: ("chunks", "chunk_id") for table in POINTER_COLUMN},
    "kg_entities": ("kg_entities", "id"),
    "kg_entities_fts": ("kg_entities", "entity_id"),
    "git_memories": ("git_memories", "id"),
    "git_memories_fts": ("git_memories", "git_memory_id"),
    "session_enrichments": ("session_enrichments", "session_id"),
    "session_enrichments_fts": ("session_enrichments", "session_id"),
}


def _group(table: str, row: dict) -> str | None:
    """Rows with the same group change together or not at all."""
    owner, column = _OWNER.get(table, (None, None))
    return f"{owner}:{row[column]}" if row.get(column) else None


def _owner_id(row: dict) -> str | None:
    return row["group"].split(":", 1)[1] if row["group"] else None


def _chunk_of(row: dict) -> str | None:
    return _owner_id(row) if (row["group"] or "").startswith("chunks:") else None


class _Members(list):
    """A JSON object as its key and value pairs, so that repeated keys stay visible."""


def _parsed(text: str):
    if not text.lstrip().startswith(("{", "[")):
        return None
    try:
        return json.loads(text, object_pairs_hook=_Members)
    except (ValueError, RecursionError):
        return None


def _keeps_entries(old, new, tags: bool) -> bool:
    """Same entries in both, at every depth: no two keys, or two tags, became one."""
    if isinstance(old, str) and isinstance(new, str):
        inner = _parsed(old)
        return inner is None or _keeps_entries(inner, _parsed(new), tags)
    if type(old) is not type(new) or not isinstance(old, list):
        return repr(old) == repr(new)
    if len(old) != len(new):
        return False
    if isinstance(old, _Members):
        if len({k for k, _ in old}) != len({k for k, _ in new}):
            return False
        return all(_keeps_entries(a, b, tags) for (_, a), (_, b) in zip(old, new))
    if tags and len(set(map(repr, old))) != len(set(map(repr, new))):
        return False
    return all(_keeps_entries(a, b, tags) for a, b in zip(old, new))


def _why_blocked(column: str, keys, old: str, new: str) -> str | None:
    """Why this field cannot simply be masked."""
    if _is_identity(column) or column in keys:
        return "inside-an-id"  # an id is what other rows point at
    before = _parsed(old)
    if before is None:
        return None
    after = _parsed(new)
    if after is None:
        return "breaks-json"
    return None if _keeps_entries(before, after, column == "tags") else "entries-would-merge"


class _Repeats:
    """Search documents repeat chunk text word for word; long repeats are worked on once.

    Holds 64-bit hashes only. ``verify`` reads everything and does not use this.
    """

    def __init__(self) -> None:
        self.seen: set[int] = set()

    def is_new(self, text: str) -> bool:
        return len(text) < 64 or hash(text) not in self.seen

    def add(self, text: str) -> None:
        if len(text) >= 64:
            self.seen.add(hash(text))


def _choose(conn, select, timing, progress):
    chosen: dict[str, Selection] = {}
    repeats = _Repeats()
    for _, _, _, page in _scan(conn, timing, progress):
        for _, texts in page:
            for text in texts:
                if text and len(text) >= 20 and repeats.is_new(text):
                    repeats.add(text)
                    for item in select(text):
                        chosen.setdefault(item.value, item)
    return KnownValues(list(chosen.values()))


def _row_name(row: dict) -> dict:
    """A row's id, or its row number when the id is more than a plain reference."""
    if (
        row["pk"]
        and not row.get("id_holds_value")
        and all(isinstance(v, int) or _is_identity(c) for c, v in row["pk"].items())
    ):
        return row["pk"]
    return {c: v for c, v in row["key"].items() if c == "_rowid_"}


def _anchor(conn, table, key: dict, cells) -> dict:
    """The part of the row's own key that masking leaves alone. Survives a VACUUM."""
    names = [r[1] for r in conn.execute(f"PRAGMA table_info({_quote(table)})") if r[5] and r[1] not in cells]
    where = " AND ".join(f"{_quote(c)}=?" for c in key)
    found = _typed(conn, table, names, where, tuple(key.values())) if names else []
    try:
        json.dumps(found, ensure_ascii=False).encode()  # must survive the plan file and a bind
    except (TypeError, UnicodeEncodeError):
        return {}
    return found[0] if len(found) == 1 else {}


def _known_by_number(row: dict) -> bool:
    """Is a number all that names the row? A new row may get the number of a deleted one."""
    if row["group"] and not row["pk"]:
        return False  # a search document or tag also names its owner, and that is compared
    return all(isinstance(value, int) for value in (row["pk"] or row["key"]).values())


def _refs_in(row: dict) -> set[int]:
    """The numbers of all values that stand in a planned row."""
    return {ref for cell in row["cells"].values() for span in cell["spans"] for ref in span[2]}


def _block_entry(row: dict, column: str, why: str, refs) -> dict:
    return {"table": row["table"], "column": column, "row": _row_name(row), "why": why, "values": sorted(refs)}


class _Planner:
    """Turns the rows that hold a chosen value into plan rows, or into named refusals."""

    def __init__(self, conn, known: KnownValues, key: bytes) -> None:
        self.conn, self.known, self.key = conn, known, key
        self.rows, self.blocked, self.blocked_rows, self.held = [], Counter(), [], []
        self.numbers_left = Counter()  # places by the values they were taken for

    def block(self, row, column, why, refs, places=1):
        self.blocked[f"{row['table']}.{column}"] += places
        self.blocked_rows.append(_block_entry(row, column, why, refs))

    def add(self, table, columns, keys, key, texts, needles):
        texts, key = dict(zip(columns, texts)), dict(zip(keys, key))
        spans = {}
        for column, text in texts.items():
            found, left = self.known.look(text, needles) if text else ([], [])
            self.numbers_left.update(map(tuple, left))
            if found:
                spans[column] = found
        if not spans:
            return
        row = {"table": table, "key": key, "pk": _anchor(self.conn, table, key, spans), "cells": {}}
        refs = {ref for found in spans.values() for span in found for ref in span.refs}
        cells, reasons = {}, {}
        for column, found in spans.items():
            cells[column] = cell = self.cell(texts[column], found)
            why = _why_blocked(column, keys, texts[column], cell.pop("text"))
            if why:
                reasons[column] = why
                self.block(row, column, why, refs, len(found))
            else:
                row["cells"][column] = cell
        if reasons:
            self.hold({**row, "cells": cells, "reasons": reasons}, texts)
        # A row whose own id holds a value has no name the plan may keep; it is blocked above.
        if row["cells"] and not any(_is_identity(c) or c in keys for c in spans):
            row["group"] = _group(table, texts)
            if _known_by_number(row):
                row["others"] = self.others(row, texts)
            self.rows.append(row)

    def hold(self, row, texts):
        """Keep all that is known of a blocked row: leaving a value out can lift the block."""
        row["group"] = _group(row["table"], texts)
        if _known_by_number(row):
            row["others"] = self.others(row, texts)
        if row["group"] and _OWNER[row["table"]][1] in row["cells"]:
            row.update(group=None, group_id=_mac(self.key, row["group"]))  # the name holds a value
        if any(column in row["cells"] for column in row["key"]):
            row["key"] = {}  # so does the key
        self.held.append(row)

    def others(self, row, texts) -> str:
        """Hash of the columns that stay, so that apply knows this row from one with its old number."""
        where = " AND ".join(f"{_quote(c)}=?" for c in row["key"])
        found = _typed(self.conn, row["table"], list(texts), where, tuple(row["key"].values()))
        if [{c: v if isinstance(v, str) else None for c, v in now.items()} for now in found] != [texts]:
            return ""  # replaced or edited since the scan read it: apply will skip and name it
        return _hash_others(self.key, found, row["cells"])

    def cell(self, text, found) -> dict:
        new = _splice(text, [(s.start, s.end, s.placeholder) for s in found])
        if self.known.spans(new):
            raise ScrubAtRestError("a value would remain after masking", reason="mask-incomplete")
        for s in found:
            if text[s.start : s.end] == self.known.chosen[s.refs[0]].value:
                s.kind = "exact"
        return {
            "text": new,
            "old": _mac(self.key, text),
            "new": _mac(self.key, new),
            "spans": [[s.start, s.end, s.refs, s.kind, s.placeholder] for s in found],
        }

    def block_merging_rows(self, store):
        ready, _ = _sort_rows(store, self.rows, "old", self.key)
        for at, column in _would_merge(store.conn, ready):
            self.block(at.row, column, "entries-would-merge", _refs_in(at.row))


def _unique_keys(conn, table) -> list[list[tuple[str, str]]]:
    """Columns and collation of every index that allows no two equal rows."""
    found = []
    for index in list(conn.execute(f"PRAGMA index_list({_quote(table)})")):
        if index[2]:
            columns = [(r[2], r[4]) for r in conn.execute(f"PRAGMA index_xinfo({_quote(index[1])})") if r[5]]
            if all(name for name, _ in columns):  # no unique index of the store is on an expression
                found.append(columns)
    return found


def _folded(value, collation):
    if not isinstance(value, str) or collation not in {"NOCASE", "RTRIM"}:
        return value
    return value.rstrip(" ") if collation == "RTRIM" else re.sub("[A-Z]", lambda m: m[0].lower(), value)


def _holds_already(conn, at, columns, values) -> bool:
    """Does another row have these values in these columns?"""
    same = " AND ".join(
        f"{_quote(name)} COLLATE {_quote(collation)}={'CAST(? AS TEXT)' if isinstance(value, str) else '?'}"
        for value, (name, collation) in zip(values, columns)
    )
    params = [_encode(v) if isinstance(v, str) else v for v in values]
    sql = f"SELECT 1 FROM {_quote(at.row['table'])} WHERE {same} AND NOT ({at.where}) LIMIT 1"
    return bool(conn.execute(sql, (*params, *at.params)).fetchone())


def _would_merge(conn, ready) -> list[tuple[_Located, str]]:
    """Rows that a unique index would refuse, or whose entry would be lost, once masked."""
    unique, taken, merging = {}, set(), []
    for at in ready:
        table, new = at.row["table"], _masked(at)
        if table not in unique:
            unique[table] = _unique_keys(conn, table)
        for number, columns in enumerate(unique[table]):
            names = [name for name, _ in columns]
            changed = [name for name in names if name in new]
            if not changed:
                continue
            row = {**_typed(conn, table, names, at.where, at.params)[0], **new}
            values = [row[name] for name in names]
            if None in values:  # SQL never calls two NULLs equal
                continue
            mark = (table, number, *(_folded(v, collation) for v, (_, collation) in zip(values, columns)))
            if mark in taken or _holds_already(conn, at, columns, values):
                merging.append((at, changed[0]))
            taken.add(mark)
    return merging


def _find_places(store, known, key, timing, progress) -> _Planner:
    planner, clean = _Planner(store.conn, known, key), _Repeats()
    if not known.needles:
        return planner
    for table, columns, keys, page in _scan(store.conn, timing, progress):
        # One search per value over the whole page; most pages hold nothing.
        fresh = [t for _, texts in page for t in texts if t and clean.is_new(t)]
        needles = known.candidates("\0".join(fresh))
        if not needles:
            for text in fresh:
                clean.add(text)
            continue
        for row_key, texts in page:
            planner.add(table, columns, keys, row_key, texts, needles)
    planner.block_merging_rows(store)
    return planner


def _store_identity(path: Path) -> dict:
    """Which file this is. A copy or a restored backup is another file."""
    where = path.stat()
    return {"inode": where.st_ino, "born": getattr(where, "st_birthtime", None), "device": where.st_dev}


def _require_same_store(path: Path, db: dict, reason: str) -> None:
    here = _store_identity(path)
    # macOS may number the same disk differently after a restart; the birth time stays.
    if any(here[part] != db.get(part) for part in ("inode", "born" if here["born"] else "device")):
        raise ScrubAtRestError("the file was made for another store", reason=reason)


def _prepare(path, kind, key, progress):
    timing: dict = {}
    started = time.monotonic()
    with ReadonlyStore(path) as store:
        marks = _marks(store.conn)  # before the first read: what comes later is new
        known = _choose(store.conn, KINDS[kind], timing, progress)
        chosen_at = time.monotonic()
        planner = _find_places(store, known, key, timing, progress)
        sampled = {table for table, texts in _samples(store.conn) if any(map(known.spans, texts))}
    kinds, places, cuts, by_column = Counter(), Counter(), Counter(), Counter()
    tables = defaultdict(Counter)
    for row in planner.rows:
        for column, cell in row["cells"].items():
            by_column[f"{row['table']}.{column}"] += len(cell["spans"])
            for _, _, refs, span_kind, _ in cell["spans"]:
                kinds[span_kind == "cut"] += 1
                for ref in refs:  # a place that two values share counts for each of them
                    (cuts if span_kind == "cut" else places)[ref] += 1
                    tables[ref][row["table"]] += 1
    plan = {
        "format": PLAN_FORMAT,
        "kind": kind,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "db": {"path": str(path), **_store_identity(path)},
        "key_id": _key_id(key),
        "marks": marks,
        "values": [
            {
                "ref": ref,
                "id": _mac(key, item.value),
                "provider": item.provider,
                "label": item.label_word,
                "shape": _shape(item.value),
                "places": places[ref],
                "cut_places": cuts[ref],
                "tables": dict(sorted(tables[ref].items())),
            }
            for ref, item in enumerate(known.chosen)
        ],
        "sampled_tables": sorted(sampled),
        "numbers_left": [[list(refs), places] for refs, places in sorted(planner.numbers_left.items())],
        "summary": {
            "rows": len(planner.rows),
            "values": len(known.chosen),
            "places": kinds[False],
            "cut_places": kinds[True],
            "number_places_left": sum(planner.numbers_left.values()),
            "rows_by_table": _by_table(planner.rows),
            "places_by_column": dict(sorted(by_column.items())),
            "blocked_places_by_column": dict(sorted(planner.blocked.items())),
            "blocked_rows": planner.blocked_rows,
            "choose_seconds": round(chosen_at - started, 1),
            "find_seconds": round(time.monotonic() - chosen_at, 1),
            **timing,
        },
        "rows": planner.rows,
        "held_rows": planner.held,
    }
    text = json.dumps(plan)
    if known.spans(text):
        raise ScrubAtRestError("plan would hold a value", reason="plan-holds-value")
    return plan, text


# ── Leaving values out, and what came after the plan ────────────────────


def _name_values(values: list[dict]) -> list[dict]:
    """What may be said about a value: its number in the plan, its kind and where it stands."""
    return [{"number": v["ref"], "kind": v["provider"], "tables": v["tables"]} for v in values]


def _without(row: dict, out: set) -> tuple[dict, dict]:
    """The cells that still hold a value to mask, and the old hashes of those that no longer do."""
    cells, untouched = {}, {}
    for column, cell in row["cells"].items():
        spans = [span for span in cell["spans"] if not out.issuperset(span[2])]
        if not spans:
            untouched[column] = cell["old"]
        elif len(spans) == len(cell["spans"]):
            cells[column] = cell
        else:
            cells[column] = {"old": cell["old"], "new": None, "spans": spans}  # hashed once located
    return cells, untouched


def _owner_now(conn, at) -> str:
    owner, column = _OWNER[at.row["table"]]
    return f"{owner}:{_typed(conn, at.row['table'], [column], at.where, at.params)[0][column]}"


class _Replanner:
    """Plans rows again for the values that remain, with the rules and the text prepare had."""

    def __init__(self, conn, key: bytes) -> None:
        self.conn, self.key, self.taken = conn, key, set()
        self.keys = {table: keys for table, _, _, keys in _tables(conn)}
        self.rows, self.blocked, self.groups = [], [], {}

    def block(self, row, cells, reasons):
        refs = _refs_in({"cells": cells})
        self.blocked += [_block_entry(row, column, why, refs) for column, why in reasons.items()]

    def add(self, row, cells, untouched):
        keys = self.keys.get(row["table"], [])
        in_id = {column: "inside-an-id" for column in cells if _is_identity(column) or column in keys}
        if in_id or not row["key"]:  # without its key the row cannot be found again
            return self.block(row, cells, in_id or dict.fromkeys(cells, "inside-an-id"))
        again = {**row, "cells": cells, "untouched": untouched}
        if any(map(_is_identity, untouched)):
            again["id_holds_value"] = True  # one that stays readable, but no output shows it
        at = _find(self.conn, row, "old", self.key, self.taken)
        if at is None:  # it changed since prepare: apply skips and names it
            self.rows.append({**again, "unresolved": True})
            return None
        reasons = {}
        for column, cell in cells.items():
            old = at.texts[column]
            new = _splice(old, [(span[0], span[1], span[4]) for span in cell["spans"]])
            if why := _why_blocked(column, keys, old, new):
                reasons[column] = why
            cells[column] = {**cell, "new": _mac(self.key, new)}
        if reasons:
            return self.block(row, cells, reasons)
        if "reasons" in row:
            place = row["key"] if at.rowid is None else {"_rowid_": at.rowid}
            again["pk"] = _anchor(self.conn, row["table"], place, cells)
        if "group_id" in row:
            again["group"] = self.groups[row["group_id"]] = _owner_now(self.conn, at)
        self.rows.append(again)
        return None

    def finish(self):
        """A copy that changed takes its whole group along, also when only the others gave the name."""
        for row in self.rows:
            if row["group"] is None and "group_id" in row:
                row["group"] = self.groups.get(row["group_id"])


def _leave_out(conn, plan: dict, numbers, key: bytes) -> dict:
    """The plan as if the values with these numbers had not been chosen.

    A place that another value shares is still masked, because it holds that one too. What was
    blocked is worked out again: two entries may no longer become one, or an id stays as it is.
    """
    out = set(numbers)
    if out - {value["ref"] for value in plan["values"]}:
        raise ScrubAtRestError("the plan has no value with this number", reason="unknown-value-number")
    left_out = [value for value in plan["values"] if value["ref"] in out]
    plan = {**plan, "left_out": left_out, "values": [v for v in plan["values"] if v["ref"] not in out]}
    if not out:
        return plan
    again, held = _Replanner(conn, key), {(r["table"], repr(r["key"])) for r in plan["held_rows"]}
    rows = [row for row in plan["rows"] if (row["table"], repr(row["key"])) not in held]
    for row in [*rows, *plan["held_rows"]]:
        cells, untouched = _without(row, out)
        if cells == row["cells"] and "reasons" not in row:
            again.rows.append(row)
        elif cells == row["cells"]:
            again.block(row, cells, row["reasons"])
        elif cells:
            again.add(row, cells, untouched)
    again.finish()
    return {**plan, "rows": again.rows, "summary": {**plan["summary"], "blocked_rows": again.blocked}}


def _number_places_left(plan) -> int:
    """How many places prepare left readable because they hold a number and not a value for sure."""
    out = {value["ref"] for value in plan["left_out"]}
    return sum(places for refs, places in plan["numbers_left"] if not out.issuperset(refs))


def _require_unblocked(plan) -> None:
    if plan["summary"]["blocked_rows"]:
        raise ScrubAtRestError("a value stands where it cannot be masked", reason="blocked-places")


NEW_ROWS_NOTE = (
    "The counts of new rows are a minimum: a new row can carry the number of a deleted one. "
    "Whether a value is left, only a new prepare can tell."
)


def _look_at_new_rows(conn, plan, ready, key) -> dict:
    """Count rows above the plan's row numbers that hold a value and are not about to change.

    A minimum, and never a proof that nothing is left: SQLite gives the number of a deleted
    last row out again, so a new row can stand below the mark.
    """
    marks, select = plan["marks"], KINDS[plan["kind"]]
    planned = {(at.row["table"], at.rowid) for at in ready}
    values = set(_values_in(ready, plan, key))
    known = KnownValues([Selection(value, "assignment", "") for value in sorted(values)])
    out = {value["id"] for value in plan["left_out"]}
    chosen = {value["id"] for value in plan["values"]}
    looked, holding, fresh = 0, Counter(), set()
    for table, columns, _, keys in _tables(conn):
        if keys != ["_rowid_"]:
            continue  # no row numbers that tell new from old
        after = marks["newest"].get(table)
        for page in _pages(conn, table, columns, keys, {}, None if after is None else (after,)):
            looked += len(page)
            for (rowid,), texts in page:
                if (table, rowid) in planned:
                    continue
                texts = [text for text in texts if text]
                found = {item.value for text in texts for item in select(text)}
                found = {value for value in found if _mac(key, value) not in out}
                fresh |= {value for value in found if _mac(key, value) not in chosen}
                holding[table] += bool(found) or any(known.spans(text) for text in texts)
    return {
        "rows_since_prepare": looked,
        "new_rows_with_a_value": dict(sorted((+holding).items())),
        "values_not_in_plan": len(fresh),
        "store_rebuilt_since_prepare": marks["schema_version"] != _schema_version(conn),
        "new_rows_note": NEW_ROWS_NOTE,
    }


# ── Files ───────────────────────────────────────────────────────────────


def _write_private(path: Path, text: str) -> None:
    """Create a new 0600 file, durable before returning. No unfinished file stays behind."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            if hasattr(fcntl, "F_FULLFSYNC"):
                fcntl.fcntl(handle.fileno(), fcntl.F_FULLFSYNC)
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    except BaseException:
        os.unlink(path)  # this call created it: O_EXCL
        raise


def _key_path(undo_path: Path) -> Path:
    return undo_path.with_name(undo_path.name + ".key")


def _key_id(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:16]


def _read_key(undo_path: Path, plan: dict) -> bytes:
    """The key that prepare left beside the undo file."""
    try:
        data, _ = _read_private(_key_path(undo_path), KEY_FORMAT)
    except FileNotFoundError:
        raise ScrubAtRestError("the plan's key file is missing", reason="plan-key-missing") from None
    key = bytes.fromhex(data["key"])
    if _key_id(key) != plan["key_id"]:
        raise ScrubAtRestError("the key file belongs to another plan", reason="plan-key-mismatch")
    return key


def _read_private(path: Path, expected_format: str | tuple[str, ...]) -> tuple[dict, str]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, encoding="ascii") as handle:
        if stat.S_IMODE(os.fstat(handle.fileno()).st_mode) & 0o077:
            raise ScrubAtRestError("file must be mode 0600", reason="file-not-private")
        text = handle.read()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    formats = (expected_format,) if isinstance(expected_format, str) else expected_format
    if not isinstance(data, dict) or data.get("format") not in formats:
        raise ScrubAtRestError("unknown file format", reason="invalid-file")
    return data, hashlib.sha256(text.encode("ascii")).hexdigest()


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(folder), *args],
        capture_output=True,
        text=True,
        env={**maintenance._clean_git_env(), "LC_ALL": "C"},
        timeout=30,
        check=False,  # the exit code is the answer
    )


def _private_target(wanted: Path, what: str) -> Path:
    """Where to create the plan, key or undo file. Refuses any place git could pick up."""
    path = Path(wanted).expanduser().absolute()
    path = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(path):
        raise ScrubAtRestError(f"{what} file already exists", reason=f"{what}-file-exists")
    inside = _git(path.parent, "rev-parse", "--is-inside-work-tree")
    if inside.returncode == 0:
        # Exit 0 is the only answer that means ignored; inside .git, or an error, refuses too.
        if inside.stdout.strip() != "true" or _git(path.parent, "check-ignore", "-q", str(path)).returncode != 0:
            raise ScrubAtRestError(f"{what} file would be visible to git", reason=f"{what}-path-not-ignored")
    elif "not a git repository" not in inside.stderr:
        raise ScrubAtRestError(f"cannot tell whether git sees the {what} path", reason=f"{what}-path-unknown")
    return path


# ── Writing ─────────────────────────────────────────────────────────────


def _is_live(path: Path) -> bool:
    return any(chunk_origin_wipe._same_file(path, live) for live in chunk_origin_wipe._live_db_candidates())


def _require_approval(path: Path, approval: str | None) -> bool:
    live = _is_live(path)
    if live and len((approval or "").strip()) < MIN_APPROVAL_CHARS:
        raise ScrubAtRestError("the live store needs a named approval", reason="live-approval-required")
    return live


@contextmanager
def _backup_lock(config):
    """Keep any backup from copying the store while it changes."""
    folder = Path(config.backup_staging_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / ".backup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ScrubAtRestError("a backup is running", reason="backup-running") from None
        yield
    finally:
        os.close(fd)


@dataclass
class _Located:
    row: dict
    where: str
    params: tuple
    rowid: int | None
    texts: dict


def _candidates(conn, row):
    """Where a planned row may stand now: at its own key, else at its row number."""
    anchor = row["pk"] or row["key"]
    # With IS, a full-text table is read from end to end to find one row number.
    where = " AND ".join("_rowid_=?" if c == "_rowid_" else f"{_quote(c)} IS ?" for c in anchor)
    yield where, tuple(anchor.values())
    pointer = POINTER_COLUMN.get(row["table"])
    if pointer:  # the document moves when its chunk is edited
        sql = f"SELECT {_quote(pointer)} FROM chunk_fts_rowids WHERE chunk_id=?"
        moved = conn.execute(sql, (_chunk_of(row),)).fetchone()
        if moved and moved[0] is not None:
            yield "_rowid_=?", (moved[0],)


def _hash_others(key, rows, cells) -> str:
    return _mac(key, repr([{c: v for c, v in row.items() if c not in cells} for row in rows]))


def _rest(conn, table, cells, where, params, key) -> str:
    """Keyed hash of a row's other columns: whoever reuses its row number has others."""
    return _hash_others(key, _typed(conn, table, _columns(conn, table), where, params), cells)


def _is_planned_row(conn, row, texts, expect, where, params, key) -> bool:
    table, cells = row["table"], row["cells"]
    untouched = row.get("untouched") or {}  # planned columns whose only value was left out
    if untouched:
        now = _typed(conn, table, list(untouched), where, params)[0]
        if any(not isinstance(now[c], str) or _mac(key, now[c]) != old for c, old in untouched.items()):
            return False
    if any(not isinstance(texts[c], str) or _mac(key, texts[c]) != cells[c][expect] for c in cells):
        return False
    if row["group"] and _typed(conn, table, [_OWNER[table][1]], where, params) != [{_OWNER[table][1]: _owner_id(row)}]:
        return False
    # Prepare saw the row before the masking and apply after it, so each keeps a hash of its own.
    others = row.get("others" if expect == "old" else "rest")
    return others is None or others == _rest(conn, table, {**cells, **untouched}, where, params, key)


def _find(conn, row, expect, key, taken) -> _Located | None:
    """A planned row, by its own identity and only if every cell has the expected hash."""
    table = row["table"]
    for where, params in _candidates(conn, row):
        places = [(None, where, params)]
        if "_rowid_" in row["key"]:
            rowids = conn.execute(f"SELECT _rowid_ FROM {_quote(table)} WHERE {where}", params)
            places = [(rowid, "_rowid_=?", (rowid,)) for (rowid,) in rowids]
        found = []
        for rowid, where, params in places:
            for texts in _typed(conn, table, list(row["cells"]), where, params):
                if (table, params) not in taken and _is_planned_row(conn, row, texts, expect, where, params, key):
                    found.append(_Located(row, where, params, rowid, texts))
        if len(found) == 1:
            taken.add((table, found[0].params))  # two planned rows are never one stored row
            return found[0]
    return None


# What says whether a chunk is still the memory apply left behind. Use counters do not.
_CHUNK_STATE = ("created_at", "content_class", "archived", "archived_at", "superseded_by", "aggregated_into")


def _chunk_state(store, chunk_id: str) -> dict | None:
    conn = store.conn
    present = _columns(conn, "chunks")
    columns = [c for c in (*_CHUNK_STATE, *_content_fields("", None)) if c in present]
    found = _typed(conn, "chunks", columns, "id=?", (chunk_id,))
    if not found:
        return None
    pointers = _typed(conn, "chunk_fts_rowids", list(POINTER_COLUMN.values()), "chunk_id=?", (chunk_id,))
    return {
        **found[0],
        "search_documents": sorted(c for row in pointers for c, v in row.items() if v is not None),
        "vectors": {t: hashlib.sha256(raw).hexdigest() for t, raw in _read_vectors(store, chunk_id).items()},
    }


def _changed_state(then: dict | None, now: dict | None) -> list[str]:
    if then is None or now is None:
        return [] if then == now else ["gone" if now is None else "new"]
    # A gap that apply left or found is filled by the pending-embed job; that is no edit.
    return [part for part in then if then[part] != now.get(part) and (part != "vectors" or then[part])]


def _sort_rows(store, rows, expect, key, chunks=None):
    """Split rows into those still as expected and the rest, whole groups at a time.

    ``chunks`` is the state of each chunk after apply; one that moved on takes its group along.
    Each skipped row comes with what changed.
    """
    taken: set = set()
    # A row that could not be planned again was not checked either: it stays skipped.
    found = [(row, None if "unresolved" in row else _find(store.conn, row, expect, key, taken)) for row in rows]
    changed = defaultdict(set)
    for index, (row, at) in enumerate(found):
        if at is None:
            changed[row["group"] or index].add("row")
    for chunk_id, then in (chunks or {}).items():
        changed[f"chunks:{chunk_id}"].update(_changed_state(then, _chunk_state(store, chunk_id)))
    ready, skipped = [], []
    for index, (row, at) in enumerate(found):
        what = changed.get(row["group"] or index)
        if what:
            skipped.append((row, sorted(what)))
        else:
            ready.append(at)
    return ready, skipped


def _by_table(rows) -> dict:
    return dict(sorted(Counter(row["table"] for row in rows).items()))


def _skip_report(skipped) -> dict:
    """Counts by table, and each skipped chunk or row once, by its id."""
    names = {}
    for row, changed in skipped:
        table, name = (None, None)
        if row["group"] and not row.get("id_holds_value"):
            table, name = _OWNER[row["table"]][0], {"id": _owner_id(row)}
        entry = {"table": table or row["table"], "row": name or _row_name(row), "changed": changed}
        names[json.dumps(entry)] = entry
    return {"skipped_rows": _by_table(row for row, _ in skipped), "skipped": list(names.values())}


class _WriteWatch:
    """Sees every row SQLite changes and refuses any that no open statement announced."""

    def __init__(self, conn):
        if not hasattr(conn, "preupdate_hook"):
            raise ScrubAtRestError("cannot watch for unexpected writes", reason="write-watch-unavailable")
        tables = [r for r in conn.execute("PRAGMA table_list") if r[0] == "main"]
        self.keyed = {r[1] for r in tables if r[4] and r[2] != "virtual"}
        self.search = {r[1] for r in tables if r[2] == "virtual"} - {*_VECTOR_TABLES}
        self.conn, self.is_open, self.seen, self.uncounted, self.unexpected = conn, False, Counter(), (), 0

    def __enter__(self):
        self.conn.preupdate_hook(self._changed)
        return self

    def __exit__(self, *_):
        self.conn.preupdate_hook(None)

    def _changed(self, event):
        table = event.table_name
        parent, _, part = table.rpartition("_")
        if parent in self.search and part in {"data", "idx", "config"}:
            return  # the search index's own pages, written whenever it flushes
        if not self.is_open or event.depth:  # depth: written by a trigger
            self.unexpected += 1
        elif table not in self.uncounted:
            # A table without rowids gives no row number, and a vector row is named by its chunk.
            which = None if table in self.keyed else event.rowid
            if parent in _VECTOR_TABLES and part == "rowids":
                which = (event.old or event.new)[1]
            self.seen[(table, event.op, which)] += 1

    @contextmanager
    def statement(self, expected: Counter, uncounted=()):
        """Allow exactly these writes, counted by table, operation and row."""
        self.is_open, self.seen, self.uncounted = True, Counter(), uncounted
        try:
            yield
        finally:
            self.is_open = False
        self.unexpected += self.seen != +expected
        self.check()

    def row_update(self, table, rowid):
        if table not in self.search:
            return self.statement(Counter({(table, "UPDATE", rowid): 1}))
        parts = (f"{table}_content", f"{table}_docsize")  # full-text search replaces both rows
        return self.statement(Counter({(part, op, rowid): 1 for part in parts for op in ("DELETE", "INSERT")}))

    def check(self):
        if self.unexpected:
            raise ScrubAtRestError("a row outside the plan changed", reason="unexpected-write")


def _write_row(conn, watch, at: _Located, texts: dict, fields: dict) -> None:
    table = at.row["table"]
    others = [c for c in _columns(conn, table) if c not in texts and c not in fields]
    before = _typed(conn, table, others, at.where, at.params)
    sets = [f"{_quote(c)}=CAST(? AS TEXT)" for c in texts] + [f"{_quote(c)}=?" for c in fields]
    with watch.row_update(table, at.rowid):
        conn.execute(
            f"UPDATE {_quote(table)} SET {','.join(sets)} WHERE {at.where}",
            (*map(_encode, texts.values()), *fields.values(), *at.params),
        )
        if conn.changes() != 1:
            raise ScrubAtRestError("a planned row was not changed", reason="unexpected-write")
    if _typed(conn, table, others, at.where, at.params) != before:
        raise ScrubAtRestError("a column outside the plan changed", reason="unexpected-write")


def _vector_tables(store) -> tuple[str, ...]:
    return _VECTOR_TABLES if store._binary_index_available else _VECTOR_TABLES[:1]


def _read_vectors(store, chunk_id: str) -> dict[str, bytes]:
    found = {}
    for table in _vector_tables(store):
        row = store.conn.execute(f"SELECT embedding FROM {table} WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row:
            found[table] = bytes(row[0])
    return found


def _put_vectors(store, watch, chunk_id: str, vectors: dict[str, bytes]) -> None:
    """Make both vector tables hold exactly these rows for the chunk."""
    conn, tables, expected = store.conn, _vector_tables(store), Counter()
    for table in tables:
        held = conn.execute(f"SELECT count(*) FROM {table}_rowids WHERE id=?", (chunk_id,)).fetchone()[0]
        expected[(f"{table}_rowids", "DELETE", chunk_id)] = held
        for op in ("INSERT", "UPDATE"):  # sqlite-vec adds the row, then its position
            expected[(f"{table}_rowids", op, chunk_id)] = int(table in vectors)
    pages = {f"{table}_{part}" for table in tables for part in ("chunks", "vector_chunks00", "info")}
    with watch.statement(expected, uncounted=pages):
        store._delete_chunk_vector(conn, chunk_id)
        for table, raw in vectors.items():
            value = "vec_bit(?)" if table == "chunk_vectors_binary" else "?"
            conn.execute(f"INSERT INTO {table}(chunk_id,embedding) VALUES(?,{value})", (chunk_id, raw))
    if _read_vectors(store, chunk_id) != vectors:
        raise ScrubAtRestError("a vector did not read back", reason="unexpected-write")


def _clear_samples(conn, watch, changed: set[str]) -> int:
    """Drop SQLite's samples of the changed tables. ``PRAGMA optimize`` takes new ones."""
    if not _has_samples(conn):
        return 0
    inside_search = tuple(f"{table}_" for table in changed & watch.search)
    cleared = 0
    with watch.statement(Counter(), uncounted={"sqlite_stat4"}):
        for (table,) in list(conn.execute("SELECT DISTINCT tbl FROM sqlite_stat4")):
            if table in changed or table.startswith(inside_search):
                conn.execute("DELETE FROM sqlite_stat4 WHERE tbl=?", (table,))
                cleared += conn.changes()
    return cleared


def _wal_files(path) -> list:
    """Which ``-wal`` and ``-shm`` stand beside the store right now."""
    found = []
    for suffix in ("-wal", "-shm"):
        try:
            found.append(os.stat(f"{path}{suffix}").st_ino)
        except FileNotFoundError:
            found.append(None)
    return found


@contextmanager
def _transaction(path, outcome):
    """One write transaction with triggers off: every copy is changed by its own planned row."""
    with WriterRuntimeStore(path) as store:
        _checkpoint(store)
        conn = store.conn
        conn.config(apsw.SQLITE_DBCONFIG_ENABLE_TRIGGER, 0)
        started = time.monotonic()
        conn.execute("BEGIN IMMEDIATE")
        files = _wal_files(path)
        try:
            with _WriteWatch(conn) as watch:
                yield store, watch
                watch.check()
                # Replaced files mean our lock no longer keeps others out and a commit would be lost.
                if None in files or _wal_files(path) != files:
                    raise ScrubAtRestError("the store's files were replaced", reason="store-files-replaced")
                conn.execute("COMMIT")
        except BaseException:
            if not conn.getautocommit():
                conn.execute("ROLLBACK")
            raise
        outcome["committed"] = True
        outcome["transaction_seconds"] = round(time.monotonic() - started, 3)
        try:
            _checkpoint(store)
            outcome["wal_truncated"] = True
        except Exception:
            outcome["wal_truncated"] = False  # the change is committed; a later checkpoint finishes


@contextmanager
def _snapshot(path):
    """Read the store as it stands at one moment, whatever others write meanwhile. Takes no write lock."""
    with ReadonlyStore(path) as store:
        store.conn.execute("BEGIN")
        try:
            yield store
        finally:
            store.conn.execute("ROLLBACK")


def _masked(at: _Located) -> dict[str, str]:
    cells = at.row["cells"]
    return {c: _splice(at.texts[c], [(s[0], s[1], s[4]) for s in cell["spans"]]) for c, cell in cells.items()}


def _embed(texts: list[str]) -> list[list[float]]:
    from .embeddings import get_embedding_model

    return get_embedding_model().embed_texts(texts)


def _new_vectors(store, ready) -> dict[str, list[float]]:
    """Vectors for the masked chunk text, computed before any service stops. Memory only."""
    texts = {
        _chunk_of(at.row): new["content"]
        for at in ready
        if _embedding_changed(at, new := _masked(at)) and _read_vectors(store, _chunk_of(at.row))
    }
    if not texts:
        return {}
    try:
        vectors = _embed(list(texts.values()))
    except Exception as exc:
        raise ScrubAtRestError(
            f"could not embed the masked text ({type(exc).__name__})", reason="embedding-failed"
        ) from None
    return dict(zip(texts, vectors, strict=True))


def _changes_chunk_text(row) -> bool:
    return row["table"] == "chunks" and "content" in row["cells"]


def _embedding_changed(at: _Located, new: dict) -> bool:
    """Was the chunk's vector made from text that changes? A long chunk is embedded by its start only."""
    return _changes_chunk_text(at.row) and embedding_input(at.texts["content"]) != embedding_input(new["content"])


def _values_in(ready, plan, key) -> list[str]:
    """The values themselves, chosen again from the old text, for the undo file and verify.

    Not read from the spans: where values overlap, one span stands for several of them.
    """
    found = {item.value for at in ready for text in at.texts.values() for item in KINDS[plan["kind"]](text)}
    out = {value["id"] for value in plan["left_out"]}
    return sorted(value for value in found if not out or _mac(key, value) not in out)


def _derived(conn, at: _Located, new: dict) -> tuple[dict, dict]:
    """Fields computed from chunk content: for the new text, and as they stand now."""
    table = at.row["table"]
    if table not in {"chunks", "_chunks_history"} or "content" not in new:
        return {}, {}
    present = _columns(conn, table)
    created_at = _typed(conn, table, ["created_at"], at.where, at.params)[0]["created_at"]
    fields = {c: v for c, v in _content_fields(new["content"], created_at).items() if c in present}
    return fields, _typed(conn, table, list(fields), at.where, at.params)[0]


def _mask_vectors(store, watch, chunk_id, vector, report) -> dict:
    """Replace the chunk's vectors, or remove them. Returns the old ones for the undo file."""
    old = _read_vectors(store, chunk_id)
    if old and vector is None:
        # Stale is worse than missing: the pending-embed job only fills gaps.
        _put_vectors(store, watch, chunk_id, {})
        report["vectors_removed"] += 1
    elif old:
        raw = serialize_f32(vector)
        binary = store.conn.execute("SELECT vec_quantize_binary(?)", (raw,)).fetchone()[0]
        _put_vectors(store, watch, chunk_id, dict(zip(_vector_tables(store), (raw, bytes(binary)))))
        report["vectors_replaced"] += 1
    return old


def _vector_digests(vectors: dict[str, bytes]) -> dict[str, str]:
    return {table: hashlib.sha256(raw).hexdigest() for table, raw in vectors.items()}


def _encode_undo_vectors(entries: list[dict]) -> dict:
    """Index digests by undo row and table, including empty vector sets."""
    digests = {}
    for index, row in enumerate(entries):
        if "vectors" in row:
            vectors = row["vectors"]
            digests[str(index)] = _vector_digests(vectors)
            row["vectors"] = {t: base64.b64encode(raw).decode("ascii") for t, raw in vectors.items()}
    return digests


def _decode_undo_vectors(data: dict) -> None:
    """Validate the whole file before the write window. Restore only these decoded bytes."""
    legacy = data["format"] == LEGACY_UNDO_FORMAT
    digests = {}
    invalid = ScrubAtRestError("cannot verify saved undo vectors", reason="invalid-undo-vectors")
    for index, row in enumerate(data["rows"]):
        if "vectors" not in row:
            continue
        saved = row["vectors"]
        if not isinstance(saved, dict) or not saved.keys() <= set(_VECTOR_TABLES):
            raise invalid
        try:
            vectors = {t: base64.b64decode(raw, validate=True) for t, raw in saved.items()}
        except (TypeError, ValueError):
            raise invalid from None
        digests[str(index)] = _vector_digests(vectors)
        row["vectors"] = vectors
    if legacy and "vector_sha256" not in data:
        print("Warning: legacy undo file has no digests. Saved vectors cannot be checked.", file=sys.stderr)
    elif legacy or data.get("vector_sha256") != digests:
        raise invalid


def _mask_row(store, watch, at: _Located, vectors, report) -> dict:
    """Mask one row and return its undo entry."""
    new = _masked(at)
    fields, old_fields = _derived(store.conn, at, new)
    _write_row(store.conn, watch, at, new, fields)
    entry = {
        **{part: at.row[part] for part in ("table", "pk", "group")},
        "key": at.row["key"] if at.rowid is None else {"_rowid_": at.rowid},
        "cells": {c: {"old": cell["old"], "new": cell["new"]} for c, cell in at.row["cells"].items()},
        "texts": at.texts,
        "fields": old_fields,
    }
    if at.row.get("id_holds_value"):
        entry["id_holds_value"] = True
    if _embedding_changed(at, new):
        chunk_id = _chunk_of(at.row)
        entry["vectors"] = _mask_vectors(store, watch, chunk_id, vectors.get(chunk_id), report)
    elif _changes_chunk_text(at.row):
        report["vectors_kept"] += bool(_read_vectors(store, _chunk_of(at.row)))
    report["rows"][at.row["table"]] += 1
    return entry


def _read_back(conn, ready, expect, key, reason) -> None:
    for at in ready:
        cells = at.row["cells"]
        again = _typed(conn, at.row["table"], list(cells), at.where, at.params)
        if len(again) != 1 or any(_mac(key, again[0][c]) != cell[expect] for c, cell in cells.items()):
            raise ScrubAtRestError("a changed row did not read back", reason=reason)


def _require_count(ready, expect_rows: int) -> None:
    """What the caller agreed to is the rows that match now, not the rows once planned."""
    if len(ready) != expect_rows:
        raise ScrubAtRestError("expected row count mismatch", reason="expected-row-count-mismatch")


def _require_ready(ready, expect_rows: int) -> None:
    if not ready:
        raise ScrubAtRestError("no planned row still has its planned text", reason="nothing-to-change")
    _require_count(ready, expect_rows)


def _require_distinct(conn, ready) -> None:
    if _would_merge(conn, ready):
        raise ScrubAtRestError("two entries would become one", reason="entries-would-merge")


def _apply_plan(path, plan, leave_out, key, undo_path, vectors, expect_rows, outcome, about):
    report = {"rows": Counter(), "vectors_replaced": 0, "vectors_removed": 0, "vectors_kept": 0}
    with _transaction(path, outcome) as (store, watch):
        conn = store.conn
        plan = _leave_out(conn, plan, leave_out, key)  # again: only now can nothing change any more
        _require_unblocked(plan)
        ready, skipped = _sort_rows(store, plan["rows"], "old", key)
        _require_ready(ready, expect_rows)
        _require_distinct(conn, ready)  # a name may have been taken since the check before the stop
        report.update(_look_at_new_rows(conn, plan, ready, key))  # nothing can arrive while we hold the lock
        entries = [_mask_row(store, watch, at, vectors, report) for at in ready]
        changed = {at.row["table"] for at in ready} | set(plan["sampled_tables"])
        report["samples_cleared"] = _clear_samples(conn, watch, changed)
        _read_back(conn, ready, "new", key, "mask-incomplete")
        for at, entry in zip(ready, entries):
            if _chunk_of(at.row) is None:
                entry["rest"] = _rest(conn, at.row["table"], entry["cells"], at.where, at.params, key)
        chunks = {chunk: _chunk_state(store, chunk) for at in ready if (chunk := _chunk_of(at.row))}
        watch.check()
        undo_data = {
            "format": UNDO_FORMAT,
            "vector_sha256": _encode_undo_vectors(entries),
            "warning": UNDO_WARNING,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "db": plan["db"],
            "key": key.hex(),
            **about,
            "value_count": len(plan["values"]),
            "values": _values_in(ready, plan, key),
            "chunks": chunks,
            "rows": entries,
        }
        # Durable before the commit: there is never a masked store without its undo.
        try:
            _write_undo(undo_path, json.dumps(undo_data))
        finally:
            if os.path.lexists(undo_path):
                outcome.update(undo_file_written=True, undo_file=str(undo_path))
    return {**report, **_skip_report(skipped), "values_kept_for_verify": len(undo_data["values"])}


def _write_undo(path, text):
    _write_private(path, text)


def _sort_undo(store, data, key):
    """Rows to restore, rows to skip, and how many never lost their old text."""
    ready, skipped = _sort_rows(store, data["rows"], "new", key, data["chunks"])
    original = {id(at.row) for at in _sort_rows(store, [row for row, _ in skipped], "old", key)[0]}
    return ready, [item for item in skipped if id(item[0]) not in original], len(original)


def _undo_rows(path, data, key, expect_rows, outcome):
    report = {"rows": Counter(), "vectors_restored": 0}
    with _transaction(path, outcome) as (store, watch):
        ready, skipped, original = _sort_undo(store, data, key)
        _require_count(ready, expect_rows)
        for at in ready:
            _write_row(store.conn, watch, at, at.row["texts"], at.row["fields"])
            if "vectors" in at.row:
                vectors = at.row["vectors"]
                _put_vectors(store, watch, _chunk_of(at.row), vectors)
                report["vectors_restored"] += bool(vectors)
            report["rows"][at.row["table"]] += 1
        _read_back(store.conn, ready, "old", key, "undo-incomplete")
    return {**report, "already_original_rows": original, **_skip_report(skipped)}


# ── Commands ────────────────────────────────────────────────────────────


@contextmanager
def _value_free(outcome=None):
    """No SQLite message, SQL or stored text leaves through a log or an exception."""
    failure = None
    try:
        with value_free_sqlite_logging():
            yield
    except (Exception, KeyboardInterrupt, SystemExit) as exc:  # an interrupt names the undo file too
        failure = _failure(exc)
        failure.outcome.update(outcome or {})
    if failure is not None:
        raise failure


def _dry_report(ready, skipped, **more) -> dict:
    skip = _skip_report(skipped)
    return {
        "dry_run": True,
        "would_change_rows": _by_table(at.row for at in ready),
        "would_skip_rows": skip["skipped_rows"],
        "skipped": skip["skipped"],
        "expect_rows": len(ready),
        **more,
    }


def _queue_files(config) -> int:
    """How many files of memories still wait to be stored."""
    folder = Path(config.queue_dir)
    waiting = (
        sum(".jsonl" in entry.name and not entry.name.endswith(".jsonl.held") for entry in folder.iterdir())
        if folder.is_dir()
        else 0
    )
    fallback = Path(config.db_path).parent / "pending-stores.jsonl"
    return waiting + bool(fallback.exists() and fallback.stat().st_size)


def _require_empty_queue(config, outcome) -> None:
    """Text still waiting to be stored would bring a value back after the services resume."""
    outcome["queue_files_waiting"] = _queue_files(config)
    if outcome["queue_files_waiting"]:
        raise ScrubAtRestError("memories still wait in the queue", reason="queue-not-empty")


def _write(path, same_store, live, body, *, queue_outcome=None):
    """Run a write under the existing locks, and under every live gate on the live store."""
    with maintenance._maintenance_lock(path):
        if _is_live(path) != live:
            raise ScrubAtRestError("the target became the live store", reason="live-approval-required")
        same_store()
        if not live:
            return body()
        config = maintenance.MaintenanceConfig(db_path=path, backup_reuse_max_age_hours=24)

        def with_services_stopped():
            if queue_outcome is not None:
                _require_empty_queue(config, queue_outcome)
            return body()

        with _backup_lock(config):
            return _guarded_window(config, with_services_stopped)


def prepare(db_path: Path, plan_path: Path, undo_path: Path, *, kind: str = "credentials", progress=None) -> dict:
    """Read-only. Writes the plan, and beside the future undo file the key the plan needs."""
    with _value_free():
        if kind not in KINDS:
            raise ScrubAtRestError("unknown kind", reason="unknown-kind")
        # Before the long scan, not after it.
        plan_file = _private_target(plan_path, "plan")
        key_file = _private_target(_key_path(_private_target(undo_path, "undo")), "key")
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        key = secrets.token_bytes(32)
        plan, text = _prepare(path, kind, key, progress)
        _write_private(key_file, json.dumps({"format": KEY_FORMAT, "key": key.hex()}))
        try:
            _write_private(plan_file, text)
        except BaseException:
            os.unlink(key_file)
            raise
        shapes = Counter((v["provider"], v["label"], v["shape"]) for v in plan["values"])
        return {
            **plan["summary"],
            "plan": str(plan_file),
            "key_file": str(key_file),
            "numbered_values": _name_values(plan["values"]),
            "value_shapes": [
                {"provider": p, "label": word, "shape": shape, "values": n}
                for (p, word, shape), n in sorted(shapes.items())
            ],
        }


def apply_plan(
    db_path: Path,
    plan_path: Path,
    undo_path: Path,
    *,
    apply: bool = False,
    live_approval: str | None = None,
    expect_rows: int | None = None,
    drop_vectors: bool = False,
    leave_out: tuple[int, ...] = (),
) -> dict:
    """Mask the planned rows. Without ``apply`` it only reports what would change.

    ``leave_out`` names values by their number in the plan. They stay readable where they stand.
    """
    outcome = {"committed": False, "undo_file_written": False}
    with _value_free(outcome):
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        plan, plan_sha = _read_private(Path(plan_path).expanduser(), PLAN_FORMAT)

        def same_store():
            _require_same_store(path, plan["db"], "plan-db-mismatch")

        same_store()
        undo_file = _private_target(undo_path, "undo")
        key = _read_key(undo_file, plan)
        whole_plan = plan
        with _snapshot(path) as store:
            plan = _leave_out(store.conn, whole_plan, leave_out, key)
            left_out = _name_values(plan["left_out"])
            if not apply:
                ready, skipped = _sort_rows(store, plan["rows"], "old", key)
                merging = [
                    {"table": at.row["table"], "column": column, "row": _row_name(at.row)}
                    for at, column in _would_merge(store.conn, ready)
                ]
                arrived = _look_at_new_rows(store.conn, plan, ready, key)
        if not apply:
            if _is_live(path):
                arrived["queue_files_waiting"] = _queue_files(maintenance.MaintenanceConfig(db_path=path))
            return _dry_report(
                ready,
                skipped,
                blocked_rows=plan["summary"]["blocked_rows"],
                rows_that_would_merge=merging,
                left_out=left_out,
                number_places_left=_number_places_left(plan),
                **arrived,
            )
        live = _require_approval(path, live_approval)
        _require_expected_rows(expect_rows)
        _require_unblocked(plan)
        if live:
            config = maintenance.MaintenanceConfig(db_path=path, backup_reuse_max_age_hours=24)
            _live_requirements(config)
            _require_empty_queue(config, outcome)
        with ReadonlyStore(path) as store:
            ready, _ = _sort_rows(store, plan["rows"], "old", key)
            _require_ready(ready, expect_rows)
            _require_distinct(store.conn, ready)
            vectors = {} if drop_vectors else _new_vectors(store, ready)
        started = time.monotonic()
        about = {"plan_sha256": plan_sha, "approval": live_approval, "left_out": left_out}
        report = _write(
            path,
            same_store,
            live,
            lambda: _apply_plan(path, whole_plan, leave_out, key, undo_file, vectors, expect_rows, outcome, about),
            queue_outcome=outcome,
        )
        return {
            "dry_run": False,
            **outcome,
            **report,
            "left_out": left_out,
            "number_places_left": _number_places_left(plan),
            "whole_plan_applied": not report["skipped_rows"],  # says nothing about newer rows
            "window_seconds": round(time.monotonic() - started, 3),
            "undo_file_warning": UNDO_WARNING,
        }


def undo(
    db_path: Path,
    undo_path: Path,
    *,
    apply: bool = False,
    live_approval: str | None = None,
    expect_rows: int | None = None,
    restored_store: bool = False,
) -> dict:
    """Restore the rows in an undo file that still stand as apply left them.

    ``restored_store`` says that the masked store was put back from a backup, and so is
    another file than the one apply changed. Every row is checked all the same.
    """
    outcome = {"committed": False}
    with _value_free(outcome):
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        data, _ = _read_private(Path(undo_path).expanduser(), UNDO_FORMATS)

        def same_store():
            if not restored_store:
                _require_same_store(path, data["db"], "undo-db-mismatch")

        same_store()
        key = bytes.fromhex(data["key"])
        if apply:
            live = _require_approval(path, live_approval)
            _require_expected_rows(expect_rows)
        _decode_undo_vectors(data)
        checked = {"vectors_checked": "vector_sha256" in data}
        with ReadonlyStore(path) as store:
            ready, skipped, original = _sort_undo(store, data, key)
        if not apply:
            return {**_dry_report(ready, skipped, already_original_rows=original), **checked}
        _require_count(ready, expect_rows)  # before any service stops
        started = time.monotonic()
        report = _write(path, same_store, live, lambda: _undo_rows(path, data, key, expect_rows, outcome))
        return {
            "dry_run": False,
            **outcome,
            **report,
            **checked,
            "complete": not report["skipped_rows"],
            "window_seconds": round(time.monotonic() - started, 3),
            "undo_file": str(Path(undo_path).expanduser().absolute()),
            "undo_file_warning": UNDO_WARNING,
        }


def _stamp(file: Path) -> tuple[int, ...]:
    """Which file stands at this path, and in which state. Taken before the file is checked."""
    where = file.lstat()
    return where.st_dev, where.st_ino, where.st_size, where.st_mtime_ns


def _is_plan_of(file: Path, undo_data: dict) -> bool:
    """Whether this is the plan that the masking of this undo file applied, by its checksum."""
    try:
        where = file.lstat()
        if not stat.S_ISREG(where.st_mode) or where.st_nlink != 1 or where.st_uid != os.getuid():
            return False
        with open(os.open(file, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            if not handle.read(64).startswith(b'{"format": "brainlayer-mask-plan-'):
                return False  # whatever else lies here may be large
        plan, plan_sha = _read_private(file, PLAN_FORMATS)
    except (OSError, ValueError, ScrubAtRestError):
        return False
    return plan_sha == undo_data.get("plan_sha256") and plan.get("db") == undo_data["db"]


def _beside_undo(undo_path: Path, undo_data: dict, known) -> tuple[dict[Path, tuple[int, ...]], int]:
    """Each file beside the undo file that holds its plan, with its stamp, and how many others there are."""
    with os.scandir(undo_path.parent) as entries:
        names = {entry.name for entry in entries if not entry.is_dir(follow_symlinks=False)}
    # Never open a store here: closing it would drop the locks SQLite holds on it in this process.
    stores = {name for name in names if names & {f"{name}-wal", f"{name}-shm"}}
    stores |= {name for name in names if name.endswith(("-wal", "-shm", "-journal"))}
    stores.add(Path(undo_data["db"].get("path", "")).name)
    others = names - {file.name for file in known}
    plans = {}
    for name in sorted(others - stores):
        file = undo_path.with_name(name)
        try:
            stamp = _stamp(file)
        except FileNotFoundError:
            continue
        if _is_plan_of(file, undo_data):
            plans[file] = stamp
    return plans, len(others) - len(plans)


def forget_undo(undo_path: Path, *, apply: bool = False, owner_approval: str | None = None) -> dict:
    """Remove the undo file, its key and the plan beside it for good, once the owner has said so.

    Without ``apply`` it only says what would go. Nothing else in this module calls it.
    """
    outcome = {"removed": []}
    with _value_free(outcome):
        path = Path(undo_path).expanduser().absolute()
        files, key_path = {path: _stamp(path)}, _key_path(path)
        data, _ = _read_private(path, UNDO_FORMATS)
        if os.path.lexists(key_path):
            key_stamp = _stamp(key_path)
            if _read_private(key_path, KEY_FORMAT)[0]["key"] == data["key"]:
                files[key_path] = key_stamp
        plans, others = _beside_undo(path, data, files)
        stays = []
        if len(plans) == 1:
            files.update(plans)
        elif plans:  # the checksum says what they hold, not which of them the owner wants to keep
            others += len(plans)
            stays.append("Several files hold this plan, so none of them goes; the owner removes them.")
        else:
            stays.append("The plan was not found beside the undo file; if it still exists, it stays.")
        if others:
            stays.insert(
                0,
                f"{others} other file{'s' * (others != 1)} beside it cannot be shown to belong to this masking "
                f"and stay{'s' * (others == 1)}.",
            )
        report = {
            "files": [str(file) for file in files],
            "holds_values": len(data["values"]),
            "holds_rows": len(data["rows"]),
            "note": "After this, undo and verify cannot run for this masking. Older backups and disk snapshots "
            "can still hold a copy of these files.",
            "other_files": others,
            "others": " ".join(stays),
        }
        if not apply:
            return {"dry_run": True, **outcome, **report}
        if len((owner_approval or "").strip()) < MIN_APPROVAL_CHARS:
            raise ScrubAtRestError("removing the undo needs the owner's word", reason="owner-approval-required")
        changed = 0
        for file, stamp in files.items():  # the one with the values first
            if _stamp(file) != stamp:
                if file == path:  # its key must not go while the values stay
                    raise ScrubAtRestError("the undo file changed; nothing was removed", reason="undo-file-changed")
                changed += 1
                continue
            # A swap between that look and this line is accepted: the folder is the owner's own.
            os.unlink(file)
            outcome["removed"].append(str(file))
        if changed:
            report["others"] = " ".join(
                [*stays, f"{changed} file{'s' * (changed != 1)} changed meanwhile and stayed; see removed."]
            )
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
        return {"dry_run": False, **outcome, **report, "changed": changed, "approval": owner_approval}


_SPECIAL = re.compile(r"[^A-Za-z0-9_.~-]")  # what JSON or URL encoding may change


def _spellings():
    """Functions that write a value out one way each: plain, in nested JSON, URL-encoded."""
    yield str
    for slashes in ("\\" * count for count in range(1, 8)):  # up to three layers of JSON
        yield lambda text, before=slashes: _SPECIAL.sub(lambda m: before + m[0], text)
        for code in ("02x", "02X"):
            yield lambda text, before=slashes, code=code: _SPECIAL.sub(
                lambda m: f"{before}u00{format(ord(m[0]), code)}", text
            )
    for times in (1, 2, 3):
        yield lambda text, times=times: _url(text, times)
        yield lambda text, times=times: re.sub("%(?:25)*[0-9A-F]{2}", lambda m: m[0].lower(), _url(text, times))


def _url(text: str, times: int) -> str:
    for _ in range(times):
        text = quote(text, safe="")
    return text


class _Spelled:
    """Every spelling of a value written out, so that verify has a matcher of its own as well."""

    def __init__(self, value: str) -> None:
        head = value[: _proof_chars(value)]
        # Each form, with the shortest start of it that still counts as the value.
        self.forms = {spell(value): spell(head) for spell in _spellings()}
        self.heads = set(self.forms.values())

    def may_stand_in(self, text: str) -> bool:
        return any(head in text for head in self.heads)

    def spans(self, text: str):
        for form in self.forms:
            at = text.find(form)
            while at >= 0:
                yield at, at + len(form)
                at = text.find(form, at + 1)

    def cut_start(self, text: str) -> int | None:
        sizes = [
            size
            for form, head in self.forms.items()
            for size in range(len(head), min(len(form), len(text) + 1))
            if text.endswith(form[:size])
        ]
        return len(text) - max(sizes) if sizes else None


def _count_left(text: str, needle: _Needle, spelled: _Spelled) -> tuple[int, int]:
    """Whole places and cut-off starts of one value. A place counts if either matcher sees it.

    What prepare leaves readable, because it is a number and not the value for sure, does not count.
    """
    whole, reach = 0, 0
    places = sorted([*(m.span() for m in needle.full.finditer(text)), *spelled.spans(text)])
    for start, end in places:
        whole += start >= reach
        reach = max(reach, end)
    cut = needle.cut_start(text)
    starts = [start for start in (cut[0] if cut and cut[1] else None, spelled.cut_start(text)) if start is not None]
    if not starts:
        return whole, 0
    replaced, _ = _without_numbers(text, [(min(starts), len(text))], places, min(starts))
    return whole, int(bool(replaced[0]))


class _Search:
    """Counts what is left of the values in an undo file."""

    def __init__(self, values: list[str]) -> None:
        self.matchers = [(_Needle(ref, Selection(v, "", "")), _Spelled(v)) for ref, v in enumerate(values)]
        self.whole, self.cut = Counter(), Counter()

    def candidates(self, text: str) -> list:
        # A plain start is one and the same string for both matchers: look for it once.
        return [
            (needle, spelled)
            for needle, spelled in self.matchers
            if spelled.may_stand_in(text) or (needle.head_literal is None and needle.may_stand_in(text))
        ]

    def look(self, where: str, text: str, among: list) -> None:
        for needle, spelled in among:
            whole, cut = _count_left(text, needle, spelled)
            self.whole[where] += whole
            self.cut[where] += cut


def verify(db_path: Path, undo_path: Path, *, progress=None) -> dict:
    """Read-only. Count places where a value, or the cut-off start of one, still stands."""
    with _value_free():
        path = _runtime_path(Path(db_path).expanduser().resolve(strict=True))
        data, _ = _read_private(Path(undo_path).expanduser(), UNDO_FORMATS)
        search, timing, rows = _Search(data["values"]), {}, 0
        started = time.monotonic()
        with ReadonlyStore(path) as store:
            for table, columns, _, page in _scan(store.conn, timing, progress):
                rows += len(page)
                among = search.candidates("\0".join(t for _, texts in page for t in texts if t))
                for _, texts in page if among else ():
                    for column, text in zip(columns, texts):
                        search.look(f"{table}.{column}", text or "", among)
            for table, texts in _samples(store.conn):
                for text in texts:
                    search.look(f"sqlite_stat4:{table}", text, search.candidates(text))
        unchecked = max(0, data["value_count"] - len(data["values"]))
        whole, cut = +search.whole, +search.cut
        return {
            "clean": not whole and not cut and unchecked == 0,
            "values_checked": len(data["values"]),
            "values_not_in_undo_file": unchecked,
            "rows_read": rows,
            "places_left": dict(sorted(whole.items())),
            "cut_places_left": dict(sorted(cut.items())),
            "seconds": round(time.monotonic() - started, 1),
            **timing,
        }
