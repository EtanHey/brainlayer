"""Shape-based masking of personal numbers. No lookups, logging or persistent state.

``brainlayer-scrub`` masks every kind in outbound text. ``number_mask.py`` masks only the
labelled kinds in stored text, and BrainBar's PersonalNumberMask.swift ports that subset.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Iterator
from datetime import date

ALL_KINDS = frozenset({"id", "account", "card", "iban"})
LABELLED_KINDS = frozenset({"id", "account"})

_MARKER = "[personal-number]"
_JSON_DEPTH = 6
_RAW_BYTE = re.compile(r"[\udc80-\udcff]")
_ID = re.compile(
    r"""ת[."״׳'\\ ]{0,8}ז\b|תעודת\s+זהות|מספר\s+זהות"""
    r"""|\b(?:זהות|israeli[ _-]+id|id[ _-]*(?:number|no)|identity[ _-]+number|teudat[ _-]+zehut|passport)\b""",
    re.I,
)
_ACCOUNT = re.compile(
    r"חשבון(?:\s+בנק)?\b|\b(?:bank[ _-]+account(?:[ _-]*(?:number|no))?|account[ _-]*(?:number|no)"
    r"|branch[ &]+(?:and +)?account|(?P<bare>account|acct))\b",
    re.I,
)
_BANK = re.compile(r"\b(?:bank|branch)\b|בנק|סניף", re.I)
# An account named as one of these is a public profile, unless a bank word comes shortly before it.
_PUBLIC_SITE = re.compile(
    r"\b(?:github|gitlab|bitbucket|codeberg|x|twitter|mastodon|bluesky|reddit|discord|telegram|facebook|instagram"
    r"|linkedin|tiktok|youtube|steam|npm|pypi|stack ?overflow)(?:\.com)?(?:['’]s)?[\s-]+(?:user[\s-]+)?\Z",
    re.I,
)
# How many words of the same sentence can stand between the bank word and the site.
_WORDS_BETWEEN = 3
# A dot after a digit, inside a word, or after an initial or one of these short words does not end it.
_SENTENCE_END = re.compile(r"[!?。！？]|(?<!\d)\.(?!\w)")
_ABBREVIATION = re.compile(r"""(?:\b(?:ltd|no|inc|co|corp|st)|בע["״]מ|\.\w)\Z""", re.I)
_WORD = re.compile(r"""\w+(?:["'’״׳־.-]\w+)*""")
# Hebrew prefixes join the bank word. In English it has to start the word.
_BANK_WORD = re.compile(r"(?:\b(?:bank|branch)|בנק|סניף)(?:['’]?s)?(?!\w)", re.I)
# Accents and Hebrew vowel points. They are not word characters, so they would split a word.
_MARKS = re.compile("[\u0300-\u036f\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
_FULL_ACCOUNT = re.compile(r"\d{11}|\d{2}[ -]\d{3}[ -]\d{4,9}")
_DIRECTION = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_LEADING_SPACE = re.compile(rf"(?:\s|{_DIRECTION.pattern})*")
_GAP = re.compile(r"""[\s#:.="'\\/-]*(?:\bis\b[\s#:.="'\\/-]*)?\Z""", re.I)
# What can stand in a tag before the number that the tag before it labels.
_LEAD_IN = re.compile(r"(?:\W*\b(?:no|num|number|is|מס|מספר)\b)*\W*", re.I)
_CAPITAL_ID = re.compile(r"\bID\b")
# Match a whole run once, even if too long to be a card. Never restart at
# each digit of a run that failed a trailing length or boundary check.
_RUN = re.compile(r"\+?\d(?:[ -]*\d)*")
_DATE = re.compile(r"(?:19|20)\d\d([ -]?)\d\d\1\d\d")
# A day (year first, or year last with separators), an optional time, and an optional second day.
_DAY = r"(?:19|20)\d\d([ -]?)\d\d\{0}\d\d|\d\d([ -])\d\d\{1}(?:19|20)\d\d"
_TIME = r"(?:[ -]*(?:[01]\d|2[0-3])(?:[ -]?[0-5]\d){0,2})?"
_CALENDAR = re.compile(f"({_DAY.format(2, 3)}){_TIME}(?:[ -]+({_DAY.format(5, 6)}){_TIME})?")
_MINUTES = re.compile(r":[0-5]\d(?!\d)")
_CARD = re.compile(
    r"4\d{12}(?:\d{3}(?:\d{3})?)?"  # Visa
    r"|5[1-5]\d{14}|(?:222[1-9]|22[3-9]\d|2[3-6]\d\d|27[01]\d|2720)\d{12}"  # Mastercard
    r"|3[47]\d{13}|(?:30[0-5]\d|3[689]\d\d)\d{10}"  # Amex, Diners Club
    r"|(?:6011|65\d\d|64[4-9]\d|62\d\d|35(?:2[89]|[3-8]\d))\d{12,15}"  # Discover, UnionPay, JCB
)
# Inside a longer row, require one consistent printed layout as well as
# the issuer, length and checksum. A whole run can use any grouping.
_PRINTED_CARD = re.compile(
    r"\d{13,19}"
    r"|\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{3})?"
    r"|\d{4}([ -])\d{6}\2\d{4,5}"  # Diners Club, Amex
    r"|4\d{3}([ -])\d{3}\3\d{3}\3\d{3}"  # Legacy Visa
    r"|62\d{4}[ -]\d{13}"  # UnionPay
)
# Country-specific lengths keep the match bounded and separate trailing prose.
_IBAN_LENGTHS = {
    15: "NO",
    16: "BE",
    18: "DK FI FO GL NL",
    19: "MK SI",
    20: "AT BA EE KZ LT LU XK",
    21: "CH HR LI LV",
    22: "BG BH CR DE GB GE IE ME RS VA",
    23: "AE GI IL IQ OM SO TL",
    24: "AD CZ ES MD PK RO SA SE SK TN VG",
    25: "LY PT ST",
    26: "IS TR",
    27: "FR GR IT MC MR SM",
    28: "AL AZ BY CY DO GT HU LB PL SV",
    29: "BR EG PS QA UA",
    30: "JO KW MU",
    31: "MT SC",
    32: "LC",
    33: "RU",
}
_IBAN = re.compile(
    r"(?<![\w-])(?:"
    + "|".join(
        rf"(?:{'|'.join(countries.split())})[0-9]{{2}}(?:[ -]?[A-Z0-9]){{{length - 4}}}"
        for length, countries in _IBAN_LENGTHS.items()
    )
    + r")(?![\w-])",
    re.I | re.ASCII,
)


def _iban(match: re.Match[str]) -> str:
    value = match[0].upper().replace(" ", "").replace("-", "")
    expanded = "".join(str(ord(c) - 55) if c.isalpha() else c for c in value[4:] + value[:4])
    return _MARKER if 2 <= int(value[2:4]) <= 98 and int(expanded) % 97 == 1 else match[0]


def _luhn(digits: str) -> bool:
    # An Israeli ID uses the same alternating weights as a nine-digit Luhn input.
    total = 0
    for i, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if i % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def _is_day(year: str, month: str, day: str) -> bool:
    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return False
    return True


def _is_date(raw: str, digits: str) -> bool:
    return bool(_DATE.fullmatch(raw)) and _is_day(digits[:4], digits[4:6], digits[6:])


def _is_date_tag(tag: str) -> bool:
    """Only a year-first date, with separators. Eight digits together can be an old ID."""
    tag = _DIRECTION.sub("", tag).strip()
    return tag[4:5] in ("-", " ") and _is_date(tag, _digits(tag))


def _is_calendar(raw: str, after: str) -> bool:
    """A real date, with or without a time, or two of them: never an account number."""
    if len(raw) > 48:
        return False
    if raw[-2] in " -" and _MINUTES.match(after):
        # The run stops at a colon, so its last digit is the hour of a time such as 9:30.
        raw = raw[:-1].rstrip(" -")
    match = _CALENDAR.fullmatch(raw)
    if not match:
        return False
    for day in filter(None, (match[1], match[4])):
        digits = _digits(day)
        if day[2] in " -":
            first, second, year = digits[:2], digits[2:4], digits[4:]
            if not _is_day(year, second, first) and not _is_day(year, first, second):
                return False
        elif not _is_day(digits[:4], digits[4:6], digits[6:]):
            return False
    return True


def _bank_word_before(text: str, site: int, cut: bool) -> bool:
    """Whether a bank word stands shortly before the ``site`` offset, in the same sentence."""
    start = 0
    for end in _SENTENCE_END.finditer(text):
        if end.start() >= site:
            break
        lead = text[: end.start()]
        # A word that is cut short before the dot may be an abbreviation.
        if end[0] == "." and (_ABBREVIATION.search(lead) or cut and re.fullmatch(r"""[\w"״]*""", lead)):
            continue
        start = end.end()
    words = _WORD.findall(_MARKS.sub("", text[start:site]))
    # When the start of the sentence is missing, a bank word may have been there. After a space the
    # first word in view is whole. Otherwise it can be the end of the bank word itself.
    if cut and not start and len(words) <= _WORDS_BETWEEN + (not text[0].isspace()):
        return True
    return any(_BANK_WORD.search(word) for word in words[-_WORDS_BETWEEN - 1 :])


def _end_label(text: str) -> str:
    """Classify a bounded prefix without retaining the supplied text."""
    cut = len(text) >= 64
    text = _DIRECTION.sub("", text[-64:])
    for match in _ACCOUNT.finditer(text):
        if _GAP.fullmatch(text[match.end() :]):
            site = _PUBLIC_SITE.search(text[: match.start()])
            if site:
                if not _bank_word_before(text, site.start(), cut):
                    continue
                return "bank"
            if not match["bare"] or _BANK.search(text) or _BANK.search(_MARKS.sub("", text)):
                return "bank"
            if not re.search(r"\blogin\s+$", text[: match.start()], re.I):
                return "account"
    for pattern in (_ID, _CAPITAL_ID):
        if any(_GAP.fullmatch(text[m.end() :]) for m in pattern.finditer(text)):
            return "id"
    return ""


def _trailing_id(after: str) -> bool:
    match = _ID.search(after)
    return bool(match and match.start() <= 15 and not re.search(r"[\d.!?。！？]", after[: match.start()]))


def _is_personal(raw: str, digits: str, context: str, before: str, after: str, kinds: frozenset[str]) -> bool:
    if not 4 <= len(digits) <= 19:
        return False
    if context in ("bank", "account") and "account" not in kinds:
        context = ""
    if context in ("bank", "account") and _is_calendar(raw, after):
        return False
    if context == "bank":
        return len(digits) != 4 or not 1900 <= int(digits) <= 2099
    if context == "account" and (6 <= len(digits) <= 10 or _FULL_ACCOUNT.fullmatch(raw)):
        return True
    if "id" in kinds and context == "id" and len(digits) == 8:
        return _luhn(digits.zfill(9))
    if "id" in kinds and len(digits) == 9 and _luhn(digits):
        # The marker stands in for the previous number on a second pass.
        prefix = re.split(r"\d", before[-40:].rpartition(_MARKER)[2])[-1]
        return bool(context == "id" or _ID.search(prefix) or _trailing_id(after))
    return bool("card" in kinds and _CARD.fullmatch(digits) and _luhn(digits))


def _card_spans(raw: str, digits: str) -> Iterator[tuple[int, int]]:
    # No printed layout spans more than five groups. Match against offsets
    # so even arbitrarily long separators never need copying.
    starts = deque(maxlen=5)
    end = 0
    for group in re.finditer(r"\d+", raw):
        starts.append((end, group.start()))
        end += len(group[0])
        for start, offset in starts:
            if end - start < 13:
                break
            if (
                _PRINTED_CARD.fullmatch(raw, offset, group.end())
                and _CARD.fullmatch(digits, start, end)
                and _luhn(digits[start:end])
            ):
                yield offset if start else 0, group.end()
                break


def _digits(raw: str) -> str:
    return raw.lstrip("+").replace(" ", "").replace("-", "")


def _cards_in(raw: str, digits: str) -> list[tuple[int, int]]:
    # Candidates arrive in end order. A longer match can start earlier
    # than a previous one, so merge overlaps before copying any prefix.
    spans = []
    for start, end in _card_spans(raw, digits):
        while spans and start < spans[-1][1]:
            start = min(start, spans.pop()[0])
        spans.append((start, end))
    return spans


def _mask_run(raw: str, context: str, before: str, after: str, kinds: frozenset[str]) -> str:
    """Mask one whole run of digits and separators, or the parts of it that are personal."""
    digits = _digits(raw)
    spans = _cards_in(raw, digits) if len(digits) >= 13 else []
    if "card" not in kinds:
        # A kept card wins over the label before it.
        if _CARD.fullmatch(digits) and _luhn(digits):
            return raw
        if spans:
            return _mask_around(raw, spans, context, before, after, kinds)
    if _is_personal(raw, digits, context, before, after, kinds):
        return _MARKER
    return _mask_around(raw, spans, context, before, after, kinds) if spans else raw


def _mask_around(
    raw: str, spans: list[tuple[int, int]], context: str, before: str, after: str, kinds: frozenset[str]
) -> str:
    def remainder(piece: str, first: bool, last: bool) -> str:
        # A card breaks label context. Only the outer edges of the original
        # run can inherit a leading label or a trailing ID description.
        def replace(match: re.Match[str]) -> str:
            left = first and match.start() == 0
            right = last and match.end() == len(piece)
            return _mask_run(match[0], context if left else "", before if left else "", after if right else "", kinds)

        return _RUN.sub(replace, piece)

    parts = []
    pos = 0
    for start, end in spans:
        # A card still separates its neighbours when cards themselves are kept.
        parts.append(remainder(raw[pos:start], pos == 0, False))
        parts.append(_MARKER if "card" in kinds else raw[start:end])
        pos = end
    parts.append(remainder(raw[pos:], False, True))
    return "".join(parts)


def _mask_text(text: str, all_numbers: bool, label: str, kinds: frozenset[str], label_text: str = "") -> str:
    """Mask one line. ``label_text`` is the tag that gave ``label``, for a number after a short lead-in."""

    def replace(match: re.Match[str]) -> str:
        raw = match[0]
        before = text[max(0, match.start() - 64) : match.start()]
        after = text[match.end() : match.end() + 40]
        # A decoded JSON newline separates runs. $ also matches before it.
        if re.search(r"(?:\w|\w-|\d\.)\Z", before) or re.match(r"(?:\w|-\w|\.\d)", after):
            return raw
        digits = _digits(raw)
        if len(digits) < 4:
            return raw
        if all_numbers and len(digits) >= 7 and not _is_date(raw, digits):
            return _MARKER
        context = label if match.start() == label_start else _end_label(before)
        masked = _mask_run(raw, context, before, after, kinds)
        if masked == raw and label_text and match.start() < 64 and _LEAD_IN.fullmatch(before):
            # "#" or "no." can stand before the number. Read both tags as one text.
            context = _end_label(f"{label_text} {before}"[-64:]) or label
            if not (context == "id" and _is_date_tag(raw)):
                masked = _mask_run(raw, context, before, after, kinds)
        return masked

    if "iban" in kinds:
        text = _IBAN.sub(_iban, text)
    # Only the first item can use a carried label. Compute the offset once,
    # even when the line contains thousands of separate runs.
    label_start = _LEADING_SPACE.match(text).end() if label else -1
    return _RUN.sub(replace, text)


# Decode individual JSON strings so duplicate keys, whitespace and numeric
# precision survive. Track only syntax and label categories between lines.
_TOKEN = re.compile(r'\s+|"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[][{}:,]')
# json.dumps writes these and json.loads reads them, so stored documents can hold them.
_STORED_TOKEN = re.compile(_TOKEN.pattern + "|NaN|-?Infinity")


def _encode_readable(raw: str, masked: str) -> str:
    """Keep literal letters literal, so text search still finds the words beside a number."""
    if raw.isascii():
        return json.dumps(masked, ensure_ascii=True)
    # A lone surrogate came from an escape and cannot be stored as a literal.
    return re.sub("[\ud800-\udfff]", lambda m: f"\\u{ord(m[0]):04x}", json.dumps(masked, ensure_ascii=False))


def _encode_changed(raw: str, value: str, masked: str) -> str:
    if not _RAW_BYTE.search(raw):
        return json.dumps(masked, ensure_ascii=True)
    # JSON decoding collapses literal surrogate escapes and surrogateescaped
    # bytes to the same character. Decode again with just the raw bytes marked.
    # Masking preserves the order and count of these non-digit characters.
    marked = json.loads(_RAW_BYTE.sub("?", raw))
    origins = iter(value[m.start()] != marked[m.start()] for m in _RAW_BYTE.finditer(value))
    parts = ['"']
    pos = 0
    for match in _RAW_BYTE.finditer(masked):
        if next(origins):
            parts.extend((json.dumps(masked[pos : match.start()])[1:-1], match[0]))
            pos = match.end()
    parts.append(json.dumps(masked[pos:])[1:])
    return "".join(parts)


def _field_label(value: str) -> str:
    if len(value) > 64:
        return ""
    key = _DIRECTION.sub("", value).strip().rstrip(":# ")
    if key == "ID":
        return "capital-id"
    key = key.casefold()
    if key in ("type", "label", "value"):
        return key
    if key == "tz" or _ID.search(key):
        return "id"
    # Keep Hebrew prefixes and descriptive key names such as "my account number".
    # Case folding above keeps plain-text uppercase ID out of the key rule.
    return _end_label(key)


def _json_label(recent: tuple[str, ...], in_tags: bool = False) -> str:
    # No braces, nested objects, unrelated fields or intervening values may
    # occur between the label and its value. Never treat an "ID" key as prose.
    match recent:
        case ("label" | "type", ":", category, ",", "value", ":") | (*_, "[", category, ","):
            return "id" if category == "capital-id" else category
        case (*_, category, ":"):
            return category
        case (*_, category, ",") if in_tags:
            return "id" if category == "capital-id" else category
        case _:
            return ""


_KEY_MARKER = re.compile(r"\[(personal-number|REDACTED:[\w-]+)(?::[0-9]+)?\]")


class _MaskedKeys:
    """Reserve decoded marker names until this object closes, including literal markers."""

    def __init__(self) -> None:
        self.assigned: dict[tuple[bytes, str], str] = {}
        self.used: set[str] = set()
        self.next_counter: dict[tuple[str, str, str], int] = {}

    def reserve(self, original: str, masked: str) -> str:
        marker = _KEY_MARKER.search(masked)
        if not marker:
            return masked
        # A known value spanning JSON quotes can shift the original token
        # alignment. Match the incoming name too, before adding any counter.
        identity = hashlib.sha256(original.encode("utf-8", "surrogatepass")).digest(), masked
        if identity in self.assigned:
            return self.assigned[identity]
        if masked in self.used:
            # Earlier lines may already be on stdout. Give the arriving key
            # the next free name even when it is itself a literal marker.
            prefix, suffix = masked[: marker.start()], masked[marker.end() :]
            family = prefix, marker[1], suffix
            counter = self.next_counter.get(family, 2)
            while masked in self.used:
                masked = f"{prefix}[{marker[1]}:{counter}]{suffix}"
                counter += 1
            self.next_counter[family] = counter
        self.assigned[identity] = masked
        self.used.add(masked)
        return masked


class PersonalNumberFilter:
    """One instance per stream. Plain labels expire on the next nonempty line.

    ``readable_json`` is for text that is stored: letters stay literal, and object keys are
    left alone, because two keys masked to the same text would lose a value. A field in
    ``kept_fields``, at any depth, keeps its value, or the plain values of its list. An object
    under it is masked field by field. ``tags`` is for a tag list: each item can label the next
    one, where any other list has a label only in its first item, and is masked line by line.
    """

    def __init__(
        self,
        *,
        all_numbers: bool = False,
        kinds: frozenset[str] = ALL_KINDS,
        readable_json: bool = False,
        kept_fields: frozenset[str] = frozenset(),
        tags: bool = False,
        distinct_keys: bool = False,
    ) -> None:
        if not kinds <= ALL_KINDS:
            raise ValueError("unknown personal number kind")
        self.all_numbers = all_numbers
        self.kinds = kinds
        self.readable_json = readable_json
        self.kept_fields = kept_fields
        self.tags = tags
        self.distinct_keys = distinct_keys
        # One entry per open object. The record is made at its first masked key.
        self._objects: list[_MaskedKeys | None] = []
        self._label = ""
        # In a tag list: the tag that gave the label, and the tag read last.
        self._label_text = ""
        self._last_tag = ""
        # Each open bracket, and whether it is the list of a kept field.
        self._open: list[tuple[str, bool]] = []
        self._key = ""
        self._recent: tuple[str, ...] = ()

    def mask(self, text: str, *, original: str | None = None) -> str:
        return self._mask_line(text, 0, original if self.distinct_keys else None)

    def _mask_line(self, text: str, depth: int, original: str | None = None) -> str:
        stripped = text.strip()
        if not stripped:
            return text
        if self._open or stripped.startswith(("{", "[")) or (depth < _JSON_DEPTH and stripped.startswith('"')):
            try:
                return self._json_line(text, depth, original if original != text else None)
            except ValueError:
                # Log prefixes and backslash-escaped fragments are ordinary text.
                self._open = []
                self._objects.clear()
                self._key = ""
                self._recent = ()
        label, self._label = self._label, _end_label(text)
        label_text, self._label_text = self._label_text, ""
        result = _mask_text(text, self.all_numbers, label, self.kinds, label_text)
        if stripped.startswith("-") and stripped[1:].isdigit() and result.strip() == "-" + _MARKER:
            return result.replace("-" + _MARKER, _MARKER, 1)
        return result

    def _json_line(self, text: str, depth: int, original: str | None) -> str:
        pos = 0
        original_pos = 0
        parts = []
        token = _STORED_TOKEN if self.readable_json else _TOKEN
        while pos < len(text):
            # Never restart inside a malformed, backslash-escaped string.
            match = token.match(text, pos)
            if not match:
                raise ValueError
            raw = match[0]
            pos = match.end()
            # The CLI has already replaced secrets. Match the input in lockstep
            # for key identity only, never for output or masking decisions.
            source = None
            if original is not None:
                before = token.match(original, original_pos)
                if before and before[0] == raw:
                    original_pos = before.end()
                elif before and raw.startswith('"') and before[0].startswith('"'):
                    original_pos = before.end()
                    try:
                        source = json.loads(before[0])
                    except json.JSONDecodeError:
                        # A malformed original must not disrupt value masking.
                        original = None
                else:
                    original = None
            if raw.isspace():
                parts.append(raw)
                continue
            if raw in "{[":
                self._open.append((raw, raw == "[" and self._is_kept_field()))
                if self.distinct_keys and raw == "{":
                    self._objects.append(None)
            elif raw in "}]" and self._open:
                bracket, _ = self._open.pop()
                if self.distinct_keys and bracket == "{":
                    self._objects.pop()
            if self.readable_json and raw.startswith('"') and self._is_key(text, pos):
                self._key = json.loads(raw)
                category, masked = _field_label(self._key), raw
            else:
                is_key = bool(self._objects) and raw.startswith('"') and self._is_key(text, pos)
                category, masked = self._json_token(raw, depth, is_key, source)
            self._recent = (*self._recent[-5:], category)
            parts.append(masked)
        self._label = self._label_text = ""
        if not self._open:
            self._key = ""
            self._recent = ()
        return "".join(parts)

    def _is_key(self, text: str, end: int) -> bool:
        # The colon can be on the next line, so the place in the object counts as well.
        if self._open and self._open[-1][0] == "{" and self._recent[-1:] in (("{",), (",",)):
            return True
        return bool(re.compile(r"\s*:").match(text, end))

    def _is_kept_field(self) -> bool:
        return self._key in self.kept_fields and not (self._open and self._open[-1][0] == "[")

    def _is_kept(self) -> bool:
        return bool(self._open and self._open[-1][1]) or self._is_kept_field()

    def _nested(self, label: str, label_text: str = "") -> PersonalNumberFilter:
        nested = PersonalNumberFilter(
            all_numbers=self.all_numbers,
            kinds=self.kinds,
            readable_json=self.readable_json,
            kept_fields=self.kept_fields,
            distinct_keys=self.distinct_keys,
        )
        nested._label, nested._label_text = label, label_text
        return nested

    def _mask_tag(self, tag: str, label: str) -> str:
        """Mask one tag like a text of its own. Only its first line takes the label of the tag before."""
        label_text, self._last_tag = self._last_tag if label else "", tag
        if label == "id" and _is_date_tag(tag):
            return tag
        lines = self._nested(label, label_text)
        masked = "".join(lines.mask(line) for line in re.findall(r"[^\n]*\n|[^\n]+", tag))
        # A label and its number can also stand on two lines with words between.
        return self._nested("")._mask_line(masked, 1) if "\n" in tag else masked

    def _json_token(self, raw: str, depth: int, is_key: bool, source: str | None) -> tuple[str, str]:
        if raw in "[]{}:,":
            return raw, raw
        in_tags = self.tags and bool(self._open) and self._open[-1][0] == "["
        context = _json_label(self._recent, in_tags)
        if raw.startswith('"'):
            value = json.loads(raw)
            if self._is_kept():
                return _field_label(value), raw
            label_text = ""
            if self._label_text and not self._open and not self._recent and not _is_date_tag(value):
                # A quoted value at the start of a tag takes the label like the bare one.
                context, label_text = self._label, self._label_text
            if in_tags:
                masked = self._mask_tag(value, context)
            elif depth == _JSON_DEPTH:
                # Still tokenize the last container so masked numbers are
                # quoted, but do not recurse into any more encoded documents.
                masked = _mask_text(value, self.all_numbers, context, self.kinds, label_text)
            else:
                masked = self._nested(context, label_text)._mask_line(value, depth + 1, source)
            if is_key and _KEY_MARKER.search(masked):
                keys = self._objects[-1] = self._objects[-1] or _MaskedKeys()
                masked = keys.reserve(value if source is None else source, masked)
            if masked == value:
                return _field_label(value), raw
            encoded = _encode_readable(raw, masked) if self.readable_json else _encode_changed(raw, value, masked)
            return _field_label(value), encoded
        if self._is_kept():
            return "", raw
        if raw.lstrip("-").isdigit() and _mask_text(raw.lstrip("-"), self.all_numbers, context, self.kinds) == _MARKER:
            return "", json.dumps(_MARKER)
        return "", raw
