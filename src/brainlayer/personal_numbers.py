"""Shape-based masking for outbound text. No lookups, logging or persistent state."""

from __future__ import annotations

import json
import re
from datetime import date

_MARKER = "[personal-number]"
_ID = re.compile(
    r"""ת[."״׳'\\ ]{0,8}ז\b|תעודת\s+זהות|מספר\s+זהות|\b(?:id[ _-]*(?:number|no)|teudat[ -]+zehut|passport)\b""",
    re.I,
)
_ACCOUNT = re.compile(
    r"""(?:חשבון(?:\s+בנק)?|\b(?:bank[ _-]+account(?:[ _-]*(?:number|no))?|account[ _-]*(?:number|no)"""
    r"""|branch[ &]+(?:and +)?account))\b[\s#:.="'\\/-]*$""",
    re.I,
)
# Match a whole run once, even if too long to be a card. Never restart at
# each digit of a run that failed a trailing length or boundary check.
_RUN = re.compile(r"\+?\d(?:[ -]*\d)*")
_DATE = re.compile(r"(?:19|20)\d\d([ -]?)\d\d\1\d\d")
_CARD = re.compile(
    r"4\d{12}(?:\d{3}(?:\d{3})?)?"  # Visa
    r"|5[1-5]\d{14}|(?:222[1-9]|22[3-9]\d|2[3-6]\d\d|27[01]\d|2720)\d{12}"  # Mastercard
    r"|3[47]\d{13}|(?:30[0-5]\d|3[689]\d\d)\d{10}"  # Amex, Diners Club
    r"|(?:6011|65\d\d|64[4-9]\d|62\d\d|35(?:2[89]|[3-8]\d))\d{12,15}"  # Discover, UnionPay, JCB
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


def _is_date(raw: str, digits: str) -> bool:
    if not _DATE.fullmatch(raw):
        return False
    try:
        date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return False
    return True


def _mask_text(text: str, all_numbers: bool, label: str) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match[0]
        before = (label + text[max(0, match.start() - 64) : match.start()])[-64:]
        after = text[match.end() : match.end() + 40]
        if re.search(r"(?:\w|\w-|\d\.)$", before) or re.match(r"(?:\w|-\w|\.\d)", after):
            return raw
        digits = raw.lstrip("+").replace(" ", "").replace("-", "")
        if all_numbers and len(digits) >= 7 and not _is_date(raw, digits):
            return _MARKER
        if 4 <= len(digits) <= 19 and _ACCOUNT.search(before):
            return _MARKER
        if len(digits) == 9 and (_ID.search(before[-40:]) or _ID.search(after)) and _luhn(digits):
            return _MARKER
        if _CARD.fullmatch(digits) and _luhn(digits):
            return _MARKER
        return raw

    text = _IBAN.sub(_iban, text)
    return _RUN.sub(replace, text)


# Preserve formatting, duplicate keys and numeric precision. Decode individual
# strings to see escaped labels and embedded JSON, quoting masked bare integers.
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


_JSON_GAP = re.compile(r"(?:[\s\[\]{}:,]|true|false|null)*")


def _field_label(key: str) -> str:
    # Only retain a label category between lines, never any input value.
    if _ACCOUNT.search(key):
        return "account number: "
    if _ID.search(key):
        return "ID number: "
    return ""


def _mask_line(text: str, all_numbers: bool, label: str, depth: int) -> tuple[str, str]:
    stripped = text.strip()
    if not stripped:
        return text, label
    # A digit-only line can be a JSON scalar. Inside a string it is already quoted.
    is_integer = depth == 0 and re.fullmatch(r"-?\d+\s*[,}\]]?", stripped)
    if depth >= 6 or not (is_integer or stripped.startswith(("{", "[", '"'))):
        return _mask_text(text, all_numbers, label), ""

    parts = []
    previous = 0
    field = ""
    for match in _TOKEN.finditer(text):
        gap = text[previous : match.start()]
        if not _JSON_GAP.fullmatch(gap):
            # Log prefixes and backslash-escaped fragments are ordinary text.
            return _mask_text(text, all_numbers, label), ""
        context = field if gap.strip() == ":" else label if not previous else ""
        raw = match[0]
        field = ""
        if raw.startswith('"'):
            try:
                value = json.loads(raw)
            except ValueError:
                return _mask_text(text, all_numbers, label), ""
            field = _field_label(value[-48:])
            masked, _ = _mask_line(value, all_numbers, context, depth + 1)
            if masked != value:
                raw = json.dumps(masked, ensure_ascii=True)
        elif raw.lstrip("-").isdigit() and _mask_text(raw.lstrip("-"), all_numbers, context) == _MARKER:
            raw = json.dumps(_MARKER)
        parts.extend((gap, raw))
        previous = match.end()
    tail = text[previous:]
    if not _JSON_GAP.fullmatch(tail):
        return _mask_text(text, all_numbers, label), ""
    parts.append(tail)
    return "".join(parts), field if tail.strip() == ":" else ""


class PersonalNumberFilter:
    """One instance per stream, for JSON fields split across lines."""

    def __init__(self, *, all_numbers: bool = False) -> None:
        self.all_numbers = all_numbers
        self._label = ""

    def mask(self, text: str) -> str:
        result, self._label = _mask_line(text, self.all_numbers, self._label, 0)
        return result
