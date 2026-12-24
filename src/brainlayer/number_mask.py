"""Mask labelled ID and bank account numbers in text bound for the store. Off by default.

BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled turns it on. Bare numbers, cards and IBANs are
kept. Each write path runs it once, after the credential scrub and before any hash.
BrainBar writes without Python, so PersonalNumberMask.swift ports this file;
tests/fixtures/personal_numbers/golden.json holds both to the same output.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
from pathlib import Path

from .personal_numbers import LABELLED_KINDS, PersonalNumberFilter

logger = logging.getLogger(__name__)

SETTING = "BRAINLAYER_MASK_PERSONAL_NUMBERS"
LABELLED = "labelled"
# Row and queue-event key naming the fields that already went through the mask, so a
# later step on the same path does not run it again. Never present while the mask is off.
MASKED_FIELDS_KEY = "numbers_masked"

# A cheap superset of what the labelled kinds can match. Escaped JSON and direction
# marks can hide a label from it, and ß folds to ss, so those always get the full pass.
_FOUR_DIGITS = re.compile(r"\d(?:[ -]*\d){3}")
_LABEL_HINT = re.compile(
    r"""ID|\\u|[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069ßẞ]|זהות|חשבון|ת[."״׳'\\ ]{0,64}ז"""
    r"""|(?i:israeli|id[ _-]*n|identity|zehut|passport|account|acct|branch|tz)"""
)


def _env_file_setting(path: str) -> str | None:
    # Hooks do not run under brainlayer-env-run.sh, so read the file it would read, in the
    # same grammar. Importing config instead would resolve every op reference in the file.
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    except OSError as error:
        logger.warning("Could not read the env file for %s: %s", SETTING, type(error).__name__)
        return None
    found = None
    for line in lines:
        key, separator, value = line.strip().removeprefix("export ").partition("=")
        value = value.strip()
        if not separator or key.strip() != SETTING or "$(" in value or "`" in value:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found = value
    return found


_cached_env_file_setting = functools.lru_cache(maxsize=8)(_env_file_setting)


@functools.lru_cache(maxsize=8)
def _is_labelled(value: str) -> bool:
    value = value.strip().casefold()
    if value not in ("", "0", "false", "no", "off", LABELLED):
        # A stored number cannot be unmasked, so a typo must not switch this on.
        logger.warning("%s has an unknown value; only %r turns the mask on", SETTING, LABELLED)
    return value == LABELLED


def enabled() -> bool:
    """Whether new text is masked. The env file is read once per process."""
    value = os.environ.get(SETTING)
    if value is None:
        path = os.environ.get("BRAINLAYER_ENV_FILE") or "~/.config/brainlayer/brainlayer.env"
        value = _cached_env_file_setting(os.path.expanduser(path))
    return _is_labelled(value or "")


def mask_labelled_numbers(text: str) -> str:
    """Mask labelled ID and bank account numbers, whatever the setting says."""
    if not _FOUR_DIGITS.search(text) or not _LABEL_HINT.search(text):
        return text
    # Line by line, like brainlayer-scrub: JSON lines inside prose stay valid JSON.
    numbers = PersonalNumberFilter(kinds=LABELLED_KINDS, readable_json=True)
    return "".join(numbers.mask(line) for line in re.findall(r"[^\n]*\n|[^\n]+", text))


def mask_for_storage(text: str) -> str:
    """The one mask every writer uses on text bound for the store."""
    return mask_labelled_numbers(text) if enabled() else text


def mask_value_for_storage(value: object) -> object:
    """Mask a stored field that may be JSON, keeping its type and keeping it valid JSON."""
    if not enabled():
        return value
    if isinstance(value, str):
        masked = mask_labelled_numbers(value)
        if masked == value or not _is_json(value) or _is_json(masked):
            return masked
        # Python accepts NaN, which the filter reads as prose.
        return json.dumps(_mask_leaves(json.loads(value)), ensure_ascii=False)
    if isinstance(value, (dict, list, tuple)):
        # Mask the whole document, so a key such as "account_number" labels its value.
        encoded = json.dumps(value, ensure_ascii=False)
        masked = mask_labelled_numbers(encoded)
        if masked == encoded:
            return value
        return json.loads(masked) if _is_json(masked) else _mask_leaves(value)
    return value


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _mask_leaves(value: object) -> object:
    if isinstance(value, str):
        return mask_labelled_numbers(value)
    if isinstance(value, dict):
        return {key: _mask_leaves(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mask_leaves(item) for item in value]
    return value


def masked_fields(*fields: str) -> dict[str, list[str]]:
    """The marker for a row or event whose ``fields`` were just masked; empty while off."""
    return {MASKED_FIELDS_KEY: list(fields)} if enabled() else {}
