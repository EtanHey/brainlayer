"""Mask labelled ID and bank account numbers in text bound for the store. Off by default.

BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled turns it on. Bare numbers, cards and IBANs are
kept, and so are JSON keys. Each write path runs it once, after the credential scrub and
before any hash. A mask that fails raises: a writer never falls back to the raw text.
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

from .personal_numbers import _IBAN, _MARKER, _RUN, LABELLED_KINDS, PersonalNumberFilter

logger = logging.getLogger(__name__)

SETTING = "BRAINLAYER_MASK_PERSONAL_NUMBERS"
LABELLED = "labelled"
# Row and queue-event key naming the fields that already went through the mask, so a
# later step on the same path does not run it again. Never present while the mask is off.
MASKED_FIELDS_KEY = "numbers_masked"

WITHHELD_SUMMARY = "[summary withheld: the number mask failed]"

# Metadata fields that point somewhere. Masking one would cut a memory off from where it came
# from, so they stay as they are, at any depth, like the outer id and path columns: one value or
# a list of them. An object under such a field is masked field by field.
# PersonalNumberMask.swift holds the same list; pointer_fields.json holds both to it.
POINTER_FIELDS = frozenset(
    """
    agent_id branch brainbar_queue_id call_id chunk_id claude_conversation_id codex_native_session_id
    commit_hash commit_sha commit_shas config_file content_hash conversation_id cwd entity_id
    fallback_source_path file_path files_changed id id_digest linkedin_url message_id origin_repo_path
    parents project repo repo_dir session_id sha256 skill_path source_chunk_id source_content_sha256
    source_file source_path source_uri stanza_id superseded_by supersedes t3_provider_session_id
    t3_thread_id thread_id url
    """.split()
)
# Read when BRAINLAYER_ENV_FILE is not set.
DEFAULT_ENV_FILE = "~/.config/brainlayer/brainlayer.env"
_SPACE = " \t\r\v\f"

# A cheap superset of what the labelled kinds can match. Escaped JSON and direction
# marks can hide a label from it, and ß folds to ss, so those always get the full pass.
_FOUR_DIGITS = re.compile(r"\d(?:[ -]*\d){3}")
_LABEL_HINT = re.compile(
    r"""ID|\\u|[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069ßẞ]|זהות|חשבון|ת[."״׳'\\ ]{0,64}ז"""
    r"""|(?i:israeli|id[ _-]*n|identity|zehut|passport|account|acct|branch|tz)"""
)


def env_file_path() -> str:
    return os.path.expanduser(os.environ.get("BRAINLAYER_ENV_FILE") or DEFAULT_ENV_FILE)


def _env_file_setting(path: str) -> str | None:
    # Hooks do not run under brainlayer-env-run.sh, so read the file it would read, in the
    # same grammar. Importing config instead would resolve every op reference in the file.
    try:
        lines = Path(path).read_bytes().decode("utf-8", "replace").split("\n")
    except FileNotFoundError:
        return None
    except OSError as error:
        logger.warning("Could not read the env file for %s: %s", SETTING, type(error).__name__)
        return None
    found = None
    for line in lines:
        key, separator, value = line.strip(_SPACE).removeprefix("export ").partition("=")
        value = value.strip(_SPACE)
        if not separator or key.rstrip(_SPACE) != SETTING or "$(" in value or "`" in value:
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


def effective_setting() -> tuple[bool, str]:
    """Whether new text is masked, and whether the env file, the environment or neither says so.

    The env file wins where it names the setting, because brainlayer-env-run.sh exports the
    file over what a job inherited. The file is read once per process.
    """
    value = _cached_env_file_setting(env_file_path())
    if value is not None:
        return _is_labelled(value), "env file"
    value = os.environ.get(SETTING)
    return (False, "default") if value is None else (_is_labelled(value), "environment")


def enabled() -> bool:
    """Whether new text is masked."""
    return effective_setting()[0]


def mask_labelled_numbers(text: str, *, kept_fields: frozenset[str] = frozenset(), tags: bool = False) -> str:
    """Mask labelled ID and bank account numbers, whatever the setting says.

    PersonalNumberFilter says what ``kept_fields`` and ``tags`` do to a JSON document.
    """
    if not _FOUR_DIGITS.search(text) or not _LABEL_HINT.search(text):
        return text
    numbers = PersonalNumberFilter(kinds=LABELLED_KINDS, readable_json=True, kept_fields=kept_fields, tags=tags)
    return _by_line(numbers, text)


def _by_line(numbers: PersonalNumberFilter, text: str) -> str:
    # Line by line, like brainlayer-scrub: JSON lines inside prose stay valid JSON.
    return "".join(numbers.mask(line) for line in re.findall(r"[^\n]*\n|[^\n]+", text))


def personal_number_places(text: str, among: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Where the rule sees a personal number of any kind in or across the places ``among``.

    Changes nothing and does not read the setting. The rule answers with a text, not with places.
    So its marker is written over one number by hand: if that makes no marker more, the rule
    puts one there itself. A row of digits counts as a whole, also if only a part of it is personal.
    """

    def markers(text: str) -> int:
        return _by_line(PersonalNumberFilter(readable_json=True), text).count(_MARKER)

    total = markers(text)
    if not total:
        return []
    found: list[tuple[int, int]] = []
    for shape in (_IBAN, _RUN):  # an IBAN first: it can hold rows of digits
        for start, end in [match.span() for match in shape.finditer(text)]:
            if (
                any(start < b and a < end for a, b in among)
                and not any(start < b and a < end for a, b in found)
                and markers(text[:start] + _MARKER + text[end:]) <= total
            ):
                found.append((start, end))
    return sorted(found)


def mask_for_storage(text: str) -> str:
    """The one mask every writer uses on text bound for the store."""
    return mask_labelled_numbers(text) if enabled() else text


def mask_value_for_storage(value: object) -> object:
    """Mask a stored field that may be JSON, keeping its type and keeping it valid JSON."""
    return _mask_value(value) if enabled() else value


def mask_metadata_for_storage(value: object) -> object:
    """Mask the free text of a metadata document and leave its POINTER_FIELDS alone."""
    return _mask_value(value, kept_fields=POINTER_FIELDS) if enabled() else value


def mask_tags_for_storage(value: object) -> object:
    """Mask a tag list, or its JSON, as one list: a label in one tag covers the tag after it."""
    return _mask_value(value, tags=True) if enabled() else value


def mask_enrichment_for_storage(value: object) -> object:
    """Mask an enrichment document, with its ``tags`` as one tag list."""
    if not (enabled() and isinstance(value, dict) and "tags" in value):
        return mask_value_for_storage(value)
    rest = {key: item for key, item in value.items() if key != "tags"}
    return {**_mask_value(rest), "tags": _mask_value(value["tags"], tags=True)}


def _mask_value(value: object, **options: object) -> object:
    if isinstance(value, str):
        return mask_labelled_numbers(value, **options)
    if isinstance(value, (dict, list, tuple)):
        # Mask the whole document, so a key such as "account_number" labels its value.
        encoded = json.dumps(value, ensure_ascii=False)
        masked = mask_labelled_numbers(encoded, **options)
        return value if masked == encoded else json.loads(masked)
    return value


def mask_chapter(summary: str, trigger: str) -> tuple[str, str]:
    """The two texts of a compaction chapter. If the mask fails, the chapter is kept without them.

    The session's own transcript still holds the summary, so this never waits for a retry.
    """
    try:
        return mask_for_storage(summary), mask_for_storage(trigger)
    except Exception as error:
        logger.warning("The number mask failed (%s); chapter stored without its summary", type(error).__name__)
        return WITHHELD_SUMMARY, trigger if trigger in ("auto", "manual") else "unknown"


def masked_fields(*fields: str) -> dict[str, list[str]]:
    """The marker for a row or event whose ``fields`` were just masked; empty while off."""
    return {MASKED_FIELDS_KEY: list(fields)} if enabled() else {}
