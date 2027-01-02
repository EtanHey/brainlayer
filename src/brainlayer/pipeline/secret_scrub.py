"""Go-forward secret scrubber for persisted BrainLayer chunks.

The scrubber is deliberately two-mode:
- provider-prefixed secret shapes are redacted fail-closed;
- unlabeled high-entropy tokens are reported for review but left unchanged.
"""

from __future__ import annotations

import base64
import bisect
import itertools
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ..number_mask import mask_for_storage, mask_tags_for_storage

MAX_SCAN_BYTES = 128 * 1024
WINDOW_OVERLAP_CHARS = 512
MIN_ENTROPY_TOKEN_LENGTH = 24
ENTROPY_THRESHOLD = 4.0


@dataclass(frozen=True)
class SecretRedaction:
    provider: str
    original: str
    placeholder: str
    start: int
    end: int


@dataclass(frozen=True)
class QuarantinedToken:
    value: str
    start: int
    end: int
    reason: str = "unlabeled_high_entropy"


@dataclass(frozen=True)
class SecretScrubResult:
    text: str
    redactions: list[SecretRedaction] = field(default_factory=list)
    quarantine: list[QuarantinedToken] = field(default_factory=list)


@dataclass(frozen=True)
class _ProviderPattern:
    provider: str
    regex: re.Pattern[str]
    accepts: Callable[[str], bool] | None = None


# A signed web token (JWT) says in its own readable body what it is for. Supabase issues
# one that opens everything (role "service_role") and one that every web page carries
# (role "anon"). The issuer "supabase-demo" signs the two that are printed in its docs.
# The body may be indented JSON, as from Supabase's own key generator: a brace starts "eyJ"
# before a quote, "eyA" before a blank and "ew" before a tab or a line break.
_WEB_TOKEN_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,512}\.(e[wy][A-Za-z0-9_-]{9,2049})\.[A-Za-z0-9_-]{16,}")


def web_token_kind(value: str) -> str | None:
    """What a web token's own body says it is: ``secret``, ``public`` or None.

    None is also the answer for a body that cannot be read or names another role:
    then only a label can tell whether the value is a secret.
    """
    token = _WEB_TOKEN_RE.fullmatch(value)
    if token is None:
        return None
    body = token[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (ValueError, RecursionError):
        return None
    role = claims.get("role") if isinstance(claims, dict) else None
    if role == "anon" or (role == "service_role" and claims.get("iss") == "supabase-demo"):
        return "public"
    return "secret" if role == "service_role" else None


# EXA credentials are UUIDs: require an exa segment and key in the ASCII label.
# Only lowercase a can introduce a camelCase capital; EXAMPLE is not EXA.
# Capture only the value so labels survive, and never classify a bare UUID.
_EXA_LABELED_RE = re.compile(
    r"""(?<![A-Za-z0-9_.-])(?=(?:[A-Za-z0-9_.-]*[_.-])?[Ee][Xx](?:[Aa](?![A-Za-z0-9])|a(?=[A-Z])))(?=[A-Za-z0-9_.-]*[Kk][Ee][Yy])[A-Za-z0-9_.-]*[A-Za-z0-9_]["']?\s*[=:]\s*["']?(?P<value>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})(?![A-Za-z0-9_-])"""
)

_PROVIDER_PATTERNS = (
    _ProviderPattern("context7", re.compile(r"ctx7sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])")),
    _ProviderPattern("exa_labeled", _EXA_LABELED_RE),
    _ProviderPattern("anthropic", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    _ProviderPattern("stripe", re.compile(r"\b(?:[sr]k_(?:live|test)|whsec)_[A-Za-z0-9]{16,}\b")),
    _ProviderPattern("openai", re.compile(r"\bsk-(?:proj-|svcacct-|admin-|org-)?[A-Za-z0-9_-]{20,}\b")),
    _ProviderPattern("aws", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    _ProviderPattern(
        "github",
        re.compile(r"\b(?:gh[opusr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}_[A-Za-z0-9_]{20,})\b"),
    ),
    _ProviderPattern("slack", re.compile(r"\bxox[baprs]-(?:[A-Za-z0-9]+-){1,}[A-Za-z0-9]{16,}\b")),
    _ProviderPattern("google", re.compile(r"\bAIza[A-Za-z0-9_-]{32,}\b")),
    _ProviderPattern("google_oauth_access", re.compile(r"ya29\.[A-Za-z0-9_.-]{20,}(?![A-Za-z0-9_-])")),
    _ProviderPattern("google_oauth_refresh", re.compile(r"1//[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    _ProviderPattern("google_client_secret", re.compile(r"GOCSPX-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    _ProviderPattern("gitlab", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    _ProviderPattern("supabase", re.compile(r"\b(?:sbp_[A-Za-z0-9]{20,}|sb_secret_[A-Za-z0-9_-]{20,})\b")),
    _ProviderPattern("sendgrid", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{32,}\b")),
    _ProviderPattern("groq", re.compile(r"\bgsk_[A-Za-z0-9]{40,}\b")),
    # tskey-<kind>-<key id>-<secret>, kind in auth/api/client/webhook/scim.
    _ProviderPattern("tailscale", re.compile(r"\btskey-[a-z]+-[A-Za-z0-9]{6,}-[A-Za-z0-9]{16,}\b")),
    _ProviderPattern("vercel", re.compile(r"\bvc[kpi]_[A-Za-z0-9]{20,}\b")),
    _ProviderPattern("notion", re.compile(r"\b(?:ntn_|secret_)[A-Za-z0-9]{32,}\b")),
    # <bot number>:<35 characters starting AA>. Request URLs put "bot" right before
    # the number, and JSON text can put an escaped line break there. Without another
    # capital or digit after the AA, the 35 characters are a slug, not a token.
    _ProviderPattern(
        "telegram_bot",
        re.compile(
            r"(?:(?<![A-Za-z0-9])|(?<=bot)|(?<=\\[nrt]))[0-9]{8,10}:"
            r"AA(?=[a-z_-]{0,32}[A-Z0-9])[A-Za-z0-9_-]{33}(?![A-Za-z0-9_-])"
        ),
    ),
    _ProviderPattern("service_role", _WEB_TOKEN_RE, lambda value: web_token_kind(value) == "secret"),
    # Alphanumeric bodies exclude word separators in setting names and slugs.
    _ProviderPattern("elevenlabs", re.compile(r"\bsk_[0-9a-fA-F]{48}\b")),
    _ProviderPattern("firecrawl", re.compile(r"\bfc-[0-9a-fA-F]{32}\b")),
    _ProviderPattern("huggingface", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    _ProviderPattern("npm", re.compile(r"\bnpm_[A-Za-z0-9]{32,}\b")),
    _ProviderPattern("linear", re.compile(r"\blin_api_[A-Za-z0-9]{36,}\b")),
    _ProviderPattern("perplexity", re.compile(r"\bpplx-[A-Za-z0-9]{44,}\b")),
    _ProviderPattern("xai", re.compile(r"\bxai-[A-Za-z0-9]{72,}\b")),
    _ProviderPattern("replicate", re.compile(r"\br8_[A-Za-z0-9]{33,}\b")),
)
# One of these stands in every match of a family, so a plain search rules most texts out.
# exa_labeled is missing on purpose: without its label its shape is an ordinary UUID.
_STARTS = {
    "context7": ("ctx7sk-",),
    "anthropic": ("sk-ant-",),
    "stripe": ("k_live_", "k_test_", "whsec_"),
    "openai": ("sk-",),
    "aws": ("AKIA", "ASIA"),
    "github": ("gho_", "ghp_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    "slack": ("xox",),
    "google": ("AIza",),
    "google_oauth_access": ("ya29.",),
    "google_oauth_refresh": ("1//",),
    "google_client_secret": ("GOCSPX-",),
    "gitlab": ("glpat-",),
    "supabase": ("sbp_", "sb_secret_"),
    "sendgrid": ("SG.",),
    "groq": ("gsk_",),
    "tailscale": ("tskey-",),
    "vercel": ("vck_", "vcp_", "vci_"),
    "notion": ("ntn_", "secret_"),
    "telegram_bot": (":AA",),
    "service_role": ("eyJ",),
    "elevenlabs": ("sk_",),
    "firecrawl": ("fc-",),
    "huggingface": ("hf_",),
    "npm": ("npm_",),
    "linear": ("lin_api_",),
    "perplexity": ("pplx-",),
    "xai": ("xai-",),
    "replicate": ("r8_",),
}
# A window edge can invent a word boundary or truncate a token. Use real
# boundaries for new families and union with any wider assignment already masked.
_WHOLE_TEXT = frozenset(
    {
        "telegram_bot",
        "service_role",
        "elevenlabs",
        "firecrawl",
        "huggingface",
        "npm",
        "linear",
        "perplexity",
        "xai",
        "replicate",
    }
)
_WHOLE_TEXT_PATTERNS = tuple(p for p in _PROVIDER_PATTERNS if p.provider in _WHOLE_TEXT)
_WINDOWED_PATTERNS = tuple(p for p in _PROVIDER_PATTERNS if p.provider not in _WHOLE_TEXT)

_LABEL_KEYWORD = r"(?:key|token|secret|password|api|auth|access)"
# The label is one whole run of label characters. The lookbehind stops a match
# from starting mid-run, and the lookahead requires a keyword inside that same
# run, so no quantifier can backtrack across another's territory and the scan
# stays linear. The previous form nested two unbounded [A-Za-z0-9_.-]* around
# the keyword and went roughly cubic on long hyphen-joined text: 4 KB of
# "key-" took ~20 s, and a 128 KB scan window could stall ingest for hours.
# The label still ends on a word character, as the old \b required. The
# optional quotes may be escaped when the assignment is inside a JSON string.
_SECRET_LABEL_PATTERN = (
    r"(?<![A-Za-z0-9_.-])"
    rf"(?=[A-Za-z0-9_.-]*?{_LABEL_KEYWORD})"
    # Keep the word before a space-separated "key" for the hex decision below.
    r"(?P<label>(?:api|secret) +key|[A-Za-z0-9_.-]*[A-Za-z0-9_])"
    r"""(?P<label_quote>(?:\\*["'])?)\s*[=:]\s*"""
    r"""(?P<quote>(?:\\*["'])?)"""
    rf"(?P<value>[A-Za-z0-9_./+=:-]{{{MIN_ENTROPY_TOKEN_LENGTH},}})"
)
_SECRET_LABEL_RE = re.compile(_SECRET_LABEL_PATTERN + r"(?P=quote)", re.IGNORECASE)
# A provider can cut a quoted assignment in two. Only a gap ending at a
# provider may terminate a value without its closing quote.
_BEFORE_PROVIDER_RE = re.compile(_SECRET_LABEL_PATTERN + r"(?:(?P=quote)|\Z)", re.IGNORECASE)
_STABLE_NAME_RE = re.compile(r"[a-z]{2,11}([-_])[a-z]{2,11}(?:\1[a-z]{2,11})+(?:-[0-9]{4}-[0-9]{2}-[0-9]{2})?")
# One word of a readable name: lowercase with an optional short number, a short
# number, or camelCase of two to five humps, one of them at least four letters.
_NAME_WORD_RE = re.compile(
    r"[a-z]{2,7}[0-9]{0,4}|[a-z]{8,16}[0-9]{0,3}|[a-z]?[0-9]{1,4}"
    r"|(?=[A-Za-z]*(?:[a-z]{4}|[A-Z][a-z]{3}))[A-Z]?[a-z]{2,10}(?:[A-Z][a-z]{2,10}){1,4}"
)
_NAME_DATE_RE = re.compile(r"-[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_LETTER_RUN_RE = re.compile(r"[A-Z]?[a-z]+")
_LABEL_WORD_RE = re.compile(rf"{_LABEL_KEYWORD}+s?")
# Letters that don't read as a word: from four letters, no vowel; from six, five
# consonants in a row, or a consonant after j, v or q (except "sql"); from twelve,
# four consonants in a row.
_CONSONANT = "[b-df-hj-np-tv-xz]"
_NOT_A_WORD_RE = re.compile(
    rf"{_CONSONANT}{{4,}}\Z|(?=.{{6}}).*(?:{_CONSONANT}{{5}}|[jv]{_CONSONANT}|q[b-df-hjkmnp-tv-xz])|(?=.{{12}}).*{_CONSONANT}{{4}}"
)
# Code that names a setting instead of holding its value.
_ENV_REFERENCE_RE = re.compile(r"(?:process|import\.meta)\.env\.[A-Z][A-Z0-9]{0,15}(?:_[A-Z0-9]{1,16})*")
_NAMESPACED_ID_RE = re.compile(r"[a-z]{1,16}:(?=[A-Za-z0-9]{1,16}:)[A-Za-z]{2,}(?:[0-9][A-Za-z]+)?:[0-9]{1,16}")
_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_./+=:-]{24,}\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
# A hex value can never exceed four bits per lowercase digit. Trust only a
# complete final label word, including a camelCase boundary.
_HEX_SECRET_LABEL_RE = re.compile(
    r"(?:^|[_.-]|(?<=[a-z0-9])(?=[A-Z]))"
    r"(?i:password|(?:client)?secret|(?:api|secret)(?:[_.-]| +)?key)\Z"
)
_HEX_STAND_IN_RE = re.compile(r"([0-9a-f])\1+|(?:0123456789abcdef)+")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")


def scrub_secrets(text: str, *, providers: frozenset[str] | None = None) -> SecretScrubResult:
    """Redact secrets; an explicit provider set selects only those provider spans."""
    if providers is not None and not providers <= {p.provider for p in _PROVIDER_PATTERNS}:
        raise ValueError("unknown secret provider selector")
    if not text:
        return SecretScrubResult(text=text)

    # One-off provider selection must see real token boundaries, not window ends.
    windows = [(0, len(text))] if providers is not None else list(_scan_windows(text))
    spans: list[SecretRedaction] = []
    for start, end in windows:
        spans.extend(_provider_redactions(text[start:end], offset=start, patterns=_WINDOWED_PATTERNS))
    whole_tokens = _provider_redactions(text, patterns=_possible_providers(text, _WHOLE_TEXT_PATTERNS))
    if providers is not None:
        spans = [span for span in [*spans, *whole_tokens] if span.provider in providers]
        spans = _without_overlaps(sorted(spans, key=lambda item: (item.start, -item.end)))
    else:
        found, spans = spans, _with_assignments(text, spans)
        if whole_tokens:
            # Such a token inside a longer labelled value must not split it, so a
            # token only adds to what is masked without its rule.
            spans = _union(text, spans, _with_assignments(text, [*found, *whole_tokens]))

    scrubbed = _apply_redactions(text, spans) if spans else text
    if providers is not None:
        return SecretScrubResult(text=scrubbed, redactions=spans)
    quarantine: list[QuarantinedToken] = []
    redaction_index = _SpanIndex(spans)
    for start, end in windows:
        quarantine.extend(_quarantine_unlabeled_entropy(text[start:end], redaction_index, offset=start))
    quarantine = _without_duplicate_quarantine(sorted(quarantine, key=lambda item: (item.start, item.end)))
    return SecretScrubResult(text=scrubbed, redactions=spans, quarantine=quarantine)


def _with_assignments(text: str, provider_spans: list[SecretRedaction]) -> list[SecretRedaction]:
    """Provider spans plus the labelled values around them, without overlaps."""
    # Scan assignments on the original text: a closing quote or the end of a
    # value can be arbitrarily far beyond the window containing its label.
    providers_by_start = sorted(provider_spans, key=lambda span: span.start)
    provider_index = _SpanIndex(providers_by_start)
    spans = [*provider_spans, *_assignment_redactions(text, provider_index)]
    # A greedy assignment can consume another label after a provider. Replay
    # only disjoint gaps, never the entire suffix per provider. Keep the first
    # pass for labels that themselves contain a provider and for quoted values.
    if providers_by_start:
        cursor = 0
        for provider in providers_by_start:
            if provider.start - cursor >= MIN_ENTROPY_TOKEN_LENGTH:
                spans.extend(
                    _assignment_redactions(
                        text[cursor : provider.start], provider_index, offset=cursor, pattern=_BEFORE_PROVIDER_RE
                    )
                )
            cursor = max(cursor, provider.end)
        if len(text) - cursor >= MIN_ENTROPY_TOKEN_LENGTH:
            spans.extend(_assignment_redactions(text[cursor:], provider_index, offset=cursor))
    # A window may end mid-token. Prefer the complete match from the next window.
    return _without_overlaps(sorted(spans, key=lambda item: (item.start, -item.end)))


def _union(text: str, first: list[SecretRedaction], second: list[SecretRedaction]) -> list[SecretRedaction]:
    """Mask every character either list masks. The wider span gives its name.

    On an identical span the whole-text family does; where two only partly overlap,
    the other rule does.
    """
    merged: list[SecretRedaction] = []
    for span in sorted([*first, *second], key=lambda item: (item.start, -item.end, item.provider not in _WHOLE_TEXT)):
        if not merged or span.start >= merged[-1].end:
            merged.append(span)
        elif span.end > merged[-1].end:
            start = merged[-1].start
            named = span if merged[-1].provider in _WHOLE_TEXT else merged[-1]
            merged[-1] = replace(named, original=text[start : span.end], start=start, end=span.end)
    return merged


def _scan_windows(text: str) -> list[tuple[int, int]]:
    if len(text) <= MAX_SCAN_BYTES:
        return [(0, len(text))]
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + MAX_SCAN_BYTES)
        windows.append((start, end))
        if end == len(text):
            break
        start = max(end - WINDOW_OVERLAP_CHARS, start + 1)
    return windows


def _provider_redactions(
    text: str,
    *,
    offset: int = 0,
    embedded: bool = False,
    patterns: tuple[_ProviderPattern, ...] = _PROVIDER_PATTERNS,
) -> list[SecretRedaction]:
    redactions: list[SecretRedaction] = []
    for provider_pattern in patterns:
        placeholder = f"[REDACTED:{provider_pattern.provider}]"
        # Metadata can join a token to word characters (for example underscores).
        # Reuse provider shapes but conservatively ignore word boundaries there.
        pattern = provider_pattern.regex
        if embedded:
            pattern = re.compile(pattern.pattern.replace(r"\b", ""), pattern.flags)
        for match in pattern.finditer(text):
            group = "value" if provider_pattern.provider == "exa_labeled" else 0
            if provider_pattern.accepts and not provider_pattern.accepts(match.group(group)):
                continue
            redactions.append(
                SecretRedaction(
                    provider=provider_pattern.provider,
                    original=match.group(group),
                    placeholder=placeholder,
                    start=offset + match.start(group),
                    end=offset + match.end(group),
                )
            )
    return redactions


def _possible_providers(text: str, patterns: tuple[_ProviderPattern, ...]) -> tuple[_ProviderPattern, ...]:
    """Cheap literal check for families that can be identified without a label."""
    return tuple(p for p in patterns if any(start in text for start in _STARTS.get(p.provider, ())))


def provider_tokens(text: str) -> list[SecretRedaction]:
    """Values that a known provider's shape gives away with no label, without overlaps."""
    patterns = _possible_providers(text, _PROVIDER_PATTERNS)
    if not patterns:
        return []
    return _without_overlaps(sorted(_provider_redactions(text, patterns=patterns), key=lambda r: (r.start, -r.end)))


def _assignment_redactions(
    text: str, existing_index: _SpanIndex, *, offset: int = 0, pattern: re.Pattern[str] = _SECRET_LABEL_RE
) -> list[SecretRedaction]:
    redactions: list[SecretRedaction] = []
    pos = 0
    while (match := pattern.search(text, pos)) is not None:
        raw_value = match.group("value")
        value = raw_value.rstrip(".,;)")
        value_start = offset + match.start("value")
        value_end = value_start + len(value)
        if match.group("label_quote"):
            # The old rule never matched a quoted label ('"cache_key": "…"'), so
            # it scanned that value and could start its own match inside it
            # (':token=<secret>'). Whether this match is kept or rejected, resume
            # at its value so that match is still found. A value never contains a
            # quote, so each quoted value is rescanned at most once: still linear.
            # Overlapping redactions are resolved later by _without_overlaps.
            pos = match.start("value")
        else:
            pos = match.end()
        # Only these metadata fields carry slugs or namespaced IDs. Punctuation
        # alone cannot distinguish an identifier from a credential.
        if match["label"] == "stable_key" and _is_readable_name(value):
            continue
        if match["label"].rsplit(" ", 1)[-1] == "key" and _NAMESPACED_ID_RE.fullmatch(value):
            continue
        if _ENV_REFERENCE_RE.fullmatch(value):
            continue
        if _is_rejected_assignment(match["label"], value, value_start, value_end, existing_index):
            if not match.group("label_quote") and _looks_like_path_or_url(value):
                # Same for a rejected path ("api_key=/tmp/x:token=<secret>"):
                # resume after its last separator. A later match there has no
                # separator, so it can't be path-rejected again.
                pos = match.start("value") + max(raw_value.rfind("/"), raw_value.rfind("\\")) + 1
            continue
        redactions.append(
            SecretRedaction(
                provider="assignment",
                original=value,
                placeholder="[REDACTED:assignment]",
                start=value_start,
                end=value_end,
            )
        )
    return redactions


def _is_readable_name(value: str) -> bool:
    """Is this words a person can read, such as ``review:quiet-winter-garden:checklist-v2``?

    Lowercase words of 2 to 11 letters joined by one "-" or "_" always are.
    Otherwise parts are joined by ":", and each part uses one of "-", "_" or ".".
    At least three words carry no digit, at most two carry one, at most two are
    camelCase, and at most one lowercase word is longer than 11 letters. No word or
    camelCase hump may be a secret's label or letters that don't read as a word.
    Short random chunks that happen to hold a vowel do pass.
    """
    if len(value) > 80:
        return False
    if _STABLE_NAME_RE.fullmatch(value):
        return True
    words: list[str] = []
    for part in _NAME_DATE_RE.sub("", value).split(":"):
        separators = [separator for separator in "-_." if separator in part]
        if len(separators) > 1:
            return False
        words.extend(part.split(separators[0]) if separators else [part])
    if not all(_NAME_WORD_RE.fullmatch(word) for word in words):
        return False
    runs = [run.lower() for word in words for run in _LETTER_RUN_RE.findall(word)]
    if any(_LABEL_WORD_RE.fullmatch(run) or _NOT_A_WORD_RE.match(run) for run in runs):
        return False
    numbered = sum(word[-1].isdigit() for word in words)
    camel = sum(word != word.lower() for word in words)
    long_words = sum(len(run) > 11 for run in runs)
    return len(words) - numbered >= 3 and numbered <= 2 and camel <= 2 and long_words <= 1


def _is_rejected_assignment(label: str, value: str, start: int, end: int, existing: _SpanIndex) -> bool:
    if existing.overlaps(start, end):
        return True
    if _HEX_RE.fullmatch(value):
        return not (
            32 <= len(value) <= 128
            and _HEX_SECRET_LABEL_RE.search(label)
            and not _HEX_STAND_IN_RE.fullmatch(value.lower())
        )
    return bool(_UUID_RE.fullmatch(value) or _looks_like_path_or_url(value) or not _is_high_entropy(value))


def _quarantine_unlabeled_entropy(text: str, redaction_index: _SpanIndex, *, offset: int = 0) -> list[QuarantinedToken]:
    quarantined: list[QuarantinedToken] = []
    for match in _TOKEN_RE.finditer(text):
        raw_value = match.group(0)
        value = raw_value.strip(".,;)")
        leading_trim = len(raw_value) - len(raw_value.lstrip(".,;)"))
        start = offset + match.start() + leading_trim
        end = start + len(value)
        if redaction_index.overlaps(start, end):
            continue
        if _is_join_key_like(value):
            continue
        if _looks_like_path_or_url(value):
            continue
        if _is_high_entropy(value):
            quarantined.append(QuarantinedToken(value=value, start=start, end=end))
    return quarantined


# Both de-overlap passes take spans sorted by start and keep the first of
# any overlapping group. Every kept span starts at or before the current one, so
# the current span overlaps some kept span exactly when it starts before the
# furthest kept end. That holds because no span is empty: every pattern has a
# minimum length, and a value stripped to nothing fails the entropy check before
# it becomes a span. This replaces an all-pairs check that was O(k^2) in the
# number of findings (1 MB of `"api_key":"<V>",` lines took ~16 s).
def _without_overlaps(redactions: list[SecretRedaction]) -> list[SecretRedaction]:
    kept: list[SecretRedaction] = []
    furthest_end = -1
    for redaction in redactions:
        if redaction.start >= furthest_end:
            kept.append(redaction)
            furthest_end = max(furthest_end, redaction.end)
    return kept


def _without_duplicate_quarantine(quarantine: list[QuarantinedToken]) -> list[QuarantinedToken]:
    kept: list[QuarantinedToken] = []
    furthest_end = -1
    for token in quarantine:
        if token.start >= furthest_end:
            kept.append(token)
            furthest_end = max(furthest_end, token.end)
    return kept


class _SpanIndex:
    """Answers "does [start, end) overlap any of these spans?" in O(log n).

    Same predicate as the old linear scan, ``start < span.end and end > span.start``:
    spans are sorted by start, the spans that start before ``end`` form a prefix
    found by bisection, and one of them overlaps exactly when the largest end in
    that prefix is past ``start``.
    """

    def __init__(self, spans: list[SecretRedaction]) -> None:
        ordered = sorted(spans, key=lambda span: span.start)
        self._starts = [span.start for span in ordered]
        self._prefix_max_end = list(itertools.accumulate((span.end for span in ordered), max))

    def overlaps(self, start: int, end: int) -> bool:
        prefix = bisect.bisect_left(self._starts, end)
        return prefix > 0 and self._prefix_max_end[prefix - 1] > start


def _apply_redactions(text: str, redactions: list[SecretRedaction]) -> str:
    parts: list[str] = []
    cursor = 0
    for redaction in redactions:
        parts.append(text[cursor : redaction.start])
        parts.append(redaction.placeholder)
        cursor = redaction.end
    parts.append(text[cursor:])
    return "".join(parts)


def _is_join_key_like(value: str) -> bool:
    return bool(_UUID_RE.fullmatch(value) or _HEX_RE.fullmatch(value))


def _looks_like_path_or_url(value: str) -> bool:
    return "/" in value or "\\" in value or "://" in value


def _is_high_entropy(value: str) -> bool:
    if len(value) < MIN_ENTROPY_TOKEN_LENGTH:
        return False
    return _shannon_entropy(value) >= ENTROPY_THRESHOLD


def _shannon_entropy(value: str) -> float:
    counts = {character: value.count(character) for character in set(value)}
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def scrub_for_storage(text: str, metadata: dict | None = None, *, numbers: bool = True) -> tuple[str, dict]:
    """Scrub ``text`` before it is persisted and record what was found.

    Returns the scrubbed text and a copy of ``metadata`` carrying the same keys
    the watcher writes: ``secret_scrub_redactions`` (sorted provider names,
    merged with any already present) and ``secret_scrub_quarantine_count``.
    Every ingest path that stores raw text goes through this, so the stored
    row, its FTS copy and its content hash are all computed from scrubbed text.
    Labelled personal numbers are masked here too when that setting is on;
    ``numbers=False`` is for identifiers and for text a caller masks itself.
    """
    result = scrub_secrets(text)
    found: dict = {}
    if result.redactions:
        found["secret_scrub_redactions"] = sorted({redaction.provider for redaction in result.redactions})
    if result.quarantine:
        found["secret_scrub_quarantine_count"] = len(result.quarantine)
    return mask_for_storage(result.text) if numbers else result.text, merge_scrub_metadata(metadata, found)


def merge_scrub_metadata(metadata: dict | None, found: dict) -> dict:
    """Copy ``metadata`` and fold in scrub findings, unioning provider names."""
    merged = dict(metadata or {})
    providers = found.get("secret_scrub_redactions")
    if providers:
        merged["secret_scrub_redactions"] = sorted(set(merged.get("secret_scrub_redactions") or []) | set(providers))
    if "secret_scrub_quarantine_count" in found:
        merged["secret_scrub_quarantine_count"] = found["secret_scrub_quarantine_count"]
    return merged


def scrub_tags(tags: object, *, numbers: bool = True) -> tuple[object, dict]:
    """Scrub each string tag and report what was found, like ``scrub_for_storage``.

    Returns the tags (any non-list shape passes through unchanged) and the
    findings to fold into the chunk metadata with ``merge_scrub_metadata``.
    BrainBar's store path records tag findings the same way. ``numbers=False`` is for tags whose
    labelled personal numbers are already masked.
    """
    if not isinstance(tags, (list, tuple)):
        return tags, {}
    providers: set[str] = set()
    scrubbed: list = []
    for tag in tags:
        if isinstance(tag, str):
            result = scrub_secrets(tag)
            providers.update(redaction.provider for redaction in result.redactions)
            scrubbed.append(result.text)
        else:
            scrubbed.append(tag)
    if numbers:
        # The whole list at once: the label can be in one tag and its number in the next.
        scrubbed = mask_tags_for_storage(scrubbed)
    return scrubbed, ({"secret_scrub_redactions": sorted(providers)} if providers else {})


def scrub_nested(value: object) -> tuple[object, dict]:
    """Scrub every string inside a JSON-like value (dict values, list items).

    Dict keys are left alone: they are field names, not content. Returns the
    scrubbed value and findings for ``merge_scrub_metadata``, like
    ``scrub_for_storage``. Used for stored free text that is not the chunk body:
    a digest title, and metadata carried in on a queued store event.
    """
    providers: set[str] = set()
    quarantine = 0

    def walk(item: object) -> object:
        nonlocal quarantine
        if isinstance(item, str):
            result = scrub_secrets(item)
            providers.update(redaction.provider for redaction in result.redactions)
            quarantine += len(result.quarantine)
            return result.text
        if isinstance(item, dict):
            return {key: walk(inner) for key, inner in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(inner) for inner in item]
        return item

    scrubbed = walk(value)
    found: dict = {}
    if providers:
        found["secret_scrub_redactions"] = sorted(providers)
    if quarantine:
        found["secret_scrub_quarantine_count"] = quarantine
    return scrubbed, found


MAX_KNOWN_VALUE_LENGTH = 1024
MAX_KNOWN_LENGTHS_PER_ANCHOR = 32


class KnownValueIndex:
    """Prepared anchor lookup; contains digests and metadata, never credential values."""

    def __init__(self, entries: list[dict]) -> None:
        self.by_anchor: dict[str, dict[int, set[str]]] = {}
        for entry in entries:
            length = entry["length"]
            if not 16 <= length <= MAX_KNOWN_VALUE_LENGTH:
                raise ValueError("indexed value length exceeds limit")
            bucket = self.by_anchor.setdefault(entry["anchor"], {})
            if length not in bucket and len(bucket) >= MAX_KNOWN_LENGTHS_PER_ANCHOR:
                raise ValueError("indexed anchor length count exceeds limit")
            bucket.setdefault(length, set()).add(entry["sha256"])
        self.pattern = re.compile("|".join(re.escape(anchor) for anchor in self.by_anchor)) if entries else None


def _known_value_spans(text: str, index: KnownValueIndex | list[dict]) -> tuple[list[tuple[int, int]], int]:
    """Redact exact SHA256 matches, hashing only candidates at indexed anchors.

    Overlapping exact matches are replaced as a union so that neither leaks a suffix.
    The hit count counts matched spans before overlapping spans are merged.
    """
    import hashlib

    prepared = index if isinstance(index, KnownValueIndex) else KnownValueIndex(index)
    if prepared.pattern is None:
        return [], 0
    merged: list[tuple[int, int]] = []
    hits = 0
    pos = 0
    while (match := prepared.pattern.search(text, pos)) is not None:
        start = match.start()
        for length, digests in prepared.by_anchor[match.group()].items():
            if start + length <= len(text):
                candidate = text[start : start + length].encode("utf-8", "surrogateescape")
                if hashlib.sha256(candidate).hexdigest() in digests:
                    hits += 1
                    end = start + length
                    if merged and start < merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                    else:
                        merged.append((start, end))
        pos = start + 1  # anchors can overlap
    return merged, hits


def redact_known_values(text: str, index: KnownValueIndex | list[dict]) -> tuple[str, int]:
    """Redact the union of exact known-value matches on original text."""
    spans, hits = _known_value_spans(text, index)
    return _apply_redactions(text, [SecretRedaction("known", "", "[REDACTED:known]", a, b) for a, b in spans]), hits


def redact_with_known_values(text: str, index: KnownValueIndex) -> str:
    """Union raw-text pattern and known spans before replacing either kind."""
    known, _ = _known_value_spans(text, index)
    spans = [(r.start, r.end, r.placeholder) for r in scrub_secrets(text).redactions]
    spans.extend((a, b, "[REDACTED:known]") for a, b in known)
    merged = []
    for start, end, placeholder in sorted(spans):
        if merged and start < merged[-1][1]:
            a, b, previous = merged[-1]
            marker = "[REDACTED:known]" if "[REDACTED:known]" in (previous, placeholder) else previous
            merged[-1] = (a, max(b, end), marker)
        else:
            merged.append((start, end, placeholder))
    return _apply_redactions(text, [SecretRedaction("", "", marker, a, b) for a, b, marker in merged])
