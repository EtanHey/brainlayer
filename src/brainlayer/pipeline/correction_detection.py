"""Rule-based detection for user corrections in prompts and realtime chunks."""

from __future__ import annotations

import os
import re

_RELAY_HEADER = re.compile(
    r"^\s*\[(?=[^\]\n]{0,80}\b(?:agent|brainlayer|claude|codex|cursor|golem|lead|orc|worker)\b)"
    r"[^\]\n]{0,80}?(?:→|->)[^\]\n]{0,80}?\]",
    re.IGNORECASE,
)
_FLEET_TICK = re.compile(r"^\s*FLEET\s+TICK\b", re.IGNORECASE)
_STANDING_RULE_MARKER = re.compile(r"\bstanding\b", re.IGNORECASE)
_STANDING_RULE_LIVE_CORRECTION = re.compile(
    r"\bstanding\b.*\b(?:wrong|incorrect)\b|\b(?:wrong|incorrect)\b.*\bstanding\b",
    re.IGNORECASE | re.DOTALL,
)

# T3 emits these headers in the user role. Match the full opening so a
# correction discussing or quoting a notification still reaches the detector.
_T3_ID = r'"[^"\s]+"'
_PR_REF = r"#[0-9]+ \(https?://[^\s)]+\)"
_AGENT_HEADER = (
    rf"\[T3 Code: the agent in T3 thread {_T3_ID}(?: on linked environment {_T3_ID})? sent this message, not the user\.\]"
    r"|\[T3 Code: this message came through T3 Code's tools, not from the user typing in this chat\.\]"
)
_MACHINE_HEADER = re.compile(
    rf"(?:{_AGENT_HEADER})\r?$"
    rf"|\[T3 Code: scheduled task {_T3_ID} sent this prompt, not the user typing in this chat\.\]\r?$"
    r'|Delegated task (?:"[^\r\n]+" )?\[(?:completed|failed|cancelled|interrupted)\]'
    r"(?: in child thread [\w:.-]+(?= \(…[\w:.-]{1,4}\)[.:]|\r?$)| \(…[\w:.-]{1,4}\)[.:])"
    r"|Delegated task [\w:.-]+ reached a terminal state(?=\. Use task_status with taskId |\r?$)"
    rf"|Update on pull request {_PR_REF}, which T3 Code is watching for you:"
    rf"|Pull request {_PR_REF} was (?:merged into [^\r\n]+|closed without merging), so T3 Code stopped watching it\."
    rf"|T3 Code stopped watching pull request {_PR_REF} because "
    r"(?:it failed to read it from the host [0-9]+ times in a row\.|the T3 Code server cannot use the host:)",
    re.MULTILINE,
)
_SYSTEM_NOTICE = "[SYSTEM NOTIFICATION - NOT USER INPUT]"
_WRAPPED_NOTICE = re.compile(r"<system-reminder>\s*" + re.escape(_SYSTEM_NOTICE))
_REMINDER_END = "</system-reminder>"
_BARE_NOTICE = re.compile(re.escape(_SYSTEM_NOTICE) + r"\r?$", re.MULTILINE)

_HARNESS_MARKERS = (
    "<system-reminder>",
    "userpromptsubmit hook additional context",
    "important: after completing your current task",
    "# autonomous loop",
    "autonomous loop tick",
    "<<autonomous-loop",
    "[frustration signal detected",
    "[brainlayer auto]",
    "[brainlayer deep]",
    "this is ambient context",
    "the user sent a new message while you were working",
    "silent orchestrator-monitor",
    "stay silent unless a real event",
    "# autonomous loop tick",
    "run the autonomous check",
    "<task-notification",
    "</task-notification>",
    '"commandmode":"task-notification"',
    '"commandmode": "task-notification"',
    "queued_command",
    '"type":"queue-operation"',
    '"type": "queue-operation"',
    '"operation":"enqueue"',
    '"operation": "enqueue"',
)
_ENTITY_CONTEXT_MARKERS = ("[entity:",)
_TASK_NOTIFICATION_JSON_WRAPPER = re.compile(
    r"^\s*\{.*\"commandmode\"\s*:\s*\"task-notification\"",
    re.IGNORECASE | re.DOTALL,
)

_DISPATCH_MARKERS = (
    "dispatch brief",
    "worker brief",
    "dispatched by:",
    "quoted in dispatch",
    "brief quoting",
    "you are the new brainlayer",
    "outgoing lead",
    "grill answer",
)
_QUOTED_DISPATCH_MARKERS = (
    "quoted in dispatch",
    "brief quoting",
)

_STANDING_RULE_TERMS = (
    "no --print",
    "no -p",
    "--print/-p",
    "no source ~/.zshrc",
    "do not use source ~/.zshrc",
)

_LIVE_CORRECTION_CUES = re.compile(
    r"^[^\S\n]*(no\b|stop\b|wait\b|why\b|what\b|are you\b)|"
    r"\b(i told you|as i said|we spoke about|this is live)\b",
    re.IGNORECASE | re.MULTILINE,
)
_STRONG_LIVE_CORRECTION_CUES = re.compile(
    r"\b(i told you|as i said|we spoke about|this is live)\b",
    re.IGNORECASE,
)
_DIRECT_LIVE_CORRECTION_LINE = re.compile(
    r"^\s*(?:no\b\s*(?:[,.:;]|\s-\s)|nope\b\s*(?:[,.:;]|\s-\s)|"
    r"that'?s?\s+wrong\b|stop\b\s*[.!?:;-]|לא\s+נכון\b)",
    re.IGNORECASE,
)

CORRECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:no|nope|wrong|incorrect)\b|\bthat'?s?\s+(?:not|wrong|incorrect)\b",
            re.IGNORECASE,
        ),
        "factual",
    ),
    (
        re.compile(
            r"\b(?:don'?t|do\s+not|stop|never)\b|"
            r"\bplease\s+don'?t\b|"
            r"\bi\s+(?:don'?t\s+)?(?:want|like|prefer)\b",
            re.IGNORECASE,
        ),
        "preference",
    ),
    (
        re.compile(
            r"\b(?:actually|i\s+meant|i\s+said)\b|\bnot\s+[\w]+,\s+(?:it'?s|but)\b",
            re.IGNORECASE,
        ),
        "factual",
    ),
    (
        re.compile(
            r"\btoo\s+(?:long|short|verbose|brief)\b|\b(?:format(?:ting)?|styl(?:e|ing)|tone)\b",
            re.IGNORECASE,
        ),
        "style",
    ),
    (
        re.compile(r"(?:לא\s+נכון|טעות|לא\s+ככה|תתקן|שגוי)"),
        "factual",
    ),
]


def looks_like_live_correction(prompt: str) -> bool:
    """Return True when a prompt has explicit live user-correction cues."""
    return bool(_LIVE_CORRECTION_CUES.search(prompt))


def has_correction_signal(prompt: str) -> bool:
    """Return True when the prompt matches any correction category pattern."""
    return any(pattern.search(prompt) for pattern, _category in CORRECTION_PATTERNS)


def has_strong_live_correction_cue(prompt: str) -> bool:
    """Return True for live cues strong enough to override relay/dispatch markers."""
    return bool(_STRONG_LIVE_CORRECTION_CUES.search(prompt))


def has_direct_live_correction_line(prompt: str) -> bool:
    """Return True when any line starts like a direct user correction."""
    return any(_DIRECT_LIVE_CORRECTION_LINE.search(line) for line in prompt.splitlines())


def has_standing_rule_live_correction(prompt: str) -> bool:
    """Return True when standing-rule text is itself being corrected."""
    return bool(_STANDING_RULE_LIVE_CORRECTION.search(prompt))


def is_wrapped_task_notification(prompt: str) -> bool:
    """Return True for task-notification envelopes, not mentions of the token."""
    lowered = prompt.lstrip().lower()
    return (lowered.startswith("<task-notification") and "</task-notification>" in lowered) or bool(
        _TASK_NOTIFICATION_JSON_WRAPPER.search(prompt)
    )


def _blank_reminders(prompt: str) -> str:
    """Keep source offsets and hide sender markers inside closed reminders."""
    parts = []
    start = 0
    while (opening := prompt.find("<system-reminder>", start)) >= 0:
        end = prompt.find(_REMINDER_END, opening)
        if end < 0:
            # An unclosed system notice is a sender boundary. Leave it visible
            # to the sender pass so a later marked user reply still works.
            break
        parts.append(prompt[start:opening])
        start = end + len(_REMINDER_END)
        parts.append(" " * (start - opening))
    if not parts:
        return prompt
    parts.append(prompt[start:])
    return "".join(parts)


def owner_projection(prompt: str) -> str:
    """Blank machine ranges while preserving source offsets for chunk slicing."""
    if os.environ.get("BRAINLAYER_CORRECTION_STAGE_A_DISABLED") == "1":
        return prompt
    prompt = _blank_reminders(prompt)
    notice = _WRAPPED_NOTICE.search(prompt)
    parts = []
    offset = 0
    in_machine = False
    paragraph_start = True
    for line in prompt.split("\n"):
        stripped = line.strip()
        if in_machine and line.rstrip("\r") == "User message:":
            in_machine = False
            parts.append(" " * len(line))
        else:
            if paragraph_start and (_MACHINE_HEADER.match(stripped) or _BARE_NOTICE.match(stripped)):
                in_machine = True
            if in_machine:
                parts.append(" " * len(line))
            elif notice and offset <= notice.start() < offset + len(line):
                parts.append(line[: notice.start() - offset] + " " * (offset + len(line) - notice.start()))
                in_machine = True
            else:
                parts.append(line)
        # T3 can join a scheduled prompt straight under its own marker.
        paragraph_start = not stripped or line.rstrip("\r") == "User message:"
        offset += len(line) + 1
    return "\n".join(parts)


def should_suppress_correction_detection(prompt: str) -> tuple[bool, str]:
    prepared = owner_projection(prompt)
    if prepared != prompt and not prepared.strip():
        return (True, "machine notification")
    return _suppress_user_text(prepared)


def _suppress_user_text(prompt: str) -> tuple[bool, str]:
    """Return (suppress, reason) for prompts that are confidently non-user payloads.

    The gate is intentionally conservative: relay, harness, cron, and dispatch
    markers suppress false fires, but ambiguous prompts still pass to regexes.
    """
    if os.environ.get("BRAINLAYER_CORRECTION_STAGE_A_DISABLED") == "1":
        return (False, "")
    if not prompt:
        return (False, "")
    if _RELAY_HEADER.search(prompt):
        return (True, "agent-relay header")
    if _FLEET_TICK.search(prompt):
        return (True, "fleet tick")
    if is_wrapped_task_notification(prompt):
        return (True, "task-notification wrapper")

    lowered = prompt.lower()
    for marker in _HARNESS_MARKERS:
        if (
            marker in {"<task-notification", "</task-notification>"}
            and marker in lowered
            and has_correction_signal(prompt)
        ):
            continue
        if marker in lowered and not has_direct_live_correction_line(prompt):
            return (True, f"harness marker: {marker!r}")

    if any(marker in lowered for marker in _ENTITY_CONTEXT_MARKERS) and not (
        looks_like_live_correction(prompt) or has_direct_live_correction_line(prompt)
    ):
        return (True, "entity context marker")

    if any(marker in lowered for marker in _QUOTED_DISPATCH_MARKERS):
        return (True, "quoted dispatch marker")

    if any(marker in lowered for marker in _DISPATCH_MARKERS) and not (
        has_strong_live_correction_cue(prompt) or has_direct_live_correction_line(prompt)
    ):
        return (True, "dispatch marker")

    if _STANDING_RULE_MARKER.search(prompt) and any(term in lowered for term in _STANDING_RULE_TERMS):
        if not (
            has_strong_live_correction_cue(prompt)
            or has_direct_live_correction_line(prompt)
            or has_standing_rule_live_correction(prompt)
        ):
            return (True, "relayed standing-rules block")

    return (False, "")


def detect_correction(prompt: str) -> str | None:
    """Detect whether text looks like a user correction and return its category."""
    return _detect_owner_correction(owner_projection(prompt))


def _detect_owner_correction(text: str) -> str | None:
    stripped = text.strip()
    if len(stripped) < 5:
        return None
    suppress, _reason = _suppress_user_text(stripped)
    if suppress:
        return None
    for pattern, category in CORRECTION_PATTERNS:
        if pattern.search(stripped):
            return category
    return None


def build_correction_tags(content: str, *, owner_only: bool = False) -> list[str]:
    """Return canonical correction tags for auto-tagging persisted chunks."""
    category = _detect_owner_correction(content) if owner_only else detect_correction(content)
    if not category:
        return []
    return ["correction", f"correction:{category}", "auto-detected"]
