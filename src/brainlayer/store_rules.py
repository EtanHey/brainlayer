"""What may leave another app's own database: conversations, by name, and nothing else.

T3's database and Cursor's state file hold sign-ins beside the chats. Looking for sign-ins and taking them
out would miss the one nobody thought of, so these two work the other way round: only the tables, kinds of
rows, columns and JSON fields written down here are copied. Everything else stays behind, also what a later
version of the app adds, and is counted by the name of its table or kind, never by value.

What is allowed is the text of conversations and what puts it in order. Text a person or an agent typed, and
what a command printed, can still contain unrelated keys. Every kept string is checked against the same
app's own sign-ins. The input and output of other tools can have any shape, so in there only fields with a known name
are kept, without values that look like sign-ins.

A message without its text is no copy. When a value cannot be read, or a field that must be there is not, the
whole store is left out that night and the check is red, so the last good copy stays the one that counts.
"""

from __future__ import annotations

import base64
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache
from types import NoneType
from typing import Any
from urllib.parse import quote, quote_plus

from .pipeline.secret_scrub import scrub_secrets


class Unreadable(Exception):
    """A conversation is not where it was, or is no text any more. ``str()`` is the place, never a value."""


class _Plain:
    """A text, number, yes or no. An object found in its place is not what we know, so it is left out."""


class _Scrubbed:
    """Text that no fixed field describes: kept without what looks like a sign-in."""


class _ToolData:
    """What went into a tool or came out: the fields of ``_TOOL_FIELDS``, scrubbed. Often it is JSON in a text."""


PLAIN, SCRUBBED, TOOL_DATA = _Plain(), _Scrubbed(), _ToolData()
_GONE = object()
# {field: rule}; "*" stands for every other name. A list is judged entry by entry.
Fields = Mapping[str, Any]


@dataclass(frozen=True)
class Needed:
    """A field, or a whole value, without which the store is not copied."""

    rule: Any = PLAIN
    shape: type | tuple[type, ...] = str
    may_be_missing: bool = False  # what is there still has to have the shape
    one_of: tuple[str, ...] = ()  # at least one of these fields has to be there


def if_there(rule: Any, shape: type) -> Needed:
    """A part a message can sit in. It can be missing or null, but never of a shape we do not know."""
    return Needed(rule, (shape, NoneType), may_be_missing=True)


def plain(names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(), PLAIN)


def omitted(names: str) -> dict[str, Any]:
    """Known fields left out with their entire contents."""
    return dict.fromkeys(names.split(), _GONE)


def needed(names: str) -> dict[str, Any]:
    """Texts that must be there. They can be empty: a step without words still has its place."""
    return dict.fromkeys(names.split(), Needed())


def texts(names: str) -> dict[str, Any]:
    """Words that can be missing, but are never anything other than text."""
    return dict.fromkeys(names.split(), if_there(PLAIN, str))


def scrubbed(names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(), SCRUBBED)


def tool_data(names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(), TOOL_DATA)


@dataclass(frozen=True)
class TableRule:
    """The columns of one table that are copied. The copy has no others, and all of these must be there."""

    columns: frozenset[str]
    # {JSON column: {kind of row: the fields that are kept}}. Without a ``kind_column`` the one kind is "".
    json_columns: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    kind_column: str = ""  # rows of a kind that is not in ``json_columns`` are left out
    kind_ends_at: str = ""  # the kind is the start of the value, up to this character
    left_out: frozenset[str] = frozenset()  # columns we know and leave out; any other one is reported as new
    may_be_gone: bool = False  # a newer version of the app no longer has this table, and nothing is lost by it

    @property
    def kinds(self) -> list[str]:
        return sorted({kind for kinds in self.json_columns.values() for kind in kinds})


@dataclass(frozen=True)
class StoreRules:
    # Without one that may not be gone, the app changed its database, and a copy would prove nothing.
    tables: Mapping[str, TableRule]
    # Tables and kinds ("table: kind") we know and leave out. Any other one is reported as new.
    left_out: frozenset[str] = frozenset()
    # Required sources of sign-ins. An empty column tuple selects Cursor's sign-in settings by key.
    signins: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def is_new(self, name: str) -> bool:
        return name not in self.left_out

    def needs(self, table: str) -> bool:
        return not self.tables[table].may_be_gone


NO_KIND = "(no kind)"  # a key without the character that ends a kind
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d")


def shown(name: object) -> str:
    """A name for a report. A kind can be the start of any key, so what does not look like a name is not shown."""
    text = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
    if not text:
        return NO_KIND
    # Words of a name are longer than the bits of letters and digits in a made-up value.
    is_name = _SAFE_NAME.fullmatch(text) and 3 * len(_WORD.findall(text)) <= len(text)
    return text if is_name else "(no plain name)"


# The names under which tools keep words, by their letters alone. Not ``value``, ``data``, ``code``, ``args`` or
# ``env``: a sign-in is as likely there.
_TOOL_FIELDS = frozenset(
    """
    additions answer answers arguments body caption changes chunks codeblock codeedit codeeditinput coderesults
    column command commands comment content contents cwd deletions description detail details diff diffs diffstring
    directory directoryrelativeworkspacepath document documents domain edits endline error errors event excerpt
    exitcode exitcodev2 explanation file filecontent filename filepath files filetext filetype findings finishedat
    glob globpattern goal heading hits id ignorecase images includepattern index input instructions isbackground
    iserror issue issues items job kind label language languageid limit line lineend linenumber lines linesadded
    linesremoved linestart links list log logs markdown matches matchcount message messages mimetype model name
    newlines newstart newstring newtext note notes number offset oldlines oldstart oldstring oldtext operation
    options output outputs page pages parameters params passed path paths patch pattern patterns plan position
    preview progress prompt query question questions rationale reason reasoning recommendation regex rejected
    relativepath relativeworkspacepath replacement response result results role rows score searchterm severity
    snippet snippets source stage startline status stderr stdin stdout step steps subject subtitle success summary
    table tags targetdirectory targetfile task tasks text thought thoughts threadid timestamp title todos tool
    toolname topic total totalcount totallines truncated type url urls user verdict version warning warnings words
    """.split()
)
_NOT_IN_A_NAME = re.compile(r"[^a-z0-9]")


@cache
def _tool_field(name: str) -> bool:
    return _NOT_IN_A_NAME.sub("", name.lower()) in _TOOL_FIELDS


REMOVED = "[removed]"
_MIN_SIGNIN = 16  # A short shared word or the first few letters of a value are weak evidence.


def _forms(value: str) -> Iterator[str]:
    yield value
    for ascii_only in (False, True):
        escaped = json.dumps(value, ensure_ascii=ascii_only)[1:-1]
        yield escaped
        yield escaped.replace("/", r"\/")
    for encoded in (quote(value), quote(value, safe=""), quote_plus(value)):
        yield encoded
        yield re.sub("%[A-F0-9]{2}", lambda m: m[0].lower(), encoded)
    for encode in (base64.b64encode, base64.urlsafe_b64encode):
        encoded = encode(value.encode()).decode()
        yield encoded
        yield encoded.rstrip("=")


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str) and len(value) >= _MIN_SIGNIN:
        yield value


def _signin_value(text: str) -> Any:
    """Keep the spelling of credentials made entirely of digits."""
    try:
        return json.loads(text, parse_int=str, parse_float=str)
    except json.JSONDecodeError:
        return text


def unknown_signins(text: str) -> Iterator[str]:
    """Filter each string in an unfamiliar Cursor setting, keeping it a string when SignIns decodes it."""
    for item in _strings(_signin_value(text)):
        if "@" not in item and not re.search(r"\s", item):
            yield json.dumps(item)


def _literal_tree(words: set[str]) -> str:
    """Factor literal alternatives by first character. Try longer spellings before their prefix."""
    if len(words) == 1:
        return re.escape(next(iter(words)))
    branches: dict[str, set[str]] = defaultdict(set)
    for word in words:
        if word:
            branches[word[0]].add(word[1:])
    choices = [re.escape(char) + _literal_tree(tails) for char, tails in branches.items()]
    if "" in words:
        choices.append("")
    return choices[0] if len(choices) == 1 else "(?:" + "|".join(choices) + ")"


class SignIns:
    """One search per string, including a long enough prefix cut off at its very end."""

    def __init__(self, values: Iterator[str]):
        groups: dict[str, set[str]] = defaultdict(set)
        short: set[str] = set()
        for text in values:
            value = _signin_value(text)
            # Apply the original length to every spelling, even when encoding makes it longer.
            if isinstance(value, str) and len(value) < _MIN_SIGNIN:
                if len(value) >= 8:
                    short.update(_forms(value))
                continue
            for item in _strings(value):
                for form in _forms(item):
                    groups[form[:_MIN_SIGNIN]].add(form)
        self.forms = {prefix: sorted(items, key=len, reverse=True) for prefix, items in groups.items()}
        # Search for candidates without a look-behind, even in the tail after a hit.
        # Check short boundaries only at a candidate, on the original string.
        candidates = groups.keys() | short
        self.pattern = re.compile(_literal_tree(candidates)) if candidates else None
        self.short = re.compile(rf"(?<![\w-]){_literal_tree(short)}(?![\w-])") if short else None
        self.matched = False

    def text(self, text: str) -> str:
        if not self.pattern:
            return text
        parts = []
        start = at = 0
        while match := self.pattern.search(text, at):
            pos = match.start()
            # A short spelling may extend past a long prefix. Long forms still take priority.
            for form in self.forms.get(text[pos : pos + _MIN_SIGNIN], ()):
                if text.startswith(form, pos) or (len(text) - pos < len(form) and form.startswith(text[pos:])):
                    end = pos + len(form)
                    break
            else:
                # The long prefix may also start a complete, bounded short form.
                if not self.short or not (bounded := self.short.match(text, pos)):
                    at = pos + 1
                    continue
                end = bounded.end()
            parts.extend((text[start:pos], REMOVED))
            start = at = end
            self.matched = True
        return "".join([*parts, text[start:]]) if parts else text

    def clean(self, value: Any) -> Any:
        if not self.pattern:
            return value
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, bytes):
            return self.text(value.decode(errors="surrogateescape")).encode(errors="surrogateescape")
        if isinstance(value, (int, float)) and len(text := str(value)) >= _MIN_SIGNIN:
            return value if self.text(text) == text else REMOVED  # A sign-in of digits, written without quotes.
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        if isinstance(value, dict):
            after = {self.text(key): self.clean(item) for key, item in value.items()}
            if len(after) != len(value):
                raise Unreadable("duplicate map key after cleaning")
            return after
        return value


# Every token the scrubber knows lies in such a run. It is slow, and a long tool output has few of these lines.
_LONG_RUN = re.compile(r"[A-Za-z0-9_./+=:-]{20}")
_HEADER_WORD = re.compile(
    r"authorization|cookie|bearer|basic|token|secret|api[-_]?key|passw|passphrase|credential|session", re.IGNORECASE
)
# What the scrubber, made for prose, lets pass: the values of request headers, and what a name calls a sign-in.
_HEADERS = (
    re.compile(r"""(?i)((?:authorization|cookie)\\*["']?\s*[:=]\s*\\*["']?)[^\r\n"'\\]{8,}"""),
    re.compile(r"(?i)(\b(?:bearer|basic)\s+)(?=[^\s]*[0-9+/=])[\w.~+/=:-]{8,}"),
    re.compile(
        r"""(?i)((?:token|secret|api[-_]?key|passw(?:or)?d|passphrase|credentials?|session[-_]?(?:id|key))"""
        r"""\\*["']?\s*[:=]\s*\\*["']?)(?=[^\s"'\\,;&]*[0-9])[^\s"'\\,;&]{8,}"""
    ),
)


def _lines_to_scrub(text: str) -> Iterator[tuple[int, int]]:
    """Where the lines with a long run are, each with the line before it: a value can stand below its label."""
    start = end = 0
    at = _LONG_RUN.search(text)
    while at:
        line = text.rfind("\n", 0, at.start()) + 1
        first = text.rfind("\n", 0, max(line - 1, 0)) + 1
        if first > end:
            if end:
                yield start, end
            start = first
        end = text.find("\n", at.end())
        if end < 0:
            end = len(text)
        at = _LONG_RUN.search(text, end)
    if end:
        yield start, end


def scrub(text: str) -> tuple[str, int]:
    """(the text without what looks like a sign-in, how many values were taken out)."""
    parts, at, removed = [], 0, 0
    for first, last in _lines_to_scrub(text):
        found = scrub_secrets(text[first:last])
        spans = [(item.start, item.end) for item in found.redactions]
        # A long name without a digit only looks random.
        spans += [(item.start, item.end) for item in found.quarantine if any(map(str.isdigit, item.value))]
        for start, end in sorted(spans):
            parts += [text[at : first + start], REMOVED]
            at = first + end
        removed += len(spans)
    text = "".join([*parts, text[at:]])
    if _HEADER_WORD.search(text):
        for header in _HEADERS:
            text, more = header.subn(rf"\1{REMOVED}", text)
            removed += more
    return text, removed


def _written(value: Any) -> str:
    """Always written anew: of a field that is there twice, only the last one was looked at."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # Half of a character pair, which JSON can write only as an escape.
        return json.dumps(value, separators=(",", ":"))
    return text


class _Judge:
    """Goes through one value with its rule and counts what it takes out of the parts with names of their own."""

    def __init__(self, signins: SignIns) -> None:
        self.signins = signins
        self.removed = 0
        self.unknown: set[str] = set()

    def kept(self, value: Any, rule: Any) -> Any:
        if isinstance(rule, Needed):
            if not isinstance(value, rule.shape):
                raise Unreadable
            if (
                isinstance(value, list)
                and isinstance(rule.rule, Mapping)
                and not all(isinstance(e, dict) for e in value)
            ):
                raise Unreadable
            if rule.one_of and value is not None and not any(name in value for name in rule.one_of):
                raise Unreadable
            rule = rule.rule
        if rule is _GONE:
            return _GONE
        if value is None:
            return None
        if rule is TOOL_DATA:
            return self._tool_data(value)
        if rule is SCRUBBED:
            return self._scrubbed(value)
        if isinstance(value, list):
            return [kept for entry in value if (kept := self.kept(entry, rule)) is not _GONE]
        if isinstance(value, dict) is (rule is PLAIN):  # Not the shape we know.
            self.removed += 1
            return _GONE
        if rule is PLAIN:
            return value
        for name, entry in rule.items():
            if name != "*" and name not in value and isinstance(entry, Needed) and not entry.may_be_missing:
                raise Unreadable
        if "*" not in rule:
            self.unknown.update(value.keys() - rule.keys())
        found = {name: self.kept(entry, rule.get(name, rule.get("*", _GONE))) for name, entry in value.items()}
        return {name: entry for name, entry in found.items() if entry is not _GONE}

    def _tool_data(self, value: Any) -> Any:
        if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
            try:
                inside = json.loads(value)
            except (ValueError, RecursionError):
                pass  # Text that only starts like JSON.
            else:
                return _written(self.signins.clean(self._scrubbed(inside)))
        return self._scrubbed(value)

    def _scrubbed(self, value: Any) -> Any:
        if isinstance(value, str):
            text, removed = scrub(value)
            self.removed += removed
            return text
        if isinstance(value, list):
            return [self._scrubbed(entry) for entry in value]
        if isinstance(value, dict):
            kept = {name: self._scrubbed(entry) for name, entry in value.items() if _tool_field(name)}
            self.removed += len(value) - len(kept)
            return kept
        return value


class JsonKeeper:
    """Apply the field rules, then remove the app's own sign-ins before serializing."""

    def __init__(self, rules: StoreRules, signins: SignIns):
        self.rules = rules
        self.signins = signins
        self.counted: Counter[str] = Counter()  # what is not in the copy, by the name of its table and kind
        self.unknown: dict[str, set[str]] = defaultdict(set)

    def __call__(self, table: str, column: str, kind: str, value: Any) -> Any:
        if column not in self.rules.tables[table].json_columns:
            return self.signins.clean(value)
        fields = self.rules.tables[table].json_columns[column][kind]
        place = f"{table}: {kind} " if kind else f"{table}.{column}: "
        if not isinstance(fields, Needed):
            fields = Needed(fields, dict)
        judge = _Judge(self.signins)
        try:
            text = value.decode("utf-8") if isinstance(value, bytes) else value
            after = judge.kept(None if value is None else json.loads(text), fields)
            written = _written(self.signins.clean(after))
        except (TypeError, ValueError, RecursionError, Unreadable):
            raise Unreadable(place.rstrip(": ")) from None
        if judge.removed:
            self.counted[f"{place}values taken out"] += judge.removed
        if judge.unknown:
            self.unknown[table].update(judge.unknown)
        if value is None:
            self.counted[f"{place}without content"] += bool(kind)
            return None
        return written.encode() if isinstance(value, bytes) else written


# --- T3 (``~/.t3/userdata/statev2.sqlite``), from the migrations and contracts in T3 Code's source ---

_REFERENCE = {**plain("threadId title"), **omitted("environmentId")}
_ATTACHMENT = {**plain("type id name mimeType sizeBytes"), **omitted("source fullSizeBytes")}
_MODEL = {**plain("model"), **omitted("instanceId provider options")}
_THREAD = {
    **omitted(
        "providerInstanceId runtimeMode interactionMode linkedPullRequest pullRequests settleOnMerge branchPullRequest "
        "issues activeProviderThreadId linkOrigin workflowRun handoff movedFrom movedSubagentBranches settledOverride "
        "unsettledAt snoozedUntil snoozedAt lastSnoozeWakeAt limitRecovery guestShare pinnedAt autoSettleDisabledAt "
        "pinOrderKey activeOrderKey activeOrderAt toolOverrides lastResultAt lastVisitedAt opens titleRegeneration "
        "lastTitleRegeneration titleRenamed rollbackRequestId rollbackFailure rollbackUnrestored"
    ),
    **needed("title"),
    **plain(
        "id projectId createdBy creationSource branch worktreePath historyOrigin createdAt updatedAt "
        "archivedAt settledAt deletedAt tags"
    ),
    "modelSelection": _MODEL,
    "lineage": {
        **plain("parentThreadId relationshipToParent rootThreadId sideChat sideChatContextThreadId workflowStep"),
        **omitted("ownProject"),
    },
    "forkedFrom": plain("type threadId runId nodeId providerThreadId providerTurnId"),
    "launchedFrom": _REFERENCE,
    "delegatedFrom": _REFERENCE,
    "group": {**plain("id name"), **omitted("icon")},
}
# What a person attached to a message, by the names in T3's contract. Not ``shareId``, a guest's link, and not
# ``payload``, where T3 puts a kind of attachment it does not know itself.
# The records can be of kinds without words, and T3 itself keeps ones it cannot read, so no text is needed there.
_CONTEXT = {
    "version": PLAIN,
    "guest": if_there({**needed("text"), **plain("guestMessageId name"), **omitted("shareId")}, dict),
    "records": {
        **omitted("payload"),
        **plain(
            "version contextId label kind attachmentId name mimeType sizeBytes terminalId terminalLabel lineStart "
            "lineEnd pageTitle tagName selector componentName annotationId comment targetSummary elementIds "
            "regionCount strokeCount screenshotContextId sectionId sectionTitle filePath startIndex endIndex "
            "rangeLabel fenceLanguage path environmentId threadId title itemId"
        ),
        **scrubbed("text pageUrl htmlPreview styles styleChanges diff"),
        "source": {
            **plain("functionName fileName lineNumber columnNumber kind capturedAt appName windowTitle"),
            **scrubbed("accessibleText"),
            **omitted("accessibility appIdentifier appIconDataUrl"),
        },
        "elements": {
            **plain("tagName selector componentName pageTitle"),
            **scrubbed("text pageUrl htmlPreview styles"),
            "source": plain("functionName fileName lineNumber columnNumber"),
        },
        "styleChangeDetails": {**plain("targetId selector property"), **scrubbed("previousValue value")},
        "pullRequest": plain("number title url headBranch baseBranch state isDraft"),
        "citation": {
            **plain("version environmentId threadId messageId comment start end"),
            **scrubbed("text prefix suffix"),
        },
        "subagents": plain("threadId title environmentId"),
    },
}
_NOTIFICATION = {**needed("summary"), **texts("detail"), **plain("outcome"), **omitted("source sourceRunId threads")}
_MESSAGE = {
    **omitted(
        "followsThreadSelection linkedSender idleCompaction mediaSizes delegatedCompletion askingProviderThreadId"
    ),
    **needed("text"),
    **plain(
        "id threadId runId nodeId role streaming createdBy creationSource senderThreadId scheduledTaskId "
        "workflowScript createdAt updatedAt"
    ),
    "context": if_there(_CONTEXT, dict),
    "attachments": _ATTACHMENT,
    "notification": if_there(_NOTIFICATION, dict),
}
_PLANS = {
    "proposed_plan": needed("markdown"),
    "todo_list": {
        **texts("explanation"),
        "steps": Needed({**plain("id status"), **needed("text"), **omitted("durationAnchorAt durationMs")}, list),
    },
}
_ITEM = {
    **plain("id type threadId runId nodeId parentItemId ordinal status title startedAt completedAt updatedAt"),
    **omitted(
        "deferredWork toolNonExecutionKind toolSurface toolIcon toolSource providerThreadId providerTurnId nativeItemRef"
    ),
}
_TURN_ITEMS: dict[str, Fields] = {
    kind: {**_ITEM, **fields}
    for kind, fields in {
        "user_message": {
            **needed("text"),
            **plain("messageId inputIntent createdBy creationSource senderThreadId workflowScript"),
            **omitted("scheduledTaskId linkedSender idleCompaction freshContext textOmitted modelSwitch"),
            "context": if_there(_CONTEXT, dict),
            "attachments": _ATTACHMENT,
        },
        "assistant_message": {
            **needed("text"),
            **plain("messageId phase streaming"),
            **omitted("delivery textOmitted mediaSizes"),
            "attachments": _ATTACHMENT,
        },
        "reasoning": {**needed("text"), **plain("streaming"), **omitted("textOmitted")},
        "notification": {**_NOTIFICATION, **omitted("detailTruncated")},
        "proposed_plan": {**plain("planId"), **_PLANS["proposed_plan"], **omitted("streaming")},
        "todo_list": {**plain("planId"), **_PLANS["todo_list"]},
        "user_input_request": {
            **omitted("responseMode"),
            **plain("requestId"),
            "questions": Needed(
                {
                    **needed("question"),
                    **omitted("maxSelections"),
                    **plain("id header multiSelect minSelections allowCustomAnswer initialAnswer required"),
                    "options": if_there({**needed("label"), **plain("description value preview")}, list),
                },
                list,
            ),
            "questionAnswer": if_there(
                {
                    **plain("requestId"),
                    # By the question's id. Not ``questionTextById``, the questions once more.
                    **omitted("questionTextById"),
                    "answers": if_there({"*": SCRUBBED}, dict),
                    "attachmentsByQuestionId": {"*": _ATTACHMENT},
                },
                dict,
            ),
            "answeredBy": _REFERENCE,
        },
        "approval_request": {
            **texts("prompt reason"),
            **plain("requestId requestKind appName"),
            **omitted("fullAccessOverride pushHooks options"),
        },
        "file_change": {
            **needed("fileName"),
            **texts("diffStr oldStr newStr"),
            **plain("additions deletions operation"),
            "changes": plain("operation path oldPath fileType mimeType"),
        },
        "command_execution": {
            **needed("input"),
            **texts("description output"),
            **plain("exitCode savedOutputPath monitor"),
            **omitted("outputOmitted outputIndicatesFailure completionWake"),
        },
        "file_search": {**plain("pattern"), "results": plain("fileName line column preview")},
        "web_search": {**plain("patterns"), "results": plain("title url snippet")},
        "dynamic_tool": {
            **plain("toolName viewedImagePath outputExpired"),
            **tool_data("input output"),
            **omitted("viewedImageDimensions outputOmitted"),
        },
        "subagent": {
            **needed("prompt"),
            **texts("progress result"),
            **plain("subagentId origin driver childThreadId"),
            **omitted("providerInstanceId remoteChild promptOmitted resultOmitted"),
        },
        "run_interrupt_request": {**needed("message"), **omitted("stoppedBy unresponsiveAt")},
        "run_interrupt_result": needed("message"),
        "system_notice": {**needed("message"), **plain("level"), **omitted("mcpSignIn")},
        # Not ``verificationUrl``: the address where a Google account confirms its sign-in.
        "error": {
            "failure": Needed(
                {**needed("class message"), **plain("code"), **omitted("retryable resetAt verificationUrl")}, dict
            ),
            **omitted("retry"),
        },
        "compaction": {**texts("summary"), **plain("driver"), **omitted("beforeTokenCount afterTokenCount")},
        "handoff": {
            **texts("summary"),
            **plain("contextHandoffId strategy toModel"),
            **omitted(
                "fromProviderThreadIds toProviderThreadId fromProviderInstanceIds toProviderInstanceId fromModelSelections"
            ),
        },
        "fork": {**plain("targetThreadId"), "source": _THREAD["forkedFrom"]},
        "thread_created": {**plain("targetThreadId targetRunId targetModel"), **omitted("targetProviderInstanceId")},
    }.items()
}
_V2 = "orchestration_v2_projection_"


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


T3_RULES = StoreRules(
    signins={
        "auth_pairing_links": ("credential",),
        "scheduled_tasks": ("webhook_token", "webhook_secret"),
        "workflow_hooks": ("token",),
        "workflow_waits": ("token",),
    },
    tables={
        f"{_V2}threads": TableRule(
            _names("thread_id project_id title created_at updated_at archived_at deleted_at fork_run_ids_json"),
            {"payload_json": {"": _THREAD}},
            left_out=_names(
                "default_provider provider_instance_id runtime_mode interaction_mode active_provider_thread_id "
                "last_sequence"
            ),
        ),
        f"{_V2}messages": TableRule(
            _names("message_id thread_id run_id node_id role streaming created_at updated_at"),
            {"payload_json": {"": _MESSAGE}},
            left_out=_names("search_text cjk_bigrams"),  # The text once more, for T3's search.
        ),
        f"{_V2}turn_items": TableRule(
            _names(
                "turn_item_id thread_id run_id node_id provider_thread_id provider_turn_id parent_item_id ordinal "
                "type status updated_at inline_work_output"
            ),
            {"payload_json": _TURN_ITEMS},
            kind_column="type",
        ),
        # T3 removed it on 2 Jan 2027 (migration 194). A step's own ``ordinal`` has the order too.
        "orchestration_v2_turn_item_positions": TableRule(_names("thread_id turn_item_id ordinal"), may_be_gone=True),
        f"{_V2}plans": TableRule(
            _names("plan_id thread_id run_id node_id kind status"),
            {
                "payload_json": {
                    kind: {
                        **plain("id threadId runId nodeId kind status"),
                        **omitted("detailInTurnItem"),
                        **(omitted("reportedByRunId") if kind == "todo_list" else {}),
                        **words,
                    }
                    for kind, words in _PLANS.items()
                }
            },
            kind_column="kind",
        ),
        f"{_V2}runs": TableRule(
            _names("run_id thread_id ordinal provider_thread_id status requested_at completed_at model_anchor"),
            {
                "payload_json": {
                    "": {
                        **plain("id threadId ordinal userMessageId status requestedAt startedAt completedAt"),
                        **omitted(
                            "providerInstanceId providerThreadId rootNodeId activeAttemptId queuePosition queueHeld "
                            "explicitQueue steerWhenReadyRunId checkpointId contextHandoffId restartContinuationOfRunId "
                            "manualContinuationOfRunId usageLimitContinuationOfRunId delegatedTaskId workStartedAt "
                            "restartCancelledBackgroundWork restartNoteRead sourcePlanRef delegatedCompletion "
                            "workspacePreparation freshContext outputSchema permissionDenied"
                        ),
                        "modelSelection": _MODEL,
                        "output": {**plain("submittedAt"), **tool_data("value")},
                    }
                }
            },
            left_out=_names("provider provider_instance_id"),
        ),
        f"{_V2}subagents": TableRule(
            _names(
                "subagent_id thread_id run_id parent_node_id provider_thread_id child_thread_id origin status "
                "started_at completed_at updated_at driver"
            ),
            {
                "payload_json": {
                    "": {
                        **needed("prompt"),
                        **plain(
                            "id threadId runId parentNodeId origin createdBy driver childThreadId title model "
                            "executedModel status startedAt completedAt updatedAt"
                        ),
                        **texts("progress result"),
                        **omitted(
                            "providerInstanceId providerThreadId remoteChild remoteResultRunId nativeTaskRef "
                            "modelSelection completionWake completionDelivery cancelledRunId openQuestionRequestIds "
                            "parked promptOmitted resultOmitted"
                        ),
                        "workflow": if_there(
                            {
                                **omitted("runHandles totalTokens toolCalls durationMs"),
                                "name": PLAIN,
                                "phases": plain("index title"),
                                "agents": Needed(
                                    {
                                        **texts("prompt result"),
                                        **plain("index label childThreadId state phaseIndex phaseTitle model"),
                                        **omitted(
                                            "agentId stopped cached effort speed attempt totalTokens toolCalls "
                                            "durationMs queuedAt startedAt completedAt"
                                        ),
                                    },
                                    list,
                                ),
                            },
                            dict,
                        ),
                    }
                }
            },
            left_out=_names("provider provider_instance_id completion_delivery_state"),
        ),
        f"{_V2}context_handoffs": TableRule(
            _names("context_handoff_id thread_id target_run_id to_provider_thread_id strategy status updated_at"),
            {
                "payload_json": {
                    "": {
                        **needed("summaryText"),
                        **omitted(
                            "transferId fromProviderThreadIds toProviderThreadId coveredRunOrdinals summaryMessageId "
                            "delivery bodyOmitted detailInTurnItem createdByProviderInstanceId"
                        ),
                        **plain("id threadId targetRunId strategy status createdAt updatedAt"),
                        "history": if_there(
                            {
                                "coverage": PLAIN,
                                **omitted("omittedItems omittedItemIds omittedRuns"),
                                "messages": Needed(
                                    {
                                        **needed("text"),
                                        **texts("attachedComments"),
                                        **plain("role threadId runId itemId status kind"),
                                        **omitted(
                                            "runStatus usageLimitResume automatedPrompt compactionCommand "
                                            "attachedExcerpts providerThreadId"
                                        ),
                                    },
                                    list,
                                ),
                            },
                            dict,
                        ),
                    }
                }
            },
        ),
        # Which project a conversation belongs to. Not its scripts, its model settings or its icon.
        "projection_projects": TableRule(
            _names("project_id title workspace_root created_at updated_at deleted_at archived_at"),
            left_out=_names(
                "scripts_json default_model_selection_json default_thread_env_mode favicon_path auto_pull "
                "project_icon_json pinned_at has_custom_title tracked_folders_json"
            ),
        ),
        # Conversations of the first T3 version, which the second one takes over only when a thread is opened.
        "projection_threads": TableRule(
            _names("thread_id project_id title branch worktree_path created_at updated_at archived_at deleted_at"),
            left_out=_names(
                "model_selection_json runtime_mode interaction_mode latest_turn_id latest_user_message_at "
                "pending_approval_count pending_user_input_count has_actionable_proposed_plan settled_override "
                "settled_at unsettled_at snoozed_until snoozed_at title_regeneration_request_id "
                "title_regeneration_started_at pinned_at pin_order_key active_order_key linked_pull_request_json "
                "branch_pull_request_json title_state_json auto_settle_disabled_at"
            ),
        ),
        "projection_thread_messages": TableRule(
            _names("message_id thread_id turn_id role text is_streaming created_at updated_at"),
            {
                "attachments_json": {"": Needed(_ATTACHMENT, (list, NoneType))},
                "context_json": {"": Needed(_CONTEXT, (dict, NoneType))},
            },
        ),
    },
    left_out=frozenset(
        """
        auth_connect_devices auth_pairing_links auth_sessions peer_environment_links
        issue_tracker_accounts issue_tracker_bindings scheduled_tasks scheduled_task_webhook_deliveries
        scheduled_task_webhook_relay_deliveries scheduled_task_webhook_pending scheduled_task_webhook_replay_keys
        provider_session_runtime projection_thread_sessions projection_thread_pull_requests
        orchestration_events orchestration_command_receipts orchestration_v2_events
        orchestration_v2_command_receipts orchestration_v2_effect_outbox orchestration_v2_legacy_imports
        orchestration_v2_thread_launch_workflows orchestration_v2_projection_checkpoint_scopes
        orchestration_v2_projection_checkpoints orchestration_v2_projection_context_transfers
        orchestration_v2_projection_metadata orchestration_v2_projection_nodes
        orchestration_v2_projection_provider_session_bindings orchestration_v2_projection_provider_sessions
        orchestration_v2_projection_provider_threads orchestration_v2_projection_provider_turns
        orchestration_v2_projection_run_attempts orchestration_v2_projection_runtime_requests
        orchestration_v2_projection_thread_item_counts orchestration_v2_projection_turn_item_counts
        orchestration_v2_projection_turn_item_ordinal_buckets
        workflow_hooks workflow_mail workflow_marks workflow_opened_run_receipts workflow_pool_places
        workflow_run_references workflow_run_result_previews workflow_runs workflow_signals workflow_steps
        workflow_store workflow_triggers workflow_waits
        agent_feedback home_widgets launch_notices layout_command_approvals mcp_app_model_context pending_settle_scripts
        provider_auto_update_releases pull_request_files_viewed pull_request_review_guides task_folders
        effect_sql_migrations
        cluster_locks cluster_messages cluster_migrations cluster_replies cluster_runner_migrations cluster_runners
        """.split()
    )
    | {
        f"{_V2}turn_items: {kind}"
        for kind in ("checkpoint", "secret_request", "link_request", "feedback_request", "handoff_request")
    },
)


# --- Cursor (``state.vscdb``), from public descriptions of its format (docs/backup-strategy.md names them) ---

_BUBBLE = {
    **plain(
        "_v type bubbleId text rawText richText createdAt startedAtMs completedAtMs requestId serverBubbleId "
        "isAgentic unifiedMode capabilityType thinkingDurationMs modelType"
    ),
    "modelInfo": plain("modelName"),
    "thinking": plain("text"),
    "allThinkingBlocks": plain("text thinking"),
    "codeBlocks": {**plain("content languageId codeBlockIdx"), "uri": plain("fsPath path")},
    "toolFormerData": {
        **plain("tool name toolCallId status userDecision"),
        **tool_data("params rawArgs result error"),
    },
    "toolResults": TOOL_DATA,
    "images": plain("path uuid"),
}
_HEADER = {**needed("bubbleId"), **plain("type serverBubbleId createdAt startedAtMs completedAtMs")}
# A message inside a chat. Its place says which one it is, so only the text has to be there.
_INNER_BUBBLE = {**_BUBBLE, **needed("text")}
_COMPOSER = {
    **omitted("blobEncryptionKey speculativeSummarizationEncryptionKey"),
    **needed("composerId"),
    **plain(
        "_v name subtitle text richText createdAt lastUpdatedAt status unifiedMode forceMode isAgentic "
        "isArchived createdOnBranch committedToBranch subComposerIds subagentComposerIds"
    ),
    "modelConfig": plain("modelName"),
    "subagentInfo": plain("parentComposerId"),
    "workspaceIdentifier": {"id": PLAIN, "uri": plain("fsPath")},
    "todos": plain("id content status"),
    "fullConversationHeadersOnly": if_there(_HEADER, list),
    "latestConversationSummary": {"lastBubbleId": PLAIN, "summary": {"summary": PLAIN}},
    # Older versions keep the messages inside this one value, newer ones some of them once more.
    "conversation": if_there(_INNER_BUBBLE, list),
    "conversationMap": if_there({"*": Needed(_INNER_BUBBLE, dict)}, dict),
}
# Where the messages of a chat are, or their order. A new chat has them empty.
_MESSAGE_PLACES = ("conversation", "conversationMap", "fullConversationHeadersOnly")

CURSOR_RULES = StoreRules(
    signins={"ItemTable": (), "cursorDiskKV": ()},
    tables={
        "cursorDiskKV": TableRule(
            frozenset({"key"}),
            # Not ``blobEncryptionKey`` and ``speculativeSummarizationEncryptionKey``, which composerData has too.
            {
                "value": {
                    # Cursor leaves a key without a value.
                    "composerData": Needed(_COMPOSER, (dict, NoneType), one_of=_MESSAGE_PLACES),
                    "composerConvHeaders": Needed(_HEADER, (list, NoneType)),
                    "bubbleId": Needed({**_BUBBLE, **needed("bubbleId text")}, (dict, NoneType)),
                }
            },
            kind_column="key",
            kind_ends_at=":",
        ),
    },
    left_out=frozenset({"ItemTable", "composerHeaders"})
    | {
        f"cursorDiskKV: {kind}"
        for kind in (
            "agentKv",
            "bcCachedDetails",
            "checkpointId",
            "codeBlockDiff",
            "codeBlockPartialInlineDiffFates",
            "composerDraft",
            "composerRootWriterDiagnostic",
            "composerTranscriptHeightTail",
            "composerTranscriptHeightTailIde",
            "composerVirtualRowHeights",
            "inlineDiff",
            "messageRequestContext",
            "ofsContent",
            NO_KIND,
        )
    },
)
