"""What may leave another app's own database: conversations, by name, and nothing else.

T3's database and Cursor's state file hold sign-ins beside the chats. Looking for sign-ins and taking them
out would miss the one nobody thought of, so these two work the other way round: only the tables, kinds of
rows, columns and JSON fields written down here are copied. Everything else stays behind, also what a later
version of the app adds, and is counted by the name of its table or kind, never by value.

What is allowed is the text of conversations and what puts it in order. Text a person or an agent typed is
kept as it is, like in every other tool's transcript: a key pasted into a chat is in the copy.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


class _Plain:
    """A text, number, yes or no. An object found in its place is not what we know, so it is left out."""


class _Whole:
    """Kept with everything in it: text, tool input and tool output of a conversation."""


PLAIN, WHOLE = _Plain(), _Whole()
_GONE = object()
# {field: rule}; "*" stands for every other name. A list is judged entry by entry.
Fields = Mapping[str, Any]


def plain(names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(), PLAIN)


def whole(names: str) -> dict[str, Any]:
    return dict.fromkeys(names.split(), WHOLE)


@dataclass(frozen=True)
class TableRule:
    """The columns of one table that are copied. Every other column is empty in the copy."""

    columns: frozenset[str]
    # {JSON column: {kind of row: the fields that are kept}}. Without a ``kind_column`` the one kind is "".
    json_columns: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    kind_column: str = ""  # rows of a kind that is not in ``json_columns`` are left out
    kind_ends_at: str = ""  # the kind is the start of the value, up to this character
    emptied: frozenset[str] = frozenset()  # columns we know and leave out; any other one is reported as new

    @property
    def kinds(self) -> list[str]:
        return sorted({kind for kinds in self.json_columns.values() for kind in kinds})


@dataclass(frozen=True)
class StoreRules:
    tables: Mapping[str, TableRule]
    required: frozenset[str]  # without one of these the app changed its database, and a copy would prove nothing
    # Tables and kinds ("table: kind") we know and leave out. Any other one is reported as new.
    left_out: frozenset[str] = frozenset()

    def is_new(self, name: str) -> bool:
        return name not in self.left_out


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


def _kept(value: Any, rule: Any) -> Any:
    if rule is _GONE:
        return _GONE
    if rule is WHOLE or value is None:
        return value
    if isinstance(value, list):
        return [kept for entry in value if (kept := _kept(entry, rule)) is not _GONE]
    if rule is PLAIN:
        return _GONE if isinstance(value, dict) else value
    if not isinstance(value, dict):
        return _GONE
    found = {name: _kept(entry, rule.get(name, rule.get("*", _GONE))) for name, entry in value.items()}
    return {name: entry for name, entry in found.items() if entry is not _GONE}


class JsonKeeper:
    """The SQL function that lets only the named fields of a JSON value through."""

    def __init__(self, rules: StoreRules):
        self.rules, self.unreadable = rules, Counter()
        self.stopped: BaseException | None = None

    def __call__(self, table: str, column: str, kind: str, value: bytes) -> str:
        """SQLite would report the job's time limit as a fault of the statement, so it is kept here."""
        try:
            return self._keep(table, column, kind, value)
        except BaseException as exc:
            self.stopped = exc
            raise

    def _keep(self, table: str, column: str, kind: str, value: bytes) -> str:
        """Bytes in, because another app's text need not be valid. What cannot be read is not copied."""
        try:
            text = value.decode("utf-8")
            fields = self.rules.tables[table].json_columns[column][kind]
            before = json.loads(text)
            after = _kept(before, fields)
            if after is _GONE:
                raise ValueError("not the JSON we know")
        except (ValueError, KeyError, RecursionError):
            self.unreadable[f"{table}: {kind + ' ' if kind else ''}not readable"] += 1
            return ""
        # Always written anew: of a field that is there twice, only the last one was looked at.
        written = json.dumps(after, ensure_ascii=False, separators=(",", ":"))
        try:
            written.encode("utf-8")
        except UnicodeEncodeError:  # Half of a character pair, which JSON can write only as an escape.
            return json.dumps(after, separators=(",", ":"))
        return written


# --- T3 (``~/.t3/userdata/statev2.sqlite``), from the migrations and contracts in T3 Code's source ---

_REFERENCE = plain("threadId title")
_ATTACHMENT = plain("type id name mimeType sizeBytes")  # The file is in the attachments folder, under ``id``.
_MODEL = plain("model")  # Not ``instanceId`` or ``options``: a person's own name for an account, and settings.
_STEP = plain("id text status")
_THREAD = {
    **plain(
        "id projectId title createdBy creationSource branch worktreePath historyOrigin createdAt updatedAt "
        "archivedAt settledAt deletedAt tags"
    ),
    "modelSelection": _MODEL,
    "lineage": plain("parentThreadId relationshipToParent rootThreadId sideChat sideChatContextThreadId workflowStep"),
    "forkedFrom": plain("type threadId runId nodeId providerThreadId providerTurnId"),
    "launchedFrom": _REFERENCE,
    "delegatedFrom": _REFERENCE,
    "group": plain("id name"),
}
_MESSAGE = {
    **plain(
        "id threadId runId nodeId role text streaming createdBy creationSource senderThreadId scheduledTaskId "
        "workflowScript createdAt updatedAt"
    ),
    "context": WHOLE,  # What the person attached to the message: terminal lines, a page element, a comment.
    "attachments": _ATTACHMENT,
    "notification": plain("outcome summary detail"),
}
_ITEM = plain("id type threadId runId nodeId parentItemId ordinal status title startedAt completedAt updatedAt")
_TURN_ITEMS: dict[str, Fields] = {
    kind: {**_ITEM, **fields}
    for kind, fields in {
        "user_message": {
            **plain("messageId text inputIntent createdBy creationSource senderThreadId workflowScript"),
            "context": WHOLE,
            "attachments": _ATTACHMENT,
        },
        "assistant_message": {**plain("messageId text phase streaming"), "attachments": _ATTACHMENT},
        "reasoning": plain("text streaming"),
        "notification": plain("outcome summary detail"),
        "proposed_plan": plain("planId markdown"),
        "todo_list": {**plain("planId explanation"), "steps": _STEP},
        "user_input_request": {**plain("requestId"), **whole("questions questionAnswer"), "answeredBy": _REFERENCE},
        "approval_request": plain("requestId requestKind prompt reason appName"),
        "file_change": {
            **plain("fileName additions deletions diffStr oldStr newStr operation"),
            "changes": plain("operation path oldPath fileType mimeType"),
        },
        "command_execution": plain("input description output exitCode savedOutputPath monitor"),
        "file_search": {**plain("pattern"), "results": plain("fileName line column preview")},
        "web_search": {**plain("patterns"), "results": plain("title url snippet")},
        "dynamic_tool": {**plain("toolName viewedImagePath outputExpired"), **whole("input output")},
        "subagent": plain("subagentId origin driver childThreadId prompt progress result"),
        "run_interrupt_request": plain("message"),
        "run_interrupt_result": plain("message"),
        "system_notice": plain("message level"),
        # Not ``verificationUrl``: the address where a Google account confirms its sign-in.
        "error": {"failure": plain("class message code")},
        "compaction": plain("driver summary"),
        "handoff": plain("contextHandoffId strategy summary toModel"),
        "fork": {**plain("targetThreadId"), "source": _THREAD["forkedFrom"]},
        "thread_created": plain("targetThreadId targetRunId targetModel"),
    }.items()
}
_V2 = "orchestration_v2_projection_"


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


T3_RULES = StoreRules(
    required=frozenset({f"{_V2}threads", f"{_V2}messages", f"{_V2}turn_items"}),
    tables={
        f"{_V2}threads": TableRule(
            _names("thread_id project_id title created_at updated_at archived_at deleted_at fork_run_ids_json"),
            {"payload_json": {"": _THREAD}},
            emptied=_names(
                "default_provider provider_instance_id runtime_mode interaction_mode active_provider_thread_id"
            ),
        ),
        f"{_V2}messages": TableRule(
            _names("message_id thread_id run_id node_id role streaming created_at updated_at"),
            {"payload_json": {"": _MESSAGE}},
            emptied=_names("search_text cjk_bigrams"),  # The text once more, for T3's search.
        ),
        f"{_V2}turn_items": TableRule(
            _names(
                "turn_item_id thread_id run_id node_id provider_thread_id provider_turn_id parent_item_id ordinal "
                "type status updated_at inline_work_output"
            ),
            {"payload_json": _TURN_ITEMS},
            kind_column="type",
        ),
        "orchestration_v2_turn_item_positions": TableRule(_names("thread_id turn_item_id ordinal")),
        f"{_V2}plans": TableRule(
            _names("plan_id thread_id run_id node_id kind status"),
            {
                "payload_json": {
                    "": {**plain("id threadId runId nodeId kind status markdown explanation"), "steps": _STEP}
                }
            },
        ),
        f"{_V2}runs": TableRule(
            _names("run_id thread_id ordinal provider_thread_id status requested_at completed_at model_anchor"),
            {
                "payload_json": {
                    "": {
                        **plain("id threadId ordinal userMessageId status requestedAt startedAt completedAt"),
                        "modelSelection": _MODEL,
                        "output": {"submittedAt": PLAIN, "value": WHOLE},
                    }
                }
            },
            emptied=_names("provider provider_instance_id"),
        ),
        f"{_V2}subagents": TableRule(
            _names(
                "subagent_id thread_id run_id parent_node_id provider_thread_id child_thread_id origin status "
                "started_at completed_at updated_at driver"
            ),
            {
                "payload_json": {
                    "": {
                        **plain(
                            "id threadId runId parentNodeId origin createdBy driver childThreadId prompt title model "
                            "executedModel status progress result startedAt completedAt updatedAt"
                        ),
                        "workflow": {
                            "name": PLAIN,
                            "phases": plain("index title"),
                            "agents": plain(
                                "index label childThreadId state phaseIndex phaseTitle model prompt result"
                            ),
                        },
                    }
                }
            },
            emptied=_names("provider provider_instance_id completion_delivery_state"),
        ),
        f"{_V2}context_handoffs": TableRule(
            _names("context_handoff_id thread_id target_run_id to_provider_thread_id strategy status updated_at"),
            {
                "payload_json": {
                    "": {
                        **plain("id threadId targetRunId strategy status summaryText createdAt updatedAt"),
                        "history": {
                            "coverage": PLAIN,
                            "messages": plain("role text threadId runId itemId status kind"),
                        },
                    }
                }
            },
        ),
        # Which project a conversation belongs to. Not its scripts, its model settings or its icon.
        "projection_projects": TableRule(
            _names("project_id title workspace_root created_at updated_at deleted_at archived_at"),
            emptied=_names(
                "scripts_json default_model_selection_json default_thread_env_mode favicon_path auto_pull "
                "project_icon_json pinned_at has_custom_title tracked_folders_json"
            ),
        ),
        # Conversations of the first T3 version, which the second one takes over only when a thread is opened.
        "projection_threads": TableRule(
            _names("thread_id project_id title branch worktree_path created_at updated_at archived_at deleted_at"),
            emptied=_names(
                "model_selection_json runtime_mode interaction_mode latest_turn_id latest_user_message_at "
                "pending_approval_count pending_user_input_count has_actionable_proposed_plan settled_override "
                "settled_at unsettled_at snoozed_until snoozed_at title_regeneration_request_id "
                "title_regeneration_started_at pinned_at pin_order_key active_order_key linked_pull_request_json "
                "branch_pull_request_json title_state_json auto_settle_disabled_at"
            ),
        ),
        "projection_thread_messages": TableRule(
            _names("message_id thread_id turn_id role text is_streaming created_at updated_at"),
            {"attachments_json": {"": _ATTACHMENT}, "context_json": {"": WHOLE}},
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
        agent_feedback home_widgets layout_command_approvals mcp_app_model_context pending_settle_scripts
        provider_auto_update_releases pull_request_files_viewed pull_request_review_guides task_folders
        effect_sql_migrations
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
    "toolFormerData": {**plain("tool name toolCallId status userDecision"), **whole("params rawArgs result error")},
    "toolResults": WHOLE,
    "images": plain("path uuid"),
}
_HEADER = plain("bubbleId type serverBubbleId createdAt startedAtMs completedAtMs")
_COMPOSER = {
    **plain(
        "_v composerId name subtitle text richText createdAt lastUpdatedAt status unifiedMode forceMode isAgentic "
        "isArchived createdOnBranch committedToBranch subComposerIds subagentComposerIds"
    ),
    "modelConfig": plain("modelName"),
    "subagentInfo": plain("parentComposerId"),
    "workspaceIdentifier": {"id": PLAIN, "uri": plain("fsPath")},
    "todos": plain("id content status"),
    "fullConversationHeadersOnly": _HEADER,
    "latestConversationSummary": {"lastBubbleId": PLAIN, "summary": {"summary": PLAIN}},
    # Older versions keep the messages inside this one value.
    "conversation": _BUBBLE,
    "conversationMap": {"*": _BUBBLE},
}

CURSOR_RULES = StoreRules(
    required=frozenset({"cursorDiskKV"}),
    tables={
        "cursorDiskKV": TableRule(
            frozenset({"key"}),
            # Not ``blobEncryptionKey`` and ``speculativeSummarizationEncryptionKey``, which composerData has too.
            {"value": {"composerData": _COMPOSER, "composerConvHeaders": _HEADER, "bubbleId": _BUBBLE}},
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
