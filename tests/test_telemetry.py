"""Verify the final payload sent to the telemetry client."""

import ast
import asyncio
import hashlib
import json
import re
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Reset module-level state before each test
import brainlayer.telemetry as telemetry_mod


@pytest.fixture(autouse=True)
def reset_telemetry_state():
    """Reset the lazy-init client state between tests."""
    telemetry_mod._client = None
    telemetry_mod._client_failed = False
    yield
    telemetry_mod._client = None
    telemetry_mod._client_failed = False


# ── Graceful Degradation ─────────────────────────────────────────────────────


class TestGracefulDegradation:
    def test_emit_returns_false_without_token(self, monkeypatch):
        monkeypatch.delenv("AXIOM_TOKEN", raising=False)
        from brainlayer.telemetry import emit

        result = emit("brainlayer-watcher", {"_type": "flush"})
        assert result is False

    def test_emit_many_returns_false_without_token(self, monkeypatch):
        monkeypatch.delenv("AXIOM_TOKEN", raising=False)
        from brainlayer.telemetry import emit_many

        result = emit_many("brainlayer-watcher", [{"_type": "flush"}])
        assert result is False

    def test_emit_many_empty_list_returns_true(self, monkeypatch):
        monkeypatch.delenv("AXIOM_TOKEN", raising=False)
        from brainlayer.telemetry import emit_many

        result = emit_many("brainlayer-watcher", [])
        assert result is True

    def test_startup_returns_false_without_token(self, monkeypatch):
        monkeypatch.delenv("AXIOM_TOKEN", raising=False)
        from brainlayer.telemetry import emit_watcher_startup

        result = emit_watcher_startup(sessions_watched=5, watcher_pid=1234)
        assert result is False


# ── Mocked Client Emission ───────────────────────────────────────────────────


class TestMockedEmission:
    @pytest.fixture
    def mock_client(self, monkeypatch):
        """Inject a mock Axiom client."""
        monkeypatch.setenv("AXIOM_TOKEN", "test-token")
        client = MagicMock()
        telemetry_mod._client = client
        return client

    def test_emit_calls_ingest(self, mock_client):
        from brainlayer.telemetry import emit

        result = emit("brainlayer-watcher", {"_type": "flush", "value": 42})
        assert result is True
        mock_client.ingest_events.assert_called_once()
        args = mock_client.ingest_events.call_args
        assert args.kwargs["dataset"] == "brainlayer-watcher"
        assert args.kwargs["events"][0]["_type"] == "flush"

    def test_emit_many_calls_ingest(self, mock_client):
        from brainlayer.telemetry import emit_many

        events = [{"_type": "flush"}, {"_type": "heartbeat"}]
        result = emit_many("brainlayer-watcher", events)
        assert result is True
        args = mock_client.ingest_events.call_args
        assert len(args.kwargs["events"]) == 2

    def test_unknown_dataset_stays_local(self, mock_client):
        assert not telemetry_mod.emit("Invented-77.et", {"_type": "flush"})
        mock_client.ingest_events.assert_not_called()

    def test_emit_handles_client_error(self, mock_client):
        mock_client.ingest_events.side_effect = RuntimeError("network error")
        from brainlayer.telemetry import emit

        result = emit("brainlayer-watcher", {"_type": "flush"})
        assert result is False  # Doesn't crash


# ── Watcher Helpers ──────────────────────────────────────────────────────────


class TestWatcherHelpers:
    @pytest.fixture
    def mock_client(self, monkeypatch):
        monkeypatch.setenv("AXIOM_TOKEN", "test-token")
        client = MagicMock()
        telemetry_mod._client = client
        return client

    def test_startup_event_shape(self, mock_client):
        from brainlayer.telemetry import emit_watcher_startup

        emit_watcher_startup(sessions_watched=10, watcher_pid=5678)
        event = mock_client.ingest_events.call_args.kwargs["events"][0]
        assert event["_type"] == "startup"
        assert event["sessions_watched"] == 10
        assert event["watcher_pid"] == 5678
        assert "hostname" in event

    def test_flush_event_shape(self, mock_client):
        from brainlayer.telemetry import emit_watcher_flush

        emit_watcher_flush(
            chunks_indexed=5,
            chunks_skipped=2,
            latency_ms=45.678,
            source_files=["/a.jsonl", "/b.jsonl"],
        )
        event = mock_client.ingest_events.call_args.kwargs["events"][0]
        assert event["_type"] == "flush"
        assert event["chunks_indexed"] == 5
        assert event["chunks_skipped"] == 2
        assert event["latency_ms"] == 45.68
        assert "source_files" not in event

    def test_error_event_shape(self, mock_client):
        from brainlayer.telemetry import emit_watcher_error

        try:
            raise ValueError("test error")
        except ValueError:
            emit_watcher_error("classify", "test error", file_path="/test.jsonl")

        event = mock_client.ingest_events.call_args.kwargs["events"][0]
        assert event["_type"] == "error"
        assert event["error_type"] == "classify"
        assert event["error_class"] == "ValueError"
        assert "message" not in event
        assert "file_path" not in event
        assert "traceback_snippet" not in event

    def test_heartbeat_event_shape(self, mock_client):
        from brainlayer.telemetry import emit_watcher_heartbeat

        emit_watcher_heartbeat(
            sessions_tracked=8,
            chunks_indexed_total=250,
            uptime_seconds=3600.5,
        )
        event = mock_client.ingest_events.call_args.kwargs["events"][0]
        assert event["_type"] == "heartbeat"
        assert event["sessions_tracked"] == 8
        assert event["chunks_indexed_total"] == 250
        assert event["uptime_seconds"] == 3600.5
        assert "watcher_pid" in event


MARK = "invented marker/"
CODE_MARK = "Invented-77.et"
HOST = MARK + "machine"
HOST_ID = hashlib.sha256(("brainlayer-telemetry:" + HOST).encode()).hexdigest()[:8]
HELPERS = {
    "emit_watcher_startup": ((3, 11), "startup"),
    "emit_watcher_heartbeat": ((2, 4, 9.0), "heartbeat"),
    "emit_watcher_flush": ((2, 1, 4.2, [MARK + "file.jsonl", CODE_MARK + ".jsonl"]), "flush"),
    "emit_watcher_error": ((MARK + "type", MARK + "message", CODE_MARK + ".jsonl"), "error"),
    "emit_enrichment_start": ((MARK + "mode", 2, 11), "start"),
    "emit_enrichment_complete": ((MARK + "mode", 9, 6, 2, 1, 8.0, 1), "complete"),
    "emit_enrichment_error": ((MARK + "mode", MARK + "chunk", MARK + "error"), "error"),
}


@pytest.fixture
def receiver(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(telemetry_mod, "_get_client", lambda: client)
    monkeypatch.setattr(
        telemetry_mod, "os", SimpleNamespace(uname=lambda: SimpleNamespace(nodename=HOST), getpid=lambda: 11)
    )
    yield client
    assert client.ingest_events.called
    for call in client.ingest_events.call_args_list:
        assert MARK not in json.dumps(call.kwargs)
        assert CODE_MARK not in json.dumps(call.kwargs)


@pytest.mark.parametrize("name", HELPERS)
def test_helper_payload(receiver, name):
    args, kind = HELPERS[name]
    try:
        raise ValueError(MARK + "traceback")
    except ValueError:
        assert getattr(telemetry_mod, name)(*args)
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event["_type"] == kind
    if kind in {"startup", "start"}:
        assert event["hostname"] == HOST_ID


def test_sender_inventory():
    """Require a payload case for each helper and each direct use, including executor callbacks."""
    assert {name for name in dir(telemetry_mod) if name.startswith("emit_")} == {*HELPERS, "emit_many"}
    module = Path(telemetry_mod.__file__)
    root = module.parents[2]
    senders = set()
    paths = chain.from_iterable((root / folder).rglob("*") for folder in ("src", "scripts", "hooks"))
    for path in paths:
        if not path.is_file() or path.is_symlink() or "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        if path != module:
            assert not re.search(r"\b(ingest_events|_get_client|axiom_py)\b", source), path
        if path.suffix != ".py" or "telemetry" not in source or "emit" not in source:
            continue
        tree = ast.parse(source)
        names = {"emit", "emit_many"} if path == module else set()
        modules = {"telemetry"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "telemetry":
                names.update(a.asname or a.name for a in node.names if a.name in {"emit", "emit_many"})
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules.update(a.asname for a in node.names if a.asname and a.name.split(".")[-1] == "telemetry")
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in parents:
            if (isinstance(node, ast.Name) and node.id in names) or (
                isinstance(node, ast.Attribute)
                and node.attr in {"emit", "emit_many"}
                and (
                    (isinstance(node.value, ast.Name) and node.value.id in modules)
                    or (isinstance(node.value, ast.Attribute) and node.value.attr == "telemetry")
                )
            ):
                while not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                    node = parents[node]
                senders.add((str(path.relative_to(root)), getattr(node, "name", "<module>")))
    assert senders - {("src/brainlayer/telemetry.py", "emit")} == {
        *(("src/brainlayer/telemetry.py", name) for name in HELPERS),
        ("src/brainlayer/alarm.py", "emit_telemetry"),
        ("src/brainlayer/health_check.py", "_emit_heal_event"),
        ("src/brainlayer/maintenance.py", "_emit_telemetry"),
        ("src/brainlayer/mcp/search_handler.py", "_report_kg_degrade"),
        ("src/brainlayer/watcher.py", "_handle_rewind"),
        ("src/brainlayer/watcher.py", "start"),
    }


def test_rewind_payload(receiver):
    from brainlayer.watcher import JSONLWatcher

    watcher = MagicMock()
    JSONLWatcher._handle_rewind(watcher, CODE_MARK + ".jsonl", 40, 2, 1)
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {"_type": "rewind_detected", "old_offset": 40, "new_offset": 2, "dropped_fields": 2}


def test_livelock_payload(receiver, monkeypatch):
    from brainlayer.watcher import JSONLWatcher

    monkeypatch.setenv("BRAINLAYER_WATCHER_LIVELOCK_ERROR_THRESHOLD", "0")
    watcher = MagicMock()
    watcher.watch_dir = MARK + "folder"
    watcher._stop.is_set.side_effect = [False, True]
    watcher.poll_once.side_effect = RuntimeError(MARK + "poll")
    JSONLWatcher.start(watcher)
    events = [call.kwargs["events"][0] for call in receiver.ingest_events.call_args_list]
    assert {"_type": "watcher_live_locked", "repeated_error_count": 1, "dropped_fields": 1} in events


def test_alarm_payload(receiver, monkeypatch):
    from brainlayer.alarm import build_alarm, emit_alarm

    monkeypatch.setattr("brainlayer.alarm._TELEMETRY_JOIN_TIMEOUT_S", 2)
    alarm = build_alarm(
        "write_zero", MARK + "message", {"component": "watcher", "active_entries": 4, "path": MARK + "file"}
    )
    assert emit_alarm(alarm)
    assert MARK in alarm.human_message()
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {
        "_type": "alarm",
        "code": "write_zero",
        "severity": "fatal",
        "exit_code": 1,
        "context": {"component": "watcher", "active_entries": 4},
        "dropped_fields": 2,
    }


@pytest.mark.parametrize(
    "kind", ["health_issue_detected", "lock_holder_wedge", "heal", "heal_backoff", "heal_escalation"]
)
def test_health_payload(receiver, kind):
    from brainlayer.health_check import _emit_heal_event

    local = {"_type": kind, "issue_code": "watch_unloaded", "message": MARK + "note", "lock_holder": {"command": MARK}}
    _emit_heal_event(local)
    assert local["message"] == MARK + "note"
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {"_type": kind, "issue_code": "watch_unloaded", "dropped_fields": 2}


def test_maintenance_payload(receiver):
    from brainlayer.maintenance import _emit_telemetry

    local = {"status": "completed", "mode": "light", "queue_after_files": 3, "warnings": [MARK], "actions": [MARK]}
    _emit_telemetry(local)
    assert local["warnings"] == [MARK]
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {"status": "completed", "mode": "light", "queue_after_files": 3, "dropped_fields": 2}


def test_search_payload(receiver, monkeypatch):
    from brainlayer.mcp import search_handler

    monkeypatch.setattr(search_handler, "os", SimpleNamespace(environ={"AXIOM_TOKEN": "invented"}))
    monkeypatch.setattr(search_handler.platform, "node", lambda: HOST)

    async def report():
        search_handler._report_kg_degrade(MARK + "reason")

    asyncio.run(report())
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event["mcp_host"] == HOST_ID
    assert event["_type"] == "kg_degraded"
    assert "timestamp" in event
    assert "reason" not in event


def test_unknown_fields_and_invalid_values(receiver):
    local = {"_type": "flush", MARK + "key": MARK + "text", "project": CODE_MARK, "error": "Message"}
    assert telemetry_mod.emit("brainlayer-watcher", local)
    assert receiver.ingest_events.call_args.kwargs["events"] == [{"_type": "flush", "dropped_fields": 3}]
    assert len(local) == 4
    invalid = {
        "_type": MARK,
        "code": "a" * 81,
        "severity": "not valid",
        "component": "a/b",
        "error_type": "שלום",
        "timestamp": "Project",
        "queue_count": "42",
        "latency_ms": float("inf"),
        "dropped_fields": 123,
        "version": "Person",
        "context": {"context": {"code": MARK}, "queue_count": True},
    }
    valid = {
        "_type": "alarm",
        "code": "INDEX_RUNTIME_EXCEEDED",
        "component": "watcher",
        "error_type": "ValueError",
        "queue_count": 2,
        "version": "1.6.41",
        "reason": "embedding_or_model",
    }
    assert telemetry_mod.emit_many("brainlayer-watcher", [invalid, valid])
    events = receiver.ingest_events.call_args.kwargs["events"]
    assert events == [{"context": {}, "dropped_fields": 12}, {**valid, "dropped_fields": 0}]


def test_batch_client_failure_is_nonfatal(receiver):
    receiver.ingest_events.side_effect = RuntimeError("offline")
    assert telemetry_mod.emit_many("brainlayer-watcher", [{"message": MARK}]) is False


@pytest.mark.parametrize("stage", ["parse", "embed_and_upsert"])
@pytest.mark.parametrize("length", [24, 70])
def test_watchdog_reports_only_stage(receiver, monkeypatch, capsys, stage, length):
    from brainlayer.index_watchdog import IndexWatchdog

    monkeypatch.setattr("brainlayer.alarm._TELEMETRY_JOIN_TIMEOUT_S", 2)
    filename = CODE_MARK.ljust(length - 6, "x") + ".jsonl"
    assert len(filename) == length
    phase = f"{stage}:{filename}"
    watchdog = IndexWatchdog(started_at=0, max_runtime_s=1)
    watchdog.set_phase(phase)
    watchdog._heartbeat()
    assert watchdog._emit_cap_alarm(force_failure=True)
    assert phase in capsys.readouterr().err
    assert watchdog.context()["phase"] == phase
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event["code"] == "INDEX_RUNTIME_EXCEEDED"
    assert event["context"]["phase"] == stage


def test_code_fields_reject_names(receiver):
    fields = dict.fromkeys(
        (
            "_type",
            "code",
            "severity",
            "component",
            "error_type",
            "error_class",
            "issue_code",
            "mode",
            "status",
            "backup_status",
            "label",
            "action",
            "reason",
            "process_state",
        ),
        CODE_MARK,
    )
    context = dict.fromkeys(
        (
            "component",
            "error_type",
            "error_class",
            "phase",
            "emission_reason",
            "drain_label",
            "label",
            "job",
            "drift_status",
        ),
        CODE_MARK,
    )
    assert telemetry_mod.emit("brainlayer-alarms", {**fields, "context": context})
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {"dropped_fields": len(fields) + len(context), "context": {}}


def test_operational_codes_and_nested_counts(receiver):
    events = [
        {"store_roundtrip": {"ok": False, "reason": CODE_MARK}, "status": "completed"},
        {"context": {"job": "backup-snapshot", "drift_status": "diverged", "phase": "close_store"}},
        {"lock_holder": {"pid": 28, "held_ticks": 5, "command": CODE_MARK, "db_path": MARK}, "process_state": "U+"},
        {"action": "kickstart:" + CODE_MARK, "issue_code": "job_alert_" + CODE_MARK},
    ]
    assert telemetry_mod.emit_many("brainlayer-watcher", events)
    assert receiver.ingest_events.call_args.kwargs["events"] == [
        {"store_roundtrip": {"ok": False}, "status": "completed", "dropped_fields": 1},
        {"context": events[1]["context"], "dropped_fields": 0},
        {"lock_holder": {"pid": 28, "held_ticks": 5}, "process_state": "U+", "dropped_fields": 2},
        {"action": "kickstart", "issue_code": "job_alert", "dropped_fields": 0},
    ]


@pytest.mark.parametrize("bad", [None, {"hostname": "\ud800"}, 1])
def test_bad_event_keeps_neighbors(monkeypatch, bad):
    client = MagicMock()
    monkeypatch.setattr(telemetry_mod, "_get_client", lambda: client)
    batch = [{"_type": "startup"}, bad, {"_type": "heartbeat"}]
    assert telemetry_mod.emit_many("brainlayer-watcher", batch)
    assert client.ingest_events.call_args.kwargs["events"] == [
        {"_type": "startup", "dropped_fields": 0, "dropped_events": 1},
        {"_type": "heartbeat", "dropped_fields": 0},
    ]


@pytest.mark.parametrize("events", [3, 0, [None], iter([None])])
def test_invalid_batch_is_nonfatal(monkeypatch, events):
    client = MagicMock()
    monkeypatch.setattr(telemetry_mod, "_get_client", lambda: client)
    assert telemetry_mod.emit_many("brainlayer-watcher", events) is False
    client.ingest_events.assert_not_called()


def test_generator_client_failure_is_nonfatal(receiver):
    receiver.ingest_events.side_effect = RuntimeError("offline")
    assert telemetry_mod.emit_many("brainlayer-watcher", iter([{"_type": "flush"}])) is False


def test_partial_generator_counts_omissions_once(receiver):
    def interrupted():
        yield None
        yield {"_type": "heartbeat"}
        raise ValueError(MARK)

    assert telemetry_mod.emit_many("brainlayer-watcher", interrupted())
    (event,) = receiver.ingest_events.call_args.kwargs["events"]
    assert event == {"_type": "heartbeat", "dropped_fields": 0, "dropped_events": 2}


def test_index_stages(receiver):
    stages = [
        "starting",
        "discover",
        "open_store",
        "close_store",
        "parse",
        "embed_and_upsert",
        "model_load",
        "encode",
        "writer_admission",
        "write",
        "checkpoint",
        "publish_backlog",
    ]
    events = [{"context": {"phase": stage + ":" + CODE_MARK}} for stage in stages]
    events.append({"context": {"phase": CODE_MARK + ":parse"}})
    assert telemetry_mod.emit_many("brainlayer-alarms", events)
    payloads = receiver.ingest_events.call_args.kwargs["events"]
    assert payloads[:-1] == [{"context": {"phase": stage}, "dropped_fields": 0} for stage in stages]
    assert payloads[-1] == {"context": {}, "dropped_fields": 1}
