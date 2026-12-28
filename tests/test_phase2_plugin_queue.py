"""Phase 2 plugin queue and hook helper tests."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = REPO_ROOT / "extensions" / "brainlayer-plugin"
QUEUE_FLUSHER_PATH = PLUGIN_ROOT / "scripts" / "queue-flusher.py"
HOOK_HELPER_PATH = PLUGIN_ROOT / "scripts" / "brainbar-hook.py"


def _load_module(path: Path, name: str):
    assert path.exists(), f"expected file to exist: {path}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _process_writer(index: int, queue_path: str) -> None:
    flusher = _load_module(QUEUE_FLUSHER_PATH, f"queue_flusher_process_{index}")
    flusher.append_queue_event(Path(queue_path), {"hook_event": "PostToolUse", "index": index})


def test_append_queue_event_writes_one_json_line(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"

    flusher.append_queue_event(queue_path, {"hook_event": "PostToolUse", "tool_name": "Read"})

    lines = queue_path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["tool_name"] == "Read"


def test_append_queue_event_is_safe_under_concurrent_writers(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"

    threads = [
        threading.Thread(
            target=flusher.append_queue_event,
            args=(queue_path, {"hook_event": "PostToolUse", "index": index}),
        )
        for index in range(100)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    rows = [json.loads(line) for line in queue_path.read_text().splitlines()]
    assert len(rows) == 100
    assert {row["index"] for row in rows} == set(range(100))


def test_append_queue_event_is_safe_under_concurrent_process_writers(tmp_path):
    queue_path = tmp_path / ".memory-queue.jsonl"
    ctx = multiprocessing.get_context("fork")
    processes = [ctx.Process(target=_process_writer, args=(index, str(queue_path))) for index in range(100)]

    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0

    rows = [json.loads(line) for line in queue_path.read_text().splitlines()]
    assert len(rows) == 100
    assert {row["index"] for row in rows} == set(range(100))


def test_flush_queue_batches_and_clears_file_on_success(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"
    sent_batches: list[list[dict]] = []

    for index in range(3):
        flusher.append_queue_event(queue_path, {"hook_event": "PostToolUse", "index": index})

    flushed = flusher.flush_queue(queue_path, sent_batches.append, batch_size=2)

    assert flushed == 3
    assert sent_batches == [
        [
            {"hook_event": "PostToolUse", "index": 0},
            {"hook_event": "PostToolUse", "index": 1},
        ],
        [{"hook_event": "PostToolUse", "index": 2}],
    ]
    assert queue_path.read_text() == ""


def test_flush_queue_keeps_events_when_sender_fails(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"
    flusher.append_queue_event(queue_path, {"hook_event": "PostToolUse", "index": 1})

    def failing_sender(_batch):
        raise RuntimeError("socket unavailable")

    flushed = flusher.flush_queue(queue_path, failing_sender)

    assert flushed == 0
    rows = [json.loads(line) for line in queue_path.read_text().splitlines()]
    assert rows == [{"hook_event": "PostToolUse", "index": 1}]


def test_handle_session_start_returns_additional_context_json():
    hook_helper = _load_module(HOOK_HELPER_PATH, "brainbar_hook")
    observed_calls = []

    output = hook_helper.handle_session_start(
        {"session_id": "sess-123", "cwd": "/tmp/project"},
        invoke_tool=lambda tool, arguments: (
            observed_calls.append((tool, arguments))
            or {
                "tool": tool,
                "arguments": arguments,
                "summary": "Recent work: decay batch benchmark 2.47s",
            }
        ),
    )

    assert output["additionalContext"].startswith("Recent work:")
    assert observed_calls == [("brain_recall", {"mode": "context", "session_id": "sess-123"})]


def test_handle_session_start_returns_empty_context_when_invoke_tool_fails():
    hook_helper = _load_module(HOOK_HELPER_PATH, "brainbar_hook")

    output = hook_helper.handle_session_start(
        {"session_id": "sess-123", "cwd": "/tmp/project"},
        invoke_tool=lambda tool, arguments: (_ for _ in ()).throw(RuntimeError("socket unavailable")),
    )

    assert output == {}


def test_build_queue_event_for_failure_marks_error_importance():
    hook_helper = _load_module(HOOK_HELPER_PATH, "brainbar_hook")

    event = hook_helper.build_queue_event(
        "PostToolUseFailure",
        {
            "session_id": "sess-123",
            "cwd": "/tmp/project",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest"},
            "tool_response": {"error": "exit 1"},
        },
    )

    assert event["importance"] == 8
    assert "error" in event["tags"]
    assert event["tool_name"] == "Bash"


def test_handle_stop_flushes_queue_and_triggers_brain_sleep(tmp_path):
    hook_helper = _load_module(HOOK_HELPER_PATH, "brainbar_hook")
    queue_path = tmp_path / ".memory-queue.jsonl"
    queue_path.write_text('{"hook_event":"PostToolUse","tool_name":"Read"}\n')
    observed_calls: list[tuple[str, dict]] = []

    output = hook_helper.handle_stop(
        {"session_id": "sess-123", "cwd": "/tmp/project"},
        queue_path=queue_path,
        flush_queue_fn=lambda path: 1,
        invoke_tool=lambda tool, arguments: observed_calls.append((tool, arguments)) or {"ok": True},
    )

    assert observed_calls == [("brain_sleep", {"mode": "plugin-stop", "session_id": "sess-123", "cwd": "/tmp/project"})]
    assert "queued 1 memory events" in output["systemMessage"].lower()


def test_handle_stop_does_not_crash_when_brain_sleep_is_unavailable(tmp_path):
    hook_helper = _load_module(HOOK_HELPER_PATH, "brainbar_hook")
    queue_path = tmp_path / ".memory-queue.jsonl"
    queue_path.write_text('{"hook_event":"PostToolUse","tool_name":"Read"}\n')

    def missing_sleep(_tool, _arguments):
        raise RuntimeError("Unknown tool: brain_sleep")

    output = hook_helper.handle_stop(
        {"session_id": "sess-123", "cwd": "/tmp/project"},
        queue_path=queue_path,
        flush_queue_fn=lambda path: 1,
        invoke_tool=missing_sleep,
    )

    assert "queued 1 memory events" in output["systemMessage"].lower()
    assert "brain_sleep unavailable" in output["systemMessage"].lower()


def test_flush_queue_keeps_only_unsent_events_after_partial_failure(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"

    for index in range(3):
        flusher.append_queue_event(queue_path, {"hook_event": "PostToolUse", "index": index})

    seen_batches: list[list[dict]] = []

    def sender(batch):
        seen_batches.append(batch)
        if batch[-1]["index"] == 2:
            raise RuntimeError("second batch failed")

    flushed = flusher.flush_queue(queue_path, sender, batch_size=2)

    assert flushed == 2
    assert seen_batches == [
        [
            {"hook_event": "PostToolUse", "index": 0},
            {"hook_event": "PostToolUse", "index": 1},
        ],
        [{"hook_event": "PostToolUse", "index": 2}],
    ]
    rows = [json.loads(line) for line in queue_path.read_text().splitlines()]
    assert rows == [{"hook_event": "PostToolUse", "index": 2}]


def _flush_with_brainbar_reply(tmp_path, monkeypatch, name, reply):
    hook = _load_module(HOOK_HELPER_PATH, f"brainbar_hook_{name}")
    flusher = _load_module(QUEUE_FLUSHER_PATH, f"queue_flusher_{name}")
    queue_path = tmp_path / ".memory-queue.jsonl"
    event = {"hook_event": "PostToolUse", "tool_name": "Bash", "importance": 5}
    flusher.append_queue_event(queue_path, event)
    monkeypatch.setattr(hook, "call_mcp_tool", lambda _name, _arguments: reply)
    flushed = flusher.flush_queue(queue_path, hook._send_queue_batch_to_brainbar)
    rows = [json.loads(line) for line in queue_path.read_text().splitlines()]
    return flushed, rows, event


def test_flush_keeps_events_when_brainbar_rejects_store(tmp_path, monkeypatch):
    rejected = {"isError": True, "content": [{"type": "text", "text": "ERROR: nothing stored"}]}
    flushed, rows, event = _flush_with_brainbar_reply(tmp_path, monkeypatch, "rejects", rejected)

    assert flushed == 0
    assert rows == [event]


def test_flush_clears_events_when_brainbar_accepts_store(tmp_path, monkeypatch):
    accepted = {"content": [{"type": "text", "text": "Stored abc"}]}
    flushed, rows, _event = _flush_with_brainbar_reply(tmp_path, monkeypatch, "accepts", accepted)

    assert flushed == 1
    assert rows == []


def test_stop_shows_package_update_once_per_session_across_processes(tmp_path):
    import os
    import subprocess
    import sys

    queue = tmp_path / "events.jsonl"
    note = {"tool_name": "fixture", "session_id": "one"}
    queue.write_text(json.dumps(note) + "\n")

    def stop(session):
        # Isolated interpreter without site packages models a plugin ahead of the package.
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(HOOK_HELPER_PATH), "session-stop"],
            env={**os.environ, "BRAINLAYER_PLUGIN_QUEUE": str(queue), "CLAUDE_PLUGIN_ROOT": str(PLUGIN_ROOT)},
            input=json.dumps({"session_id": session}),
            text=True,
            capture_output=True,
            check=True,
            timeout=5,
        )
        assert json.loads(queue.read_text()) == note
        return json.loads(result.stdout)["systemMessage"]

    hint = "Update the BrainLayer package."
    assert [stop(session).count(hint) for session in ("one", "one", "two", "one", "two")] == [1, 0, 1, 0, 0]
