"""Phase 2 plugin queue and hook helper tests."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import multiprocessing
import os
import stat
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests._clock import patch_clock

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


def test_first_flush_preserves_concurrent_post_tool_use(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / ".memory-queue.jsonl"
    writer = multiprocessing.get_context("spawn").Process(target=_process_writer, args=(1, str(queue_path)))

    class StopQueuePath(type(queue_path)):
        def open(self, *args, **kwargs):
            # Finish the append just before Stop's first open, after any absence check.
            if writer.pid is None:
                writer.start()
                writer.join(timeout=5)
                if writer.is_alive():
                    writer.terminate()
                    writer.join(timeout=1)
                    raise AssertionError("PostToolUse append timed out")
                assert writer.exitcode == 0
            return super().open(*args, **kwargs)

    delivered = []
    flushed = flusher.flush_queue(StopQueuePath(queue_path), delivered.extend)

    assert flushed == len(delivered)
    assert delivered + flusher.read_queue_events(queue_path) == [{"hook_event": "PostToolUse", "index": 1}]


def test_first_flush_creates_empty_queue(tmp_path):
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher")
    queue_path = tmp_path / "new" / ".memory-queue.jsonl"
    delivered = []
    assert flusher.flush_queue(queue_path, delivered.append) == 0
    assert delivered == []
    assert queue_path.read_bytes() == b""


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
    lines = queue_path.read_text().splitlines()
    assert len(lines) == 3 and not lines[0].strip() and not lines[1].strip()
    assert json.loads(lines[2]) == {"hook_event": "PostToolUse", "index": 2}


@pytest.mark.parametrize("route", ["stop", "cli"])
@pytest.mark.parametrize("failure", ["rejection", "exception"])
def test_plugin_flush_retries_from_first_failure(tmp_path, monkeypatch, capsys, route, failure):
    hook = _load_module(HOOK_HELPER_PATH, "brainbar_hook_retry")
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_flusher_retry")
    queue = tmp_path / "queue.jsonl"
    events = [{"tool_name": name} for name in "ABC"]
    for event in events:
        flusher.append_queue_event(queue, event)

    calls = []

    def receive(name, arguments):
        assert name == "brain_store"
        tool = json.loads(arguments["content"])["tool_name"]
        calls.append(tool)
        if tool == "B" and calls.count("B") <= 2:
            if failure == "exception":
                raise RuntimeError("receiver unavailable")
            return {"isError": True}
        return {"isError": False}

    monkeypatch.setattr(hook, "call_mcp_tool", receive)
    monkeypatch.setattr(hook, "_queue_module", lambda: flusher)
    if route == "cli":
        # Supply the already isolated sender instead of loading a fresh socket client.
        loader = Mock(spec=["create_module", "exec_module"])
        loader.create_module.return_value = hook
        spec = importlib.util.spec_from_loader("brainbar_hook", loader, is_package=False)
        monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda name, path: spec)
        monkeypatch.setattr(sys, "argv", ["queue-flusher.py", "flush", str(queue)])

    attempts = []
    for _ in range(3):
        if route == "stop":
            result = hook.handle_stop({}, queue_path=queue, invoke_tool=lambda *_: None)
            count = int(result["systemMessage"].split()[2])
        else:
            assert flusher.main() == 0
            count = int(capsys.readouterr().out)
        attempts.append((count, flusher.read_queue_events(queue)))

    assert calls == ["A", "B", "B", "B", "C"], (calls, attempts)
    assert attempts == [(1, events[1:]), (0, events[1:]), (2, [])]


@pytest.fixture
def stop_queue(tmp_path, monkeypatch):
    hook = _load_module(HOOK_HELPER_PATH, "hook_progress")
    flusher = _load_module(QUEUE_FLUSHER_PATH, "queue_progress")
    queue = tmp_path / "events"
    monkeypatch.setattr(hook, "_queue_module", lambda: flusher)
    calls = []
    now = [0.0]
    patch_clock(monkeypatch, hook, monotonic=lambda: now[0])

    def stop():
        return hook.handle_stop({}, queue_path=queue, invoke_tool=lambda *_: None)["systemMessage"]

    def receive(name, arguments):
        calls.append(json.loads(arguments["content"])["tool_name"])
        return {}

    monkeypatch.setattr(hook, "call_mcp_tool", receive)
    return hook, flusher, queue, stop, calls, now


def test_stop_progress_interruption(stop_queue, monkeypatch):
    hook, flusher, queue, stop, calls, _ = stop_queue
    for tool in "ABCD":
        flusher.append_queue_event(queue, {"tool_name": tool})
    receive = hook.call_mcp_tool

    def interrupt(*args):
        reply = receive(*args)
        if calls[-1] == "C":
            raise KeyboardInterrupt
        return reply

    monkeypatch.setattr(hook, "call_mcp_tool", interrupt)
    with pytest.raises(KeyboardInterrupt):
        stop()
    monkeypatch.setattr(hook, "call_mcp_tool", receive)
    stop()
    assert calls == list("ABCCD")
    assert queue.read_bytes() == b""


@pytest.mark.parametrize("busy", [True, False])
def test_stop_progress_budget(stop_queue, monkeypatch, busy):
    hook, flusher, queue, stop, calls, now = stop_queue
    for tool in "ABC":
        flusher.append_queue_event(queue, {"tool_name": tool})
    receive = hook.call_mcp_tool

    def slow(*args):
        now[0] += 2
        return receive(*args)

    def contend(fd, operation):
        if operation & fcntl.LOCK_EX:
            now[0] += 3 if busy else 1
            if busy and operation & fcntl.LOCK_NB:
                raise BlockingIOError
        fcntl.flock(fd, operation)

    monkeypatch.setattr(hook, "call_mcp_tool", slow)
    monkeypatch.setattr(flusher, "fcntl", SimpleNamespace(**(vars(fcntl) | {"flock": contend})))
    stop()
    assert calls == ([] if busy else ["A"])
    assert [e["tool_name"] for e in flusher.read_queue_events(queue)] == list("ABC" if busy else "BC")


def test_stop_progress_writer_open_before_partial_flush(stop_queue, monkeypatch):
    hook, flusher, queue, stop, calls, _ = stop_queue
    for tool in "AB":
        flusher.append_queue_event(queue, {"tool_name": tool})
    receive = hook.call_mcp_tool
    monkeypatch.setattr(hook, "call_mcp_tool", lambda *args: receive(*args) or {"isError": calls[-1] == "B"})

    class WriterPath(type(queue)):
        def open(self, *args, **kwargs):
            handle = super().open(*args, **kwargs)
            if not calls:
                stop()
            return handle

    flusher.append_queue_event(WriterPath(queue), {"tool_name": "C"})
    assert calls == ["A", "B"]
    assert [e["tool_name"] for e in flusher.read_queue_events(queue)] == ["B", "C"]


def test_stop_progress_quarantine(stop_queue):
    _, flusher, queue, stop, calls, _ = stop_queue
    bad = b'\xff\x80\n{broken\n[]\nnull\n{"importance":NaN}\n'
    queue.write_bytes(b'{"tool_name":"A"}\n' + bad + b'{"tool_name":"B"}\n')
    message = stop()
    assert "queued 2" in message and "quarantined 5" in message and "broken" not in message
    assert calls == ["A", "B"]
    aside = queue.with_name("events.quarantine")
    assert aside.stat().st_mode & 0o777 == 0o600
    assert aside.read_bytes() == bad
    assert "quarantined" not in stop()
    assert aside.read_bytes() == bad
    assert flusher.read_queue_events(queue) == []


@pytest.mark.parametrize("route", ["stop", "cli"])
def test_permanent_store_rejection_quarantines_only_that_record(stop_queue, monkeypatch, capsys, route):
    hook, flusher, queue, stop, calls, _ = stop_queue
    rejected = b'  {"tool_name": "Read", "tool_response": "private result"}\n'
    queue.write_bytes(rejected + b'{"tool_name":"Edit"}\n{"tool_name":"Write"}\n{"tool_name":"Last"}\n')
    receive = hook.call_mcp_tool

    def send(*args):
        receive(*args)
        if calls[-1] == "Read":
            text = "✖ REJECTED: Schema validation error: arguments.content length 200073 exceeds maxLength 200000"
        elif calls[-1] == "Write":
            text = "✖ ERROR: queue busy. Retry once."
        else:
            return {"status": "STORED"}
        return {"isError": True, "content": [{"type": "text", "text": text}]}

    monkeypatch.setattr(hook, "call_mcp_tool", send)
    if route == "cli":
        loader = Mock(spec=["create_module", "exec_module"])
        loader.create_module.return_value = hook
        spec = importlib.util.spec_from_loader("brainbar_hook", loader, is_package=False)
        monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda name, path: spec)
        monkeypatch.setattr(sys, "argv", ["queue-flusher.py", "flush", str(queue)])
        assert flusher.main() == 0
        captured = capsys.readouterr()
        message = captured.err
        count = int(captured.out)
    else:
        message = stop()
        count = int(message.split()[2])
    assert calls == ["Read", "Edit", "Write"]
    assert count == 1
    aside = queue.with_name("events.quarantine")
    assert aside.read_bytes() == rejected and aside.stat().st_mode & 0o777 == 0o600
    assert str(aside) in message and "private result" not in message and "quarantined 1" in message
    assert flusher.read_queue_events(queue) == [{"tool_name": "Write"}, {"tool_name": "Last"}]
    monkeypatch.setattr(hook, "call_mcp_tool", receive)
    assert "queued 2" in stop()
    assert calls == ["Read", "Edit", "Write", "Write", "Last"]
    assert aside.read_bytes() == rejected


def test_rejected_record_stays_queued_if_quarantine_fails(stop_queue, monkeypatch):
    hook, flusher, queue, stop, _, _ = stop_queue
    flusher.append_queue_event(queue, {"tool_name": "Read"})
    queue.with_name("events.quarantine").mkdir()
    rejected = {"isError": True, "content": [{"type": "text", "text": "✖ REJECTED: invalid input"}]}
    monkeypatch.setattr(hook, "call_mcp_tool", lambda *_: rejected)
    with pytest.raises(OSError):
        stop()
    assert flusher.read_queue_events(queue) == [{"tool_name": "Read"}]


def test_quarantine_directory_sync_failure_keeps_record(stop_queue, monkeypatch):
    _, _, queue, stop, _, _ = stop_queue
    queue.write_bytes(b"broken\n")
    sync = os.fsync

    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory sync failed")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_directory)
    for _ in range(2):
        with pytest.raises(OSError, match="directory sync failed"):
            stop()
        assert queue.read_bytes() == b"broken\n"
        assert queue.with_name("events.quarantine").read_bytes().startswith(b"broken\n")


def test_stop_progress_quarantine_failure(stop_queue):
    _, _, queue, stop, calls, _ = stop_queue
    tail = b'broken\n{"tool_name":"B"}\n'
    queue.write_bytes(b'{"tool_name":"A"}\n' + tail)
    queue.with_name("events.quarantine").mkdir()
    with pytest.raises(OSError):
        stop()
    assert queue.read_bytes().endswith(tail)
    assert calls == ["A"]


def test_stop_progress_late_reply(stop_queue, monkeypatch):
    hook, flusher, queue, stop, calls, now = stop_queue
    for tool in "ABCD":
        flusher.append_queue_event(queue, {"tool_name": tool})
    receive = hook.call_mcp_tool

    def late(*args):
        now[0] += 4
        return receive(*args)

    monkeypatch.setattr(hook, "call_mcp_tool", late)
    assert "queued 1" in stop()
    assert [e["tool_name"] for e in flusher.read_queue_events(queue)] == list("BCD")
    monkeypatch.setattr(hook, "call_mcp_tool", receive)
    assert "queued 3" in stop()
    assert calls == list("ABCD")


@pytest.mark.parametrize("actor", ["append", "flush"])
def test_stop_progress_legacy_queue_handle(stop_queue, monkeypatch, actor):
    hook, flusher, queue, stop, calls, _ = stop_queue
    for tool in "ABCD":
        flusher.append_queue_event(queue, {"tool_name": tool})
    receive = hook.call_mcp_tool
    opened = []

    def reject_b(*args):
        receive(*args)
        if calls[-1] == "B":
            # The old copy opens during Stop, then takes only flock after Stop returns.
            opened.append(queue.open("a+" if actor == "append" else "r+", encoding="utf-8"))
            return {"isError": True}
        return {}

    with monkeypatch.context() as patch:
        patch.setattr(hook, "call_mcp_tool", reject_b)
        stop()
    with opened[0] as legacy:
        fcntl.flock(legacy, fcntl.LOCK_EX)
        if actor == "append":
            legacy.write('{"tool_name":"X"}\n')
        else:
            calls.extend(json.loads(line)["tool_name"] for line in legacy if line.strip())
            legacy.seek(0)
            legacy.truncate()
        linked = queue.stat().st_ino == os.fstat(legacy.fileno()).st_ino
    stop()
    assert "".join(calls[2:]) == ("BCDX" if actor == "append" else "BCD")
    assert linked
    assert calls[:2] == ["A", "B"]
    assert queue.read_bytes() == b""


def test_stop_progress_no_replacement_or_tail_move(stop_queue, monkeypatch):
    hook, flusher, queue, stop, calls, _ = stop_queue
    for tool in "AB":
        flusher.append_queue_event(queue, {"tool_name": tool})
    original = queue.read_bytes()
    receive = hook.call_mcp_tool
    with monkeypatch.context() as patch:
        patch.setattr(hook, "call_mcp_tool", lambda *args: receive(*args) or {"isError": calls[-1] == "B"})
        replace = Mock(side_effect=OSError)
        patch.setattr(flusher, "os", SimpleNamespace(**(vars(flusher.os) | {"replace": replace})))
        stop()
        replace.assert_not_called()
    first, tail = original.split(b"\n", 1)
    assert queue.read_bytes() == b" " * len(first) + b"\n" + tail
    assert flusher.read_queue_events(queue) == [{"tool_name": "B"}]
    stop()
    assert calls == list("ABB")


def test_stop_progress_held_lock(stop_queue, monkeypatch):
    _, flusher, queue, stop, calls, now = stop_queue
    flusher.append_queue_event(queue, {"tool_name": "A"})

    def advance(delay):
        now[0] += delay
        assert now[0] <= 3

    patch_clock(monkeypatch, flusher, sleep=advance)
    with queue.open("rb") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        assert "queued 0" in stop()
    assert now[0] == 3 and not calls
    assert "queued 1" in stop()
    assert calls == ["A"]


def test_stop_progress_manual_count(stop_queue, monkeypatch, capsys):
    hook, flusher, queue, _, calls, _ = stop_queue
    queue.write_bytes(b'   \n \n{"tool_name":"A"}\ninvalid\n{"tool_name":"B"}\n')
    loader = Mock(spec=["create_module", "exec_module"])
    loader.create_module.return_value = hook
    spec = importlib.util.spec_from_loader("brainbar_hook", loader, is_package=False)
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda name, path: spec)
    monkeypatch.setattr(sys, "argv", ["queue-flusher.py", "flush", str(queue)])
    assert flusher.main() == 0
    captured = capsys.readouterr()
    assert captured.out == "2\n"
    assert captured.err == "quarantined 1 queue records\n"
    assert calls == list("AB")
    assert queue.stat().st_size == 0


@pytest.mark.parametrize("extra", [0, 1])
def test_stop_progress_prefix_notice(stop_queue, monkeypatch, extra):
    _, flusher, queue, stop, _, _ = stop_queue
    size = 64 * 1024 * 1024 + extra

    def partial(path, sender, *, stats, **kwargs):
        stats["blank_bytes"] = size
        return 1

    monkeypatch.setattr(flusher, "flush_queue", partial)
    queue.write_bytes(b"private-invented-content")
    message = stop()
    assert message.splitlines()[1:] == ([f"Queue blank prefix: {size} bytes."] if extra else [])
    assert "private-invented-content" not in message


def test_stop_progress_block_boundary(stop_queue):
    _, flusher, queue, stop, calls, _ = stop_queue
    prefix = b" " * (1024 * 1024 - 3) + b"\n"
    damaged = b"   broken\n"
    queue.write_bytes(prefix + damaged + b'{"tool_name":"B"}\n')
    assert "quarantined 1" in stop()
    assert queue.with_name("events.quarantine").read_bytes() == damaged
    assert calls == ["B"]
    assert queue.stat().st_size == 0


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
