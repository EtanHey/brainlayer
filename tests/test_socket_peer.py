"""Local clients exchange invented requests with a private Unix listener."""

import asyncio
import io
import json
import os
import select
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import backup_daily, embed_service, health_check, mcp_stdio_bridge, socket_hygiene, supervisor_adapters
from brainlayer.mcp import search_handler
from scripts.sprint_gate import MCPClient
from tests.test_phase2_plugin_queue import HOOK_HELPER_PATH, _load_module
from tests.test_stability_health_check import _make_db, _ok_canary

ROOT = Path(__file__).resolve().parents[1]
OTHER = os.getuid() + 1


@pytest.fixture(params=["other", "error"])
def rejected(monkeypatch, request):
    def lookup(_sock):
        if request.param == "error":
            raise OSError("private error detail")
        return OTHER

    monkeypatch.setattr(socket_hygiene, "peer_uid", lookup, raising=False)
    if hasattr(supervisor_adapters, "peer_uid"):
        monkeypatch.setattr(supervisor_adapters, "peer_uid", lookup)
    return "unknown" if request.param == "error" else str(OTHER)


@contextmanager
def listener(reply, *, count=1, timeout=2, wait_for_close=False):
    # Darwin's sockaddr_un is shorter than a normal worktree pytest path.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory, socket.socket(socket.AF_UNIX) as server:
        path = Path(directory) / "peer.sock"
        server.bind(str(path))
        path.chmod(0o600)
        server.listen()
        server.settimeout(timeout)
        received = []

        def serve():
            for _ in range(count):
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    return
                with conn, conn.makefile("rb") as reader:
                    conn.settimeout(timeout)
                    first = reader.readline()
                    received.append(first)
                    if not first:
                        continue
                    if first.startswith(b"Content-Length:"):
                        for i in (1, None, 2):
                            header = first if i == 1 else reader.readline()
                            length = int(header.split(b":")[1])
                            assert reader.readline() == b"\r\n"
                            assert json.loads(reader.read(length)).get("id") == i
                            if i:
                                data = json.dumps({"id": i, "result": {}}).encode()
                                conn.sendall(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
                    else:
                        conn.sendall(json.dumps(reply).encode() + b"\n")
                        if wait_for_close:
                            assert reader.read(1) == b""

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        try:
            yield path, received
        finally:
            worker.join(timeout + 2)
            assert not worker.is_alive()


def check_refusal(path, received, rejected, caplog):
    assert received == [b""]
    assert [r.message for r in caplog.records if r.name == socket_hygiene.__name__] == [
        f"Socket peer refused path={str(path)!r} uid={os.getuid()} peer_uid={rejected}"
    ]


def sprint(path):
    client = MCPClient(str(path), 2)
    try:
        return client.request("ping")
    finally:
        client.close()


@pytest.mark.parametrize("client", ["backup", "embed", "sprint", "supervisor", "adapter"])
def test_refuses_before_request(client, rejected, caplog, monkeypatch):
    with listener({"ok": True, "components": {}, "id": 1, "result": {}}) as (path, received):
        if client == "backup":
            with pytest.raises(PermissionError):
                backup_daily._send_brainbar_json_request(path, {"method": "initialize"}, 2)
        elif client == "embed":
            with pytest.raises(embed_service.EmbedServiceUnavailable, match="connect"):
                embed_service.EmbedServiceClient(path).request({"method": "embed_query"})
        elif client == "sprint":
            with pytest.raises(PermissionError):
                sprint(path)
        elif client == "supervisor":
            with pytest.raises(PermissionError):
                supervisor_adapters.SupervisorCommands(path, None).request()
        else:
            monkeypatch.setattr(sys, "path", sys.path.copy())
            adapter = _load_module(ROOT / "brain-bar/Scripts/brainbar_stdio_adapter.py", "adapter")
            monkeypatch.setenv("BRAINLAYER_DISABLE_PARENT_DEATH_WATCH", "1")
            monkeypatch.setattr(sys, "argv", ["adapter", "--socket", str(path)])
            r, w = os.pipe()
            os.write(w, b"ping\n")
            os.close(w)
            with os.fdopen(r, "rb") as stream:
                monkeypatch.setattr(sys, "stdin", stream)
                monkeypatch.setattr(adapter.signal, "signal", lambda *_: None)
                assert adapter.main() == 1
    check_refusal(path, received, rejected, caplog)


def test_health_is_red(tmp_path, rejected, caplog, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "fixture.db"
    _make_db(db, total=1, vector_rows=1)
    with listener(_ok_canary(None, "", 0)) as (path, received):
        result = health_check.run_health_check(
            health_check.HealthCheckConfig(
                db_path=db,
                socket_path=path,
                drive_token_path=tmp_path / "absent",
                jsonl_backup_log_path=tmp_path / "backup.json",
                state_path=tmp_path / "state.json",
                source_jsonl_globs=[],
                heal=False,
                pause_sentinel_path=tmp_path / "pause",
                job_alert_path=tmp_path / "alerts.json",
            ),
            ps_output_fn=lambda: "",
            command_runner=lambda _args: SimpleNamespace(returncode=0, stdout="", stderr=""),
        )
    check_refusal(path, received, rejected, caplog)
    assert result.canary_status == "transport_failed" and not result.canary_ok
    assert any(i.code == "brain_search_canary_failed" and i.severity == "critical" for i in result.issues)


def test_search_falls_back(monkeypatch, rejected, caplog):
    async def cold(**kwargs):
        return [], {"cold": kwargs["query"]}

    with listener({"ok": True, "text": "helper"}) as (path, received):
        monkeypatch.setenv("BRAINLAYER_MCP_USE_HELPER", "1")
        monkeypatch.setattr(search_handler, "_warm_helper_socket_candidates", lambda: [str(path)])
        monkeypatch.setattr(search_handler, "_brain_search_dispatch", cold)
        _, result = asyncio.run(search_handler._brain_search(query="invented query"))
    check_refusal(path, received, rejected, caplog)
    assert result == {"cold": "invented query"}


def test_hook_keeps_note(tmp_path, monkeypatch, rejected, caplog):
    hook = _load_module(HOOK_HELPER_PATH, "hook")
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(HOOK_HELPER_PATH.parents[1]))
    queue = hook._queue_module()
    note = {"tool_name": "invented", "tool_input": {"note": "private text"}}
    file = tmp_path / "pending.jsonl"
    queue.append_queue_event(file, note)
    with listener({}) as (path, received):
        monkeypatch.setattr(hook, "call_mcp_tool", partial(hook.call_mcp_tool, socket_path=str(path)))
        sent = queue.flush_queue(file, hook._send_queue_batch_to_brainbar)
    check_refusal(path, received, rejected, caplog)
    assert sent == 0 and queue.read_queue_events(file) == [note]


@pytest.mark.parametrize("failure", ["other", "error"])
@pytest.mark.parametrize("pending", [False, True])
def test_bridge_retries_unsent_frame_once_verified(monkeypatch, pending, failure):
    real_connect = socket.socket.connect
    if pending:

        def connect(self, path):
            real_connect(self, path)
            raise BlockingIOError()

        monkeypatch.setattr(socket.socket, "connect", connect)
    checks = []

    def lookup(sock):
        checks.append(sock.fileno())
        if len(checks) == 1:
            if failure == "error":
                raise OSError("private detail")
            return OTHER
        return os.getuid()

    monkeypatch.setattr(socket_hygiene, "peer_uid", lookup, raising=False)
    request = b'{"id":7,"method":"ping"}\n'
    reply = {"id": 7, "result": {}}
    with listener(reply, count=2) as (path, received):
        reader, writer = os.pipe()
        os.write(writer, request)
        os.close(writer)
        with os.fdopen(reader, "rb") as stdin, tempfile.TemporaryFile() as stdout:
            config = mcp_stdio_bridge.BridgeConfig(
                str(path), reconnect_ms=5, stdin_eof_drain_ms=20, connect_timeout_ms=500
            )
            errors = io.BytesIO()
            assert mcp_stdio_bridge.run_bridge(config, stdin=stdin, stdout=stdout, stderr=errors) == 0
            stdout.seek(0)
            assert json.load(stdout) == reply
    assert len(checks) == 2
    assert received == [b"", request]
    observed = OTHER if failure == "other" else "unknown"
    assert errors.getvalue().decode().splitlines() == [
        f"Socket peer refused path={str(path)!r} uid={os.getuid()} peer_uid={observed}",
        f"Socket peer verified path={str(path)!r} uid={os.getuid()} peer_uid={os.getuid()}",
    ]


def test_real_same_user_clients():
    response = {"ok": True, "id": 1, "result": {}, "components": {}}
    with listener(response, count=7) as (path, received):
        assert backup_daily._send_brainbar_json_request(path, {}, 2) == response
        assert embed_service.EmbedServiceClient(path).request({}) == response
        assert health_check.send_brainbar_search_canary(path, "query", 2) == response
        assert search_handler._forward_to_helper(str(path), "query") == response
        assert supervisor_adapters.SupervisorCommands(path, None).request() == {}
        assert sprint(path) == {}
        hook = _load_module(HOOK_HELPER_PATH, "hook")
        assert hook.call_mcp_tool("brain_store", {}, str(path)) == {}
    assert len(received) == 7 and all(received)


def test_build_probe_checks_without_sending():
    with listener({}) as (path, received):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "brain-bar/Scripts/brainbar_stdio_adapter.py"),
                "--check-only",
                "--socket",
                str(path),
            ],
            capture_output=True,
            timeout=4,
        )
    assert result.returncode == 0, result.stderr
    assert received == [b""]


def test_build_probe_rejects_unverified_peer(monkeypatch, rejected, caplog):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("BRAINLAYER_DISABLE_PARENT_DEATH_WATCH", "1")
    adapter = _load_module(ROOT / "brain-bar/Scripts/brainbar_stdio_adapter.py", "adapter")
    with listener({}) as (path, received):
        monkeypatch.setattr(sys, "argv", ["adapter", "--check-only", "--socket", str(path)])
        assert adapter.main() == 1
    check_refusal(path, received, rejected, caplog)


def test_backup_retries_without_creating_a_snapshot(monkeypatch, tmp_path, rejected):
    delays = []
    monkeypatch.setattr(backup_daily, "_sleep", delays.append)
    target = tmp_path / "snapshot.db"
    with listener({}, count=2) as (path, received), pytest.raises(PermissionError):
        backup_daily.request_brainbar_vacuum_into(target, socket_path=path, timeout_seconds=2, max_attempts=2)
    assert received == [b"", b""]
    assert delays == [60]
    assert not target.exists()


@pytest.mark.parametrize("prefill", [False, True])
def test_bridge_unread_stderr_does_not_block_recovery(prefill):
    # Hold stdin open and leave stderr unread until the waiting request is answered.
    child = """
import os, sys
from brainlayer import mcp_stdio_bridge as bridge, socket_hygiene
real_lookup = socket_hygiene.peer_uid
remaining = int(sys.argv[2])
if int(sys.argv[3]):
    os.set_blocking(2, False)
    try:
        while True:
            os.write(2, b"x" * 512)
    except BlockingIOError:
        os.set_blocking(2, True)
def lookup(sock):
    global remaining
    if remaining:
        remaining -= 1
        return os.getuid() + 1
    return real_lookup(sock)
socket_hygiene.peer_uid = lookup
sys.exit(bridge.run_bridge(bridge.BridgeConfig(
    sys.argv[1], reconnect_ms=1, max_reconnect_ms=1, stdin_eof_drain_ms=20, connect_timeout_ms=500
)))
"""
    request = b'{"id":9,"method":"ping"}\n'
    reply = {"id": 9, "result": {}}
    attempts = 2 if prefill else 1200
    with listener(reply, count=attempts + 1, timeout=25, wait_for_close=True) as (path, received):
        with subprocess.Popen(
            [sys.executable, "-c", child, str(path), str(attempts), str(int(prefill))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")},
        ) as process:
            process.stdin.write(request)
            process.stdin.flush()
            ready, _, _ = select.select([process.stdout], [], [], 20)
            output, errors = process.communicate(timeout=5)
            assert ready, f"no reply before draining stderr ({len(errors)} bytes)"
            assert process.returncode == 0
            assert json.loads(output) == reply
            if prefill:
                assert errors.startswith(b"x" * 512)
            else:
                assert len(errors.splitlines()) == 2
    assert received == [b""] * attempts + [request]


def test_bridge_backoff_and_owner_changes(monkeypatch):
    checks = iter([OTHER, OTHER, OTHER + 1, None, None, os.getuid()])
    monkeypatch.setattr(socket_hygiene, "peer_uid", lambda _: next(checks))
    delays = []
    schedule = mcp_stdio_bridge._schedule_reconnect

    def record(now, delay, config):
        delays.append(delay)
        return schedule(now, delay, config)

    monkeypatch.setattr(mcp_stdio_bridge, "_schedule_reconnect", record)
    request = b'{"id":7,"method":"ping"}\n'
    reply = {"id": 7, "result": {}}
    with listener(reply, count=6) as (path, received):
        reader, writer = os.pipe()
        os.write(writer, request)
        os.close(writer)
        errors = io.BytesIO()
        with os.fdopen(reader, "rb") as stdin, tempfile.TemporaryFile() as stdout:
            config = mcp_stdio_bridge.BridgeConfig(
                str(path), reconnect_ms=2, max_reconnect_ms=12, stdin_eof_drain_ms=20, connect_timeout_ms=500
            )
            assert mcp_stdio_bridge.run_bridge(config, stdin=stdin, stdout=stdout, stderr=errors) == 0
            stdout.seek(0)
            assert json.load(stdout) == reply
    assert received == [b""] * 5 + [request]
    assert delays[:5] == [0.002, 0.004, 0.008, 0.012, 0.012]
    assert errors.getvalue().decode().splitlines() == [
        f"Socket peer {state} path={str(path)!r} uid={os.getuid()} peer_uid={peer}"
        for state, peer in [
            ("refused", OTHER),
            ("refused", OTHER + 1),
            ("refused", "unknown"),
            ("verified", os.getuid()),
        ]
    ]


def test_refusal_log_is_thread_safe_and_per_path(monkeypatch, caplog, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    gate = threading.Barrier(2)
    monkeypatch.setattr(socket_hygiene, "peer_uid", lambda _: OTHER)

    def refuse():
        gate.wait(timeout=2)
        with pytest.raises(PermissionError):
            socket_hygiene.require_same_user(None, a)

    t = threading.Thread(target=refuse)
    t.start()
    refuse()
    t.join(timeout=3)
    assert not t.is_alive()
    with pytest.raises(PermissionError):
        socket_hygiene.require_same_user(None, b)
    monkeypatch.setattr(socket_hygiene, "peer_uid", lambda _: os.getuid())
    for path in (a, a, b):
        socket_hygiene.require_same_user(None, path)
    assert [r.message for r in caplog.records if r.name == socket_hygiene.__name__] == [
        f"Socket peer {state} path={str(path)!r} uid={os.getuid()} peer_uid={peer}"
        for state, peer in [("refused", OTHER), ("verified", os.getuid())]
        for path in (a, b)
    ]
