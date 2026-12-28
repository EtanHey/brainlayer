from __future__ import annotations

import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from brainlayer.mcp_stdio_bridge import (
    BridgeConfig,
    InFlightFrame,
    _connect_timed_out,
    _consume_complete_backend_response_ids,
    _jsonrpc_error_for_frame,
)


class RestartableLineServer:
    def __init__(self, socket_path: Path, *, response_delay: float = 0.0) -> None:
        self.socket_path = socket_path
        self.response_delay = response_delay
        self.generation = 0
        self._listener: socket.socket | None = None
        self._clients: list[socket.socket] = []
        self._clients_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.stop()
        self.generation += 1
        self._stop = threading.Event()
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket_path))
        listener.listen()
        listener.settimeout(0.05)
        self._listener = listener
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass

    def client_count(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    def _serve(self) -> None:
        assert self._listener is not None
        while not self._stop.is_set():
            try:
                client, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._clients_lock:
                self._clients.append(client)
            threading.Thread(target=self._serve_client, args=(client, self.generation), daemon=True).start()

    def _serve_client(self, client: socket.socket, generation: int) -> None:
        with client:
            file = client.makefile("rwb", buffering=0)
            while not self._stop.is_set():
                try:
                    line = file.readline()
                except OSError:
                    break
                if not line:
                    break
                request = json.loads(line.decode("utf-8"))
                self.last_request = request
                response = {
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {"generation": generation},
                }
                if self.response_delay:
                    time.sleep(self.response_delay)
                try:
                    file.write(json.dumps(response).encode("utf-8") + b"\n")
                except OSError:
                    break


def _read_json_line(process: subprocess.Popen[bytes], timeout: float = 5.0) -> dict[str, Any]:
    assert process.stdout is not None
    deadline = time.monotonic() + timeout
    data = bytearray()
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], 0.05)
        if process.stdout not in ready:
            if process.poll() is not None:
                raise AssertionError(f"bridge exited early with code {process.returncode}")
            continue
        chunk = os.read(process.stdout.fileno(), 1)
        if not chunk:
            raise AssertionError("bridge stdout closed before response")
        data.extend(chunk)
        if chunk == b"\n":
            return json.loads(data.decode("utf-8"))
    raise AssertionError(f"timed out waiting for bridge response, partial={data!r}")


def _write_json_line(process: subprocess.Popen[bytes], payload: dict[str, Any]) -> None:
    assert process.stdin is not None
    process.stdin.write(json.dumps(payload).encode("utf-8") + b"\n")
    process.stdin.flush()


def _write_content_length(process: subprocess.Popen[bytes], payload: dict[str, Any]) -> bytes:
    assert process.stdin is not None
    body = json.dumps(payload).encode("utf-8")
    frame = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    process.stdin.write(frame)
    process.stdin.flush()
    return frame


def _read_exact(process: subprocess.Popen[bytes], expected_length: int, timeout: float = 5.0) -> bytes:
    assert process.stdout is not None
    deadline = time.monotonic() + timeout
    data = bytearray()
    while len(data) < expected_length and time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], 0.05)
        if process.stdout not in ready:
            if process.poll() is not None:
                raise AssertionError(f"bridge exited early with code {process.returncode}, partial={data!r}")
            continue
        chunk = os.read(process.stdout.fileno(), expected_length - len(data))
        if not chunk:
            raise AssertionError(f"bridge stdout closed before complete response, partial={data!r}")
        data.extend(chunk)
    if len(data) != expected_length:
        raise AssertionError(f"timed out waiting for bridge response, partial={data!r}")
    return bytes(data)


def _read_fd_until(fd: int, predicate, timeout: float = 5.0) -> bytes:
    deadline = time.monotonic() + timeout
    data = bytearray()
    while time.monotonic() < deadline and not predicate(bytes(data)):
        readable, _, _ = select.select([fd], [], [], 0.05)
        if fd in readable:
            chunk = os.read(fd, 1024)
            if not chunk:
                break
            data.extend(chunk)
    return bytes(data)


def _read_content_length_payload(fd: int, timeout: float = 5.0) -> dict[str, Any]:
    header_data = _read_fd_until(fd, lambda data: b"\r\n\r\n" in data, timeout=timeout)
    separator = header_data.find(b"\r\n\r\n")
    assert separator != -1, header_data
    headers = header_data[:separator].decode("ascii")
    body = bytearray(header_data[separator + 4 :])
    content_length = None
    for line in headers.split("\r\n"):
        name, _, value = line.partition(":")
        if name.lower() == "content-length":
            content_length = int(value.strip())
            break
    assert content_length is not None
    if len(body) < content_length:
        remaining = content_length - len(body)
        body.extend(
            _read_fd_until(
                fd,
                lambda data: len(data) >= remaining,
                timeout=timeout,
            )
        )
    assert len(body) >= content_length
    return json.loads(bytes(body[:content_length]).decode("utf-8"))


def test_backend_frame_counter_ignores_notifications_without_ids() -> None:
    notification_body = b'{"jsonrpc":"2.0","method":"notifications/progress","params":{"token":"x"}}'
    response_body = b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
    buffer = bytearray(
        b"Content-Length: "
        + str(len(notification_body)).encode("ascii")
        + b"\r\n\r\n"
        + notification_body
        + b"Content-Length: "
        + str(len(response_body)).encode("ascii")
        + b"\r\n\r\n"
        + response_body
    )

    assert _consume_complete_backend_response_ids(buffer) == [1]
    assert buffer == b""


def test_connect_timeout_uses_configured_milliseconds() -> None:
    config = BridgeConfig(socket_path="/tmp/missing.sock", connect_timeout_ms=100)

    assert not _connect_timed_out(None, 10.2, config)
    assert not _connect_timed_out(10.0, 10.099, config)
    assert _connect_timed_out(10.0, 10.101, config)


def test_backend_disconnect_error_preserves_request_id_and_unknown_outcome() -> None:
    request = b'{"jsonrpc":"2.0","id":"upgrade-request","method":"tools/call"}\n'

    error = json.loads(_jsonrpc_error_for_frame(InFlightFrame(data=request, request_id="upgrade-request")))

    assert error["id"] == "upgrade-request"
    assert error["error"]["code"] == -32000
    assert error["error"]["message"] == (
        "BrainLayer backend disconnected before responding; request outcome is unknown"
    )


def test_write_all_preserves_complete_frame_after_partial_stdout_write(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    writes: list[bytes] = []
    limits = iter([7, 3, 1024])

    def short_write(fd: int, data: bytes | memoryview) -> int:
        assert fd == 99
        chunk = bytes(data)
        written = min(next(limits), len(chunk))
        writes.append(chunk[:written])
        return written

    monkeypatch.setattr(bridge.os, "write", short_write)

    bridge._write_all(99, b'{"jsonrpc":"2.0","id":1,"result":"large-response"}\n')

    assert b"".join(writes) == b'{"jsonrpc":"2.0","id":1,"result":"large-response"}\n'


def test_stdio_bridge_reconnects_without_process_restart(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-bridge-test-{os.getpid()}-{time.monotonic_ns()}.sock"
    server = RestartableLineServer(socket_path)
    server.start()

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert _read_json_line(process)["result"] == {"generation": 1}

        params = {"name": "brain_search", "arguments": {"query": "fixture"}, "_meta": {"brainlayer/timing": True}}
        _write_json_line(process, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": params})
        assert _read_json_line(process)["id"] == 3
        assert server.last_request["params"] == params

        server.stop()
        time.sleep(0.1)
        assert process.poll() is None

        _write_json_line(process, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
        time.sleep(0.1)
        server.start()

        assert _read_json_line(process)["result"] == {"generation": 2}
        assert process.poll() is None
    finally:
        server.stop()
        if process.stdin is not None:
            process.stdin.close()
        process.wait(timeout=5)


def test_stdio_bridge_exits_cleanly_when_stdout_pipe_closes(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-bridge-stdout-closed-{os.getpid()}-{time.monotonic_ns()}.sock"
    server = RestartableLineServer(socket_path)
    server.start()

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert process.stdout is not None
        process.stdout.close()
        assert process.wait(timeout=5) == 0
        assert process.stderr is not None
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        assert "Traceback" not in stderr
    finally:
        server.stop()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_survives_opt_install_swap_and_reconnects(tmp_path: Path) -> None:
    socket_path = Path("/tmp") / f"bl-upgrade-{os.getpid()}-{time.monotonic_ns()}.sock"
    old_keg = tmp_path / "Cellar" / "brainlayer" / "1.0-old"
    new_keg = tmp_path / "Cellar" / "brainlayer" / "1.0-new"
    old_binary = old_keg / "bin" / "brainlayer-mcp-stdio-bridge"
    new_binary = new_keg / "bin" / "brainlayer-mcp-stdio-bridge"
    opt_path = tmp_path / "opt" / "brainlayer"
    old_binary.parent.mkdir(parents=True)
    new_binary.parent.mkdir(parents=True)
    opt_path.parent.mkdir(parents=True)
    old_binary.write_text(
        f"#!{sys.executable}\nfrom brainlayer.mcp_stdio_bridge import main\nmain()\n",
        encoding="utf-8",
    )
    new_binary.write_text(f"#!{sys.executable}\nraise SystemExit(99)\n", encoding="utf-8")
    old_binary.chmod(0o755)
    new_binary.chmod(0o755)
    opt_path.symlink_to(old_keg, target_is_directory=True)

    server = RestartableLineServer(socket_path)
    server.start()
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
    }
    process = subprocess.Popen(
        [str(opt_path / "bin" / "brainlayer-mcp-stdio-bridge")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + 2
        while server.client_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.client_count() > 0

        opt_path.unlink()
        opt_path.symlink_to(new_keg, target_is_directory=True)
        server.stop()
        time.sleep(0.1)
        server.start()

        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert _read_json_line(process)["result"] == {"generation": 2}
        assert process.poll() is None

        assert process.stdin is not None
        process.stdin.close()
        assert process.wait(timeout=5) == 0
        assert process.stderr is not None
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        assert stderr.count("reconnected to socket") >= 1  # a slow runner may reconnect more than once
        assert "Traceback" not in stderr
    finally:
        server.stop()
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_exits_after_stdin_eof_without_pending_frames(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-bridge-empty-eof-{os.getpid()}-{time.monotonic_ns()}.sock"
    server = RestartableLineServer(socket_path)
    server.start()

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
        "BRAINLAYER_MCP_STDIN_EOF_DRAIN_MS": "50",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + 2
        while server.client_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.client_count() > 0

        assert process.stdin is not None
        process.stdin.close()

        assert process.wait(timeout=5) == 0
    finally:
        server.stop()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_flushes_buffered_request_after_stdin_eof(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-bridge-eof-test-{os.getpid()}-{time.monotonic_ns()}.sock"
    server = RestartableLineServer(socket_path)

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert process.stdin is not None
        process.stdin.close()

        time.sleep(0.1)
        server.start()

        assert _read_json_line(process)["result"] == {"generation": 1}
        process.wait(timeout=5)
        assert process.returncode == 0
    finally:
        server.stop()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_waits_for_delayed_backend_response_after_stdin_eof(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-delayed-eof-{os.getpid()}-{time.monotonic_ns()}.sock"
    server = RestartableLineServer(socket_path, response_delay=0.2)
    server.start()

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "100",
        "BRAINLAYER_MCP_STDIN_EOF_DRAIN_MS": "50",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert process.stdin is not None
        process.stdin.close()

        assert _read_json_line(process, timeout=2)["result"] == {"generation": 1}
        process.wait(timeout=5)
        assert process.returncode == 0
    finally:
        server.stop()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_exits_after_notification_only_frame_at_stdin_eof(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair
    sent_payload = bytearray()

    class NotificationSocket:
        def __init__(self) -> None:
            self.client, self.peer = real_socketpair()

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            payload = bytes(data)
            sent_payload.extend(payload)
            return len(payload)

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            self.peer.close()

    notification_socket = NotificationSocket()
    monkeypatch.setattr(bridge.socket, "socket", lambda *_args, **_kwargs: notification_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/tmp/brainlayer-bridge-notification.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=50,
                    stdin_eof_drain_ms=10,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    body = b'{"jsonrpc":"2.0","method":"notifications/initialized"}'
    request = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        os.write(stdin_w, request)
        os.close(stdin_w)
        stdin_w = -1
        thread.join(timeout=2)

        assert not thread.is_alive()
        assert bytes(sent_payload) == request
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (stdout_r, stderr_r):
            try:
                os.close(fd)
            except OSError:
                pass


def test_stdio_bridge_ignores_unmatched_backend_response_id_before_eof_drain(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair
    sent_payload = bytearray()
    unrelated_response = b'{"jsonrpc":"2.0","id":999,"result":{"ignored":true}}\n'
    matched_response = b'{"jsonrpc":"2.0","id":7,"result":{"ok":true}}\n'

    class OutOfOrderSocket:
        def __init__(self) -> None:
            self.client, self.peer = real_socketpair()
            self.responded = False

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            payload = bytes(data)
            sent_payload.extend(payload)
            if len(sent_payload) >= len(request) and not self.responded:
                self.peer.sendall(unrelated_response)
                time.sleep(0.03)
                self.peer.sendall(matched_response)
                self.responded = True
            return len(payload)

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            self.peer.close()

    out_of_order_socket = OutOfOrderSocket()
    monkeypatch.setattr(bridge.socket, "socket", lambda *_args, **_kwargs: out_of_order_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/tmp/brainlayer-bridge-unmatched-response.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=50,
                    stdin_eof_drain_ms=10,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    body = b'{"jsonrpc":"2.0","id":7,"method":"ping"}'
    request = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    try:
        os.write(stdin_w, request)
        os.close(stdin_w)
        stdin_w = -1
        output = _read_fd_until(stdout_r, lambda data: matched_response in data, timeout=2)
        thread.join(timeout=2)

        assert not thread.is_alive()
        assert unrelated_response in output
        assert matched_response in output
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (stdout_r, stderr_r):
            try:
                os.close(fd)
            except OSError:
                pass


def test_stdio_bridge_replays_full_frame_after_partial_socket_send_then_reconnect(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair
    first_connection_prefixes: list[bytes] = []
    second_connection_payload = bytearray()
    response = b'{"jsonrpc":"2.0","id":7,"result":{"generation":2}}\n'

    class FlakySocket:
        def __init__(self, generation: int) -> None:
            self.generation = generation
            self.client, self.peer = real_socketpair()
            self.send_calls = 0
            self.responded = False

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            payload = bytes(data)
            if self.generation == 1:
                self.send_calls += 1
                if self.send_calls == 1:
                    written = min(9, len(payload))
                    first_connection_prefixes.append(payload[:written])
                    return written
                raise OSError("socket dropped after partial frame")

            second_connection_payload.extend(payload)
            if len(second_connection_payload) >= len(request) and not self.responded:
                self.peer.sendall(response)
                self.responded = True
            return len(payload)

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            self.peer.close()

    sockets = iter([FlakySocket(1), FlakySocket(2)])

    def fake_socket(*_args, **_kwargs):
        return next(sockets)

    monkeypatch.setattr(bridge.socket, "socket", fake_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/tmp/brainlayer-bridge-flaky.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=50,
                    stdin_eof_drain_ms=10,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    body = b'{"jsonrpc":"2.0","id":7,"method":"ping"}'
    request = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    try:
        os.write(stdin_w, request)
        os.close(stdin_w)
        stdin_w = -1

        deadline = time.monotonic() + 5
        received = bytearray()
        while time.monotonic() < deadline and b"\n" not in received:
            readable, _, _ = select.select([stdout_r], [], [], 0.05)
            if stdout_r in readable:
                received.extend(os.read(stdout_r, 1024))
        thread.join(timeout=5)

        assert json.loads(bytes(received).decode("utf-8"))["result"] == {"generation": 2}
        assert first_connection_prefixes == [request[:9]]
        assert bytes(second_connection_payload) == request
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        os.close(stdout_r)
        os.close(stderr_r)


def test_stdio_bridge_waits_for_complete_content_length_response_after_stdin_eof(tmp_path: Path) -> None:
    del tmp_path
    socket_path = Path("/tmp") / f"brainlayer-fragmented-eof-{os.getpid()}-{time.monotonic_ns()}.sock"
    response_body = b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
    response = b"Content-Length: " + str(len(response_body)).encode("ascii") + b"\r\n\r\n" + response_body
    first_fragment = response[: len(response) // 2]
    second_fragment = response[len(response) // 2 :]

    stop = threading.Event()
    ready = threading.Event()

    def serve() -> None:
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path))
        listener.listen()
        listener.settimeout(0.05)
        ready.set()
        try:
            while not stop.is_set():
                try:
                    client, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with client:
                    _ = client.recv(4096)
                    client.sendall(first_fragment)
                    time.sleep(0.15)
                    client.sendall(second_fragment)
                    break
        finally:
            listener.close()
            try:
                socket_path.unlink()
            except FileNotFoundError:
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=2)

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "25",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "50",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "1000",
        "BRAINLAYER_MCP_STDIN_EOF_DRAIN_MS": "25",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_content_length(process, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert process.stdin is not None
        process.stdin.close()

        assert _read_exact(process, len(response), timeout=3) == response
        assert process.wait(timeout=5) == 0
    finally:
        stop.set()
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
        thread.join(timeout=1)
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_clears_partial_backend_frame_before_reconnect(tmp_path: Path) -> None:
    socket_path = Path("/tmp") / f"bl-stale-{os.getpid()}-{time.monotonic_ns()}.sock"
    stale_prefix = b"Content-Length: 999\r\n\r\n{"
    second_response = b'{"jsonrpc":"2.0","id":2,"result":{"generation":2}}\n'
    stop = threading.Event()
    ready = threading.Event()
    first_served = threading.Event()
    second_served = threading.Event()

    def serve() -> None:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path))
        listener.listen()
        listener.settimeout(0.05)
        ready.set()
        connection_index = 0
        try:
            while not stop.is_set() and connection_index < 2:
                try:
                    client, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                connection_index += 1
                with client:
                    _ = client.recv(4096)
                    if connection_index == 1:
                        client.sendall(stale_prefix)
                        first_served.set()
                    else:
                        client.sendall(second_response)
                        second_served.set()
                        stop.wait(timeout=1.5)
        finally:
            listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=2)

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "BRAINLAYER_MCP_SOCKET": str(socket_path),
        "BRAINLAYER_MCP_RECONNECT_MS": "10",
        "BRAINLAYER_MCP_MAX_RECONNECT_MS": "10",
        "BRAINLAYER_MCP_CONNECT_TIMEOUT_MS": "1000",
        "BRAINLAYER_MCP_STDIN_EOF_DRAIN_MS": "50",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "brainlayer.mcp_stdio_bridge"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _write_json_line(process, {"jsonrpc": "2.0", "id": 1, "method": "first"})
        assert first_served.wait(timeout=2)
        _write_json_line(process, {"jsonrpc": "2.0", "id": 2, "method": "second"})
        assert process.stdin is not None
        process.stdin.close()
        assert process.stdout is not None
        output = _read_fd_until(process.stdout.fileno(), lambda data: second_response in data, timeout=2)
        assert second_served.wait(timeout=2)

        assert second_response in output
        assert process.wait(timeout=0.4) == 0
    finally:
        stop.set()
        thread.join(timeout=1)
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_stdio_bridge_returns_error_when_backend_disconnects_after_full_send(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair
    request_received = threading.Event()

    class DisconnectAfterSendSocket:
        def __init__(self) -> None:
            self.client, self.peer = real_socketpair()

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            request_received.set()
            self.peer.close()
            return len(bytes(data))

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            try:
                self.peer.close()
            except OSError:
                pass

    drop_socket = DisconnectAfterSendSocket()
    monkeypatch.setattr(bridge.socket, "socket", lambda *_args, **_kwargs: drop_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/tmp/brainlayer-bridge-drop-after-send.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=50,
                    stdin_eof_drain_ms=10,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    body = b'{"jsonrpc":"2.0","id":9,"method":"ping"}'
    request = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        os.write(stdin_w, request)
        os.close(stdin_w)
        stdin_w = -1
        assert request_received.wait(timeout=1)
        received = _read_content_length_payload(stdout_r, timeout=2)
        thread.join(timeout=2)

        assert received["id"] == 9
        assert received["error"]["code"] == -32000
        assert not thread.is_alive()
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (stdout_r, stderr_r):
            try:
                os.close(fd)
            except OSError:
                pass


def test_stdio_bridge_exits_when_backend_never_replies_after_stdin_eof(monkeypatch) -> None:
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair
    request_received = threading.Event()

    class SilentSocket:
        def __init__(self) -> None:
            self.client, self.peer = real_socketpair()

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            request_received.set()
            return len(bytes(data))

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            self.peer.close()

    silent_socket = SilentSocket()
    monkeypatch.setattr(bridge.socket, "socket", lambda *_args, **_kwargs: silent_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/tmp/brainlayer-bridge-silent.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=100,
                    stdin_eof_drain_ms=20,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    request = b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        os.write(stdin_w, request)
        os.close(stdin_w)
        stdin_w = -1
        assert request_received.wait(timeout=1)
        received = _read_content_length_payload(stdout_r, timeout=2)
        thread.join(timeout=2)

        assert received["id"] == 1
        assert received["error"]["code"] == -32000
        assert not thread.is_alive()
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (stdout_r, stderr_r):
            try:
                os.close(fd)
            except OSError:
                pass


def test_stdio_bridge_forwards_server_initiated_tools_list_changed(monkeypatch) -> None:
    """BrainBar sends notifications/tools/list_changed (no id) after expand_palette.

    The bridge must hand it to the stdio client after the tool result, or the client
    never re-reads tools/list and the gated tools stay invisible.
    """
    import brainlayer.mcp_stdio_bridge as bridge

    real_socketpair = socket.socketpair

    def framed(body: bytes) -> bytes:
        return b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body

    tool_result = framed(b'{"jsonrpc":"2.0","id":7,"result":{"expanded":true}}')
    list_changed = framed(b'{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}')
    body = b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"expand_palette"}}'
    request = framed(body)
    sent_payload = bytearray()

    class ExpandingSocket:
        def __init__(self) -> None:
            self.client, self.peer = real_socketpair()
            self.responded = False

        def setblocking(self, flag: bool) -> None:
            self.client.setblocking(flag)

        def connect(self, _path: str) -> None:
            return None

        def fileno(self) -> int:
            return self.client.fileno()

        def getsockopt(self, *args):
            return self.client.getsockopt(*args)

        def send(self, data: bytes | memoryview) -> int:
            payload = bytes(data)
            sent_payload.extend(payload)
            if len(sent_payload) >= len(request) and not self.responded:
                self.peer.sendall(tool_result)
                time.sleep(0.03)  # a separate read, as when the server writes two frames
                self.peer.sendall(list_changed)
                self.responded = True
            return len(payload)

        def recv(self, size: int) -> bytes:
            return self.client.recv(size)

        def close(self) -> None:
            self.client.close()
            self.peer.close()

    expanding_socket = ExpandingSocket()
    monkeypatch.setattr(bridge.socket, "socket", lambda *_args, **_kwargs: expanding_socket)

    stdin_r, stdin_w = os.pipe()
    stdout_r, stdout_w = os.pipe()
    stderr_r, stderr_w = os.pipe()
    stdin_reader = os.fdopen(stdin_r, "rb", buffering=0)
    stdout_writer = os.fdopen(stdout_w, "wb", buffering=0)
    stderr_writer = os.fdopen(stderr_w, "wb", buffering=0)
    exit_codes: list[int] = []

    def run() -> None:
        exit_codes.append(
            bridge.run_bridge(
                BridgeConfig(
                    socket_path="/nonexistent/brainlayer-bridge-list-changed.sock",
                    reconnect_ms=1,
                    max_reconnect_ms=1,
                    connect_timeout_ms=50,
                    stdin_eof_drain_ms=10,
                ),
                stdin=stdin_reader,
                stdout=stdout_writer,
                stderr=stderr_writer,
            )
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        # stdin stays open, as a live client's does, until the notification arrives.
        os.write(stdin_w, request)
        output = _read_fd_until(stdout_r, lambda data: list_changed in data, timeout=2)
        os.close(stdin_w)
        stdin_w = -1
        thread.join(timeout=2)

        assert output.index(tool_result) < output.index(list_changed)
        assert not thread.is_alive()
        assert exit_codes == [0]
    finally:
        if stdin_w != -1:
            os.close(stdin_w)
        for stream in (stdin_reader, stdout_writer, stderr_writer):
            try:
                stream.close()
            except OSError:
                pass
        for fd in (stdout_r, stderr_r):
            try:
                os.close(fd)
            except OSError:
                pass
