"""Run the smoke gate and its stdio adapter against a private, synthetic peer."""

import json
import socket
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/smoke/firstturn-brainlayer-smoke.sh"


@pytest.mark.parametrize("case", ["refused", "tool_error", "wrong_id", "not_listed", "bad_init", "ok"])
def test_firstturn_matches_each_reply_by_id(tmp_path, monkeypatch, case):
    # Use a short relative name even under deep worktree paths on macOS.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAW_OUTPUT_PATH", raising=False)
    with socket.socket(socket.AF_UNIX) as server:
        server.settimeout(5)
        server.bind("fixture.sock")
        server.listen(1)
        with subprocess.Popen(
            ["bash", str(SCRIPT), "fixture.sock"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as process:
            with server.accept()[0] as conn:
                conn.settimeout(5)
                with conn.makefile("rb") as stream:
                    init, notification, tools, search = [json.loads(stream.readline()) for _ in range(4)]
                assert [init["id"], tools["id"], search["id"]] == [1, 2, 3]
                assert notification["method"] == "notifications/initialized"
                assert search["params"]["name"] == "brain_search"
                error = {"error": {"code": -32000, "message": "BrainBar backup snapshot is in progress"}}
                tool = "brain_store" if case == "not_listed" else "brain_search"
                note = "notes on timeout handling" if case == "ok" else "a note"
                replies = {
                    1: error if case == "bad_init" else {"result": {"serverInfo": {}}},
                    2: {"result": {"tools": [{"name": tool, "description": "brain_search"}]}},
                    3: {"result": {"content": [{"type": "text", "text": note}]}},
                }
                if case == "refused":
                    replies[3] = error
                elif case == "tool_error":
                    replies[3] = {"result": {"isError": True, "content": []}}
                elif case == "wrong_id":
                    replies[4] = replies.pop(3)
                for request_id, payload in reversed(replies.items()):
                    reply = {"jsonrpc": "2.0", "id": request_id, **payload}
                    separators = None if case == "ok" else (",", ":")
                    conn.sendall(json.dumps(reply, separators=separators).encode() + b"\n")
            output, error_output = process.communicate(timeout=10)
    assert process.returncode == (0 if case == "ok" else 1), (output, error_output)
    assert ("RESULT: PASS" in output) == (case == "ok")
