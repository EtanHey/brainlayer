"""The retirement guard stays fail-closed whether or not an HTTP transport is installed.

httpx is not a BrainLayer dependency, so a fresh default install does not have it. The armed
guard must record it as absent (an absent module cannot send) instead of crashing in
sitecustomize, must still refuse it when it is installed, and must patch it if it becomes
importable after arming. Each case runs in a child interpreter because arming patches the
process-wide socket, subprocess and import machinery.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# `sys.modules[name] = None` is the interpreter's own "not importable" state: find_spec returns
# None and `import name` raises ModuleNotFoundError(name=name), exactly as in a venv without it.
PRELUDE = textwrap.dedent(
    """
    import json, sys
    sys.path[:0] = [{repo!r}, {scripts!r}]
    for name in {hidden!r}:
        for loaded in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[loaded]
        sys.modules[name] = None
    from scripts import retirement_guard as guard
    sys.modules["sitecustomize"] = guard
    guard.arm()
    """
)


def run_armed(tmp_path, body, hidden=()):
    events = tmp_path / "events.jsonl"
    script = PRELUDE.format(repo=str(REPO), scripts=str(REPO / "scripts"), hidden=list(hidden)) + textwrap.dedent(body)
    child_env = dict(os.environ, RETIREMENT_EVENTS=str(events), HOME=str(tmp_path), RETIREMENT_PHASE="candidate")
    child_env.pop("BRAINLAYER_RETIREMENT_GUARD", None)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=child_env, timeout=120, cwd=tmp_path
    )
    ledger = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    return result, ledger


def last_json(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_guard_arms_without_httpx_and_records_it_absent(tmp_path):
    result, ledger = run_armed(tmp_path, "print(json.dumps(guard.TRANSPORTS))", hidden=("httpx",))
    assert last_json(result) == {"requests": "blocked", "httpx": "absent"}
    assert ledger == []


def test_probe_controls_record_httpx_absent_without_counting_a_blocked_send(tmp_path):
    body = """
    import retirement_probe
    count, transports = retirement_probe.controls()
    print(json.dumps({"count": count, "transports": transports,
                      "expected": retirement_probe.expected_controls(transports)}))
    """
    result, ledger = run_armed(tmp_path, body, hidden=("httpx",))
    report = last_json(result)
    assert report == {"count": 10, "transports": {"requests": "blocked", "httpx": "absent"}, "expected": 10}
    kinds = [event["kind"] for event in ledger]
    assert kinds.count("http_send") == 1 and "async_http_send" not in kinds
    assert all(event["phase"] == "control" for event in ledger) and len(ledger) == 10


def test_installed_httpx_is_still_refused_at_every_send_layer(tmp_path):
    body = """
    import asyncio, httpx
    refused = []
    for call in (
        lambda: httpx.Client().send(httpx.Request("GET", "http://fixture.invalid")),
        lambda: httpx.HTTPTransport().handle_request(httpx.Request("GET", "http://fixture.invalid")),
        lambda: asyncio.run(httpx.AsyncClient().send(httpx.Request("GET", "http://fixture.invalid"))),
    ):
        try:
            call()
        except guard.Attempt:
            refused.append(True)
    print(json.dumps({"transports": guard.TRANSPORTS, "refused": len(refused)}))
    """
    result, ledger = run_armed(tmp_path, body)
    assert last_json(result) == {"transports": {"requests": "blocked", "httpx": "blocked"}, "refused": 3}
    assert [event["kind"] for event in ledger] == ["http_send", "http_send", "async_http_send"]


def test_probe_controls_exercise_all_twelve_when_httpx_is_installed(tmp_path):
    body = """
    import retirement_probe
    count, transports = retirement_probe.controls()
    print(json.dumps({"count": count, "transports": transports}))
    """
    result, ledger = run_armed(tmp_path, body)
    assert last_json(result) == {"count": 12, "transports": {"requests": "blocked", "httpx": "blocked"}}
    assert len(ledger) == 12


def test_transport_that_appears_after_arming_is_patched_on_first_import(tmp_path):
    body = """
    assert guard.TRANSPORTS["httpx"] == "absent"
    del sys.modules["httpx"]          # the module becomes importable after the guard armed
    import httpx
    try:
        httpx.Client().send(httpx.Request("GET", "http://fixture.invalid"))
    except guard.Attempt:
        print(json.dumps({"state": guard.TRANSPORTS["httpx"], "refused": True}))
    """
    result, ledger = run_armed(tmp_path, body, hidden=("httpx",))
    assert last_json(result) == {"state": "blocked", "refused": True}
    assert [event["kind"] for event in ledger] == ["http_send"]
