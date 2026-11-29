"""Real relay runs against disposable files: warning, confirmation, and wake recovery."""

import builtins
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import test_health_relay as core
from tests.test_health_relay import SCRIPT, _alerts, _blocked, _status

base_env = core.env


@pytest.fixture
def env(base_env):
    base_env["raw"]["first_run_grace_seconds"] = 100000
    base_env["config"].write_text(json.dumps(base_env["raw"]))
    return base_env


@pytest.fixture
def relay(monkeypatch):
    script = Path(os.environ.get("BRAINLAYER_RELAY_TEST_SCRIPT", SCRIPT))
    spec = importlib.util.spec_from_file_location("relay_wake", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snapshot = module._snapshot

    def without_wake(*args):
        snap = snapshot(*args)
        if snap is not None:
            snap["woke"] = None
        return snap

    # Confirmation cases choose wall-clock freshness; timeline cases override this.
    monkeypatch.setattr(module, "_snapshot", without_wake)
    return module


@pytest.fixture
def recent_kernel_wake(relay, monkeypatch):
    reader = relay._read_sources

    def just_woke(*args):
        snap = reader(*args)
        snap["woke"] = snap["now"] - 5
        return snap

    monkeypatch.setattr(relay, "_read_sources", just_woke)


@pytest.mark.parametrize("source,issue", [("watcher", "watcher-stale"), ("badge", "health-stale")])
@pytest.mark.parametrize(
    "wake_age,stamp_age,stale",
    [(1, 43 * 60, False), (2 * 60 * 60, 20 * 60 + 1, True), (25 * 60, 60 * 60, True), (None, 43 * 60, True)],
)
def test_awake_freshness_across_two_readings(relay, env, monkeypatch, source, issue, wake_age, stamp_age, stale):
    start = 1_800_000_000.0
    # Watcher expires after 10 min; badge after 20 min. Both must expire while awake.
    if source == "watcher" and wake_age == 25 * 60:
        wake_age = 15 * 60
    stamp = datetime.fromtimestamp(start - stamp_age, timezone.utc).isoformat()
    doc = (
        {"updated_at": stamp}
        if source == "watcher"
        else {
            "schema_version": 1,
            "generated_at": stamp,
            "alerts": {"state": "measured", "active": [], "suppressed": []},
        }
    )
    snap = {
        "now": start,
        "woke": None if wake_age is None else start - wake_age,
        "sources": {name: {"s": "absent"} for name in relay.SOURCES},
    }
    snap["sources"][source] = {"s": "ok", "text": json.dumps(doc)}
    monkeypatch.setattr(relay, "_snapshot", lambda *args: snap)
    blocked_counts, warnings = [], []
    for offset in (0, 46):
        snap["now"] = start + offset
        assert relay.run(env["config"], clock=lambda: start + offset) == 0
        blocked_counts.append(len(_blocked(env)))
        warnings.append(issue in _status(env)["warnings"].get("m4-max", []))
    assert blocked_counts == [0, int(stale)]
    if stale:
        assert issue in _blocked(env)[0]
    else:
        assert warnings == [False, False]


@pytest.mark.parametrize("woke", ["yesterday", True, 123, float("nan"), float("inf"), 2000.0, None, 999.0])
def test_remote_wake_snapshot_validation(relay, monkeypatch, woke):
    snap = {"now": 1000.0, "woke": woke, "sources": {name: {"s": "absent"} for name in relay.SOURCES}}
    monkeypatch.setattr(relay, "_ssh_output", lambda *args: json.dumps(snap).encode())
    host = {
        "transport": "ssh",
        "paths": {},
        "remote_python": "/usr/bin/python3",
        "ssh_bin": "/usr/bin/ssh",
        "ssh_alias": "test",
    }
    result = relay._snapshot(host, {"ssh_timeout_seconds": 1})
    assert (result is not None) == (woke is None or type(woke) is float and woke == 999.0)


@pytest.mark.skipif(sys.platform != "darwin", reason="kern.waketime is a macOS sysctl")
def test_reader_reports_real_mac_wake(relay):
    kernel = subprocess.run(["/usr/sbin/sysctl", "kern.waketime"], capture_output=True, text=True, check=True)
    match = re.search(r"sec = (\d+), usec = (\d+)", kernel.stdout)
    assert match is not None, kernel.stdout
    if int(match[1]) == 0 and int(match[2]) == 0:
        pytest.skip("kern.waketime is zero: no wake recorded since boot")
    snap = relay._read_sources({}, relay.MAX_SOURCE_BYTES)
    assert type(snap["woke"]) is float
    assert 0 < snap["woke"] <= snap["now"]


@pytest.mark.parametrize(
    "seconds,micros,result,size_delta,expected",
    [(123, 500000, 0, 0, 123.5), (0, 0, 0, 0, None), (123, 0, -1, 0, None), (123, 0, 0, -1, None)],
)
def test_reader_controlled_kernel_values(relay, monkeypatch, seconds, micros, result, size_delta, expected):
    def sysctlbyname(name, value, size, new, new_size):
        assert name == b"kern.waketime"
        assert new is None and new_size == 0
        value._obj.tv_sec = seconds
        value._obj.tv_usec = micros
        size._obj.value += size_delta
        return result

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(sysctlbyname=sysctlbyname))
    assert relay._read_sources({}, relay.MAX_SOURCE_BYTES)["woke"] == expected


def test_reader_without_ctypes_still_reads_sources(relay, env, monkeypatch):
    original_import = builtins.__import__

    def without_ctypes(name, *args, **kwargs):
        if name == "ctypes":
            raise ImportError("_ctypes unavailable")
        return original_import(name, *args, **kwargs)

    path = env["data"] / "watcher-health.json"
    path.write_text('{"updated_at": "2000-01-01T00:00:00+00:00"}')
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(builtins, "__import__", without_ctypes)
    snap = relay._read_sources({"watcher": str(path)}, relay.MAX_SOURCE_BYTES)
    assert snap["woke"] is None
    assert snap["sources"]["watcher"] == {"s": "ok", "text": path.read_text()}


@pytest.mark.parametrize("source,issue,max_age", [("watcher", "watcher-stale", 600), ("badge", "health-stale", 1200)])
def test_backward_clock_step_bounds_freshness_age_at_zero(relay, env, source, issue, max_age):
    now = 1_800_000_000.0
    stamp = datetime.fromtimestamp(now - 3600, timezone.utc).isoformat()
    doc = (
        {"updated_at": stamp}
        if source == "watcher"
        else {
            "schema_version": 1,
            "generated_at": stamp,
            "alerts": {"state": "measured", "active": [], "suppressed": []},
        }
    )
    snap = {"now": now, "woke": now + 200, "sources": {name: {"s": "absent"} for name in relay.SOURCES}}
    snap["sources"][source] = {"s": "ok", "text": json.dumps(doc)}
    ages = []

    class AgeLimit:
        def __ge__(self, age):
            ages.append(age)
            return age <= max_age

    cfg = relay.load_config(env["config"])
    cfg["watcher_max_age_seconds"] = cfg["badge_max_age_seconds"] = AgeLimit()
    issues, _, _ = relay.evaluate(snap, cfg, [], True)
    assert issue not in issues
    # A valid nonnegative limit calls either value fresh; also pin the bounded age itself.
    assert ages == [0.0]


def test_darkwake_sequence_never_confirms_staleness(relay, env, monkeypatch):
    start = 1_800_000_000.0
    stamp = datetime.fromtimestamp(start - 3600, timezone.utc).isoformat()
    snap = {"now": start, "woke": start - 1, "sources": {name: {"s": "absent"} for name in relay.SOURCES}}
    snap["sources"]["watcher"] = {"s": "ok", "text": json.dumps({"updated_at": stamp})}
    monkeypatch.setattr(relay, "_snapshot", lambda *args: snap)
    for offset in (0, 46):
        snap.update(now=start + offset, woke=start + offset - 1)
        assert relay.run(env["config"], clock=lambda: start + offset) == 0
        assert _blocked(env) == []
        assert "watcher-stale" not in _status(env)["warnings"].get("m4-max", [])


def _fault(env, issue, active=True):
    if issue == "watcher-stale":
        stamp = "2000-01-01T00:00:00+00:00" if active else datetime.now(timezone.utc).isoformat()
        (env["data"] / "watcher-health.json").write_text(json.dumps({"updated_at": stamp}))
    else:
        _alerts(env, {"mcp-transport": "dropped request"} if active else {})


@pytest.mark.parametrize("issue", ["job-alert:mcp-transport", "watcher-stale"])
def test_single_transient_warns_then_recovers(relay, env, issue, recent_kernel_wake):
    _fault(env, issue)
    assert relay.run(env["config"], clock=lambda: 1000) == 0
    assert _blocked(env) == []
    assert _status(env)["warnings"] == {"m4-max": [issue]}
    _fault(env, issue, active=False)
    assert relay.run(env["config"], clock=lambda: 1300) == 0
    assert _blocked(env) == []
    assert _status(env)["warnings"] == {}


@pytest.mark.parametrize("issue", ["job-alert:mcp-transport", "watcher-stale"])
def test_persistent_fault_blocks_on_next_reading(relay, env, issue, recent_kernel_wake):
    _fault(env, issue)
    assert relay.run(env["config"], clock=lambda: 1000) == 0
    assert _blocked(env) == []
    assert relay.run(env["config"], clock=lambda: 1300) == 0
    assert len(_blocked(env)) == 1
    assert issue in _blocked(env)[0]


@pytest.mark.parametrize("issue", ["job-alert:mcp-transport", "watcher-stale"])
def test_sleep_gap_requires_new_confirmation(relay, env, issue, recent_kernel_wake):
    _fault(env, issue)
    assert relay.run(env["config"], clock=lambda: 1000) == 0
    assert relay.run(env["config"], clock=lambda: 10000) == 0
    assert _blocked(env) == []
    assert relay.run(env["config"], clock=lambda: 10300) == 0
    assert len(_blocked(env)) == 1


def test_unreachable_count_resets_after_sleep(relay, env, monkeypatch):
    monkeypatch.setattr(relay, "_snapshot", lambda *args: None)
    for tick in (1000, 1300, 10000):
        assert relay.run(env["config"], clock=lambda: tick) == 0
    assert _blocked(env) == []
    for tick in (10300, 10600):
        assert relay.run(env["config"], clock=lambda: tick) == 0
    assert len(_blocked(env)) == 1
    assert "host-unreachable" in _blocked(env)[0]


def test_real_cli_reconfirms_after_a_sleep_gap(env):
    _fault(env, "job-alert:mcp-transport")
    command = [sys.executable, "-I", str(SCRIPT), "--config", str(env["config"])]
    assert subprocess.run(command, capture_output=True).returncode == 0
    state_path = env["tmp"] / "state/state.json"
    state = json.loads(state_path.read_text())
    state["hosts"]["m4-max"]["last_observed"] -= 10000
    state_path.write_text(json.dumps(state))
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert _blocked(env) == []
    assert _status(env)["warnings"] == {"m4-max": ["job-alert:mcp-transport"]}
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert len(_blocked(env)) == 1


def test_persistent_remote_fault_survives_alternating_unreachable_reads(relay, env, monkeypatch, recent_kernel_wake):
    _fault(env, "watcher-stale")
    snapshot = relay._snapshot
    readings = iter([True, False, True, False, True, False, True])
    monkeypatch.setattr(relay, "_snapshot", lambda *args: snapshot(*args) if next(readings) else None)
    counts = []
    for index in range(7):
        assert relay.run(env["config"], clock=lambda: 1000 + index * 100) == 0
        counts.append(len(_blocked(env)))
    assert counts == [0, 0, 1, 1, 1, 1, 1]  # Confirmed on the second measured reading.
    assert "watcher-stale" in _blocked(env)[0]


def test_alternating_measured_fault_confirms_without_duplicate_episodes(relay, env):
    counts = []
    for index in range(12):
        _fault(env, "job-alert:mcp-transport", active=index % 2 == 0)
        assert relay.run(env["config"], clock=lambda: 1000 + index * 100) == 0
        counts.append(len(_blocked(env)))
    assert counts == [0, 0] + [1] * 10
    _fault(env, "job-alert:mcp-transport", active=False)
    for tick in (2200, 2300, 2400):
        assert relay.run(env["config"], clock=lambda: tick) == 0
    state = json.loads((env["tmp"] / "state/state.json").read_text())
    assert state["hosts"]["m4-max"]["episodes"]["job-alert:mcp-transport"]["open"] is False
    _fault(env, "job-alert:mcp-transport")
    for tick in (2500, 2600):
        assert relay.run(env["config"], clock=lambda: tick) == 0
    assert len(_blocked(env)) == 2  # A genuinely new episode after measured recovery.


def test_real_confirmation_defers_overdue_escalation_after_wake(relay, env):
    escalation = env["tmp"] / "escalation.md"
    escalation.write_text("# escalation\n")
    env["raw"]["escalation"] = {"inbox": str(escalation), "after_seconds": 1800}
    env["config"].write_text(json.dumps(env["raw"]))
    _fault(env, "job-alert:mcp-transport")
    for tick in (1000, 1300, 10000):
        assert relay.run(env["config"], clock=lambda: tick) == 0
        assert "BLOCKED" not in escalation.read_text()
    assert _status(env)["warnings"] == {"m4-max": ["job-alert:mcp-transport"]}
    assert relay.run(env["config"], clock=lambda: 10300) == 0
    assert escalation.read_text().count("@orc BLOCKED:") == 1
