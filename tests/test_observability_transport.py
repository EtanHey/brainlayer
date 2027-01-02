from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta

import pytest

from brainlayer.observability_surface import InputRecorder

NOW = datetime(2026, 10, 13, 12, tzinfo=UTC)
FIELDS = (
    "connections_accepted",
    "connections_closed",
    "disconnects_with_in_flight",
    "requests_received",
    "requests_answered",
    "requests_dropped",
    "accept_errors",
    "read_errors",
    "write_errors",
)


def sample(tmp_path, *, drops=0, observed=900):
    path = tmp_path / "transport-health.json"
    db = tmp_path / "fixture.db"
    payload = {
        "schema_version": 1,
        "state": "measured",
        "reason": "",
        "db_path": str(db),
        "generated_at": NOW.isoformat(),
        "producer_started_at": (NOW - timedelta(seconds=observed)).isoformat(),
        "window_seconds": 900,
        "observed_seconds": observed,
        "in_flight_requests": 0,
        "counts": {k: drops if k == "requests_dropped" else 0 for k in FIELDS},
    }
    path.write_text(json.dumps(payload))
    path.chmod(0o600)
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    return path, db, payload


def read(path, db):
    from brainlayer.observability_transport import build_transport_section

    return build_transport_section(
        env={"BRAINLAYER_DB": str(db), "BRAINLAYER_TRANSPORT_HEALTH_PATH": str(path)},
        now=NOW,
        record_input=InputRecorder(root=None, trace_path=None, now=NOW),
    )


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "malformed",
        "stale",
        "future",
        "negative",
        "bool",
        "foreign",
        "timestamp_type",
        "partial_lifetime",
        "schema_bool",
    ],
)
def test_unknown_transport_never_emits_zero_counts(tmp_path, defect):
    path, db, payload = sample(tmp_path)
    if defect == "missing":
        path.unlink()
    elif defect == "malformed":
        path.write_text("{")
    else:
        if defect == "stale":
            payload["generated_at"] = (NOW - timedelta(seconds=61)).isoformat()
        if defect == "future":
            payload["generated_at"] = (NOW + timedelta(seconds=3)).isoformat()
        if defect == "negative":
            payload["counts"]["requests_dropped"] = -1
        if defect == "bool":
            payload["counts"]["requests_dropped"] = False
        if defect == "foreign":
            payload["db_path"] = str(tmp_path / "other.db")
        if defect == "timestamp_type":
            payload["generated_at"] = 123
        if defect == "partial_lifetime":
            payload["producer_started_at"] = (NOW - timedelta(seconds=10)).isoformat()
        if defect == "schema_bool":
            payload["schema_version"] = True
        path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp())) if path.exists() else None
    result = read(path, db)
    assert result["state"] == "unmeasurable" and result["reason"]
    assert "counts" not in result and result["inputs"]


def test_drop_alert_survives_unknown_and_partial_restart_then_recovers(tmp_path):
    from brainlayer.observability_transport import report_transport_alert

    path, db, _ = sample(tmp_path, drops=3)
    env = {"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(tmp_path / "alerts.json")}
    result = read(path, db)
    assert result["per_client_reconnects"]["state"] == "unmeasurable"
    assert result["per_client_reconnects"]["reason"] == "no stable client identity on the socket (fd reuse; proxy pid)"
    report_transport_alert(result, env=env)
    assert "mcp-transport" in json.loads((tmp_path / "alerts.json").read_text())
    path.unlink()
    report_transport_alert(read(path, db), env=env)
    path, db, _ = sample(tmp_path, observed=10)
    report_transport_alert(read(path, db), env=env)
    assert "mcp-transport" in json.loads((tmp_path / "alerts.json").read_text())
    path, db, _ = sample(tmp_path, drops=1)
    report_transport_alert(read(path, db), env=env)
    assert "mcp-transport" in json.loads((tmp_path / "alerts.json").read_text())
    path, db, _ = sample(tmp_path)
    report_transport_alert(read(path, db), env=env)
    assert json.loads((tmp_path / "alerts.json").read_text()) == {}


@pytest.mark.parametrize("slow", [False, True])
def test_transport_alert_reaches_the_health_badge(tmp_path, monkeypatch, slow):
    from brainlayer.observability_transport import report_transport_alert
    from tests.test_badge_state import _run_minimal_health_check

    path, db, payload = sample(tmp_path, drops=3)
    if slow:
        payload["drop_detail"] = {"peer": 3, "server": 0, "longest_ms": 250}
        path.write_text(json.dumps(payload))
        os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    alert = tmp_path / "alerts.json"
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(alert))
    report_transport_alert(read(path, db), env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    badge = tmp_path / "badge-state.json"
    _run_minimal_health_check(tmp_path, badge, job_opt_path=tmp_path, job_alert_path=alert)
    document = json.loads(badge.read_text())
    value = document["alerts"]
    assert value["badge_on"] is False
    assert document["verdict"]["dot"] != "red"
    issue = next(i for i in value["active"] if i["code"] == "job_alert_mcp-transport")
    assert issue["severity"] == "warning"
    assert ("longest wait 250 ms" if slow else "3 dropped requests") in issue["message"]
    assert {"code": issue["code"], "message": issue["message"]} in document["verdict"]["notes"]


def test_failing_search_canary_lights_the_health_badge_after_three_ticks(tmp_path):
    from tests.test_badge_state import _run_minimal_health_check

    badge = tmp_path / "badge-state.json"
    for tick in range(3):
        now = NOW + timedelta(minutes=5 * tick)
        _run_minimal_health_check(
            tmp_path,
            badge,
            canary_response={"error": {"code": -32000, "message": "BrainBar socket unavailable"}},
            now_fn=lambda: now,
            evidence_at=now,
        )
        document = json.loads(badge.read_text())
        assert document["alerts"]["badge_on"] is (tick == 2)
        search = next(c for c in document["verdict"]["checks"] if c["name"] == "search")
        assert (search["state"] == "red") is (tick == 2)

    assert document["verdict"]["dot"] == "red"
    issue = next(i for i in document["alerts"]["active"] if i["code"] == "outcome_search")
    assert issue["severity"] == "critical"


def test_default_receipt_path_matches_native_db_symlink_parent(tmp_path):
    from brainlayer.observability_transport import build_transport_section

    raw = tmp_path / "alias"
    raw.mkdir()
    path, db, _ = sample(raw)
    target = tmp_path / "real" / "fixture.db"
    target.parent.mkdir()
    target.write_bytes(b"fixture")
    db.symlink_to(target)
    payload = json.loads(path.read_text())
    payload["db_path"] = str(target)
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    section = build_transport_section(
        env={"BRAINLAYER_DB": str(db)}, now=NOW, record_input=InputRecorder(root=None, trace_path=None, now=NOW)
    )
    assert section["state"] == "measured"
    assert section["inputs"][0]["path"] == str(path)


@pytest.mark.parametrize(
    "defect", [None, "foreign", "stale", "future", "schema_bool", "window_bool", "timestamp", "state"]
)
def test_overflow_alert_requires_valid_current_producer_evidence(tmp_path, defect):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path)
    payload.update(state="unmeasurable", reason="transport event buffer overflow")
    for key in ("counts", "observed_seconds", "in_flight_requests"):
        del payload[key]
    if defect == "foreign":
        payload["db_path"] = str(tmp_path / "other.db")
    elif defect == "stale":
        payload["generated_at"] = (NOW - timedelta(seconds=61)).isoformat()
    elif defect == "future":
        payload["generated_at"] = (NOW + timedelta(seconds=3)).isoformat()
    elif defect == "schema_bool":
        payload["schema_version"] = True
    elif defect == "window_bool":
        payload["window_seconds"] = True
    elif defect == "timestamp":
        payload["producer_started_at"] = "invalid"
    elif defect == "state":
        payload["state"] = "measured"
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    section = read(path, db)
    assert section["state"] == "unmeasurable" and "counts" not in section
    assert "overflow" not in json.loads(json.dumps(section))
    alert = tmp_path / "alerts.json"
    report_transport_alert(section, env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    if defect is None:
        assert "buffer overflow" in json.loads(alert.read_text())["mcp-transport"]
    else:
        assert not alert.exists()


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize(
    ("detail", "slow"),
    [
        (None, False),
        ("bad", False),
        ({}, False),
        ({"peer": 2, "server": 1, "longest_ms": 31000}, False),
        ({"peer": 3, "server": False, "longest_ms": 31000}, False),
        ({"peer": 3, "server": 0, "longest_ms": -1}, False),
        ({"peer": 3, "server": 0, "longest_ms": 31000}, True),
    ],
)
def test_hangup_wording(tmp_path, historical, detail, slow):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path, drops=3)
    if historical:
        payload["incident"] = dict(payload)
        payload["drop_detail"] = {"peer": 3, "server": 0, "longest_ms": 99999}
    if detail is not None:
        (payload["incident"] if historical else payload)["drop_detail"] = detail
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    section = read(path, db)
    assert section["state"] == "measured" and "drop_detail" not in json.dumps(section)
    alert = tmp_path / "alerts.json"
    report_transport_alert(section, env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    reason = json.loads(alert.read_text())["mcp-transport"]
    assert ("historical transport episode" in reason) == historical
    if slow:
        assert reason.startswith(
            "BrainBar answered too slowly. Callers gave up on 3 requests in 15 minutes (longest wait 31 s)"
        )
    else:
        assert reason.endswith("BrainBar MCP transport: 3 dropped requests, 0 I/O errors, 0 closed connections in 900s")


@pytest.mark.parametrize("historical", [True, False])
@pytest.mark.parametrize("wait,duration", [(0, "0 ms"), (250, "250 ms"), (29_999, "29 s"), (30_000, "30 s")])
def test_early_disconnect_reports_wait_without_blame(tmp_path, historical, wait, duration):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path, drops=3)
    payload["drop_detail"] = {"peer": 3, "server": 0, "longest_ms": wait}
    if historical:
        payload["incident"] = dict(payload)
        payload["drop_detail"] = {"peer": 3, "server": 0, "longest_ms": 31000}
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    alert = tmp_path / "alerts.json"
    report_transport_alert(read(path, db), env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    reason = json.loads(alert.read_text())["mcp-transport"]
    start = (
        "BrainBar answered too slowly. Callers gave up on"
        if wait == 30_000
        else "Callers disconnected before BrainBar replied to"
    )
    assert reason.startswith(f"{start} 3 requests in 15 minutes (longest wait {duration})")
    assert ("historical transport episode" in reason) == historical


def test_two_hangups_do_not_open_alarm(tmp_path):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path, drops=2)
    payload["drop_detail"] = {"peer": 2, "server": 0, "longest_ms": 1000}
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    alert = tmp_path / "alerts.json"
    report_transport_alert(read(path, db), env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    assert not alert.exists()


def test_open_alarm_refreshes_when_losses_become_mixed(tmp_path):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path, drops=3)
    alert = tmp_path / "alerts.json"
    env = {"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)}
    report_transport_alert(read(path, db), env=env)
    for server in (0, 1):
        payload["drop_detail"] = {"peer": 3 - server, "server": server, "longest_ms": 31000}
        path.write_text(json.dumps(payload))
        os.utime(path, (NOW.timestamp(), NOW.timestamp()))
        report_transport_alert(read(path, db), env=env)
        reason = json.loads(alert.read_text())["mcp-transport"]
        assert ("gave up" in reason) == (server == 0)


@pytest.mark.parametrize(
    ("extra", "historical", "slow"),
    [
        ({"accept_errors": 7}, False, False),
        ({"accept_errors": 1}, True, False),
        ({"connections_accepted": 50, "connections_closed": 50, "requests_answered": 49}, False, False),
        ({"connections_accepted": 50, "connections_closed": 50, "requests_answered": 50}, False, True),
        ({"read_errors": 2, "write_errors": 2}, False, False),
        ({"read_errors": 2, "write_errors": 1}, False, True),
    ],
)
def test_peer_wait_preserves_other_transport_faults(tmp_path, extra, historical, slow):
    from brainlayer.observability_transport import report_transport_alert

    path, db, payload = sample(tmp_path, drops=3)
    payload["drop_detail"] = {"peer": 3, "server": 0, "longest_ms": 31000}
    if historical:
        payload["incident"] = {**payload, "counts": payload["counts"].copy()}
    counts = (payload["incident"] if historical else payload)["counts"]
    counts.update(extra)
    path.write_text(json.dumps(payload))
    os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    alert = tmp_path / "alerts.json"
    report_transport_alert(read(path, db), env={"BRAINLAYER_DB": str(db), "BRAINLAYER_JOB_ALERT_PATH": str(alert)})
    reason = json.loads(alert.read_text())["mcp-transport"]
    assert ("historical transport episode" in reason) == historical
    if slow:
        assert "longest wait 31 s" in reason
    else:
        errors = counts["accept_errors"] + counts["read_errors"] + counts["write_errors"]
        assert reason.endswith(
            f"3 dropped requests, {errors} I/O errors, {counts['connections_closed']} closed connections in 900s"
        )
