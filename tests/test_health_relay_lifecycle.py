"""What each destination hears over an alert's life: opening, repeats, flapping, end, and upgrades."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from brainlayer.health_verdict import CHECK_ORDER
from tests import test_health_relay as core
from tests.test_health_relay import EPOCH, _alerts, _status

relay = core.relay
FIXTURES = Path(__file__).parent / "fixtures/health_relay"
HOUR = 3600
TICK = 120


@pytest.fixture
def env(tmp_path):
    """The shipped timers and forwarding defaults: nothing optional is set."""
    data = tmp_path / "studio"
    data.mkdir()
    for name in ("inbox.md", "orc.md"):
        (tmp_path / name).write_text("# file\n")
    raw = {
        "inbox": str(tmp_path / "inbox.md"),
        "state_dir": str(tmp_path / "state"),
        "first_run_grace_seconds": 10**7,
        "escalation": {"inbox": str(tmp_path / "orc.md")},
        "hosts": [{"id": "studio", "label": "Studio", "transport": "local", "dir": str(data)}],
    }
    env = {"config": tmp_path / "relay.json", "raw": raw, "data": data, "tmp": tmp_path}
    env.update(primary=tmp_path / "inbox.md", escalation=tmp_path / "orc.md")
    _write(env)
    _alerts(env, {})
    return env


def _write(env):
    env["config"].write_text(json.dumps(env["raw"]))


def _tick(relay, env, at, *keys):
    _alerts(env, {key: "private reason" for key in keys})
    return relay.run(env["config"], clock=lambda: at)


def _heard(env, dest="primary"):
    """The kind of every record in a file, in order."""
    kinds = []
    for line in env[dest].read_text().split("\n"):
        if match := re.match(r"@orc (BLOCKED|CLEARED): .*; event=(\S+)$", line):
            kinds.append("still" if re.search(r"\.r\d+$", match[2]) else match[1].lower())
    return kinds


def _state(env):
    return json.loads((env["tmp"] / "state/state.json").read_text())


def _badge(env, *codes, stamp=None):
    alerts = {"state": "measured", "active": [{"code": c, "severity": "critical"} for c in codes], "suppressed": []}
    document = {"schema_version": 1, "generated_at": stamp or datetime.now(timezone.utc).isoformat(), "alerts": alerts}
    (env["data"] / "badge-state.json").write_text(json.dumps(document))


def test_shipped_defaults(relay, env):
    env["raw"]["wake"] = {"url_file": str(env["tmp"] / "url")}
    _write(env)
    cfg = relay.load_config(env["config"])
    assert (cfg["repeat_seconds"], cfg["flap_seconds"]) == (2 * HOUR, 1800)
    assert cfg["escalation"]["after_seconds"] == cfg["wake"]["after_seconds"] == 300
    # A loaded Mac may delay several runs before old readings stop counting.
    assert relay.WAKE_GAP_SECONDS >= 5 * TICK


@pytest.mark.parametrize("check", CHECK_ORDER)
def test_every_critical_health_check_is_forwarded_after_five_minutes_in_plain_words(relay, env, check):
    _badge(env, f"outcome_{check}")
    assert relay.run(env["config"], clock=lambda: 1000) == 0
    assert _heard(env) == ["blocked"]
    assert relay.run(env["config"], clock=lambda: 1299) == 0
    assert _heard(env, "escalation") == []
    assert relay.run(env["config"], clock=lambda: 1300) == 0
    assert _heard(env, "escalation") == ["blocked"]
    for dest in ("primary", "escalation"):
        lines = env[dest].read_text().split("\n")
        machine = next(i for i, line in enumerate(lines) if line.startswith("@orc BLOCKED:"))
        plain = lines[machine - 1]
        assert plain.startswith("Studio: ") and plain.endswith(".")
        assert "outcome" not in plain and "BrainBar reports a critical fault" not in plain


def test_the_ingest_alert_reads_as_a_sentence(relay, env):
    _badge(env, "outcome_ingest")
    assert relay.run(env["config"], clock=lambda: 1000) == 0
    event = f"bl-studio-{EPOCH}-1-badge.outcome-ingest"
    assert (
        env["primary"]
        .read_text()
        .endswith(
            f"event={event}\n"
            "Studio: new conversations are not catching up.\n"
            f"@orc BLOCKED: [BrainLayer Studio] badge:outcome-ingest on host=studio; "
            f"source=studio:badge-state.json; event={event}\n"
            f"<!-- brainlayer-health:{event} -->\n"
        )
    )


def test_an_end_is_told_once_and_only_to_those_who_heard_the_opening(relay, env):
    _tick(relay, env, 1000, "backup-daily", "backup-snapshot")
    _tick(relay, env, 1300, "backup-daily", "backup-snapshot")
    assert (_heard(env), _heard(env, "escalation")) == (["blocked"] * 2, ["blocked"])
    _tick(relay, env, 1400)
    _tick(relay, env, 3199)
    assert "cleared" not in _heard(env)
    for at in (3200, 3320, 90000):
        assert _tick(relay, env, at) == 0
    assert _heard(env) == ["blocked"] * 2 + ["cleared"] * 2
    assert _heard(env, "escalation") == ["blocked", "cleared"]
    assert "Studio: this is over: the daily database backup failed.\n@orc CLEARED:" in env["primary"].read_text()


def test_a_flapping_alert_speaks_at_most_every_thirty_minutes_and_never_says_cleared_while_open(relay, env):
    spoken = []
    for step in range(120):  # Four hours: open for two ticks, closed for two.
        at = 1000 + step * TICK
        _tick(relay, env, at, *(["mcp-transport"] if step % 4 < 2 else []))
        spoken += [at] * (len(_heard(env)) - len(spoken))
    assert set(_heard(env)) == {"blocked"}
    assert 6 <= len(spoken) <= 8
    assert all(later - earlier >= 1800 for earlier, later in zip(spoken, spoken[1:]))


def test_an_open_alert_repeats_every_two_hours_until_acknowledged_and_its_end_is_still_told(relay, env):
    event = f"bl-studio-{EPOCH}-1-job-alert.mcp-transport"
    for at in range(0, 5 * HOUR, TICK):
        _tick(relay, env, 1000 + at, "mcp-transport")
    assert _heard(env) == _heard(env, "escalation") == ["blocked", "still", "still"]
    assert (
        "Studio, still: agents cannot reach their memory. "
        f"To stop the repeats, add this line to the primary file: ACK {event}\n"
    ) in env["primary"].read_text()
    with env["primary"].open("a") as handle:
        handle.write(f"ACK {event}\n")
    for at in range(5 * HOUR, 12 * HOUR, TICK):
        _tick(relay, env, 1000 + at, "mcp-transport")
    assert _heard(env) == ["blocked", "still", "still"]
    for at in (12 * HOUR, 13 * HOUR):
        _tick(relay, env, 1000 + at)
    assert _heard(env) == _heard(env, "escalation") == ["blocked", "still", "still", "cleared"]


def test_repeats_need_evidence(relay, env, monkeypatch):
    _tick(relay, env, 1000, "mcp-transport")
    monkeypatch.setattr(relay, "_snapshot", lambda *args: None)
    for at in range(TICK, 5 * HOUR, TICK):
        relay.run(env["config"], clock=lambda: 1000 + at)
    lines = [line for line in env["primary"].read_text().split("\n") if re.search(r"event=\S+\.r\d+$", line)]
    assert lines and all("host-unreachable" in line for line in lines)


def test_a_clock_set_back_does_not_silence_an_alert(relay, env):
    year = 365 * 24 * HOUR
    _tick(relay, env, year, "mcp-transport")
    _tick(relay, env, year + 60)
    _tick(relay, env, 1000, "mcp-transport")
    assert env["primary"].read_text().count("@orc BLOCKED: [BrainLayer Studio] job-alert:mcp-transport") == 2


def test_every_end_is_told_however_many_alerts_closed_at_once(relay, env):
    keys = [f"job-{n}" for n in range(relay.MAX_CLOSED + 5)]
    for at in range(1000, 2000, TICK):
        _tick(relay, env, at, *keys)
    for at in range(2000, 5000, TICK):
        _tick(relay, env, at)
    assert _heard(env).count("cleared") == len(keys)
    _tick(relay, env, 5000)
    assert len(_state(env)["hosts"]["studio"]["episodes"]) == relay.MAX_CLOSED


@pytest.mark.parametrize("kind", ["still", "cleared"])
def test_a_crash_after_the_append_does_not_repeat_the_record(relay, env, monkeypatch, kind):
    _tick(relay, env, 1000, "mcp-transport")
    keys = ["mcp-transport"] if kind == "still" else []
    if kind == "cleared":
        _tick(relay, env, 1100)
    real = relay._mark_told

    def crash(state, dest, events, clock):
        if events:
            raise KeyboardInterrupt
        real(state, dest, events, clock)

    with monkeypatch.context() as patch:
        patch.setattr(relay, "_mark_told", crash)
        with pytest.raises(KeyboardInterrupt):
            _tick(relay, env, 1000 + 2 * HOUR, *keys)
    assert _heard(env) == ["blocked", kind]
    assert _tick(relay, env, 1000 + 2 * HOUR + TICK, *keys) == 0
    assert _heard(env) == ["blocked", kind] and _state(env)["outbox"] == []


def test_one_health_check_read_twice_is_one_reading(env):
    spec = core.importlib.util.spec_from_file_location("relay_real_gate", core.SCRIPT)
    real = core.importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    first = datetime.now(timezone.utc).isoformat()
    _badge(env, "outcome_ingest", stamp=first)
    for at in (1000, 1120, 1240):
        assert real.run(env["config"], clock=lambda: at) == 0
    assert _heard(env) == [] and _status(env)["warnings"] == {"studio": ["badge:outcome-ingest"]}
    _badge(env, "outcome_ingest")
    assert real.run(env["config"], clock=lambda: 1360) == 0
    assert _heard(env) == ["blocked"]


def _installed(env):
    """State and files the installed relay (main at 8ea26f3f) wrote over a made-up host.

    One alert open and forwarded, one open but not on that version's forwarding list, one still
    waiting for the second file, and one closed.
    """
    path = env["tmp"] / "state/state.json"
    path.parent.mkdir()
    text = (FIXTURES / "installed-state-v4.json").read_text().replace("__ESCALATION__", str(env["escalation"]))
    path.write_text(text)
    env["primary"].write_text((FIXTURES / "installed-primary.md").read_text())
    env["escalation"].write_text((FIXTURES / "installed-escalation.md").read_text())
    return json.loads(text)


def test_upgrade_from_the_installed_state(relay, env):
    old = _installed(env)
    now = old["hosts"]["studio"]["last_observed"] + TICK
    keys = ("mcp-transport", "jsonl-backup", "backup-daily")
    before = env["primary"].read_text()
    assert _tick(relay, env, now, *keys) == 0
    # Nothing old is resent. The pending record and the newly forwarded class reach the second file.
    assert env["primary"].read_text() == before
    assert _heard(env, "escalation") == ["blocked"] * 3
    assert env["escalation"].read_text().count("job-alert:jsonl-backup on host=studio") == 1
    state = _state(env)
    assert (state["version"], state["epoch"]) == (4, old["epoch"])
    kept = ("event_id", "seq", "opened_at", "open")
    for issue, episode in old["hosts"]["studio"]["episodes"].items():
        upgraded = state["hosts"]["studio"]["episodes"][issue]
        assert {key: upgraded[key] for key in kept} == {key: episode[key] for key in kept}
    # Repeats start two hours after the upgrade, not at once; the old closed alert stays silent.
    assert _tick(relay, env, now + 2 * HOUR - 1, *keys) == 0
    assert env["primary"].read_text() == before
    assert _tick(relay, env, now + 2 * HOUR, *keys) == 0
    assert _heard(env) == ["blocked"] * 4 + ["still"] * 3
    assert "CLEARED" not in env["primary"].read_text()


def test_upgrade_does_not_resend_into_a_rotated_file(relay, env):
    old = _installed(env)
    env["escalation"].write_text("# rotated\n")
    _tick(relay, env, old["hosts"]["studio"]["last_observed"] + TICK, "mcp-transport", "jsonl-backup", "backup-daily")
    text = env["escalation"].read_text()
    assert text.count("@orc BLOCKED:") == 2 and "mcp-transport" not in text


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda s, e: e.update(told=[]),
        lambda s, e: e["told"].update(unknown={}),
        lambda s, e: e["told"]["primary"].update(at="soon"),
        lambda s, e: e["told"]["primary"].update(open=1),
        lambda s, e: e["told"]["primary"].update(seq=-1),
        lambda s, e: e["told"]["primary"].pop("n"),
        lambda s, e: e.update(closed_at=10**400),
        lambda s, e: s.update(wake_outbox={}),
        lambda s, e: s.update(wake_outbox=[{"id": "a", "line": "b", "ts": "c", "kind": "other"}]),
        lambda s, e: s.update(outbox=[{"id": "a", "line": "b", "ts": "c", "plain": "two\nlines"}]),
        lambda s, e: s["hosts"]["studio"].update(badge_stamp=7),
    ],
)
def test_corrupt_new_fields_are_refused_and_preserved(relay, env, corrupt):
    _tick(relay, env, 1000, "mcp-transport")
    path, state = env["tmp"] / "state/state.json", _state(env)
    corrupt(state, state["hosts"]["studio"]["episodes"]["job-alert:mcp-transport"])
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    assert _tick(relay, env, 2000, "mcp-transport") == 2
    assert _status(env)["error"] == "state-corrupt" and path.read_bytes() == before
