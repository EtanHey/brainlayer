"""What each destination hears over an alert's life: opening, repeats, flapping, end, and upgrades."""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from brainlayer.backup_overdue import ALERT as OVERDUE_ALERT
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


@pytest.fixture
def real():
    """The relay with nothing replaced: two of three readings confirm a fault."""
    spec = core.importlib.util.spec_from_file_location("relay_real_gate", core.SCRIPT)
    module = core.importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(env):
    env["config"].write_text(json.dumps(env["raw"]))


def _run_at(relay, env, at):
    return relay.run(env["config"], clock=lambda: at)


def _tick(relay, env, at, *keys):
    _alerts(env, {key: "private reason" for key in keys})
    return _run_at(relay, env, at)


def _heard(env, dest="primary"):
    """The kind of every record in a file, in order."""
    kinds = []
    for line in env[dest].read_text().split("\n"):
        if match := re.match(r"@orc (BLOCKED|CLEARED): .*; event=(\S+)$", line):
            kinds.append("still" if re.search(r"\.r\d+$", match[2]) else match[1].lower())
    return kinds


def _state(env):
    return json.loads((env["tmp"] / "state/state.json").read_text())


def _saved(env):
    """What the two files are still owed according to the saved state, which an older version drains blindly."""
    return [event["kind"] for queue in ("outbox", "escalation_outbox") for event in _state(env)[queue]]


def _badge(env, *codes, stamp=None, warning=(), muted=()):
    active = [(c, "critical") for c in codes] + [(c, "warning") for c in warning]
    active, suppressed = (
        [{"code": c, "severity": s} for c, s in listed] for listed in (active, [(c, "critical") for c in muted])
    )
    alerts = {"state": "measured", "active": active, "suppressed": suppressed}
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


def test_the_overdue_backup_alarm_reads_as_a_sentence_from_start_to_end(relay, env):
    """Its key comes from the backup code, so renaming it there cannot bring the vague sentence back."""
    says = "no recent good backup of the memory database can be confirmed"
    _tick(relay, env, 1000, OVERDUE_ALERT)
    _tick(relay, env, 1000 + 2 * HOUR, OVERDUE_ALERT)
    _tick(relay, env, 1120 + 2 * HOUR)
    _tick(relay, env, 1120 + 2 * HOUR + 1800)
    assert _heard(env) == ["blocked", "still", "cleared"]
    lines = env["primary"].read_text().split("\n")
    plain = [lines[i - 1] for i, line in enumerate(lines) if line.startswith("@orc ")]
    assert plain[0] == f"Studio: {says}."
    assert plain[1].startswith(f"Studio, still: {says}. ")
    assert plain[2] == f"Studio: this is over: {says}."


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
        f"To stop the repeats, add this line to {env['primary'].name}: ACK {event}\n"
    ) in env["primary"].read_text()
    assert f"to {env['primary'].name}: ACK {event}\n" in env["escalation"].read_text()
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
        _run_at(relay, env, 1000 + at)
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


def test_one_health_check_read_twice_is_one_reading(real, env):
    first = datetime.now(timezone.utc).isoformat()
    _badge(env, "outcome_ingest", stamp=first)
    for at in (1000, 1120, 1240):
        assert _run_at(real, env, at) == 0
    assert _heard(env) == [] and _status(env)["warnings"] == {"studio": ["badge:outcome-ingest"]}
    _badge(env, "outcome_ingest")
    assert real.run(env["config"], clock=lambda: 1360) == 0
    assert _heard(env) == ["blocked"]


MCP = "job-alert:mcp-transport"


def test_no_end_is_told_while_the_fault_is_back(real, env):
    """The end is due at 3280, the very tick on which the fault returns."""
    faulty = (1000, 1120, 3280, 3400)
    for at in range(1000, 3401, TICK):
        assert _tick(real, env, at, *(["mcp-transport"] if at in faulty else [])) == 0
        assert "cleared" not in _heard(env)
    assert _heard(env) == ["blocked", "blocked"]


def test_a_fault_seen_once_in_the_quiet_period_starts_it_again(real, env):
    faulty = (1000, 1120, 3040)  # Closed at 1480; the single reading at 3040 never reopens it.
    ended = None
    for at in range(1000, 6001, TICK):
        assert _tick(real, env, at, *(["mcp-transport"] if at in faulty else [])) == 0
        if ended is None and "cleared" in _heard(env):
            ended = at
    assert _heard(env) == ["blocked", "cleared"]
    assert 1800 <= ended - faulty[-1] < 1800 + TICK


def _away(env, away=True):
    here, there = env["primary"], env["tmp"] / "away"
    (here if away else there).rename(there if away else here)


@pytest.mark.parametrize("back", [True, False], ids=["fault-back", "unreachable"])
def test_an_undelivered_end_is_dropped_when_this_run_does_not_confirm_it(relay, env, monkeypatch, back):
    _tick(relay, env, 900)
    _away(env)
    _tick(relay, env, 1000, "mcp-transport")
    _tick(relay, env, 1120)
    _away(env, False)
    assert _tick(relay, env, 2900) == 0  # The opening arrives late,
    _away(env)
    assert _tick(relay, env, 3000) == 1  # so its end is due soon after, but cannot be written.
    assert _status(env)["pending"] == 1 and _saved(env) == []
    _away(env, False)
    if back:
        # A crash could have hidden that the end was written, so the new opening does not wait.
        assert _tick(relay, env, 3120, "mcp-transport") == 0
        assert _heard(env) == ["blocked", "blocked"]
        return
    with monkeypatch.context() as patch:
        patch.setattr(relay, "_snapshot", lambda *args: None)
        assert _run_at(relay, env, 3120) == 0
        assert _heard(env) == ["blocked"]
    assert _tick(relay, env, 3240) == 0
    assert _heard(env) == ["blocked", "cleared"]


def _openings(env, issue=MCP):
    return env["primary"].read_text().count(f"@orc BLOCKED: [BrainLayer Studio] {issue} ")


def test_a_returning_primary_file_gets_one_entry_per_alert(real, env):
    for step in range(51):
        if step == 1:
            _away(env)
        if step == 50:
            _away(env, False)
            assert _openings(env) == 0
        _tick(real, env, 1000 + TICK * step, *(["mcp-transport"] if step % 6 < 2 else []))
    assert _heard(env) == ["blocked"] and _state(env)["outbox"] == []
    # Opened at steps 1, 7, ... 49; the first was at 1120 seconds.
    assert (
        "Studio: agents cannot reach their memory. "
        "It opened 9 times since 1970-01-01 00:18 UTC, before this could be written.\n@orc BLOCKED:"
    ) in env["primary"].read_text()
    # The entry carries the newest ID, so its ACK works.
    newest = _state(env)["hosts"]["studio"]["episodes"][MCP]["event_id"]
    assert f"; event={newest}\n" in env["primary"].read_text()


def test_openings_queued_by_the_installed_version_become_one_entry(relay, env):
    old = _installed(env)
    episode = old["hosts"]["studio"]["episodes"]["job-alert:mcp-transport"]
    ids = [f"bl-studio-{old['epoch']}-{seq}-job-alert.mcp-transport" for seq in (5, 6, 7)]
    old["outbox"] = [
        {
            "id": event_id,
            "line": f"@orc BLOCKED: [BrainLayer Studio] {MCP} on host=studio; source=studio:job-alerts.json; event={event_id}",
            "ts": f"2026-12-24T1{n}:00:00+00:00",
        }
        for n, event_id in enumerate(ids)
    ]
    episode.update(seq=7, event_id=ids[-1])
    old["hosts"]["studio"]["seq"] = 7
    (env["tmp"] / "state/state.json").write_text(json.dumps(old))
    before = _openings(env)
    keys = ("mcp-transport", "jsonl-backup", "backup-daily")
    assert _tick(relay, env, old["hosts"]["studio"]["last_observed"] + TICK, *keys) == 0
    assert _openings(env) == before + 1
    assert "It opened 3 times since 2026-12-24 10:00 UTC" in env["primary"].read_text()


def test_an_opening_queued_by_the_installed_version_for_a_removed_mac_is_not_lost(relay, env):
    old = _installed(env)
    event_id = f"bl-removed-{old['epoch']}-3-job-alert.backup-daily"
    line = f"@orc BLOCKED: [BrainLayer Removed] job-alert:backup-daily on host=removed; event={event_id}"
    old["outbox"] = [{"id": event_id, "line": line, "ts": "2026-12-24T10:00:00+00:00"}]
    (env["tmp"] / "state/state.json").write_text(json.dumps(old))
    now, keys = old["hosts"]["studio"]["last_observed"], ("mcp-transport", "jsonl-backup", "backup-daily")
    _away(env)
    assert _tick(relay, env, now + TICK, *keys) == 1
    _away(env, False)
    assert _tick(relay, env, now + 2 * TICK, *keys) == 0
    assert env["primary"].read_text().count(line) == 1


@pytest.mark.parametrize("leftover", [False, True], ids=["no-closing-time", "older-episode"])
def test_an_end_waits_after_an_older_version_closed_the_episode(relay, env, leftover):
    """The older relay closes an episode without a closing time, and keeps an earlier one's."""
    at = 10000
    _tick(relay, env, at, "mcp-transport")
    if leftover:
        _tick(relay, env, at + TICK)
        at += 2 * HOUR
        _tick(relay, env, at, "mcp-transport")
    path, state = env["tmp"] / "state/state.json", _state(env)
    episode = state["hosts"]["studio"]["episodes"][MCP]
    earlier = {"closed_at", "closed_seq"} & set(episode)
    assert bool(earlier) == leftover
    episode["open"] = False  # What the older relay writes, and all it writes.
    path.write_text(json.dumps(state))
    for wait in range(0, 1800, TICK):
        assert _tick(relay, env, at + 600 + wait) == 0
        assert "cleared" not in _heard(env)
    assert _tick(relay, env, at + 600 + 1800) == 0
    assert _heard(env)[-1] == "cleared"


def test_a_repeat_owed_for_an_earlier_episode_is_not_sent_beside_the_new_opening(relay, env):
    """The older relay may close and reopen an alert while this version still owes a repeat."""
    _tick(relay, env, 1000, "mcp-transport")
    _away(env)
    assert _tick(relay, env, 1000 + 2 * HOUR, "mcp-transport") == 1
    path, state = env["tmp"] / "state/state.json", _state(env)
    assert _status(env)["pending"] == 1 and _saved(env) == []
    state["hosts"]["studio"]["seq"] = 2
    newer = f"bl-studio-{EPOCH}-2-job-alert.mcp-transport"
    state["hosts"]["studio"]["episodes"][MCP].update(seq=2, event_id=newer, escalated=False)
    path.write_text(json.dumps(state))
    _away(env, False)
    assert _tick(relay, env, 1000 + 2 * HOUR + TICK, "mcp-transport") == 0
    assert _heard(env) == ["blocked", "blocked"]


def _hours_ago(hours, seconds=0):
    return (datetime.now(timezone.utc) - timedelta(hours=hours, seconds=seconds)).isoformat()


def test_a_stale_badge_is_the_alert_and_its_old_codes_are_not_repeated_or_forwarded(real, env):
    _badge(env, "outcome_ingest", stamp=_hours_ago(3, 300))
    assert _run_at(real, env, 1000) == 0
    _badge(env, "outcome_ingest", stamp=_hours_ago(3))
    for at in range(1000 + TICK, 1000 + 62 * TICK, TICK):
        assert _run_at(real, env, at) == 0
    repeats = re.findall(r"@orc BLOCKED: \[BrainLayer Studio\] (\S+) .*\.r\d+$", env["primary"].read_text(), re.M)
    assert repeats == ["health-stale"]
    assert "badge:outcome-ingest" not in env["escalation"].read_text()
    assert "health-stale" in env["escalation"].read_text()


def test_an_undelivered_repeat_of_a_badge_code_is_dropped_when_the_badge_goes_stale(relay, env):
    _badge(env, "outcome_ingest")
    assert _run_at(relay, env, 1000) == 0
    _away(env)
    assert _run_at(relay, env, 1000 + 2 * HOUR) == 1
    assert _status(env)["pending"] == 1 and _saved(env) == []
    _away(env, False)
    _badge(env, "outcome_ingest", stamp=_hours_ago(3))
    assert _run_at(relay, env, 1000 + 2 * HOUR + TICK) == 0
    assert "still" not in _heard(env)
    _badge(env, "outcome_ingest")
    assert _run_at(relay, env, 1000 + 2 * HOUR + 2 * TICK) == 0
    assert _heard(env)[-1] == "still"


@pytest.mark.parametrize("kind", ["still", "cleared"])
def test_an_unwritten_repeat_or_end_is_never_left_for_an_older_version(relay, env, kind):
    """The older version writes whatever these queues hold, even while the fault is back."""
    keys = ["mcp-transport"] if kind == "still" else []
    for at in (1000, 1300):
        _tick(relay, env, at, "mcp-transport")
    if kind == "cleared":
        _tick(relay, env, 1400)
    files = {dest: env[dest].read_text() for dest in ("primary", "escalation")}
    for dest in files:
        env[dest].unlink()
    due = 1300 + 2 * HOUR
    for at in (due, due + TICK):
        assert _tick(relay, env, at, *keys) == 1
        assert _status(env)["pending"] == 2 and _saved(env) == []
    for dest, text in files.items():
        env[dest].write_text(text)
    for at in (due + 2 * TICK, due + 3 * TICK):  # Worked out again, and written once.
        assert _tick(relay, env, at, *keys) == 0
        assert _heard(env) == _heard(env, "escalation") == ["blocked", kind]


def test_an_unwritten_opening_is_still_saved(relay, env):
    _tick(relay, env, 900)
    for dest in ("primary", "escalation"):
        env[dest].unlink()
    for at in (1000, 1300):
        assert _tick(relay, env, at, "mcp-transport") == 1
    assert _saved(env) == ["blocked", "blocked"]


@pytest.mark.parametrize("fresh_first", [False, True], ids=["never-fresh", "went-stale"])
def test_an_empty_badge_does_not_repeat_or_pass_on_a_code_it_no_longer_has(real, env, fresh_first):
    """Two readings opened the episode, and it stays open until three healthy ones."""
    stamps = [_hours_ago(0, n) for n in (1, 0)] if fresh_first else [_hours_ago(3, 300), _hours_ago(3)]
    for at, stamp in zip((1000, 1120), stamps):
        _badge(env, "outcome_ingest", stamp=stamp)
        assert _run_at(real, env, at) == 0
    _badge(env, "outcome_ingest", stamp=_hours_ago(3))
    until = 1120 + 2 * HOUR
    for at in range(1240, until, TICK):
        assert _run_at(real, env, at) == 0
    _badge(env)
    assert _run_at(real, env, until) == 0
    assert _state(env)["hosts"]["studio"]["episodes"]["badge:outcome-ingest"]["open"]
    assert "outcome-ingest" not in env["escalation"].read_text()
    assert not re.search(r"outcome-ingest\.r\d+$", env["primary"].read_text(), re.M)


@pytest.mark.parametrize("gone", ["warning", "muted"])
def test_an_open_critical_code_that_is_now_a_warning_or_muted_is_not_repeated(relay, env, gone):
    _badge(env, "outcome_ingest")
    assert _run_at(relay, env, 1000) == 0
    _badge(env, **{gone: ["outcome_ingest"]})
    assert _run_at(relay, env, 1000 + 2 * HOUR) == 0
    assert _heard(env) == ["blocked"] and _heard(env, "escalation") == []
    _badge(env, "outcome_ingest")
    assert _run_at(relay, env, 1000 + 2 * HOUR + TICK) == 0
    assert _heard(env) == ["blocked", "still"] and _heard(env, "escalation") == ["blocked"]


def test_a_confirmed_alert_is_passed_on_even_if_its_file_then_becomes_unreadable(real, env):
    for at in (1000, 1120):
        _tick(real, env, at, "mcp-transport")
    _alerts(env, "not json")
    for at in range(1240, 1700, TICK):
        _run_at(real, env, at)
    assert _heard(env, "escalation") == ["blocked"]


def test_a_healthy_reading_holds_back_a_forward_that_is_due(real, env):
    for at in (1000, 1120, 1240, 1360):
        _tick(real, env, at, "mcp-transport")
    assert _tick(real, env, 1480) == 0  # Five minutes are over, but this run does not see the fault.
    assert _heard(env, "escalation") == []
    assert _tick(real, env, 1600, "mcp-transport") == 0
    assert _heard(env, "escalation") == ["blocked"]


def test_a_clock_set_back_starts_the_wait_before_an_end_again(real, env):
    for at in (10000, 10120, 10240, 10360, 10480):
        _tick(real, env, at, *(["mcp-transport"] if at <= 10120 else []))
    for at in range(10240, 12040, TICK):
        assert _tick(real, env, at) == 0
        assert _heard(env) == ["blocked"], at
    assert _tick(real, env, 12040) == 0
    assert _heard(env) == ["blocked", "cleared"]


def test_a_clock_set_back_within_a_run_does_not_end_an_alert(relay, env):
    _tick(relay, env, 10000, "mcp-transport")
    _alerts(env, {})
    times = iter([10120, 10120, 10120])
    assert relay.run(env["config"], clock=lambda: next(times, 10119)) == 0
    assert _heard(env) == ["blocked"]


@pytest.mark.parametrize("seen", ["warning", "critical", "muted"])
def test_only_a_critical_reading_restarts_the_wait_before_an_end(real, env, seen):
    """Closed at 1840; at 2920 one reading holds the code, and from then on a warning stays."""
    for at in range(1000, 2920, TICK):
        _badge(env, *(["outcome_disk"] if at < 1600 else []))
        _run_at(real, env, at)
    _badge(
        env,
        *(["outcome_disk"] if seen == "critical" else []),
        **({} if seen == "critical" else {seen: ["outcome_disk"]}),
    )
    _run_at(real, env, 2920)
    ends = 1840 + 1800 if seen == "warning" else 2920 + 1800
    for at in range(3040, ends + 1, TICK):
        assert _heard(env) == _heard(env, "escalation") == ["blocked"], at
        _badge(env, warning=["outcome_disk"])
        _run_at(real, env, at)
    assert _heard(env) == _heard(env, "escalation") == ["blocked", "cleared"]


def test_a_dropped_opening_no_longer_counts_as_passed_on(relay, env):
    """The installed version goes by `escalated`: left true, it would never write this episode."""

    def flag():
        return _state(env)["hosts"]["studio"]["episodes"]["badge:outcome-ingest"]["escalated"]

    env["escalation"].unlink()
    _badge(env, "outcome_ingest")
    for at in (1000, 1300):
        _run_at(relay, env, at)
    assert flag() and _saved(env) == ["blocked"]
    _badge(env, "outcome_ingest", stamp=_hours_ago(3))
    _run_at(relay, env, 1420)
    assert not flag() and _saved(env) == []
    env["escalation"].write_text("# file\n")
    _badge(env, "outcome_ingest")
    assert _run_at(relay, env, 1540) == 0
    assert flag() and _heard(env, "escalation") == ["blocked"]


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
        lambda s, e: e.update(closed_seq="1"),
        lambda s, e: s.update(outbox=[{"id": "a", "line": "b", "ts": "c", "since": 7}]),
        lambda s, e: s.update(outbox=[{"id": "a", "line": "b", "ts": "c", "opened": -1}]),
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


@pytest.mark.parametrize("suffix", ["", " private detail"])
def test_transport_wait_is_forwarded_only_for_exact_sentence(relay, env, suffix):
    sentence = "BrainBar answered too slowly. Callers gave up on 3 requests in 15 minutes (longest wait 31 s)"
    _alerts(env, {"mcp-transport": sentence + " (historical transport episode at 2026-12-28T06:00:00Z)" + suffix})
    _run_at(relay, env, 1000)
    text = env["primary"].read_text()
    assert "private detail" not in text
    assert ("callers gave up waiting for BrainBar on 3 requests in 15 minutes (longest wait 31 s)" in text) == (
        not suffix
    )
    assert sentence not in json.dumps(_state(env))
    assert ("agents cannot reach their memory" in text) == bool(suffix)


@pytest.mark.parametrize("legacy", [False, True])
def test_relay_reports_short_disconnect_without_blame(relay, env, legacy):
    start = (
        "BrainBar answered too slowly. Callers gave up on"
        if legacy
        else "Callers disconnected before BrainBar replied to"
    )
    sentence = f"{start} 3 requests in 15 minutes (longest wait 0 ms)"
    _alerts(env, {"mcp-transport": sentence + " (historical transport episode at 2026-12-28T06:00:00Z)"})
    assert _run_at(relay, env, 1000) == 0
    text = env["primary"].read_text()
    assert "callers disconnected before BrainBar replied to 3 requests in 15 minutes (longest wait 0 ms)" in text
    assert _state(env)["hosts"]["studio"]["episodes"][MCP]["transport_wait"] == [3, 0]


def test_changed_transport_wait_does_not_repeat_open_alarm(relay, env):
    for at, wait in [(1000, 31), (1000 + TICK, 42)]:
        sentence = f"BrainBar answered too slowly. Callers gave up on 3 requests in 15 minutes (longest wait {wait} s)"
        _alerts(env, {"mcp-transport": sentence})
        assert _run_at(relay, env, at) == 0
        assert _heard(env) == ["blocked"]
        assert _state(env)["hosts"]["studio"]["episodes"][MCP]["transport_wait"] == [3, wait * 1000]
    assert "longest wait 31 s" in env["primary"].read_text()
    assert "longest wait 42 s" not in env["primary"].read_text()
