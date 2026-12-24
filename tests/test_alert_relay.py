"""The alert relay: made-up badges, a scratch text file and a local listener. No real ssh."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import plistlib
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "scripts" / "fleet"
SCRIPT = FLEET / "alert_relay.py"
SECRET = "s3cret-token"
MINUTE = 60
START = 1_800_000_000.0

spec = importlib.util.spec_from_file_location("brainlayer_alert_relay", SCRIPT)
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

RED = ("outcome_ingest", "critical")
AMBER = ("outcome_backup", "warning")


def badge(at, *alerts, message="33 checks in a row", **changes):
    active = [{"code": code, "severity": severity, "message": message} for code, severity in alerts]
    red = any(severity != "warning" for _, severity in alerts)
    document = {
        "schema_version": 1,
        "generated_at": datetime.fromtimestamp(at, timezone.utc).isoformat().replace("+00:00", "Z"),
        "alerts": {"state": "measured", "badge_on": red, "active": active, "suppressed": []},
        "verdict": {"dot": "red" if red else "green"},
    }
    document.update(changes)
    return json.dumps(document)


class World:
    """Two made-up Macs, two fake outputs and a clock that only moves when told to."""

    def __init__(self, tmp_path, monkeypatch):
        self.now, self.tmp = START, tmp_path
        self.inbox = tmp_path / "inbox.md"
        self.inbox.write_text("# inbox")
        self.posts, self.webhook_up, self.awake = [], True, 0.0
        self.remote_up = True
        self.cfg = {
            "state_dir": str(tmp_path / "state"),
            "inbox": str(self.inbox),
            "to": "@on-call",
            "webhook_url": f"https://hooks.example.com/{SECRET}",
            "macs": [
                {"label": "Mac A", "badge": str(tmp_path / "a.json")},
                {"label": "Mac B", "badge": str(tmp_path / "b.json"), "ssh": "mac-b"},
            ],
        }
        self.state = tmp_path / "state" / "state.json"
        self.a, self.b = [], []
        monkeypatch.setattr(relay, "_this_mac_awake_since", lambda: self.awake)
        monkeypatch.setattr(relay, "_read_over_ssh", self._remote)
        monkeypatch.setitem(relay.SENDERS, "webhook", self._post)

    def _remote(self, mac):
        if not self.remote_up:
            return "unreachable", 0.0, 0.0, b""
        return "ok", self.now, 0.0, Path(mac["badge"]).read_bytes()

    def _post(self, cfg, events, now):
        if not self.webhook_up:
            raise TimeoutError
        self.posts.append(relay._by_mac(events))

    def step(self, minutes=2, write=True, code=0, **kwargs):
        """Move the clock, refresh both badges, run one pass, return what the inbox gained."""
        self.now += minutes * MINUTE
        if write:
            (self.tmp / "a.json").write_text(badge(self.now, *self.a, **kwargs))
            (self.tmp / "b.json").write_text(badge(self.now, *self.b))
        before = self.inbox.read_text() if self.inbox.exists() else ""
        assert relay.run_pass(self.cfg, self.now) == code
        return (self.inbox.read_text() if self.inbox.exists() else "")[len(before) :]

    def run(self, minutes, **kwargs):
        """Passes every two minutes; return [(minutes since the start, entry)] for those that spoke."""
        said = []
        for _ in range(minutes // 2):
            if entry := self.step(**kwargs):
                said.append((int(self.now - START) // MINUTE, entry))
        return said


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# --- what changed ---------------------------------------------------------------------------


def test_a_quiet_fleet_says_nothing(world):
    assert world.run(60) == []
    assert world.posts == []


def test_a_critical_alert_goes_out_on_the_first_pass_that_sees_it(world):
    world.a = [RED]
    entry = world.step()
    stamp = datetime.fromtimestamp(world.now).strftime("%H:%M %a %d %b")
    assert entry == (
        f"\n### brainbar-alert-relay -> @on-call ({stamp}) Mac A: 1 new, 0 cleared\n"
        f"- Mac A: NEW critical outcome_ingest: 33 checks in a row ({stamp})\n"
    )
    assert world.posts == [{"Mac A": {"new": ["outcome_ingest"], "cleared": [], "still_red": []}}]


def test_a_changed_message_is_not_a_change(world):
    world.a = [RED]
    assert world.step(message="33 checks in a row")
    assert world.step(message="34 checks in a row") == ""


def test_a_warning_waits_ten_minutes(world):
    world.a = [AMBER]
    assert [minute for minute, _ in world.run(60)] == [12]  # first seen at minute 2


def test_a_warning_that_goes_away_sooner_is_never_told(world):
    world.a = [AMBER]
    world.run(6)
    world.a = []
    assert world.run(60) == []


def test_getting_worse_is_told_at_once_and_easing_later(world):
    world.a = [AMBER]
    world.run(12)
    world.a = [("outcome_backup", "critical")]
    assert "WORSE, now critical outcome_backup" in world.step()
    world.a = [AMBER]
    [(_, entry)] = world.run(60)
    assert "EASED, now warning outcome_backup" in entry


def test_cleared_is_told_once_after_half_an_hour_away(world):
    world.a = [RED]
    world.step()
    world.a = []
    [(minute, entry)] = world.run(120)
    assert minute == 34  # away since minute 4
    assert "Mac A: 0 new, 1 cleared" in entry
    assert "CLEARED, was critical outcome_ingest" in entry


@pytest.mark.parametrize("alert", [RED, AMBER])
def test_a_flapping_alert_is_told_once_and_never_called_clear(world, alert):
    said = []
    for turn in range(40):
        world.a = [alert] if turn % 2 == 0 else []
        said.append(world.step())
    assert len([entry for entry in said if entry]) == 1
    assert "CLEARED" not in "".join(said)


@pytest.mark.parametrize("period", [2, 4, 10, 20, 28, 30, 32, 40, 62])
def test_flapping_at_any_speed_averages_at_most_one_entry_per_half_hour(world, period):
    said = []
    for minute in range(2, 482, 2):
        world.a = [RED] if (minute // period) % 2 else []
        if entry := world.step():
            said.append((minute, entry))
        if world.a:  # while it is red, the last word is never "cleared"
            assert "CLEARED" not in said[-1][1]
    assert len(said) <= 480 // 30 + 1


def test_a_red_that_stays_is_repeated_every_two_hours(world):
    world.a = [RED, AMBER]
    said = world.run(300)
    assert [minute for minute, _ in said] == [2, 12, 122, 242]
    assert "1 still red" in said[2][1]
    assert "outcome_backup" not in said[2][1]


def test_both_macs_share_one_entry(world):
    world.a, world.b = [RED], [RED]
    entry = world.step()
    assert entry.count("###") == 1
    assert "Mac A: 1 new, 0 cleared; Mac B: 1 new, 0 cleared" in entry


# --- what the relay cannot see --------------------------------------------------------------


def test_a_badge_that_stops_moving_is_an_alert(world):
    world.a = [RED]
    world.step()
    assert world.step(10, write=False) == ""
    entry = world.step(2, write=False)
    assert "NEW critical relay_badge_stale" in entry
    assert "Mac B" in entry


def test_a_stale_badge_can_still_raise_a_red_nobody_was_told_about(world):
    world.a = [RED]
    (world.tmp / "a.json").write_text(badge(world.now - 60 * MINUTE, RED))
    (world.tmp / "b.json").write_text(badge(world.now))
    entry = world.step(write=False)
    assert "outcome_ingest" in entry and "relay_badge_stale" in entry


@pytest.mark.parametrize("content", [None, "{", badge(START - 3600)])
def test_a_badge_that_cannot_be_trusted_never_clears_an_alert(world, content):
    world.a = [RED]
    world.step()
    path = world.tmp / "a.json"
    path.unlink() if content is None else path.write_text(content)
    said = []
    for _ in range(45):
        world.now += 2 * MINUTE
        (world.tmp / "b.json").write_text(badge(world.now))
        said.append(world.step(0, write=False))
    assert "relay_badge_" in "".join(said)
    assert "CLEARED" not in "".join(said)


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (None, "relay_badge_missing"),
        ("", "relay_badge_unreadable"),
        ('{"schema_version": 1, "alerts": {"act', "relay_badge_unreadable"),
        ("[" * 100_000, "relay_badge_unreadable"),
        (" " * (relay.MAX_BADGE_BYTES + 1), "relay_badge_unreadable"),
        ("[]", "relay_badge_unknown_schema"),
        (badge(START, schema_version=2), "relay_badge_unknown_schema"),
        (badge(START, schema_version=True), "relay_badge_unknown_schema"),
        (badge(START, alerts={"state": "new-state", "active": []}), "relay_badge_unknown_schema"),
        (badge(START, alerts={"state": "measured"}), "relay_badge_unknown_schema"),
        (badge(START, alerts={"state": "measured", "active": ["x"]}), "relay_badge_unknown_schema"),
        (badge(START, generated_at="yesterday"), "relay_badge_unknown_schema"),
        (badge(START, generated_at=None), "relay_badge_unknown_schema"),
        (badge(START + 3600), "relay_badge_stale"),
        (badge(START, verdict={"dot": "red"}), "relay_red_unexplained"),
        (badge(START, ("two words", "critical")), "relay_unnamed_alert"),
        (badge(START, ("outcome_ingest", "purple")), "outcome_ingest"),
    ],
)
def test_a_badge_that_makes_no_sense_is_an_alert(world, content, code):
    world.step()
    world.now = START
    path = world.tmp / "a.json"
    path.unlink() if content is None else path.write_text(content)
    entry = world.step(0, write=False)
    assert f"NEW critical {code}" in entry


def test_a_path_that_is_not_a_plain_file_does_not_hang_the_pass(world):
    world.step()
    (world.tmp / "a.json").unlink()
    os.mkfifo(world.tmp / "a.json")
    assert "relay_badge_unreadable" in world.step(0, write=False)


def test_unreachable_for_ten_minutes_is_an_alert_and_a_shorter_gap_is_not(world):
    world.b = [RED]
    world.step()
    world.remote_up = False
    assert world.run(10) == []
    world.remote_up = True
    assert world.run(4) == []
    world.remote_up = False
    said = world.run(60)
    assert len(said) == 1
    assert "NEW critical relay_unreachable: no answer over ssh for 10 minutes" in said[0][1]
    world.remote_up, world.b = True, []
    [(_, entry)] = world.run(60)
    assert "Mac B: 0 new, 2 cleared" in entry  # the outage, and the red it was hiding


def test_time_the_hub_slept_is_not_time_the_other_mac_was_away(world):
    world.step()
    world.remote_up = False
    world.step()
    world.awake = world.now + 8 * 3600
    assert world.step(8 * 60 + 2) == ""
    assert [minute for minute, _ in world.run(20)]


def test_a_mac_that_just_started_gets_ten_minutes_and_then_no_more(world):
    world.a = [RED]
    world.step()
    world.awake = world.now + 60 * MINUTE
    assert "Mac A" not in world.step(62, write=False)
    entry = world.step(10, write=False)
    assert "Mac A: NEW critical relay_badge_stale" in entry


def test_a_first_run_badge_clears_nothing(world):
    world.a = [RED]
    world.step()
    for _ in range(30):
        world.now += 2 * MINUTE
        waiting = {"state": "pending_first_run", "expected_first_run_by": "2027-01-01T00:00:00Z"}
        (world.tmp / "a.json").write_text(badge(world.now, alerts=waiting))
        (world.tmp / "b.json").write_text(badge(world.now))
        assert world.step(0, write=False) == ""


def test_a_suppressed_alert_is_not_called_clear(world):
    world.a = [RED]
    world.step()
    held = {"state": "measured", "badge_on": False, "active": [], "suppressed": [{"code": RED[0]}]}
    for _ in range(30):
        world.now += 2 * MINUTE
        (world.tmp / "a.json").write_text(badge(world.now, alerts=held))
        (world.tmp / "b.json").write_text(badge(world.now))
        assert world.step(0, write=False) == ""


# --- the outputs ----------------------------------------------------------------------------


def test_the_inbox_is_retried_until_it_works_and_the_webhook_does_not_wait(world):
    world.a = [RED]
    world.inbox.unlink()
    world.step(code=1)
    assert len(world.posts) == 1
    world.a = []  # gone before the inbox ever heard of it
    world.step(code=1)
    world.inbox.write_text("")
    entry = world.step()
    assert "NEW critical outcome_ingest" in entry
    assert world.step() == ""
    assert len(world.posts) == 1


def test_a_webhook_that_stays_down_is_reported_in_the_inbox_and_owed_one_post(world):
    world.a, world.webhook_up = [RED], False
    first = world.step(code=1)
    assert "outcome_ingest" in first
    said = [world.step(code=1) for _ in range(180)]  # six hours
    assert sum("NEW critical relay_webhook_failing" in entry for entry in said) == 1
    assert world.posts == []
    world.webhook_up = True
    world.step()
    [post] = world.posts
    assert post["Mac A"] == {"new": ["outcome_ingest"], "cleared": [], "still_red": ["outcome_ingest"]}


def test_a_locked_inbox_is_a_failure_and_not_a_hang(world, monkeypatch):
    monkeypatch.setattr(relay, "INBOX_LOCK_SECONDS", 0.2)
    world.a = [RED]
    with open(world.inbox) as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert world.step(code=1) == ""
    assert "outcome_ingest" in world.step()


def test_an_inbox_swapped_during_the_write_is_retried(world, monkeypatch):
    world.a = [RED]
    real = os.fsync

    def swap(fd):
        real(fd)
        if os.path.exists(world.inbox) and os.path.samestat(os.fstat(fd), os.stat(world.inbox)):
            (world.tmp / "new.md").write_text("synced copy")
            os.replace(world.tmp / "new.md", world.inbox)

    monkeypatch.setattr(relay.os, "fsync", swap)
    world.step(code=1)
    monkeypatch.setattr(relay.os, "fsync", real)
    world.step()
    assert "outcome_ingest" in world.inbox.read_text()


def test_a_flood_goes_out_critical_first_and_none_is_lost(world):
    world.a = [(f"a_warn_{n}", "warning") for n in range(30)]
    world.run(10)
    world.a += [(f"z_crit_{n}", "critical") for n in range(30)]
    first, second = world.step(), world.step()
    assert all(f"critical z_crit_{n}:" in first for n in range(30))
    assert (first + second).count("\n- ") == 60


# --- the relay's own memory -----------------------------------------------------------------


@pytest.mark.parametrize("damage", ["half", "empty", "wrong"])
def test_a_damaged_state_file_starts_again_out_loud(world, damage):
    world.a = [RED]
    world.step()
    whole = world.state.read_text()
    world.state.write_text(
        {"half": whole[: len(whole) // 2], "empty": "", "wrong": whole.replace('"told": 2', '"told": 7')}[damage]
    )
    entry = world.step()
    assert "relay_state_lost" in entry
    assert "NEW critical outcome_ingest" in entry
    assert world.step() == ""


def test_a_second_pass_at_the_same_time_does_nothing(world, capsys):
    world.a = [RED]
    world.step()
    with open(world.tmp / "state" / "lock") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        world.a = [RED, ("outcome_search", "critical")]
        assert world.step() == ""
    assert "another pass is running" in capsys.readouterr().out
    assert "outcome_search" in world.step()


def test_state_that_cannot_be_saved_speaks_once_per_half_hour(world, monkeypatch):
    def full(path, document):
        raise OSError(28, "disk full")

    monkeypatch.setattr(relay, "write_atomic", full)
    world.a = [RED]
    said = world.run(120, code=1)
    assert len(said) == 4
    assert all("relay_state_unwritable" in entry and "outcome_ingest" in entry for _, entry in said)


def test_a_crash_after_the_decision_does_not_lose_the_alert(world, monkeypatch):
    def crash(*args):
        raise KeyboardInterrupt

    world.a = [RED]
    with monkeypatch.context() as patch:
        patch.setitem(relay.SENDERS, "inbox", crash)
        with pytest.raises(KeyboardInterrupt):
            world.step()
    assert "NEW critical outcome_ingest" in world.step()


def test_a_clock_set_back_does_not_freeze_the_timers(world):
    world.a = [AMBER]
    world.step()
    world.now -= 5 * 3600
    assert len(world.run(20)) == 1


def test_every_pass_leaves_a_heartbeat(world):
    world.a, world.remote_up = [RED], False
    world.step()
    beat = json.loads((world.tmp / "state" / "heartbeat.json").read_text())
    assert beat["pass_at"] == datetime.fromtimestamp(world.now, timezone.utc).isoformat()
    assert beat["macs"]["Mac A"] == {"status": "ok", "critical": 1, "warning": 0}
    assert beat["macs"]["Mac B"]["status"] == "unreachable"
    assert beat["outputs"]["webhook"] == {"owed": 0, "failing_since": None, "error": None}


# --- ssh, with a stand-in for the ssh program -------------------------------------------------


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    """Runs what it is given on this Mac, after an optional prologue."""

    def install(body='exec "$@"'):
        program = tmp_path / "ssh"
        program.write_text(f'#!/bin/sh\nwhile [ "$1" != "--" ]; do shift; done\nshift 2\n{body}\n')
        program.chmod(0o700)
        monkeypatch.setattr(relay, "SSH", str(program))

    return install


@pytest.mark.skipif(sys.platform != "darwin", reason="the reader uses macOS paths")
def test_the_remote_reader_reads_a_real_file(tmp_path, fake_ssh):
    fake_ssh('echo "Welcome, last login today"; exec "$@"')
    path = tmp_path / "it's a badge.json"
    mac = {"label": "Mac B", "ssh": "mac-b", "badge": str(path)}
    assert relay._read_over_ssh(mac)[0] == "missing"
    path.write_text(badge(time.time(), RED))
    status, clock, awake, body = relay._read_over_ssh(mac)
    assert (status, body.decode()) == ("ok", path.read_text())
    assert abs(clock - time.time()) < 30
    assert 0 < awake <= time.time()
    path.chmod(0)
    assert relay._read_over_ssh(mac)[0] == ("ok" if os.getuid() == 0 else "unreadable")


@pytest.mark.parametrize("body", ["exit 255", "exit 0", "echo noise", '"$@"; exit 255'])
def test_a_broken_connection_is_unreachable(tmp_path, fake_ssh, body):
    fake_ssh(body)
    assert relay._read_over_ssh({"ssh": "mac-b", "badge": str(tmp_path / "x")})[0] == "unreachable"


def test_a_hanging_ssh_is_killed_with_its_helpers(tmp_path, fake_ssh, monkeypatch):
    monkeypatch.setattr(relay, "SSH_SECONDS", 1)
    fake_ssh(f"sleep 60 & echo $! > {tmp_path}/helper; sleep 60")
    started = time.monotonic()
    assert relay._read_over_ssh({"ssh": "mac-b", "badge": "/x"})[0] == "unreachable"
    assert time.monotonic() - started < 20
    helper = int((tmp_path / "helper").read_text())
    for _ in range(50):
        if subprocess.run(["ps", "-p", str(helper), "-o", "stat="], capture_output=True).stdout.strip() in (b"", b"Z"):
            break
        time.sleep(0.1)
    else:
        pytest.fail("the helper outlived ssh")


# --- the real script, end to end ------------------------------------------------------------


@pytest.fixture
def listener():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.seen.append((self.path, json.loads(body)))
            self.send_response(self.server.answer)
            if self.server.answer == 302:
                self.send_header("Location", "/elsewhere")
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.answer = [], 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def installed(tmp_path, listener):
    inbox = tmp_path / "inbox.md"
    inbox.write_text("# inbox\n")
    config = {
        "state_dir": str(tmp_path / "state"),
        "inbox": str(inbox),
        "to": "@on-call",
        "webhook_url": f"http://127.0.0.1:{listener.server_port}/{SECRET}",
        "macs": [{"label": f"Mac {x}", "badge": str(tmp_path / f"{x}.json")} for x in "AB"],
    }
    path = tmp_path / "relay.json"
    path.write_text(json.dumps(config))
    path.chmod(0o600)
    (tmp_path / "A.json").write_text(badge(time.time(), RED, message="private words"))
    (tmp_path / "B.json").write_text(badge(time.time(), AMBER))

    def run(*args):
        done = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--config", str(path), *args],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert SECRET not in done.stdout + done.stderr
        return done

    run.config, run.path, run.inbox, run.tmp = config, path, inbox, tmp_path
    return run


def test_end_to_end(installed, listener):
    done = installed()
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert "Mac A: NEW critical outcome_ingest: private words" in installed.inbox.read_text()
    counts = {"new": 1, "cleared": 0, "still_red": 0}
    group = {"mac": "Mac A", "new": ["outcome_ingest"], "cleared": [], "still_red": [], "counts": counts}
    assert listener.seen == [(f"/{SECRET}", {"macs": [group]})]
    before = installed.inbox.read_text()
    assert installed().returncode == 0
    assert installed.inbox.read_text() == before
    assert len(listener.seen) == 1
    for path in (installed.tmp / "state").iterdir():
        assert path.stat().st_mode & 0o077 == 0
        assert SECRET not in path.read_text()


@pytest.mark.parametrize("answer", [302, 404, 500])
def test_only_a_2xx_answer_counts_as_delivered(installed, listener, answer):
    listener.answer = answer
    done = installed()
    assert done.returncode == 1
    assert f"webhook failed (HTTP {answer})" in done.stderr
    listener.answer = 204
    assert installed().returncode == 0
    assert len(listener.seen) == 2
    assert installed.inbox.read_text().count("###") == 1


def test_an_unexpected_failure_is_named_without_its_message(installed, monkeypatch, capsys):
    def explode(cfg, now):
        raise RuntimeError(cfg["webhook_url"])

    monkeypatch.setattr(relay, "run_pass", explode)
    monkeypatch.setattr(relay.signal, "alarm", lambda seconds: None)
    before = os.umask(0o022)
    try:
        assert relay.main(["--config", str(installed.path)]) == 1
    finally:
        os.umask(before)
    captured = capsys.readouterr()
    assert "RuntimeError" in captured.err
    assert SECRET not in captured.out + captured.err


def test_the_test_entry_is_marked_and_leaves_no_state(installed, listener):
    done = installed("--test")
    assert (done.returncode, done.stdout) == (0, "TEST: inbox ok; webhook ok\n")
    assert "TEST: 1 new" in installed.inbox.read_text()
    assert listener.seen[0][1]["macs"][0]["mac"] == "TEST"
    assert not (installed.tmp / "state").exists()


def test_the_install_check_names_each_part_and_sends_nothing(installed, listener):
    done = installed("--install-check")
    assert done.returncode == 0
    assert done.stdout.count("\n") == 1
    for part in ("config ok", "state ok", "Mac A ok (1 critical, 0 warning)", "Mac B ok", "inbox ok", "webhook ok"):
        assert part in done.stdout
    installed.inbox.unlink()
    (installed.tmp / "B.json").unlink()
    done = installed("--install-check")
    assert done.returncode == 1
    assert "Mac B FAILED" in done.stdout and "inbox FAILED (FileNotFoundError)" in done.stdout
    assert listener.seen == []


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604])
def test_a_config_others_can_read_is_refused(installed, mode):
    installed.path.chmod(mode)
    done = installed()
    assert done.returncode == 2
    assert "config refused" in done.stderr and "600" in done.stderr


@pytest.mark.parametrize(
    "change",
    [
        {"webhook_url": f"http://hooks.example.com/{SECRET}"},
        {"webhook_url": f"https://hooks.example.com:x/{SECRET}"},
        {"webhook_url": f"https:///{SECRET}"},
        {"webhook_url": 7},
        {"webhook_url": f"https://hooks.example.com/{SECRET}\n"},
        {"inbox": "inbox.md"},
        {"macs": []},
        {"macs": [{"label": "relay", "badge": "/a"}]},
        {"macs": [{"label": "Mac A", "badge": "/a"}, {"label": "mac a", "badge": "/b"}]},
        {"macs": [{"label": "Mac A", "badge": "/a", "ssh": "-oProxyCommand=x"}]},
        {"to": "@on-call\n### someone else"},
        {"extra": 1},
    ],
)
def test_a_config_that_makes_no_sense_is_refused(installed, change):
    installed.path.write_text(json.dumps({**installed.config, **change}))
    done = installed()
    assert done.returncode == 2
    assert "config refused" in done.stderr


def test_the_example_config_and_the_launch_agent_are_usable(tmp_path):
    example = tmp_path / "example.json"
    example.write_text((FLEET / "alert-relay.example.json").read_text())
    example.chmod(0o600)
    assert len(relay.load_config(example)["macs"]) == 2
    agent = plistlib.loads((FLEET / "com.etanhey.brainlayer-alert-relay.plist").read_bytes())
    assert agent["StartInterval"] == relay.PASS_INTERVAL == 120
    assert agent["ProcessType"] == "Interactive"
    assert not {"Nice", "LowPriorityIO", "LowPriorityBackgroundIO"} & set(agent)
