"""Real CLI, temporary home, no launchd or supervisor traffic."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Thread

import pytest
from typer.testing import CliRunner

from brainlayer import cli
from brainlayer.pause import pause_sentinel_state


@pytest.fixture
def control(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_SOCKET", raising=False)
    path = tmp_path / "pause.sentinel"
    commands = []
    monkeypatch.setattr(cli, "_run_launchctl", lambda args: commands.append(args) or 0)

    def run(action, *args):
        return CliRunner().invoke(cli.app, [action, "--pause-sentinel-path", str(path), *args])

    return path, commands, run


def test_independent_ends(control):
    path, _, run = control
    now = datetime.now(UTC)
    end = (now + timedelta(hours=2)).isoformat()
    path.write_text(json.dumps(dict(labels=["one"], reason="copy", expires_at=end)))
    result = run("pause", "--label", "one", "--label", "two", "--ttl-seconds", "60")
    assert result.exit_code == 0, result.output
    row = json.loads(path.read_text())
    assert row["expires_at"] == end and row["reason"] == "copy"
    assert row["labels"] == ["one", "two"]
    assert pause_sentinel_state(path, now + timedelta(minutes=2))[0]["labels"] == ["one"]
    assert run("pause", "--label", "two", "--ttl-seconds", "10800").exit_code == 0
    assert pause_sentinel_state(path, now + timedelta(minutes=130))[0]["labels"] == ["two"]


def test_selective_resume(control):
    path, commands, run = control
    path.write_text(json.dumps(dict(labels=["one", "two"], reason="copy")))
    result = run("resume", "--label", "two")
    assert result.exit_code == 0, result.output
    row = json.loads(path.read_text())
    assert row["labels"] == ["one"] and row["reason"] == "copy" and "expires_at" not in row
    assert [Path(cmd[-1]).name for cmd in commands if cmd[1] == "bootstrap"] == ["two.plist"]
    commands.clear()
    assert run("resume", "--label", "missing").exit_code != 0
    assert not commands and path.exists()


@pytest.mark.parametrize("action", ["pause", "resume"])
@pytest.mark.parametrize("raw", [b"{", b"{}", b'{"labels":[1]}', b'{"labels":["one"],"expires_at":"?"}', b"\xff"])
def test_bad_hold_survives(control, raw, action):
    path, commands, run = control
    path.write_bytes(raw)
    result = run(action, *(["--label", "two"] if action == "pause" else []))
    assert result.exit_code != 0 and "sentinel" in result.output
    assert path.read_bytes() == raw and not commands


def test_supervised_batch(control, tmp_path):
    path, commands, run = control
    journal = tmp_path / ".local/share/brainlayer/supervisor/migration.json"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"phase":"migrated"}')
    journal.chmod(0o600)
    result = run("pause", "--label", "one", "--label", "com.brainlayer.watch")
    assert result.exit_code != 0 and "NOT paused: one, com.brainlayer.watch" in result.output
    assert "has no end" in result.output
    assert "control.sock" in result.output and "watch" in result.output
    assert not commands and not path.exists()


def test_atomic_expired_replacement(control, monkeypatch):
    path, _, run = control
    original = '{"labels":["old"],"expires_at":"2000-01-01T00:00:00Z"}'
    path.write_text(original)
    replace = os.replace
    observed = []

    def observe(src, dst):
        if dst == path:
            assert path.read_text() == original and path.parent == Path(src).parent
            observed.append(json.loads(Path(src).read_text())["labels"])
        replace(src, dst)

    monkeypatch.setattr(os, "replace", observe)
    result = run("pause", "--label", "new")
    assert result.exit_code == 0, result.output
    assert observed == [["new"]]


def test_simultaneous_pauses(control, monkeypatch):
    path, _, _ = control
    first, release, second = Event(), Event(), Event()

    def launch(args):
        if args[-1].endswith("/one"):
            first.set()
            assert release.wait(5)
        else:
            second.set()
        return 0

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    a, b = [Thread(target=cli.pause_command, args=([name], path, 60)) for name in ("one", "two")]
    a.start()
    try:
        assert first.wait(5)
        b.start()
        assert not second.wait(0.2)
    finally:
        release.set()
        a.join(5)
        b.join(5)
    assert second.is_set() and json.loads(path.read_text())["labels"] == ["one", "two"]


def test_repeat_skips_unloaded_job_and_reports_other_failures(control, monkeypatch):
    path, commands, run = control
    path.write_text('{"labels":["already-down"]}')

    def launch(args):
        commands.append(args)
        if args[-1].endswith("/already-down"):
            return 113
        return 1 if args[-1].endswith("/failed") else 0

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    result = run("pause", "--label", "already-down", "--label", "failed", "--label", "new")
    assert result.exit_code == 1 and "failed" in result.output
    assert [Path(cmd[-1]).name for cmd in commands if cmd[1] == "bootout"] == ["failed", "new"]
    assert json.loads(path.read_text())["labels"] == ["already-down", "failed", "new"]


@pytest.mark.parametrize("bootout", [3, 113])
def test_pausing_a_job_that_is_already_down_succeeds(control, monkeypatch, bootout):
    path, commands, run = control

    def launch(args):
        commands.append(args[1])
        return bootout if args[1] == "bootout" else 113

    monkeypatch.setattr(cli, "_run_launchctl", launch)
    result = run("pause", "--label", "down")
    assert result.exit_code == 0, result.output
    assert commands == ["bootout", "print"]
    assert json.loads(path.read_text())["labels"] == ["down"]


def test_a_shorter_pause_says_which_end_applies(control):
    path, _, run = control
    end = (datetime.now(UTC) + timedelta(hours=9)).replace(microsecond=0).isoformat()
    path.write_text(json.dumps(dict(labels=["one"], expires_at=end)))
    result = run("pause", "--label", "one", "--ttl-seconds", "60")
    assert result.exit_code == 0 and f"until={end}" in result.output


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_refuse_dangling_sentinel(control, action):
    path, commands, run = control
    missing = path.with_name("missing")
    path.symlink_to(missing)
    result = run(action, *(["--label", "two"] if action == "pause" else []))
    assert result.exit_code != 0 and "sentinel" in result.output
    assert path.is_symlink() and not missing.exists() and not commands
