"""Consolidated log discovery, first-cut preservation and local T3 alarm output."""

import io
import json
import logging
import plistlib
import sys

import pytest

from brainlayer import alarm, log_cap, t3_linkage_alarm, t3_provenance, telemetry
from tests._clock import patch_clock


@pytest.fixture
def migrated(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    agents = home / "Library/LaunchAgents"
    agents.mkdir(parents=True)
    control = home / ".local/share/brainlayer/supervisor"
    control.mkdir(parents=True)
    journal = control / "migration.json"
    journal.write_text('{"phase":"migrated"}')
    journal.chmod(0o600)
    label = "com.brainlayer.daemon"
    (agents / f"{label}.plist").write_bytes(
        plistlib.dumps({"Label": label, "StandardErrorPath": str(home / "daemon.log")})
    )
    return agents, control / "jobs.json"


def test_default_cap_discovers_archived_job(migrated, tmp_path):
    agents, manifest = migrated
    path = tmp_path / "watch.err.log"
    path.write_bytes(b"x" * 120)
    label = "com.brainlayer.watch"
    plist = {"Label": label, "ProgramArguments": ["unused"], "KeepAlive": True, "StandardErrorPath": str(path)}
    manifest.write_text(json.dumps({label: {"enabled": True, "plist": plist}}))
    manifest.chmod(0o600)
    with path.open("ab", buffering=0) as writer:
        assert log_cap.cap_job_logs(agents, max_bytes=100, keep_bytes=10) == [path]
        writer.write(b"next")
    assert path.read_bytes() == b"x" * 10 + b"next"


def test_missing_manifest_fails_loudly(migrated, monkeypatch, capsys):
    agents, manifest = migrated
    monkeypatch.setattr(sys, "argv", ["log-cap", "--agents-dir", str(agents)])
    with pytest.raises(SystemExit) as failure:
        log_cap.main()
    assert failure.value.code == 1
    assert str(manifest) in capsys.readouterr().err


@pytest.mark.parametrize("damaged", ["jobs", "journal"])
def test_a_damaged_supervisor_file_is_an_error_but_known_logs_are_still_cut(migrated, tmp_path, damaged):
    agents, manifest = migrated
    (manifest if damaged == "jobs" else manifest.with_name("migration.json")).write_text("{")
    manifest.touch()
    manifest.chmod(0o600)
    known = tmp_path / "daemon.log"
    known.write_bytes(b"d" * 120)
    with pytest.raises(RuntimeError, match="supervised jobs" if damaged == "jobs" else "who runs the jobs"):
        log_cap.cap_job_logs(agents, max_bytes=100, keep_bytes=10)
    assert known.stat().st_size == 10


def test_a_named_backup_receipt_in_the_frozen_folder_is_still_capped(migrated, tmp_path):
    agents, manifest = migrated
    manifest.write_text("{}")
    manifest.chmod(0o600)
    logs = tmp_path.resolve() / ".local/share/brainlayer/logs"
    logs.mkdir()
    receipt, frozen = logs / "backup-daily.log", logs / "watch.err"
    for path in (receipt, frozen):
        path.write_text((json.dumps({"diagnostic": "x" * 20}) + "\n") * 10)
    before = frozen.stat().st_size
    assert not log_cap._cap_file(frozen, max_bytes=100, keep_bytes=50)
    assert log_cap._cap_file(receipt, max_bytes=100, keep_bytes=50, line_safe=True)
    assert receipt.stat().st_size <= 100 and frozen.stat().st_size == before


def oversized(path):
    with path.open("wb") as out:
        out.write(b"first")
        out.seek(51 * 1024 * 1024)
        out.write(b"last")


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clone")
def test_real_clone_once_and_never_recut(tmp_path, capsys):
    path = tmp_path / "watch.err.log"
    oversized(path)
    assert log_cap._cap_file(path, max_bytes=100, keep_bytes=4)
    (saved,) = tmp_path.glob("watch.err.log.before-limit-*")
    assert str(saved) in capsys.readouterr().err
    assert saved.stat().st_size == 51 * 1024 * 1024 + 4
    with saved.open("rb") as original:
        assert original.read(5) == b"first"
        original.seek(-4, 2)
        assert original.read() == b"last"
    assert path.read_bytes() == b"last"
    oversized(path)
    assert log_cap._cap_file(path, max_bytes=100, keep_bytes=4)
    assert list(tmp_path.glob("watch.err.log.before-limit-*")) == [saved]
    assert not log_cap._cap_file(saved, max_bytes=100, keep_bytes=4)


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS clone")
def test_a_refused_cut_is_saved_again_before_lines_can_fall_between(tmp_path, monkeypatch):
    path = tmp_path / "watch.err.log"
    oversized(path)
    pread = log_cap.os.pread

    def busy(fd, size, offset):
        data = pread(fd, size, offset)
        with path.open("ab") as writer:
            writer.write(b"more")
        return data

    monkeypatch.setattr(log_cap.os, "pread", busy)
    with pytest.raises(OSError, match="grew"):
        log_cap._cap_file(path, max_bytes=100, keep_bytes=4)
    monkeypatch.setattr(log_cap.os, "pread", pread)
    with path.open("ab") as writer:
        writer.write(b"MIDDLE" + b"tail")
    assert log_cap._cap_file(path, max_bytes=100, keep_bytes=4)
    assert path.read_bytes() == b"tail"
    newest = max(tmp_path.glob("watch.err.log.before-limit-*"), key=lambda item: item.stat().st_size)
    with newest.open("rb") as saved:
        saved.seek(-10, 2)
        assert saved.read() == b"MIDDLEtail"


def test_a_log_that_grows_once_during_the_read_is_still_cut(tmp_path, monkeypatch):
    path = tmp_path / "watch.err.log"
    path.write_bytes(b"x" * 120)
    pread, grown = log_cap.os.pread, []

    def once(fd, size, offset):
        data = pread(fd, size, offset)
        if not grown:
            grown.append(1)
            with path.open("ab") as writer:
                writer.write(b"late")
        return data

    monkeypatch.setattr(log_cap.os, "pread", once)
    assert log_cap._cap_file(path, max_bytes=100, keep_bytes=8)
    assert path.read_bytes() == b"xxxxlate"


def test_clone_failure_leaves_original(tmp_path, monkeypatch):
    path = tmp_path / "watch.err.log"
    oversized(path)

    def fail(*args):
        raise OSError("clone unavailable")

    monkeypatch.setattr(log_cap, "_clone", fail, raising=False)
    with pytest.raises(OSError, match="clone"):
        log_cap._cap_file(path, max_bytes=100, keep_bytes=4)
    assert path.stat().st_size == 51 * 1024 * 1024 + 4


def capture_output(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(alarm.logger, "handlers", [logging.StreamHandler(stream)])
    monkeypatch.setattr(alarm.logger, "propagate", False)
    events = []
    monkeypatch.setattr(telemetry, "emit", lambda dataset, event: events.append(event) or True)
    return stream, events


def test_identity_retries_keep_every_exception_and_telemetry(tmp_path, monkeypatch):
    stream, events = capture_output(monkeypatch)
    now = [0]
    if hasattr(alarm, "time"):
        patch_clock(monkeypatch, alarm, monotonic=lambda: now[0])
    source = tmp_path / "invalid.jsonl"

    def check(path, header):
        with pytest.raises(alarm.BrainLayerAlarm, match="t3_session_identity_invalid"):
            t3_provenance.codex_header_identity(path, header=(header, 10))

    for _ in range(3):
        check(source, {})
    check(tmp_path / "other", {})
    now[0] = 3600
    check(source, {})
    check(source, {"type": "session_meta", "payload": {"id": "wrong"}})
    assert len(events) == 6
    assert events[0] == events[4] and events[5] != events[4]
    assert stream.getvalue().count("BRAINLAYER_ALARM") == 4
    assert "again 2 times" in stream.getvalue()


def test_pending_keeps_durable_state_and_emission_counts(tmp_path, monkeypatch):
    stream, events = capture_output(monkeypatch)
    now = [10000]
    patch_clock(monkeypatch, t3_linkage_alarm, time=lambda: now[0])
    monkeypatch.setattr(t3_linkage_alarm, "status_directory", lambda: tmp_path / "status")

    def check(session):
        with pytest.raises(alarm.BrainLayerAlarm, match="t3_runtime_linkage_pending"):
            t3_linkage_alarm.observe(tmp_path / "file", session, [], pending=True)

    for _ in range(4):
        check("first")
    now[0] += 3600
    check("first")
    check("second")
    assert [e["context"]["emission_reason"] for e in events] == ["changed", "hourly_reminder", "changed"]
    assert sum(row["observed"] for row in t3_linkage_alarm.alarm_counts()) == 6
    (status,) = (tmp_path / "status").glob("*.json")
    assert json.loads(status.read_text())["state"] == "pending"
    assert stream.getvalue().count("BRAINLAYER_ALARM") == 3
    assert "again 3 times" in stream.getvalue()


def test_distinct_logging_and_stderr_both_receive_first_alarm(tmp_path, monkeypatch):
    stderr, events = capture_output(monkeypatch)
    other = io.StringIO()
    monkeypatch.setattr(alarm.logger, "handlers", [logging.StreamHandler(other)])
    for _ in range(2):
        with pytest.raises(alarm.BrainLayerAlarm):
            t3_provenance.codex_header_identity(tmp_path / "broken", header=({}, 10))
    assert len(events) == 2
    assert stderr.getvalue() == other.getvalue()
    assert stderr.getvalue().count("BRAINLAYER_ALARM") == 1


def test_default_cap_skips_frozen_and_receipt_logs(migrated, tmp_path):
    agents, manifest = migrated
    old = tmp_path / ".local/share/brainlayer/logs/watch.err.log"
    old.parent.mkdir()
    receipt = tmp_path / "backup-daily.log"
    for path in (old, receipt):
        path.write_bytes(b"x" * 110)
    label = "com.brainlayer.watch"
    plist = {
        "Label": label,
        "KeepAlive": True,
        "ProgramArguments": ["unused"],
        "StandardErrorPath": str(old),
        "StandardOutPath": str(receipt),
    }
    manifest.write_text(json.dumps({label: {"enabled": True, "plist": plist}}))
    manifest.chmod(0o600)
    assert log_cap.cap_job_logs(agents, manifest_path=manifest, max_bytes=100, keep_bytes=10) == []
    assert old.stat().st_size == receipt.stat().st_size == 110


def test_growth_during_tail_read_defers_cut(tmp_path, monkeypatch):
    import os

    path = tmp_path / "watch.err.log"
    before = b"data\n" * 30
    path.write_bytes(before)
    pread = os.pread

    writes = 0

    def concurrent_read(*args):
        nonlocal writes
        result = pread(*args)
        with path.open("ab") as writer:
            writer.write(b"late\n")
            writes += 1
        return result

    monkeypatch.setattr(os, "pread", concurrent_read)
    with pytest.raises(OSError, match="grew"):
        log_cap._cap_file(path, max_bytes=100, keep_bytes=10)
    after = path.read_bytes()
    assert writes == 6
    assert after == before + b"late\n" * writes


@pytest.mark.parametrize("grow_again", [False, True])
def test_saved_end_covers_retried_tail(tmp_path, monkeypatch, grow_again):
    path = tmp_path / "watch.log"
    original = b"line\n" * 24
    middle = b"MIDDLE\nend\n"
    path.write_bytes(original)
    monkeypatch.setattr(log_cap, "SAVE_BEFORE_CUT_BYTES", 100)
    monkeypatch.setattr(log_cap, "_clone", lambda fd, target: target.write_bytes(path.read_bytes()))
    with path.open("rb") as source:
        log_cap._save_first_large_log(source.fileno(), path, path.stat(), len(middle))
    with path.open("ab") as writer:
        writer.write(middle)

    pread = log_cap.os.pread
    additions = [b"newest\n", b"another long line\n"] if grow_again else [b"newest\n"]
    pending = iter(additions)

    def append_after_read(*args):
        data = pread(*args)
        if line := next(pending, None):
            with path.open("ab") as writer:
                writer.write(line)
        return data

    monkeypatch.setattr(log_cap.os, "pread", append_after_read)
    if grow_again:
        with pytest.raises(OSError, match="intact"):
            log_cap._cap_file(path, max_bytes=100, keep_bytes=len(middle))
        assert path.read_bytes() == original + middle + b"".join(additions)
    else:
        assert log_cap._cap_file(path, max_bytes=100, keep_bytes=len(middle))
        assert path.read_bytes() == (middle + additions[0])[-len(middle) :]
        assert any(middle in saved.read_bytes() for saved in tmp_path.glob("watch.log.before-limit-*"))
    assert len(list(tmp_path.glob("watch.log.before-limit-*"))) == 2


def test_a_log_that_grows_past_the_saved_size_is_saved_before_its_cut(tmp_path, monkeypatch):
    path = tmp_path / "watch.log"
    path.write_bytes(b"line\n" * 24)
    monkeypatch.setattr(log_cap, "SAVE_BEFORE_CUT_BYTES", 120)
    monkeypatch.setattr(log_cap, "_clone", lambda fd, target: target.write_bytes(path.read_bytes()))
    pread = log_cap.os.pread
    pending = iter([b"late\n"])

    def append_after_read(*args):
        data = pread(*args)
        if line := next(pending, None):
            with path.open("ab") as writer:
                writer.write(line)
        return data

    monkeypatch.setattr(log_cap.os, "pread", append_after_read)
    with pytest.raises(OSError, match="next pass"):
        log_cap._cap_file(path, max_bytes=100, keep_bytes=10)
    whole = b"line\n" * 24 + b"late\n"
    assert path.read_bytes() == whole
    assert log_cap._cap_file(path, max_bytes=100, keep_bytes=10)
    (saved,) = tmp_path.glob("watch.log.before-limit-*")
    assert saved.read_bytes() == whole


def test_self_link_does_not_block_later_log(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    agents = tmp_path / "agents"
    agents.mkdir()
    link = tmp_path / "a.log"
    link.symlink_to(link.name)
    later = tmp_path / "z.log"
    later.write_bytes(b"z" * 120)
    label = "com.brainlayer.watch"
    plist = {"Label": label, "StandardErrorPath": str(link), "StandardOutPath": str(later)}
    (agents / f"{label}.plist").write_bytes(plistlib.dumps(plist))
    with pytest.raises(RuntimeError) as error:
        log_cap.cap_job_logs(agents, max_bytes=100, keep_bytes=10)
    assert later.stat().st_size == 10
    assert len(str(error.value).splitlines()) == 1
    assert "refusing symlink" in str(error.value)
