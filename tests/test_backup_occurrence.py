"""Isolated M4 reservation, restart and dated proof contracts."""

import datetime as dt
import hashlib
import json
import os
import plistlib
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

DAY = dt.date(2026, 12, 4)


def clock(hour, minute=0, *, day=DAY):
    return dt.datetime.combine(day, dt.time(hour, minute)).astimezone()


def install_schedule(home, time="14:00", *, enabled=True):
    label = "com.brainlayer.maintenance"
    plist = home / "Library/LaunchAgents" / f"{label}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    daily = dt.time.fromisoformat(time)
    config = {"Label": label}
    if enabled:
        config["StartCalendarInterval"] = {"Hour": daily.hour, "Minute": daily.minute}
    raw = plistlib.dumps(config)
    plist.write_bytes(raw)
    receipt = home / ".local/share/brainlayer/supervisor/migration.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    receipt.write_text(
        json.dumps(
            {
                "phase": "migrated",
                "backup_schedule": {"time": time, "enabled": enabled},
                "published_files": {plist.name: raw.hex()},
                "published_sha256": {plist.name: digest},
                "configuration_sha256": {label: digest},
            }
        )
    )
    receipt.chmod(0o600)
    return receipt


def run_probe(home, when):
    source = Path(__file__).resolve().parents[1] / "src"
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import datetime, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "from brainlayer.backup_priority import check; "
            "raise SystemExit(check(Path(sys.argv[2]), datetime.datetime.fromisoformat(sys.argv[3])))",
            str(source),
            str(home),
            when.isoformat(),
        ],
        cwd=home,
        capture_output=True,
        timeout=10,
        check=False,
    )


def test_priority_probe_tracks_move_off_and_due_boundary(tmp_path):
    install_schedule(tmp_path)
    assert run_probe(tmp_path, clock(13, 54)).returncode == 0
    assert run_probe(tmp_path, clock(13, 55)).returncode == 75
    assert run_probe(tmp_path, clock(14)).returncode == 75
    install_schedule(tmp_path, "16:30")
    assert run_probe(tmp_path, clock(13, 55)).returncode == 0
    assert run_probe(tmp_path, clock(16, 25)).returncode == 75
    assert run_probe(tmp_path, clock(16, 30)).returncode == 75
    install_schedule(tmp_path, "16:30", enabled=False)
    assert run_probe(tmp_path, clock(16, 30)).returncode == 0


def test_probe_refuses_unavailable_and_uncommitted_schedule(tmp_path):
    path = install_schedule(tmp_path)
    journal = json.loads(path.read_text())
    path.write_text(json.dumps(journal | {"phase": "migrating", "backup_schedule_pending": {"enabled": False}}))
    assert run_probe(tmp_path, clock(14)).returncode == 2
    path.write_text("invalid")
    reply = run_probe(tmp_path, clock(14))
    assert reply.returncode == 2
    assert not reply.stdout and not reply.stderr


def test_probe_gives_midnight_start_its_full_priority_window(tmp_path, monkeypatch):
    from brainlayer.backup_priority import database_identity, occurrence_path

    monkeypatch.setenv("BRAINLAYER_DB", str(tmp_path / "db"))
    install_schedule(tmp_path, "00:02")
    assert run_probe(tmp_path, clock(23, 56)).returncode == 75  # today's pending

    path = occurrence_path(tmp_path / ".local/share/brainlayer/supervisor/calendar")
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            {
                "due": "2026-12-04T00:02:00",
                "database": database_identity(),
                "snapshot_created_at": clock(0, 40).isoformat(),
                "offsite_verified": True,
                "offsite_snapshot_created_at": clock(0, 40).isoformat(),
                "cause": "",
            }
        )
    )
    path.chmod(0o600)
    assert run_probe(tmp_path, clock(23, 56)).returncode == 0
    assert run_probe(tmp_path, clock(23, 57)).returncode == 75


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    install_schedule(home)
    from brainlayer.backup_priority import CONTROL

    calendar = home / CONTROL / "calendar"
    calendar.mkdir(mode=0o700)
    alerts = tmp_path / "job-alerts.json"
    inbox = tmp_path / "orc-inbox.md"
    inbox.write_text("# Isolated inbox\n")
    log = tmp_path / "backup-journal.jsonl"
    db = tmp_path / "brainlayer.db"
    env = tmp_path / "brainlayer.env"
    env.write_text("BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS=4800\n")
    monkeypatch.setenv("BRAINLAYER_JOB_ALERT_PATH", str(alerts))
    monkeypatch.setenv("BRAINLAYER_BACKUP_MISSED_INBOX", str(inbox))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(log))
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(tmp_path / "staging"))
    monkeypatch.setenv("BRAINLAYER_MACHINE_ID", "m4-fixture")
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_ENV_FILE", str(env))
    monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_FOLDER", "BrainLayer/fixture")
    return home, calendar, alerts, inbox, log, db


def receipt(log, db, created, *, verified=False, recorded=None, name=None):
    staging = log.with_name("staging")
    staging.mkdir(exist_ok=True)
    snapshot = staging / (name or f"{created.date()}.db.zst")
    snapshot.write_bytes(b"archive fixture")
    row = {
        "db": str(db),
        "snapshot": str(snapshot),
        "local_artifact": {
            "path": str(snapshot.resolve()),
            "size": snapshot.stat().st_size,
            "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
        "snapshot_created_at": created.isoformat(),
        "attempted_at": created.isoformat(),
        "recorded_at": (recorded or created).isoformat(),
        "machine_id": "m4-fixture",
        "drive_folder": "BrainLayer/fixture",
        "backup_log_provenance": "real",
        "local_verified": True,
        "local_integrity": "ok",
        "uploaded": verified,
        "verified": verified,
    }
    with log.open("a") as output:
        output.write(json.dumps(row) + "\n")
    return snapshot


def test_late_wake_reuses_exact_proof_only_after_due(deployment):
    from brainlayer import backup_occurrence as work

    home, calendar, _, _, log, db = deployment
    previous_day = DAY - dt.timedelta(days=1)
    receipt(log, db, clock(23, day=previous_day), verified=True)
    receipt(log, db.with_name("other.db"), clock(6), verified=True)
    assert work.reconcile(calendar, clock(13, 54)) is None
    assert run_probe(home, clock(13, 55)).returncode == 75
    pending = work.reconcile(calendar, clock(15, 15))
    assert pending["snapshot_created_at"] is None and not pending["offsite_verified"]
    receipt(log, db, clock(6, 37))
    assert dt.datetime.fromisoformat(work.reconcile(calendar, clock(15, 20))["snapshot_created_at"]) == clock(6, 37)
    assert run_probe(home, clock(15, 20)).returncode == 0
    assert run_probe(home, clock(14, day=DAY + dt.timedelta(days=1))).returncode == 75


def test_legacy_local_proof_survives_first_reconcile_after_midnight(deployment):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    work.reconcile(state, clock(14))
    receipt(log, db, clock(16), verified=True)
    row = json.loads(log.read_text())
    del row["recorded_at"]
    log.write_text(json.dumps(row) + "\n")
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    assert "Snapshot verified (captured 2026-12-04T16:00:00" in reason
    assert "Drive verification was not confirmed by midnight" in reason


def test_calendar_skips_snapshot_after_verified_morning_catchup(deployment, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from brainlayer import maintenance_calendar as calendar

    home, state, _, _, log, db = deployment
    created = clock(6, 24)
    receipt(log, db, created, verified=True, recorded=clock(8, 5))
    client = SimpleNamespace(path=home / "fixture.sock", request=lambda: {}, _disabled=lambda *_a, **_k: set())
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    phases = []

    async def execute(step, env, **kwargs):
        phases.append(step.name)
        return 0

    monkeypatch.setattr(calendar, "_execute_step", execute)
    plan = calendar.calendar_steps(sys.executable, "/unused/brainlayer", home, DAY)
    assert (
        asyncio.run(calendar.run_calendar(plan, state, home / "logs", now_fn=lambda: clock(14), snapshot_schedule=True))
        == 0
    )
    assert "index" in phases
    assert "backup-snapshot" not in phases
    events = [json.loads(line) for line in (state / "runs.jsonl").read_text().splitlines()]
    (reused,) = [event for event in events if event["event"] == "snapshot-reused"]
    assert dt.datetime.fromisoformat(reused["snapshot_created_at"]) == created
    assert reused["offsite_verified"] is True


def test_missing_local_copy_does_not_satisfy_a_due_occurrence(deployment):
    from brainlayer import backup_occurrence as work

    home, calendar, _, _, log, db = deployment
    snapshot = receipt(log, db, clock(6, 37))
    snapshot.unlink()
    assert work.reconcile(calendar, clock(14))["snapshot_created_at"] is None
    assert run_probe(home, clock(14)).returncode == 75


@pytest.mark.parametrize("legacy", [False, True])
def test_same_day_database_switch_requires_new_proof(deployment, monkeypatch, legacy):
    from brainlayer import backup_occurrence as work
    from brainlayer import backup_priority as priority

    home, state, _, _, log, db = deployment
    receipt(log, db, clock(6), verified=True)
    assert work.reconcile(state, clock(14))["offsite_verified"]
    assert run_probe(home, clock(14)).returncode == 0
    if legacy:
        path = priority.occurrence_path(state)
        persisted = json.loads(path.read_text())
        persisted.pop("database", None)
        path.write_text(json.dumps(persisted))
        assert run_probe(home, clock(14)).returncode == 75
        assert work.reconcile(state, clock(14))["offsite_verified"]
    monkeypatch.setenv("BRAINLAYER_DB", str(db.with_name("new.db")))
    monkeypatch.setenv("BRAINLAYER_BACKUP_LOG_PATH", str(log.with_name("missing.jsonl")))
    persisted_before_probe = priority.occurrence_path(state).read_bytes()
    assert run_probe(home, clock(14)).returncode == 75
    assert priority.occurrence_path(state).read_bytes() == persisted_before_probe
    pending = work.reconcile(state, clock(14))
    assert pending["snapshot_created_at"] is None and not pending["offsite_verified"]


@pytest.mark.parametrize("replace_archive", [False, True])
def test_occurrence_proof_rejects_same_size_archive_changes(deployment, monkeypatch, replace_archive):
    from brainlayer import backup_daily as backup
    from brainlayer import backup_occurrence as work

    home, state, _, _, log, db = deployment
    archive = receipt(log, db, clock(6))
    older = receipt(log, db, clock(5), name="earlier.db.zst")
    real_hash = backup._upload_identity
    hashed = []

    def tracked_hash(path):
        hashed.append(path)
        return real_hash(path)

    monkeypatch.setattr(backup, "_upload_identity", tracked_hash)
    for _ in range(3):
        assert work.reconcile(state, clock(14))["snapshot_created_at"]
        assert run_probe(home, clock(14)).returncode == 0
    unchanged_calls = hashed.copy()
    # The periodic supervisor starts a fresh process, so an in-memory cache is insufficient.
    child = """
import datetime,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from brainlayer import backup_daily,backup_occurrence
def unexpected_hash(path):
    raise AssertionError('unchanged archive was rehashed after restart')
backup_daily._upload_identity=unexpected_hash
assert backup_occurrence.reconcile(Path(sys.argv[2]),datetime.datetime.fromisoformat(sys.argv[3]))['snapshot_created_at']
"""
    source = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [sys.executable, "-I", "-c", child, str(source), str(state), clock(14).isoformat()], timeout=10, check=True
    )
    older.unlink()
    damaged = archive.with_suffix(".new") if replace_archive else archive
    damaged.write_bytes(b"!" * archive.stat().st_size)
    if replace_archive:
        damaged.replace(archive)
    assert run_probe(home, clock(14)).returncode == 75
    assert work.reconcile(state, clock(14))["snapshot_created_at"] is None
    assert unchanged_calls == [archive, older]
    assert hashed == [archive, older, archive]


def test_existing_inbox_row_must_sync_before_outbox_clears(deployment, monkeypatch):
    from brainlayer import backup_occurrence as work

    _, state, _, inbox, _, _ = deployment
    real_sync = os.fsync
    syncs = []

    def fail_once(fd):
        if os.path.samestat(os.fstat(fd), inbox.stat()):
            syncs.append(fd)
            if len(syncs) == 1:
                raise OSError("synthetic inbox fsync failure")
        real_sync(fd)

    monkeypatch.setattr(os, "fsync", fail_once)
    work.reconcile(state, clock(14))
    next_day = clock(0, 1, day=DAY + dt.timedelta(days=1))
    work.reconcile(state, next_day)
    outbox = state / "backup-missed-delivery.json"
    assert json.loads(outbox.read_text())
    work.reconcile(state, next_day)
    assert len(syncs) == 2
    assert json.loads(outbox.read_text()) == {}
    assert inbox.read_text().count("[brainlayer-backup-missed") == 1


def test_warning_write_failure_keeps_outbox_after_successful_inbox_delivery(deployment, monkeypatch):
    from brainlayer import backup_occurrence as work

    _, state, alerts, inbox, _, _ = deployment
    work.reconcile(state, clock(14))
    next_day = clock(0, 1, day=DAY + dt.timedelta(days=1))
    outbox = state / "backup-missed-delivery.json"

    def fail_alert_write(key, reason, *, replace_reason):
        assert key == "backup-missed-day" and reason.startswith("2026-12-04 database backup missed.")
        assert replace_reason
        raise OSError("Synthetic warning write failure")

    with monkeypatch.context() as patch:
        patch.setattr(work, "report", fail_alert_write)
        work.reconcile(state, next_day)
    pending = json.loads(outbox.read_text())
    assert list(pending) == ["2026-12-04"]
    assert not alerts.exists()
    delivered = inbox.read_text()
    assert delivered.count("[brainlayer-backup-missed") == 1

    work.reconcile(state, next_day)
    assert json.loads(alerts.read_text()) == {"backup-missed-day": pending["2026-12-04"]}
    assert json.loads(outbox.read_text()) == {}
    assert inbox.read_text() == delivered


@pytest.mark.parametrize("interrupt", [False, True])
def test_inbox_short_writes_and_trailing_partial_row(tmp_path, monkeypatch, interrupt):
    from brainlayer import backup_occurrence as work

    inbox = tmp_path / "inbox.md"
    marker, body = b"- [brainlayer-backup-missed fixture 2026-12-04] ", b"missed on a synthetic host"
    unrelated = b"# Existing text\nAn unrelated unfinished line"
    inbox.write_bytes(unrelated)
    real_write = os.write
    calls = []

    def short_write(fd, chunk):
        calls.append(fd)
        if interrupt and len(calls) > 1:
            raise OSError("synthetic write interruption")
        return real_write(fd, chunk[: len(marker) + 4])

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", short_write)
        if interrupt:
            with pytest.raises(OSError):
                work._append_once(inbox, marker, body)
        else:
            work._append_once(inbox, marker, body)
    work._append_once(inbox, marker, body)
    assert inbox.read_bytes() == unrelated + b"\n" + marker + body + b"\n"


@pytest.mark.parametrize("keep_archive", [False, True])
def test_unreadable_rollover_cannot_keep_cached_drive_proof(deployment, keep_archive):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    archive = receipt(log, db, clock(6), verified=True)
    assert work.reconcile(state, clock(14))["offsite_verified"]
    revoked = json.loads(log.read_text()) | {"recorded_at": clock(17).isoformat(), "drive_md5_match": False}
    with log.open("a") as stream:
        stream.write("damaged line\n" + json.dumps(revoked) + "\n")
    if not keep_archive:
        archive.unlink()
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    if keep_archive:
        assert "Snapshot verified" in reason and "Drive verification was not confirmed" in reason
    else:
        assert "Snapshot unconfirmed. Drive verification unconfirmed." in reason


def test_missing_journal_does_not_keep_changed_local_archive_as_proof(deployment):
    from brainlayer import backup_occurrence as work

    home, state, alerts, _, log, db = deployment
    archive = receipt(log, db, clock(6))
    assert work.reconcile(state, clock(14))["snapshot_created_at"]
    log.unlink()
    archive.write_bytes(b"!" * archive.stat().st_size)
    assert run_probe(home, clock(15)).returncode == 75
    assert work.reconcile(state, clock(15))["snapshot_created_at"] is None
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    assert "Snapshot unconfirmed" in json.loads(alerts.read_text())["backup-missed-day"]


def test_rollover_skips_unattended_off_dates_and_keeps_enabled_misses(deployment):
    from brainlayer import backup_occurrence as work

    home, state, _, inbox, _, _ = deployment
    work.reconcile(state, clock(14))
    journal = install_schedule(home, "16:30")
    state_doc = json.loads(journal.read_text()) | {
        "backup_schedule_changed_at": clock(12, day=DAY + dt.timedelta(days=3)).isoformat(),
        "backup_schedule_history": [
            {"date": "2026-12-05", "time": None},
            {"date": "2026-12-07", "time": "16:30"},
        ],
    }
    journal.write_text(json.dumps(state_doc))
    following = clock(0, 1, day=DAY + dt.timedelta(days=4))
    work.reconcile(state, following)
    work.reconcile(state, following)
    dates = [line.split()[3] for line in inbox.read_text().splitlines() if line.startswith("- [brainlayer-")]
    assert dates == ["2026-12-04]", "2026-12-07]"]


@pytest.mark.parametrize("damaged", [False, True])
def test_rollover_distinguishes_missing_and_unreadable_receipts(deployment, damaged):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    work.reconcile(state, clock(14))
    if damaged:
        receipt(log, db, clock(16), verified=True)
        with log.open("a") as stream:
            stream.write("invalid receipt\n")
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    expected = "The backup receipt journal was unavailable at rollover" if damaged else work.NO_ATTEMPT
    assert expected in reason
    assert "Snapshot unconfirmed. Drive verification unconfirmed." in reason


@pytest.mark.parametrize("new_time", [None, "16:30"])
def test_rollover_uses_the_committed_same_day_schedule_revision(deployment, new_time):
    from brainlayer import backup_occurrence as work
    from brainlayer.backup_schedule import SCHEDULE_CHANGED

    home, state, alerts, inbox, _, _ = deployment
    occurrence = work.reconcile(state, clock(14))
    assert not work.finish_snapshot(state, occurrence, clock(14, 30), 75, None)
    journal = install_schedule(home, new_time or "14:00", enabled=new_time is not None)
    revision = json.loads(journal.read_text()) | {SCHEDULE_CHANGED: clock(15).isoformat()}
    journal.write_text(json.dumps(revision))

    next_day = DAY + dt.timedelta(days=1)
    assert work.reconcile(state, clock(0, 1, day=next_day)) is None
    saved = json.loads((state / "backup-occurrence.json").read_text())
    if new_time is None:
        assert saved.get("disabled") is True and saved["due"] == f"{next_day}T00:00:00"
        assert not alerts.exists()
        assert "[brainlayer-backup-missed" not in inbox.read_text()
    else:
        assert saved["due"] == f"{next_day}T{new_time}:00"
        reason = json.loads(alerts.read_text())["backup-missed-day"]
        assert work.NO_ATTEMPT in reason
        assert inbox.read_text().count("[brainlayer-backup-missed") == 1


def test_midnight_publishes_once_after_restart(deployment):
    from brainlayer import backup_occurrence as work
    from brainlayer.job_alerts import report

    home, calendar, alerts, inbox, _, _ = deployment
    occurrence = work.reconcile(calendar, clock(14))
    report("backup-snapshot", "last cause: heavy lock held by another lane (never cleared by backup)")
    assert not work.finish_snapshot(calendar, occurrence, clock(23, 57), 75, None)
    assert run_probe(home, clock(23, 59)).returncode == 75
    assert "backup-missed-day" not in json.loads(alerts.read_text())
    after_midnight = clock(0, 1, day=DAY + dt.timedelta(days=1))
    source = Path(__file__).resolve().parents[1] / "src"

    # Crash after the inbox append was synced but before the outbox can be cleared.
    child = """
import datetime, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from brainlayer import backup_occurrence
if sys.argv[4] == "before-outbox":
    atomic_write = backup_occurrence._atomic_write
    def interrupt_before_outbox(path, content):
        if path.name == "backup-missed-delivery.json":
            os._exit(85)
        atomic_write(path, content)
    backup_occurrence._atomic_write = interrupt_before_outbox
elif sys.argv[4] == "interrupt":
    append_once = backup_occurrence._append_once
    def interrupt_after_append(*args):
        append_once(*args)
        os._exit(86)
    backup_occurrence._append_once = interrupt_after_append
backup_occurrence.reconcile(Path(sys.argv[2]), datetime.datetime.fromisoformat(sys.argv[3]))
"""
    for mode, expected in (("before-outbox", 85), ("interrupt", 86), ("resume", 0), ("repeat", 0)):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                child,
                str(source),
                str(calendar),
                after_midnight.isoformat(),
                mode,
            ],
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == expected, result.stderr.decode()
        if mode == "before-outbox":
            assert json.loads((calendar / "backup-occurrence.json").read_text())["due"] == occurrence["due"]
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    assert "2026-12-04" in reason and "another lane held the heavy-work slot" in reason
    assert "Snapshot unconfirmed. Drive verification unconfirmed." in reason
    assert inbox.read_text().splitlines() == [
        "# Isolated inbox",
        f"- [brainlayer-backup-missed m4-fixture 2026-12-04] {reason}",
    ]
    assert run_probe(home, after_midnight).returncode == 0


def test_snapshot_and_drive_have_separate_midnight_proofs(deployment):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, inbox, log, db = deployment
    work.reconcile(calendar, clock(14))
    captured = clock(16)
    after_midnight = clock(0, 1, day=DAY + dt.timedelta(days=1))
    receipt(log, db, captured)
    receipt(log, db, captured, verified=True, recorded=after_midnight)
    assert work.reconcile(calendar, after_midnight) is None
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    assert "Snapshot verified (captured 2026-12-04T16:00:00" in reason
    assert "Drive verification was not confirmed by midnight" in reason
    assert inbox.read_text().count("[brainlayer-backup-missed") == 1


@pytest.mark.parametrize("check_before_midnight", [False, True])
def test_later_checksum_mismatch_revokes_saved_occurrence(deployment, check_before_midnight):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    receipt(log, db, clock(6), verified=True, recorded=clock(8))
    assert work.reconcile(state, clock(14))["offsite_verified"]
    mismatch = json.loads(log.read_text()) | {"recorded_at": clock(17).isoformat(), "drive_md5_match": False}
    with log.open("a") as stream:
        stream.write(json.dumps(mismatch) + "\n")
    if check_before_midnight:
        observed = work.reconcile(state, clock(18))
        assert not observed["offsite_verified"] and observed["snapshot_created_at"] is None
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    assert (
        "Snapshot unconfirmed. Drive verification unconfirmed." in json.loads(alerts.read_text())["backup-missed-day"]
    )


def test_next_day_revocation_does_not_rewrite_closed_day(deployment):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    receipt(log, db, clock(6), verified=True, recorded=clock(8))
    assert work.reconcile(state, clock(14))["offsite_verified"]
    midnight = clock(0, day=DAY + dt.timedelta(days=1))
    mismatch = json.loads(log.read_text()) | {"recorded_at": midnight.isoformat(), "drive_md5_match": False}
    with log.open("a") as stream:
        stream.write(json.dumps(mismatch) + "\n")
    work.reconcile(state, midnight)
    assert not alerts.exists() or "backup-missed-day" not in json.loads(alerts.read_text())


def test_legacy_drive_proof_observed_before_midnight_survives_rollover(deployment):
    from brainlayer import backup_occurrence as work

    _, state, alerts, _, log, db = deployment
    receipt(log, db, clock(6), verified=True)
    row = json.loads(log.read_text())
    del row["recorded_at"]
    log.write_text(json.dumps(row) + "\n")
    assert work.reconcile(state, clock(14))["offsite_verified"]
    work.reconcile(state, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    assert not alerts.exists() or "backup-missed-day" not in json.loads(alerts.read_text())


@pytest.mark.parametrize("inbox_deferred", [False, True])
def test_verified_day_retires_prior_warning_and_keeps_dated_inbox(deployment, inbox_deferred):
    from brainlayer import backup_occurrence as work
    from brainlayer.job_alerts import report

    _, calendar, alerts, inbox, log, db = deployment
    recovery_day = DAY + dt.timedelta(days=1)
    work.reconcile(calendar, clock(14))
    original_inbox = inbox
    if inbox_deferred:
        inbox = inbox.rename(inbox.with_name("inbox-unavailable.md"))
    work.reconcile(calendar, clock(0, 1, day=recovery_day))
    reason = json.loads(alerts.read_text())["backup-missed-day"]
    assert reason.startswith("2026-12-04 database backup missed.")
    report("unrelated-job", "An unrelated issue")

    receipt(log, db, clock(6, day=recovery_day), verified=True)
    assert work.reconcile(calendar, clock(14, day=recovery_day))["offsite_verified"]
    assert json.loads(alerts.read_text())["backup-missed-day"] == reason

    after_recovery = clock(0, 1, day=recovery_day + dt.timedelta(days=1))
    work.reconcile(calendar, after_recovery)
    assert json.loads(alerts.read_text()) == {"unrelated-job": "An unrelated issue"}
    if inbox_deferred:
        inbox.rename(original_inbox)
    for _ in range(2):
        work.reconcile(calendar, after_recovery)
    assert json.loads(alerts.read_text()) == {"unrelated-job": "An unrelated issue"}
    assert original_inbox.read_text().splitlines() == [
        "# Isolated inbox",
        f"- [brainlayer-backup-missed m4-fixture 2026-12-04] {reason}",
    ]
    subsequent_day = after_recovery + dt.timedelta(days=1)
    work.reconcile(calendar, subsequent_day)
    assert json.loads(alerts.read_text())["backup-missed-day"].startswith("2026-12-06 database backup missed.")
    assert original_inbox.read_text().count("[brainlayer-backup-missed") == 2


def test_recovery_is_retried_after_brainbar_alert_write_failure(deployment, monkeypatch):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, inbox, log, db = deployment
    recovery_day = DAY + dt.timedelta(days=1)
    work.reconcile(calendar, clock(14))
    work.reconcile(calendar, clock(0, 1, day=recovery_day))
    receipt(log, db, clock(6, day=recovery_day), verified=True)
    after_recovery = clock(0, 1, day=recovery_day + dt.timedelta(days=1))

    def fail_clear(key, reason):
        assert key == "backup-missed-day" and reason is None
        raise OSError("Alert write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(work, "report", fail_clear)
        work.reconcile(calendar, after_recovery)
    assert json.loads(alerts.read_text())["backup-missed-day"].startswith("2026-12-04 database backup missed.")
    work.reconcile(calendar, after_recovery)
    assert json.loads(alerts.read_text()) == {}
    assert inbox.read_text().count("[brainlayer-backup-missed") == 1


def test_verified_close_survives_interruption_before_cursor_advances(deployment, monkeypatch):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, inbox, log, db = deployment
    recovery_day = DAY + dt.timedelta(days=1)
    work.reconcile(calendar, clock(14))
    work.reconcile(calendar, clock(0, 1, day=recovery_day))
    receipt(log, db, clock(6, day=recovery_day), verified=True)
    after_recovery = clock(0, 1, day=recovery_day + dt.timedelta(days=1))

    def interrupt_advance(directory, occurrence):
        assert occurrence["due"].startswith("2026-12-06")
        raise OSError("Calendar cursor write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(work, "_save", interrupt_advance)
        with pytest.raises(OSError, match="Calendar cursor write interrupted"):
            work.reconcile(calendar, after_recovery)
    log.rename(log.with_suffix(".rotated"))
    work.reconcile(calendar, after_recovery)
    assert json.loads(alerts.read_text()) == {}
    assert inbox.read_text().count("[brainlayer-backup-missed") == 1


@pytest.mark.parametrize("recovery", ["failed", "snapshot-only", "revoked", "unreadable"])
def test_incomplete_recovery_keeps_warning_active(deployment, recovery):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, inbox, log, db = deployment
    recovery_day = DAY + dt.timedelta(days=1)
    work.reconcile(calendar, clock(14))
    work.reconcile(calendar, clock(0, 1, day=recovery_day))
    verified = recovery in {"revoked", "unreadable"}
    if recovery != "failed":
        receipt(log, db, clock(6, day=recovery_day), verified=verified)
    observed = work.reconcile(calendar, clock(14, day=recovery_day))
    assert observed["offsite_verified"] is verified
    if recovery == "failed":
        assert not work.finish_snapshot(calendar, observed, clock(16, day=recovery_day), 1, None)
    elif recovery == "revoked":
        mismatch = json.loads(log.read_text()) | {
            "recorded_at": clock(16, day=recovery_day).isoformat(),
            "drive_md5_match": False,
        }
        with log.open("a") as output:
            output.write(json.dumps(mismatch) + "\n")
    elif recovery == "unreadable":
        log.write_text("damaged receipt journal\n")

    assert json.loads(alerts.read_text())["backup-missed-day"].startswith("2026-12-04 database backup missed.")
    work.reconcile(calendar, clock(0, 1, day=recovery_day + dt.timedelta(days=1)))
    assert json.loads(alerts.read_text())["backup-missed-day"].startswith("2026-12-05 database backup missed.")
    assert inbox.read_text().count("[brainlayer-backup-missed") == 2


def test_inbox_retries_without_blocking_today_or_duplicating_brainbar(deployment):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, inbox, _, _ = deployment
    work.reconcile(calendar, clock(14))
    moved_inbox = inbox.with_name("inbox-unavailable.md")
    inbox.rename(moved_inbox)
    next_day = clock(14, 10, day=DAY + dt.timedelta(days=1))
    assert work.reconcile(calendar, next_day)["due"] == "2026-12-05T14:00:00"
    assert "2026-12-04" in json.loads(alerts.read_text())["backup-missed-day"]
    alert_times = alerts.with_name("job-alerts.times.json")
    original = alert_times.read_text()
    moved_inbox.rename(inbox)
    work.reconcile(calendar, next_day)
    work.reconcile(calendar, next_day)
    assert inbox.read_text().count("[brainlayer-backup-missed") == 1
    assert alert_times.read_text() == original


GATE_SCRIPT = """
import datetime as dt
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from brainlayer import backup_heavy_gate as gate
from brainlayer.job_alerts import report

wall = dt.datetime.fromisoformat(sys.argv[2])
class FrozenTime(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return wall.replace(tzinfo=None) if tz is None else wall.astimezone(tz)

elapsed = [0]
def sleep(seconds):
    if len(sys.argv) > 3 and elapsed[0] == 0:
        print("blocked", flush=True)
        assert input() == "continue"
    elapsed[0] += seconds

gate.datetime = FrozenTime
gate.time.monotonic = lambda: elapsed[0]
gate.time.sleep = sleep
gate._pressure_reason = lambda *args: None
gate._disk_reason = lambda *args, **kwargs: None
try:
    with gate.backup_heavy_gate(deadline=49 * 60, job_key="backup-snapshot"):
        assert (Path.home() / ".m4-heavy.lock" / "owner").is_file()
except gate.BackupGateDeferred as exc:
    report("backup-snapshot", str(exc), replace_reason=True)
    print(f"elapsed={elapsed[0]}")
    raise SystemExit(75)
"""

HOLDER_SCRIPT = """
import sys
from pathlib import Path
lock = Path(sys.argv[1])
lock.mkdir()
owner = lock / "owner"
owner.write_text("foreign lane custody")
print("held", flush=True)
assert sys.stdin.readline() == "release\\n"
assert owner.read_text() == "foreign lane custody"
owner.unlink()
lock.rmdir()
"""


def _reap_test_child(child):
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=2)


def _ready_lines(child, count, *, timeout=10):
    deadline = time.monotonic() + timeout
    fd = child.stdout.fileno()
    lines, line = [], bytearray()
    try:
        while len(lines) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise TimeoutError("Child readiness handshake did not complete")
            byte = os.read(fd, 1)
            if not byte:
                raise EOFError("Child exited before completing readiness")
            line.extend(byte)
            if byte == b"\n":
                lines.append(line.decode())
                line.clear()
    except BaseException:
        _reap_test_child(child)
        raise
    return lines


@pytest.mark.parametrize(("output", "count"), [(b"contention\n", 2), (b"hel", 1)])
def test_readiness_deadline_reaps_child_after_partial_handshake(output, count):
    with subprocess.Popen(
        [sys.executable, "-c", f"import os,time; os.write(1, {output!r}); time.sleep(60)"],
        stdout=subprocess.PIPE,
    ) as child:
        with pytest.raises(TimeoutError, match="handshake"):
            _ready_lines(child, count, timeout=0.5)
        assert child.returncode is not None


@pytest.mark.parametrize("mode", ["move", "off"])
def test_waiting_snapshot_revalidates_a_committed_schedule_change(deployment, monkeypatch, mode):
    home, _, _, _, _, _ = deployment
    lock = home / ".m4-heavy.lock"
    lock.mkdir()
    (lock / "owner").write_text("foreign lane")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(lock))
    monkeypatch.setenv("BRAINLAYER_SCHEDULED_BACKUP_DUE", "2026-12-04T14:00:00")
    source = Path(__file__).resolve().parents[1] / "src"
    waiter = subprocess.Popen(
        [sys.executable, "-I", "-c", GATE_SCRIPT, str(source), clock(14).isoformat(), "pause"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        contention, blocked = _ready_lines(waiter, 2)
        assert "held by another lane" in contention
        assert "blocked" in blocked
        install_schedule(home, "16:30" if mode == "move" else "14:00", enabled=mode == "move")
        stdout, stderr = waiter.communicate("continue\n", timeout=10)
        assert waiter.returncode == 75, stderr
        assert "elapsed=15" in stdout
        assert run_probe(home, clock(14)).returncode == 0
        assert run_probe(home, clock(16, 25)).returncode == (75 if mode == "move" else 0)
        assert (lock / "owner").read_text() == "foreign lane"
    finally:
        _reap_test_child(waiter)


def test_calendar_retries_after_gate_exhaustion_with_no_snapshot(deployment, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from brainlayer import backup_priority as priority
    from brainlayer import maintenance_calendar as calendar

    home, state, _, _, log, db = deployment
    lock = home / ".m4-heavy.lock"
    source = Path(__file__).resolve().parents[1] / "src"
    when = [clock(14)]
    phases = []
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(lock))
    monkeypatch.setattr(
        calendar.maintenance_control,
        "control_client",
        lambda: SimpleNamespace(path=home / "fixture.sock", request=lambda: {}, _disabled=lambda *_a, **_k: set()),
    )

    async def execute(step, env, **_):
        phases.append(step.name)
        if step.name != "backup-snapshot":
            return 0
        result = subprocess.run(
            [sys.executable, "-I", "-c", GATE_SCRIPT, str(source), when[0].isoformat()],
            env=os.environ | env,
            capture_output=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            receipt(log, db, when[0])
        elif result.returncode == 75:
            assert b"elapsed=2940" in result.stdout, result.stderr.decode()
        else:
            pytest.fail(result.stderr.decode())
        return result.returncode

    monkeypatch.setattr(calendar, "_execute_step", execute)
    plan = calendar.calendar_steps(sys.executable, "/unused/brainlayer", home, DAY)

    def run(**options):
        return asyncio.run(calendar.run_calendar(plan, state, home / "logs", now_fn=lambda: when[0], **options))

    holder = subprocess.Popen(
        [sys.executable, "-I", "-c", HOLDER_SCRIPT, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert _ready_lines(holder, 1) == ["held\n"]
        assert run(snapshot_schedule=True) == 0
        assert phases[0] == "backup-snapshot"
        assert "backup-daily" not in phases
        assert not log.exists()
        assert (lock / "owner").read_text() == "foreign lane custody"
        assert priority.read_occurrence(state)["snapshot_created_at"] is None
        assert run_probe(home, clock(14, 50)).returncode == 75
        holder.communicate("release\n", timeout=10)
        assert holder.returncode == 0
    finally:
        _reap_test_child(holder)

    when[0] = clock(14, 55)
    assert run(snapshot_recovery=True) == 0
    assert dt.datetime.fromisoformat(priority.read_occurrence(state)["snapshot_created_at"]) == when[0]
    assert run(snapshot_recovery=True) == 0
    assert phases.count("backup-snapshot") == 2
    assert not lock.exists()
    assert run_probe(home, when[0]).returncode == 0


# --- Drive-late alarm: local snapshot verified, Drive still unverified after the threshold ---


def _active(alerts):
    from brainlayer.job_alerts import active_alerts

    return active_alerts(alerts)


def _late_day(deployment, captured=None):
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, _, log, db = deployment
    assert work.reconcile(calendar, clock(14))["snapshot_created_at"] is None
    receipt(log, db, captured or clock(14, 30))
    assert work.reconcile(calendar, clock(14, 35))["snapshot_created_at"]
    return work, calendar, alerts, log, db


def test_drive_late_alarm_fires_at_six_hours_not_before(deployment):
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 29))
    assert "backup-drive-late" not in _active(alerts)
    work.reconcile(calendar, clock(20, 30))
    reason = _active(alerts)["backup-drive-late"]
    assert reason.startswith(
        "2026-12-04 database backup: Drive copy late. Snapshot verified (captured 2026-12-04T14:30:00"
    )
    assert reason.endswith("Drive verification still unconfirmed 6 h later.")
    assert "backup-missed-day" not in _active(alerts)


def test_drive_late_alarm_clears_when_drive_verifies(deployment):
    work, calendar, alerts, log, db = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    assert "backup-drive-late" in _active(alerts)
    receipt(log, db, clock(14, 30), verified=True, recorded=clock(21))
    assert work.reconcile(calendar, clock(21, 5))["offsite_verified"]
    assert "backup-drive-late" not in _active(alerts)
    work.reconcile(calendar, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    assert "backup-missed-day" not in _active(alerts)


def test_drive_late_alarm_hands_off_to_missed_day_at_midnight(deployment):
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    assert "backup-drive-late" in _active(alerts)
    for minute in (1, 6):  # A second tick after midnight raises nothing new either.
        assert work.reconcile(calendar, clock(0, minute, day=DAY + dt.timedelta(days=1))) is None
        active = _active(alerts)
        assert "backup-drive-late" not in active
        assert "Drive verification was not confirmed by midnight" in active["backup-missed-day"]


def test_drive_late_clock_survives_reruns_and_a_second_snapshot(deployment):
    work, calendar, alerts, log, db = _late_day(deployment)
    occurrence = json.loads((calendar / "backup-occurrence.json").read_text())
    assert dt.datetime.fromisoformat(occurrence["drive_wait_since"]) == clock(14, 30)
    receipt(log, db, clock(18), name="second.db.zst")  # A later snapshot must not restart the clock.
    for minute in (0, 15, 29):
        work.reconcile(calendar, clock(20, minute))
    assert "backup-drive-late" not in _active(alerts)
    work.reconcile(calendar, clock(20, 30))
    reason = _active(alerts)["backup-drive-late"]
    assert "captured 2026-12-04T14:30:00" in reason
    before = alerts.read_text()
    work.reconcile(calendar, clock(21))
    assert _active(alerts)["backup-drive-late"] == reason
    assert json.loads(alerts.read_text()) == json.loads(before)


def test_drive_late_clock_restarts_with_the_next_occurrence(deployment):
    work, calendar, alerts, log, db = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    next_day = DAY + dt.timedelta(days=1)
    receipt(log, db, clock(14, 30, day=next_day))
    work.reconcile(calendar, clock(14, 35, day=next_day))
    occurrence = json.loads((calendar / "backup-occurrence.json").read_text())
    assert dt.datetime.fromisoformat(occurrence["drive_wait_since"]) == clock(14, 30, day=next_day)
    work.reconcile(calendar, clock(20, 29, day=next_day))
    assert "backup-drive-late" not in _active(alerts)
    work.reconcile(calendar, clock(20, 30, day=next_day))
    assert _active(alerts)["backup-drive-late"].startswith("2026-12-05 ")


def test_unreadable_alert_file_raises_and_clears_nothing(deployment, caplog):
    work, calendar, alerts, _, _ = _late_day(deployment)
    alerts.write_text("{damaged")
    with caplog.at_level("WARNING", logger="brainlayer.backup_occurrence"):
        work.reconcile(calendar, clock(20, 30))
    assert alerts.read_text() == "{damaged"
    assert "missed-day and Drive-late alarms neither raised nor cleared" in caplog.text


def test_unreadable_occurrence_keeps_a_live_drive_late_alarm(deployment):
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    reason = _active(alerts)["backup-drive-late"]
    (calendar / "backup-occurrence.json").write_text("{damaged")
    with pytest.raises(ValueError):
        work.reconcile(calendar, clock(0, 1, day=DAY + dt.timedelta(days=1)))
    assert _active(alerts)["backup-drive-late"] == reason


def test_drive_late_threshold_setting(deployment, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_LATE_HOURS", "1.5")
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(15, 59))
    assert "backup-drive-late" not in _active(alerts)
    work.reconcile(calendar, clock(16))
    assert _active(alerts)["backup-drive-late"].endswith("unconfirmed 1.5 h later.")
    for bad in ("0", "-2", "nan", "inf", "soon"):
        monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_LATE_HOURS", bad)
        assert work.drive_late_hours() == 6.0


def test_drive_late_inbox_line_only_when_configured_and_once(deployment, monkeypatch, tmp_path):
    missed_inbox = deployment[3]
    missed_before = missed_inbox.read_text()
    orc = tmp_path / "orc.md"
    orc.write_text("# orc\n")
    monkeypatch.delenv("BRAINLAYER_BACKUP_ALARM_INBOX", raising=False)
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    assert "backup-drive-late" in _active(alerts)
    assert orc.read_text() == "# orc\n" and missed_inbox.read_text() == missed_before

    from brainlayer.job_alerts import report

    report("backup-drive-late", None, path=alerts)
    monkeypatch.setenv("BRAINLAYER_BACKUP_ALARM_INBOX", str(orc))
    for minute in (31, 40, 50):
        work.reconcile(calendar, clock(20, minute))
    lines = orc.read_text().splitlines()
    assert lines[0] == "# orc" and len(lines) == 4 and lines[1] == ""
    assert lines[2].startswith("### brainlayer-backup -> @orc - ")
    assert lines[3].startswith("BACKUP DRIVE LATE host=m4-fixture ")
    assert "occurrence=2026-12-04T14:00:00 2026-12-04 database backup: Drive copy late." in lines[3]
    assert missed_inbox.read_text() == missed_before


def test_failed_missed_day_publication_keeps_the_drive_late_alarm(deployment, monkeypatch):
    """Codex r1 #1: at midnight the day hands over to its missed-day warning, never to nothing."""
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    late = _active(alerts)["backup-drive-late"]
    real_report = work.report

    def missed_write_fails(key, *args, **kwargs):
        if key == "backup-missed-day":
            raise OSError("injected missed-day write failure")
        return real_report(key, *args, **kwargs)

    monkeypatch.setattr(work, "report", missed_write_fails)
    after_midnight = clock(0, 1, day=DAY + dt.timedelta(days=1))
    work.reconcile(calendar, after_midnight)
    assert _active(alerts) == {"backup-drive-late": late}
    assert "2026-12-04" in json.loads((calendar / "backup-missed-delivery.json").read_text())

    monkeypatch.setattr(work, "report", real_report)
    work.reconcile(calendar, clock(0, 6, day=DAY + dt.timedelta(days=1)))
    active = _active(alerts)
    assert "backup-drive-late" not in active
    assert active["backup-missed-day"].startswith("2026-12-04 database backup missed.")


def test_damaged_alert_file_is_left_byte_identical_at_midnight(deployment, caplog):
    """Codex r1 #2: neither the missed-day nor the Drive-late step may rewrite a damaged alert file."""
    work, calendar, alerts, _, _ = _late_day(deployment)
    work.reconcile(calendar, clock(20, 30))
    alerts.write_text("{damaged")
    after_midnight = clock(0, 1, day=DAY + dt.timedelta(days=1))
    with caplog.at_level("WARNING", logger="brainlayer.backup_occurrence"):
        work.reconcile(calendar, after_midnight)
    assert alerts.read_text() == "{damaged"
    assert "Job-alert file unreadable" in caplog.text
    # The missed day stays owed and is published once the file is readable again.
    assert "2026-12-04" in json.loads((calendar / "backup-missed-delivery.json").read_text())
    alerts.unlink()
    work.reconcile(calendar, clock(0, 6, day=DAY + dt.timedelta(days=1)))
    assert _active(alerts)["backup-missed-day"].startswith("2026-12-04 database backup missed.")


def test_drive_late_clock_uses_the_earliest_snapshot_seen_before_the_first_reconcile(deployment):
    """Codex r1 #3: two snapshots before any reconcile; the clock starts at the first, even though the
    second overwrote the same dated archive."""
    from brainlayer import backup_occurrence as work

    _, calendar, alerts, _, log, db = deployment
    snapshot = receipt(log, db, clock(14, 30))
    snapshot.write_bytes(b"newer archive bytes")  # 16:00 rewrites the dated archive name.
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    second = rows[0] | {
        "snapshot_created_at": clock(16).isoformat(),
        "attempted_at": clock(16).isoformat(),
        "recorded_at": clock(16).isoformat(),
        "local_artifact": rows[0]["local_artifact"]
        | {"size": snapshot.stat().st_size, "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()},
    }
    with log.open("a") as stream:
        stream.write(json.dumps(second) + "\n")
    occurrence = work.reconcile(calendar, clock(20, 30))
    assert dt.datetime.fromisoformat(occurrence["snapshot_created_at"]) == clock(16)
    assert dt.datetime.fromisoformat(occurrence["drive_wait_since"]) == clock(14, 30)
    assert "captured 2026-12-04T14:30:00" in _active(alerts)["backup-drive-late"]


def test_unrepresentable_drive_late_threshold_falls_back_without_breaking_reconcile(deployment, monkeypatch):
    """CodeRabbit #1991: a threshold timedelta cannot hold must not raise out of the calendar's reconcile."""
    work, calendar, alerts, _, _ = _late_day(deployment)
    monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_LATE_HOURS", "1e300")
    assert work.drive_late_hours() == 6.0
    work.reconcile(calendar, clock(20, 30))
    assert _active(alerts)["backup-drive-late"].endswith("unconfirmed 6 h later.")


@pytest.mark.parametrize("setting", ["BRAINLAYER_BACKUP_DRIVE_FOLDER", "BRAINLAYER_MACHINE_ID"])
def test_a_new_destination_needs_its_own_proof_and_leaves_closed_days_alone(deployment, monkeypatch, setting):
    from brainlayer import backup_occurrence as work

    _, calendar, _, inbox, log, db = deployment
    receipt(log, db, clock(14, 10), verified=True)
    assert work.reconcile(calendar, clock(14, 20))["offsite_verified"]
    monkeypatch.setenv(setting, "another-place")
    moved = work.reconcile(calendar, clock(14, 30))
    assert moved["snapshot_created_at"] is None and not moved["offsite_verified"]
    assert not work.verified_upload(clock(14), clock(14, 30))
    # The day itself was backed up to the place in use then, so midnight reports nothing missed.
    before = inbox.read_text()
    work.reconcile(calendar, clock(1, day=DAY + dt.timedelta(days=1)))
    assert inbox.read_text() == before


def test_unknown_machine_name_keeps_the_known_proof(deployment, monkeypatch):
    from brainlayer import backup_occurrence as work

    _, calendar, _, _, log, db = deployment
    receipt(log, db, clock(14, 10), verified=True)
    known = work.reconcile(calendar, clock(14, 20))
    monkeypatch.setenv("BRAINLAYER_MACHINE_ID", "")
    assert work.reconcile(calendar, clock(14, 30)) == known
