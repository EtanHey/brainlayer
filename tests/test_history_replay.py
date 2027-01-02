"""Replay sequences that crossed the boundaries of individual regression tests."""

import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

import brainlayer

if __name__ != "__main__":
    from tests.test_backup_occurrence import deployment as deployment


def _attempt(minutes):
    """One scheduled gate process. Only measurements and the clock are synthetic."""
    from brainlayer import alarm, job_alerts
    from brainlayer import backup_heavy_gate as gate

    due = datetime.fromisoformat(os.environ[gate.priority.OCCURRENCE_ENV])
    elapsed = 0

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return due + timedelta(minutes=minutes, seconds=elapsed)

    def sleep(seconds):
        nonlocal elapsed
        assert 0 < seconds <= 15 - elapsed
        elapsed += seconds

    gate.time = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    gate.datetime = Clock
    gate.priority.schedule = lambda home: (due.time(), None)
    gate.sys = SimpleNamespace(platform="darwin", stderr=sys.stderr)
    gate._sysctl = lambda key: "1"
    gate.os.cpu_count = lambda: 10
    gate.os.getloadavg = lambda: (40.0,) * 3
    gate._disk_reason = lambda *args, **kwargs: None
    alarm.emit_alarm = lambda item: None
    if importlib.util.find_spec("brainlayer.backup_overdue") is not None:
        from brainlayer import backup_overdue

        backup_overdue._now = lambda: Clock.now().replace(tzinfo=UTC)
    try:
        with gate.backup_heavy_gate(deadline=15, job_key="backup-snapshot"):
            assert f"pid={os.getpid()} " in (Path.home() / ".m4-heavy-2.lock/owner").read_text()
            result = "admitted"
    except gate.BackupGateDeferred:
        result = "deferred"
    print(json.dumps([result, elapsed, "backup-overdue-deferral-alarm" in job_alerts.active_alerts()]))


def test_slot_age(tmp_path):
    due = datetime(2026, 12, 25, 1)

    def retry(home, minutes):
        env = dict(
            HOME=str(home),
            PATH=os.defpath,
            PYTHONPATH=str(Path(brainlayer.__file__).parents[1]),
            BRAINLAYER_DB=str(home / "fixture.db"),
            BRAINLAYER_MACHINE_ID="fixture",
            BRAINLAYER_BACKUP_HEAVY_HOST="m4",
            BRAINLAYER_BACKUP_PHASE="snapshot",
            BRAINLAYER_SCHEDULED_BACKUP_DUE=due.isoformat(),
            BRAINLAYER_SNAPSHOT_RECOVERY="1",
            BRAINLAYER_BACKUP_LOG_PATH=str(home / "daily.log"),
            BRAINLAYER_JOB_ALERT_PATH=str(home / "alerts.json"),
            BRAINLAYER_BACKUP_ALARM_INBOX=str(home / "inbox.md"),
            BRAINLAYER_BACKUP_STAGING_DIR=str(home),
        )
        return json.loads(
            subprocess.check_output([sys.executable, __file__, str(minutes)], env=env, text=True).splitlines()[-1]
        )

    for age in (60, 26 * 60 - 1):
        home = tmp_path / str(age)
        first, second = home / ".m4-heavy.lock", home / ".m4-heavy-2.lock"
        first.mkdir(parents=True)
        second.mkdir()
        (first / "owner").write_bytes(b"another lane\n")
        (home / "inbox.md").touch()
        created = (due.replace(tzinfo=UTC) + timedelta(minutes=5 - age)).isoformat()
        receipt = dict(
            backup_log_provenance="real",
            machine_id="fixture",
            db=str(home / "fixture.db"),
            snapshot=str(home / "copy.db.zst"),
            attempted_at=created,
            snapshot_created_at=created,
            local_verified=True,
            local_integrity="ok",
        )
        (home / "daily.log").write_text(json.dumps(receipt) + "\n")
        assert retry(home, 5) == ["deferred", 15, False]
        second.rmdir()
        result = retry(home, 10)
        assert (first / "owner").read_bytes() == b"another lane\n"
        assert not second.exists()
        assert result == (["deferred", 15, False] if age == 60 else ["admitted", 0, True])


@pytest.mark.parametrize("loser", ["beside the winner", "after the winner"])
def test_claim_race(tmp_path, monkeypatch, loser):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from brainlayer import backup_daily
    from brainlayer import job_schedules as jobs
    from brainlayer import maintenance_calendar as calendar
    from brainlayer.supervisor_guard import start_time

    now = datetime(2026, 12, 6, 14, 5).astimezone()
    due = now.replace(minute=0)
    directory = jobs.directory_for(tmp_path)
    directory.mkdir(mode=0o700, parents=True)
    ledger = directory / "job-occurrences.json"
    db, log, starts = tmp_path / "fixture.db", tmp_path / "daily.log", tmp_path / "starts"
    for key, path in dict(
        HOME=tmp_path,
        BRAINLAYER_DB=db,
        BRAINLAYER_BACKUP_LOG_PATH=log,
        BRAINLAYER_JOB_ALERT_PATH=tmp_path / "alerts",
        BRAINLAYER_ENV_FILE=tmp_path / "env",
        BRAINLAYER_BACKUP_STAGING_DIR=tmp_path / "staging",
        BRAINLAYER_MACHINE_ID="fixture",
        BRAINLAYER_BACKUP_SNAPSHOT_TIMEOUT_SECONDS="120",
    ).items():
        monkeypatch.setenv(key, str(path))
    client = SimpleNamespace(path=tmp_path / "unused", request=lambda: {}, _disabled=lambda *_a, **_k: set())
    monkeypatch.setattr(calendar.maintenance_control, "control_client", lambda: client)
    rows = {
        jobs.DATABASE: dict(
            enabled=True,
            time="14:00",
            weekday=None,
            source="setting",
            revision="one",
            effective_at="2026-11-01T00:00:00+00:00",
        )
    }

    # Supply the schedule without an installed launcher. Both ledger reads are real.
    def inputs(home, directory, now):
        entries = jobs.ledger(directory)
        return rows, entries, jobs.due_jobs(rows, entries, now)

    monkeypatch.setattr(jobs, "dispatch_inputs", inputs)
    plan = calendar.calendar_steps(sys.executable, "inert", tmp_path, now.date())
    child = tmp_path / "brainlayer-env-run.sh"
    child.write_text('#!/bin/sh\necho "$BRAINLAYER_BACKUP_PHASE" >> "$HOME/starts"\n')
    child.chmod(0o755)
    archive = tmp_path / "staging" / f"{now.date()}.db.zst"
    archive.parent.mkdir()
    created = (due + timedelta(minutes=2)).astimezone(UTC).isoformat()
    execute = calendar._execute_step

    async def publish(step, *args, **kwargs):
        code = await execute(step, *args, **kwargs)
        if code == 0:
            uploaded = step.name == "backup-daily"
            if not uploaded:
                archive.write_bytes(b"verified archive")
            row = dict(
                db=str(db),
                snapshot=str(archive),
                snapshot_created_at=created,
                attempted_at=created,
                recorded_at=now.isoformat(),
                machine_id="fixture",
                drive_folder="/".join(backup_daily.default_drive_folder_parts("fixture")),
                backup_log_provenance="real",
                local_verified=True,
                local_integrity="ok",
                local_integrity_pragma="integrity_check",
                local_artifact=backup_daily._upload_identity(archive),
                uploaded=uploaded,
                verified=uploaded,
            )
            with log.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if not uploaded:
                assert calendar.backup_occurrence.finished_snapshot(due, now) == dict(
                    snapshot_created_at=created, offsite_verified=False
                )
        return code

    monkeypatch.setattr(calendar, "_execute_step", publish)

    def tick():
        return asyncio.run(calendar.run_calendar(plan, directory, tmp_path / "logs", per_job=True, now_fn=lambda: now))

    def claim(pid, birth):
        row = dict(state="running", due_at=due.isoformat(), reason=None, pid=pid, birth=birth)
        ledger.write_text(json.dumps({jobs.DATABASE: row}))
        ledger.chmod(0o600)

    claim(os.getpid(), start_time(os.getpid()))
    assert tick() == 0 and not starts.exists()
    claim(2147483647, "gone")
    admit = calendar._admit_calendar
    barrier = threading.Barrier(2, timeout=30)
    finished = threading.Event()
    arrivals = []

    async def together(*args, **kwargs):
        arrivals.append(threading.get_ident())
        turn = await asyncio.to_thread(barrier.wait)
        if turn and loser == "after the winner":
            # Both read "due"; this one takes the lock when the work is already done.
            assert await asyncio.to_thread(finished.wait, 60)
        return await admit(*args, **kwargs)

    def entrant():
        try:
            return tick()
        finally:
            finished.set()

    with monkeypatch.context() as race, ThreadPoolExecutor(max_workers=2) as pool:
        race.setattr(calendar, "_admit_calendar", together)
        futures = [pool.submit(entrant) for _ in range(2)]
        assert [f.result() for f in futures] == [0, 0]
    assert (len(set(arrivals)), starts.read_text().split() if starts.exists() else []) == (2, ["snapshot", "upload"])
    assert jobs.ledger(directory)[jobs.DATABASE]["state"] == "ok"
    assert calendar.backup_occurrence.verified_upload(due, now)
    assert tick() == 0
    assert jobs.ledger(directory)[jobs.DATABASE]["state"] == "ok"
    assert starts.read_text().split() == ["snapshot", "upload"]


def _ids(reply):
    assert reply["ok"] and not reply.get("isError")
    data = reply["metadata"]["structuredContent"]
    assert data["search_mode"] == "hybrid"
    return [row["chunk_id"] for row in data["results"]]


def test_card_opening(tmp_path, monkeypatch):
    import asyncio
    from contextlib import closing

    from brainlayer._helpers import _escape_fts5_query
    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper
    from brainlayer.mcp import search_handler
    from brainlayer.vector_store import VectorStore
    from tests.test_search_implicit_entity_recall import VECTOR, chunk

    query = "Amber Lantern twilight orchard kestrel cobalt harbor meadow silver granite willow compass"
    words = query.split()
    notes = [chunk("answer", query + " common background" * 150)]
    for i in range(55):
        skip = i % len(words)
        partial = " ".join(words[:skip] + words[skip + 1 :])
        notes.append(chunk(f"plot{i}", f"{partial} plot{i} sector{i} sample{i} marker{i} label{i}"))
    with closing(VectorStore(tmp_path / "opening.db")) as store:
        store.upsert_chunks(notes, [[0.0, 1.0] + [0.0] * 1022] + [VECTOR] * 55)
        sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank"
        raw = [r[0] for r in store.conn.execute(sql, (_escape_fts5_query(query),))]
        assert raw.index("answer") >= 50
        monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
        monkeypatch.setattr(
            search_handler, "_get_embedding_model", lambda: SimpleNamespace(embed_query=lambda q: VECTOR)
        )
        monkeypatch.setattr(
            "brainlayer.scoping._load_scopes", lambda: {"scopes": {"/synthetic": "other"}, "default": "orchard"}
        )
        args = dict(query=query, consumer="worker", num_results=10)

        def ask():
            helper = HybridSearchHelper(tmp_path / "unused.sock", store.db_path)
            return helper._handle_request(dict(method="brain_search", arguments=args.copy()))

        before = _ids(ask())
        assert "answer" in before[:10]
        assert len(before) == len(set(before)) == 10
        store.upsert_entity("person-a", "person", "Amber Lantern")
        store.upsert_entity("org-g", "organization", "Greenhouse Guild")
        store.add_relation("employment", "person-a", "org-g", "works_at")
        store.link_entity_chunk("person-a", "plot3")
        reply = ask()
        assert _ids(reply) == before
        assert "Greenhouse Guild" in reply["text"]
        _, linked = asyncio.run(search_handler._brain_search(**args, entity_id="person-a", allow_helper_route=False))
        assert [r["chunk_id"] for r in linked["results"]] == ["plot3"]


def test_alarm_handoff(deployment, monkeypatch):
    from brainlayer import alarm, job_alerts
    from brainlayer import backup_deferral_alarm as escalation
    from brainlayer import backup_heavy_gate as gate
    from brainlayer import backup_occurrence as work
    from tests.test_backup_occurrence import clock, receipt

    home, directory, alerts, _, log, db = deployment
    inbox = home / "alarm.md"
    inbox.touch()
    monkeypatch.setenv(escalation.INBOX_ENV, str(inbox))
    monkeypatch.setenv(escalation.STATE_ENV, str(home / "deferrals.json"))
    monkeypatch.setenv(escalation.COUNT_ENV, "2")
    monkeypatch.setenv("BRAINLAYER_BACKUP_DRIVE_LATE_HOURS", "6")
    alarms = []
    monkeypatch.setattr(alarm, "emit_alarm", alarms.append)
    job = "backup-snapshot"
    key = escalation.alert_key(job)
    due = clock(14).replace(tzinfo=None).isoformat()
    assert work.reconcile(directory, clock(14))["snapshot_created_at"] is None
    monkeypatch.setenv(gate.priority.OCCURRENCE_ENV, due)
    monkeypatch.setenv("BRAINLAYER_BACKUP_PHASE", "snapshot")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_HOST", "m4")
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOCK_PATH", str(home / "lock"))
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_LOG_PATH", str(home / "gate.log"))
    if importlib.util.find_spec("brainlayer.backup_overdue") is not None:
        from brainlayer import backup_overdue

        fresh = backup_overdue.Age(clock(13), None, 25 * 3600)
        monkeypatch.setattr(backup_overdue, "read_age", lambda **kwargs: fresh)
    elapsed = 0

    def advance(seconds):
        nonlocal elapsed
        assert seconds > 0 and elapsed < 30
        elapsed += seconds

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(due) + timedelta(seconds=elapsed)

    monkeypatch.setattr(gate, "datetime", Clock)
    monkeypatch.setattr(gate, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    monkeypatch.setattr(escalation, "_wall", lambda: clock(14).timestamp() + elapsed)
    monkeypatch.setattr(gate, "_disk_reason", lambda *args, **kwargs: None)

    def pressure(*args):
        if elapsed == 0:
            assert key not in job_alerts.active_alerts(alerts)
        if elapsed >= 30:
            assert key in job_alerts.active_alerts(alerts)
            return None
        return "loaded"

    monkeypatch.setattr(gate, "_pressure_reason", pressure)
    monkeypatch.setenv("BRAINLAYER_BACKUP_HEAVY_RETRY_SECONDS", "15")
    with gate.backup_heavy_gate(deadline=60, job_key=job):
        assert elapsed == 30
        assert key not in job_alerts.active_alerts(alerts)
    assert [a.code for a in alarms] == [escalation.ALARM_CODE]
    assert alarms[0].context["deferrals"] == 2
    assert inbox.read_text().count("BACKUP ALARM ") == 1
    receipt(log, db, clock(14, 30))
    assert work.reconcile(directory, clock(14, 35))["snapshot_created_at"]
    late = "backup-drive-late"
    work.reconcile(directory, clock(20, 29))
    assert late not in job_alerts.active_alerts(alerts)
    assert "BACKUP DRIVE LATE" not in inbox.read_text()
    for _ in range(2):
        work.reconcile(directory, clock(20, 30))
        assert late in job_alerts.active_alerts(alerts)
        assert inbox.read_text().count("BACKUP DRIVE LATE") == 1
    receipt(log, db, clock(14, 30), verified=True, recorded=clock(21))
    assert work.reconcile(directory, clock(21))["offsite_verified"]
    assert late not in job_alerts.active_alerts(alerts)


def test_rank_while_busy(tmp_path, monkeypatch):
    import select
    import threading
    import uuid

    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, TieredEmbedder
    from brainlayer.embed_service import decode_vectors
    from brainlayer.mcp import search_handler
    from brainlayer.vector_store import VectorStore
    from tests.test_embed_service import FakeModel
    from tests.test_search_during_passage_batch import BATCH, _receive, _send
    from tests.test_search_implicit_entity_recall import chunk

    ready, held, queued, stepped, release = (threading.Event() for _ in range(5))

    class Encoder(FakeModel):
        def embed_texts(self, texts, batch_size=64, *, between_steps=None):
            held.set()
            assert queued.wait(30)
            if between_steps:
                between_steps()
            stepped.set()
            assert release.wait(30)
            return super().embed_texts(texts, batch_size)

    path = Path(f"/tmp/bl-replay-{uuid.uuid4().hex}.sock")
    helper = HybridSearchHelper(path, tmp_path / "rank.db", request_deadline_seconds=120)
    model = Encoder()
    tiers = TieredEmbedder(300, active=model, idle=Encoder())
    control, query = "cobalt greenhouse", "violet lantern"

    def serve():
        store = VectorStore(tmp_path / "rank.db")
        try:
            notes = [
                chunk("control", control),
                chunk("winner", query),
                dict(chunk("foreign", query), project="elsewhere"),
            ]
            store.upsert_chunks(notes, [FakeModel().embed_query(n["content"]) for n in notes])
            monkeypatch.setattr(search_handler, "_get_vector_store", lambda: store)
            monkeypatch.setattr(search_handler, "_get_embedding_model", lambda: tiers)
            helper.serve_forever()
        finally:
            store.close()

    def warm():
        helper._embedder = tiers
        helper._ready = True

    helper.warm = warm
    helper._keep_warm_if_due = lambda: None
    helper._publish_embed_pointer = ready.set
    helper._retract_embed_pointer = lambda: None

    def ask(text):
        return _send(path, dict(method="brain_search", arguments=dict(query=text, project="orchard", num_results=5)))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        assert ready.wait(30)
        assert _ids(_receive(ask(control), 30))[0] == "control"
        with _send(path, BATCH) as batch:
            assert held.wait(30)
            with ask(query) as search:
                queued.set()
                assert stepped.wait(30)
                # At this boundary the encoder has yielded once and cannot advance.
                assert select.select([search], [], [], 0)[0], "no ranked reply before batch release"
                ids = _ids(_receive(search, 30))
                assert ids[0] == "winner" and "foreign" not in ids
            release.set()
            assert decode_vectors(_receive(batch, 30), 2) == FakeModel().embed_texts(BATCH["texts"])
    finally:
        queued.set()
        release.set()
        helper.stop()
        thread.join(30)
        assert not thread.is_alive()


if __name__ == "__main__":
    _attempt(int(sys.argv[1]))
