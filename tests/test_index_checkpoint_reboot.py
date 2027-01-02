"""A reboot must not erase the calendar index's resume state.

macOS assigns an APFS volume's ``st_dev`` when it is mounted, so the number changes across a
reboot while every inode, size and mtime stays the same. The checkpoint used to put ``st_dev``
in both the database identity and every per-file signature, so the first pass after each reboot
printed ``unreadable index checkpoint; replay required`` and re-embedded the whole corpus from
zero (M1, Dec 2026: backlog jumped 48,691 -> 113,130 chunks after a reboot).
"""

import json
import os
from dataclasses import replace

import pytest
from typer.testing import CliRunner

import brainlayer.cli as cli
import brainlayer.index_new as adapter
from tests.test_index_checkpoint_boundary import cap_after_commit, checkpoint, synthetic_vectors
from tests.test_index_completion import calendar_fixture as calendar_fixture
from tests.test_index_completion import readback

DEV_SHIFT = 2  # the M1's real reboot moved st_dev 16777234 -> 16777232
# A stable stand-in birth time for platforms whose stat has none (Linux), so the macOS shape
# can be exercised everywhere. Identity also carries the inode, so one value for all is fine.
STAND_IN_BIRTH = 1_700_000_000.25


class _PlatformStat:
    """The real stat result with a controllable device number and birth-time shape.

    ``birth`` is ``"present"`` (macOS: the real st_birthtime, or a stand-in where the OS has
    none), ``"absent"`` (Linux: no st_birthtime attribute) or ``"zero"``.
    """

    def __init__(self, real, shift, birth):
        self._real, self._shift, self._birth = real, shift, birth

    def __getattr__(self, name):
        if name == "st_dev":
            return self._real.st_dev + self._shift
        if name == "st_birthtime":
            if self._birth == "absent":
                raise AttributeError(name)
            if self._birth == "zero":
                return 0.0
            return getattr(self._real, "st_birthtime", STAND_IN_BIRTH)
        return getattr(self._real, name)

    def __getitem__(self, index):
        return self._real[index]

    def __len__(self):
        return len(self._real)


class Platform:
    def __init__(self, monkeypatch, birth):
        self.birth, self.shift = birth, 0
        real_stat = os.stat
        real_fstat = os.fstat
        monkeypatch.setattr(os, "stat", lambda *a, **kw: _PlatformStat(real_stat(*a, **kw), self.shift, self.birth))
        # An open file reports the same device as its path, so the claim of the writer still matches.
        monkeypatch.setattr(os, "fstat", lambda fd: _PlatformStat(real_fstat(fd), self.shift, self.birth))

    @property
    def has_birth_time(self):
        return self.birth == "present"

    def reboot(self):
        self.shift = DEV_SHIFT

    def identity(self, db):
        stat = os.stat(db)
        if self.has_birth_time:
            return {"inode": stat.st_ino, "birth_us": round(stat.st_birthtime * 1_000_000)}
        return [stat.st_dev, stat.st_ino]


@pytest.fixture(params=["present", "absent"], ids=["birthtime", "no_birthtime"])
def platform(request, monkeypatch):
    """Both stat shapes run on every OS: the split is explicit, never a skip."""
    return Platform(monkeypatch, request.param)


@pytest.fixture
def mac(monkeypatch):
    return Platform(monkeypatch, "present")


def legacy_format(db):
    """Rewrite the sidecars as the pre-fix release wrote them: ``st_dev`` in every identity."""
    for path in db.parent.glob("index-*-*.json"):
        state = json.loads(path.read_text())
        db_stat = os.stat(db)
        state["database"] = [db_stat.st_dev, db_stat.st_ino]
        tables = [state.get("files", {}), state.get("catalog", {}), state.get("failures", {})]
        for table in tables:
            for key, entry in table.items():
                if entry.get("signature") is not None and len(entry["signature"]) == 3:
                    entry["signature"] = [*entry["signature"], os.stat(key).st_dev]
        path.write_text(json.dumps(state))


def first_pass_stops_at_64(source, db, chunks, clock, monkeypatch):
    chunks.extend(replace(chunks[0], content=f"Synthetic extended input {i}") for i in range(66, 130))
    clock[0] = 100.0
    result = CliRunner().invoke(cli.app, ["index", str(source)])
    assert result.exit_code == 0 and "INDEX_CHECKPOINTED" in result.output, result.output
    assert next(iter(checkpoint(db).values()))["next_chunk"] == 64


def test_reboot_resumes_where_birth_time_exists_and_replays_cleanly_where_not(calendar_fixture, monkeypatch, platform):
    """macOS: a reboot changes st_dev only, and {inode, birth_us} keeps the checkpoint.

    Without a birth time the identity is [st_dev, st_ino] by design, so a changed device
    replays -- but as a clean identity change, never as an "unreadable" checkpoint we wrote.
    """
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as capped:
        cap_after_commit(capped, clock)
        first_pass_stops_at_64(source, db, chunks, clock, monkeypatch)

    embedded = []

    def counting_vectors(batch, **kw):
        embedded.extend(batch)
        return synthetic_vectors(batch, **kw)

    monkeypatch.setattr(adapter, "embed_chunks", counting_vectors)
    platform.reboot()
    clock[0] = 100.0
    result = CliRunner().invoke(cli.app, ["index", str(source)])

    assert result.exit_code == 0, result.output
    assert "unreadable" not in result.output, result.output
    if platform.has_birth_time:
        assert "replay required" not in result.output, result.output
        # Only the 66 chunks past the checkpoint are embedded; the first 64 are not redone.
        assert len(embedded) == 66, f"re-embedded {len(embedded)} chunks after a reboot"
        # The backlog history survived too, so the delta is measured against 66, not 130.
        assert "backlog_before_chunks=66" in result.output.replace("\n", ""), result.output
    else:
        assert "different database identity; replay required" in result.output, result.output
        # Replay still processes every position, but the durable prefix already has vectors.
        assert "INDEX_VECTORS checked=130 current=64" in result.output
        assert embedded == chunks[64:]
    assert next(iter(checkpoint(db).values()))["done"] is True
    readback(db, chunks)


def test_legacy_sidecar_after_a_reboot_replays_one_last_time(calendar_fixture, monkeypatch, platform):
    """A pre-fix [st_dev, st_ino] sidecar on a new device is never trusted (review r2 of #1989).

    Each Mac replays once after install; from then on the sidecar carries {inode, birth_us}.
    """
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as capped:
        cap_after_commit(capped, clock)
        first_pass_stops_at_64(source, db, chunks, clock, monkeypatch)
    legacy_format(db)
    platform.reboot()
    result = rerun(source, clock)
    assert result.exit_code == 0 and "different database identity; replay required" in result.output, result.output
    assert "unreadable" not in result.output, result.output
    _, state = checkpoint_state(db)
    assert state["database"] == platform.identity(db)
    readback(db, chunks)


def checkpoint_state(db):
    sidecar = next(db.parent.glob("index-checkpoint-*.json"))
    return sidecar, json.loads(sidecar.read_text())


def rerun(source, clock):
    clock[0] = 100.0
    return CliRunner().invoke(cli.app, ["index", str(source)])


def capped_first_pass(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as capped:
        cap_after_commit(capped, clock)
        first_pass_stops_at_64(source, db, chunks, clock, monkeypatch)
    return source, db, chunks, clock


def test_identity_is_inode_plus_birth_time_or_device_and_inode(calendar_fixture, monkeypatch, platform):
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    _, state = checkpoint_state(db)
    assert state["database"] == platform.identity(db)
    assert isinstance(state["database"], dict) is platform.has_birth_time


@pytest.mark.parametrize("changed", ["inode", "birth_us"])
def test_different_database_replays(calendar_fixture, monkeypatch, mac, changed):
    """A restored copy or another volume at the same path: a new inode OR a new birth time."""
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    sidecar, state = checkpoint_state(db)
    state["database"][changed] += 1
    sidecar.write_text(json.dumps(state))
    result = rerun(source, clock)
    assert "different database identity; replay required" in result.output, result.output


def test_different_database_replays_without_birth_time(calendar_fixture, monkeypatch):
    Platform(monkeypatch, "absent")
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    sidecar, state = checkpoint_state(db)
    state["database"][1] += 1  # [st_dev, st_ino]: a different inode
    sidecar.write_text(json.dumps(state))
    result = rerun(source, clock)
    assert "different database identity; replay required" in result.output, result.output


def test_a_corrupt_checkpoint_is_still_reported_unreadable(calendar_fixture, monkeypatch):
    """The identity message must not swallow real corruption."""
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    sidecar, _ = checkpoint_state(db)
    sidecar.write_text("{not json")
    result = rerun(source, clock)
    assert "unreadable index checkpoint; replay required" in result.output, result.output


def test_legacy_sidecar_on_the_same_device_resumes_and_migrates(calendar_fixture, monkeypatch, platform):
    """No reboot: [st_dev, st_ino] still matches, exactly as the old release trusted it."""
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    legacy_format(db)
    result = rerun(source, clock)
    assert result.exit_code == 0 and "replay required" not in result.output, result.output
    assert next(iter(checkpoint(db).values()))["done"] is True
    _, state = checkpoint_state(db)
    assert state["database"] == platform.identity(db)  # migrated to this platform's identity


@pytest.mark.parametrize("birth", [None, 0, 0.0, -5.0, float("nan")])
def test_without_a_positive_birth_time_identity_falls_back_to_device_and_inode(birth):
    class Stat:
        st_dev, st_ino = 7, 11

    if birth is not None:
        Stat.st_birthtime = birth
    assert cli._CalendarIndexCheckpoint.database_identity(Stat()) == [7, 11]


# --- Review r2 of #1989: three ways a different database inherited progress at dad94ef5. ---
# Each builds a sidecar by hand next to a tiny DB and checks whether the checkpoint kept the
# saved progress (resume) or dropped it (replay). At dad94ef5 all three resumed.


def tiny_db(tmp_path, ids):
    import apsw

    db = tmp_path / "tiny.db"
    conn = apsw.Connection(str(db))
    conn.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY)")
    conn.executemany("INSERT INTO chunks (id) VALUES (?)", [(i,) for i in ids])
    conn.close()
    return db


def sidecar_for(db, source, database, entries):
    identity = cli.hashlib.sha256(f"{db.resolve()}\0{source.resolve()}\0None".encode()).hexdigest()[:16]
    (db.parent / f"index-checkpoint-{identity}.json").write_text(
        json.dumps(dict(version=2, database=database, files=entries))
    )


def entry_for(path, next_chunk, done):
    stat = os.stat(path)
    return dict(
        pipeline_version="x",
        signature=[stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_dev],
        next_chunk=next_chunk,
        done=done,
    )


def resumed(db, source):
    return bool(cli._CalendarIndexCheckpoint(db, source, None, False).files)


@pytest.fixture
def tiny_source(tmp_path):
    source = tmp_path / "projects"
    source.mkdir()
    (source / "a.jsonl").write_text("{}\n")
    return source


def test_r2_legacy_partial_progress_on_a_new_device_replays(tmp_path, tiny_source):
    """Claimed next_chunk=64 but the DB holds only position 0."""
    a = tiny_source / "a.jsonl"
    db = tiny_db(tmp_path, [f"{a}:0"])
    stat = os.stat(db)
    sidecar_for(db, tiny_source, [stat.st_dev + 2, stat.st_ino], {str(a.resolve()): entry_for(a, 64, False)})
    assert not resumed(db, tiny_source)


def test_r2_legacy_progress_proven_only_by_another_source_replays(tmp_path, tiny_source):
    """The id range for a.jsonl also matches `a.jsonl:other.jsonl:0`."""
    a = tiny_source / "a.jsonl"
    db = tiny_db(tmp_path, [f"{a}:other.jsonl:0"])
    stat = os.stat(db)
    sidecar_for(db, tiny_source, [stat.st_dev + 2, stat.st_ino], {str(a.resolve()): entry_for(a, 1, True)})
    assert not resumed(db, tiny_source)


def test_r2_zero_birth_time_is_not_an_identity(tmp_path, tiny_source, monkeypatch):
    """Equal inode + zero birth time on another device must not look like the same DB."""
    a = tiny_source / "a.jsonl"
    db = tiny_db(tmp_path, [f"{a}:0"])
    stat = os.stat(db)
    sidecar_for(db, tiny_source, {"inode": stat.st_ino, "birth_us": 0}, {str(a.resolve()): entry_for(a, 1, True)})
    zero = Platform(monkeypatch, "zero")
    zero.reboot()
    assert not resumed(db, tiny_source)


def test_same_database_with_new_identity_resumes_after_reboot(tmp_path, tiny_source, mac):
    a = tiny_source / "a.jsonl"
    db = tiny_db(tmp_path, [f"{a}:0"])
    sidecar_for(db, tiny_source, mac.identity(db), {str(a.resolve()): entry_for(a, 1, True)})
    mac.reboot()
    assert resumed(db, tiny_source)
