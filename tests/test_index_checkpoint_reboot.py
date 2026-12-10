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


class _RebootedStat:
    """A stat result identical to the real one except for a remounted ``st_dev``."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name == "st_dev":
            return self._real.st_dev + DEV_SHIFT
        return getattr(self._real, name)

    def __getitem__(self, index):
        return self._real[index]

    def __len__(self):
        return len(self._real)


def reboot(monkeypatch):
    real_stat = os.stat
    monkeypatch.setattr(os, "stat", lambda *a, **kw: _RebootedStat(real_stat(*a, **kw)))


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


@pytest.mark.parametrize("sidecars", ["current", "legacy"])
def test_reboot_resumes_instead_of_replaying(calendar_fixture, monkeypatch, sidecars):
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as capped:
        cap_after_commit(capped, clock)
        first_pass_stops_at_64(source, db, chunks, clock, monkeypatch)
    if sidecars == "legacy":
        legacy_format(db)

    embedded = []

    def counting_vectors(batch, **kw):
        embedded.extend(batch)
        return synthetic_vectors(batch, **kw)

    monkeypatch.setattr(adapter, "embed_chunks", counting_vectors)
    reboot(monkeypatch)
    clock[0] = 100.0
    result = CliRunner().invoke(cli.app, ["index", str(source)])

    assert result.exit_code == 0, result.output
    assert "replay required" not in result.output, result.output
    # Only the 66 chunks past the checkpoint are embedded; the first 64 are not redone.
    assert len(embedded) == 66, f"re-embedded {len(embedded)} chunks after a reboot"
    # The backlog history survived too, so this pass's delta is measured against 66, not 130.
    assert "backlog_before_chunks=66" in result.output.replace("\n", ""), result.output
    assert next(iter(checkpoint(db).values()))["done"] is True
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


def test_identity_is_inode_plus_birth_time(calendar_fixture, monkeypatch):
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    _, state = checkpoint_state(db)
    stat = os.stat(db)
    assert state["database"] == {"inode": stat.st_ino, "birth_us": round(stat.st_birthtime * 1_000_000)}


@pytest.mark.parametrize("changed", ["inode", "birth_us"])
def test_different_database_replays(calendar_fixture, monkeypatch, changed):
    """A restored copy or another volume at the same path: a new inode OR a new birth time."""
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    sidecar, state = checkpoint_state(db)
    state["database"][changed] += 1
    sidecar.write_text(json.dumps(state))
    result = rerun(source, clock)
    assert "replay required" in result.output, result.output


def test_legacy_sidecar_claiming_progress_this_database_lacks_replays(calendar_fixture, monkeypatch):
    """Same inode, new device number, but the progress is not in this DB: never inherit it.

    Round 1 of #1989 accepted a legacy [st_dev, st_ino] identity on the inode alone, so a
    different database that reused the inode would skip every source the sidecar called done.
    """
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    other = source / "b.jsonl"
    other.write_text("{}\n")
    sidecar, state = checkpoint_state(db)
    entry = dict(next(iter(state["files"].values())))
    stat = os.stat(other)
    entry.update(signature=[stat.st_ino, stat.st_size, stat.st_mtime_ns], next_chunk=130, done=True)
    state["files"][str(other.resolve())] = entry
    sidecar.write_text(json.dumps(state))
    legacy_format(db)

    reboot(monkeypatch)
    result = rerun(source, clock)
    assert "replay required" in result.output, result.output


def test_legacy_sidecar_on_the_same_mount_needs_no_probe(calendar_fixture, monkeypatch):
    """No reboot: [st_dev, st_ino] still matches, exactly as the old release trusted it."""
    source, db, chunks, clock = capped_first_pass(calendar_fixture, monkeypatch)
    legacy_format(db)

    def no_probe(self, files):
        raise AssertionError("same-mount legacy identity must not need the content probe")

    monkeypatch.setattr(cli._CalendarIndexCheckpoint, "legacy_progress_present", no_probe)
    result = rerun(source, clock)
    assert result.exit_code == 0 and "replay required" not in result.output, result.output
    assert next(iter(checkpoint(db).values()))["done"] is True
    _, state = checkpoint_state(db)
    assert set(state["database"]) == {"inode", "birth_us"}  # migrated to the new identity


def test_platform_without_birth_time_keeps_the_device_number():
    class NoBirth:
        st_dev, st_ino = 7, 11

    assert cli._CalendarIndexCheckpoint.database_identity(NoBirth()) == {"device": 7, "inode": 11}
