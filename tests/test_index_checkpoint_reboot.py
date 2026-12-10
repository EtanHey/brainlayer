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


def test_replaced_database_still_replays(calendar_fixture, monkeypatch):
    """Dropping st_dev must not weaken the guard it shared: a DB with a new inode replays."""
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as capped:
        cap_after_commit(capped, clock)
        first_pass_stops_at_64(source, db, chunks, clock, monkeypatch)
    sidecar = next(db.parent.glob("index-checkpoint-*.json"))
    state = json.loads(sidecar.read_text())
    state["database"] = [os.stat(db).st_ino + 1]
    sidecar.write_text(json.dumps(state))

    clock[0] = 100.0
    result = CliRunner().invoke(cli.app, ["index", str(source)])
    assert "replay required" in result.output, result.output
