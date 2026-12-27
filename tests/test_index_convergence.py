"""Opus convergence regressions: real temp SQLite, synthetic vectors, no live services."""

import json
from dataclasses import replace

import pytest
from typer.testing import CliRunner

import brainlayer.cli as cli
import brainlayer.index_new as adapter
import brainlayer.pipeline.chunk as index_pipeline
from brainlayer.runtime_store import ReadonlyStore
from tests.test_index_checkpoint_boundary import cap_after_commit, checkpoint, synthetic_vectors
from tests.test_index_completion import calendar_fixture as calendar_fixture
from tests.test_index_completion import readback


def invoke(source):
    return CliRunner().invoke(cli.app, ["index", str(source)])


def test_checkpointed_backlog_is_persisted_and_shrinks(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    cap_after_commit(monkeypatch, clock)
    for remaining in (2, 0):
        clock[0] = 100.0
        result = invoke(source)
        assert result.exit_code == 0, result.output
        assert f"chunks_remaining={remaining}" in result.output
        assert f"files_remaining={int(remaining > 0)}" in result.output
        state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
        assert state["chunks_remaining"] == remaining
        assert state["stalled_passes"] == 0


def test_growing_input_warns_without_alarm(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setenv("BRAINLAYER_INDEX_STALL_PASSES", "3")
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    cap_after_commit(monkeypatch, clock)
    # Source keeps growing faster than one 64-input pass: same remaining backlog each time.
    for number in range(4):
        if number:
            with (source / "a.jsonl").open("a") as f:
                f.write("{}\n")
            chunks.extend(replace(chunks[0], content=f"Growing input {len(chunks) + i}") for i in range(64))
        clock[0] = 100.0
        result = invoke(source)
        assert result.exit_code == 0, result.output
    assert "INDEX_BACKLOG_GROWING" in result.output
    assert "INDEX_BACKLOG_STALLED" not in result.output
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    assert state["stalled_passes"] == 0
    assert state["growing_passes"] == 3


def trace_replay(monkeypatch):
    """Notes a pass reads again, and those it encodes: a note whose vector is current is not encoded twice."""
    replayed, embedded = [], []
    needs_vector = adapter.CalendarEmbeddings.needs_vector

    def trace(self, store, row):
        replayed.append(row["content"])
        return needs_vector(self, store, row)

    monkeypatch.setattr(adapter.CalendarEmbeddings, "needs_vector", trace)
    monkeypatch.setattr(adapter, "embed_chunks", lambda cs, **kw: embedded.extend(cs) or synthetic_vectors(cs))
    return replayed, embedded


@pytest.mark.parametrize("mutation", ["append", "rewrite", "truncate", "replace_inode"])
def test_append_resumes_but_mutation_replays_real_rows(calendar_fixture, monkeypatch, mutation):
    source, db, chunks, clock = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    with monkeypatch.context() as cap:
        cap_after_commit(cap, clock)
        first = invoke(source)
    assert first.exit_code == 0, first.output
    assert next(iter(checkpoint(db).values()))["next_chunk"] == 64
    path = source / "a.jsonl"
    if mutation == "append":
        with path.open("a") as f:
            f.write("{}\n")
        chunks.extend(replace(chunks[0], content=f"Appended input {i}") for i in range(2))
    elif mutation == "rewrite":
        path.write_text("[]\n")
    elif mutation == "truncate":
        path.write_text("")
    else:
        replacement = path.with_suffix(".replacement")
        replacement.write_text("{}\n")
        replacement.replace(path)
    replayed, embedded = trace_replay(monkeypatch)
    clock[0] = 100.0
    second = invoke(source)
    assert second.exit_code == 0, second.output
    assert replayed == [c.content for c in (chunks[64:] if mutation == "append" else chunks)]
    assert embedded == chunks[64:]
    readback(db, chunks)
    clock[0] = 100.0
    assert invoke(source).exit_code == 0
    readback(db, chunks)


@pytest.mark.parametrize("corruption", ["", "{", "[]", '{"version":2,"files":{}}'])
def test_unreadable_checkpoint_warns_and_replays_idempotently(calendar_fixture, monkeypatch, corruption):
    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    next(db.parent.glob("index-checkpoint-*.json")).write_text(corruption)
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert "checkpoint" in result.output.lower() and "replay" in result.output.lower()
    readback(db, chunks)


def test_all_rejected_tail_is_consumed_and_counted(calendar_fixture, monkeypatch):
    source, db, chunks, _ = calendar_fixture
    chunks[:] = chunks[:65]
    chunks[-1] = replace(chunks[-1], content='MCP frame {"jsonrpc": "2.0", "method": "tools/call"}')
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    for _ in range(2):
        result = invoke(source)
        assert result.exit_code == 0, result.output
        saved = next(iter(checkpoint(db).values()))
        assert saved["done"] and saved["next_chunk"] == 65
    with ReadonlyStore(db) as store:
        assert store.conn.execute("SELECT COUNT(*) FROM chunks").fetchone() == (64,)
        assert store.conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    # The persisted pass record keeps admission accounting even when a repeat skips the file.
    assert next(iter(checkpoint(db).values()))["rejected_chunks"] == 1


def test_identical_encode_failure_quarantines_file_and_visits_later_files(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    (source / "b.jsonl").write_text("{}\n")
    monkeypatch.setenv("BRAINLAYER_INDEX_QUARANTINE_PASSES", "3")
    calls = []

    def encode(cs, **kw):
        calls.append(True)
        if len(calls) <= 3:
            raise RuntimeError("identical synthetic encode failure")
        return synthetic_vectors(cs)

    monkeypatch.setattr(adapter, "embed_chunks", encode)
    for _ in range(3):
        clock[0] = 100.0
        result = invoke(source)
        assert result.exit_code == 1, result.output
    assert "quarantined_files=1" in result.output
    assert len(checkpoint(db)) == 1  # Later b.jsonl completes; poison a.jsonl has no skip offset.
    assert next(iter(checkpoint(db))).endswith("b.jsonl")
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    assert len(state["quarantined"]) == 1
    # Rewriting the failing prefix retries it; appending cannot cure that prefix.
    (source / "a.jsonl").write_text("[]\n")
    clock[0] = 100.0
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert len(checkpoint(db)) == 2


def test_changed_failure_resets_quarantine_streak(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    errors = iter(["first", "second", "first"])

    def broken(cs, **kw):
        raise RuntimeError(next(errors))

    monkeypatch.setattr(adapter, "embed_chunks", broken)
    for _ in range(3):
        clock[0] = 100.0
        assert invoke(source).exit_code == 1
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    assert not state["quarantined"]
    assert next(iter(state["failures"].values()))["count"] == 1


def test_growing_poison_prefix_does_not_reset_quarantine(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture

    def broken(cs, **kw):
        raise RuntimeError("stable encode failure")

    monkeypatch.setattr(adapter, "embed_chunks", broken)
    for _ in range(3):
        with (source / "a.jsonl").open("a") as f:
            f.write("{}\n")
        clock[0] = 100.0
        assert invoke(source).exit_code == 1
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    assert len(state["quarantined"]) == 1


def test_corrupt_entry_and_backlog_are_discarded(calendar_fixture, monkeypatch):
    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    path = next(db.parent.glob("index-checkpoint-*.json"))
    saved = json.loads(path.read_text())
    next(iter(saved["files"].values()))["signature"] = 7
    path.write_text(json.dumps(saved))
    next(db.parent.glob("index-backlog-*.json")).write_text('{"catalog": [], "failures": 3}')
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert "replay required" in result.output
    readback(db, chunks)


@pytest.mark.parametrize("sidecar", ["checkpoint", "backlog"])
def test_invalid_saved_signature_warns_and_recovers(calendar_fixture, monkeypatch, sidecar):
    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    path = next(db.parent.glob(f"index-{sidecar}-*.json"))
    saved = json.loads(path.read_text())
    key = str((source / "a.jsonl").resolve())
    signature = cli._CalendarIndexCheckpoint.signature(source / "a.jsonl")
    if sidecar == "checkpoint":
        # A negative prefix length must never reach fingerprint()'s read loop.
        saved["files"][key]["signature"][1] = -1
    else:
        # Shape-valid history with a corrupt scalar used to fail on every begin().
        signature[1] = "invalid-size"
        saved["failures"][key] = dict(signature=signature, count=3, prefix_sha256="invalid")
    path.write_text(json.dumps(saved))
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert "Warning: unreadable index" in result.output
    readback(db, chunks)
    assert invoke(source).exit_code == 0


def test_non_newline_prefix_requires_full_replay(calendar_fixture, monkeypatch):
    source, db, chunks, clock = calendar_fixture
    path = source / "a.jsonl"
    path.write_text("{}")
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    with path.open("a") as f:
        f.write("\n{}\n")
    replayed, embedded = trace_replay(monkeypatch)
    clock[0] = 100.0
    assert invoke(source).exit_code == 0
    assert replayed == [c.content for c in chunks]
    assert embedded == []
    readback(db, chunks)


def test_all_rejected_batch_never_loads_encoder(calendar_fixture, monkeypatch):
    source, db, chunks, _ = calendar_fixture
    chunks[:] = [replace(chunks[0], content='Recursive {"jsonrpc":"2.0","id":1,"method":"tools/call"}')]

    def forbidden(*a, **kw):
        pytest.fail("rejected input must not be embedded")

    monkeypatch.setattr(adapter, "embed_chunks", forbidden)
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert "rejected_chunks=1" in result.output
    assert next(iter(checkpoint(db).values()))["next_chunk"] == 1
    with ReadonlyStore(db) as store:
        assert store.conn.execute("SELECT COUNT(*) FROM chunks").fetchone() == (0,)


def finish_backlog_pass(tmp_path, *, files=1, chunks=1000, unknown=0, deferred=False):
    """Review probes exercise real sidecar reloads, without a DB/model/socket."""
    db = tmp_path / "probe.db"
    if not db.exists():
        db.write_bytes(b"fixture")
    cp = cli._CalendarIndexCheckpoint(db, tmp_path, None, False)
    cp.backlog = lambda: dict(files_remaining=files, chunks_remaining=chunks, uncounted_files=unknown)
    alarm = cp.finish(deferred=deferred)
    return alarm, json.loads(cp.backlog_path.read_text())


def test_r2_partial_inventory_holds_stall_and_best(tmp_path):
    for _ in range(3):
        finish_backlog_pass(tmp_path, files=5, chunks=500)
    alarm, state = finish_backlog_pass(tmp_path, files=5, chunks=101, unknown=4)
    assert state["stalled_passes"] == 2
    assert state["best_backlog"]["chunks_remaining"] == 500
    assert not alarm


def test_r1_interleaved_deferrals_preserve_stall_and_baseline(tmp_path):
    counts = []
    alarms = []
    for kind in "NNDNNDNNDNN":
        alarm, state = finish_backlog_pass(tmp_path, deferred=kind == "D")
        counts.append(state["stalled_passes"])
        alarms.append(alarm)
    assert counts == [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7]
    assert alarms == [False, False, False, False, True, False, True, True, False, True, True]
    # A deferred lower count is not the baseline for the next real pass.
    other = tmp_path / "shrinking"
    other.mkdir()
    finish_backlog_pass(other, chunks=500)
    finish_backlog_pass(other, chunks=1, deferred=True)
    alarm, state = finish_backlog_pass(other, chunks=400)
    assert not alarm and state["stalled_passes"] == 0


def test_r1_noisy_growth_compares_with_best_backlog(tmp_path):
    outcomes = [finish_backlog_pass(tmp_path, files=n) for n in (5, 4, 6, 5, 7)]
    assert [state["stalled_passes"] for _, state in outcomes] == [0, 0, 1, 2, 3]
    assert outcomes[-1][0]


def test_r1_measured_convergence_and_new_work_cycle_remain_healthy(tmp_path):
    for chunks in (1000, 900, 800, 700, 0, 600, 500, 400):
        alarm, state = finish_backlog_pass(tmp_path, files=int(chunks > 0), chunks=chunks)
        assert not alarm and state["stalled_passes"] == 0


def test_r1_pipeline_upgrade_replays_changed_prefix_admission(calendar_fixture, monkeypatch):
    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    # New chunker admits two prefix chunks instead of 66; appended inputs now
    # occupy positions 2 and 3, below the old offset. Never reuse that offset.
    chunks[:] = chunks[:2]
    with (source / "a.jsonl").open("a") as stream:
        stream.write("{}\n")
    chunks.extend(replace(chunks[0], content=f"Upgrade appended input {i}") for i in range(2))
    monkeypatch.setattr(index_pipeline, "INDEX_PIPELINE_VERSION", 2, raising=False)
    replayed, embedded = trace_replay(monkeypatch)
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert replayed == [c.content for c in chunks]
    assert embedded == chunks[2:]
    saved = next(iter(checkpoint(db).values()))
    assert saved["pipeline_version"] == index_pipeline.INDEX_PIPELINE_VERSION
    assert saved["next_chunk"] == len(chunks)
    with ReadonlyStore(db) as store:
        rows = list(
            store.conn.execute(
                "SELECT position,content FROM chunks WHERE position < ? ORDER BY position", (len(chunks),)
            )
        )
        assert rows == [(i, c.content) for i, c in enumerate(chunks)]
        assert store.conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_r1_pipeline_upgrade_retries_quarantine_with_fresh_failure_streak(calendar_fixture, monkeypatch):
    source, db, chunks, _ = calendar_fixture
    calls = []

    def broken(cs, **kw):
        calls.append(True)
        raise RuntimeError("stable code defect")

    monkeypatch.setattr(adapter, "embed_chunks", broken)
    for _ in range(3):
        assert invoke(source).exit_code == 1
    assert len(calls) == 3
    monkeypatch.setattr(index_pipeline, "INDEX_PIPELINE_VERSION", 2, raising=False)
    assert invoke(source).exit_code == 1
    assert len(calls) == 4
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    failure = next(iter(state["failures"].values()))
    assert failure["count"] == 1 and failure["pipeline_version"] == index_pipeline.INDEX_PIPELINE_VERSION
    assert not state["quarantined"]
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    readback(db, chunks)


@pytest.mark.parametrize("resource", ["enospc", "memory", "nested_oserror", "torch_oom"])
def test_r1_real_embedder_resource_errors_never_quarantine(calendar_fixture, monkeypatch, resource):
    import errno
    import sys
    from types import SimpleNamespace

    from brainlayer.embeddings import EmbeddingModel

    source, db, chunks, _ = calendar_fixture

    class DeviceOutOfMemoryError(RuntimeError):
        pass

    if resource == "torch_oom":
        # Test the already-loaded provider's typed error without importing torch.
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(OutOfMemoryError=DeviceOutOfMemoryError))

    class Encoder:
        calls = 0

        def encode(self, *args, **kwargs):
            self.calls += 1
            if resource == "memory":
                raise MemoryError("synthetic memory pressure")
            if resource == "torch_oom":
                raise DeviceOutOfMemoryError("synthetic device memory pressure")
            try:
                raise OSError(errno.ENOSPC, "synthetic disk full")
            except OSError as exc:
                if resource == "nested_oserror":
                    raise RuntimeError("encoder resource wrapper") from exc
                raise

    encoder = Encoder()
    model = EmbeddingModel()
    model._model = encoder
    monkeypatch.setattr(adapter, "embed_chunks", model.embed_chunks)
    for _ in range(4):
        result = invoke(source)
        assert result.exit_code == 1, result.output
        assert "INDEX_FILE_QUARANTINED" not in result.output
        state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
        assert not state["failures"] and not state["quarantined"]
    assert encoder.calls == 4
    assert checkpoint(db) == {}


def test_r2_cursor_unknown_fifty_does_not_advance_stall(tmp_path):
    for chunks in (10000, 9500, 9000, 8500):
        alarm, state = finish_backlog_pass(tmp_path, files=51, chunks=chunks, unknown=50)
        assert not alarm and state["stalled_passes"] == 0
        assert state["best_backlog"] is None


def test_r2_first_complete_measurement_establishes_best(tmp_path):
    for chunks in (10000, 9500, 9000):
        finish_backlog_pass(tmp_path, files=51, chunks=chunks, unknown=50)
    alarm, state = finish_backlog_pass(tmp_path, files=51, chunks=4400)
    assert not alarm and state["stalled_passes"] == 0
    assert state["best_backlog"]["chunks_remaining"] == 4400


def test_r2_quarantined_unknown_does_not_hide_measured_convergence(tmp_path, capsys):
    db = tmp_path / "probe.db"
    db.write_bytes(b"fixture")
    bad, good = tmp_path / "bad.jsonl", tmp_path / "good.jsonl"
    for path in (bad, good):
        path.write_text("{}\n")
    for number, chunks in enumerate((900, 700, 500, 300, 100)):
        cp = cli._CalendarIndexCheckpoint(db, tmp_path, None, False)
        cp.begin([bad, good])
        cp.measured(good, chunks)
        if number < 3:
            cp.failed(bad, ValueError("deterministic parse failure"))
        alarm = cp.finish()
        state = json.loads(cp.backlog_path.read_text())
        assert state["stalled_passes"] == 0
        assert alarm == (number >= 2)
        assert state["uncounted_files"] == int(number < 2)
    output = capsys.readouterr().out
    assert "INDEX_FILE_QUARANTINED" in output
    assert "INDEX_BACKLOG_STALLED" not in output


@pytest.mark.parametrize("bump", ["package", "pipeline"])
def test_r2_done_unchanged_file_stays_done_across_versions(calendar_fixture, monkeypatch, bump):
    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    if bump == "package":
        monkeypatch.setattr(cli, "__version__", cli.__version__ + "+package-only")
    else:
        monkeypatch.setattr(index_pipeline, "INDEX_PIPELINE_VERSION", 2, raising=False)
    seen = []
    monkeypatch.setattr(adapter, "embed_chunks", lambda cs, **kw: seen.extend(cs) or synthetic_vectors(cs))
    result = invoke(source)
    assert result.exit_code == 0, result.output
    assert not seen
    assert "files_remaining=0 chunks_remaining=0" in result.output
    assert next(iter(checkpoint(db).values()))["done"]
    readback(db, chunks)


def test_r2_pipeline_golden_admitted_output(tmp_path, monkeypatch):
    """Bump the pipeline constant AND add its reviewed hash when output changes."""
    import hashlib

    from brainlayer.pipeline.classify import classify_content
    from brainlayer.pipeline.extract import parse_jsonl

    records = [
        dict(type="user", message=dict(content="Why must append offsets preserve every admitted input position?")),
        dict(type="progress", message=dict(content="This progress event is noise and must be skipped.")),
        dict(
            type="assistant",
            message=dict(content="Keep a durable checkpoint only after the transaction commits. " * 55),
        ),
        dict(
            type="assistant",
            message=dict(
                content="```python\ndef checkpoint_after_commit(store):\n    store.commit()\n    return True\n```"
            ),
        ),
        dict(type="user", message=dict(content='Recursive MCP response {"jsonrpc":"2.0","method":"tools/call"}')),
        dict(type="user", message=dict(content="ok")),
        dict(type="user", message=dict(content="You are Claude Code, Anthropic's official CLI for Claude. " * 55)),
    ]
    source = tmp_path / "golden.jsonl"
    source.write_text("\n".join(json.dumps(record) for record in records) + "\nmalformed\n")
    chunks = []
    for record in parse_jsonl(source):
        classified = classify_content(record)
        if classified is not None:
            chunks.extend(index_pipeline.chunk_content(classified))
    rows = []

    class Writer:
        def upsert_chunks(self, admitted, embeddings, **kw):
            rows.extend(
                {
                    key: row[key]
                    for key in ("content", "content_type", "value_type", "position", "char_count", "metadata")
                }
                for row in admitted
            )
            return len(admitted)

    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    rejected = []
    adapter.index_chunks_to_sqlite(chunks, str(source), store=Writer(), on_rejected=rejected.append)
    assert rejected == [1]
    assert len(rows) >= 3  # The golden covers real splitting and both admission and rejection.
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    golden = {1: "98d4c376a48ea00f7cc48db03fa25bc79151296bae62005c2d7bf629a9e7311f"}
    assert digest == golden[index_pipeline.INDEX_PIPELINE_VERSION], (
        "Pipeline output changed: review it, bump INDEX_PIPELINE_VERSION, and add the new golden hash",
        digest,
    )


@pytest.mark.parametrize("stage", ["encode", "parse"])
@pytest.mark.parametrize("resource", ["enospc", "memory", "wrapped"])
def test_r2_resource_fault_skips_file_but_later_files_progress(calendar_fixture, monkeypatch, stage, resource):
    import errno

    source, db, chunks, _ = calendar_fixture
    (source / "b.jsonl").write_text("{}\n")
    calls = []

    def fail():
        if resource == "memory":
            raise MemoryError("synthetic memory pressure")
        try:
            raise OSError(errno.ENOSPC, "synthetic disk full")
        except OSError as exc:
            if resource == "wrapped":
                raise RuntimeError("encoder failed") from exc
            raise

    def parse(path):
        if path.name == "a.jsonl":
            calls.append("a")
            fail()
        return [{}]

    def encode(cs, **kw):
        calls.append("encode")
        if len(calls) == 1:
            fail()
        return synthetic_vectors(cs)

    if stage == "parse":
        monkeypatch.setattr("brainlayer.pipeline.extract.parse_jsonl", parse)
        monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    else:
        monkeypatch.setattr(adapter, "embed_chunks", encode)
    result = invoke(source)
    assert result.exit_code == 0, result.output
    saved = checkpoint(db)
    assert len(saved) == 1 and next(iter(saved)).endswith("b.jsonl")
    assert next(iter(saved.values()))["done"]
    assert "resource_files=1" in result.output
    assert "INDEX_RESOURCE_SKIPPED" in result.output
    # Rich may soft-wrap a long temporary path in the middle of its filename.
    assert "a.jsonl" in "".join(result.output.split()), result.output
    state = json.loads(next(db.parent.glob("index-backlog-*.json")).read_text())
    assert not state["failures"] and not state["quarantined"]
    if stage == "parse":
        assert calls == ["a"]  # A resource failure in inventory is skipped for this pass too.
    # On the next pass the resource file is retried, even though b is already done.
    monkeypatch.setattr("brainlayer.pipeline.extract.parse_jsonl", lambda p: [{}])
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)
    assert invoke(source).exit_code == 0
    assert len(checkpoint(db)) == 2


def test_r2_unrelated_exception_context_does_not_prevent_quarantine(tmp_path):
    db, path = tmp_path / "probe.db", tmp_path / "bad.jsonl"
    db.write_bytes(b"fixture")
    path.write_text("{}\n")
    for count in range(1, 4):
        cp = cli._CalendarIndexCheckpoint(db, tmp_path, None, False)
        cp.begin([path])
        try:
            try:
                raise OSError("unrelated earlier operation")
            except OSError:
                raise ValueError("deterministic bad file") from None
        except ValueError as exc:
            assert exc.__context__ is not None and exc.__cause__ is None
            assert cp.failed(path, exc) == (count == 3)
        cp.finish()
    assert next(iter(cp.failures.values()))["count"] == 3


def test_r2_checkpoint_publication_fault_still_fails_pass(calendar_fixture, monkeypatch):
    import errno

    from brainlayer.drive_credentials import _atomic_write

    source, db, chunks, _ = calendar_fixture
    monkeypatch.setattr(adapter, "embed_chunks", synthetic_vectors)

    def publish(path, payload):
        if path.name.startswith("index-checkpoint-") and payload["files"]:
            raise OSError(errno.ENOSPC, "checkpoint publication failed")
        return _atomic_write(path, payload)

    monkeypatch.setattr("brainlayer.drive_credentials._atomic_write", publish)
    result = invoke(source)
    assert result.exit_code == 1, result.output
    assert "INDEX_RESOURCE_SKIPPED" not in result.output
    assert checkpoint(db) == {}


def test_m1_arriving_work_does_not_stall_draining_passes(tmp_path, capsys):
    outcomes = []
    for before, after in ((1194, 975), (3069, 1393), (1990, 1577), (2475, 2138)):
        db = tmp_path / "probe.db"
        db.touch()
        cp = cli._CalendarIndexCheckpoint(db, tmp_path, None, False)
        cp.backlog = lambda: dict(files_remaining=2, chunks_remaining=after, uncounted_files=0)
        cp.backlog_before = dict(files_remaining=2, chunks_remaining=before, uncounted_files=0)
        alarm = cp.finish()
        outcomes.append((alarm, json.loads(cp.backlog_path.read_text())["stalled_passes"]))
    assert outcomes == [(False, 0)] * 4
    assert json.loads(cp.backlog_path.read_text())["growing_passes"] == 3
    output = capsys.readouterr().out
    assert "INDEX_BACKLOG_GROWING passes=3 leftover_chunks=2138 best_chunks=975" in output
    assert "INDEX_BACKLOG_STALLED" not in output


def test_measured_non_draining_passes_alarm(tmp_path):
    for number in range(1, 4):
        db = tmp_path / "probe.db"
        db.touch()
        cp = cli._CalendarIndexCheckpoint(db, tmp_path, None, False)
        cp.backlog = lambda: dict(files_remaining=1, chunks_remaining=100, uncounted_files=0)
        cp.mark_backlog_before()
        alarm = cp.finish()
        assert alarm == (number == 3)
