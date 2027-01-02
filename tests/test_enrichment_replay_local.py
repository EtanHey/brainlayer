"""Historical replay support cannot depend on a model producer or transport."""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class ReplayInterrupted(BaseException):
    pass


@pytest.mark.parametrize("driver", ["sqlite3", "apsw"])
@pytest.mark.parametrize("outer", [False, True], ids=["standalone", "nested"])
@pytest.mark.parametrize(
    "failure,stage",
    [
        pytest.param(ReplayInterrupted, "update", id="interrupt"),
        pytest.param(RuntimeError, "update", id="error"),
        pytest.param(None, "update", id="success"),
        pytest.param(ReplayInterrupted, "scrub", id="before-savepoint"),
        pytest.param(ReplayInterrupted, "promotion", id="after-release"),
    ],
)
def test_replay_closes_savepoint_and_span(driver, outer, failure, stage, tmp_path, monkeypatch):
    from brainlayer import enrichment_replay as replay
    from brainlayer import writer_telemetry as telemetry

    events = []
    spans = []
    monkeypatch.setenv("BRAINLAYER_WRITER_TELEMETRY", "1")
    monkeypatch.setattr(telemetry, "append_event", events.append)
    monkeypatch.setattr(telemetry, "_ensure_heartbeat_thread", lambda: None)
    monkeypatch.setattr(telemetry, "_flush_heartbeat", lambda path: None)
    monkeypatch.setattr(replay, "_ensure_raw_entities_json_column", lambda store: stage == "promotion")
    monkeypatch.setattr(replay, "enqueue_provenance_resolution_for_entities", lambda *args, **kwargs: None)

    def start(*args, **kwargs):
        span = telemetry.start_writer_span(*args, **kwargs)
        spans.append(span)
        return span

    monkeypatch.setattr(replay, "start_writer_span", start)
    error = failure("synthetic detail") if failure else None
    if driver == "apsw":
        apsw = pytest.importorskip("apsw")
        conn = apsw.Connection(":memory:")
        sql_error = apsw.SQLError
    else:
        conn = sqlite3.connect(":memory:", isolation_level=None)
        sql_error = sqlite3.OperationalError

    def update(**kwargs):
        conn.execute("UPDATE chunks SET summary = ? WHERE id = ?", (kwargs["summary"], kwargs["chunk_id"]))
        if error and stage == "update":
            raise error

    store = SimpleNamespace(conn=conn, db_path=tmp_path / "replay.db", update_enrichment=update)

    def interrupt(*args):
        raise error

    if stage == "scrub":
        monkeypatch.setattr(replay, "scrub_llm_output", interrupt)
    elif stage == "promotion":
        monkeypatch.setitem(sys.modules, "brainlayer.vector_store", SimpleNamespace(VectorStore=type(store)))
        monkeypatch.setitem(
            sys.modules, "brainlayer.kg_promotion", SimpleNamespace(promote_chunk_raw_entities=interrupt)
        )

    try:
        conn.execute("CREATE TABLE chunks(id TEXT, summary TEXT, provenance_class TEXT, raw_entities_json TEXT)")
        conn.execute("INSERT INTO chunks VALUES ('note', 'old', NULL, NULL)")
        if outer:
            conn.execute("BEGIN")
            conn.execute("INSERT INTO chunks VALUES ('caller', 'prior', NULL, NULL)")
        try:
            replay._apply_enrichment(store, {"id": "note"}, {"summary": "new"})
        except (ReplayInterrupted, RuntimeError) as caught:
            assert caught is error
        else:
            assert error is None

        (span,) = spans
        with telemetry._ACTIVE_LOCK:
            retained = span.txn_id in telemetry._ACTIVE_SPANS.get(span._heartbeat_path, {})
        rows = list(conn.execute("SELECT id, summary FROM chunks ORDER BY id"))
        expected = [("caller", "prior")] if outer else []
        expected.append(("note", "new" if not error or stage == "promotion" else "old"))
        assert (retained, conn.in_transaction, rows, [e["event"] for e in events]) == (
            False,
            outer,
            expected,
            ["txn_started", "txn_finished"],
        )
        assert events[0]["txn_id"] == events[1]["txn_id"] == span.txn_id
        # sqlite3 lacks getautocommit, so replay historically reports commit even when nested.
        success = "completed" if outer and driver == "apsw" else "commit"
        expected_outcome = "rollback" if error else success
        if stage in {"scrub", "promotion"}:
            expected_outcome = "error"
        if failure is RuntimeError:
            assert events[1]["error"] == "RuntimeError: synthetic detail"
        else:
            assert "synthetic detail" not in str(events[1]["error"])
            assert "synthetic detail" not in str(events)
        with pytest.raises(sql_error, match="no such savepoint"):
            conn.execute("RELEASE SAVEPOINT enrichment_apply_provenance")
        if outer:
            conn.execute("ROLLBACK")
            assert list(conn.execute("SELECT id, summary FROM chunks")) == [("note", "old")]
        assert events[1]["outcome"] == expected_outcome
    finally:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        finally:
            for span in spans:
                if not span._finished:
                    span.finish("rollback")
            conn.close()


def test_replay_support_cold_import_is_transport_free(tmp_path):
    root = Path(__file__).resolve().parents[1]
    code = r"""
import builtins, sys
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def local_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in ('brainlayer.pipeline.enrichment', 'brainlayer.enrichment_controller') or name.startswith(('requests', 'google.genai')):
        raise AssertionError(f'Replay support imported transport: {name}')
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = local_import
from brainlayer import enrichment_replay as replay
from brainlayer.chunk_write import canonical_content_hash
assert replay._content_hash is canonical_content_hash
assert replay._derive_chunk_provenance_class({'source':'mcp', 'source_file':'brainlayer-queue', 'content':'synthetic'}) == 'RAW-ETAN-DIRECT'
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(root / "src")],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_saved_result_apply_lives_outside_the_model_controller():
    from brainlayer.enrichment_replay import _apply_enrichment, _apply_enrichment_impl

    assert _apply_enrichment.__module__ == "brainlayer.enrichment_replay"
    assert _apply_enrichment_impl.__module__ == "brainlayer.enrichment_replay"


def test_historical_provenance_read_and_payload_helpers_are_local():
    from brainlayer import enrichment_replay

    for name in ("_get_chunk_readonly", "_previous_assistant_text", "_enrichment_update_payload"):
        assert getattr(enrichment_replay, name).__module__ == "brainlayer.enrichment_replay"


def test_historical_hash_and_class_helpers_are_local():
    from brainlayer import enrichment_replay

    for name in (
        "is_meta_research",
        "_is_duplicate_content",
        "_ensure_content_hash_column",
        "_backfill_content_hashes",
    ):
        assert getattr(enrichment_replay, name).__module__ == "brainlayer.enrichment_replay"


def test_controller_has_no_duplicate_historical_hash_helpers():
    import ast

    source = Path(__file__).resolve().parents[1] / "src/brainlayer/enrichment_controller.py"
    if not source.exists():
        import importlib.util

        assert importlib.util.find_spec("brainlayer.enrichment_controller") is None
        return
    names = {node.name for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef)}
    assert names.isdisjoint(
        {"is_meta_research", "_is_duplicate_content", "_ensure_content_hash_column", "_backfill_content_hashes"}
    )
