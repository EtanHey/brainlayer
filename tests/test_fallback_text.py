"""Exercise failed writes and alarm sinks using only invented data."""

import hashlib
import importlib.util
import io
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from brainlayer import t3_sources
from brainlayer.alarm import BrainLayerAlarm
from brainlayer.drain import _apply_event
from brainlayer.pipeline import secret_scrub
from brainlayer.vector_store import VectorStore

SECRET = "gh" + "p_" + "A1bc" * 9


def fail_scrub(*args, **kwargs):
    raise RuntimeError(SECRET)


@pytest.mark.parametrize("failure", ["locked", "scrub"])
def test_stop_fallback(tmp_path, monkeypatch, failure, caplog):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BRAINLAYER_MASK_PERSONAL_NUMBERS", "labelled")
    monkeypatch.delenv("BRAINLAYER_HOOKS_DISABLED", raising=False)
    monkeypatch.delenv("CLAUDE_NON_INTERACTIVE", raising=False)
    db = tmp_path / "hook.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    spec = importlib.util.spec_from_file_location("stop", Path(__file__).parents[1] / "hooks/brainbar-stop-index.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    message = "Synthetic response with credential " + SECRET + " and Bank account 12345678"
    body = "Assistant: " + message
    payload = {"session_id": "synthetic", "last_assistant_message": message}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    connect = sqlite3.connect
    with monkeypatch.context() as patch:
        if failure == "locked":
            lock = connect(db)
            lock.execute("BEGIN EXCLUSIVE")
            patch.setattr(sqlite3, "connect", lambda path, timeout: connect(path, timeout=0))
        else:
            patch.setattr(secret_scrub, "scrub_for_storage", fail_scrub)
        try:
            hook.main()
        finally:
            if failure == "locked":
                lock.close()
    assert all(SECRET.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert SECRET not in caplog.text
    event = json.loads((hook.QUEUE_DIR / "synthetic.jsonl").read_text())
    # Replaying a marked event must not run the number mask over its body again.
    if failure == "locked":
        monkeypatch.setattr(secret_scrub, "mask_for_storage", fail_scrub)
    store = VectorStore(tmp_path / "replay.db")
    try:
        _apply_event(store.conn, event)
        _apply_event(store.conn, event)
        rows = store.conn.execute("SELECT id, content, metadata FROM chunks").fetchall()
        if failure == "scrub":
            assert event == {
                "kind": "hook_refused",
                "session_id": "synthetic",
                "length": len(body),
                "error": "RuntimeError",
            }
            assert not rows
            assert "Turn of session synthetic not stored" in caplog.text
            assert SECRET not in caplog.text
            return
        digest = hashlib.sha256(body.encode()).hexdigest()[:16]
        assert event["numbers_masked"] == ["content"]
        assert "12345678" not in event["content"]
        ((chunk_id, content, metadata),) = rows
        assert chunk_id == f"rt-syntheti-{digest}"
        assert content == event["content"]
        assert json.loads(metadata)["id_digest"] == digest
        assert json.loads(metadata)["secret_scrub_redactions"]
    finally:
        store.close()


@pytest.mark.parametrize("case", ["secret", "locked", "broken"])
def test_t3_alarm_sinks(tmp_path, monkeypatch, capsys, caplog, case):
    db = tmp_path / "state.sqlite"
    db.touch()
    events = []
    monkeypatch.setattr("brainlayer.telemetry.emit", lambda dataset, event: events.append(event) or True)
    if case == "broken":
        monkeypatch.setattr(secret_scrub, "scrub_for_storage", fail_scrub)

    def fail_read(path):
        raise sqlite3.OperationalError("database is locked" if case == "locked" else "x " * 245 + SECRET)

    monkeypatch.setattr(t3_sources, "_tables", fail_read)
    with pytest.raises(BrainLayerAlarm) as caught:
        t3_sources.resolve_t3_sources(db)
    assert caught.value.code == "t3_source_unavailable"
    assert len(events) == 1
    for output in (caplog.text, capsys.readouterr().err, json.dumps(events)):
        assert "t3_source_unavailable" in output
        assert SECRET[:10] not in output
    error = caught.value.context["error"]
    assert len(error) <= 500
    if case == "locked":
        assert error == "database is locked"
    elif case == "broken":
        assert "withheld" in error


def test_a_crashing_t3_job_prints_no_raw_error(tmp_path, monkeypatch):
    """The job's stderr is a log file: the traceback above the alarm counts too."""
    db = tmp_path / "state.sqlite"
    db.touch()
    code = (
        "import sqlite3, sys\n"
        "sys.path[:0] = [sys.argv[3]]\n"
        "from brainlayer import t3_sources\n"
        "def fail_read(path):\n"
        "    raise sqlite3.DatabaseError('malformed database schema (' + sys.argv[2] + ')')\n"
        "t3_sources._tables = fail_read\n"
        "t3_sources.resolve_t3_sources(sys.argv[1])\n"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    source = str(Path(t3_sources.__file__).parents[1])
    run = subprocess.run([sys.executable, "-c", code, str(db), SECRET, source], capture_output=True, text=True)
    assert run.returncode != 0
    assert "Traceback" in run.stderr
    assert "BRAINLAYER_ALARM t3_source_unavailable" in run.stderr
    assert SECRET not in run.stderr + run.stdout
