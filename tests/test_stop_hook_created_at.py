"""Stop hook must stamp created_at on realtime chunk inserts (the #455 fleet-wide NULL source)."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

HOOK = Path(__file__).resolve().parents[1] / "hooks" / "brainbar-stop-index.py"


def test_stop_hook_stamps_created_at(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    from brainlayer.drain import drain_once
    from brainlayer.vector_store import VectorStore

    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    payload = {
        "session_id": "deadbeef-0000-0000-0000-000000000000",
        "last_assistant_message": "x" * 64,
        "cwd": str(tmp_path),
        "transcript_path": "t.jsonl",
    }
    env = {"BRAINLAYER_DB": str(db), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
    )
    assert r.returncode == 0, r.stderr
    queue = tmp_path / ".brainlayer/queue"
    (note,) = queue.glob("*.jsonl")
    stamp = json.loads(note.read_text())["created_at"]
    assert drain_once(db_path=db, queue_dir=queue, log_path=tmp_path / "drain.log") == 1
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT created_at FROM chunks").fetchone()
    conn.close()
    assert row is not None, "no chunk inserted"
    assert row[0] == stamp
    assert row[0], "created_at is NULL — the regression this test guards"
    assert "T" in row[0] and row[0].endswith(("Z", "+00:00")), f"non-canonical stamp: {row[0]}"
