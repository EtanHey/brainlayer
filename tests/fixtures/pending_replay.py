"""Subprocess half of the Swift/Python restart test. Only the test's private DB."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from brainlayer.mcp.store_handler import _flush_pending_stores
from brainlayer.vector_store import VectorStore

db = Path(sys.argv[1])
assert db.name == "waitreaders.db" and os.environ["BRAINLAYER_DB"] == str(db)
queue = db.parent / "pending-stores.jsonl"
unlink = Path.unlink


def crash_before_unlink(path, *args, **kwargs):
    if path == queue:
        os._exit(73)
    return unlink(path, *args, **kwargs)


with VectorStore(db) as store:
    if sys.argv[2] == "replay":
        _flush_pending_stores(store, None)
        assert store.conn.execute("SELECT content,seen_count FROM chunks").fetchall() == [("orchid", 1)]
    elif sys.argv[2] == "crash":
        with patch.object(Path, "unlink", crash_before_unlink):
            _flush_pending_stores(store, None)
        raise AssertionError("did not reach queue removal")
