"""What the search helper imports before its first full answer.

Measured 25 Dec 2026 (M4, 180,000 invented notes): 3 to 5 s from start to the first answer, nearly
all of it importing sentence_transformers (with transformers and sympy) and the MCP SDK's types. The
test counts imports, not seconds, so a busy machine cannot turn it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from brainlayer.bge_folder import KnownModel
from brainlayer.vector_store import VectorStore
from tests.test_bge_direct import NAME, PUBLISHED, WORDS, write_model

SRC = Path(__file__).resolve().parents[1] / "src"
# As wide as the vectors in the store, otherwise as small as it gets.
MODEL = KnownModel(NAME, **PUBLISHED, hidden=1024, layers=1, heads=16, feed_forward=16, vocabulary=104 + len(WORDS))
HEAVY = ("sentence_transformers", "transformers", "sympy", "scipy", "mcp", "mcp.types", "mcp_types")

START = """
import json, sys
from pathlib import Path
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper

db, sizes, heavy = Path(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3])
try:
    from brainlayer import bge_folder
    bge_folder.KNOWN = bge_folder.KnownModel(**sizes)
except ImportError:
    pass  # before this change: sentence_transformers loads the invented model
helper = HybridSearchHelper(db.with_name("h.sock"), db)
helper.warm()
answers = []
for query, wanted in (("helper answers", 5), ("too many", 100000), ("note", 5)):
    arguments = {"query": query, "num_results": wanted, "project": "garden"}
    answers.append(helper._handle_request({"method": "brain_search", "arguments": arguments}))
print(json.dumps({"heavy": [name for name in heavy if name in sys.modules], "answers": answers}))
"""


def test_the_helper_answers_in_full_without_the_heavy_libraries(tmp_path):
    write_model(Path.home(), MODEL)
    db = tmp_path / "invented.db"
    store = VectorStore(db)
    try:
        store.upsert_chunks(
            [
                {
                    "id": f"note-{number}",
                    "content": f"the search helper answers note {number}",
                    "metadata": {},
                    "source_file": "garden.jsonl",
                    "project": "garden",
                    "content_type": "assistant_text",
                    "char_count": 40,
                    "source": "claude_code",
                    "created_at": "2026-04-05T00:00:00Z",
                }
                for number in range(3)
            ],
            [[float(number == place) for place in range(1024)] for number in range(3)],
        )
    finally:
        store.close()
    env = {**os.environ, "PYTHONPATH": os.fspath(SRC), "HF_HUB_OFFLINE": "1", "BRAINLAYER_HYBRID_MPS_POLICY": "never"}
    env.pop("BRAINLAYER_FORBID_EMBEDDING_MODEL")  # the model it finds is the invented one above
    done = subprocess.run(
        [sys.executable, "-c", START, os.fspath(db), json.dumps(vars(MODEL)), json.dumps(HEAVY)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.splitlines()[-1])

    found, refused, again = result["answers"]
    for answer in (found, again):
        structured = answer["metadata"]["structuredContent"]
        assert structured["search_mode"] == "hybrid" and len(structured["results"]) == 3
    assert refused["isError"] and "num_results=100000 must be between" in refused["text"]
    assert result["heavy"] == []
