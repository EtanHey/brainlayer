"""A test's first embedding-model load is a first load, whatever ran before it (#1986 CI).

``embeddings._loaded_model_names`` turns a process's second load into a local-cache-only reload.
tests/conftest.py clears it around every test; these two tests prove it in either order:
run ``test_a_..`` before ``test_b_..`` and the reverse, and both pass.
"""

from __future__ import annotations

import sys
from types import ModuleType

from brainlayer import embeddings


def _fake_sentence_transformers(monkeypatch, calls: list):
    class FakeSentenceTransformer:
        def __init__(self, model_name, *, device):  # no local_files_only: a first load never passes it
            calls.append((model_name, device))

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_a_one_test_loads_the_default_model(monkeypatch):
    calls: list = []
    _fake_sentence_transformers(monkeypatch, calls)
    embeddings.EmbeddingModel(device="cpu")._load_model()
    assert calls == [(embeddings.DEFAULT_MODEL, "cpu")]
    assert embeddings.DEFAULT_MODEL in embeddings._loaded_model_names


def test_b_the_next_test_still_gets_a_first_load(monkeypatch):
    calls: list = []
    _fake_sentence_transformers(monkeypatch, calls)
    embeddings.EmbeddingModel(device="cpu")._load_model()
    assert calls == [(embeddings.DEFAULT_MODEL, "cpu")]
