from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from brainlayer import migrate
from brainlayer.embeddings import MAX_PASSAGE_CHARS
from brainlayer.runtime_store import ReadonlyStore
from brainlayer.vector_repair import reference_direction


def _chroma_note(tmp_path, monkeypatch, content, embedding):
    """One note in a fake ChromaDB; returns the fake model that would re-embed it."""
    chroma_path = tmp_path / "chroma"
    chroma_path.mkdir()
    collection = MagicMock(name="collection")
    collection.name = "source"
    collection.count.return_value = 1
    collection.get.return_value = {
        "ids": ["migrated"],
        "documents": [content],
        "metadatas": [{}],
        "embeddings": [embedding],
    }
    client = SimpleNamespace(list_collections=lambda: [collection])
    monkeypatch.setattr(migrate, "CHROMADB_AVAILABLE", True)
    monkeypatch.setattr(migrate, "CHROMADB_PATH", chroma_path)
    monkeypatch.setattr(migrate, "chromadb", SimpleNamespace(PersistentClient=lambda **kwargs: client), raising=False)
    monkeypatch.setattr(migrate, "Settings", lambda **kwargs: None, raising=False)
    model = MagicMock()
    model._load_model.return_value.encode.return_value = np.array([[0.25] * 1024])
    monkeypatch.setattr(migrate, "get_embedding_model", lambda: model)
    return model


@pytest.mark.parametrize("kind", ["ours", "foreign"])
def test_chromadb_vectors_of_another_model_are_embedded_again(tmp_path, monkeypatch, kind):
    """A 1024-long vector is not enough: bge-m3 vectors have that length too."""
    ours = reference_direction()
    foreign = np.roll(ours, 1) - (np.roll(ours, 1) @ ours) * ours
    vector = (ours if kind == "ours" else foreign).tolist()
    model = _chroma_note(tmp_path, monkeypatch, "a note", vector)

    target = tmp_path / "migrated.db"
    assert migrate.migrate_from_chromadb(target) is True

    assert model._load_model.return_value.encode.call_count == (kind == "foreign")
    store = ReadonlyStore(target)
    try:
        stored = store.conn.execute("SELECT embedding FROM chunk_vectors WHERE chunk_id='migrated'").fetchone()[0]
    finally:
        store.close()
    expected = vector if kind == "ours" else [0.25] * 1024
    assert stored == np.array(expected, np.float32).tobytes()


@pytest.mark.parametrize("content", ["ordinary migration passage", (" " * 32 + "return value\n") * 1000])
def test_chromadb_reembedding_bounds_model_input_without_changing_stored_content(tmp_path, monkeypatch, content):
    model = _chroma_note(tmp_path, monkeypatch, content, None)

    target = tmp_path / "migrated.db"
    assert migrate.migrate_from_chromadb(target) is True

    assert model._load_model.return_value.encode.call_args.args[0] == [content[:MAX_PASSAGE_CHARS]]
    store = ReadonlyStore(target)
    try:
        assert store.conn.execute("SELECT content FROM chunks WHERE id='migrated'").fetchone() == (content,)
        for table in ("chunk_vectors", "chunk_vectors_binary"):
            assert store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE chunk_id='migrated'").fetchone() == (1,)
    finally:
        store.close()
