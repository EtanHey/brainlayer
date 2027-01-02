"""One embedder per Mac: the client routes to the BrainBar helper, falls back under a per-Mac lock.

Memory lane 10 Dec 2026: each Mac held three fp32 bge-large copies (helper, hotlane, index pass).
These tests pin the routing contract: encodes go to the helper's embed service, an unreachable
service falls back to ONE lock-serialized in-process copy that is logged and released, and the
wire format returns the exact float32 values the model produced.
"""

from __future__ import annotations

import fcntl
import logging
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from brainlayer import embed_service, embeddings
from brainlayer.brainbar_hybrid_helper import HybridSearchHelper, TieredEmbedder
from brainlayer.embed_service import (
    EmbedServiceClient,
    EmbedServiceUnavailable,
    RoutedEmbeddingModel,
    _FallbackGuard,
    decode_vectors,
    encode_vectors,
    request_slices,
)


def _vector(text: str, dim: int = embeddings.EMBEDDING_DIM) -> list[float]:
    # Deterministic float32-representable values derived from the text.
    seed = sum(text.encode()) % 997
    return [float(((seed + i * 37) % 1000) - 500) / 1024.0 for i in range(dim)]


class FakeModel:
    """EmbeddingModel's encode surface, with load/unload bookkeeping and no torch."""

    def __init__(self, name: str = "fake"):
        self.name = name
        self.model_name = embeddings.DEFAULT_MODEL
        self.device = None
        self.loaded = False
        self.loads = 0
        self.unloads = 0
        self.calls: list[tuple[str, object]] = []

    def _load_model(self):
        if not self.loaded:
            self.loaded = True
            self.loads += 1
        return self

    def unload(self) -> bool:
        was = self.loaded
        self.loaded = False
        self.unloads += was
        return was

    def embed_query(self, query: str) -> list[float]:
        self._load_model()
        self.calls.append(("query", query))
        return _vector("q:" + query)

    def embed_texts(self, texts: list[str], batch_size: int = 64, *, between_steps=None) -> list[list[float]]:
        self._load_model()
        self.calls.append(("texts", list(texts)))
        return [_vector(text) for text in texts]

    def embed_chunks(self, chunks, batch_size=32, on_progress=None, **_kwargs):
        self._load_model()
        self.calls.append(("chunks", [c.content for c in chunks]))
        out = [embeddings.EmbeddedChunk(chunk=c, embedding=_vector(c.content)) for c in chunks]
        if on_progress:
            on_progress(len(out), len(out))
        return out


class RefusingModel(FakeModel):
    """A local model that must never load: proves the service answered."""

    def _load_model(self):
        raise AssertionError("the in-process model must not load while the service answers")


@pytest.fixture
def service(tmp_path):
    """A real HybridSearchHelper serving embed requests on a temp socket, with a fake embedder."""
    socket_path = Path(f"/tmp/bl-embed-{os.getpid()}-{uuid.uuid4().hex[:8]}.sock")
    db_path = tmp_path / "brain.db"
    pointer = tmp_path / "embed.sock"
    active, idle = FakeModel("active"), FakeModel("idle")
    helper = HybridSearchHelper(
        socket_path=socket_path,
        db_path=db_path,
        embedder_factory=lambda idle_s: TieredEmbedder(idle_s, active=active, idle=idle),
    )
    helper.warm = lambda: (  # type: ignore[method-assign]
        setattr(helper, "_embedder", TieredEmbedder(300, active=active, idle=idle)),
        setattr(helper, "_ready", True),
    )
    thread = threading.Thread(target=helper.serve_forever, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not pointer.is_symlink() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pointer.is_symlink(), "helper must publish <db dir>/embed.sock"
    yield SimpleNamespace(helper=helper, pointer=pointer, active=active, idle=idle, socket_path=socket_path)
    helper.stop()
    thread.join(5)


def _chunk(content: str):
    from brainlayer.pipeline.chunk import Chunk
    from brainlayer.pipeline.classify import ContentType, ContentValue

    return Chunk(
        content=content,
        content_type=ContentType.USER_MESSAGE,
        value=ContentValue.MEDIUM,
        metadata={},
        char_count=len(content),
    )


def test_router_sends_passages_queries_and_chunks_to_the_service(service, tmp_path):
    router = RoutedEmbeddingModel(
        RefusingModel(),
        client=EmbedServiceClient(service.pointer),
        guard=_FallbackGuard(lock_path=tmp_path / "fallback.lock", linger_s=60),
    )

    texts = [f"passage {i}" for i in range(40)]  # > one service batch
    assert router.embed_texts(texts) == [_vector(t) for t in texts]
    assert router.embed_query("what changed") == _vector("q:what changed")

    progress = []
    chunks = [_chunk(f"chunk body {i}") for i in range(20)]
    embedded = router.embed_chunks(chunks, on_progress=lambda done, total: progress.append((done, total)))
    assert [e.chunk for e in embedded] == chunks
    assert [e.embedding for e in embedded] == [_vector(c.content) for c in chunks]
    assert progress[-1] == (20, 20)

    # Passages always run on the active (MPS) tier, in service-sized requests.
    passage_calls = [call for call in service.active.calls if call[0] == "texts"]
    assert all(len(texts) <= embed_service.SERVICE_BATCH for _, texts in passage_calls)
    assert not router.guard.held


def test_get_embedding_model_routes_outside_the_helper_and_not_inside(monkeypatch):
    monkeypatch.delenv(embed_service.FORBID_SOCKET_ENV, raising=False)
    monkeypatch.delenv(embed_service.ROUTING_ENV, raising=False)
    monkeypatch.setattr(embeddings, "_serve_locally", False)
    assert isinstance(embeddings.get_embedding_model(), RoutedEmbeddingModel)
    # A non-default model is never routed.
    assert isinstance(embeddings.get_embedding_model("some/other-model"), embeddings.EmbeddingModel)

    monkeypatch.setenv(embed_service.ROUTING_ENV, "0")
    assert isinstance(embeddings.get_embedding_model(), embeddings.EmbeddingModel)
    monkeypatch.delenv(embed_service.ROUTING_ENV)

    embeddings.serve_embeddings_locally()  # what the helper does at warm()
    assert isinstance(embeddings.get_embedding_model(), embeddings.EmbeddingModel)


def test_unit_tests_keep_the_plain_in_process_model():
    # conftest sets BRAINLAYER_FORBID_BRAINBAR_SOCKET=1; routing stays off so no unit test can
    # reach a live helper through the canonical DB pointer.
    assert os.environ.get(embed_service.FORBID_SOCKET_ENV) == "1"
    assert isinstance(embeddings.get_embedding_model(), embeddings.EmbeddingModel)


def _lock_is_held(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def test_unreachable_service_falls_back_under_the_lock_logs_and_releases(tmp_path, caplog):
    lock = tmp_path / "fallback.lock"
    local = FakeModel("local")
    held_during_call = []
    original = local.embed_texts

    def embed_texts(texts, batch_size=64):
        held_during_call.append(_lock_is_held(lock))
        return original(texts, batch_size)

    local.embed_texts = embed_texts
    router = RoutedEmbeddingModel(
        local,
        client=EmbedServiceClient(tmp_path / "no-such-pointer.sock"),
        guard=_FallbackGuard(lock_path=lock, linger_s=0.2),
    )
    with caplog.at_level(logging.WARNING, logger="brainlayer.embed_service"):
        assert router.embed_texts(["a", "b"]) == [_vector("a"), _vector("b")]

    assert held_during_call == [True], "the in-process copy must run under the per-Mac lock"
    assert any("embed service unavailable" in r.getMessage() for r in caplog.records), "fallback must be logged"
    assert local.loaded and _lock_is_held(lock), "weights and lock linger briefly for the next call"

    deadline = time.monotonic() + 3
    while (local.loaded or _lock_is_held(lock)) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not local.loaded and local.unloads == 1, "fallback weights are released after the linger"
    assert not _lock_is_held(lock)


def test_second_fallback_waits_for_the_first_copy_to_be_released(tmp_path):
    lock = tmp_path / "fallback.lock"
    first, second = FakeModel("first"), FakeModel("second")
    guard_a = _FallbackGuard(lock_path=lock, linger_s=60)  # stands in for process A
    guard_b = _FallbackGuard(lock_path=lock, linger_s=60)  # stands in for process B

    def unavailable():
        raise EmbedServiceUnavailable("down")

    guard_a.run(first, lambda: first.embed_query("x"), unavailable, "down", "test")
    assert first.loaded and guard_a.held

    finished = threading.Event()

    def other_process():
        guard_b.run(second, lambda: second.embed_query("y"), unavailable, "down", "test")
        finished.set()

    thread = threading.Thread(target=other_process, daemon=True)
    thread.start()
    assert not finished.wait(0.8), "a second copy must not load while the first holds the lock"
    assert not second.loaded

    guard_a.release()
    assert finished.wait(3)
    assert not first.loaded and second.loaded
    guard_b.release()
    thread.join(3)


def test_service_coming_back_releases_the_fallback_copy(service, tmp_path):
    local = FakeModel("local")
    guard = _FallbackGuard(lock_path=tmp_path / "fallback.lock", linger_s=60)
    down = RoutedEmbeddingModel(local, client=EmbedServiceClient(tmp_path / "missing.sock"), guard=guard)
    down.embed_query("first")
    assert local.loaded and guard.held

    up = RoutedEmbeddingModel(local, client=EmbedServiceClient(service.pointer), guard=guard)
    assert up.embed_query("second") == _vector("q:second")
    assert not local.loaded and not guard.held


def test_old_helper_without_embed_methods_falls_back(tmp_path):
    socket_path = Path(f"/tmp/bl-old-{os.getpid()}-{uuid.uuid4().hex[:8]}.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)

    def old_helper():
        conn, _ = server.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b'{"ok":false,"error":"ValueError"}\n')

    thread = threading.Thread(target=old_helper, daemon=True)
    thread.start()
    try:
        client = EmbedServiceClient(socket_path)
        with pytest.raises(EmbedServiceUnavailable, match="ValueError"):
            client.embed_query("q")
    finally:
        server.close()
        socket_path.unlink(missing_ok=True)
        thread.join(2)


def test_vector_wire_format_is_exact_float32():
    import numpy as np

    rng = np.random.default_rng(7)
    values = rng.standard_normal((3, 1024)).astype(np.float32)
    as_lists = [row.tolist() for row in values]  # what EmbeddingModel returns
    decoded = decode_vectors(encode_vectors(as_lists), 3)
    assert np.asarray(decoded, dtype=np.float32).tobytes() == values.tobytes()
    assert decoded == as_lists
    with pytest.raises(EmbedServiceUnavailable):
        decode_vectors(encode_vectors(as_lists), 2)


def test_request_slices_respect_count_and_byte_bounds():
    texts = ["x" * 10] * 40
    assert request_slices(texts, 16) == [(0, 16), (16, 32), (32, 40)]
    big = ["א" * 8192] * 30  # Hebrew: 2 bytes per char in UTF-8
    slices = request_slices(big, 64)
    assert slices[0][0] == 0 and slices[-1][1] == 30
    for start, end in slices:
        payload = sum(len(t.encode()) + 3 for t in big[start:end])
        assert payload <= embed_service.MAX_REQUEST_BYTES


@pytest.mark.embedding_model
def test_service_vectors_are_byte_identical_to_in_process(tmp_path):
    """Real bge-large: the helper's passages and queries equal in-process embed_chunks/embed_query."""
    import numpy as np

    local = embeddings.EmbeddingModel()
    chunks = [_chunk(f"Decision {i}: route encodes through one service per Mac. " * (1 + i % 7)) for i in range(24)]
    expected = np.asarray([e.embedding for e in local.embed_chunks(chunks)], dtype=np.float32)
    expected_query = np.asarray(local.embed_query("how does the embed service fall back"), dtype=np.float32)

    socket_path = Path(f"/tmp/bl-embed-real-{os.getpid()}.sock")
    helper = HybridSearchHelper(socket_path=socket_path, db_path=tmp_path / "brain.db")
    helper.warm = lambda: (  # type: ignore[method-assign]
        setattr(helper, "_embedder", TieredEmbedder(300)),
        setattr(helper, "_ready", True),
    )
    thread = threading.Thread(target=helper.serve_forever, daemon=True)
    thread.start()
    pointer = tmp_path / "embed.sock"
    deadline = time.monotonic() + 10
    while not pointer.is_symlink() and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        router = RoutedEmbeddingModel(
            embeddings.EmbeddingModel(),
            client=EmbedServiceClient(pointer),
            guard=_FallbackGuard(lock_path=tmp_path / "lock", linger_s=1),
        )
        got = np.asarray([e.embedding for e in router.embed_chunks(chunks)], dtype=np.float32)
        assert got.tobytes() == expected.tobytes()
        # Queries: byte-identical when served by the same tier (the active one after passages).
        got_query = np.asarray(router.embed_query("how does the embed service fall back"), dtype=np.float32)
        assert got_query.tobytes() == expected_query.tobytes()
        assert not router.guard.held
    finally:
        helper.stop()
        thread.join(10)
