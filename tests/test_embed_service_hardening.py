"""PR #1986 review round 1: the four BLOCKING findings, each pinned by a test that fails on 29f0be79.

1. The fallback flock is held for the whole in-process encode (no release gap).
2. A service response is validated (model dimension, finite, nonzero) and the socket must be ours.
3. A passage fallback encodes on the service's passage device, not the caller's query device.
4. A promotion never reaches the network, so it cannot hold the serial accept loop.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from pathlib import Path

import pytest

from brainlayer import embeddings
from brainlayer.brainbar_hybrid_helper import TieredEmbedder
from brainlayer.embed_service import (
    EmbedServiceClient,
    EmbedServiceUnavailable,
    RoutedEmbeddingModel,
    _FallbackGuard,
    decode_vectors,
    encode_vectors,
)
from brainlayer.pipeline.chunk import Chunk
from brainlayer.pipeline.classify import ContentType, ContentValue
from tests.test_embed_service import FakeModel, _vector


class _Unreachable(EmbedServiceClient):
    def request(self, payload):
        raise EmbedServiceUnavailable("connect FileNotFoundError")


# --- 1. fallback flock race -------------------------------------------------------------------


class _GapMutex:
    """RLock stand-in that freezes the main thread the first time it fully releases the mutex while
    the guard holds the flock, and lets another thread call release() in that gap."""

    def __init__(self, guard: _FallbackGuard):
        self._lock = threading.RLock()
        self._depth: dict[int, int] = {}
        self._guard = guard
        self._main = threading.get_ident()
        self._armed = True
        self.gap = threading.Event()
        self.released = threading.Event()

    def __enter__(self):
        self._lock.acquire()
        tid = threading.get_ident()
        self._depth[tid] = self._depth.get(tid, 0) + 1
        return self

    def __exit__(self, *exc):
        tid = threading.get_ident()
        self._depth[tid] -= 1
        fire = tid == self._main and self._depth[tid] == 0 and self._armed and self._guard.held
        self._lock.release()
        if fire:
            self._armed = False
            self.gap.set()
            assert self.released.wait(10), "the releasing thread never ran"
        return False


def test_fallback_encode_keeps_the_flock_across_a_concurrent_release(tmp_path):
    lock_path = tmp_path / "embed-fallback.lock"
    guard = _FallbackGuard(lock_path=lock_path, linger_s=60)
    gap = _GapMutex(guard)
    guard._mutex = gap  # type: ignore[assignment]
    other_process = _FallbackGuard(lock_path=lock_path, linger_s=60)

    def releaser():
        if gap.gap.wait(10):
            guard.release()  # a linger expiry or a service-back release, in the worst spot
        gap.released.set()

    thread = threading.Thread(target=releaser, daemon=True)
    thread.start()
    seen = {}

    def local_fn():
        seen["held"] = guard.held
        # Another process (a second open file description) must not get the lock mid-encode.
        seen["other_got_lock"] = other_process._try_flock()
        return "vectors"

    try:
        assert guard.run(FakeModel(), local_fn, lambda: None, "down", "embedding") == "vectors"
    finally:
        gap.released.set()
        thread.join(5)
        other_process.release()
        guard.release()
    assert seen == {"held": True, "other_got_lock": False}


# --- 2. response validation and endpoint ownership ---------------------------------------------


def _response(vectors, dim=None):
    response = {"ok": True, **encode_vectors(vectors)}
    if dim is not None:
        response["dim"] = dim
    return response


@pytest.mark.parametrize(
    "vectors",
    [
        [[0.1] * 8],  # wrong dimension
        [[0.0] * embeddings.EMBEDDING_DIM],  # zero vector
        [[float("nan")] + [0.1] * (embeddings.EMBEDDING_DIM - 1)],
        [[float("inf")] + [0.1] * (embeddings.EMBEDDING_DIM - 1)],
    ],
    ids=["wrong-dim", "zero", "nan", "inf"],
)
def test_invalid_vectors_are_rejected(vectors):
    with pytest.raises(EmbedServiceUnavailable):
        decode_vectors(_response(vectors), 1)


def test_a_valid_model_sized_vector_decodes():
    vector = _vector("ok")
    assert decode_vectors(_response([vector]), 1) == [vector]


class _CannedServer:
    """A foreign endpoint: answers every request with the same response, on a socket of a given mode."""

    def __init__(self, response: dict, mode: int = 0o600):
        self.path = Path(f"/tmp/bl-canned-{os.getpid()}-{uuid.uuid4().hex[:8]}.sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        os.chmod(self.path, mode)
        self.server.listen(4)
        self.server.settimeout(5)
        self.response = response
        self.connections = 0
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        import json

        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            self.connections += 1
            with conn:
                conn.recv(1 << 20)
                conn.sendall(json.dumps(self.response).encode() + b"\n")

    def close(self):
        self.server.close()
        self.path.unlink(missing_ok=True)
        self.thread.join(2)


def test_bad_vectors_from_the_endpoint_take_the_fallback_and_are_never_returned(tmp_path):
    server = _CannedServer(_response([[0.0] * embeddings.EMBEDDING_DIM]))
    pointer = tmp_path / "embed.sock"
    pointer.symlink_to(server.path)
    local = FakeModel("local")
    router = RoutedEmbeddingModel(
        local, client=EmbedServiceClient(pointer), guard=_FallbackGuard(tmp_path / "lock", linger_s=60)
    )
    try:
        vector = router.embed_query("q")
    finally:
        router.guard.release()
        server.close()
    assert server.connections == 1 and local.calls == [("query", "q")]
    assert vector == _vector("q:q") and any(vector)


def test_client_refuses_a_socket_others_can_write(tmp_path):
    server = _CannedServer(_response([_vector("x")]), mode=0o666)
    pointer = tmp_path / "embed.sock"
    pointer.symlink_to(server.path)
    try:
        with pytest.raises(EmbedServiceUnavailable):
            EmbedServiceClient(pointer).embed_query("x")
        assert server.connections == 0
    finally:
        server.close()


def test_client_refuses_a_socket_owned_by_another_user(tmp_path, monkeypatch):
    server = _CannedServer(_response([_vector("x")]))
    pointer = tmp_path / "embed.sock"
    pointer.symlink_to(server.path)
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 4242)
    try:
        with pytest.raises(EmbedServiceUnavailable):
            EmbedServiceClient(pointer).embed_query("x")
        assert server.connections == 0
    finally:
        server.close()


def test_client_accepts_its_own_private_socket(tmp_path):
    server = _CannedServer(_response([_vector("x")]))
    pointer = tmp_path / "embed.sock"
    pointer.symlink_to(server.path)
    try:
        assert EmbedServiceClient(pointer).embed_query("x") == _vector("x")
    finally:
        server.close()


# --- 3. passage fallback device ------------------------------------------------------------------


class _DeviceModel(FakeModel):
    built: list["_DeviceModel"] = []

    def __init__(self, model_name=embeddings.DEFAULT_MODEL, *, device=None):
        super().__init__(f"built-{device}")
        self.model_name = model_name
        self.device = device
        _DeviceModel.built.append(self)


def test_passage_fallback_uses_the_service_passage_device_not_the_callers(tmp_path, monkeypatch):
    _DeviceModel.built = []
    monkeypatch.setattr(embeddings, "default_device", lambda: "mps")
    monkeypatch.setattr(embeddings, "EmbeddingModel", _DeviceModel)
    hotlane_local = FakeModel("hotlane-cpu")
    hotlane_local.device = "cpu"  # scripts/hotlane_brainbar_daemon.py builds its model with device="cpu"
    router = RoutedEmbeddingModel(
        hotlane_local,
        client=_Unreachable(tmp_path / "embed.sock"),
        guard=_FallbackGuard(tmp_path / "lock", linger_s=60),
    )
    chunk = Chunk(
        content="chunk text",
        content_type=ContentType.USER_MESSAGE,
        value=ContentValue.MEDIUM,
        metadata={},
        char_count=10,
    )
    try:
        router.embed_texts(["passage one", "passage two"])
        router.embed_chunks([chunk])
        router.embed_query("a query")
    finally:
        router.guard.release()
    passage_models = [m for m in _DeviceModel.built if m.calls]
    assert [m.device for m in passage_models] == ["mps"]
    assert [kind for kind, _ in passage_models[0].calls] == ["texts", "chunks"]
    # Queries are not stored: they may stay on the caller's device.
    assert [kind for kind, _ in hotlane_local.calls] == ["query"]


# --- 4. promotion never reaches the network --------------------------------------------------------


def test_promotion_with_a_cache_miss_never_blocks_on_the_network(monkeypatch):
    import sentence_transformers

    network_gate = threading.Event()
    network_calls = []

    class HubST:
        def __init__(self, name, device=None, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("not in the local cache")
            network_calls.append(device)
            network_gate.wait(30)  # a stalled Hub request

    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", HubST)
    monkeypatch.setattr(embeddings, "apply_mps_memory_cap", lambda *a, **k: None)
    monkeypatch.setattr(embeddings, "_loaded_model_names", {embeddings.DEFAULT_MODEL})  # the CPU tier loaded it
    idle = FakeModel("idle-cpu")
    tiered = TieredEmbedder(300, active=embeddings.EmbeddingModel(device="mps"), idle=idle)
    tiered.embed_query("first")  # served on CPU, asks for promotion

    finished = threading.Event()
    result = {}

    def tick():
        result["promoted"] = tiered.promote_if_pending()
        finished.set()

    worker = threading.Thread(target=tick, daemon=True)
    started = time.monotonic()
    worker.start()
    try:
        assert finished.wait(5), "promotion blocked on the network"
    finally:
        network_gate.set()
        worker.join(5)
    assert result == {"promoted": False} and network_calls == []
    assert time.monotonic() - started < 5
    # Still serving on the idle tier, and no retry on the very next query.
    assert tiered.embed_query("second") == _vector("q:second") and tiered.tier == "idle"
    assert tiered.promote_if_pending() is False and network_calls == []


def test_pointer_unlinked_between_lstat_and_readlink_takes_the_fallback(tmp_path, monkeypatch):
    """Round 2: a helper shutting down unlinks its pointer after the client's lstat; embed still answers."""
    server = _CannedServer(_response([_vector("x")]))
    pointer = tmp_path / "embed.sock"
    pointer.symlink_to(server.path)
    real_lstat = os.lstat

    def lstat_then_shutdown(path, *args, **kwargs):
        info = real_lstat(path, *args, **kwargs)
        if Path(path) == pointer:
            pointer.unlink()  # the helper's _retract_embed_pointer lands right here
        return info

    monkeypatch.setattr(os, "lstat", lstat_then_shutdown)
    local = FakeModel("local")
    router = RoutedEmbeddingModel(
        local, client=EmbedServiceClient(pointer), guard=_FallbackGuard(tmp_path / "lock", linger_s=60)
    )
    try:
        vector = router.embed_query("q")
    finally:
        router.guard.release()
        server.close()
    assert vector == _vector("q:q") and local.calls == [("query", "q")] and server.connections == 0
