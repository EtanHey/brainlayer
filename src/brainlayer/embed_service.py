"""One embedder per Mac: the client side of the BrainBar helper's embed service.

The BrainBar hybrid helper (``brainbar_hybrid_helper``) is the only process that should hold
``BAAI/bge-large-en-v1.5``. Every other BrainLayer process (hotlane, ``brainlayer index``,
drain, CLI search) asks it for vectors over its socket. The helper publishes a stable pointer
beside the database (``<db dir>/embed.sock``, a symlink to its per-BrainBar socket), so a client
finds it without knowing BrainBar's pid.

When the service cannot answer (BrainBar not running, an older helper, CI), the router falls back
to an in-process copy, but only under a per-Mac advisory lock: at most one fallback copy exists on
the machine, its weights are released after a short linger, and every fallback is logged.

Wire format (one JSON line each way per connection, the helper's existing framing):
  -> {"method": "embed_passages", "texts": [...], "batch_size": 16}
  -> {"method": "embed_query", "query": "..."}
  <- {"ok": true, "encoding": "f32le-b64", "dim": 1024, "count": N, "vectors": "<base64>"}
Vectors travel as raw little-endian float32, so a decoded vector is bit-for-bit the float32 the
model produced; the byte-identity test in tests/test_embed_service.py pins it.
"""

from __future__ import annotations

import base64
import fcntl
import json
import logging
import math
import os
import socket
import stat
import sys
import threading
import time
from array import array
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, TypeVar

from .socket_hygiene import require_same_user

if TYPE_CHECKING:
    from .embeddings import EmbeddedChunk, EmbeddingModel
    from .pipeline.chunk import Chunk

LOGGER = logging.getLogger(__name__)

SOCKET_ENV = "BRAINLAYER_EMBED_SOCKET"
ROUTING_ENV = "BRAINLAYER_EMBED_SERVICE"
FORBID_SOCKET_ENV = "BRAINLAYER_FORBID_BRAINBAR_SOCKET"
FALLBACK_LINGER_ENV = "BRAINLAYER_EMBED_FALLBACK_LINGER_S"
POINTER_NAME = "embed.sock"
VECTOR_ENCODING = "f32le-b64"

# The helper reads at most 1,000,000 bytes per request line; stay under it with JSON overhead.
MAX_REQUEST_BYTES = 900_000
# The helper pauses a batch between the model's layers to answer waiting searches, so a search
# waits for one layer of 16 passages: ~110 ms on the CPU, ~26 ms on MPS (M4, whole batch 2.4 s
# and 0.6 s). Keep 16: on the CPU a different batch size changes the last bits of a vector
# (embeddings._pause_between_layers); on MPS 32, 16 and 8 were measured byte-identical.
SERVICE_BATCH = 16
MAX_SERVICE_TEXTS = 64
CONNECT_TIMEOUT_S = 2.0
# Above the helper's 90 s request deadline plus a queued request ahead of us. Searches may hold a
# batch for up to brainbar_hybrid_helper._MAX_BATCH_HELD_SECONDS on top of its own time.
IO_TIMEOUT_S = 200.0
DEFAULT_FALLBACK_LINGER_S = 30.0
_FALLBACK_LOG_INTERVAL_S = 60.0
# The 5-minute health canary's query (health_check.DEFAULT_CANARY_QUERY reads this constant).
# BrainBar rebuilds the helper's arguments, so the query is the only marker that reaches it.
HEALTH_CANARY_QUERY = "agentopology"

T = TypeVar("T")


class EmbedServiceUnavailable(RuntimeError):
    """The embed service could not produce vectors for this request."""


def routing_enabled(model_name: str) -> bool:
    from .embeddings import DEFAULT_MODEL

    if model_name != DEFAULT_MODEL:
        return False
    if os.environ.get(ROUTING_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    # Unit tests run with this set; they keep today's plain in-process model unless a test builds
    # a RoutedEmbeddingModel itself.
    return os.environ.get(FORBID_SOCKET_ENV) != "1"


def service_pointer_path(db_path: Path | None = None) -> Path:
    explicit = os.environ.get(SOCKET_ENV)
    if explicit:
        return Path(explicit).expanduser()
    if db_path is None:
        from .paths import get_db_path

        db_path = get_db_path()
    return Path(db_path).expanduser().parent / POINTER_NAME


def encode_vectors(vectors: List[List[float]]) -> dict:
    dim = len(vectors[0]) if vectors else 0
    flat = array("f")
    for vector in vectors:
        if len(vector) != dim:
            raise ValueError("ragged vectors")
        flat.extend(vector)
    if sys.byteorder != "little":
        flat.byteswap()
    return {
        "encoding": VECTOR_ENCODING,
        "dim": dim,
        "count": len(vectors),
        "vectors": base64.b64encode(flat.tobytes()).decode("ascii"),
    }


def _expected_dim() -> int:
    from .embeddings import EMBEDDING_DIM

    return EMBEDDING_DIM


def decode_vectors(response: dict, expected: int, dim: int | None = None) -> List[List[float]]:
    """Decode and validate a service response; anything off raises EmbedServiceUnavailable.

    A rejected response takes the caller's fallback path, so a wrong or foreign endpoint can never
    have its vectors stored: the dimension must be the model's, and every value finite with a
    nonzero norm.
    """
    want_dim = _expected_dim() if dim is None else dim
    if response.get("encoding") != VECTOR_ENCODING:
        raise EmbedServiceUnavailable(f"unexpected vector encoding {response.get('encoding')!r}")
    got_dim, count = response.get("dim"), response.get("count")
    if count != expected or got_dim != want_dim:
        raise EmbedServiceUnavailable(
            f"service returned {count} vectors (dim {got_dim}) for {expected} inputs (want dim {want_dim})"
        )
    flat = array("f")
    try:
        flat.frombytes(base64.b64decode(response.get("vectors") or "", validate=True))
    except (ValueError, TypeError):
        raise EmbedServiceUnavailable("vector payload is not valid base64 float32") from None
    if sys.byteorder != "little":
        flat.byteswap()
    if len(flat) != want_dim * count:
        raise EmbedServiceUnavailable("vector payload length mismatch")
    values = flat.tolist()
    vectors = [values[i * want_dim : (i + 1) * want_dim] for i in range(count)]
    for vector in vectors:
        if not all(math.isfinite(value) for value in vector):
            raise EmbedServiceUnavailable("service returned a non-finite vector")
        if not any(vector):
            raise EmbedServiceUnavailable("service returned a zero vector")
    return vectors


def _check_owned_socket(path: str) -> None:
    """Refuse an endpoint this user does not own, that others can write, or that is not a socket."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        raise EmbedServiceUnavailable("embed service socket is missing") from None
    except OSError as exc:
        raise EmbedServiceUnavailable(f"stat {type(exc).__name__}") from None
    if not stat.S_ISSOCK(info.st_mode):
        raise EmbedServiceUnavailable("embed service endpoint is not a socket")
    if info.st_uid != os.getuid():
        raise EmbedServiceUnavailable(f"embed service socket is owned by uid {info.st_uid}, not {os.getuid()}")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise EmbedServiceUnavailable("embed service socket is group- or other-writable")


class EmbedServiceClient:
    """Talks to the helper's socket through the DB-relative pointer."""

    def __init__(
        self,
        pointer: Path | None = None,
        *,
        connect_timeout: float = CONNECT_TIMEOUT_S,
        io_timeout: float = IO_TIMEOUT_S,
    ):
        self._pointer = pointer
        self.connect_timeout = connect_timeout
        self.io_timeout = io_timeout

    @property
    def pointer(self) -> Path:
        return self._pointer if self._pointer is not None else service_pointer_path()

    def _target(self) -> str:
        pointer = self.pointer
        try:
            link = os.lstat(pointer)
        except FileNotFoundError:
            raise EmbedServiceUnavailable(f"no embed service pointer at {pointer}") from None
        except OSError as exc:
            raise EmbedServiceUnavailable(f"pointer {type(exc).__name__}") from None
        if link.st_uid != os.getuid():
            raise EmbedServiceUnavailable(f"embed service pointer is owned by uid {link.st_uid}, not {os.getuid()}")
        if stat.S_ISLNK(link.st_mode):
            try:
                target = os.readlink(pointer)
            except OSError as exc:  # unlinked by a helper shutting down after the lstat above
                raise EmbedServiceUnavailable(f"pointer {type(exc).__name__}") from None
            if not os.path.isabs(target):
                target = os.path.join(os.path.dirname(os.fspath(pointer)), target)
        else:
            target = os.fspath(pointer)  # not a symlink: the socket itself
        _check_owned_socket(target)
        return target

    def request(self, payload: dict) -> dict:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(data) > MAX_REQUEST_BYTES + 100_000:
            raise ValueError("embed request exceeds the helper's line limit")
        target = self._target()
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except OSError as exc:
            raise EmbedServiceUnavailable(f"socket {type(exc).__name__}") from None
        try:
            sock.settimeout(self.connect_timeout)
            try:
                sock.connect(target)
                require_same_user(sock, target)
            except OSError as exc:
                raise EmbedServiceUnavailable(f"connect {type(exc).__name__}") from None
            sock.settimeout(self.io_timeout)
            try:
                sock.sendall(data)
                chunks: list[bytes] = []
                while True:
                    chunk = sock.recv(1 << 20)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    if chunk.endswith(b"\n"):
                        break
            except OSError as exc:  # socket.timeout is an OSError
                raise EmbedServiceUnavailable(f"io {type(exc).__name__}") from None
        finally:
            sock.close()
        try:
            response = json.loads(b"".join(chunks).decode("utf-8"))
        except ValueError:
            raise EmbedServiceUnavailable("malformed or empty response") from None
        if not isinstance(response, dict) or not response.get("ok"):
            error = response.get("error") if isinstance(response, dict) else None
            raise EmbedServiceUnavailable(f"service error {error}")
        return response

    def embed_passages(self, texts: List[str], batch_size: int = SERVICE_BATCH) -> List[List[float]]:
        response = self.request({"method": "embed_passages", "texts": texts, "batch_size": batch_size})
        return decode_vectors(response, len(texts))

    def embed_query(self, query: str) -> List[float]:
        return decode_vectors(self.request({"method": "embed_query", "query": query}), 1)[0]


def request_slices(texts: List[str], max_items: int = SERVICE_BATCH) -> List[tuple[int, int]]:
    """Split passages into [start, end) slices that fit one service request each."""
    slices: list[tuple[int, int]] = []
    start, size = 0, 0
    for index, text in enumerate(texts):
        cost = len(json.dumps(text, ensure_ascii=False).encode("utf-8")) + 1
        if index > start and (index - start >= max_items or size + cost > MAX_REQUEST_BYTES):
            slices.append((start, index))
            start, size = index, 0
        size += cost
    if start < len(texts):
        slices.append((start, len(texts)))
    return slices


def _fallback_lock_path() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "brainlayer"
    return cache / "embed-fallback.lock"


def _positive_seconds(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 and value != float("inf") else default


class _FallbackGuard:
    """At most one in-process copy per Mac while the service is unreachable.

    The copy is loaded under an exclusive flock on a per-user lock file and keeps it until its
    weights are released: after ``linger`` seconds without a fallback call, or as soon as the
    service answers again. Another process that needs a fallback meanwhile waits for the lock,
    re-trying the service while it waits.
    """

    def __init__(self, lock_path: Path | None = None, linger_s: float | None = None):
        self._lock_path = lock_path
        self.linger_s = (
            linger_s if linger_s is not None else _positive_seconds(FALLBACK_LINGER_ENV, DEFAULT_FALLBACK_LINGER_S)
        )
        self._mutex = threading.RLock()
        self._fd: Optional[int] = None
        self._model: Optional["EmbeddingModel"] = None
        self._loaded_by_guard = False
        self._last_use = 0.0
        self._timer: Optional[threading.Timer] = None
        self._log_last = 0.0
        self._log_suppressed = 0

    @property
    def lock_path(self) -> Path:
        return self._lock_path if self._lock_path is not None else _fallback_lock_path()

    @property
    def held(self) -> bool:
        return self._fd is not None

    def _try_flock(self) -> bool:
        path = self.lock_path
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd
        return True

    def _holder(self) -> str:
        try:
            return self.lock_path.read_text().strip() or "?"
        except OSError:
            return "?"

    def _log(self, reason: str, what: str) -> None:
        now = time.monotonic()
        if self._log_last and now - self._log_last < _FALLBACK_LOG_INTERVAL_S:
            self._log_suppressed += 1
            return
        LOGGER.warning(
            "embed service unavailable (%s); %s in-process under the per-Mac fallback lock %s "
            "(pid %d; %d fallback calls since the last line)",
            reason,
            what,
            self.lock_path,
            os.getpid(),
            self._log_suppressed,
        )
        self._log_last, self._log_suppressed = now, 0

    def run(
        self,
        model: "EmbeddingModel",
        local_fn: Callable[[], T],
        retry_service: Callable[[], T],
        reason: str,
        what: str,
    ) -> T:
        waited_logged = False
        next_retry = time.monotonic() + 5.0
        while True:
            # Taking (or finding) the flock and encoding are ONE critical section: releasing the
            # mutex in between let a linger expiry or a service-back release() drop the flock
            # while this thread went on to encode, so a second process could load a second copy.
            with self._mutex:
                if self._fd is not None or self._try_flock():
                    return self._encode_locked(model, local_fn, reason, what)
            if not waited_logged:
                LOGGER.warning(
                    "embed service unavailable (%s); waiting for the per-Mac fallback lock %s held by pid %s",
                    reason,
                    self.lock_path,
                    self._holder(),
                )
                waited_logged = True
            if time.monotonic() >= next_retry:
                next_retry = time.monotonic() + 5.0
                try:
                    return retry_service()
                except EmbedServiceUnavailable:
                    pass
            time.sleep(0.5)

    def _encode_locked(self, model: "EmbeddingModel", local_fn: Callable[[], T], reason: str, what: str) -> T:
        """Encode in-process. Caller holds the mutex AND the flock for the whole call."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._model is not None and self._model is not model:
            self._release_model_locked()
        if self._model is None:
            self._model = model
            self._loaded_by_guard = not model.loaded
        self._log(reason, what)
        try:
            return local_fn()
        finally:
            self._last_use = time.monotonic()
            self._arm_timer_locked()

    def _arm_timer_locked(self) -> None:
        timer = threading.Timer(self.linger_s, self._linger_expired)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _linger_expired(self) -> None:
        with self._mutex:
            if time.monotonic() - self._last_use < self.linger_s * 0.99:
                return  # a newer call re-armed the timer
            self.release()

    def _release_model_locked(self) -> None:
        if self._model is not None and self._loaded_by_guard:
            self._model.unload()
        self._model = None
        self._loaded_by_guard = False

    def release(self) -> None:
        """Drop the fallback copy (if this guard loaded it) and the per-Mac lock."""
        with self._mutex:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._release_model_locked()
            if self._fd is not None:
                fd, self._fd = self._fd, None
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


_GUARD = _FallbackGuard()


class RoutedEmbeddingModel:
    """EmbeddingModel's encode API, served by the per-Mac embed service.

    Falls back to the wrapped in-process model (lock-serialized, released after a linger) only
    while the service is unreachable. Other attributes pass through to the wrapped model.
    """

    def __init__(
        self,
        local: "EmbeddingModel",
        client: EmbedServiceClient | None = None,
        guard: _FallbackGuard | None = None,
    ):
        self.local = local
        self.client = client or EmbedServiceClient()
        self.guard = guard or _GUARD
        self.model_name = local.model_name
        self.device = local.device
        self._passage_model: Optional["EmbeddingModel"] = None
        self._passage_lock = threading.Lock()

    def __getattr__(self, name: str):
        # Only reached for attributes not set in __init__ (_load_model, loaded, unload, ...), so
        # explicit local-model users such as the benchmark keep working.
        if name == "local":
            raise AttributeError(name)
        return getattr(self.local, name)

    def passage_model(self) -> "EmbeddingModel":
        """The in-process model for a passage fallback, on the device the service encodes passages on.

        Stored vectors must not depend on whether the helper was up: the helper encodes every
        passage batch on its active tier (``default_device()``: MPS when available), so a fallback
        does too, even for a caller that asked for CPU queries (the hotlane's ``device="cpu"``).
        The device is resolved only on a fallback, because ``default_device()`` imports torch.
        """
        from . import embeddings

        with self._passage_lock:
            if self._passage_model is None:
                device = embeddings.default_device()
                if self.local.device in (None, device):
                    self._passage_model = self.local
                else:
                    self._passage_model = embeddings.EmbeddingModel(self.local.model_name, device=device)
            return self._passage_model

    def _call(
        self,
        service_fn: Callable[[], T],
        local_fn: Callable[["EmbeddingModel"], T],
        what: str,
        model_fn: Callable[[], "EmbeddingModel"] | None = None,
    ) -> T:
        try:
            result = service_fn()
        except EmbedServiceUnavailable as exc:
            model = (model_fn or (lambda: self.local))()
            return self.guard.run(model, lambda: local_fn(model), service_fn, str(exc), what)
        if self.guard.held:
            self.guard.release()  # the service is back: drop the fallback copy now
        return result

    def _service_passages(self, inputs: List[str]) -> List[List[float]]:
        vectors: list[list[float]] = []
        for start, end in request_slices(inputs, SERVICE_BATCH):
            vectors.extend(self.client.embed_passages(inputs[start:end], batch_size=SERVICE_BATCH))
        return vectors

    def embed_query(self, query: str) -> List[float]:
        return self._call(
            lambda: self.client.embed_query(query),
            lambda model: model.embed_query(query),
            "embedding a query",
        )

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        if not texts:
            return []
        from .embeddings import embedding_input

        inputs = [embedding_input(text) for text in texts]
        return self._call(
            lambda: self._service_passages(inputs),
            lambda model: model.embed_texts(texts, batch_size),
            f"embedding {len(texts)} passages",
            self.passage_model,
        )

    def embed_chunks(
        self,
        chunks: List["Chunk"],
        batch_size: int = 32,
        on_progress: Optional[Callable[[int, int], None]] = None,
        *,
        on_timing: Callable[[str, float], None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> List["EmbeddedChunk"]:
        from .embeddings import EmbeddedChunk, embedding_input

        if not chunks:
            return []
        if on_phase:
            on_phase("model_load")
        if on_timing:
            on_timing("model_load_ms", 0.0)
        total = len(chunks)
        inputs = [embedding_input(chunk.content) for chunk in chunks]
        results: list[EmbeddedChunk] = []
        for start, end in request_slices(inputs, SERVICE_BATCH):
            if on_phase:
                on_phase("encode")
            started = time.perf_counter()
            failure: EmbedServiceUnavailable | None = None
            try:
                vectors = self.client.embed_passages(inputs[start:end], batch_size=SERVICE_BATCH)
            except EmbedServiceUnavailable as exc:
                failure = exc
            if on_timing:
                on_timing("encode_ms", (time.perf_counter() - started) * 1000)
            if failure is not None:
                # Order is preserved: the vectors so far, then the remainder in-process.
                return results + self._fallback_chunks(
                    chunks, start, batch_size, on_progress, on_timing, on_phase, failure
                )
            results.extend(EmbeddedChunk(chunk=c, embedding=v) for c, v in zip(chunks[start:end], vectors))
            if on_progress:
                on_progress(len(results), total)
        if self.guard.held:
            self.guard.release()
        return results

    def _fallback_chunks(self, chunks, start, batch_size, on_progress, on_timing, on_phase, exc):
        remaining = chunks[start:]
        total = len(chunks)
        progress = (lambda done, _total: on_progress(start + done, total)) if on_progress else None
        model = self.passage_model()

        def local_fn():
            return model.embed_chunks(remaining, batch_size, progress, on_timing=on_timing, on_phase=on_phase)

        def retry_service():
            from .embeddings import EmbeddedChunk, embedding_input

            inputs = [embedding_input(chunk.content) for chunk in remaining]
            vectors = self._service_passages(inputs)
            return [EmbeddedChunk(chunk=c, embedding=v) for c, v in zip(remaining, vectors)]

        return self.guard.run(model, local_fn, retry_service, str(exc), f"embedding {len(remaining)} chunks")


_ROUTERS: dict[int, RoutedEmbeddingModel] = {}
_ROUTERS_LOCK = threading.Lock()


def routed_model(local: "EmbeddingModel") -> RoutedEmbeddingModel:
    with _ROUTERS_LOCK:
        router = _ROUTERS.get(id(local))
        if router is None or router.local is not local:
            router = RoutedEmbeddingModel(local)
            _ROUTERS[id(local)] = router
        return router
