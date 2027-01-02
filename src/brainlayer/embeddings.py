"""Fast embeddings with bge-large-en-v1.5.

The model runs on torch alone (``bge_direct``) when the folder on this disk is exactly the one that
module knows, and through sentence-transformers otherwise. The vectors are the same bytes.
"""

# `from __future__ import annotations` keeps every annotation in this module a
# lazy string, so a SentenceTransformer type hint never forces the (~3.7s) torch
# import at module-load time. torch and the model code are imported lazily
# inside _load_model() — this keeps `import brainlayer.embeddings` cheap, which
# is what lets the MCP server answer its initialize/tools/list handshake fast
# instead of stalling on the startup critical path (fix/mcp-lazy-connect).
from __future__ import annotations

import gc
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator, List, Optional

from .pipeline.chunk import Chunk

if TYPE_CHECKING:  # for type-checkers only; never imported at runtime module-load
    from sentence_transformers import SentenceTransformer

    from .bge_direct import DirectBGE

logger = logging.getLogger(__name__)

# Use bge-large-en-v1.5 for high-quality embeddings (1024 dims, 63.5 MTEB score)
DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
EMBEDDING_DIM = 1024  # bge-large dimension
# BGE reads 512 WordPiece tokens (typically ~2,000 characters). This 8,192-char
# bound covers ordinary text, but sparse-token inputs can be cut sooner: code
# indented by 32 spaces can span ~11,474 chars in that token window. Safety comes
# from encoding and comparing this exact prefix, not from covering every token.
# The model still applies its native token limit after this character bound.
MAX_PASSAGE_CHARS = 8192
MAX_QUERY_CHARS = 2000  # generous cap for query strings only (avoids degenerate inputs)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Suite hygiene, enforced where the cost is actually paid. tests/conftest.py sets this for every
# test that is not marked `embedding_model`, and it is inherited by subprocesses, so a spawned
# script cannot quietly load a 2.5 GB model that the in-process guards would have refused.
FORBID_MODEL_LOAD_ENV = "BRAINLAYER_FORBID_EMBEDDING_MODEL"

# MPS discipline. The caching allocator keeps every activation buffer it hands out until memory
# pressure crosses its low watermark (1.4x the device's recommended working set by default), so a
# long index pass ratchets the process up by gigabytes. The cap below is a hard per-process ceiling,
# applied once before the first MPS allocation; a batch that would cross it is split and retried
# instead of failing. empty_cache() after every passage batch returns the cached buffers.
MPS_MEMORY_CAP_ENV = "BRAINLAYER_MPS_MEMORY_CAP_GB"
DEFAULT_MPS_MEMORY_CAP_GB = 4.0
_mps_cap_lock = threading.Lock()
_mps_cap_applied = False
# Model names this process has loaded once. A reload (idle tiers release and reload weights
# every few minutes) reads the local cache only and never retries over the network: a Hub
# metadata round-trip on each reload measured 1.6 s instead of ~0.4 s on the helper's serial
# accept loop, and a stalled one would hold every request past its deadline.
_loaded_model_names: set[str] = set()


def _mps_memory_cap_bytes() -> int | None:
    """Configured MPS ceiling in bytes; None (no cap) for `0` or a negative value."""
    raw = os.environ.get(MPS_MEMORY_CAP_ENV)
    try:
        value = float(raw) if raw else DEFAULT_MPS_MEMORY_CAP_GB
    except ValueError:
        logger.warning("%s=%r is not a number; using %.1f", MPS_MEMORY_CAP_ENV, raw, DEFAULT_MPS_MEMORY_CAP_GB)
        value = DEFAULT_MPS_MEMORY_CAP_GB
    if not value > 0 or value == float("inf"):
        return None
    return int(value * 1024**3)


def _configure_mps_allocator(torch_module) -> None:
    # Large weights would otherwise share 1 GiB heaps with substantial unused space.
    key = "mps_large_alloc_threshold_mb"
    config = os.environ.get("PYTORCH_ALLOC_CONF", "").strip().rstrip(",")
    if any(item.partition(":")[0].strip() == key for item in config.split(",")):
        return
    # The setter replaces the entire configuration. Keep other keys and leave child processes alone.
    settings = f"{config}," if config else ""
    try:
        torch_module._C._accelerator_setAllocatorSettings(f"{settings}{key}:10")
    except Exception as exc:
        logger.warning("Could not set %s (%s); continuing with the existing allocator", key, type(exc).__name__)


def apply_mps_memory_cap(torch_module=None) -> float | None:
    """Configure the MPS allocator and optional ceiling once, before the first MPS allocation.

    Returns the fraction applied, or None when no cap applies (cap disabled, or the torch build
    lacks the API). Only the first call in a process acts.
    """
    global _mps_cap_applied
    with _mps_cap_lock:
        if _mps_cap_applied:
            return None
        _mps_cap_applied = True
        if torch_module is None:
            import torch as torch_module
        _configure_mps_allocator(torch_module)
        cap = _mps_memory_cap_bytes()
        if cap is None:
            logger.info("MPS memory cap disabled (%s)", MPS_MEMORY_CAP_ENV)
            return None
        mps = getattr(torch_module, "mps", None)
        recommended = getattr(mps, "recommended_max_memory", None)
        set_fraction = getattr(mps, "set_per_process_memory_fraction", None)
        if recommended is None or set_fraction is None:
            logger.warning("MPS memory cap unavailable in this torch build")
            return None
        total = int(recommended())
        if total <= 0:
            return None
        fraction = min(1.0, cap / total)
        set_fraction(fraction)
        logger.info(
            "MPS memory cap %.2f GiB (fraction %.3f of %.2f GiB recommended)",
            cap / 1024**3,
            fraction,
            total / 1024**3,
        )
        return fraction


def default_device() -> str:
    """`mps` when this torch build can use the GPU, else `cpu` (imports torch)."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _is_mps_oom(exc: BaseException) -> bool:
    return "MPS backend out of memory" in str(exc)


def _empty_mps_cache() -> None:
    try:
        import torch

        torch.mps.empty_cache()
    except Exception as exc:  # cache hygiene never fails an encode
        logger.debug("torch.mps.empty_cache failed: %s", type(exc).__name__)


def _encoder_layers(model) -> list:
    try:
        return list(model[0].auto_model.encoder.layer)
    except (AttributeError, IndexError, KeyError, TypeError):
        return []


@contextmanager
def _pause_between_layers(model, device: str | None, between_steps: Callable[[], None] | None) -> Iterator[None]:
    """Call ``between_steps`` before each transformer layer of the encodes inside this block.

    The batch itself is never cut. Its padding stays what it was, so its vectors stay byte-identical.
    Smaller batches do not keep them: on the CPU, 8 to 14 of 16 notes of mixed length matched when
    16 were cut to 8, 4, 2 or 1; on MPS, 9 of 16 matched when cut to single notes (M4, 25 Dec 2026).

    MPS runs layers after the Python call returns, so each pause first waits for the queued ones;
    otherwise the whole batch would already be on the GPU ahead of whoever is let in.
    ``between_steps`` may encode on the same model: its own layers do not pause again.
    An exception it raises abandons the batch.
    """
    if between_steps is None:
        yield
        return
    layers = _encoder_layers(model)
    if not layers:
        logger.warning("Embedding model has no recognizable layers; a batch cannot pause for a waiting search")
    paused = False

    def pause(_module, _args) -> None:
        nonlocal paused
        if paused:
            return
        paused = True
        try:
            if device == "mps":
                import torch

                torch.mps.synchronize()
            between_steps()
        finally:
            paused = False

    hooks = [layer.register_forward_pre_hook(pause) for layer in layers]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def embedding_input(content: str) -> str:
    """The shared passage representation for encoding and vector invalidation."""
    if len(content) > MAX_PASSAGE_CHARS:
        logger.info(
            "Bounded embedding input: truncated=1 original_chars=%d max_chars=%d",
            len(content),
            MAX_PASSAGE_CHARS,
        )
    return content[:MAX_PASSAGE_CHARS]


def guard_embedding_model_load(model_name: str) -> None:
    """Raise when this process has been told it must not load an embedding model."""
    if os.environ.get(FORBID_MODEL_LOAD_ENV) == "1":
        raise RuntimeError(
            f"{FORBID_MODEL_LOAD_ENV}=1: refusing to load `{model_name}`. A test that really needs "
            "a real embedding model must be marked `@pytest.mark.embedding_model`."
        )


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding vector."""

    chunk: Chunk
    embedding: List[float]


class LocalReloadUnavailable(RuntimeError):
    """A reload could not be served from the local cache; no network attempt was made."""


def _construct_sentence_transformer(factory, model_name: str, device: str):
    """Build the model; after this process's first load of ``model_name``, from the local cache ONLY.

    A reload never falls back to the network. The helper reloads on its serial accept loop
    (promotion), where a cache miss plus a stalled Hub request would hold every search past its
    deadline; failing fast lets the caller stay on the tier it has and say so.
    """
    if model_name not in _loaded_model_names:
        model = factory(model_name, device=device)
        _loaded_model_names.add(model_name)
        return model
    try:
        return factory(model_name, device=device, local_files_only=True)
    except TypeError as exc:
        raise LocalReloadUnavailable(
            f"sentence-transformers cannot reload {model_name} local-only (no local_files_only): {exc}"
        ) from None
    except (OSError, ValueError) as exc:
        raise LocalReloadUnavailable(
            f"local cache cannot serve a reload of {model_name}: {type(exc).__name__}"
        ) from None


def _load_direct(model_name: str, device: str) -> DirectBGE | None:
    """The model without sentence_transformers, whose import alone takes 2 to 3 s; None for the way back.

    It reads the local folder only, so it serves a first load and a reload alike. Whatever goes wrong
    here costs time and never the model: the caller loads it through sentence_transformers.
    """
    try:
        from . import bge_folder

        known = bge_folder.KNOWN
        try:
            folder = bge_folder.checked_folder(model_name, known)
        except bge_folder.NotThisModel as exc:
            reason = str(exc)
        else:
            from .bge_direct import DirectBGE

            model = DirectBGE(folder, device, known)
            _loaded_model_names.add(model_name)
            return model
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    logger.warning("Loading %s through sentence_transformers, which takes longer: %s", model_name, reason)
    return None


class EmbeddingModel:
    """The embedding model of one process and device, loaded on first use."""

    # Class default so instances built without __init__ (test doubles) still read it.
    _resolved_device: str | None = None

    def __init__(self, model_name: str = DEFAULT_MODEL, *, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model: DirectBGE | SentenceTransformer | None = None
        self._resolved_device: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> bool:
        """Release the weights and the MPS cache; the next encode reloads them.

        torch stays imported, so a reload reads the weights back from the OS page cache.
        Returns True when weights were resident.
        """
        if self._model is None:
            return False
        device = self._resolved_device
        self._model = None
        gc.collect()
        if device == "mps":
            _empty_mps_cache()
        logger.info("Released embedding model weights: %s device=%s", self.model_name, device)
        return True

    def _load_model(self) -> DirectBGE | SentenceTransformer:
        """Load model on first use.

        torch and the model code are imported here (not at module scope) so
        that merely importing this module — e.g. during MCP server startup
        validation — never pays the ~3.7s torch import cost.
        """
        if self._model is None:
            guard_embedding_model_load(self.model_name)

            device = self.device or default_device()
            if device == "mps":
                apply_mps_memory_cap()
            logger.info("Loading embedding model: %s device=%s", self.model_name, device)
            model = _load_direct(self.model_name, device)
            if model is None:
                from sentence_transformers import SentenceTransformer

                model = _construct_sentence_transformer(SentenceTransformer, self.model_name, device)
            self._model = model
            self._resolved_device = device
        return self._model

    @property
    def resolved_device(self) -> str | None:
        """The device the resident weights live on (None until loaded once)."""
        return self._resolved_device

    def _encode_passages(self, model: DirectBGE | SentenceTransformer, texts: List[str], batch_size: int):
        """encode() for passage batches: MPS cache returned after; a batch over the cap is split."""
        from .bge_folder import refuse_damaged_weights

        refuse_damaged_weights(self.model_name)
        try:
            return model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        except RuntimeError as exc:
            if self._resolved_device != "mps" or not _is_mps_oom(exc) or len(texts) <= 1:
                raise
            _empty_mps_cache()
            half = len(texts) // 2
            logger.warning(
                "MPS memory cap reached encoding %d passages; retrying as %d + %d",
                len(texts),
                half,
                len(texts) - half,
            )
            import numpy as np

            first = self._encode_passages(model, texts[:half], max(1, min(batch_size, half)))
            second = self._encode_passages(model, texts[half:], max(1, min(batch_size, len(texts) - half)))
            return np.concatenate([first, second])
        finally:
            if self._resolved_device == "mps":
                _empty_mps_cache()

    def embed_chunks(
        self,
        chunks: List[Chunk],
        batch_size: int = 32,
        on_progress: Optional[Callable[[int, int], None]] = None,
        *,
        on_timing: Callable[[str, float], None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> List[EmbeddedChunk]:
        """Generate embeddings for chunks."""
        if not chunks:
            return []

        if on_phase:
            on_phase("model_load")
        started = time.perf_counter()
        try:
            model = self._load_model()
        finally:
            if on_timing:
                on_timing("model_load_ms", (time.perf_counter() - started) * 1000)
        results = []
        total = len(chunks)

        texts = [embedding_input(chunk.content) for chunk in chunks]

        # Generate embeddings in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_chunks = chunks[i : i + batch_size]

            try:
                if on_phase:
                    on_phase("encode")
                started = time.perf_counter()
                try:
                    embeddings = self._encode_passages(model, batch_texts, batch_size)
                finally:
                    if on_timing:
                        on_timing("encode_ms", (time.perf_counter() - started) * 1000)
                if len(embeddings) != len(batch_chunks):
                    raise ValueError(f"encoder returned {len(embeddings)} vectors for {len(batch_chunks)} inputs")

                for chunk, embedding in zip(batch_chunks, embeddings):
                    results.append(EmbeddedChunk(chunk=chunk, embedding=embedding.tolist()))

            except Exception as e:
                # A compacted survivor list loses input positions and cannot prove
                # completion. Fail the invocation so every missing input is retryable.
                raise RuntimeError(f"Failed to embed input batch starting at {i}: {e}") from e

            if on_progress:
                on_progress(len(results), total)

        return results

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for search query with BGE prefix."""
        # Cap degenerate query inputs; model handles token truncation internally
        if len(query) > MAX_QUERY_CHARS:
            query = query[:MAX_QUERY_CHARS]
        query = embedding_input(query)
        model = self._load_model()

        # BGE models need query prefix for optimal retrieval
        prefixed_query = f"{BGE_QUERY_PREFIX}{query}"

        try:
            embedding = model.encode([prefixed_query], convert_to_numpy=True)[0]
            return embedding.tolist()
        except Exception as e:
            raise RuntimeError(f"Failed to embed query: {e}") from e

    def embed_texts(
        self, texts: List[str], batch_size: int = 64, *, between_steps: Callable[[], None] | None = None
    ) -> List[List[float]]:
        """Generate passage embeddings for stored chunk content in batches.

        ``between_steps`` is called between the model's layers (``_pause_between_layers``).
        """
        if not texts:
            return []

        model = self._load_model()
        try:
            with _pause_between_layers(model, self._resolved_device, between_steps):
                embeddings = self._encode_passages(model, [embedding_input(text) for text in texts], batch_size)
            return [embedding.tolist() for embedding in embeddings]
        except Exception as e:
            raise RuntimeError(f"Failed to embed text batch: {e}") from e


# Global model instances, keyed by model and requested device.
_embedding_models: dict[tuple[str, str | None], EmbeddingModel] = {}

# The BrainBar hybrid helper IS the per-Mac embed service. It calls serve_embeddings_locally() so
# its own get_embedding_model() returns the in-process model instead of routing to itself.
_serve_locally = False


def serve_embeddings_locally() -> None:
    global _serve_locally
    _serve_locally = True


def get_embedding_model(model_name: str = DEFAULT_MODEL, *, device: str | None = None):
    """Get the process's embedding model.

    Outside the BrainBar helper this returns a router with the same encode API: encodes go to the
    per-Mac embed service (the helper) and fall back to one lock-serialized in-process copy only
    while the service is unreachable (``brainlayer.embed_service``).
    """
    key = (model_name, device)
    if key not in _embedding_models:
        _embedding_models[key] = EmbeddingModel(model_name, device=device)
    local = _embedding_models[key]
    if _serve_locally:
        return local
    from . import embed_service

    if not embed_service.routing_enabled(model_name):
        return local
    return embed_service.routed_model(local)


def embed_chunks(
    chunks: List[Chunk],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    on_progress: Optional[Callable[[int, int], None]] = None,
    *,
    on_timing: Callable[[str, float], None] | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> List[EmbeddedChunk]:
    """Generate embeddings for chunks using global model."""
    model = get_embedding_model(model_name)
    return model.embed_chunks(chunks, batch_size, on_progress, on_timing=on_timing, on_phase=on_phase)


def embed_query(query: str, model_name: str = DEFAULT_MODEL) -> List[float]:
    """Generate embedding for search query using global model."""
    model = get_embedding_model(model_name)
    return model.embed_query(query)
