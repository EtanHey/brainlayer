"""Persistent BrainBar helper for canonical Python hybrid search.

BrainBar owns the MCP socket and write queue. This helper owns the Python
retrieval stack so BrainBar search results use the same RRF hybrid path as the
Python MCP implementation without porting ranking logic to Swift.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import random
import re
import select
import signal
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from . import date_range, rerank, search_profile
from .question_record import QuestionRecord, failed_lookup, lookups_of_one_answer

# A profile id is only ever the shape search_profile.new_query_id() (and BrainBar's
# SearchProfileLogger.newQueryID()) generates; anything else is client-chosen text.
_PROFILE_QUERY_ID_RE = re.compile(r"q-[0-9A-Fa-f]{12}")
_ACCEPT_TIMEOUT_SECONDS = 0.25
# Work per idle gap on the list of vector pages: 2,100 blocks of 4 MB take minutes, once per
# process, and a search that arrives meanwhile waits for one block at most.
_LEARNING_SECONDS = 0.01
_CONNECTION_TIMEOUT_SECONDS = 5.0
_LISTEN_BACKLOG = 16
# Searches answered between the steps of one passage batch may hold it for this long in total;
# then it runs to its end. It is checked before each one is let in, so one search at most passes it.
# Without a small limit, nonstop searching slows new notes about eightfold (1 s searches: 35 a
# minute at 60 s, 112 at 5 s, 271 when a batch never paused). The limit is per batch and a queued
# batch waits for those before it, while its client gives up after embed_service.IO_TIMEOUT_S
# (200 s) and would load a second copy of the model.
_MAX_BATCH_HELD_SECONDS = 5.0

LOGGER = logging.getLogger(__name__)

# Incident 2026-08-24: helper pid 1216 held 100% of a core for ~7 hours (46m12s of
# CPU) inside a single query. `serve_forever()` handles one connection at a time and
# _CONNECTION_TIMEOUT_SECONDS bounds only the SOCKET -- nothing bounded request
# PROCESSING, so one pathological query blocked every later hybrid search forever.
# A request that outruns this deadline is a wedge, not a slow search: we log what it
# was running and recycle the process. BrainBar respawns the helper (verified: ~9s to
# a warm 0%-CPU replacement), so recycling costs a warmup and loses no durable state.
_DEFAULT_REQUEST_DEADLINE_SECONDS = 90.0
_REQUEST_DEADLINE_EXIT_CODE = 75  # EX_TEMPFAIL -- "retryable", not a config error


def _positive_env_seconds(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
        return value if math.isfinite(value) and value > 0 else default
    except ValueError:
        return default


def _request_deadline_default() -> float:
    raw = os.environ.get("BRAINLAYER_HYBRID_REQUEST_DEADLINE_S")
    if not raw:
        return _DEFAULT_REQUEST_DEADLINE_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_REQUEST_DEADLINE_SECONDS
    return value if value > 0 else _DEFAULT_REQUEST_DEADLINE_SECONDS


class _RequestDeadline:
    """Wall-clock limit on one request's own work; paused while other requests are answered in it.

    The timer fires on a separate thread because the request thread is exactly the one that is
    stuck; it cannot time itself out.
    """

    def __init__(self, seconds: float, on_expired: Callable[[float], None]):
        self._left = seconds
        self._spent = 0.0
        self._on_expired = on_expired
        self.resume()

    def _expired(self) -> None:
        self._on_expired(self._spent + time.monotonic() - self._started)

    def resume(self) -> None:
        self._started = time.monotonic()
        self._timer = threading.Timer(self._left, self._expired)
        self._timer.daemon = True
        self._timer.start()

    def pause(self) -> None:
        self._timer.cancel()
        ran = time.monotonic() - self._started
        self._spent += ran
        self._left = max(0.0, self._left - ran)


class _BatchClientGone(Exception):
    """The client of the passage batch being encoded closed its connection."""


class _RunningBatch:
    def __init__(self, conn: socket.socket, deadline: _RequestDeadline):
        self.conn = conn
        self.deadline = deadline
        self.held_seconds = 0.0


def _is_batch(request: Any) -> bool:
    return isinstance(request, dict) and request.get("method") == "embed_passages"


def _client_gone(conn: socket.socket) -> bool:
    """True once the peer closed; False while it lives, also when it has only finished sending.

    macOS reports a hang-up for both, but forgets the peer's name only when it closed. Linux keeps
    the name and reports a hang-up only when it closed.
    """
    if sys.platform != "darwin":
        poller = select.poll()
        poller.register(conn, 0)
        return any(event & select.POLLHUP for _, event in poller.poll(0))
    try:
        conn.getpeername()
    except OSError:
        return True
    return False


_LOG_SAFE_ARG_KEYS = frozenset(
    {"project", "source", "tag", "num_results", "max_results", "detail", "content_class", "importance_min"}
)


def _describe_request_for_log(request: Any) -> dict[str, Any]:
    """Bounded, non-sensitive descriptor of a request, for the deadline log.

    The helper inherits BrainBar's stderr, which launchd redirects to brainbar.err.log, so
    logging the raw request would write a second plaintext copy of potentially personal or
    secret-bearing memory to disk (PR #735 review, codex P2). Keep the shape and a stable
    fingerprint -- enough to diagnose and to correlate repeat wedges -- never the text.
    """
    if not isinstance(request, dict):
        return {"method": "<malformed>", "query_chars": 0, "query_sha256": ""}

    arguments = request.get("arguments")
    arguments = arguments if isinstance(arguments, dict) else {}
    query = arguments.get("query")
    query = query if isinstance(query, str) else ""

    described: dict[str, Any] = {
        "method": str(request.get("method") or "<none>"),
        "query_chars": len(query),
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest()[:16],
        "arg_keys": sorted(str(key) for key in arguments),
    }
    # Structural filters are safe and are often the thing that makes a query pathological.
    for key in sorted(_LOG_SAFE_ARG_KEYS & set(arguments)):
        described[key] = arguments[key]
    return described


def _recycle_on_wedge(info: dict[str, Any]) -> None:
    """Default abort hook: name the wedging request, then let BrainBar respawn us.

    os._exit is deliberate -- the wedged thread is stuck inside SQLite and will not
    unwind, so a graceful shutdown would just hang next to it.
    """
    LOGGER.critical(
        "hybrid helper request exceeded deadline (%.1fs elapsed, limit %.1fs); recycling. request=%s",
        info.get("elapsed_seconds", -1.0),
        info.get("deadline_seconds", -1.0),
        info.get("request_descriptor"),
    )
    sys.stderr.flush()
    os._exit(_REQUEST_DEADLINE_EXIT_CODE)


_DEFAULT_IDLE_UNLOAD_SECONDS = 300.0
_PROMOTE_RETRY_BACKOFF_S = 300.0

# Residency follows the machine (orc ruling, 11 Dec 2026). With no HID input for this long, the
# helper treats the Mac as unattended and keeps its embedder on the CPU tier. 600 s is twice the
# 300 s idle-unload window, so a person who pauses to read or think between searches keeps the
# MPS copy they already paid to load, while a Mac left alone (or headless, whose HIDIdleTime only
# grows) drops it within ten minutes. It also matches macOS's default display-sleep timer.
_DEFAULT_MPS_PRESENT_IDLE_SECONDS = 600.0
_MPS_POLICIES = ("auto", "always", "never")
_USER_IDLE_TTL_SECONDS = 5.0
_IOREG_TIMEOUT_SECONDS = 1.0
_HID_IDLE_RE = re.compile(r'"HIDIdleTime"\s*=\s*(\d+)')


def _float_or_none(raw: str) -> float | None:
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_hid_idle_seconds(ioreg_output: str) -> float | None:
    match = _HID_IDLE_RE.search(ioreg_output)
    return int(match.group(1)) / 1e9 if match else None


def _read_hid_idle_seconds() -> float | None:
    """Seconds since the last keyboard/mouse/trackpad input, from IOHIDSystem (ns), or None."""
    import subprocess

    try:
        result = subprocess.run(
            ["/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"],
            capture_output=True,
            text=True,
            timeout=_IOREG_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_hid_idle_seconds(result.stdout)


class UserIdleProbe:
    """Cached system user-idle time that never blocks a request.

    A reading is reused for ``ttl_s`` and aged by the clock in between. Once it is stale, the
    next call starts one background refresh and returns the aged last reading at once. The first
    reading is taken synchronously (``refresh``) at helper warm-up, outside any request.
    ``None`` means unreadable.
    """

    def __init__(
        self,
        reader: Callable[[], float | None] = _read_hid_idle_seconds,
        ttl_s: float = _USER_IDLE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        background: bool = True,
    ):
        self._reader = reader
        self._ttl_s = ttl_s
        self._clock = clock
        self._background = background
        self._lock = threading.Lock()
        self._value: float | None = None
        self._read_at: float | None = None
        self._refresh_thread: threading.Thread | None = None

    def refresh(self) -> None:
        try:
            value = self._reader()
        except Exception:
            value = None
        with self._lock:
            self._value = value
            self._read_at = self._clock()

    def join_refresh(self, timeout: float) -> None:
        thread = self._refresh_thread
        if thread is not None:
            thread.join(timeout)

    def __call__(self) -> float | None:
        with self._lock:
            read_at = self._read_at
            stale = read_at is None or self._clock() - read_at >= self._ttl_s
            refresh_now = stale and (not self._background or read_at is None)
            if stale and not refresh_now and (self._refresh_thread is None or not self._refresh_thread.is_alive()):
                self._refresh_thread = threading.Thread(target=self.refresh, name="brainlayer-user-idle", daemon=True)
                self._refresh_thread.start()
        if refresh_now:
            self.refresh()
        with self._lock:
            read_at, value = self._read_at, self._value
        if value is None or read_at is None:
            return None
        return value + max(0.0, self._clock() - read_at)


class MpsPresencePolicy:
    """Decides whether the helper may hold an MPS copy: only while someone is at the keyboard.

    ``auto`` (default) allows MPS while the system user-idle time is under ``present_idle_s``;
    an unreadable idle time counts as away and is logged once. ``always`` is the 10 Dec
    behaviour; ``never`` keeps the embedder on CPU.
    """

    def __init__(self, mode: str, present_idle_s: float, user_idle_s: Callable[[], float | None]):
        self.mode = mode if mode in _MPS_POLICIES else "auto"
        self.present_idle_s = present_idle_s
        self._user_idle_s = user_idle_s
        self._unreadable_logged = False

    @classmethod
    def from_env(cls, user_idle_s: Callable[[], float | None] | None = None) -> MpsPresencePolicy:
        raw = (os.environ.get("BRAINLAYER_HYBRID_MPS_POLICY") or "auto").strip().lower()
        if raw not in _MPS_POLICIES:
            LOGGER.warning("BRAINLAYER_HYBRID_MPS_POLICY=%r is not one of %s; using auto", raw, _MPS_POLICIES)
            raw = "auto"
        present_idle_s = _positive_env_seconds(
            "BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S", _DEFAULT_MPS_PRESENT_IDLE_SECONDS
        )
        raw_threshold = os.environ.get("BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S")
        if raw_threshold is not None and present_idle_s != _float_or_none(raw_threshold):
            LOGGER.warning(
                "BRAINLAYER_HYBRID_MPS_PRESENT_IDLE_S=%r is not a positive number of seconds; using %.0f",
                raw_threshold,
                present_idle_s,
            )
        return cls(raw, present_idle_s, user_idle_s if user_idle_s is not None else UserIdleProbe())

    def refresh(self) -> None:
        refresh = getattr(self._user_idle_s, "refresh", None)
        if self.mode == "auto" and callable(refresh):
            refresh()

    def mps_allowed(self) -> bool:
        if self.mode != "auto":
            return self.mode == "always"
        try:
            idle_s = self._user_idle_s()
        except Exception:
            idle_s = None
        if idle_s is None:
            search_profile.observation("presence", None)
            if not self._unreadable_logged:
                self._unreadable_logged = True
                LOGGER.warning(
                    "hybrid helper cannot read the system user idle time; treating the Mac as unattended "
                    "and keeping the embedder on CPU"
                )
            return False
        present = idle_s < self.present_idle_s
        search_profile.observation("presence", "present" if present else "away")
        return present


class TieredEmbedder:
    """The helper's single embedder: MPS weights while active, a CPU copy while idle.

    Measured 10 Dec 2026 (scripts/embed_unload_latency.py): resident MPS weights cost ~2.0 GB of
    driver memory (footprint ~2.45 GB on the M1, ~2.6 GB on the M4); re-creating them after an
    unload takes 337-447 ms. A CPU copy reads its weights through a mmap of the safetensors file,
    which stays clean, file-backed memory (footprint ~400 MB, the same as fully unloaded), and
    answers a first query in 111-167 ms. So the helper idles on the CPU copy, promotes to MPS in
    the accept-loop gap after a real query, and drops the MPS weights after `idle_unload_s`.

    ``presence`` (an ``MpsPresencePolicy``) gates the MPS tier on someone being at the keyboard.
    While it says no, queries and passage batches encode on the CPU tier, nothing promotes, and a
    loaded MPS copy is released at the next accept-loop gap, so CPU-made passage vectors are
    stored (measured against MPS-made ones on real chunks before this shipped). Without a policy,
    or while it says yes, passage batches run on the active (MPS) model. The health canary encodes on whichever tier is resident and neither promotes nor
    resets the idle clock. All state changes happen under one lock: search_handler encodes on an
    executor thread while the accept loop promotes and demotes. A passage batch gives the lock up
    while it pauses, so a search answered in the pause can encode its question.
    """

    def __init__(
        self,
        idle_unload_s: float,
        active: Any | None = None,
        idle: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        presence: MpsPresencePolicy | None = None,
    ):
        if active is None or idle is None:
            from brainlayer import embeddings

            if embeddings.default_device() == "mps":
                active = active or embeddings.EmbeddingModel(device="mps")
                idle = idle or embeddings.EmbeddingModel(device="cpu")
            else:  # no MPS: one CPU model, nothing to tier
                active = idle = active or idle or embeddings.EmbeddingModel(device="cpu")
        self.active = active
        self.idle = idle
        self.model_name = getattr(active, "model_name", None)
        self.idle_unload_s = idle_unload_s
        self._clock = clock
        self._lock = threading.RLock()
        self._promote_pending = False
        self._promote_retry_at = 0.0
        self._last_active_use = clock()
        self.serving_canary = False
        self.presence = presence
        self.reranker = rerank.Resident(clock, _PROMOTE_RETRY_BACKOFF_S)
        self._rerank_pending = False

    def _rerank_device(self):
        if (
            self.reranker.mps is not None
            and self.active is not self.idle
            and self.active.loaded
            and getattr(self.active, "resolved_device", "mps") == "mps"
            and self._mps_allowed()
        ):
            return "mps"
        return "cpu"

    def search_scorer(self):
        return self.score if self.reranker.available(self._rerank_device()) else None

    def score(self, question: str, texts: list[str]) -> list[float]:
        with self._lock:
            return self.reranker.score(self._rerank_device(), question, texts)

    def _mps_allowed(self) -> bool:
        return self.active is self.idle or self.presence is None or self.presence.mps_allowed()

    @property
    def tier(self) -> str:
        return "active" if self.active.loaded else "idle"

    def warm(self) -> None:
        if self.presence is not None:
            self.presence.refresh()
        self.idle.embed_query("brainbar hybrid helper warmup")
        with self._lock:
            self.reranker.warm("cpu")

    def embed_query(self, query: str) -> list[float]:
        with self._lock:
            canary = self.serving_canary
            allowed = self._mps_allowed()
            use_active = allowed and self.active.loaded
            model = self.active if use_active else self.idle
            vector = model.embed_query(query)
            if allowed and not canary:
                if use_active:
                    self._rerank_pending = self.reranker.mps is None
                    self._last_active_use = self._clock()
                elif self.active is not self.idle:
                    self._promote_pending = True
            device = getattr(model, "resolved_device", None)
            search_profile.observation("device", device if device in ("cpu", "mps") else None)
            return vector

    def embed_texts(
        self, texts: list[str], batch_size: int = 64, *, between_steps: Callable[[], None] | None = None
    ) -> list[list[float]]:
        def unlocked() -> None:
            self._lock.release()
            try:
                between_steps()
            finally:
                self._lock.acquire()

        pausing = {} if between_steps is None else {"between_steps": unlocked}
        with self._lock:
            self._promote_pending = False
            if not self._mps_allowed():
                return self.idle.embed_texts(texts, batch_size, **pausing)
            vectors = self.active.embed_texts(texts, batch_size, **pausing)
            self._last_active_use = self._clock()
            return vectors

    def embed_chunks(self, chunks, batch_size: int = 32, on_progress=None, **kwargs):
        with self._lock:
            self._promote_pending = False
            if not self._mps_allowed():
                return self.idle.embed_chunks(chunks, batch_size, on_progress, **kwargs)
            embedded = self.active.embed_chunks(chunks, batch_size, on_progress, **kwargs)
            self._last_active_use = self._clock()
            return embedded

    def promote_if_pending(self) -> bool:
        """Load the active tier between connections; on failure stay on the idle tier, loudly.

        This runs on the serial accept loop, outside any request deadline, so it must be bounded:
        a reload is local-cache-only (``embeddings._construct_sentence_transformer``) and never
        touches the network, and a failed promotion is retried only after a back-off, not on the
        next query.
        """
        with self._lock:
            if self._rerank_pending:
                self._rerank_pending = False
                if self.active.loaded and self._mps_allowed():
                    self._warm_active_reranker()
            if not self._promote_pending:
                return False
            self._promote_pending = False
            if self.active.loaded or self._clock() < self._promote_retry_at or not self._mps_allowed():
                return False
            started = time.monotonic()
            try:
                self.active._load_model()
            except Exception as exc:
                self._promote_retry_at = self._clock() + _PROMOTE_RETRY_BACKOFF_S
                LOGGER.warning(
                    "hybrid helper could not promote its embedder (%s: %s); serving on the idle tier, "
                    "next attempt in %.0f s",
                    type(exc).__name__,
                    exc,
                    _PROMOTE_RETRY_BACKOFF_S,
                )
                return False
            self._last_active_use = self._clock()
            self._warm_active_reranker()
            LOGGER.info(
                "hybrid helper promoted embedder to its active tier in %.0f ms", (time.monotonic() - started) * 1000
            )
            return True

    def _warm_active_reranker(self):
        if self.active is not self.idle and getattr(self.active, "resolved_device", "mps") == "mps":
            self.reranker.warm("mps")

    def release_if_away(self) -> bool:
        """Drop a loaded MPS copy once nobody is at the keyboard, using the cached presence reading.

        Called between completed requests as well as in the accept-timeout gap: an index pass keeps
        the accept loop busy, so waiting for a gap would hold the MPS copy for the whole pass. It
        takes the embedder lock, so it never runs while a request is encoding.
        """
        with self._lock:
            if self.active is self.idle or not self.active.loaded or self._mps_allowed():
                return False
            self.reranker.mps = None
            self.active.unload()
            LOGGER.info("hybrid helper released active embedder weights: nobody is at the keyboard")
            return True

    def demote_if_idle(self) -> bool:
        with self._lock:
            if self.active is self.idle or not self.active.loaded:
                return False
            if self.release_if_away():
                return True
            idle_for = self._clock() - self._last_active_use
            if idle_for < self.idle_unload_s:
                return False
            self.reranker.mps = None
            self.active.unload()
            LOGGER.info("hybrid helper released active embedder weights after %.0f s idle", idle_for)
            return True


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


class HybridSearchHelper:
    def __init__(
        self,
        socket_path: Path,
        db_path: Path,
        request_deadline_seconds: float | None = None,
        on_deadline_expired: Callable[[dict[str, Any]], None] = _recycle_on_wedge,
        embedder_factory: Callable[[float], Any] | None = None,
    ):
        self.socket_path = socket_path
        self.db_path = db_path
        self._question_record = QuestionRecord(db_path)
        self.idle_unload_seconds = _positive_env_seconds(
            "BRAINLAYER_HYBRID_IDLE_UNLOAD_S", _DEFAULT_IDLE_UNLOAD_SECONDS
        )
        self._embedder_factory = embedder_factory or self._default_embedder_factory
        self._embedder: Any | None = None
        self._published_pointer: Path | None = None
        self.request_deadline_seconds = (
            _request_deadline_default() if request_deadline_seconds is None else float(request_deadline_seconds)
        )
        self._on_deadline_expired = on_deadline_expired
        self._stopped = False
        self._server: socket.socket | None = None
        self._running_batch: _RunningBatch | None = None
        self._queued_batches: deque[tuple[socket.socket, dict[str, Any]]] = deque()
        self._warm_called = False
        self._ready = False
        self._weights_checked = False
        self.keep_warm_interval_seconds = _positive_env_seconds("BRAINLAYER_HYBRID_KEEP_WARM_S", 60.0)
        self.keep_warm_deadline_seconds = _positive_env_seconds("BRAINLAYER_HYBRID_KEEP_WARM_DEADLINE_S", 10.0)
        self.last_keep_warm_cost: dict[str, float] | None = None
        self._keep_warm_vector_id: str | None = None
        # Cache state is scoped to this daemon's socket, so it survives helper
        # respawns without coupling different daemons. No database writes.
        cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "brainlayer"
        key = hashlib.sha256(os.fsencode(self.socket_path)).hexdigest()[:16]
        self._keep_warm_state_path = cache / f"hybrid-keep-warm-{key}.json"
        self._keep_warm_overruns = 0
        self._keep_warm_retry_after = 0.0
        try:
            state = json.loads(self._keep_warm_state_path.read_text())
            count, retry_after = state["overruns"], state["retry_after"]
            if type(count) is int and 0 <= count <= 10 and math.isfinite(retry_after):
                self._keep_warm_overruns = count
                self._keep_warm_retry_after = min(float(retry_after), time.monotonic() + 900)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        self._next_keep_warm = self._keep_warm_at()
        self._next_learning = math.inf  # not before warm()

    @staticmethod
    def _default_embedder_factory(idle_s: float, **models: Any) -> TieredEmbedder:
        return TieredEmbedder(idle_s, presence=MpsPresencePolicy.from_env(), **models)

    def _keep_warm_at(self) -> float:
        return max(
            time.monotonic() + self.keep_warm_interval_seconds * random.uniform(0.9, 1.1),
            self._keep_warm_retry_after,
        )

    def _save_keep_warm_backoff(self) -> None:
        try:
            self._keep_warm_state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._keep_warm_state_path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "overruns": self._keep_warm_overruns,
                        "retry_after": self._keep_warm_retry_after,
                    }
                )
            )
            temporary.replace(self._keep_warm_state_path)
        except OSError as exc:
            LOGGER.warning("hybrid helper keep-warm backoff unavailable: %s", type(exc).__name__)

    def _keep_warm_tick(self) -> None:
        # Warms a sample of vector pages only. The model is deliberately NOT pinged: a 60 s
        # embed kept ~2 GB of MPS weights resident around the clock. The embedder now idles on
        # a CPU copy and is promoted on demand (TieredEmbedder).
        from brainlayer.mcp._shared import _get_search_vector_store

        store = _get_search_vector_store()
        self._touch_vector_sample(store)

    def _touch_vector_sample(self, store: Any) -> None:
        table = "chunk_vectors_binary" if store._binary_index_available else "chunk_vectors"
        cursor = store._read_cursor()
        if self._keep_warm_vector_id is None:
            row = cursor.execute(f"SELECT chunk_id FROM {table} LIMIT 1").fetchone()
            if row is None:
                return
            self._keep_warm_vector_id = row[0]
        # A cached primary-key lookup reaches vector storage without scanning all
        # vec0 ids each tick. It warms a sample, not the whole binary KNN index.
        row = cursor.execute(
            f"SELECT embedding FROM {table} WHERE chunk_id = ?", (self._keep_warm_vector_id,)
        ).fetchone()
        if row is None:
            self._keep_warm_vector_id = None

    def _keep_warm_if_due(self) -> None:
        # Called only by the serial accept loop on an idle timeout. A tick cannot
        # overlap a request or another tick, even when embedding releases the GIL.
        if not self._ready or time.monotonic() < self._next_keep_warm:
            return
        started, cpu_started = time.monotonic(), time.process_time()
        expired = threading.Event()

        def overrun() -> None:
            expired.set()
            self._keep_warm_overruns = min(self._keep_warm_overruns + 1, 10)
            if self._keep_warm_overruns >= 2:
                delay = min(300 * 2 ** (self._keep_warm_overruns - 2), 900)
                self._keep_warm_retry_after = time.monotonic() + delay
            self._save_keep_warm_backoff()
            self._on_deadline_expired(
                {
                    "elapsed_seconds": time.monotonic() - started,
                    "deadline_seconds": self.keep_warm_deadline_seconds,
                    "request_descriptor": {"method": "keep_warm"},
                }
            )

        timer = threading.Timer(
            self.keep_warm_deadline_seconds,
            overrun,
        )
        timer.daemon = True
        timer.start()
        try:
            self._keep_warm_tick()
            timer.cancel()
            timer.join()
            if not expired.is_set() and self._keep_warm_overruns:
                self._keep_warm_overruns = 0
                self._keep_warm_retry_after = 0.0
                self._save_keep_warm_backoff()
        except Exception as exc:
            LOGGER.warning("hybrid helper keep-warm failed: %s", type(exc).__name__)
        finally:
            timer.cancel()
            self.last_keep_warm_cost = {
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu_started,
            }
            self._next_keep_warm = self._keep_warm_at()

    def _dispatch_with_deadline(self, request: dict[str, Any], conn: socket.socket | None = None) -> dict[str, Any]:
        """Run one request under a hard wall-clock deadline."""

        def _expired(elapsed: float) -> None:
            self._on_deadline_expired(
                {
                    "elapsed_seconds": elapsed,
                    "deadline_seconds": self.request_deadline_seconds,
                    # Descriptor only -- the raw request must not reach stderr, which
                    # launchd redirects to brainbar.err.log (PR #735 review, codex P2).
                    "request_descriptor": _describe_request_for_log(request),
                }
            )

        deadline = _RequestDeadline(self.request_deadline_seconds, _expired)
        pausable = conn is not None and self._server is not None and _is_batch(request)
        if pausable:
            self._running_batch = _RunningBatch(conn, deadline)
        try:
            return self._handle_request(request)
        finally:
            deadline.pause()
            if pausable:
                self._running_batch = None

    def warm(self) -> None:
        self._warm_called = True
        os.environ["BRAINLAYER_DB"] = os.fspath(self.db_path)
        import brainlayer.mcp._shared as shared
        import brainlayer.mcp.search_handler  # noqa: F401  # or the first search would pay for it
        from brainlayer.embeddings import serve_embeddings_locally

        # This process IS the per-Mac embed service: never route its own encodes to itself.
        serve_embeddings_locally()
        store = shared._get_search_vector_store()
        search_profile.emit(
            "search.helper",
            "startup_warm_state",
            warm_called=self._warm_called,
            binary_index_available=bool(getattr(store, "_binary_index_available", False)),
            binary_knn_mmap_size=self._store_mmap_size(store),
        )
        self._embedder = self._embedder_factory(self.idle_unload_seconds)
        # search_handler reaches the model through _shared; hand it the tiered embedder.
        shared._embedding_model = self._embedder
        self._embedder.warm()
        self._ready = True
        self._next_keep_warm = self._keep_warm_at()
        self._next_learning = 0.0

    def _idle_tick(self) -> None:
        """Accept-loop gap work, never concurrent with a request on this thread."""
        if self._ready:
            from brainlayer.mcp import _shared

            readers = getattr(_shared._search_vector_store, "_fts_readers", None)
            if readers is not None:
                readers.sample_idle()
                readers.close(idle_seconds=self.idle_unload_seconds)
        if self._embedder is not None:
            try:
                self._embedder.promote_if_pending()
                self._embedder.demote_if_idle()
            except Exception as exc:
                LOGGER.warning("hybrid helper embedder tier change failed: %s", type(exc).__name__)
        self._keep_warm_if_due()
        self._learn_vector_pages()

    def _learn_vector_pages(self) -> None:
        """Note where a few more exact vectors lie, so later searches need not walk to them."""
        if self._next_learning == math.inf:
            return
        from brainlayer import vector_pages

        if time.monotonic() < self._next_learning and not vector_pages.learning_requested():
            return
        if self._server is not None and select.select([self._server], [], [], 0)[0]:
            return  # somebody came during the work before this
        from brainlayer.mcp._shared import _get_search_vector_store

        vector_pages.acknowledge_request()
        try:
            _, more = vector_pages.learn_idle(_get_search_vector_store()._read_cursor(), _LEARNING_SECONDS)
        except Exception as exc:
            more = False
            LOGGER.warning("hybrid helper could not note vector pages: %s", type(exc).__name__)
        if more:
            self._next_learning = 0.0
        else:  # all known, or what is left was written to a moment ago
            self._next_learning = time.monotonic() + self.keep_warm_interval_seconds

    def _between_requests(self) -> None:
        """After a completed connection, on the serial accept loop: release MPS if the user left."""
        release = getattr(self._embedder, "release_if_away", None)
        if release is None:
            return
        try:
            release()
        except Exception as exc:
            LOGGER.warning("hybrid helper embedder release failed: %s", type(exc).__name__)

    def _publish_embed_pointer(self) -> None:
        """Point <db dir>/embed.sock (or BRAINLAYER_EMBED_SOCKET) at this helper's socket."""
        from brainlayer.embed_service import service_pointer_path

        try:
            pointer = service_pointer_path(self.db_path)
            target = os.path.abspath(os.fspath(self.socket_path))
            if os.path.abspath(os.fspath(pointer)) == target:
                return
            temporary = pointer.with_name(f".{pointer.name}.{os.getpid()}.tmp")
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            os.symlink(target, temporary)
            os.replace(temporary, pointer)
            self._published_pointer = pointer
            LOGGER.info("hybrid helper embed service published at %s", pointer)
        except OSError as exc:
            LOGGER.warning("hybrid helper could not publish its embed service pointer: %s", type(exc).__name__)

    def _retract_embed_pointer(self) -> None:
        pointer, self._published_pointer = self._published_pointer, None
        if pointer is None:
            return
        try:
            if os.readlink(pointer) == os.path.abspath(os.fspath(self.socket_path)):
                pointer.unlink()
        except OSError:
            pass

    def serve_forever(self) -> None:
        if self.socket_path.exists():
            self.socket_path.unlink()

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.warm()
            server.bind(os.fspath(self.socket_path))
            os.chmod(self.socket_path, 0o600)
            server.listen(_LISTEN_BACKLOG)
            server.settimeout(_ACCEPT_TIMEOUT_SECONDS)
            self._server = server
            self._publish_embed_pointer()

            while not self._stopped:
                if self._queued_batches:
                    conn, batch = self._queued_batches.popleft()
                    with conn:
                        self._answer(conn, batch)
                    self._between_requests()
                    continue
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    self._idle_tick()
                    continue
                except OSError:
                    if self._stopped:
                        break
                    raise
                with conn:
                    conn.settimeout(_CONNECTION_TIMEOUT_SECONDS)
                    try:
                        self._handle_connection(conn)
                    except OSError:
                        pass
                self._between_requests()
        finally:
            self._server = None
            while self._queued_batches:
                self._queued_batches.popleft()[0].close()
            self._retract_embed_pointer()
            server.close()
            try:
                self.socket_path.unlink()
            except FileNotFoundError:
                pass

    def stop(self, *_: object) -> None:
        self._stopped = True

    def _between_steps(self) -> None:
        """Between two steps of the running passage batch: answer whoever is waiting, then go on.

        Runs on the serial accept loop's thread, inside the batch, so a search still never overlaps
        another request and the store's connections stay on one thread. They are let in one at a
        time, up to _LISTEN_BACKLOG a pause and _MAX_BATCH_HELD_SECONDS a batch, so the batch always
        advances; the others stay in the socket's own queue. Another batch keeps its turn after
        this one. After stop() nobody new is let in and the batch finishes as before.
        """
        batch, server = self._running_batch, self._server
        if batch is None or server is None:
            return
        if _client_gone(batch.conn):
            raise _BatchClientGone
        for _ in range(_LISTEN_BACKLOG):
            if self._stopped or batch.held_seconds >= _MAX_BATCH_HELD_SECONDS:
                return
            conn = self._accept_waiting(server)
            if conn is None:
                return
            batch.deadline.pause()
            started = time.monotonic()
            try:
                request = self._receive(conn, read_by=started + _CONNECTION_TIMEOUT_SECONDS)
                conn.settimeout(_CONNECTION_TIMEOUT_SECONDS)
                if _is_batch(request):
                    self._queued_batches.append((conn, request))
                    continue
                with conn:
                    self._answer(conn, request)
            finally:
                batch.held_seconds += time.monotonic() - started
                batch.deadline.resume()

    @staticmethod
    def _accept_waiting(server: socket.socket) -> socket.socket | None:
        server.settimeout(0)
        try:
            return server.accept()[0]
        except OSError:  # BlockingIOError: nobody is waiting
            return None
        finally:
            server.settimeout(_ACCEPT_TIMEOUT_SECONDS)

    def _handle_connection(self, conn: socket.socket) -> None:
        self._answer(conn, self._receive(conn))

    def _receive(self, conn: socket.socket, read_by: float | None = None) -> Any:
        """The decoded request, or the exception that reading it raised (``_answer`` reports it)."""
        try:
            line = self._read_line(conn) if read_by is None else self._read_line(conn, read_by)
            return json.loads(line.decode("utf-8"))
        except Exception as exc:
            return exc

    def _answer(self, conn: socket.socket, request: Any) -> None:
        arrived = time.time()
        try:
            if isinstance(request, Exception):
                raise request
            with lookups_of_one_answer() as lookups:
                response = self._dispatch_with_deadline(request, conn)
        except Exception as exc:
            # The class name only: BrainBar logs this field, and an exception message
            # can carry the query or file contents (PR #993 review, B3).
            response = {"ok": False, "error": type(exc).__name__}
            lookups = [failed_lookup(exc)]

        payload = json.dumps(_json_safe(response), separators=(",", ":")).encode("utf-8") + b"\n"
        try:
            conn.sendall(payload)
        except OSError:
            pass  # Nobody is left to answer; the question was still asked.
        self._question_record.offer(request, response, arrived, lookups)
        if not self._weights_checked and isinstance(request, dict) and request.get("method") != "status":
            from brainlayer.bge_folder import check_weights

            self._weights_checked = True  # after the first answer, so that the start does not pay for it
            threading.Thread(target=check_weights, name="brainlayer-check-weights", daemon=True).start()

    @staticmethod
    def _accepted_profile_query_id(raw: object) -> str | None:
        if isinstance(raw, str) and _PROFILE_QUERY_ID_RE.fullmatch(raw):
            return raw
        return None

    @staticmethod
    def _read_line(conn: socket.socket, read_by: float | None = None) -> bytes:
        """One request line. ``read_by`` limits the whole read; the socket's timeout only each part."""
        chunks: list[bytes] = []
        total = 0
        while True:
            if read_by is not None:
                left = read_by - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                conn.settimeout(left)
            chunk = conn.recv(65536)
            if not chunk:
                break
            if b"\n" in chunk:
                before, _, _ = chunk.partition(b"\n")
                total += len(before)
                if total > 1_000_000:
                    raise ValueError("request exceeds 1MB")
                chunks.append(before)
                break
            total += len(chunk)
            if total > 1_000_000:
                raise ValueError("request exceeds 1MB")
            chunks.append(chunk)
        if not chunks:
            raise ValueError("empty request")
        return b"".join(chunks)

    def _handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("method") == "status":
            resident = getattr(self._embedder, "reranker", None)
            return {
                "ok": True,
                "ready": self._ready,
                "rerank": resident.status() if resident else rerank.availability(),
            }
        if request.get("method") in ("embed_passages", "embed_query"):
            return self._handle_embed(request)
        if request.get("method") != "brain_search":
            raise ValueError(f"unsupported method: {request.get('method')}")
        arguments = request.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")

        start = search_profile.now()
        with search_profile.collect() as stages:
            text, structured, is_error = asyncio.run(self._search(arguments))
        stages["t"] = search_profile.dur_ms(start)
        # This request-local collector is always active, even without wire timing.
        # File and current-context routes merge text and discard inner metadata.
        metadata: dict[str, Any] = {"ms": stages}
        if stages.pop("primaryFtsIncomplete", None) and not is_error:
            metadata["fts_incomplete"] = True
            # Some clients show only structuredContent when present. Keep text-only routes text-only.
            if structured is not None:
                structured = {**structured, "fts_incomplete": True}
        if structured is not None:
            metadata["structuredContent"] = structured
        response: dict[str, Any] = {"ok": True, "text": text, "metadata": metadata}
        tag, *dates = (arguments.get(name) for name in ("tag", "date_from", "date_to"))
        source = arguments.get("source") or "all"
        importance = arguments.get("importance_min")
        if is_error:
            response["isError"] = True
        elif tag or dates != [None, None] or source != "all" or importance is not None:
            # Keep the three original positions for clients asking only for tag and dates.
            metadata["limits"] = [tag or None, *date_range.resolve(*dates)]
            if source != "all" or importance is not None:
                metadata["limits"].extend([None if source == "all" else source, importance])
        return response

    def _handle_embed(self, request: dict[str, Any]) -> dict[str, Any]:
        from brainlayer.embed_service import MAX_SERVICE_TEXTS, encode_vectors

        if self._embedder is None:
            raise RuntimeError("embedder not warmed")
        if request["method"] == "embed_query":
            query = request.get("query")
            if not isinstance(query, str):
                raise ValueError("query must be a string")
            return {"ok": True, **encode_vectors([self._embedder.embed_query(query)])}
        texts = request.get("texts")
        if not isinstance(texts, list) or not texts or len(texts) > MAX_SERVICE_TEXTS:
            raise ValueError("texts must be a non-empty list within the service bound")
        if not all(isinstance(text, str) for text in texts):
            raise ValueError("texts must be strings")
        batch_size = request.get("batch_size", 16)
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_SERVICE_TEXTS:
            raise ValueError("batch_size out of range")
        pausing = {} if self._running_batch is None else {"between_steps": self._between_steps}
        return {"ok": True, **encode_vectors(self._embedder.embed_texts(texts, batch_size, **pausing))}

    @staticmethod
    def _is_health_canary(arguments: dict[str, Any]) -> bool:
        from brainlayer.embed_service import HEALTH_CANARY_QUERY

        return (
            arguments.get("query") == HEALTH_CANARY_QUERY
            and arguments.get("num_results") == 1
            and not arguments.get("project")
            and not arguments.get("tag")
        )

    async def _search(self, arguments: dict[str, Any]) -> tuple[str, dict[str, Any] | None, bool]:
        canary = self._embedder is not None and self._is_health_canary(arguments)
        if canary:
            self._embedder.serving_canary = True
        try:
            return await self._search_inner(arguments)
        finally:
            if canary:
                self._embedder.serving_canary = False

    async def _search_inner(self, arguments: dict[str, Any]) -> tuple[str, dict[str, Any] | None, bool]:
        from brainlayer.mcp._shared import plain_results
        from brainlayer.mcp.search_handler import _brain_search, helper_scorer

        query_id = self._accepted_profile_query_id(arguments.get("_profile_query_id"))
        if search_profile.enabled() and query_id is None:
            query_id = search_profile.new_query_id()
        source = arguments.get("source")
        if source is None or source == "":
            source = "all"

        search_kwargs = {
            "query": str(arguments.get("query") or ""),
            "project": arguments.get("project"),
            "source": source,
            "tag": arguments.get("tag"),
            "importance_min": arguments.get("importance_min"),
            "agent_id": arguments.get("agent_id"),
            "num_results": int(arguments.get("num_results") or 5),
            "max_results": int(arguments.get("max_results") or 10),
            "detail": str(arguments.get("detail") or "compact"),
            "allow_helper_route": False,
            "brainbar_helper_fast_profile": True,
        }
        for end in ("date_from", "date_to"):
            if arguments.get(end) is not None:  # An empty text is a wrong date, not a missing one.
                search_kwargs[end] = arguments[end]
        if arguments.get("consumer"):
            search_kwargs["consumer"] = arguments.get("consumer")
        if arguments.get("include_operational"):
            search_kwargs["include_operational"] = True
        if arguments.get("content_class"):
            search_kwargs["content_class_filter"] = arguments.get("content_class")
        if search_profile.enabled() or query_id is not None:
            search_kwargs["profile_query_id"] = query_id
            search_kwargs["profile_scope"] = "search.helper"

        scorer = self._embedder.search_scorer() if isinstance(self._embedder, TieredEmbedder) else None
        token = helper_scorer.set(scorer)
        try:
            with plain_results():
                result = await _brain_search(**search_kwargs)
        finally:
            helper_scorer.reset(token)

        if isinstance(result, tuple):
            content, structured = result
            return self._content_text(content), structured if isinstance(structured, dict) else None, False
        if hasattr(result, "content"):
            return self._content_text(result.content), None, bool(getattr(result, "is_error", False))
        return self._content_text(result), None, False

    @staticmethod
    def _content_text(content: Any) -> str:
        if isinstance(content, list):
            parts = []
            for item in content:
                text = getattr(item, "text", None)
                if text is None and isinstance(item, dict):
                    text = item.get("text")
                if text is not None:
                    parts.append(str(text))
            return "\n".join(parts)
        text = getattr(content, "text", None)
        if text is not None:
            return str(text)
        if isinstance(content, dict):
            text = content.get("text")
            if text is not None:
                return str(text)
        return str(content)

    @staticmethod
    def _store_mmap_size(store: Any) -> int | None:
        try:
            cursor = store._read_cursor()
            row = cursor.execute("PRAGMA mmap_size").fetchone()
        except Exception:
            return None
        if not row:
            return None
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return None


_EMBEDDER_LOGGERS = ("brainlayer.embeddings", "brainlayer.embed_service")


def _configure_embedder_logging() -> None:
    """Send tier changes, loads and releases to stderr, which BrainBar inherits.

    Without a handler Python drops INFO, so a promotion or an idle release would be silent. Only
    these loggers are raised: none of their INFO lines carries query or memory text, while the
    search path's loggers stay at their defaults.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in (LOGGER.name, *_EMBEDDER_LOGGERS):
        target = logging.getLogger(name)
        if any(getattr(existing, "_brainlayer_helper", False) for existing in target.handlers):
            continue
        handler._brainlayer_helper = True  # type: ignore[attr-defined]
        target.addHandler(handler)
        target.setLevel(logging.INFO)
        target.propagate = False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BrainBar persistent hybrid search helper")
    parser.add_argument("--socket-path", required=True)
    parser.add_argument("--db-path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        from brainlayer.parent_death import install_parent_death_watcher
    except ImportError as exc:
        print(
            "ERROR: brainlayer package not found.\n"
            "\n"
            "The hybrid search helper requires the brainlayer package to be installed.\n"
            "Install with:\n"
            "  pip install -e .  (development)\n"
            "  pip install brainlayer  (production)\n"
            "\n"
            "For source-tree fallback:\n"
            "  export BRAINLAYER_SOURCE_FALLBACK=1\n"
            "\n"
            f"Import error: {exc}",
            file=sys.stderr,
        )
        return 1

    install_parent_death_watcher()
    _configure_embedder_logging()

    args = parse_args(argv)
    if args.db_path:
        os.environ["BRAINLAYER_DB"] = args.db_path

    from brainlayer.paths import get_db_path

    helper = HybridSearchHelper(socket_path=Path(args.socket_path), db_path=get_db_path())
    signal.signal(signal.SIGINT, helper.stop)
    helper.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
