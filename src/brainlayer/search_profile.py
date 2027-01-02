"""Opt-in search latency profile logging."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)
_RESERVED_FIELDS = {"ts", "scope", "step", "query_id", "dur_ms"}


_stages: ContextVar[dict[str, float | str | None] | None] = ContextVar("search_stages", default=None)
_KEYS = {
    "scope": "s",
    "expand": "q",
    "embed": "e",
    "binary_knn": "k",
    "float_search": "k",
    "float_rerank": "v",
    "fts_merge": "f",
    "rank": "r",
    "rerank": "x",
    "session": "n",
    "kg": "g",
    "format": "p",
}


@contextmanager
def collect():
    """Collect leaf stages only. The request owns the dict, including across asyncio.run."""
    stages = {}
    token = _stages.set(stages)
    try:
        yield stages
    finally:
        _stages.reset(token)


def observation(name: str, value: int | str | None) -> None:
    """Request-local helper diagnostics, never included in duration sums."""
    stages = _stages.get()
    if stages is not None:
        # An empty KG pass can fall through to general search in the same request.
        if name == "retry" and stages.get(name) == 1:
            return
        # A single label must describe every encode. None stays unknown even
        # if the final pass succeeds, and is omitted by the router.
        if name in ("device", "presence") and name in stages and stages[name] != value:
            value = None
        stages[name] = value


def cache_hit() -> None:
    stages = _stages.get()
    if stages is not None:
        stages["c"] = 1


@contextmanager
def measure(step: str):
    start = now()
    try:
        yield
    finally:
        _record(step, dur_ms(start))


def _record(step: str, elapsed: float | None) -> None:
    stages = _stages.get()
    key = _KEYS.get(step)
    if stages is not None and key and elapsed is not None:
        stages[key] = float(stages.get(key) or 0.0) + elapsed


def enabled() -> bool:
    return os.environ.get("BRAINLAYER_SEARCH_PROFILE") == "1"


def new_query_id() -> str:
    return f"q-{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.perf_counter()


def dur_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 3)


def emit(scope: str, step: str, query_id: str | None = None, dur_ms: float | None = None, **fields: Any) -> None:
    _record(step, dur_ms)
    if not enabled():
        return

    event: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "scope": scope,
        "step": step,
    }
    if query_id:
        event["query_id"] = query_id
    if dur_ms is not None:
        event["dur_ms"] = dur_ms
    for key, value in fields.items():
        if key not in _RESERVED_FIELDS:
            event[key] = value
    try:
        payload = json.dumps(event, sort_keys=True, separators=(",", ":"))
    except TypeError:
        safe_event = {key: value if _is_json_safe(value) else repr(value) for key, value in event.items()}
        payload = json.dumps(safe_event, sort_keys=True, separators=(",", ":"))
    logger.info(payload)


def _is_json_safe(value: Any) -> bool:
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True
