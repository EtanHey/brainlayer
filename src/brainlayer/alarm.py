"""Loud persistent alarms for never-silent degradation paths."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, NoReturn

logger = logging.getLogger(__name__)

ALARM_DATASET = "brainlayer-alarms"
_TELEMETRY_JOIN_TIMEOUT_S = 0.05


def _alarm_text(text: str) -> str:
    try:
        from .pipeline.secret_scrub import scrub_for_storage

        return scrub_for_storage(text, numbers=False)[0]
    except Exception:
        return "[withheld: alarm text scrub failed]"


class BrainLayerAlarm(BaseException):
    """Alarm that bypasses broad ``except Exception`` handlers."""

    def __init__(
        self,
        code: str,
        message: str,
        context: dict[str, Any] | None = None,
        *,
        severity: str = "fatal",
        exit_code: int = 1,
    ) -> None:
        message = _alarm_text(message)
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.context = dict(context or {})
        for key, value in self.context.items():
            if isinstance(value, str):
                clean = _alarm_text(value)
                self.context[key] = clean[:500] if key.endswith("error") else clean
        self.severity = severity
        self.exit_code = exit_code
        # The error an alarm is raised from holds the raw text; a traceback would print it.
        self.__suppress_context__ = True

    @property
    def details(self) -> dict[str, Any]:
        return self.context

    def to_event(self) -> dict[str, Any]:
        return {
            "_type": "alarm",
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "context": self.context,
            "exit_code": self.exit_code,
        }

    def human_message(self) -> str:
        context = ""
        if self.context:
            context = f" context={json.dumps(self.context, sort_keys=True, default=str)}"
        return f"BRAINLAYER_ALARM {self.code}: {self.message}{context}"


def build_alarm(
    code: str,
    message: str,
    context: dict[str, Any] | None = None,
    *,
    severity: str = "fatal",
    exit_code: int = 1,
) -> BrainLayerAlarm:
    return BrainLayerAlarm(code, message, context, severity=severity, exit_code=exit_code)


# Only the human output is coalesced. Retain digests, never paths or error text.
_LOCAL_LIMIT = 4096
_local_lock = threading.Lock()
_local_retries: OrderedDict[tuple[str, bytes], tuple[bytes, float, int]] = OrderedDict()


def _retry_key(event: BrainLayerAlarm) -> tuple[str, bytes]:
    return event.code, hashlib.sha256(str(event.context["path"]).encode(errors="surrogatepass")).digest()


def note_pending_retry(event: BrainLayerAlarm, fingerprint: str) -> None:
    """The durable linkage receipt already suppressed this observation, including telemetry."""
    if event.code != "t3_runtime_linkage_pending":
        return
    key = _retry_key(event)
    with _local_lock:
        # A previous process can have written the durable receipt.
        previous = _local_retries.pop(key, None)
        count = previous[2] if previous and previous[0] == fingerprint.encode() else 0
        if len(_local_retries) >= _LOCAL_LIMIT:
            _local_retries.popitem(last=False)
        _local_retries[key] = fingerprint.encode(), 0, count + 1


def _local_message(event: BrainLayerAlarm) -> str | None:
    message = event.human_message()
    if event.code not in {"t3_session_identity_invalid", "t3_runtime_linkage_pending"} or "path" not in event.context:
        return message
    key = _retry_key(event)
    pending = event.code == "t3_runtime_linkage_pending"
    fingerprint = (
        str(event.context.get("source_fingerprint")).encode()
        if pending
        else hashlib.sha256(message.encode(errors="surrogatepass")).digest()
    )
    now = time.monotonic()
    with _local_lock:
        previous = _local_retries.pop(key, None)
        skipped = 0
        if previous and previous[0] == fingerprint:
            _, last, skipped = previous
            # Linkage already decides when to emit, including resolution/reappearance
            # and failure to persist a receipt. Never hide those transitions.
            if pending and event.context.get("emission_reason") == "changed":
                skipped = 0
            if not pending and 0 <= now - last < 3600:
                _local_retries[key] = fingerprint, last, skipped + 1
                return None
        if len(_local_retries) >= _LOCAL_LIMIT:
            _local_retries.popitem(last=False)
        _local_retries[key] = fingerprint, now, 0
    return f"{message} (again {skipped} times)" if skipped else message


def _logs_to_stderr() -> bool:
    if logger.filters or not logger.isEnabledFor(logging.CRITICAL):
        return False
    current = logger
    while current:
        for handler in current.handlers:
            if (
                isinstance(handler, logging.StreamHandler)
                and handler.stream is sys.stderr
                and handler.level <= logging.CRITICAL
                and not handler.filters
            ):
                return True
        current = current.parent if current.propagate else None
    return False


def emit_alarm(alarm: BrainLayerAlarm) -> bool:
    """Emit local loud alarm output and best-effort non-blocking telemetry.

    stderr/logging are the guaranteed fatal alarm paths. Axiom telemetry stays
    off the caller thread so a stalled network path cannot delay the alarm raise.
    """
    human_message = _local_message(alarm)
    if human_message is not None:
        logger.critical(human_message)
        if not _logs_to_stderr():
            try:
                print(human_message, file=sys.stderr, flush=True)
            except Exception as exc:
                logger.debug("Alarm stderr emit failed: %s", exc)

    result: dict[str, bool] = {"ok": False}
    event = alarm.to_event()

    def emit_telemetry() -> None:
        try:
            from .telemetry import emit

            result["ok"] = emit(ALARM_DATASET, event)
        except Exception as exc:
            logger.debug("Alarm telemetry emit failed: %s", exc)

    try:
        thread = threading.Thread(target=emit_telemetry, name=f"brainlayer-alarm-{alarm.code}", daemon=True)
        thread.start()
        thread.join(_TELEMETRY_JOIN_TIMEOUT_S)
        if thread.is_alive():
            logger.debug("Alarm telemetry emit still running in background: %s", alarm.code)
            return True
        return result["ok"]
    except Exception as exc:
        logger.debug("Alarm telemetry dispatch failed: %s", exc)
        return False


def raise_alarm(
    code: str,
    message: str,
    context: dict[str, Any] | None = None,
    *,
    severity: str = "fatal",
    exit_code: int = 1,
) -> NoReturn:
    alarm = build_alarm(code, message, context, severity=severity, exit_code=exit_code)
    emit_alarm(alarm)
    raise alarm
