"""Loud persistent alarms for never-silent degradation paths."""

from __future__ import annotations

import json
import logging
import sys
import threading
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


def emit_alarm(alarm: BrainLayerAlarm) -> bool:
    """Emit local loud alarm output and best-effort non-blocking telemetry.

    stderr/logging are the guaranteed fatal alarm paths. Axiom telemetry stays
    off the caller thread so a stalled network path cannot delay the alarm raise.
    """
    human_message = alarm.human_message()
    logger.critical(human_message)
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
