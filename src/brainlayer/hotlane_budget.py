"""Daemon-owned rolling CPU evidence; no database scans or sampling subprocess."""

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

BACKLOG_MAX_WAIT_S = 300


def _performance_cores() -> int:
    if sys.platform == "darwin":
        return max(
            1,
            int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True, timeout=5)),
        )
    return os.cpu_count() or 1


def backlog_max_load() -> float:
    value = float(os.environ.get("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD", "") or 2 * _performance_cores())
    if not math.isfinite(value) or value < 0:
        raise ValueError("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD must be finite and nonnegative")
    return value


def index_max_load() -> float:
    """A broken override or unavailable sysctl must not abort scheduled indexing."""
    name = "BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD"
    if name in os.environ:
        try:
            if os.environ[name].strip():
                return backlog_max_load()
        except ValueError:
            pass
    try:
        limit = 2 * _performance_cores()
        if name not in os.environ:
            return limit
    except (ValueError, OSError, subprocess.SubprocessError):
        limit = 2 * (os.cpu_count() or 1)
    print(f"{name}: invalid setting or core count unavailable, using default {limit}")
    return limit


def backlog_yield_reason(db_path: Path, max_load: float) -> str:
    if (db_path.parent / "hotlane.pause").exists():
        return "pause marker"
    try:
        load = os.getloadavg()[0]
    except OSError:
        return "load unavailable"
    return "high load" if load > max_load else ""


class HotlaneCpuSampler:
    def __init__(self, db_path, *, clock=time.monotonic, cpu_clock=time.process_time):
        self.path = db_path.parent / "hotlane-cpu.json"
        self.db = str(db_path.resolve())
        self.clock, self.cpu_clock = clock, cpu_clock
        self.samples = deque()
        self.backlog_cycles = deque()
        self.last_publish = float("-inf")
        self.next_forced_batch_at = None
        self.state = None
        self.last_batch_at = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = None
        self.observe("starting")

    def start(self):
        self.worker = threading.Thread(target=self._sample, name="hotlane-cpu", daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join()

    def _sample(self):
        while not self.stop.wait(10):
            self.observe()

    def set_backlog_floor(self, seconds):
        with self.lock:
            self.next_forced_batch_at = (
                (datetime.now(timezone.utc) + timedelta(seconds=max(0, seconds))).isoformat()
                if seconds is not None
                else None
            )

    def begin_cycle(self):
        return self.clock(), self.cpu_clock()

    def observe(self, state=None, backlog_encoded=0, *, cycle_start=None):
        cycle_end = self.begin_cycle() if backlog_encoded else None
        with self.lock:
            self._observe(state or self.state or "starting", backlog_encoded, cycle_start, cycle_end)

    def _observe(self, state, backlog_encoded, cycle_start, cycle_end):
        now, cpu = self.begin_cycle()
        if backlog_encoded:
            self.last_batch_at = datetime.now(timezone.utc).isoformat()
            # Explicit bounds exclude sleeps and concurrent sampler ticks. The
            # previous observation also permits standalone replay of cycle samples.
            started, cpu_started = cycle_start or self.samples[-1]
            # Capture the endpoint before waiting for the publishing mutex.
            finished, cpu_finished = cycle_end if cycle_start is not None else (now, cpu)
            self.backlog_cycles.append((started, finished - started, cpu_finished - cpu_started, backlog_encoded))
        self.samples.append((now, cpu))
        while len(self.samples) > 2 and self.samples[1][0] <= now - 600:
            self.samples.popleft()
        # Keep only complete cycles inside the window: never guess the CPU split
        # of a cycle straddling its boundary, and never include yielded intervals.
        while self.backlog_cycles and self.backlog_cycles[0][0] < now - 600:
            self.backlog_cycles.popleft()
        if now - self.last_publish < 10 and state == self.state:
            return
        self.last_publish, self.state = now, state
        first, last = self.samples[0], self.samples[-1]
        elapsed = last[0] - first[0]
        payload = dict(
            source="daemon",
            status="measured",
            platform=sys.platform,
            pid=os.getpid(),
            db=self.db,
            measured_at=datetime.now(timezone.utc).isoformat(),
            window_seconds=elapsed,
            cpu_percent=100 * (last[1] - first[1]) / elapsed if elapsed else 0,
            backlog_encoded=sum(cycle[3] for cycle in self.backlog_cycles),
            backlog_wall_seconds=sum(cycle[1] for cycle in self.backlog_cycles),
            backlog_cpu_seconds=sum(cycle[2] for cycle in self.backlog_cycles),
            backlog_state=state,
            backlog_next_forced_batch_at=self.next_forced_batch_at,
            backlog_last_batch_at=self.last_batch_at,
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, sort_keys=True) + "\n")
            temporary.replace(self.path)
        except OSError:
            # Evidence loss must be visible; it must not stop the memory writer.
            import logging

            logging.getLogger(__name__).exception("cannot publish hotlane CPU evidence to %s", self.path)
