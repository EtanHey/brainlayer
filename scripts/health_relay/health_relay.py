#!/usr/bin/env python3
"""Independent BrainLayer health relay: per-host evidence -> primary inbox, escalation inbox, webhook.

Runs from its own LaunchAgent on the inbox's Mac, outside the BrainLayer supervisor, so it still
observes when that supervisor is dead. Remote hosts are read over an existing SSH alias with a
fixed reader program on stdin. Stdlib only: it never imports BrainLayer, opens a database, heals,
or runs a producer. The one secret it reads is the optional wake URL, which it never prints. It reads job-alerts, the badge, watcher health, the
supervisor job manifest and the pause sentinel, and nothing else.

Delivery is at-least-once with whole-line dedup. Pending openings are persisted before any append;
repeats and ends are worked out anew by each run, under the same ID, until they are delivered.
Every attempt appends one self-contained record in a single write, so no record depends on the
bytes before it: other inbox writers do not take `relay.lock`, and may append at any moment. An
event is acknowledged only when, after an inbox fsync in the same run, the inbox holds its exact
BLOCKED line and its marker as whole lines. Torn fragments are left in place and never counted.

The wake webhook cannot be read back, so it is at-least-once without dedup: a POST is retried on
the next tick until a 2xx answer has been saved. One that timed out may have arrived.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
import re
import selectors
import shlex
import ssl
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SAFE_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,31}$")
SAFE_ALIAS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SAFE_REMOTE_PATH = re.compile(r"^/[A-Za-z0-9._/-]{1,255}$")  # joined into the remote shell's command line
SSH_OPTIONS = (
    "BatchMode=yes",
    "StrictHostKeyChecking=yes",
    "UpdateHostKeys=no",
    "ConnectTimeout=10",
    "ServerAliveInterval=5",
    "ServerAliveCountMax=2",
)
SOURCES = {
    "job-alerts": "job-alerts.json",
    "badge": "badge-state.json",
    "watcher": "watcher-health.json",
    "jobs": "supervisor/jobs.json",
    "pause": "pause.sentinel",
}
READ_STATES = ("ok", "absent", "unreadable", "oversize", "corrupt")
HEALTH_LABEL, WATCH_LABEL = "com.brainlayer.health-check", "com.brainlayer.watch"
MAX_SOURCE_BYTES, MAX_OUTPUT_BYTES, MAX_DELIVER_PER_RUN, MAX_CLOSED = 262144, 2097152, 32, 128
CLOCK_SKEW_SECONDS = 300
# How long the relay may go without a reading before old readings stop counting. The LaunchAgent
# runs every 120 s; this stays at 900 s so a loaded Mac that delays a few runs can still confirm.
WAKE_GAP_SECONDS = 900
PRIMARY_INBOX_ERRORS = frozenset(("inbox-unavailable", "inbox-unreadable", "inbox-append-failed", "inbox-ack-missing"))
# What is forwarded beyond the primary inbox unless a destination lists its own `issues`.
# The owner's order of 2026-12-24 replaced the narrow list of 2026-10-30. `job-alert:backup-snapshot`
# stays out: it fires on every ordinary wait.
ESCALATION_ISSUES = (
    "host-unreachable",
    "health-stale",
    "watcher-stale",
    "badge:outcome-.*",
    "badge:brain-search-canary-failed",
    "source-[a-z]+:badge",
    "job-alert:mcp-transport",
    "job-alert:brainbar-activation",
    "job-alert:backup-daily",
    "job-alert:backup-snapshot-deferral-alarm",
    "job-alert:jsonl-backup",
)
FORWARD_AFTER_SECONDS = 300
WAKE_TIMEOUT_SECONDS = 20
SYSTEM_CA_FILE = "/etc/ssl/cert.pem"
# Destination -> the state key holding what it is still owed.
OUTBOXES = {"primary": "outbox", "escalation": "escalation_outbox", "wake": "wake_outbox"}
KINDS = ("blocked", "still", "cleared")
# One plain sentence per issue class, after "<label>: ". First full match wins.
SENTENCES = (
    ("host-unreachable", "this Mac does not answer, so its health is unknown"),
    ("health-stale", "the health check has stopped reporting, so new faults would not be seen"),
    ("watcher-stale", "the program that saves conversations has stopped reporting"),
    ("badge:outcome-ingest", "new conversations are not catching up"),
    ("badge:outcome-embedding", "new memories cannot be found by meaning yet, and the backlog is not moving"),
    ("badge:outcome-stores", "memories that agents store are not being saved in time"),
    ("badge:outcome-search|badge:brain-search-canary-failed", "memory search is failing"),
    ("badge:outcome-backup-local", "there is no good recent copy of the memory database on this Mac"),
    ("badge:outcome-backup-offsite", "there is no good recent copy of the memory database off this Mac"),
    ("badge:outcome-transcripts|job-alert:jsonl-backup", "conversation files are not being backed up"),
    ("badge:outcome-[a-z]+-auth", "the backup kept off this Mac needs a new sign-in"),
    ("badge:outcome-integrity", "the memory database may be damaged"),
    ("badge:outcome-disk", "there is not enough free disk space for the next backup"),
    ("badge:outcome-monitor", "the health check itself is not working properly"),
    ("job-alert:mcp-transport", "agents cannot reach their memory"),
    ("job-alert:brainbar-activation", "BrainBar did not start after an update"),
    ("job-alert:backup-daily", "the daily database backup failed"),
    ("job-alert:backup-snapshot", "a database backup had to wait"),
    ("job-alert:backup-snapshot-deferral-alarm", "the database backup has been put off for too long"),
    ("job-alert:backup-overdue-deferral-alarm", "no recent good backup of the memory database can be confirmed"),
    ("source-[a-z]+:badge", "the health check's result cannot be read, so faults would not be seen"),
    ("source-.*", "one of the health files cannot be read"),
    ("badge:.*", "BrainBar reports a critical fault"),
    ("job-alert:.*", "a background job reports a fault"),
)
DEFAULTS = {
    "first_run_grace_seconds": 900,
    "badge_max_age_seconds": 1200,
    "watcher_max_age_seconds": 600,
    "unreachable_after": 3,
    "ssh_timeout_seconds": 45,
    "repeat_seconds": 7200,  # 0 turns repeats off
    "flap_seconds": 1800,
}


class RelayError(Exception):
    """Carries a fixed classification only; never a raw reason, path or exception text."""


def _read_sources(paths, max_bytes):
    import os
    import stat
    import sys
    import time

    woke = None
    if sys.platform == "darwin":
        try:
            import ctypes

            class Timeval(ctypes.Structure):
                _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_int)]

            value = Timeval()
            size = ctypes.c_size_t(ctypes.sizeof(value))
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.sysctlbyname(b"kern.waketime", ctypes.byref(value), ctypes.byref(size), None, 0) == 0:
                stamp = value.tv_sec + value.tv_usec / 1_000_000
                if size.value == ctypes.sizeof(value) and stamp > 0:
                    woke = float(stamp)
        except Exception:
            woke = None

    out = {}
    for name, path in paths.items():
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            out[name] = {"s": "absent"}
            continue
        except OSError:
            out[name] = {"s": "unreadable"}
            continue
        try:
            with os.fdopen(fd, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    out[name] = {"s": "unreadable"}
                    continue
                data = handle.read(max_bytes + 1)
            out[name] = {"s": "oversize"} if len(data) > max_bytes else {"s": "ok", "text": data.decode("utf-8")}
        except UnicodeDecodeError:
            out[name] = {"s": "corrupt"}
        except OSError:
            out[name] = {"s": "unreadable"}
    return {"now": time.time(), "woke": woke, "sources": out}


def _abs(value) -> str:
    if not isinstance(value, str) or not os.path.isabs(value) or re.search(r"[\x00-\x1f\x7f]", value):
        raise RelayError("config-invalid")
    return value


def _match(pattern, value) -> str:
    if not isinstance(value, str) or re.search(r"[\x00-\x1f\x7f-\x9f]", value) or not pattern.fullmatch(value):
        raise RelayError("config-invalid")
    return value


def _forwarding(item, target: str) -> dict:
    """Validate one optional destination: where it goes, after how long, and for which issues."""
    if not isinstance(item, dict) or target not in item:
        raise RelayError("config-invalid")
    after = item.get("after_seconds", FORWARD_AFTER_SECONDS)
    patterns = item.get("issues", list(ESCALATION_ISSUES))
    if (
        type(after) is not int
        or not 0 <= after <= 2**31 - 1
        or not isinstance(patterns, list)
        or not all(isinstance(p, str) for p in patterns)
    ):
        raise RelayError("config-invalid")
    try:
        return {target: _abs(item[target]), "after_seconds": after, "issues": [re.compile(p) for p in patterns]}
    except re.error:
        raise RelayError("config-invalid") from None


def load_config(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = {key: raw.get(key, default) for key, default in DEFAULTS.items()}
    if any(type(value) is not int or not 0 <= value <= 2**31 - 1 for value in cfg.values()):
        raise RelayError("config-invalid")
    cfg.update(inbox=_abs(raw["inbox"]), state_dir=_abs(raw["state_dir"]), hosts=[])
    for dest, target in (("escalation", "inbox"), ("wake", "url_file")):
        if dest in raw:
            cfg[dest] = _forwarding(raw[dest], target)
    inbox, state_dir = Path(cfg["inbox"]), Path(cfg["state_dir"])
    destinations = [state_dir / name for name in ("state.json", "status.json", "relay.lock")]
    destinations += [_atomic_temp(path) for path in destinations[:2]]
    for item in raw["hosts"]:
        host = {"id": _match(SAFE_ID, item["id"]), "label": _match(SAFE_LABEL, item["label"])}
        base, overrides = _abs(item["dir"]), item.get("sources", {})
        if not isinstance(overrides, dict) or set(overrides) - set(SOURCES):
            raise RelayError("config-invalid")
        host["paths"] = {name: _abs(overrides.get(name, os.path.join(base, rel))) for name, rel in SOURCES.items()}
        host["transport"] = item["transport"]
        if host["transport"] == "ssh":
            host["ssh_alias"] = _match(SAFE_ALIAS, item["ssh_alias"])
            host["ssh_bin"] = _abs(item.get("ssh_bin", "/usr/bin/ssh"))
            host["remote_python"] = _match(SAFE_REMOTE_PATH, item.get("remote_python", "/usr/bin/python3"))
        elif host["transport"] != "local":
            raise RelayError("config-invalid")
        cfg["hosts"].append(host)
    sources = [Path(path) for host in cfg["hosts"] if host["transport"] == "local" for path in host["paths"].values()]
    if "wake" in cfg:
        sources.append(Path(cfg["wake"]["url_file"]))
    inboxes = [inbox] + ([Path(cfg["escalation"]["inbox"])] if "escalation" in cfg else [])
    for inbox in inboxes:
        checks = [(p, False) for p in destinations + [p for p in inboxes if p is not inbox]]
        checks += [(p, True) for p in sources]
        for destination, is_source in checks:
            try:
                resolved = destination.resolve()
            except (OSError, RuntimeError):
                if not is_source:
                    raise
                resolved = Path(os.path.abspath(destination))
            if inbox.resolve() == resolved:
                raise RelayError("config-invalid")
            try:
                same_file = os.path.samefile(inbox, destination)
            except FileNotFoundError:
                same_file = False
            except OSError:
                if not is_source:
                    raise
                same_file = False
            if same_file:
                raise RelayError("config-invalid")
    if not cfg["hosts"] or len({h["id"] for h in cfg["hosts"]}) != len(cfg["hosts"]):
        raise RelayError("config-invalid")
    return cfg


def _ssh_output(argv: list, program: bytes, timeout: int) -> bytes:
    """Bound each output pipe while writing stdin; kill and reap on timeout/overflow."""
    deadline = time.monotonic() + timeout
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            with selectors.DefaultSelector() as ready:
                for pipe, event in (
                    (proc.stdin, selectors.EVENT_WRITE),
                    (proc.stdout, selectors.EVENT_READ),
                    (proc.stderr, selectors.EVENT_READ),
                ):
                    os.set_blocking(pipe.fileno(), False)
                    ready.register(pipe, event)
                pending, output, sizes = memoryview(program), bytearray(), {proc.stdout: 0, proc.stderr: 0}
                while ready.get_map():
                    # ControlPersist may retain stderr after ssh exits and stdout is complete.
                    if proc.stdout.closed and proc.poll() is not None:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    for key, _ in ready.select(min(remaining, 0.05)):
                        pipe = key.fileobj
                        if pipe is proc.stdin:
                            pending = pending[os.write(pipe.fileno(), pending[:65536]) :]
                            if pending:
                                continue
                        else:
                            data = os.read(pipe.fileno(), min(65536, MAX_OUTPUT_BYTES - sizes[pipe] + 1))
                            sizes[pipe] += len(data)
                            if sizes[pipe] > MAX_OUTPUT_BYTES:
                                raise ValueError("ssh-output-limit")
                            if pipe is proc.stdout:
                                output.extend(data)
                            if data:
                                continue
                        ready.unregister(pipe)
                        pipe.close()
                if proc.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                    raise ValueError("ssh-failed")
                return bytes(output)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def _snapshot(host: dict, cfg: dict):
    if host["transport"] == "local":
        return _read_sources(host["paths"], MAX_SOURCE_BYTES)
    try:
        reader = inspect.getsource(_read_sources)
        program = f"{reader}\nimport json, sys\nsys.stdout.write(json.dumps(_read_sources({host['paths']!r}, {MAX_SOURCE_BYTES})))\n"
        options = [arg for option in SSH_OPTIONS for arg in ("-o", option)]
        remote_argv = [shlex.quote(arg) for arg in (host["remote_python"], "-I", "-")]
        argv = [host["ssh_bin"], "-T", *options, "--", host["ssh_alias"], *remote_argv]
        snap = json.loads(_ssh_output(argv, program.encode(), cfg["ssh_timeout_seconds"]))
        sources = snap["sources"]
        valid = isinstance(snap["now"], float) and math.isfinite(snap["now"]) and set(sources) == set(SOURCES)
        woke = snap["woke"]
        valid = valid and (
            woke is None or (type(woke) is float and math.isfinite(woke) and woke <= snap["now"] + CLOCK_SKEW_SECONDS)
        )
        valid = valid and all(
            r.get("s") in READ_STATES and (r["s"] != "ok" or isinstance(r.get("text"), str)) for r in sources.values()
        )
        return snap if valid else None
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError, KeyError, TypeError, AttributeError):
        return None


def _when(value) -> float:
    if not isinstance(value, str):
        raise ValueError("timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp")
    return parsed.timestamp()


def evaluate(snap: dict, cfg: dict, seen: list, in_grace: bool):
    """Return (issues, measured sources, held episodes).

    A source is measured only by fresh, validated evidence, or by the healthy absence of an
    optional file never seen before. Stale, pending or erroring evidence can open issues but
    clears nothing. Codes present in either badge list hold existing episodes open; only
    critical, unsuppressed active codes open new badge episodes.
    """
    now, issues, measured, held, docs = snap["now"], set(), set(), set(), {}
    for name, read in snap["sources"].items():
        if read["s"] == "ok":
            try:
                docs[name] = json.loads(read["text"])
            except (ValueError, RecursionError):
                issues.add(f"source-corrupt:{name}")
        elif read["s"] != "absent":
            issues.add(f"source-{read['s']}:{name}")
    jobs, pause = docs.get("jobs", {}), docs.get("pause", {})
    for name, doc in (("jobs", jobs), ("pause", pause)):
        try:
            if not isinstance(doc, dict):
                raise ValueError("control")
            if name == "pause" and name in docs:
                if not isinstance(doc.get("labels"), list):
                    raise ValueError("pause labels")
                if doc.get("expires_at") is not None:
                    _when(doc["expires_at"])
        except (ValueError, OverflowError):
            issues.add(f"source-corrupt:{name}")
            docs.pop(name, None)
        else:
            if name in docs or (snap["sources"][name]["s"] == "absent" and name not in seen):
                measured.add(name)
    jobs, pause = docs.get("jobs", {}), docs.get("pause", {})

    def off(label: str) -> bool:
        record = jobs.get(label) if isinstance(jobs, dict) else None
        if isinstance(record, dict) and record.get("enabled") is False:
            return True
        if label not in [str(x) for x in pause.get("labels", [])]:
            return False
        try:
            return pause.get("expires_at") is None or _when(pause["expires_at"]) > now
        except ValueError:
            return False

    def fresh(stamp, max_age: int) -> bool:
        when = _when(stamp)
        if when > now + CLOCK_SKEW_SECONDS:
            raise ValueError("future timestamp")
        woke = snap.get("woke")
        return now - max(when, woke if woke is not None and woke <= now else when) <= max_age

    def absent(name: str, label: str) -> None:
        if not (in_grace or off(label)):
            issues.add(f"source-missing:{name}")

    if isinstance(docs.get("job-alerts"), dict):
        issues.update(
            f"job-alert:{k}" if SAFE_ID.fullmatch(str(k)) else "job-alert:invalid-key" for k in docs["job-alerts"]
        )
        measured.add("job-alerts")
    elif "job-alerts" in docs:
        issues.add("source-corrupt:job-alerts")
    elif snap["sources"]["job-alerts"]["s"] == "absent":
        if "job-alerts" in seen:
            issues.add("source-missing:job-alerts")
        else:
            measured.add("job-alerts")
    try:
        if "badge" in docs:
            badge = docs["badge"]
            alerts, state = badge["alerts"], badge["alerts"]["state"]
            if badge["schema_version"] != 1 or state not in ("measured", "pending_first_run"):
                raise ValueError("badge")
            if state == "pending_first_run":
                if _when(alerts["expected_first_run_by"]) < now and not off(HEALTH_LABEL):
                    issues.add("health-stale")
            else:
                normalized = {}
                for group in ("active", "suppressed"):
                    if not isinstance(alerts[group], list):
                        raise ValueError("badge list")
                    normalized[group] = []
                    for item in alerts[group]:
                        if (
                            not isinstance(item, dict)
                            or not isinstance(item.get("code"), str)
                            or item.get("severity") not in ("critical", "warning")
                        ):
                            raise ValueError("badge entry")
                        code = item["code"].replace("_", "-")
                        if not SAFE_ID.fullmatch(code):
                            raise ValueError("badge code")
                        normalized[group].append((code, item["severity"]))
                muted = {f"badge:{code}" for code, _ in normalized["suppressed"]}
                held.update(muted | {f"badge:{code}" for code, _ in normalized["active"]})
                current = fresh(badge["generated_at"], cfg["badge_max_age_seconds"])
                if not (current or off(HEALTH_LABEL)):
                    issues.add("health-stale")
                for code, severity in normalized["active"]:
                    if severity == "critical" and not code.startswith("job-alert-") and f"badge:{code}" not in muted:
                        issues.add(f"badge:{code}")
                if current:
                    measured.add("badge")
        elif snap["sources"]["badge"]["s"] == "absent":
            absent("badge", HEALTH_LABEL)
    except (KeyError, TypeError, ValueError, AttributeError):
        issues.add("source-corrupt:badge")
    try:
        if "watcher" in docs:
            if fresh(docs["watcher"]["updated_at"], cfg["watcher_max_age_seconds"]):
                measured.add("watcher")
            elif not off(WATCH_LABEL):
                issues.add("watcher-stale")
        elif snap["sources"]["watcher"]["s"] == "absent":
            absent("watcher", WATCH_LABEL)
    except (KeyError, TypeError, ValueError, AttributeError):
        issues.add("source-corrupt:watcher")
    return issues, measured, held


def _source_of(issue: str):
    """The source whose measured healthy read may close this issue; None means transport."""
    kind, _, name = issue.partition(":")
    if kind.startswith("source-"):
        return name
    return {"job-alert": "job-alerts", "badge": "badge", "health-stale": "badge", "watcher-stale": "watcher"}.get(kind)


def _confirmed(issues: set, hstate: dict, measured: set, same_badge: bool = False) -> set:
    """Confirm two of three measured readings; unknown evidence never disproves a fault.

    The relay runs more often than the health check, so one badge document is read several times.
    It counts as one reading: otherwise a single bad check would confirm itself.
    """
    history = hstate.setdefault("readings", {i: [True] for i in hstate.get("candidates", [])})
    latched = set(hstate.get("confirmed_issues", []))
    confirmed = set()
    for issue in set(history) | issues:
        if issue == "host-unreachable" and None in measured:
            history.pop(issue, None)
            continue
        readings = history.get(issue, [])
        counts = issue in issues or _source_of(issue) in measured
        if counts and not (same_badge and issue.startswith("badge:")):
            readings = (readings + [issue in issues])[-3:]
        if any(readings):
            history[issue] = readings
            if sum(readings) >= 2 or issue in latched:
                confirmed.add(issue)
        else:
            history.pop(issue, None)
    hstate["candidates"] = sorted(history)
    hstate["confirmed_issues"] = sorted(confirmed)
    unknown_open = {i for i, e in hstate.get("episodes", {}).items() if e["open"] and _source_of(i) not in measured}
    hstate["warnings"] = sorted((issues | unknown_open) - confirmed)
    return confirmed


def _badge_facts(snap: dict):
    """When the badge was written, as text or None, and every code it calls critical, muted ones included."""
    stamp, critical = None, set()
    try:
        badge = json.loads(snap["sources"]["badge"]["text"])
        stamp = badge["generated_at"]
        listed = badge["alerts"]["active"] + badge["alerts"]["suppressed"]
        critical = {f"badge:{e['code'].replace('_', '-')}" for e in listed if e["severity"] == "critical"}
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        pass
    return stamp if isinstance(stamp, str) and len(stamp) <= 64 else None, critical


# Keep only numbers. Neither reason text nor a producer timestamp belongs in relay state.
# This standalone relay also reads older alerts that called every disconnect slow.
SLOW_PEER_WAIT_MS = 30_000
_TRANSPORT_WAIT = re.compile(
    r"(?:BrainBar answered too slowly\. Callers gave up on|Callers disconnected before BrainBar replied to) "
    r"([0-9]{1,19}) requests "
    r"in 15 minutes \(longest wait ([0-9]{1,19}) (m?s)\)"
    r"(?: \(historical transport episode at [0-9T:+.Z-]{1,40}\))?"
)


def _transport_wait(snap: dict) -> list[int] | None:
    try:
        reason = json.loads(snap["sources"]["job-alerts"]["text"])["mcp-transport"]
        if match := _TRANSPORT_WAIT.fullmatch(reason):
            return [int(match[1]), int(match[2]) * (1000 if match[3] == "s" else 1)]
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    return None


def _observe(host: dict, cfg: dict, hstate: dict, clock: float, epoch: str) -> None:
    """Advance one host's episodes. `_plan` decides what each destination hears about them."""
    hstate.setdefault("first_seen", clock)
    previous = hstate.get("last_observed")
    if previous is None or not 0 <= clock - previous <= WAKE_GAP_SECONDS:
        hstate.update(candidates=[], readings={}, confirmed_issues=[], unreach=0, badge_stamp=None)
    hstate["last_observed"] = clock
    snap = _snapshot(host, cfg)
    reached, same_badge, critical = snap is not None, False, set()
    if reached:
        stamp, critical = _badge_facts(snap)
        same_badge = stamp is not None and stamp == hstate.get("badge_stamp")
        hstate["badge_stamp"] = stamp
        hstate["unreach"] = 0
        hstate["woke"] = snap.get("woke")
        # A future first_seen (a clock that ran ahead) grants no grace rather than endless grace.
        in_grace = 0 <= clock - hstate["first_seen"] < cfg["first_run_grace_seconds"]
        issues, measured, held = evaluate(snap, cfg, hstate.setdefault("seen", []), in_grace)
        hstate["seen"] = sorted(set(hstate["seen"]) | {n for n, r in snap["sources"].items() if r["s"] != "absent"})
    else:
        hstate["unreach"] = hstate.get("unreach", 0) + 1
        issues = {"host-unreachable"}
        measured, held = set(), set()
    observed = issues
    issues = _confirmed(observed, hstate, measured | ({None} if reached else set()), same_badge)
    if not reached and hstate["unreach"] < cfg["unreachable_after"]:
        issues.discard("host-unreachable")
        hstate["warnings"] = sorted(set(hstate["warnings"]) | {"host-unreachable"})
    held |= observed - issues
    episodes = hstate.setdefault("episodes", {})
    for issue in sorted(issues):
        episode = episodes.setdefault(issue, {"open": False})
        if issue == "job-alert:mcp-transport" and issue in observed:
            episode["transport_wait"] = _transport_wait(snap)
        if not episode["open"]:
            hstate["seq"] = hstate.get("seq", 0) + 1
            episode.update(
                open=True,
                seq=hstate["seq"],
                opened_at=clock,
                event_id=_event_id(host["id"], epoch, hstate["seq"], issue),
                acknowledged=False,
                escalated=False,
            )
            episode.setdefault("told", {})
            episode.pop("migrated", None)
    for issue, episode in episodes.items():
        source = _source_of(issue)
        if episode["open"] and issue not in issues | held and (source in measured if source else reached):
            episode.update(open=False, closed_at=clock, closed_seq=episode["seq"])
    # `current`: issues whose open or closed state this very run confirms; only these repeat or end.
    # `unknown`: open issues whose source could not be read, so nothing speaks against them.
    current, unknown = set(), set()
    for issue, episode in episodes.items():
        source = _source_of(issue)
        fresh = source in measured if source else reached
        if episode["open"]:
            # A stale badge still lists its old codes; the stale badge itself is the alert.
            if issue in observed and (fresh or not issue.startswith("badge:")):
                current.add(issue)
            elif not fresh and not issue.startswith("badge:"):
                unknown.add(issue)
        elif issue in observed | critical:  # Critical again, if only once or muted. A warning is not.
            episode.update(closed_at=clock, closed_seq=episode["seq"])  # The quiet period starts again.
        else:
            episode["closed_at"] = min(episode["closed_at"], clock)  # Also when the clock was set back.
            if fresh:
                current.add(issue)
    hstate.update(current=sorted(current), unknown=sorted(unknown))
    # An episode some destination has not heard the end of is kept until it has.
    closed = sorted((e["seq"], i) for i, e in episodes.items() if not e["open"] and not _owes_an_end(e, cfg))
    for _, issue in closed[: max(0, len(closed) - MAX_CLOSED)]:
        del episodes[issue]


def _owes_an_end(episode: dict, cfg: dict) -> bool:
    told = episode.get("told", {})
    return any(told[dest]["open"] for dest in told if dest == "primary" or dest in cfg)


def _event_id(host_id: str, epoch: str, seq: int, issue: str) -> str:
    return f"bl-{host_id}-{epoch}-{seq}-{issue.replace(':', '.')}"


def _sentence(label: str, issue: str, kind: str, event_id: str, wait: list[int] | None = None, inbox: str = "") -> str:
    text = next((text for pattern, text in SENTENCES if re.fullmatch(pattern, issue)), "a fault was reported")
    if (
        issue == "job-alert:mcp-transport"
        and isinstance(wait, list)
        and len(wait) == 2
        and all(type(n) is int and 0 <= n <= 2**63 - 1 for n in wait)
        and wait[0] >= 3
    ):
        count, ms = wait
        duration = f"{ms // 1000} s" if ms >= 1000 else f"{ms} ms"
        description = (
            "callers gave up waiting for BrainBar on"
            if ms >= SLOW_PEER_WAIT_MS
            else "callers disconnected before BrainBar replied to"
        )
        text = f"{description} {count} requests in 15 minutes (longest wait {duration})"
    if kind == "cleared":
        return f"{label}: this is over: {text}."
    if kind == "still":
        return f"{label}, still: {text}. To stop the repeats, add this line to {inbox}: ACK {event_id}"
    return f"{label}: {text}."


def _event(cfg: dict, host: dict, issue: str, episode: dict, kind: str, clock: float, suffix: str = "") -> dict:
    """One piece of news for one destination. The machine line is what dedup and watchers rely on."""
    ack_file = Path(cfg["inbox"]).name  # The only file whose ACK lines count.
    event_id = episode["event_id"] + suffix
    source = SOURCES.get(_source_of(issue), "transport")
    word = "CLEARED" if kind == "cleared" else "BLOCKED"
    line = (
        f"@orc {word}: [BrainLayer {host['label']}] {issue} on host={host['id']}; "
        f"source={host['id']}:{source}; event={event_id}"
    )
    return {
        "id": event_id,
        "ts": datetime.fromtimestamp(clock, timezone.utc).isoformat(timespec="seconds"),
        "line": line,
        "plain": _sentence(host["label"], issue, kind, episode["event_id"], episode.get("transport_wait"), ack_file),
        **({"transport_wait": episode["transport_wait"]} if episode.get("transport_wait") else {}),
        "host": host["id"],
        "issue": issue,
        "seq": episode["seq"],
        "kind": kind,
        "at": clock,
    }


# --- what each destination is due -----------------------------------------------------------


def _episode_of(state: dict, event: dict):
    return state["hosts"].get(event.get("host"), {}).get("episodes", {}).get(event.get("issue"))


def _since(clock: float, then: float) -> float:
    """Seconds since `then`. A `then` in the future (the clock was set back) never holds news back."""
    return clock - then if clock >= then else math.inf


def _over(cfg: dict, hstate: dict, issue: str, episode: dict, clock: float) -> bool:
    """This run saw the alert gone, and it has stayed gone for `flap_seconds`."""
    gone = not episode["open"] and issue in hstate.get("current", [])
    return gone and clock - episode["closed_at"] >= cfg["flap_seconds"]


def _stands(hstate: dict, issue: str) -> bool:
    """An opening is passed on while this run sees the fault, or cannot read whether it is still there."""
    return issue in hstate.get("current", []) or issue in hstate.get("unknown", [])


def _cancel(cfg: dict, state: dict, dest: str, clock: float) -> None:
    """Drop undelivered news that this run does not confirm. The primary keeps every opening it is owed."""
    kept = []
    for event in state[OUTBOXES[dest]]:
        episode, kind = _episode_of(state, event), event.get("kind", "blocked")
        if dest == "primary" and kind == "blocked":
            kept.append(event)
            continue
        if episode is None:
            continue
        hstate, issue = state["hosts"][event["host"]], event["issue"]
        if kind == "cleared":
            if _over(cfg, hstate, issue, episode, clock):
                kept.append(event)
        elif event["seq"] == episode["seq"]:
            stands = _stands(hstate, issue) if kind == "blocked" else issue in hstate["current"]
            if stands and episode["open"] and not episode["acknowledged"]:
                kept.append(event)
            elif dest == "escalation" and kind == "blocked":
                episode["escalated"] = False  # Not passed on after all; an older relay goes by this.
    state[OUTBOXES[dest]] = kept


def _plan(cfg: dict, state: dict, dest: str, clock: float) -> None:
    """Queue what a destination is due: an opening, a repeat, or an end.

    `told[dest]` is the last thing that destination is known to have received about an issue.
    An end waits until the issue has stayed closed for `flap_seconds`, and a new opening waits
    that long after the last report unless the end was told. So a flapping issue is reported at
    most once per `flap_seconds`, and the last word on an open one is never "cleared".
    Repeats and ends need this run's own evidence: an unreachable Mac repeats only that.
    """
    queue, limits = state[OUTBOXES[dest]], cfg.get(dest)  # The primary has no limits of its own.
    waiting: dict = {}
    for event in queue:
        waiting.setdefault((event.get("host"), event.get("issue")), []).append(event)
    for host in cfg["hosts"]:
        hstate = state["hosts"][host["id"]]
        for issue, episode in sorted(hstate.get("episodes", {}).items()):
            told, mine = episode.get("told", {}).get(dest), waiting.get((host["id"], issue), [])
            quiet = episode["acknowledged"] or issue in hstate.get("warnings", [])
            suffix = "" if dest == "primary" else ".esc"
            if not episode["open"]:
                if told and told["open"] and not mine and _over(cfg, hstate, issue, episode, clock):
                    queue.append(_event(cfg, host, issue, episode, "cleared", clock, suffix + ".cleared"))
                    # A crash may hide that this end arrived, so a new opening must not wait for it.
                    told["at"] = clock - cfg["flap_seconds"]
            elif told and told["seq"] == episode["seq"]:
                due = cfg["repeat_seconds"] and _since(clock, told["at"]) >= cfg["repeat_seconds"]
                if due and not mine and not quiet and issue in hstate["current"]:
                    queue.append(_event(cfg, host, issue, episode, "still", clock, f"{suffix}.r{told['n'] + 1}"))
            elif not any(event["seq"] == episode["seq"] for event in mine):
                spoke = told and told["open"] and _since(clock, told["at"]) < cfg["flap_seconds"]
                if spoke and not mine:  # An opening still owed takes this one in instead.
                    continue
                if limits and (
                    quiet
                    or not _stands(hstate, issue)
                    or _since(clock, episode["opened_at"]) < limits["after_seconds"]
                    or not any(p.fullmatch(issue) for p in limits["issues"])
                ):
                    continue
                queue.append(_event(cfg, host, issue, episode, "blocked", clock, suffix))
                if dest == "escalation":
                    episode["escalated"] = True  # Keeps a rollback to the older relay from resending.
    _merge_openings(cfg, queue)


def _merge_openings(cfg: dict, queue: list) -> None:
    """Undelivered openings of one alert become one entry: the newest, which says since when and how often."""
    labels, merged = {host["id"]: host["label"] for host in cfg["hosts"]}, {}
    for position, event in enumerate(queue):
        opening = event.get("kind") == "blocked"
        key = (event["host"], event["issue"]) if opening else position
        if key in merged:
            first, last = sorted((merged[key], event), key=lambda e: e["seq"])
            times = first.get("opened", 1) + last.get("opened", 1)
            event = {**last, "opened": times, "since": first.get("since", first["ts"])}
            since = event["since"][:16].replace("T", " ")
            label = labels.get(event["host"], event["host"])
            event["plain"] = (
                _sentence(label, event["issue"], "blocked", event["id"], event.get("transport_wait"))
                + f" It opened {times} times since {since} UTC, before this could be written."
            )
        merged[key] = event
    queue[:] = merged.values()


def _mark_told(state: dict, dest: str, events: list, clock: float) -> None:
    for event in events:
        episode = _episode_of(state, event)
        if episode is not None:
            told = episode.setdefault("told", {})
            repeats = told[dest]["n"] + 1 if event["kind"] == "still" and dest in told else 0
            told[dest] = {"at": clock, "open": event["kind"] != "cleared", "seq": event["seq"], "n": repeats}


class _Locked:
    def __init__(self, path: Path):
        self.fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)

    def __enter__(self):
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def _load_state(path: Path, inbox: str, accept_new_epoch: bool, clock=None) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        try:
            text = _read_inbox(inbox)
        except RelayError:
            if not accept_new_epoch:
                raise RelayError("state-missing") from None
            text = ""
        whole, tail = _lines(text)
        if not accept_new_epoch and any(
            re.fullmatch(r"<!-- brainlayer-health:[a-z0-9][a-z0-9._-]* -->", line) for line in whole | {tail}
        ):
            raise RelayError("state-missing") from None
        return {
            "version": 4,
            "epoch": os.urandom(16).hex(),
            "hosts": {},
            "outbox": [],
            "escalation_outbox": [],
            "escalation_inbox": None,
            "wake_outbox": [],
        }
    except (OSError, ValueError, RecursionError):
        raise RelayError("state-corrupt") from None
    _validate_state(state)
    if state["version"] < 4:
        legacy = state["version"] == 2
        if legacy:
            state["epoch"] = os.urandom(16).hex()
        for host_id, host in state["hosts"].items():
            for issue, episode in host.get("episodes", {}).items():
                identity = host_id if legacy else f"{host_id}-{state['epoch']}"
                episode.update(
                    opened_at=time.time() if clock is None else clock,
                    event_id=f"bl-{identity}-{episode['seq']}-{issue.replace(':', '.')}",
                    acknowledged=False,
                    escalated=False,
                    migrated=True,
                )
        state.update(version=4, escalation_outbox=[], escalation_inbox=None)
    _adopt(state, time.time() if clock is None else clock)
    try:
        _verify_inbox(state, inbox)
    except RelayError as exc:
        if str(exc) not in ("inbox-unavailable", "inbox-unreadable"):
            raise
        state.setdefault("verify_floor", {key: host.get("seq", 0) for key, host in state["hosts"].items()})
    return state


def _adopt(state: dict, clock: float) -> None:
    """Fill in what a state written by an older relay does not record; nothing is resent for it.

    Old closed episodes owe nobody an end. Old open ones count as told now, so their repeats
    start a full `repeat_seconds` from the upgrade instead of all at once. An older relay also
    closes an episode without saying when, or leaves an earlier episode's time; its quiet period
    starts now. `closed_seq` names the episode a closing time belongs to.
    """
    state.setdefault("wake_outbox", [])
    for host_id, host in state["hosts"].items():
        for issue, episode in host.get("episodes", {}).items():
            pending = {}
            for dest, suffix in (("primary", ""), ("escalation", ".esc")):
                ids = {event_id + suffix for event_id in _episode_ids(host_id, issue, episode)}
                pending[dest] = [event for event in state[OUTBOXES[dest]] if event["id"] in ids]
                own = re.compile(
                    rf"bl-{re.escape(host_id)}-(?:{state['epoch']}-)?([0-9]+)-{re.escape(issue.replace(':', '.'))}{re.escape(suffix)}"
                )
                for event in state[OUTBOXES[dest]]:
                    if "kind" not in event and (match := own.fullmatch(event["id"])):
                        event.update(host=host_id, issue=issue, seq=int(match[1]), kind="blocked", at=clock)
            if not episode["open"] and episode.get("closed_seq") != episode["seq"]:
                episode.update(closed_at=clock, closed_seq=episode["seq"])
            if "told" in episode:
                continue
            episode["told"] = {}
            for dest, sent in (("primary", True), ("escalation", episode["escalated"])):
                if episode["open"] and sent and not pending[dest]:
                    episode["told"][dest] = {"at": clock, "open": True, "seq": episode["seq"], "n": 0}


def _verify_inbox(state: dict, inbox: str) -> None:
    """Verify against the earliest unscanned sequence, before any outage observations."""
    text = _read_inbox(inbox)
    whole, tail = _lines(text)
    marker = re.compile(
        rf"<!-- brainlayer-health:bl-([a-z0-9][a-z0-9._-]{{0,63}})-{state['epoch']}-([0-9]+)-[a-z0-9._-]+ -->"
    )
    for line in whole | {tail}:
        match = marker.fullmatch(line)
        if match:
            floor = state.get("verify_floor")
            persisted = str(
                floor.get(match[1], 0) if floor is not None else state["hosts"].get(match[1], {}).get("seq", 0)
            )
            delivered = match[2].lstrip("0") or "0"
            if (len(delivered), delivered) > (len(persisted), persisted):
                raise RelayError("state-stale")
    state.pop("verify_floor", None)


def _validate_state(state) -> None:
    def require(valid):
        if not valid:
            raise RelayError("state-corrupt")

    def sequence(value):
        return type(value) is int and value >= 0

    def single_line(value):
        return isinstance(value, str) and bool(value) and not re.search(r"[\x00-\x1f\x7f]", value)

    require(isinstance(state, dict))
    require(type(state.get("version")) is int and state["version"] in (2, 3, 4))
    if state["version"] >= 3 or "epoch" in state:
        require(isinstance(state.get("epoch"), str) and re.fullmatch(r"[0-9a-f]{32}", state["epoch"]))
    if state["version"] == 4:
        acknowledged = state.get("acknowledged_event_ids", [])
        require(isinstance(acknowledged, list))
        require(all(isinstance(item, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", item) for item in acknowledged))
        require(isinstance(state.get("escalation_outbox"), list))
        require("escalation_inbox" in state)
        destination = state["escalation_inbox"]
        require(destination is None or (single_line(destination) and os.path.isabs(destination)))
        require(not state["escalation_outbox"] or destination is not None)
        require(isinstance(state.get("wake_outbox", []), list))

    def moment(value):
        # An int beyond float range (10**400 is valid JSON) would overflow the clock arithmetic.
        return type(value) in (int, float) and abs(value) < 1e15 and math.isfinite(value)

    require(isinstance(state.get("hosts"), dict) and isinstance(state.get("outbox"), list))
    for host_id, host in state["hosts"].items():
        require(isinstance(host_id, str) and SAFE_ID.fullmatch(host_id))
        require(isinstance(host, dict))
        require(sequence(host.get("seq", 0)))
        require(sequence(host.get("unreach", 0)))
        require(moment(host.get("first_seen", 0.0)) and moment(host.get("last_observed", 0)))
        require(isinstance(host.get("badge_stamp"), (str, type(None))))
        for key in ("candidates", "warnings", "confirmed_issues"):
            require(isinstance(host.get(key, []), list))
            require(all(isinstance(i, str) and re.fullmatch(r"[a-z0-9._:-]+", i) for i in host.get(key, [])))
        readings = host.get("readings", {})
        require(isinstance(readings, dict))
        for issue, samples in readings.items():
            require(isinstance(issue, str) and re.fullmatch(r"[a-z0-9._:-]+", issue))
            require(isinstance(samples, list) and 1 <= len(samples) <= 3 and all(type(s) is bool for s in samples))
        seen, episodes = host.get("seen", []), host.get("episodes", {})
        require(isinstance(seen, list) and all(isinstance(name, str) and name in SOURCES for name in seen))
        require(isinstance(episodes, dict))
        for issue, episode in episodes.items():
            require(
                isinstance(issue, str)
                and (
                    issue in ("health-stale", "watcher-stale", "host-unreachable")
                    or re.fullmatch(r"[a-z0-9._-]+:[a-z0-9._-]+", issue)
                )
            )
            require(isinstance(episode, dict) and type(episode.get("open")) is bool)
            require(sequence(episode.get("seq")) and 0 < episode["seq"] <= host.get("seq", 0))
            if state["version"] == 4:
                require(moment(episode.get("opened_at")) and moment(episode.get("closed_at", 0)))
                require(sequence(episode.get("closed_seq", 0)))
                told = episode.get("told", {})
                require(isinstance(told, dict) and set(told) <= set(OUTBOXES))
                for last in told.values():
                    require(isinstance(last, dict) and moment(last.get("at")) and type(last.get("open")) is bool)
                    require(sequence(last.get("seq")) and sequence(last.get("n")))
                require(type(episode.get("acknowledged")) is bool and type(episode.get("escalated")) is bool)
                require(type(episode.get("migrated", False)) is bool)
                require(single_line(episode.get("event_id")))
                require(re.fullmatch(r"[a-z0-9][a-z0-9._-]*", episode["event_id"]))
    if "verify_floor" in state:
        require(isinstance(state["verify_floor"], dict))
        for host_id, floor in state["verify_floor"].items():
            require(isinstance(host_id, str) and SAFE_ID.fullmatch(host_id))
            require(sequence(floor) and floor <= state["hosts"].get(host_id, {}).get("seq", 0))
    forwarded = state["escalation_outbox"] + state.get("wake_outbox", []) if state["version"] == 4 else []
    for event in state["outbox"] + forwarded:
        require(isinstance(event, dict))
        require(all(single_line(event.get(key)) for key in ("id", "ts", "line")))
        require(re.fullmatch(r"[a-z0-9][a-z0-9._-]*", event["id"]))
        require(all(single_line(event[key]) for key in ("plain", "since") if key in event))
        require(sequence(event.get("opened", 1)))
        if "kind" in event:
            require(event["kind"] in KINDS and sequence(event.get("seq")) and moment(event.get("at")))
            require(single_line(event.get("host")) and single_line(event.get("issue")))


def _atomic_temp(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def _write_atomic(path: Path, document: dict) -> None:
    tmp = _atomic_temp(path)
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(document, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _save_state(path: Path, state: dict) -> None:
    """An older relay delivers whatever these two queues hold, true or not, so they are saved with
    openings only. `_plan` works out repeats and ends again from `told`, under the same IDs."""
    files = ("outbox", "escalation_outbox")
    openings = {key: [event for event in state[key] if event.get("kind", "blocked") == "blocked"] for key in files}
    try:
        _write_atomic(path, {**state, **openings})
    except OSError:
        raise RelayError("state-commit-failed") from None


def _marker(event_id: str) -> str:
    return f"<!-- brainlayer-health:{event_id} -->"


def _read_inbox(inbox: str) -> str:
    try:
        fd = os.open(inbox, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace", newline="") as handle:
            return handle.read()
    except FileNotFoundError:
        raise RelayError("inbox-unavailable") from None
    except OSError:
        raise RelayError("inbox-unreadable") from None


def _lines(text: str):
    """(set of newline-terminated lines, unterminated tail)."""
    *whole, tail = text.split("\n")
    return set(whole), tail


def _owed(lines, event: dict) -> str:
    """The self-contained record this event still needs, or "" once it is delivered.

    Delivered: the exact BLOCKED line is a whole terminated line and the marker is a whole line,
    wherever each sits. A BLOCKED line already complete (or the unterminated tail) owes only a
    marker record, whose leading newline terminates it. Anything else, a torn fragment or a marker
    without its line, owes the full record again. Every record starts and ends on a line boundary.
    """
    whole, tail = lines
    line, marker = event["line"], _marker(event["id"])
    if line in whole and (marker in whole or marker == tail):
        return ""
    if line in whole or line == tail:
        return f"\n{marker}\n"
    plain = f"{event['plain']}\n" if "plain" in event else ""  # An older relay's pending event has none.
    return f"\n### BrainLayer health relay — {event['ts']} — event={event['id']}\n{plain}{line}\n{marker}\n"


def _append(inbox: str, records: list) -> None:
    """One write per record, then fsync. A short write fails the run and is never continued."""
    try:
        fd = os.open(inbox, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
    except OSError:
        raise RelayError("inbox-unavailable") from None
    try:
        for record in records:
            data = record.encode("utf-8")
            if os.write(fd, data) != len(data):
                raise RelayError("inbox-append-failed")
        os.fsync(fd)
    except OSError:
        raise RelayError("inbox-append-failed") from None
    finally:
        os.close(fd)


def _deliver(cfg: dict, state: dict, state_path: Path, clock: float, dest: str = "primary") -> None:
    """Deliver at most MAX_DELIVER_PER_RUN events; the rest stay pending for the next tick."""
    outbox_key = OUTBOXES[dest]
    batch = state[outbox_key][:MAX_DELIVER_PER_RUN]
    lines = _lines(_read_inbox(cfg["inbox"]))
    if batch:
        _append(cfg["inbox"], [record for record in (_owed(lines, event) for event in batch) if record])
        lines = _lines(_read_inbox(cfg["inbox"]))
    done = {event["id"] for event in batch if not _owed(lines, event)}
    remaining = [event for event in state[outbox_key] if event["id"] not in done]
    _mark_told(state, dest, [event for event in batch if event["id"] in done], clock)
    _save_state(state_path, {**state, outbox_key: remaining})
    state[outbox_key] = remaining
    if len(done) < len(batch):
        raise RelayError("inbox-ack-missing")


def _episode_ids(host_id: str, issue: str, episode: dict) -> set:
    ids = {episode["event_id"]}
    if episode.get("migrated"):
        ids.add(f"bl-{host_id}-{episode['seq']}-{issue.replace(':', '.')}")
    return ids


def _apply_acks(state: dict) -> None:
    acknowledged, live = set(state.get("acknowledged_event_ids", [])), set()
    for host_id, host in state["hosts"].items():
        for issue, episode in host.get("episodes", {}).items():
            ids = _episode_ids(host_id, issue, episode)
            live |= ids
            if ids & acknowledged:
                episode["acknowledged"] = True
    state["acknowledged_event_ids"] = sorted(acknowledged & live)


def _escalate(cfg: dict, state: dict, path: Path, clock: float, primary_lines=None) -> None:
    """Lead ACKs and measured recovery cancel undelivered escalations, never primary events."""
    escalation = cfg["escalation"]
    if state["escalation_inbox"] not in (None, escalation["inbox"]):
        raise RelayError("destination-changed")
    state["escalation_inbox"] = escalation["inbox"]
    if primary_lines is not None:
        _rebind_migrated(cfg, state, clock, primary_lines)
    _cancel(cfg, state, "escalation", clock)
    _plan(cfg, state, "escalation", clock)
    _save_state(path, state)
    _deliver(escalation, state, path, clock, "escalation")


def _rebind_migrated(cfg: dict, state: dict, clock: float, primary_lines: set) -> None:
    """A v3 state may itself hold v2 episodes; their real IDs are known only from inbox markers."""
    for host in cfg["hosts"]:
        for issue, episode in state["hosts"][host["id"]].get("episodes", {}).items():
            if not episode.get("migrated"):
                continue
            legacy_id = f"bl-{host['id']}-{episode['seq']}-{issue.replace(':', '.')}"
            event_id = episode["event_id"]
            if _marker(event_id) in primary_lines:
                episode.pop("migrated")
            elif _marker(legacy_id) in primary_lines:
                pending = next((e for e in state["escalation_outbox"] if e["id"] == event_id + ".esc"), None)
                rebound = {**episode, "event_id": legacy_id}
                if pending and episode["open"] and not episode["acknowledged"]:
                    lines = _lines(_read_inbox(cfg["escalation"]["inbox"]))
                    if not _owed(lines, pending):
                        state["escalation_outbox"].remove(pending)
                        _mark_told(state, "escalation", [pending], clock)
                    elif pending["line"] in lines[0] or pending["line"] == lines[1]:
                        # Finish a started record under its original dedup ID before rebinding.
                        continue
                    else:
                        pending.update(_event(cfg, host, issue, rebound, "blocked", clock, ".esc"), ts=pending["ts"])
                episode["event_id"] = legacy_id
                episode.pop("migrated")


# --- the wake webhook -----------------------------------------------------------------------


def _wake_url(path: str) -> str:
    """The URL is a secret: every failure here is a fixed word, never the value or the path."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise RelayError("url-file-not-private")
            url = handle.read(4097).decode("ascii").strip()
    except (OSError, UnicodeDecodeError):
        raise RelayError("url-file-unreadable") from None
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError:
        raise RelayError("url-invalid") from None
    loopback = parts.scheme == "http" and host in ("127.0.0.1", "::1", "localhost")
    if not host or len(url) > 4096 or not re.fullmatch(r"[!-~]+", url) or not (parts.scheme == "https" or loopback):
        raise RelayError("url-invalid")
    return url


def _tls_context() -> ssl.SSLContext:
    """Always verifies. A Python that came without certificates uses the ones macOS ships."""
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2  # The system Python would still offer 1.0.
    if not context.cert_store_stats()["x509_ca"]:
        try:
            context.load_verify_locations(SYSTEM_CA_FILE)
        except OSError:  # includes ssl.SSLError; the POST then fails as wake-certificate
            pass
    return context


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A followed redirect would turn the POST into a GET whose 200 proves nothing."""

    def redirect_request(self, *args, **kwargs):
        return None


def _post(url: str, body: bytes, key: str) -> None:
    """Raise unless a 2xx answer arrives within WAKE_TIMEOUT_SECONDS, name lookup included."""
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "brainlayer-health-relay/1",
            "Idempotency-Key": key,
        },
        method="POST",
    )
    outcome = ["timeout"]

    def attempt():
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _NoRedirect, urllib.request.HTTPSHandler(context=_tls_context())
            )
            # Longer than the wait below, so that wait alone decides what is a timeout.
            with opener.open(request, timeout=WAKE_TIMEOUT_SECONDS + 5):
                outcome[0] = None
        except urllib.error.HTTPError as exc:
            outcome[0] = f"http-{exc.code}"
        except Exception as exc:  # its message can carry the URL, so only its kind is kept
            reason = getattr(exc, "reason", exc)
            outcome[0] = "certificate" if isinstance(reason, ssl.SSLCertVerificationError) else "failed"

    # Socket timeouts bound each read, not the whole exchange; the thread bounds everything.
    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(WAKE_TIMEOUT_SECONDS)
    if outcome[0] is not None:
        raise RelayError(outcome[0])


def _wake_body(events: list) -> bytes:
    hosts: dict = {}
    for event in events:
        host = hosts.setdefault(event["host"], {kind: [] for kind in KINDS})
        host[event["kind"]].append(event["issue"])
    summary = [
        {"host": name, **kinds, "counts": {kind: len(issues) for kind, issues in kinds.items()}}
        for name, kinds in hosts.items()
    ]
    return json.dumps({"hosts": summary}).encode()


def _wake(cfg: dict, state: dict, path: Path, clock: float) -> None:
    """Everything due goes in one POST, saved as pending before it is sent."""
    _cancel(cfg, state, "wake", clock)
    _plan(cfg, state, "wake", clock)
    _save_state(path, state)
    url = _wake_url(cfg["wake"]["url_file"])
    events = state["wake_outbox"]
    if not events:
        return
    ids = "\n".join(sorted(event["id"] for event in events))
    _post(url, _wake_body(events), hashlib.sha256(ids.encode()).hexdigest())
    _mark_told(state, "wake", events, clock)
    state["wake_outbox"] = []
    _save_state(path, state)


def run(config_path: Path, *, clock=time.time, accept_new_epoch=False) -> int:
    try:
        cfg = load_config(config_path)
        state_dir = Path(cfg["state_dir"])
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, RelayError):
        return 2
    status = {"ts": clock(), "error": None, "wake_error": None, "pending": None, "hosts": {}, "warnings": {}}
    code, state = 0, None
    try:
        lock = _Locked(state_dir / "relay.lock")
    except OSError:
        status["error"] = "lock-open-failed"
        try:
            _write_atomic(state_dir / "status.json", status)
        except OSError:
            pass
        return 1
    with lock:
        try:
            state = _load_state(state_dir / "state.json", cfg["inbox"], accept_new_epoch, clock())
            for hstate in state["hosts"].values():
                hstate.update(current=[], unknown=[])  # Nothing is known until this run has looked.
            for host in cfg["hosts"]:
                hstate = state["hosts"].setdefault(host["id"], {})
                _observe(host, cfg, hstate, clock(), state["epoch"])
                status["hosts"][host["id"]] = "unreachable" if hstate.get("unreach") else "reached"
                if hstate.get("warnings"):
                    status["warnings"][host["id"]] = hstate["warnings"]
                    print(f"WARNING: host={host['id']} unconfirmed={','.join(hstate['warnings'])}", file=sys.stderr)
            path = state_dir / "state.json"
            _apply_acks(state)
            _cancel(cfg, state, "primary", clock())
            _plan(cfg, state, "primary", clock())
            _save_state(path, state)
            errors, primary_lines = [], None
            try:
                if "verify_floor" in state:
                    # Access may recover within this run; verify before primary delivery.
                    _verify_inbox(state, cfg["inbox"])
                    _save_state(path, state)
                whole, tail = _lines(_read_inbox(cfg["inbox"]))
                primary_lines = whole | {tail}
                acknowledged = set(state.get("acknowledged_event_ids", []))
                acknowledged.update(
                    match[1] for line in primary_lines if (match := re.fullmatch(r"ACK ([a-z0-9][a-z0-9._-]*)", line))
                )
                state["acknowledged_event_ids"] = sorted(acknowledged)
                _apply_acks(state)
                _cancel(cfg, state, "primary", clock())
                _save_state(path, state)
                _deliver(cfg, state, path, clock())
            except RelayError as exc:
                if str(exc) not in PRIMARY_INBOX_ERRORS:
                    raise
                errors.append(str(exc))
                primary_lines = None
            for dest, send in (
                ("escalation", lambda: _escalate(cfg, state, path, clock(), primary_lines)),
                ("wake", lambda: _wake(cfg, state, path, clock())),
            ):
                if dest not in cfg:
                    continue
                try:
                    send()
                except RelayError as exc:
                    errors.append(f"{dest}-{exc}")
                    if dest == "wake":
                        status["wake_error"] = errors[-1]
            if errors:
                raise RelayError(errors[0])
        except RelayError as exc:
            status["error"] = str(exc)
            code = 2 if str(exc) == "state-corrupt" else 1
        status["pending"] = sum(len(state[key]) for key in OUTBOXES.values()) if state else None
        try:
            _write_atomic(state_dir / "status.json", status)
        except OSError:
            code = code or 1
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--accept-new-epoch", action="store_true", help="Allow lost-state recovery with a new epoch")
    args = parser.parse_args(argv)
    return run(args.config, accept_new_epoch=args.accept_new_epoch)


if __name__ == "__main__":
    sys.exit(main())
