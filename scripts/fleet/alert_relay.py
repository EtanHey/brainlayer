#!/usr/bin/env python3
"""Carry BrainBar's health alerts from every configured Mac to the people in charge.

launchd runs one pass every two minutes on one hub Mac. A pass reads each Mac's
`badge-state.json` (the hub's own directly, the others over ssh), works out what changed since
the last pass, and tells two outputs: one entry appended to a text file, and one POST to a
webhook. Standard library only. It never opens a database and never imports BrainLayer.

Rules that keep it honest:
- Alerts are compared by code and severity. Message text changes every pass and is never compared.
- What cannot be read is an alert of its own (codes starting `relay_`), and clears nothing.
- A change is saved as owed to each output before it is sent, and stays owed until that output
  takes it. A crash between the two repeats an entry; it never loses one.
- "Cleared" is said only after an alert has stayed away for 30 minutes, so the last word about a
  flapping alert is never a false all-clear.

Operations: docs/operations/alert-relay.md
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shlex
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_CONFIG = "~/.config/brainlayer/alert-relay.json"
CONFIG_KEYS = {"state_dir", "inbox", "to", "webhook_url", "macs"}
BADGE_SCHEMA, STATE_VERSION = 1, 1

NONE, WARNING, CRITICAL = 0, 1, 2
WORD = {WARNING: "warning", CRITICAL: "critical"}

STALE_AFTER = 600  # a badge older than this means the health check itself has stopped
UNREACHABLE_AFTER = 600
WARNING_AFTER = 600  # a warning is told once it has lasted this long; a critical at once
CLEARED_AFTER = 1800  # also what limits a flapping alert to one report per half hour
REMIND_EVERY = 7200
CLOCK_SKEW = 300

SSH = "/usr/bin/ssh"
SSH_SECONDS, WEBHOOK_SECONDS, INBOX_LOCK_SECONDS = 30, 15, 5
PASS_SECONDS = 300  # a wedged pass is killed, so it can never block the ones after it
PASS_INTERVAL = 120
MAX_BADGE_BYTES = 1 << 20
MAX_LINES, MAX_TEXT = 40, 300

RELAY = "relay"  # the label for the relay's own faults, next to the Macs' labels
OUTPUTS = ("inbox", "webhook")
KINDS = {
    "new": "NEW",
    "worse": "WORSE, now",
    "still": "STILL",
    "eased": "EASED, now",
    "cleared": "CLEARED, was",
}
CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,95}")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,31}")
SSH_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,127}")


class ConfigError(Exception):
    """The message is printed, so it never carries a configured value."""


class Blind(Exception):
    """The badge was reached but says nothing usable."""

    def __init__(self, code: str, text: str):
        super().__init__(code)
        self.code, self.text = code, text


# --- config ---------------------------------------------------------------------------------


def load_config(path: Path) -> dict:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ConfigError("the file is missing, a symlink, or cannot be opened") from None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ConfigError("it holds a secret: it must be your own file with mode 600")
        try:
            raw = json.loads(handle.read())
        except (ValueError, RecursionError):
            raise ConfigError("it is not valid JSON") from None
    if not isinstance(raw, dict) or set(raw) != CONFIG_KEYS:
        raise ConfigError("it needs exactly these keys: " + ", ".join(sorted(CONFIG_KEYS)))
    for key in ("state_dir", "inbox"):
        _absolute(raw[key], key)
    if not isinstance(raw["to"], str) or not raw["to"].strip() or not raw["to"].isprintable():
        raise ConfigError("`to` must be one line of names")
    _webhook_address(raw["webhook_url"])
    if not isinstance(raw["macs"], list) or not raw["macs"]:
        raise ConfigError("`macs` must list at least one Mac")
    labels = set()
    for mac in raw["macs"]:
        if not isinstance(mac, dict) or not {"label", "badge"} <= set(mac) <= {"label", "badge", "ssh"}:
            raise ConfigError("each Mac needs `label` and `badge`, plus `ssh` when it is not this one")
        if not isinstance(mac["label"], str) or not LABEL.fullmatch(mac["label"]):
            raise ConfigError("a Mac's label must be plain letters, digits, spaces, dots or dashes")
        if mac["label"].lower() in labels | {RELAY}:
            raise ConfigError("two Macs share a label, or one is called relay")
        labels.add(mac["label"].lower())
        _absolute(mac["badge"], "badge")
        if "ssh" in mac and (not isinstance(mac["ssh"], str) or not SSH_HOST.fullmatch(mac["ssh"])):
            raise ConfigError("`ssh` must be a plain host name or alias")
    return raw


def _absolute(value, key: str) -> None:
    if not isinstance(value, str) or not os.path.isabs(value) or not value.isprintable():
        raise ConfigError(f"`{key}` must be an absolute path")


def _webhook_address(url) -> tuple:
    """(host, port, uses TLS). Plain http would put the secret on the network, so only loopback may."""
    try:
        parts = urlsplit(url)
        host, port, tls = parts.hostname, parts.port, parts.scheme == "https"
    except (ValueError, TypeError, AttributeError):
        raise ConfigError("`webhook_url` is not a URL") from None
    if not host or not url.isascii() or not url.isprintable() or " " in url:
        raise ConfigError("`webhook_url` is not a URL")
    if not tls and not (parts.scheme == "http" and host in ("127.0.0.1", "localhost", "::1")):
        raise ConfigError("`webhook_url` must be https")
    return host, port or (443 if tls else 80), tls


# --- reading one Mac ------------------------------------------------------------------------

REMOTE_READER = """echo alert-relay-1
/bin/date +%s
echo $(/usr/sbin/sysctl kern.boottime kern.waketime 2>/dev/null)
p={path}
if [ ! -e "$p" ]; then echo missing
elif [ ! -f "$p" ] || [ ! -r "$p" ]; then echo unreadable
else echo ok; exec /usr/bin/head -c {limit} "$p"
fi
"""


def _awake_since(sysctl_text: str) -> float:
    """When the Mac last booted or woke; 0 when it does not say."""
    return float(max([0] + [int(sec) for sec in re.findall(r"\bsec = (\d{1,12})\b", sysctl_text)]))


def _this_mac_awake_since() -> float:
    try:
        done = subprocess.run(
            ["/usr/sbin/sysctl", "kern.boottime", "kern.waketime"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    return _awake_since(done.stdout.decode("ascii", "replace"))


def read_mac(mac: dict, now: float, hub_awake: float) -> tuple:
    """(status, that Mac's clock, awake since, badge bytes); status is ok, missing, unreadable or unreachable."""
    if "ssh" in mac:
        return _read_over_ssh(mac)
    try:
        fd = os.open(mac["badge"], os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return "missing", now, hub_awake, b""
    except OSError:
        return "unreadable", now, hub_awake, b""
    try:
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return "unreadable", now, hub_awake, b""
            return "ok", now, hub_awake, handle.read(MAX_BADGE_BYTES + 1)
    except OSError:
        return "unreadable", now, hub_awake, b""


def _read_over_ssh(mac: dict) -> tuple:
    nothing = ("unreachable", 0.0, 0.0, b"")
    options = (
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "UpdateHostKeys=no",
        "ConnectTimeout=10",
        "ServerAliveInterval=5",
        "ServerAliveCountMax=2",
        "ControlMaster=no",
        "ControlPath=none",
    )
    argv = [SSH, "-T", *(arg for option in options for arg in ("-o", option)), "--", mac["ssh"], "/bin/sh", "-s"]
    program = REMOTE_READER.format(path=shlex.quote(mac["badge"]), limit=MAX_BADGE_BYTES + 1)
    # Files, not pipes: a helper process that outlives ssh and holds a pipe open cannot stall us.
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(program.encode())
        source.seek(0)
        try:
            child = subprocess.Popen(
                argv, stdin=source, stdout=output, stderr=subprocess.DEVNULL, start_new_session=True
            )
        except OSError:
            return nothing
        try:
            code = child.wait(timeout=SSH_SECONDS)
        except subprocess.TimeoutExpired:
            return nothing
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        output.seek(0)
        # A login shell may print a banner first, so everything before our marker is dropped.
        answer = output.read(MAX_BADGE_BYTES + 65536).partition(b"alert-relay-1\n")[2]
    try:
        clock, awake, status, body = answer.split(b"\n", 3)
        clock, status = float(int(clock)), status.decode("ascii")
    except ValueError:
        return nothing
    if status not in ("ok", "missing", "unreadable") or code == 255 or code < 0:
        return nothing  # 255 is ssh's own failure: the connection dropped part way
    if code:
        status = "unreadable"
    return status, clock, _awake_since(awake.decode("ascii", "replace")), body


def parse_badge(body: bytes) -> tuple:
    """(generated at, {code: (level, text)}, codes held back, whether it was measured), or Blind."""
    try:
        if len(body) > MAX_BADGE_BYTES:
            raise ValueError("too large")
        doc = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        raise Blind("relay_badge_unreadable", "badge-state.json is not a readable JSON document") from None
    unknown = Blind("relay_badge_unknown_schema", "badge-state.json has a shape this relay does not know")
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != BADGE_SCHEMA:
        raise unknown
    alerts = doc.get("alerts")
    if not isinstance(alerts, dict) or alerts.get("state") not in ("measured", "pending_first_run"):
        raise unknown
    try:
        generated = datetime.fromisoformat(doc["generated_at"].replace("Z", "+00:00"))
        if generated.tzinfo is None:
            raise ValueError("no timezone")
        generated_at = generated.timestamp()
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        raise unknown from None
    if alerts["state"] == "pending_first_run":
        return generated_at, {}, set(), False
    active, suppressed = alerts.get("active"), alerts.get("suppressed", [])
    if not all(isinstance(group, list) and all(isinstance(i, dict) for i in group) for group in (active, suppressed)):
        raise unknown
    seen: dict = {}
    for item in active:
        # The badge's own rule: anything that is not a warning turns it red.
        level = WARNING if item.get("severity") == "warning" else CRITICAL
        code = _code(item)
        if level > seen.get(code, (NONE, ""))[0]:
            seen[code] = (level, _one_line(item.get("message")))
    verdict = doc.get("verdict")
    red = alerts.get("badge_on") is True or (isinstance(verdict, dict) and verdict.get("dot") == "red")
    if red and not any(level == CRITICAL for level, _ in seen.values()):
        seen["relay_red_unexplained"] = (CRITICAL, "the badge is red but names no critical alert")
    return generated_at, seen, {_code(item) for item in suppressed}, True


def _code(item: dict) -> str:
    code = item.get("code")
    return code if isinstance(code, str) and CODE.fullmatch(code) else "relay_unnamed_alert"


def _one_line(text) -> str:
    text = text if isinstance(text, str) else ""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"


def observe(mac: dict, memory: dict, now: float, hub_awake: float) -> tuple:
    """(status word, {code: (level, text)}, gone), where gone(code) is True only for proven absence."""
    status, clock, awake, body = read_mac(mac, now, hub_awake)
    if status == "unreachable":
        # Time this Mac spent asleep or off is not time the other one was away.
        since = memory["unreachable_since"] = max(memory["unreachable_since"] or now, hub_awake)
        lasted = now - since
        seen = {}
        if lasted >= UNREACHABLE_AFTER:
            seen["relay_unreachable"] = (CRITICAL, f"no answer over ssh for {int(lasted // 60)} minutes")
        return status, seen, lambda code: False
    memory["unreachable_since"] = None

    def only_reached(code):
        return code == "relay_unreachable"

    just_started = 0 <= clock - awake < STALE_AFTER
    try:
        if status == "missing":
            raise Blind("relay_badge_missing", "badge-state.json is not there")
        if status == "unreadable":
            raise Blind("relay_badge_unreadable", "badge-state.json cannot be read")
        generated_at, seen, held, measured = parse_badge(body)
    except Blind as blind:
        if just_started:
            return "starting", {}, only_reached
        return blind.code[len("relay_badge_") :], {blind.code: (CRITICAL, blind.text)}, only_reached
    age = clock - generated_at
    if age > STALE_AFTER or age < -CLOCK_SKEW:
        if just_started:
            return "starting", {}, only_reached
        text = f"the health check last reported {int(age // 60)} minutes ago"
        if age < 0:
            text = "the health check's last report is dated in the future"
        # Old evidence can still raise an alert. It cannot clear one.
        return "stale", {**seen, "relay_badge_stale": (CRITICAL, text)}, only_reached
    if not measured:
        return "starting", {}, only_reached
    return "ok", seen, lambda code: code not in held


# --- deciding what to say -------------------------------------------------------------------


def step(record: dict, level: int, now: float):
    """Advance one alert's record by one observation; return the kind of news, if any."""
    told = record["told"]
    if level > NONE:
        if record["last_seen"] is None or now - record["last_seen"] >= WARNING_AFTER:
            record["up_since"] = now
        record["last_seen"] = now
    if level >= told:
        record["below_since"] = None
        if level > told and (level == CRITICAL or now - record["up_since"] >= WARNING_AFTER):
            kind = "worse" if told else "new"
        elif level == told == CRITICAL and now - record["told_at"] >= REMIND_EVERY:
            kind = "still"
        else:
            return None
    else:
        if record["below_since"] is None:
            record["below_since"] = now
        if now - record["below_since"] < CLEARED_AFTER:
            return None
        kind = "eased" if level else "cleared"
        record["below_since"] = None
    record.update(told=level, told_at=now)
    return kind


def advance(state: dict, label: str, seen: dict, gone, now: float) -> None:
    """Turn one Mac's observation into news owed to every output."""
    records = state["macs"][label]["alerts"]
    for code in sorted(set(records) | set(seen)):
        if code not in seen and not gone(code):
            continue
        level, text = seen.get(code, (NONE, ""))
        record = records.setdefault(
            code, {"told": NONE, "told_at": None, "up_since": None, "last_seen": None, "below_since": None}
        )
        was = record["told"]
        kind = step(record, level, now)
        if kind:
            _owe(state, label, code, kind, level or was, text, now)
        if record["told"] == NONE and level == NONE and now - record["last_seen"] >= WARNING_AFTER:
            del records[code]


def _owe(state: dict, label: str, code: str, kind: str, level: int, text: str, now: float) -> None:
    event = {"mac": label, "code": code, "kind": kind, "level": level, "text": text, "at": now}
    for output in state["outputs"].values():
        # An output that is down for hours is owed the latest of each kind, not every repeat.
        same = [e for e in output["owed"] if (e["mac"], e["code"], e["kind"]) != (label, code, kind)]
        output["owed"] = same + [dict(event)]


# --- state ----------------------------------------------------------------------------------


def new_state() -> dict:
    return {
        "version": STATE_VERSION,
        "macs": {},
        "outputs": {name: {"owed": [], "failing_since": None} for name in OUTPUTS},
    }


def load_state(path: Path, now: float) -> tuple:
    """(state, whether an unusable one was found). A clock that ran ahead is pulled back to now."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return new_state(), False
    except OSError:
        return new_state(), True

    def when(value):
        if value is None:
            return None
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("time")
        return min(float(value), now)

    try:
        doc, state = json.loads(raw), new_state()
        if doc["version"] != STATE_VERSION:
            raise ValueError("version")
        for label, mac in doc["macs"].items():
            alerts = {}
            for code, record in mac["alerts"].items():
                times = {key: when(record[key]) for key in ("told_at", "up_since", "last_seen", "below_since")}
                if record["told"] not in (NONE, WARNING, CRITICAL) or None in (times["up_since"], times["last_seen"]):
                    raise ValueError("record")
                if record["told"] and times["told_at"] is None:
                    raise ValueError("record")
                alerts[code] = {"told": record["told"], **times}
            state["macs"][label] = {"unreachable_since": when(mac["unreachable_since"]), "alerts": alerts}
        for name in OUTPUTS:
            output = doc["outputs"][name]
            for event in output["owed"]:
                if event["kind"] not in KINDS or event["level"] not in WORD or when(event["at"]) is None:
                    raise ValueError("event")
                if not all(isinstance(event[key], str) for key in ("mac", "code", "text")):
                    raise ValueError("event")
            state["outputs"][name] = {"owed": output["owed"], "failing_since": when(output["failing_since"])}
        return state, False
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return new_state(), True


def write_atomic(path: Path, document: dict) -> None:
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")  # created with mode 600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


# --- the two outputs ------------------------------------------------------------------------


def _by_mac(events: list) -> dict:
    grouped: dict = {}
    for event in events:
        group = grouped.setdefault(event["mac"], {"new": [], "cleared": [], "still_red": []})
        slot = {"new": "new", "worse": "new", "still": "still_red"}.get(event["kind"], "cleared")
        group[slot].append(event["code"])
    return grouped


def _stamp(at: float) -> str:
    return datetime.fromtimestamp(at).strftime("%H:%M %a %d %b")


def entry_text(to: str, events: list, now: float) -> str:
    counts = []
    for mac, group in _by_mac(events).items():
        still = f", {len(group['still_red'])} still red" if group["still_red"] else ""
        counts.append(f"{mac}: {len(group['new'])} new, {len(group['cleared'])} cleared{still}")
    lines = [f"### brainbar-alert-relay -> {to} ({_stamp(now)}) {'; '.join(counts)}"]
    for mac in _by_mac(events):
        for event in events:
            if event["mac"] == mac:
                text = f": {event['text']}" if event["text"] else ""
                what = f"{KINDS[event['kind']]} {WORD[event['level']]} {event['code']}{text}"
                lines.append(f"- {mac}: {what} ({_stamp(event['at'])})")
    return "\n" + "\n".join(lines) + "\n"


def open_inbox(path: str) -> int:
    """Open and lock the text file. It is never created: a missing one is a wrong path."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        deadline = time.monotonic() + INBOX_LOCK_SECONDS
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
    except BaseException:
        os.close(fd)
        raise


def send_inbox(cfg: dict, events: list, now: float) -> None:
    data = entry_text(cfg["to"], events, now).encode("utf-8")
    fd = open_inbox(cfg["inbox"])
    try:
        if os.write(fd, data) != len(data):
            raise OSError("short write")
        os.fsync(fd)
        # A sync tool that swapped the file while we wrote would have thrown our entry away.
        if not os.path.samestat(os.fstat(fd), os.stat(cfg["inbox"])):
            raise OSError("the file was replaced")
    finally:
        os.close(fd)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A followed redirect turns the POST into a GET that answers 200: a false success."""

    def redirect_request(self, *args, **kwargs):
        return None


def send_webhook(cfg: dict, events: list, now: float) -> None:
    macs = [
        {"mac": mac, **group, "counts": {slot: len(codes) for slot, codes in group.items()}}
        for mac, group in _by_mac(events).items()
    ]
    request = urllib.request.Request(
        cfg["webhook_url"],
        data=json.dumps({"macs": macs}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "brainbar-alert-relay/1"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    with opener.open(request, timeout=WEBHOOK_SECONDS):
        pass  # anything but a 2xx answer has already raised


SENDERS = {"inbox": send_inbox, "webhook": send_webhook}


def _reason(error: BaseException) -> str:
    """Name a failure without its message: urllib's messages can carry the URL."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
        error = error.reason
    return type(error).__name__


# --- one pass -------------------------------------------------------------------------------


def run_pass(cfg: dict, now: float) -> int:
    state_dir = Path(cfg["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(state_dir / "lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("alert relay: another pass is running")
            return 0
        return _locked_pass(cfg, state_dir, now)


def _locked_pass(cfg: dict, state_dir: Path, now: float) -> int:
    path = state_dir / "state.json"
    state, lost = load_state(path, now)
    if lost:
        _complain("the state file was unusable; starting again, so current alerts are repeated")
        try:
            os.replace(path, state_dir / "state.json.broken")
        except OSError:
            pass  # the save below reports a directory that cannot be written
    labels = [mac["label"] for mac in cfg["macs"]] + [RELAY]
    state["macs"] = {label: state["macs"].get(label, {"unreachable_since": None, "alerts": {}}) for label in labels}
    hub_awake = _this_mac_awake_since()
    hub_awake = hub_awake if hub_awake <= now else 0.0

    macs = {}
    for mac in cfg["macs"]:
        label = mac["label"]
        status, seen, gone = observe(mac, state["macs"][label], now, hub_awake)
        advance(state, label, seen, gone, now)
        levels = [level for level, _ in seen.values()]
        macs[label] = {"status": status, "critical": levels.count(CRITICAL), "warning": levels.count(WARNING)}

    own = {}
    if lost:
        own["relay_state_lost"] = (CRITICAL, "the relay lost its memory; news it still owed may be missing")
    for name, output in state["outputs"].items():
        if output["failing_since"] is not None and now - max(output["failing_since"], hub_awake) >= UNREACHABLE_AFTER:
            own[f"relay_{name}_failing"] = (CRITICAL, f"the relay cannot deliver to its {name}")
    advance(state, RELAY, own, lambda code: True, now)

    failed = False
    try:
        write_atomic(path, state)
    except OSError as error:
        failed = True
        _complain(f"cannot save its state ({_reason(error)})")
        # Without memory every pass would repeat itself. Speak on one pass in each half hour instead.
        if now % CLEARED_AFTER >= PASS_INTERVAL:
            return 1
        _owe(state, RELAY, "relay_state_unwritable", "new", CRITICAL, "the relay cannot save its state", now)

    outputs = {}
    for name, output in state["outputs"].items():
        error_name = None
        if output["owed"]:
            # Critical first; anything past the limit goes out on the next pass.
            batch = sorted(output["owed"], key=lambda event: -event["level"])[:MAX_LINES]
            try:
                SENDERS[name](cfg, batch, now)
                output["owed"] = [event for event in output["owed"] if event not in batch]
                output["failing_since"] = None
            except Exception as error:  # one output's fault must never stop the other
                failed, error_name = True, _reason(error)
                output["failing_since"] = output["failing_since"] or now
                _complain(f"{name} failed ({error_name}); will retry")
            try:
                write_atomic(path, state)
            except OSError:
                failed = True
        outputs[name] = {
            "owed": len(output["owed"]),
            "failing_since": _utc(output["failing_since"]),
            "error": error_name,
        }
    try:
        write_atomic(
            state_dir / "heartbeat.json", {"version": 1, "pass_at": _utc(now), "macs": macs, "outputs": outputs}
        )
    except OSError:
        failed = True
    return int(failed)


def _utc(at):
    return None if at is None else datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="seconds")


def _complain(text: str) -> None:
    print(f"alert relay: {text}", file=sys.stderr)


# --- commands for the person installing it --------------------------------------------------


def install_check(cfg: dict, now: float) -> int:
    """Check every part and send nothing."""
    parts, good = ["config ok"], True

    def report(name, problem, detail=""):
        nonlocal good
        good = good and not problem
        parts.append(f"{name} FAILED ({problem})" if problem else f"{name} ok{detail}")

    state_dir = Path(cfg["state_dir"])
    try:
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryFile(dir=state_dir):
            pass
        report("state", "unusable state file" if load_state(state_dir / "state.json", now)[1] else None)
    except OSError as error:
        report("state", _reason(error))
    hub_awake = _this_mac_awake_since()
    for mac in cfg["macs"]:
        status, seen, _ = observe(mac, {"unreachable_since": None}, now, hub_awake)
        levels = [level for level, _ in seen.values()]
        detail = f" ({levels.count(CRITICAL)} critical, {levels.count(WARNING)} warning)"
        report(mac["label"], None if status == "ok" else status, detail)
    try:
        os.close(open_inbox(cfg["inbox"]))
        report("inbox", None)
    except OSError as error:
        report("inbox", _reason(error))
    host, port, tls = _webhook_address(cfg["webhook_url"])
    try:
        with socket.create_connection((host, port), timeout=WEBHOOK_SECONDS) as plain:
            if tls:
                with ssl.create_default_context().wrap_socket(plain, server_hostname=host):
                    pass
        report("webhook", None, " (its server answers; --test proves delivery)")
    except OSError as error:
        report("webhook", _reason(error))
    print("; ".join(parts))
    return int(not good)


def send_test(cfg: dict, now: float) -> int:
    """Send one entry marked TEST to both outputs; touch no state."""
    event = {"mac": "TEST", "code": "relay_test", "kind": "new", "level": WARNING, "at": now}
    event["text"] = "this is a test of the relay, nothing is wrong"
    parts, good = [], True
    for name in OUTPUTS:
        try:
            SENDERS[name](cfg, [event], now)
            parts.append(f"{name} ok")
        except Exception as error:  # report both outputs whatever the first one does
            good = False
            parts.append(f"{name} FAILED ({_reason(error)})")
    print("TEST: " + "; ".join(parts))
    return int(not good)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG).expanduser())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install-check", action="store_true", help="check every part in one line; sends nothing")
    mode.add_argument("--test", action="store_true", help="send one entry marked TEST to both outputs")
    args = parser.parse_args(argv)
    os.umask(0o077)
    signal.alarm(PASS_SECONDS)
    try:
        cfg = load_config(args.config)
        command = install_check if args.install_check else send_test if args.test else run_pass
        return command(cfg, time.time())
    except ConfigError as error:
        _complain(f"config refused: {error}")
        return 2
    except Exception as error:  # a traceback could print the webhook URL
        where = traceback.extract_tb(error.__traceback__)[-1]
        _complain(f"pass failed: {type(error).__name__} at line {where.lineno}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
