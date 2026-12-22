"""Sequential BrainBar latency probe. JSON on stdout, progress and table on stderr."""

import argparse
import json
import math
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

BRIDGE = "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
QUESTIONS = json.loads(Path(__file__).with_name("search_latency_questions.json").read_text())
MIN_HEADLINE = 20  # Below this, nearest-rank p95 always selects the maximum.
REASONS = {
    "empty_results",
    "helper_busy",
    "budget_exceeded",
    "helper_updating",
    "helper_error",
    "not_ready",
    "helper_not_eligible",
}


def stats(values):
    ordered = sorted(values)
    n = len(ordered)
    return {"n": n, "p50": ordered[math.ceil(n * 0.5) - 1], "p95": ordered[math.ceil(n * 0.95) - 1], "max": ordered[-1]}


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["route"], {})
        for key, value in row["ms"].items():
            group.setdefault(key, []).append(value)
    return {route: {key: stats(values) for key, values in group.items()} for route, group in groups.items()}


def probe(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=1, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def snapshot():
    idle = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', probe("/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "4"))
    return {
        "idle_s": int(idle[1]) / 1e9 if idle else None,
        "idle_reason": None if idle else "IOHIDSystem unavailable",
        "device": None,
        "device_reason": "active embedder device unavailable over MCP",
    }


def classify(reply):
    result = reply.get("result", {})
    if "error" in reply or result.get("isError") or not result:
        return "error", False, {}
    meta = result.get("_meta", {})
    data = result.get("structuredContent", {})
    empty = (
        data.get("total") == 0
        or data.get("results") == []
        or any(" - 0 of 0 shown" in item.get("text", "") for item in result.get("content", []))
    )
    if meta.get("s") == "l":
        reason = meta.get("why")
        route = reason if reason in REASONS else "other_local"
    elif meta.get("s") != "h":
        route = "unknown"
    elif data.get("search_mode") == "fts_fallback" or data.get("degraded"):
        reason = data.get("fallback_reason", "").partition(":")[0]
        route = reason if reason in {"embed_busy", "embed_timeout", "embed_error"} else "embed_fallback"
    elif data.get("kg_degraded"):
        reason = data.get("kg_degrade_reason")
        route = "kg_" + reason if reason in {"embedding_or_model", "sqlite_vec_knn"} else "kg_degraded"
    else:
        route = "helper_empty" if empty else "helper"
    stages = {
        k: v
        for k, v in meta.get("ms", {}).items()
        if len(k) == 1 and k in "wekvfrhgplutco" and type(v) in (int, float) and math.isfinite(v) and v >= 0
    }
    return route, empty, stages


def alarm(*_):
    raise TimeoutError


def run(passes, timeout, limit, command):
    rows = []
    report = {
        "start": snapshot(),
        "chip": probe("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string") or None,
        "chunks": None,
        "chunks_reason": "initialize has no chunk count; stats opens a writable store",
        "version": None,
        "sha": None,
        "partial": True,
        "rows": rows,
        "planned": passes * len(QUESTIONS),
    }
    deadline = time.monotonic() + limit
    previous = signal.signal(signal.SIGALRM, alarm)
    child = None

    def send(method, params, seq=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if seq is not None:
            msg["id"] = seq
        child.stdin.write(json.dumps(msg) + "\n")
        child.stdin.flush()

    def call(seq, method, params):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        signal.setitimer(signal.ITIMER_REAL, min(timeout, remaining))
        try:
            send(method, params, seq)
            for line in child.stdout:
                msg = json.loads(line)
                if msg.get("id") == seq:
                    return msg
            raise EOFError
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    current = None
    try:
        child = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        init = call(
            0,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "latency-bench", "version": "1"},
            },
        )
        info = init["result"]["serverInfo"]
        report.update(version=info.get("version"), sha=info.get("gitCommit") or info.get("buildSHA"))
        send("notifications/initialized", {})
        for seq in range(1, report["planned"] + 1):
            question = QUESTIONS[(seq - 1) % len(QUESTIONS)]
            current = question["id"]
            print(seq, current, file=sys.stderr, flush=True)
            params = {
                "name": "brain_search",
                "_meta": {"brainlayer/timing": True},
                "arguments": {k: v for k, v in question.items() if k != "id"},
            }
            start = time.monotonic()
            reply = call(seq, "tools/call", params)
            elapsed = round((time.monotonic() - start) * 1000, 3)
            route, empty, ms = classify(reply)
            cached = ms.pop("c", 0) == 1 if "h" in ms or "c" in ms else None
            overlap = ms.pop("o", 0) == 1
            if route == "helper":
                if cached is None:
                    route = "helper_unknown_cache"
                elif cached:
                    route = "helper_cached"
            rows.append(
                {
                    "id": current,
                    "route": route,
                    "empty": empty,
                    "cached": cached,
                    "overlap": overlap,
                    "ms": {"e2e": elapsed, **ms},
                }
            )
        report["partial"] = False
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError) as exc:
        report.update(stop=type(exc).__name__, stopped_at=current)
    finally:
        signal.signal(signal.SIGALRM, previous)
        if child:
            child.terminate()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdin.close()
            child.stdout.close()
    report.update(
        end=snapshot(),
        first=rows[0] if rows else None,
        summary=summarize(rows[1:]),
        errors=sum(row["route"] == "error" for row in rows) + int(report["partial"]),
        empty=sum(row["empty"] for row in rows),
        stages="available" if any("t" in row["ms"] for row in rows) else "unavailable",
    )
    report["headline"] = headline(report["summary"])
    return report


def headline(summary):
    def count(route):
        return summary.get(route, {}).get("e2e", {}).get("n", 0)

    n = count("helper")
    return {
        "status": "available" if n >= MIN_HEADLINE else "too few uncached answers",
        "uncached": n,
        "cached": count("helper_cached"),
        "unknown_cache": count("helper_unknown_cache"),
        "minimum": MIN_HEADLINE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--limit", type=float, default=1800)
    args = parser.parse_args()
    if args.passes < 1 or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.limit)):
        parser.error("positive passes and finite positive seconds required")
    report = run(args.passes, args.timeout, args.limit, [BRIDGE])
    print(json.dumps(report))
    head = report["headline"]
    print(
        f"Headline: {head['status']} (uncached {head['uncached']}, minimum {head['minimum']}, "
        f"cached {head['cached']}, unknown cache {head['unknown_cache']})",
        file=sys.stderr,
    )
    print("post-first route   n   p50   p95   max (ms)", file=sys.stderr)
    for route, group in report["summary"].items():
        if route == "helper" and head["uncached"] < MIN_HEADLINE:
            continue
        print(route, *(group["e2e"][key] for key in ("n", "p50", "p95", "max")), file=sys.stderr)
    print(
        "stages",
        report["stages"],
        "partial",
        report["partial"],
        "errors",
        report["errors"],
        "empty",
        report["empty"],
        file=sys.stderr,
    )
    return int(report["partial"])


if __name__ == "__main__":
    sys.exit(main())
