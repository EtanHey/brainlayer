"""Sequential BrainBar latency probe. JSON on stdout, progress and table on stderr."""

import argparse
import hashlib
import json
import math
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BRIDGE = "/opt/homebrew/opt/brainlayer/bin/brainlayer-mcp-stdio-bridge"
WORKLOAD = Path(__file__).with_name("search_latency_questions.json").read_bytes()
QUESTIONS = json.loads(WORKLOAD)
MIN_HEADLINE = 20  # Below this, nearest-rank p95 always selects the maximum.
_EMPTY_ENVELOPE = re.compile(r'## Search results for ".*" - 0 of 0 shown\n\nNo results found\.')
REASONS = {
    "empty_results",
    "helper_busy",
    "budget_exceeded",
    "helper_updating",
    "helper_error",
    "not_ready",
    "helper_not_eligible",
}


# Installed 1.6.31, 2026-12-23, Apple M4 Max. Keep this distinct from
# the socket-only sprint_gate corpus and its separately attested thresholds.
BASELINE_SHA = "572a4297cb5b2c63e97f55e930f5288e2a21c08b"
BASELINE_WORKLOAD = "dabbee4ea6adbfa0683e09f08448685c0161a50d2dd9ce4c84261192cd866f54"
BASELINE_P50_MS = 3268.876
BASELINE_P95_MS = 3522.567
BASELINE_LOCAL_ANSWERS = {"n06", "t01", "t04"}
ABSENT_TAG_CONTROLS = {"x01", "x02", "x03", "x04", "x05", "x06"}
REQUIRED = "wekvfrhgput"
# Every letter a reply may carry. A dropped one breaks the sum check on t.
STAGES = REQUIRED + "lcosqnx"
FLAT_STATES = ("load", "reuse", "fallback")


def stats(values):
    ordered = sorted(values)
    n = len(ordered)
    return {"n": n, "p50": ordered[math.ceil(n * 0.5) - 1], "p95": ordered[math.ceil(n * 0.95) - 1], "max": ordered[-1]}


def stage_summary(rows):
    samples = {}
    for row in rows:
        for key, value in row["ms"].items():
            samples.setdefault(key, []).append(value)
    return {key: stats(values) for key, values in samples.items()}


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["route"], []).append(row)
    return {route: stage_summary(group) for route, group in groups.items()}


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
        "device_reason": "snapshot has no encoder; see individual request observations",
    }


def classify(reply):
    result = reply.get("result") or {}
    meta = result.get("_meta") or {}
    data = result.get("structuredContent") or {}
    content = result.get("content", [])
    text = content[0].get("text", "").strip() if len(content) == 1 else ""
    empty = (
        data.get("total") == 0
        or data.get("results") == []
        or text == "No results found."
        or _EMPTY_ENVELOPE.fullmatch(text) is not None
        # Count legacy one-line local misses, but never certify them as controls.
        or (
            not data
            and meta.get("s") == "l"
            and meta.get("why") == "empty_results"
            and re.fullmatch(r"[^\r\n]+ - 0 of 0 shown", text) is not None
        )
        or (
            (not data or "results" in data)
            and not any(item.get("text", "").strip() for item in content)
            and "error" not in reply
            and not result.get("isError")
        )
    )
    if "error" in reply or result.get("isError") or not result:
        route = "error"
    elif meta.get("s") == "l":
        reason = meta.get("why")
        route = reason if reason in REASONS else "other_local"
    elif meta.get("s") != "h" or "why" in meta:
        route = "unknown"
    elif data.get("search_mode") == "fts_fallback" or data.get("fallback_reason"):
        reason = data.get("fallback_reason", "").partition(":")[0]
        route = reason if reason in {"embed_busy", "embed_timeout", "embed_error"} else "embed_fallback"
    elif data.get("session_enrichment_degraded"):
        route = "session_enrichment_degraded"
    elif data.get("degraded"):
        route = "embed_fallback"
    elif data.get("kg_degraded") or data.get("kg_degrade_reason"):
        reason = data.get("kg_degrade_reason")
        route = "kg_" + reason if reason in {"embedding_or_model", "sqlite_vec_knn"} else "kg_degraded"
    elif "x" in meta:
        route = "fts_interrupted"
    else:
        route = "helper_empty" if empty else "helper"
    stages = {
        k: v
        for k, v in meta.get("ms", {}).items()
        if len(k) == 1 and k in STAGES and type(v) in (int, float) and math.isfinite(v) and v >= 0
    }
    return route, empty, stages


def answer_count(result, question_id):
    """Keep only counts. None means that the reply does not prove an answer either way."""
    data = result.get("structuredContent")
    if data is not None:
        hits = data.get("results")
        if (
            isinstance(hits, list)
            and type(data.get("total")) is int
            and data["total"] == len(hits)
            and all(
                isinstance(hit, dict) and isinstance(hit.get("chunk_id"), str) and hit["chunk_id"].strip()
                for hit in hits
            )
        ):
            return len(hits)
        return None

    # Local fallback uses TextFormatter and has no structured results. Require
    # the entire empty response, never a substring of a snippet or error notice.
    content = result.get("content", [])
    if len(content) != 1 or content[0].get("type") != "text":
        return None
    text = content[0].get("text", "")
    if _EMPTY_ENVELOPE.fullmatch(text):
        return 0
    if result.get("_meta", {}).get("s") == "l":
        header = re.match(r'^## ".*" (\d+)/(\d+)\n', text)
        if header and header[1] == header[2] and int(header[1]) == len(re.findall(r"(?m)^- ID: .+", text)):
            return int(header[1]) or None

    # File timeline merges recall into a text block. Only the recall header
    # can signal a miss. A related result can itself quote the empty message.
    if question_id == "c07" and result.get("_meta", {}).get("s") == "h":
        if not text.startswith(
            ("## File Timeline: ", "No interactions found for ", "## Recall: ", "No recall data found for ")
        ):
            return None
        if "\n### Related Knowledge\n" not in text and re.search(
            r"(?m)^(?:No recall data found for '.*'|No related notes found)\.$", text
        ):
            return 0
        header, _, related = text.partition("\n### Related Knowledge\n")
        if re.search(r"(?m)^## Recall: .+", header) and related.startswith("- "):
            return len(re.findall(r"(?m)^- \S", related)) or None
    return None


def measurement(question_id, reply, elapsed):
    route, empty, ms = classify(reply)
    result = reply.get("result") or {}
    meta = result.get("_meta") or {}
    data = result.get("structuredContent") or {}
    count = answer_count(result, question_id)
    empty = empty or count == 0
    cache_flag = ms.pop("c", None)
    cached = None
    if "c" not in meta.get("ms", {}) and "h" in ms:
        cached = False
    elif cache_flag == 1:
        cached = True
    if route == "helper":
        if empty:
            route = "helper_empty"
        elif cached is None:
            route = "helper_unknown_cache"
        elif cached:
            route = "helper_cached"

    ms.pop("o", None)
    local = meta.get("s") == "l"
    device = meta.get("d") if meta.get("d") in ("cpu", "mps") else None
    presence = meta.get("i") if meta.get("i") in ("present", "away") else None
    retry = meta.get("b") if type(meta.get("b")) is int and meta["b"] in (0, 1) else None
    # This route field is separate from ms.f, the full-text duration.
    flat = meta.get("f") if meta.get("f") in FLAT_STATES else "unknown"
    overlap = "o" in meta.get("ms", {})
    interrupted = "x" in meta
    observed = (
        cached is False
        and not overlap
        and not interrupted
        and device is not None
        and presence is not None
        and retry is not None
        and set(REQUIRED) <= ms.keys()
        and ("l" in ms) == local
        and math.isclose(sum(v for k, v in ms.items() if k != "t"), ms["t"], abs_tol=0.001)
    )
    # A control is successful only after a completed helper search AND the
    # router's local confirmation. A blank response or a failed stage is not proof.
    control = question_id in ABSENT_TAG_CONTROLS
    confirmed_local = route == "empty_results" and "structuredContent" not in result
    if control:
        outcome = "expected_empty" if confirmed_local and count == 0 and observed else "invalid_control"
        if route == "helper" and count:
            route = "control_hit"
    elif empty:
        outcome = "unexpected_empty"
    elif confirmed_local and count:
        outcome = "local_answer"
    elif (
        route == "helper"
        and count
        and (
            data.get("search_mode") == "hybrid"
            or ("search_mode" not in data and data.get("entity"))
            or (question_id == "c07" and not data)
        )
    ):
        outcome = "helper_answer"
    else:
        outcome = "unverified"

    return {
        "id": question_id,
        "route": route,
        "outcome": outcome,
        "results": count,
        "empty": empty,
        "cached": cached,
        "overlap": overlap,
        "device": device,
        "presence": presence,
        "retry": retry,
        "flat": flat,
        "fts_interrupted": interrupted,
        "observed": observed,
        "ms": {"e2e": elapsed, **ms},
    }


def alarm(*_):
    raise TimeoutError


def run(passes, timeout, limit, command):
    rows = []
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "workload_sha256": hashlib.sha256(WORKLOAD).hexdigest(),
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
        nonlocal attempted
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        signal.setitimer(signal.ITIMER_REAL, min(timeout, remaining))
        try:
            if method == "tools/call":
                attempted = seq
            send(method, params, seq)
            for line in child.stdout:
                msg = json.loads(line)
                if msg.get("id") == seq:
                    return msg
            raise EOFError
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    current = None
    attempted = 0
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
            rows.append(measurement(current, reply, elapsed))
        report["partial"] = False
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        report.update(stop=type(exc).__name__, stopped_at=current)
        if attempted > len(rows):
            report["failed_attempt"] = {
                "id": current,
                "route": "timeout" if isinstance(exc, TimeoutError) else "error",
                "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
            }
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
    outcomes = Counter(row["outcome"] for row in rows)
    routes = Counter(row["route"] for row in rows)
    flat = Counter(row["flat"] for row in rows)
    if "failed_attempt" in report:
        routes[report["failed_attempt"]["route"]] += 1
        flat["unknown"] += 1
        if current in ABSENT_TAG_CONTROLS:
            outcomes["invalid_control"] += 1
    report.update(
        end=snapshot(),
        expected_empty=outcomes["expected_empty"],
        invalid_controls=outcomes["invalid_control"],
        unexpected_empty=outcomes["unexpected_empty"],
        local_answers=outcomes["local_answer"],
        missing_observations={
            key: attempted - sum(r[key] is not None for r in rows) for key in ("device", "presence", "retry")
        },
        ended_at=datetime.now(timezone.utc).isoformat(),
        attempted=attempted,
        unattempted=report["planned"] - attempted,
        routes=dict(routes),
        flat_counts={state: flat[state] for state in (*FLAT_STATES, "unknown")},
        all=stage_summary(rows),
        first=rows[0] if rows else None,
        summary=summarize(rows[1:]),
        errors=sum(row["route"] == "error" for row in rows) + int(report["partial"]),
        empty=sum(row["empty"] for row in rows),
        stages="available" if any("t" in row["ms"] for row in rows) else "unavailable",
    )
    report["missing_stages"] = {key: attempted - report["all"].get(key, {}).get("n", 0) for key in REQUIRED}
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


def ratchet(report, expected_sha):
    """Evaluate the live pass only. Never accept a saved report as CLI input."""
    rows = report["rows"]
    problems = []
    if report["workload_sha256"] != BASELINE_WORKLOAD or QUESTIONS != json.loads(WORKLOAD):
        problems.append("workload changed")
    if report["partial"] or len(rows) != 50 or [r["id"] for r in rows] != [q["id"] for q in QUESTIONS]:
        problems.append("incomplete or reordered run")
    if report["chip"] != "Apple M4 Max":
        problems.append("different or unknown chip")
    if not re.fullmatch("[a-f0-9]{40}", expected_sha) or report["sha"] != expected_sha or not report["version"]:
        problems.append("unverified server build")
    if any((report[end]["idle_s"] or 0) < 600 for end in ("start", "end")):
        problems.append("idle state differs or is unavailable")
    if any(not row["observed"] or row["presence"] != "away" for row in rows):
        problems.append("incomplete or incomparable stage, cache, device, presence or retry evidence")
    if any(row.get("flat") == "fallback" for row in rows):
        problems.append("native binary fallback during flat scan comparison")
    if report["expected_empty"] != len(ABSENT_TAG_CONTROLS):
        problems.append("need six verified absent-tag misses")

    # The first request and nine historical local routes are never in this
    # comparison, even if a later version recovers the three real answers.
    positives = [row for row in rows if row["id"] not in ABSENT_TAG_CONTROLS]
    failed = [row for row in positives if row["outcome"] != "helper_answer"]
    if any(row["id"] not in BASELINE_LOCAL_ANSWERS or row["outcome"] != "local_answer" for row in failed):
        problems.append("missing, failed or newly degraded answer")
    cohort = [row for row in positives[1:] if row["id"] not in BASELINE_LOCAL_ANSWERS]
    matched = [row["ms"]["e2e"] for row in cohort if row["outcome"] == "helper_answer"]
    metric = stats(matched) if len(matched) == 40 else None
    if not metric:
        problems.append("incomplete baseline cohort")

    comparison = "INCOMPARABLE"
    health = "RED"
    if not problems:
        health = "DEGRADED" if failed else "GREEN"
        comparison = "GREEN" if metric["p50"] <= BASELINE_P50_MS and metric["p95"] <= BASELINE_P95_MS else "RED"
        if failed:
            problems.append("nonempty local answers after helper misses")
        if comparison == "RED":
            problems.append("matched p50 or p95 above main")
    # Older bridges can still support the original latency comparison. Never
    # attribute it to the flat scan without positive evidence for every call.
    flat_verified = all(row.get("flat") in ("load", "reuse") for row in rows)
    return {
        "name": "M4 bridge search p50/p95",
        "status": "RED" if problems else "GREEN",
        "comparison": comparison,
        "flat_comparison": comparison if flat_verified else "INCOMPARABLE",
        "health": health,
        "method": "installed stdio bridge, nearest rank ms",
        "problems": problems,
        "baseline": {"sha": BASELINE_SHA, "n": 40, "p50": BASELINE_P50_MS, "p95": BASELINE_P95_MS},
        "matched": metric,
        "headline": report["summary"].get("helper", {}).get("e2e"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--limit", type=float, default=1800)
    parser.add_argument("--ratchet", metavar="INSTALLED_SHA", help="require a comparable, healthy M4 pass")
    args = parser.parse_args()
    if args.ratchet is not None and args.passes != 1:
        parser.error("the ratchet measures exactly one pass")
    if args.passes < 1 or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.limit)):
        parser.error("positive passes and finite positive seconds required")
    report = run(args.passes, args.timeout, args.limit, [BRIDGE])
    if args.ratchet is not None:
        report["ratchet"] = ratchet(report, args.ratchet)
        print(json.dumps(report["ratchet"]), file=sys.stderr)
    print(json.dumps(report))
    if "flat_counts" in report:
        print("Binary scan", json.dumps(report["flat_counts"]), file=sys.stderr)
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
        "verified controls",
        report.get("expected_empty", 0),
        "invalid controls",
        report.get("invalid_controls", 0),
        "local answers",
        report.get("local_answers", 0),
        file=sys.stderr,
    )
    return int(report["partial"] or report.get("ratchet", {}).get("status") == "RED")


if __name__ == "__main__":
    sys.exit(main())
