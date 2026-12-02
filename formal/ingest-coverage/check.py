#!/usr/bin/env python3
"""Run every IngestCoverage case through TLC and compare it with its expectation.

Exit 0: every case matched. 1: a case did not, a config is stale, or (--require-sync) a covered
source changed. 2: incomplete (no TLC, a crash, an unparseable result).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SPEC = "IngestCoverage"
BOUNDS = {
    "AmberT": 2,
    "RedT": 4,
    "UnknownAmber": 3,
    "Recovery": 2,
    "SleepGap": 3,
    "WakeGrace": 5,
    "AlertRed": 2,
    "Cap": 8,
}  # ordering-preserving: Amber < Red < WakeGrace, SleepGap = 3 ticks
HEARTBEAT = ("none", "dead", "stuck", "blind_stale", "blind_unreadable", "partial", "rewrite")
EIGHT = (
    "none",
    "dead",
    "stuck",
    "lag",
    "coverage",
    "dbfail",
    "blind_stale",
    "blind_unreadable",
    "partial",
    "rootgone",
    "rewrite",
)
THREE = ("IngestFailureLeavesGreen", "SleepIsNotFailure", "StallAcrossWakeStillCounts", "StallClockIsTruthful")


def case(
    name, kind, why, *, rule="real", mut="none", clock="confirmed", n=2, faults=HEARTBEAT, inv=THREE, expect="pass"
):
    return {
        "name": name,
        "kind": kind,
        "why": why,
        "rule": rule,
        "mut": mut,
        "clock": clock,
        "n": n,
        "faults": list(faults),
        "invariants": list(inv),
        "expect": expect,
    }


CASES = [
    case(
        "real-unfinished-poll",
        "guarantee",
        "Activity-only samples preserve the heartbeat and go red when a known work clock expires",
        faults=("none", "activity"),
        inv=("ActivityDoesNotRefreshHeartbeat", "IncompletePollReachesRed"),
    ),
    case(
        "mut-unfinished-poll",
        "mutation",
        "Allow activity alone to renew the heartbeat",
        mut="activity_masks_completion",
        faults=("none", "activity"),
        inv=("ActivityDoesNotRefreshHeartbeat",),
        expect="ActivityDoesNotRefreshHeartbeat",
    ),
    case(
        "finding-real-growth",
        "guarantee",
        "High-volume unknown format leaves green after 30 minutes",
        faults=("none", "growth"),
        n=7,
    ),
    case(
        "before-fix-growth",
        "history",
        "Without the growth detector, unknown records stay green",
        faults=("none", "growth"),
        mut="no_growth",
        n=7,
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    *[
        case(
            f"real-{s}",
            "guarantee",
            f"Today's code: a {s} stall leaves green within 2 ticks and stays non-green until progress",
            faults=("none", s),
        )
        for s in EIGHT[1:]
    ],
    case(
        "real-catchup",
        "guarantee",
        "WATCHER-CATCHUP: a shrinking lag is progress: amber at most, never red, and every stall rule still holds",
        faults=("none", "catchup"),
        inv=(*THREE, "CatchUpIsNeverRed", "CatchUpReadIsAmber"),
    ),
    case(
        "real-catchup-then-lag",
        "guarantee",
        "WATCHER-CATCHUP: a lag that stops shrinking still leaves green within 2 ticks, stays non-green, reaches red",
        faults=("none", "catchup", "lag"),
        inv=(*THREE, "StallReachesRed", "CatchUpReadIsAmber"),
    ),
    case(
        "before-fix-catchup",
        "history",
        "Before WATCHER-CATCHUP a shrinking lag was offset_lag: red on the AlertRed-th check while it drained",
        mut="catchup_lag",
        faults=("none", "catchup"),
        inv=("CatchUpIsNeverRed",),
        expect="CatchUpIsNeverRed",
    ),
    case(
        "real-fakecatch",
        "guarantee",
        "#1827 r1: catching_up labels between stall checks (no real progress) hold the count; a stall still reaches red",
        faults=("none", "lag", "fakecatch"),
        inv=(*THREE, "StallReachesRed", "CatchUpReadIsAmber"),
    ),
    case(
        "mut-no-stepdown",
        "mutation",
        "Drop the measured catch-up step-down: red holds on a fresh catch-up read (CatchUpReadIsAmber catches it)",
        mut="no_stepdown",
        faults=("none", "lag", "catchup"),
        inv=("CatchUpReadIsAmber",),
        expect="CatchUpReadIsAmber",
    ),
    case(
        "before-fix-fakecatch",
        "history",
        "0730dd20's verdict (Mut catch_resets): a catching_up label reset the count, so a flickering stall never went red",
        mut="catch_resets",
        faults=("none", "lag", "fakecatch"),
        inv=("StallReachesRed",),
        expect="StallReachesRed",
    ),
    case(
        "real-heartbeat-mix",
        "guarantee",
        "Any mix of the heartbeat shapes (dead, stuck, blind, detected rewrite) still leaves green within 2 ticks",
    ),
    case(
        "real-unconfirmed-clock",
        "guarantee",
        "Without a boot-session clock, wake grace delays the bound to 7 ticks; a stall still never stays green",
        clock="unconfirmed",
        n=7,
        inv=("IngestFailureLeavesGreen", "StallAcrossWakeStillCounts", "StallClockIsTruthful"),
    ),
    *[
        case(
            f"real-unconfirmed-{s}",
            "guarantee",
            f"Without a boot-session clock a {s} stall still leaves green within 2 ticks (the alert has no clock)",
            clock="unconfirmed",
            faults=("none", s),
            inv=("IngestFailureLeavesGreen", "StallAcrossWakeStillCounts", "StallClockIsTruthful"),
        )
        for s in ("lag", "coverage", "dbfail", "rootgone")
    ],
    case(
        "real-bound-tight",
        "bound",
        "N = 2 is tight for the heartbeat shapes: with N = 1 TLC finds a green tick",
        n=1,
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "real-bound-tight-alert",
        "bound",
        "N = 2 is tight for the debounced alerts: with N = 1 a coverage stall is still green on its 2nd tick",
        n=1,
        faults=("none", "coverage"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "finding-real-flapping",
        "finding",
        "FINDING (open): a watcher that dies, polls once with failing writes, and dies again reads green while stalled",
        faults=("none", "dead", "coverage"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "finding-real-drift",
        "finding",
        "FINDING (open): records in a shape no parser takes publish no watcher signal and stay green",
        faults=("none", "drift"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "finding-real-rewrite-lossy",
        "finding",
        "FINDING (open): a same-length edit past the 4 KiB head digest is invisible to the #732 fingerprint; "
        "the edited records are never ingested and the stall codes cannot see it either, so it stays green",
        faults=("none", "rewrite_lossy"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "finding-unconfirmed-short-sleep",
        "finding",
        "FINDING (minor): unconfirmed clock, a 10-15 min lid close, monitor reads before the first poll: amber",
        clock="unconfirmed",
        n=7,
        faults=("none",),
        inv=("SleepIsNotFailure",),
        expect="SleepIsNotFailure",
    ),
    *[
        case(
            f"before-fix-{s}",
            "history",
            f"#1780's finding: a verdict that reads only the heartbeat keeps a {s} stall green forever",
            rule="heartbeat",
            faults=("none", s),
            inv=("IngestFailureLeavesGreen",),
            expect="IngestFailureLeavesGreen",
        )
        for s in ("lag", "coverage", "dbfail", "rootgone")
    ],
    case(
        "mut-stale-green",
        "mutation",
        "Treat a readable but stale health file as green",
        mut="stale_green",
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "mut-trust-alive",
        "mutation",
        "Ignore a frozen poll_count: trust a live watcher process",
        mut="trust_alive",
        faults=("none", "stuck"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "mut-no-coverage",
        "mutation",
        "Drop coverage_drop from the stall codes",
        mut="no_coverage",
        faults=("none", "coverage"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "mut-sleep-resets",
        "mutation",
        "A wake forgives the heartbeat clock",
        mut="sleep_resets",
        faults=("none", "dead"),
        inv=("StallAcrossWakeStillCounts",),
        expect="StallAcrossWakeStillCounts",
    ),
    case(
        "mut-partial-clear",
        "mutation",
        "Read a payload without its stall fields as no stall (Codex r1 #2)",
        mut="partial_clear",
        faults=("none", "partial", "dbfail"),
        inv=("IngestFailureLeavesGreen",),
        expect="IngestFailureLeavesGreen",
    ),
    case(
        "mut-rewrite-progress",
        "mutation",
        "Count every rewrite as progress, lossy or not",
        mut="rewrite_progress",
        faults=("none", "rewrite_lossy"),
        inv=("StallClockIsTruthful",),
        expect="StallClockIsTruthful",
    ),
]


def tla_set(items) -> str:
    return "{" + ", ".join(f'"{x}"' for x in items) + "}"


def render_cfg(c: dict) -> str:
    consts = {
        **BOUNDS,
        "Rule": f'"{c["rule"]}"',
        "Mut": f'"{c["mut"]}"',
        "Clock": f'"{c["clock"]}"',
        "N": c["n"],
        "Faults": tla_set(c["faults"]),
    }
    lines = [
        "\\* generated by check.py --write-configs; edit CASES there",
        "SPECIFICATION Spec",
        "CONSTANTS",
        "  Script <- NoScript",
        *(f"  {k} = {v}" for k, v in consts.items()),
        "INVARIANTS TypeOK",
        *(f"INVARIANTS {i}" for i in c["invariants"]),
    ]
    return "\n".join(lines) + "\n"


def tlc_command(cfg: Path, metadir: Path) -> list[str] | None:
    workers = os.environ.get("TLC_WORKERS", "1")
    jar = os.environ.get("TLC_JAR") or str(Path.home() / ".local/share/tlaplus/tla2tools-1.7.4.jar")
    if not Path(jar).is_file() or not shutil.which("java"):
        return None
    tmp = metadir.parent / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return [
        "java",
        f"-Djava.io.tmpdir={tmp}",
        "-Xmx512m",
        "-cp",
        jar,
        "tlc2.TLC",
        "-workers",
        workers,
        "-nowarning",
        "-config",
        str(cfg),
        "-metadir",
        str(metadir),
        SPEC,
    ]


def run_tlc(cfg: Path, out: Path, name: str) -> tuple[str, str]:
    """('pass' | violated invariant | 'error', log text). Runs in ``out`` beside a copy of the spec."""
    shutil.copy(HERE / f"{SPEC}.tla", out / f"{SPEC}.tla")
    cmd = tlc_command(cfg, out / f"{name}-states")
    if cmd is None:
        return "error", "TLC not found: set TLC_JAR or install ~/.local/share/tlaplus/tla2tools-1.7.4.jar"
    proc = subprocess.run(cmd, cwd=out, capture_output=True, text=True, check=False)
    log = proc.stdout + proc.stderr
    if "Model checking completed. No error has been found." in log:
        return "pass", log
    hit = re.search(r"Invariant (\w+) is violated", log)
    return (hit.group(1) if hit else "error"), log


def trace_states(log: str) -> list[dict[str, str]]:
    """TLC's printed behaviour as one dict of raw values per state."""
    states, cur = [], None
    for line in log.splitlines():
        if re.match(r"^State \d+:", line):
            cur = {}
            states.append(cur)
        elif cur is not None and (m := re.match(r"^/\\ (\w+) = (.+)$", line.strip())):
            cur[m.group(1)] = m.group(2).strip()
        elif cur is not None and not line.strip():
            cur = None
    return states


def compact_trace(log: str) -> str:
    out, prev = [], {}
    for i, s in enumerate(trace_states(log), 1):
        changed = {k: v for k, v in s.items() if prev.get(k) != v}
        out.append(f"State {i}: " + "  ".join(f"{k}={v}" for k, v in sorted(changed.items())))
        prev = s
    return "\n".join(out) + "\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync_problems() -> list[str]:
    coverage = json.loads((HERE / "coverage.json").read_text())
    return [
        f"SYNC STALE: {src['path']} sha256 {sha256(ROOT / src['path'])[:12]}… != pinned {src['sha256'][:12]}…"
        for src in coverage["sources"]
        if sha256(ROOT / src["path"]) != src["sha256"]
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", help="run only cases whose name starts with this")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--write-configs", action="store_true")
    ap.add_argument("--require-sync", action="store_true", help="fail when a covered source changed")
    ap.add_argument("--pin-source", help="after reviewing model conformance, update one covered source's sha256")
    args = ap.parse_args(argv)
    if args.pin_source:
        coverage_path = HERE / "coverage.json"
        coverage = json.loads(coverage_path.read_text())
        source = next((src for src in coverage["sources"] if src["path"] == args.pin_source), None)
        if source is None:
            ap.error("--pin-source must name a source already listed in coverage.json")
        source["sha256"] = sha256(ROOT / source["path"])
        coverage_path.write_text(json.dumps(coverage, indent=2) + "\n")
        print(f"pinned {source['path']} sha256 {source['sha256']}; run --require-sync to verify")
        return 0
    cfg_dir = HERE / "configs"
    if args.list:
        for c in CASES:
            print(f"{c['name']:34} {c['kind']:9} expect={c['expect']:26} {c['why']}")
        return 0
    if args.write_configs:
        cfg_dir.mkdir(exist_ok=True)
        for old in cfg_dir.glob("*.cfg"):
            old.unlink()
        for c in CASES:
            (cfg_dir / f"{c['name']}.cfg").write_text(render_cfg(c))
        print(f"wrote {len(CASES)} configs")
        return 0
    stale = [
        c["name"]
        for c in CASES
        if not (cfg_dir / f"{c['name']}.cfg").is_file() or (cfg_dir / f"{c['name']}.cfg").read_text() != render_cfg(c)
    ]
    stale += [p.stem for p in cfg_dir.glob("*.cfg") if p.stem not in {c["name"] for c in CASES}]
    if stale:
        print(f"CONFIGS STALE (run --write-configs): {', '.join(stale)}")
        return 1
    sync = sync_problems()
    for line in sync:
        print(line)
    out = ROOT / ".build.noindex" / "ingest-coverage" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{os.getpid()}"
    out.mkdir(parents=True, exist_ok=True)
    results, mismatches, incomplete = [], 0, 0
    for c in CASES:
        if args.case and not c["name"].startswith(args.case):
            continue
        got, log = run_tlc(cfg_dir / f"{c['name']}.cfg", out, c["name"])
        (out / f"{c['name']}.log").write_text(log)
        if got not in ("pass", "error"):
            (out / f"{c['name']}.trace.txt").write_text(compact_trace(log))
        states = (re.findall(r"([\d,]+) distinct states found", log) or [None])[-1]
        ok = got == c["expect"]
        incomplete += got == "error"
        mismatches += not ok and got != "error"
        results.append({**c, "got": got, "matched": ok, "distinct_states": states})
        print(f"{'OK  ' if ok else 'FAIL'} {c['name']:34} expect={c['expect']:26} got={got} ({states or '?'} states)")
    traces = None
    if not args.case:
        sys.path.insert(0, str(HERE))
        import replay  # noqa: PLC0415 - sibling module

        traces = replay.stale_traces(out / "replay")
        print("TRACES STALE (run replay.py --generate): " + ", ".join(traces) if traces else "replay traces current")
        mismatches += bool(traces)
    (out / "results.json").write_text(json.dumps({"results": results, "sync": sync, "stale_traces": traces}, indent=2))
    print(f"output: {out.relative_to(ROOT)}")
    if incomplete:
        return 2
    return 1 if mismatches or (args.require_sync and sync) else 0


if __name__ == "__main__":
    sys.exit(main())
