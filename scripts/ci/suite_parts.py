#!/usr/bin/env python3
"""Run the unit suite in parts, split by test file, and prove that no test was lost.

Each part (``suite_part_plugin.py``) collects the whole suite and keeps the files that ``assign`` gives
it, so a new test file lands in a part by itself. It writes a receipt of the tests that really ran.

``check`` is the required ``test (3.x)`` job: the receipts of all parts together must hold every test
of one full collection, made without this plugin, exactly once.

``suite_times.json`` only balances the parts. A missing, old or wrong time costs minutes, never a test.
Refresh it from downloaded receipts with ``times``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

TIMES = Path(__file__).with_name("suite_times.json")
UNKNOWN_SECONDS = 1.0  # what a file without a recorded time costs on average
LISTED_SECONDS = 5  # shorter files stay out of the table
FIRST_PART_EXTRA_SECONDS = 75.0  # part 1 also makes the full collection and runs the once-per-version gates
SHOWN = 20
ROLES = ("left", "right", "serial")


def pair_groups(files, times, singletons):
    groups = {role: [] for role in ROLES}
    loads = {"left": 0, "right": 0}
    for name in sorted(set(files), key=lambda name: (-times.get(name, UNKNOWN_SECONDS), name)):
        if name in singletons:
            groups["serial"].append(name)
        else:
            role = min(loads, key=loads.get)
            groups[role].append(name)
            loads[role] += times.get(name, UNKNOWN_SECONDS)
    return groups


def combine_pair(receipts, run, part, parts):
    """Cross-check three independent selections before the usual full-suite verdict."""
    if set(receipts) != set(ROLES):
        raise ValueError("missing or unexpected worker")
    plan = receipts["serial"]["plan"]
    if set(plan) != set(ROLES):
        raise ValueError("incomplete plan")
    result = dict(python="3.13", part=part, parts=parts, exit=0)
    ran, seconds, files = [], {}, set()
    for role in ROLES:
        receipt = receipts[role]
        expected = dict(result, worker=role, run=run, collection_errors=0, plan=plan)
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{role}: wrong or failed worker")
        ids = receipt["ran"]
        owned = {file_of(node) for node in ids}
        if not ids or Counter(ids) != Counter(plan[role]) or len(set(ids)) != len(ids) or owned & files:
            raise ValueError(f"{role}: wrong inventory")
        files.update(owned)
        ran.extend(ids)
        seconds.update(receipt["seconds"])
    return dict(result, ran=ran, seconds=seconds)


def assign(files, parts: int, times: dict[str, float]) -> dict[str, int]:
    """Give each file one part (1-based): the longest first, always to the emptiest part."""
    load = [FIRST_PART_EXTRA_SECONDS] + [0.0] * (parts - 1)
    where = {}
    for name in sorted(set(files), key=lambda name: (-times.get(name, UNKNOWN_SECONDS), name)):
        index = load.index(min(load))
        load[index] += times.get(name, UNKNOWN_SECONDS)
        where[name] = index + 1
    return where


def file_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


def collected(listing: str) -> list[str]:
    """Test ids from ``pytest --collect-only -q``."""
    return [line for line in listing.splitlines() if line.startswith("tests/") and "::" in line]


def problems(receipts: list[dict], full: list[str], python: str, parts: int) -> list[str]:
    found = []

    def report(message, names):
        names = sorted(names)
        if names:
            more = f" (and {len(names) - SHOWN} more)" if len(names) > SHOWN else ""
            found.append(f"{len(names)} {message}: " + ", ".join(names[:SHOWN]) + more)

    if not full:
        found.append("the full collection is empty")
    present = Counter(receipt["part"] for receipt in receipts)
    for part in range(1, parts + 1):
        if present[part] != 1:
            found.append(f"part {part} of {parts} has {present[part]} receipts, expected 1")
    for receipt in receipts:
        label = f"part {receipt['part']}"
        if receipt["exit"] != 0:
            found.append(f"{label} ended with pytest exit code {receipt['exit']}")
        if receipt["python"] != python or receipt["parts"] != parts or not 1 <= receipt["part"] <= parts:
            found.append(f"{label} of {receipt['parts']} on Python {receipt['python']} does not belong to this check")
    ran = Counter(nodeid for receipt in receipts for nodeid in receipt["ran"])
    report("collected test ids are not unique", [name for name, count in Counter(full).items() if count > 1])
    report("collected tests ran in no part", set(full) - set(ran))
    report("tests ran more than once", [name for name, count in ran.items() if count > 1])
    report("tests ran that the full collection does not have", set(ran) - set(full))
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="compare what the parts ran with one full collection")
    check.add_argument("--python", required=True)
    check.add_argument("--parts", type=int, required=True)
    check.add_argument("--full", type=Path, required=True, help="output of pytest --collect-only -q")
    check.add_argument("receipts", type=Path, help="folder with the receipts of the parts")
    times = commands.add_parser("times", help="rewrite suite_times.json from receipts")
    times.add_argument("receipts", type=Path)
    args = parser.parse_args(argv)
    receipts = [json.loads(path.read_text()) for path in sorted(args.receipts.rglob("receipt-*.json"))]

    if args.command == "times":
        seconds = defaultdict(list)
        for receipt in receipts:
            for name, value in receipt["seconds"].items():
                seconds[name].append(value)
        table = {name: round(max(values)) for name, values in sorted(seconds.items()) if max(values) >= LISTED_SECONDS}
        if not table:
            parser.error(f"no times under {args.receipts}")
        TIMES.write_text(json.dumps(table, indent=2) + "\n")
        return 0

    full = collected(args.full.read_text()) if args.full.is_file() else []
    found = problems(receipts, full, args.python, args.parts)
    for receipt in sorted(receipts, key=lambda receipt: receipt["part"]):
        print(
            f"part {receipt['part']}/{receipt['parts']}: {len(receipt['ran'])} tests, {sum(receipt['seconds'].values()):.0f} s"
        )
    print(f"full collection: {len(full)} tests")
    for message in found:
        print(f"::error::{message}")
    if not found:
        print("Every collected test ran in exactly one part.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
