"""Supervise a local full unit run inside the existing pre-push deadline and lease."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

PARTS = 4
MAX_SECONDS = 5400


def capable_mac() -> bool:
    def serial(reason):
        print(f"Full suite serial: {reason}", flush=True)
        return False

    if sys.platform != "darwin":
        return serial(f"unsupported platform {sys.platform}")
    cpus = os.cpu_count()
    if cpus is None:
        return serial("CPU count unavailable (need 12)")
    if cpus < 12:
        return serial(f"{cpus} CPUs < 12")
    try:
        memory = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2)
        gib = int(memory) / 1024**3
        if gib < 32:
            return serial(f"{gib:g} GiB < 32 GiB")
        load = os.getloadavg()[0]
        if load <= 1.5 * cpus:
            return True
        return serial(f"load {load} > {1.5 * cpus:g}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return serial(f"capacity check failed ({exc})")


def process_snapshot():
    """Read only process relationships and birth times, never command arguments."""
    try:
        rows = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid=,pgid=,lstart="], text=True, timeout=1)
        return {
            int(pid): (int(parent), int(group), started)
            for pid, parent, group, started in (row.split(None, 3) for row in rows.splitlines())
        }
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"WARNING: cannot check for detached test children ({exc})", flush=True)
        return {}


def stop_parts(group, active):
    # A fixture can start a new session. Identify its children while the parent
    # still exists, before TERM can reparent them. Never signal a foreign group.
    table = process_snapshot()
    children = defaultdict(list)
    for pid, (parent, _, _) in table.items():
        children[parent].append(pid)
    pending = [child.pid for child in active if table.get(child.pid, ())[:2] == (os.getpid(), group)]
    detached = {}
    while pending:
        for pid in children.pop(pending.pop(), ()):
            pending.append(pid)
            if table[pid][1] != group:
                detached[pid] = table[pid][2]
    for child in active:
        child.terminate()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if sig == signal.SIGKILL:
            time.sleep(1)  # One shared grace within run_with_deadline's five seconds.
            if detached:
                table = process_snapshot()
        for pid, started in detached.items():
            if pid in table and table[pid][2] == started:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass


def stop_group(leader, active):
    try:
        if active:
            stop_parts(leader.pid, active)
    finally:
        kill_group(leader, active)


def kill_group(leader, active):
    # The unreaped leader pins this group ID even after a part has crashed.
    try:
        os.killpg(leader.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        leader.stdin.close()
        leader.wait(timeout=2)
        for child in active:
            child.wait(timeout=2)


def failure(label, log, reason):
    print(f"FAIL: {label} {reason} ({log})", flush=True)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 8192))
        print(stream.read().decode(errors="replace"), flush=True)
    return 1


def run_jobs(jobs, root, deadline, interrupted):
    active = {}
    # Only this process owns the write end. Even a SIGKILL from the outer
    # deadline closes it, so the private group cannot outlive the supervisor.
    leader = subprocess.Popen([sys.executable, "-I", "-S", __file__, "--watch"], stdin=subprocess.PIPE, process_group=0)
    try:
        for label, args, log, output in jobs:
            if interrupted:
                return 128 + interrupted[0]
            print(f"==> {label} ({log})", flush=True)
            with log.open("xb") as stream:
                child = subprocess.Popen(
                    args, cwd=root, stdout=stream, stderr=subprocess.STDOUT, process_group=leader.pid
                )
            active[child] = (label, log, output)
        while active:
            if interrupted:
                print(f"Interrupted during {', '.join(job[0] for job in active.values())}", flush=True)
                return 128 + interrupted[0]
            for child, (label, log, output) in list(active.items()):
                if deadline is not None and time.monotonic() >= deadline:
                    failure(label, log, "exceeded full-suite deadline")
                    return 124
                if child.poll() is None:
                    continue
                del active[child]
                if child.returncode == 5 and label.startswith("part-"):
                    # Only an empty receipt can defer to the independent assignment check.
                    try:
                        evidence = json.loads(output.read_text())
                        if evidence["exit"] == 5 and evidence["ran"] == []:
                            continue
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                if child.returncode:
                    return failure(label, log, f"exited {child.returncode}")
                if not output.is_file():
                    return failure(label, log, "returned success without evidence")
            if active:
                time.sleep(0.05)
    finally:
        stop_group(leader, active)
    return 0


def check(directory):
    from suite_parts import TIMES, assign, file_of, problems

    full = json.loads((directory / "collection.json").read_text())
    where = assign(map(file_of, full), PARTS, json.loads(TIMES.read_text()))
    receipts = []
    for i in range(1, PARTS + 1):
        path = directory / f"part-{i}.json"
        try:
            receipt = json.loads(path.read_text())
            if receipt["part"] != i or not isinstance(receipt["ran"], list):
                raise ValueError("wrong part or missing test list")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            print(f"FAIL: part-{i} invalid evidence ({exc})", flush=True)
            return 1
        if receipt.get("exit") == 5 and not receipt["ran"] and i not in where.values():
            receipt["exit"] = 0
        receipts.append(receipt)
    issues = problems(receipts, full, "{}.{}".format(*sys.version_info), PARTS)
    for i, receipt in enumerate(receipts, 1):
        expected = [node for node in full if where[file_of(node)] == i]
        if sorted(receipt["ran"]) != sorted(expected):
            issues.append(f"part-{i} differs from its assigned tests ({len(receipt['ran'])} of {len(expected)})")
    for issue in issues:
        print(f"FAIL: {issue}", flush=True)
    if issues:
        return 1
    print(f"Verified {len(full)} tests in {PARTS} parts against independent collection.", flush=True)
    return 0


def finish_logs(directory: Path, passed: bool):
    """The shell knows the final result, even after a crash or a failed ancillary gate."""
    build = Path(__file__).resolve().parents[2] / ".build.noindex/pytest"
    if (
        directory.resolve() != directory
        or directory.parent != build
        or not directory.name.startswith("parts-brainlayer-suite.")
    ):
        raise ValueError(f"unsafe pytest log directory: {directory}")
    parts = [f"part-{i}" for i in range(1, PARTS + 1)]
    if passed:
        for name in ("collection", *parts):
            for suffix in (".log", ".json", ".started"):
                (directory / (name + suffix)).unlink(missing_ok=True)
        directory.rmdir()
        return
    print(f"Logs kept in {directory}", flush=True)
    for name in parts:
        last = "(none)"
        try:
            with (directory / f"{name}.started").open(encoding="utf-8", errors="replace") as starts:
                for line in starts:
                    last = line.rstrip("\n")
        except FileNotFoundError:
            pass
        except OSError as exc:
            last = f"(unavailable: {exc})"
        print(f"{name} last test started: {last}", flush=True)


def run(root: Path, command: list[str], pending: Path) -> tuple[int, str | int]:
    if not capable_mac():
        return subprocess.run(command, cwd=root, check=False).returncode, "serial"
    build = root / ".build.noindex/pytest"
    if build.resolve() != build:
        raise ValueError(f"unsafe pytest output directory: {build}")
    build.mkdir(parents=True, exist_ok=True)
    interrupted = []
    # The normal hook starts its 5400 s clock before entering the receipt gate.
    # Direct BRAINLAYER_PREPUSH=1 calls can omit that wrapper entirely.
    deadline = None if os.environ.get("BRAINLAYER_PREPUSH_SELECT_BUDGET") == "1" else time.monotonic() + MAX_SECONDS
    with ExitStack() as stack:
        for signum in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            previous = signal.signal(signum, lambda sig, frame: interrupted.append(sig))
            stack.callback(signal.signal, signum, previous)
        directory = build / f"parts-{pending.name}"
        directory.mkdir(mode=0o700)
        cache = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=build, prefix="cache-")))

        def job(name, plugin, *options):
            output = directory / f"{name}.json"
            args = [
                *command,
                "-o",
                f"cache_dir={cache / name}",
                "-p",
                f"scripts.ci.{plugin}",
                *options,
                str(output),
            ]
            return name, args, directory / f"{name}.log", output

        collection = job("collection", "local_collection", "--collect-only", "--local-collection")
        parts = [
            job(
                f"part-{i}",
                "suite_part_plugin",
                "-p",
                "scripts.ci.local_collection",
                "--suite-part",
                f"{i}/{PARTS}",
                "--suite-receipt",
            )
            for i in range(1, PARTS + 1)
        ]
        result = run_jobs([collection], root, deadline, interrupted)
        if result:
            return result, PARTS
        result = run_jobs(parts, root, deadline, interrupted)
        # The helper is executed from scripts/ci, without a guaranteed repo PYTHONPATH.
        sys.path.insert(0, str(root / "scripts"))
        try:
            from check_stray_apps import find_stray_apps
        finally:
            sys.path.pop(0)
        for stray in find_stray_apps(root, include_worktrees=False):
            print(f"FAIL: Artifact hygiene: output belongs in .build.noindex: {stray}", flush=True)
            result = result or 1
        result = result or check(directory)
        return (128 + interrupted[0] if interrupted else result), PARTS


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--finish-logs":
    finish_logs(Path(sys.argv[2]), sys.argv[3] == "0")


if __name__ == "__main__" and sys.argv[1:] == ["--watch"]:
    if os.getpgrp() != os.getpid() or not stat.S_ISFIFO(os.fstat(0).st_mode):
        raise SystemExit("expected private process group and parent pipe")
    os.read(0, 1)
    os.killpg(os.getpid(), signal.SIGKILL)
