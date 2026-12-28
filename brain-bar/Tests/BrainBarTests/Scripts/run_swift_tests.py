#!/usr/bin/env python3
"""Run Swift tests in an owned TMPDIR and reject leaked brainbar-* fixtures.

Arguments pass through unchanged to `swift test`, including --filter and --skip.
With no arguments, the full suite runs. The last lines name every failed test again.
"""

import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def run_and_collect(command, env):
    """Pass the output through as it comes. Return the exit code and the lines that report a failure."""
    chunks = []
    child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)

    def copy():
        reading = True
        while chunk := os.read(child.stdout.fileno(), 65536):
            chunks.append(chunk)
            if reading:
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except OSError:
                    # Nobody reads our output any more. Keep the pipe empty, or the tests would hang.
                    reading = False

    reader = threading.Thread(target=copy, daemon=True)
    reader.start()
    status = child.wait()
    # A process that a test left running can hold the pipe open. Do not wait for it.
    reader.join(timeout=10)
    lines = b"".join(list(chunks)).decode(errors="replace").splitlines()
    return status, [line.strip() for line in lines if re.search(r": error: -\[|^Test Case .* failed \(", line)]


def main():
    # macOS Unix socket paths have a small fixed limit; nesting under its long default
    # /var/folders TMPDIR makes the existing private daemon fixtures exceed it.
    with tempfile.TemporaryDirectory(prefix="brainbar-suite-", suffix=".noindex", dir="/tmp") as directory:
        root = Path(directory)
        before = set(root.glob("brainbar-*"))
        status, failures = run_and_collect(
            [
                "swift",
                "test",
                "--scratch-path",
                str(Path(__file__).resolve().parents[4] / ".build.noindex/swift"),
                *sys.argv[1:],
            ],
            {**os.environ, "TMPDIR": directory + "/", "BRAINBAR_TEST_TMP_ROOT": directory},
        )
        leaked = sorted(set(root.glob("brainbar-*")) - before)
        print(f"BrainBar suite-owned temp gate: before={len(before)} new={len(leaked)}", flush=True)
        if leaked:
            print("BrainBar fixture leaks in suite-owned TMPDIR:", file=sys.stderr)
            for path in leaked:
                print(path.name, file=sys.stderr)
        if failures:
            print("Failed Swift tests:", *failures, sep="\n", flush=True)
        return status or bool(leaked)


if __name__ == "__main__":
    sys.exit(main())
