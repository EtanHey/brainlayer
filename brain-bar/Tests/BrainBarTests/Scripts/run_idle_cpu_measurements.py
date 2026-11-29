#!/usr/bin/env python3
"""Explicitly opt in to read-only real-home sampler profiling on this Mac.

The Swift harness stays outside the normal test inventory. This runner temporarily
adds it to the selected checkout, runs only that harness, then removes its source.
Results and compiler scratch stay in that checkout's .build.noindex/idle-cpu/.
Use the same script and Swift source for each release tag being compared.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-home-read-only", action="store_true", required=True)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    tests = checkout / "brain-bar/Tests/BrainBarTests"
    if not tests.is_dir():
        parser.error("checkout must contain brain-bar/Tests/BrainBarTests")
    source = Path(__file__).with_name("IdleCPUMeasurementTests.swift")
    generated = tests / source.name
    scratch = checkout / ".build.noindex/idle-cpu"
    temporary = scratch / "tmp.noindex"
    temporary.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never replace an existing test source, even after a failed run.
    with generated.open("xb") as output:
        output.write(source.read_bytes())
    try:
        env = {**os.environ, "TMPDIR": str(temporary) + "/", "BRAINBAR_TEST_TMP_ROOT": str(temporary),
               "BRAINBAR_MEASURE_REAL_HOME": "1"}
        command = ["swift", "test", "--package-path", str(checkout / "brain-bar"),
                   "--scratch-path", str(scratch / "swift"), "--jobs", "6",
                   "--filter", "IdleCPUMeasurementTests"]
        with (scratch / "measurement.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"exit={result.returncode}; log={scratch / 'measurement.log'}")
        return result.returncode
    finally:
        generated.unlink()


if __name__ == "__main__":
    sys.exit(main())
