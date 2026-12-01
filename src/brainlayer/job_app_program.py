"""Optional Golems identity for installer-rendered plists; never activates a job."""

import os
import plistlib
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.parsers.expat import ExpatError


def job_app_program(raw: bytes, home: Path) -> bytes:
    """Keep the original bytes unless Golems returns the expected launcher patch."""
    label = plistlib.loads(raw)["Label"]
    helper = Path(os.environ.get("GOLEMS_ROOT", str(home / "Gits/golems"))) / "launchd/job-app-program.mjs"
    try:
        if not helper.is_file():
            raise OSError("Golems helper unavailable")
        with tempfile.TemporaryDirectory(prefix=".job-app-render-", dir=home) as scratch:
            candidate = Path(scratch) / "candidate.plist"
            candidate.touch(mode=0o600)
            candidate.write_bytes(raw)
            subprocess.run(
                [os.environ.get("NODE_BIN", "node"), str(helper), str(candidate), "--owner", "brainlayer"],
                env={**os.environ, "HOME": str(home)},
                check=True,
                capture_output=True,
                timeout=120,
            )
            patched = candidate.read_bytes()
            original, result = plistlib.loads(raw), plistlib.loads(patched)
            launcher = result["ProgramArguments"][0]
            if not isinstance(launcher, str) or not launcher.endswith(".app/Contents/MacOS/JobLauncher"):
                raise ValueError("Golems did not emit an app launcher")
            expected = plistlib.loads(raw)
            expected["ProgramArguments"][0] = launcher
            expected["AssociatedBundleIdentifiers"] = list(
                dict.fromkeys([*original.get("AssociatedBundleIdentifiers", []), f"{label}.app"])
            )
            if result != expected:
                raise ValueError("unexpected Golems plist patch")
            return patched
    except (OSError, ValueError, KeyError, IndexError, TypeError, ExpatError, subprocess.SubprocessError):
        print(f"WARNING: {label}: job app unavailable; keeping original plist", file=sys.stderr)
        return raw
