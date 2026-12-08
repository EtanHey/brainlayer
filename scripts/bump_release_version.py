#!/usr/bin/env python3
"""Bump package, BrainBar bundle, and registry versions together before a release.

Usage: python3 scripts/bump_release_version.py 1.6.27
Only edits the checkout containing this script; never creates tags or publishes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def bump(root: Path, version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("release version must be X.Y.Z")
    edits = {}
    for name, pattern, replacement in (
        ("pyproject.toml", r'(?m)^version = "[^"]+"$', f'version = "{version}"'),
        ("src/brainlayer/__init__.py", r'(?m)^__version__ = "[^"]+"$', f'__version__ = "{version}"'),
        (
            "brain-bar/bundle/Info.plist",
            r"(<key>(?:CFBundleShortVersionString|CFBundleVersion|BrainLayerReleaseVersion)</key>\s*<string>)[^<]+(</string>)",
            rf"\g<1>{version}\g<2>",
        ),
    ):
        path = root / name
        text, count = re.subn(pattern, replacement, path.read_text())
        expected = 3 if name.endswith("Info.plist") else 1
        if count != expected:
            raise ValueError(f"expected {expected} version fields in {name}, got {count}")
        edits[path] = text
    path = root / "server.json"
    manifest = json.loads(path.read_text())
    manifest["version"] = version
    for package in manifest["packages"]:
        package["version"] = version
    edits[path] = json.dumps(manifest, indent=2) + "\n"
    for path, text in edits.items():
        path.write_text(text)
    print(f"Release metadata synchronized to {version} ({len(edits)} files)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    args = parser.parse_args()
    bump(Path(__file__).resolve().parents[1], args.version)


if __name__ == "__main__":
    main()
