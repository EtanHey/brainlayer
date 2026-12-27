"""Only exact bytes found in release tags may become outgoing helper hashes."""

import ast
import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("backup-daily.sh", "brainlayer-env-run.sh", "jsonl-backup.sh")


def _clean_git_env():
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data, cwd=ROOT, env=_clean_git_env())


def tagged_hashes(tags):
    paths = [f"scripts/launchd/{name}" for name in SCRIPTS] + ["src/brainlayer/launchd_install.py"]
    refs = [f"{tag}:{path}" for tag in tags for path in paths]
    blobs = git("cat-file", "--batch-check=%(objectname)", data=("\n".join(refs) + "\n").encode())
    versions = {name: set() for name in (*SCRIPTS, "BrainLayer Daemon", "BrainLayer Maintenance")}
    for path, blob in set(zip(paths * len(tags), blobs.decode().splitlines(), strict=True)):
        if blob.endswith(" missing"):
            continue
        raw = git("cat-file", "blob", blob)
        if path.endswith(".py"):
            for node in ast.parse(raw).body:
                if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "WRAPPER" for t in node.targets):
                    digest = hashlib.sha256(ast.literal_eval(node.value)).hexdigest()
                    for name in ("BrainLayer Daemon", "BrainLayer Maintenance"):
                        versions[name].add(digest)
        else:
            versions[Path(path).name].add(hashlib.sha256(raw).hexdigest())
    return versions


def test_outgoing_helpers_are_recorded():
    from brainlayer.launchd_install import WRAPPER
    from brainlayer.script_copy_refresh import RELEASED_HELPERS

    if not (ROOT / ".git").exists() or git("rev-parse", "--is-shallow-repository").strip() == b"true":
        pytest.skip("requires release history")
    tags = git("tag", "-l", "v*").decode().splitlines()
    if not tags:
        pytest.skip("release tags unavailable")
    actual = tagged_hashes(tags)
    for name, hashes in actual.items():
        current = (ROOT / "scripts/launchd" / name).read_bytes() if name in SCRIPTS else WRAPPER
        outgoing = hashes - {hashlib.sha256(current).hexdigest()}
        assert outgoing <= RELEASED_HELPERS[name], f"record outgoing tagged hashes for {name}"
        if {"v1.1.0", "v1.5.55", "v1.6.37"} <= set(tags):
            assert RELEASED_HELPERS[name] <= hashes | {hashlib.sha256(current).hexdigest()}
