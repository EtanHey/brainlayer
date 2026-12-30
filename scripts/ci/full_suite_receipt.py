#!/usr/bin/env python3
"""Reuse only a successful equivalent local full pytest invocation.

Receipts are local capabilities: HMAC-authenticated with an owner-only key outside
all checkouts. CI never reads or writes them. A miss always executes the command.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MAX_AGE_S = 24 * 60 * 60


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"missing required executable: {name}")
    return os.path.abspath(path)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        [executable("git"), "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def private(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("receipt path is not owner-only")


def key_for(common: str) -> bytes:
    directory = Path.home() / ".cache" / "brainlayer" / "suite-keys"
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    private(directory, directory=True)
    path = directory / hashlib.sha256(common.encode()).hexdigest()
    # Keep the lock inode stable and publish the key atomically. Recover only
    # a private truncated key left by the previous direct-write implementation.
    lock = path.with_suffix(".lock")
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "rb") as stream:
        private(lock)
        fcntl.flock(stream, fcntl.LOCK_EX)
        if path.is_symlink():
            raise ValueError("receipt key must not be a symlink")
        if path.exists():
            private(path)
            key = path.read_bytes()
            if len(key) == 32:
                return key
            if len(key) > 32:
                raise ValueError("invalid receipt key")
        fd, temporary = tempfile.mkstemp(prefix=".key-", dir=directory)
        try:
            key = os.urandom(32)
            with os.fdopen(fd, "wb") as output:
                output.write(key)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return key


def verify_checkout(root: Path) -> None:
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        raise ValueError("CI evidence is outside local trust context")
    # A caller's alternate test root, tree name or pytest selectors are not proof
    # of the committed full suite. Keep running those normally, without caching.
    if os.environ.get("BRAINLAYER_PREPUSH_TREE_HASH"):
        raise ValueError("caller-supplied tree is not provenance")
    if Path(os.environ.get("BRAINLAYER_TEST_ROOT", root / "tests")).resolve() != root / "tests":
        raise ValueError("alternate test root")
    if any(os.environ.get(name) for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD")):
        raise ValueError("pytest environment overrides")
    if git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("checkout is dirty")
    source = root / "src/brainlayer/__init__.py"
    if source.exists():
        spec = importlib.util.find_spec("brainlayer")
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != source:
            raise ValueError("Python does not resolve BrainLayer from this checkout")


def context(root: Path, command: list[str], mark: str) -> tuple[dict, Path, bytes]:
    verify_checkout(root)
    tree = git(root, "rev-parse", "HEAD^{tree}")
    common = git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
    cache = Path(os.environ.get("BRAINLAYER_PREPUSH_CACHE_DIR", str(Path(common) / "brainlayer-full-suite-v1")))
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    private(cache, directory=True)
    if command[:3] != [sys.executable, "-m", "pytest"]:
        raise ValueError("pytest must execute with the recorded Python")
    # Include the exact command (markers/exclusions), interpreter, installed
    # distributions and executable bytes. Paths within a checkout normalize so
    # a detached worktree can consume the same suite, on this machine only.
    packages = sorted([dist.metadata["Name"], dist.version] for dist in importlib.metadata.distributions())
    operational = {
        "PWD",
        "OLDPWD",
        "SHLVL",
        "_",
        "PYTEST_CURRENT_TEST",
        # Darwin rewrites this process service identity across exec; it does
        # not select tests or Python dependencies.
        "XPC_SERVICE_NAME",
        "BRAINLAYER_PREPUSH_SCOPE",
        "BRAINLAYER_PREPUSH_TAG",
        "BRAINLAYER_PREPUSH_SELECT_BUDGET",
        "BRAINLAYER_PREPUSH_RELEASE_BUDGET",
        "BRAINLAYER_PREPUSH_SERIAL",
        "BRAINLAYER_PREPUSH_CACHE_DIR",
        "BRAINLAYER_TEST_ROOT",
        "BRAINLAYER_RELEASE_SHA",
        "BRAINLAYER_RELEASE_WORKTREE",
        # heavy-suite.py injects a new PID/run identity for every admission;
        # these identify the queue owner, not the selected test behavior.
        "GOLEMS_HEAVY_SUITE_HELD",
        "GOLEMS_HEAVY_SUITE_ID",
        "GOLEMS_HEAVY_RUN_ID",
    }
    environment = {
        name: value.replace(str(root), "{root}")
        for name, value in os.environ.items()
        if name not in operational and not name.startswith("BRAINLAYER_CHANGED_FILES")
    }
    identity = {
        "schema": 2,
        "tree": tree,
        "suite": "run_tests.sh/full-unit",
        "command": [arg.replace(str(root), "{root}") for arg in command],
        "mark": mark,
        "python": sys.version,
        "packages": packages,
        "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
        # Never persist environment values (which may contain credentials).
        "environment_sha256": hashlib.sha256(encoded(environment)).hexdigest(),
        "platform": list(platform.uname()),
        "trust": "local-owner",
        "repository": common,
    }
    return identity, cache / (hashlib.sha256(encoded(identity)).hexdigest() + ".json"), key_for(common)


def reusable(path: Path, identity: dict, key: bytes) -> bool:
    try:
        private(path)
        receipt = json.loads(path.read_text())
        payload = receipt["payload"]
        if not hmac.compare_digest(receipt["mac"], hmac.digest(key, encoded(payload), "sha256").hex()):
            return False
        age = time.time() - payload["completed_at"]
        return payload["identity"] == identity and payload["result"] == "passed" and 0 <= age <= MAX_AGE_S
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish(path: Path, identity: dict, key: bytes, parts: int | str | None) -> None:
    payload = {"identity": identity, "result": "passed", "completed_at": time.time()}
    if parts is not None:
        payload["parts"] = parts  # Signed provenance, never part of the lookup identity.
    receipt = {"payload": payload, "mac": hmac.digest(key, encoded(payload), "sha256").hex()}
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded(receipt))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def pytest_command(command: list[str]) -> list[str]:
    if command[:1] != ["pytest"]:
        raise ValueError("expected runner pytest invocation")
    return [sys.executable, "-m", "pytest", *command[1:]]


def enter_gate(root: Path, command: list[str], mark: str) -> None:
    """Exec the complete gate holding its context lock, after heavy admission.

    The shell owns fd 9 and closes it around every test/helper invocation. No
    pytest descendant can retain ownership after the gate process dies.
    """
    fd = None
    expected = "uncacheable"
    try:
        actual = pytest_command(command)
        before, destination, _ = context(root, actual, mark)
        lock = destination.with_suffix(".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        private(lock)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("WAIT: equivalent full-suite producer owns this context", flush=True)
            fcntl.flock(fd, fcntl.LOCK_EX)
        after, _, _ = context(root, actual, mark)
        if after == before:
            if fd == 9:
                os.set_inheritable(fd, True)
            else:
                os.dup2(fd, 9, inheritable=True)
            expected = destination.stem
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"full-suite receipt: coordination unavailable ({exc}); executing gate", flush=True)
    finally:
        if fd is not None and fd != 9:
            os.close(fd)
    if expected == "uncacheable" and fd == 9:
        os.close(fd)
    os.execv(
        executable("bash"),
        ["bash", str(root / "scripts/run_tests.sh"), "--prepush-budgeted", "--receipt-gate", expected, sys.executable],
    )


def serial_reason(root: Path) -> str | None:
    if os.environ.get("BRAINLAYER_PREPUSH_SERIAL"):
        return "BRAINLAYER_PREPUSH_SERIAL is set"
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        return "CI"
    if any(os.environ.get(name) for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD")):
        return "pytest environment overrides"
    if Path(os.environ.get("BRAINLAYER_TEST_ROOT", root / "tests")).resolve() != root / "tests":
        return "alternate test root"
    if not (root / "scripts/ci/local_suite.py").is_file():
        return "local split runner unavailable"
    return None


def run(root: Path, command: list[str], mark: str, pending: Path, expected: str | None) -> int:
    candidate = None
    try:
        command = pytest_command(command)
        candidate = context(root, command, mark)
        if expected != candidate[1].stem:
            raise ValueError("producer context changed or has no verified lease")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        candidate = None
        print(f"full-suite receipt: unavailable ({exc}); executing suite", flush=True)
    if candidate and reusable(candidate[1], candidate[0], candidate[2]):
        print(f"REUSE: proven local full pytest suite for tree {candidate[0]['tree']} ({candidate[1]})", flush=True)
        return 0
    # Keep the canonical command for identity, lock and finalization. Only a
    # miss may start collection. Small standalone copies of this runner and
    # callers with alternate selections keep the original serial invocation.
    reason = serial_reason(root)
    if reason is None:
        import local_suite

        result, parts = local_suite.run(root, command, pending)
    else:
        print(f"Full suite serial: {reason}", flush=True)
        parts = "serial"
        result = subprocess.run(command, cwd=root, check=False).returncode
    if result == 0 and candidate:
        try:
            # A test, concurrent edit, environment or dependency change during
            # the run invalidates publication. Failed/interrupted runs never get here.
            after = context(root, command, mark)
            if after[0] == candidate[0]:
                # This is not a reusable receipt. The shell runner promotes it
                # only after registration, isolated, Bun and shell gates pass.
                publish(pending, candidate[0], candidate[2], parts)
            else:
                print("full-suite receipt: provenance changed; not recorded", flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"full-suite receipt: not recorded ({exc})", flush=True)
    return result if result >= 0 else 128 - result


def finalize(root: Path, mark: str, pending: Path) -> None:
    try:
        if not pending.stat().st_size:
            return  # Cache hit, unavailable context, or failed unit invocation.
        private(pending)
        payload = json.loads(pending.read_text())["payload"]
        identity = payload["identity"]
        command = [arg.replace("{root}", str(root)) for arg in identity["command"]]
        current, destination, key = context(root, command, mark)
        if reusable(pending, current, key):
            publish(destination, current, key, payload.get("parts"))
            print(f"full-suite receipt: recorded {destination}", flush=True)
        else:
            print("full-suite receipt: pending provenance invalid; not recorded", flush=True)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(f"full-suite receipt: not recorded ({exc})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mark", required=True)
    parser.add_argument("--pending", type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.finalize:
        if args.pending is None:
            parser.error("pending receipt required")
        finalize(args.root.resolve(), args.mark, args.pending)
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("pytest command required")
    if args.gate:
        enter_gate(args.root.resolve(), command, args.mark)
    if args.pending is None:
        parser.error("pending receipt required")
    return run(args.root.resolve(), command, args.mark, args.pending, args.expected)


if __name__ == "__main__":
    raise SystemExit(main())
