"""Opt-in hosted Python 3.13 pilot. The enclosing deadline owns the whole process group."""

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from scripts.ci.suite_parts import ROLES, combine_pair


def network_id():
    return str(os.stat("/proc/self/ns/net").st_ino)


def worker_command(root, role, run, pytest_args):
    """Mount a disposable copy at the editable install's original absolute path."""
    repo = Path.cwd()
    work = root / role
    home = work / "home"
    home.mkdir(parents=True)
    shutil.copytree(
        repo,
        work / "repo",
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", ".build.noindex", ".pytest_cache", "__pycache__"),
    )
    args = [
        "bwrap",
        "--die-with-parent",
        "--unshare-all",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--tmpfs",
        "/dev/shm",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/var/tmp",
        "--bind",
        str(work),
        str(work),
        "--bind",
        str(work / "repo"),
        str(repo),
        "--chdir",
        str(repo),
        "--ro-bind",
        str(repo / ".git"),
        str(repo / ".git"),
        "--unsetenv",
        "CI_PAIR",
        "--unsetenv",
        "CI_PAIR_ROOT",
    ]
    cache = Path.home() / ".cache/huggingface"
    if role == "serial":
        args.extend(["--ro-bind", str(cache), str(home / ".cache/huggingface")])
    for key, value in {
        "HOME": home,
        "RUNNER_TEMP": work,
        "TMPDIR": "/tmp",
        "TMP": "/tmp",
        "TEMP": "/tmp",
        "XDG_CACHE_HOME": home / ".cache",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_DATA_HOME": home / ".local/share",
        "XDG_STATE_HOME": home / ".local/state",
        "BRAINBAR_SOCKET_PATH": "/tmp/missing.sock",
        "BRAINLAYER_MCP_SOCKET": "/tmp/missing.sock",
    }.items():
        args.extend(["--setenv", key, str(value)])
    return [
        *args,
        "--",
        sys.executable,
        "-m",
        "scripts.ci.suite_pair",
        "--inside",
        network_id(),
        str(Path("/tmp").stat().st_dev),
        *pytest_args,
        "--pair-worker",
        role,
        "--pair-run",
        run,
        "--suite-receipt",
        str(work / "worker.json"),
    ]


def run_pytest(args):
    os.execv(sys.executable, [sys.executable, *args, "--suite-start", str(time.monotonic())])


def main(args):
    if args[0] == "--inside":
        work = Path(os.environ["RUNNER_TEMP"])
        if (
            network_id() == args[1]
            or Path("/tmp").stat().st_dev == int(args[2])
            or not Path.cwd().samefile(work / "repo")
            or not Path.home().samefile(work / "home")
            or not os.statvfs(work.parent).f_flag & os.ST_RDONLY
        ):
            raise RuntimeError("worker isolation failed")
        run_pytest(args[3:])
    if os.environ.get("CI_PAIR") != "true":
        run_pytest(args)
    output_index = args.index("--suite-receipt")
    output = Path(args[output_index + 1])
    output.unlink(missing_ok=True)
    del args[output_index : output_index + 2]
    if sys.version_info[:2] != (3, 13) or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("pair pilot requires hosted Python 3.13")
    if not shutil.which("bwrap"):
        raise RuntimeError("pair pilot requires bubblewrap with user and network namespace support")
    cache = Path.home() / ".cache/huggingface"
    if not cache.is_dir():
        raise RuntimeError(f"pair pilot requires a warmed model cache directory at {cache}")
    part, parts = map(int, args[args.index("--suite-part") + 1].split("/"))
    run = uuid.uuid4().hex
    # The deadline wrapper owns this directory so it can recover logs even after SIGKILL.
    from scripts.ci.run_with_deadline import replay_worker

    root = Path(os.environ["CI_PAIR_ROOT"])
    started = time.monotonic()
    commands = {role: worker_command(root, role, run, args) for role in ROLES}
    print(f"pair workspace preparation {time.monotonic() - started:.3f}s", flush=True)
    failures = {}
    for phase in [("serial",), ("left", "right")]:
        children = {}
        try:
            for role in phase:
                with (root / f"{role}.log").open("xb") as log:
                    children[role] = subprocess.Popen(commands[role], stdout=log, stderr=subprocess.STDOUT)
            for role, child in children.items():
                code = child.wait()
                replay_worker(root, role)
                if code:
                    failures[role] = code
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.kill()
                    child.wait()
    if failures:
        raise RuntimeError(f"failed workers: {failures}")
    receipts = {role: json.loads((root / role / "worker.json").read_text()) for role in ROLES}
    result = combine_pair(receipts, run, part, parts)
    for role, receipt in receipts.items():
        print(f"{role}: {len(receipt['ran'])} nodes, {sum(receipt['seconds'].values()):.2f}s")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
