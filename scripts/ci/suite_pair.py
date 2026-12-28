"""Opt-in hosted Python 3.13 pilot. The enclosing deadline owns the whole process group."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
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
    part, parts = map(int, args[args.index("--suite-part") + 1].split("/"))
    run = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as directory:
        root = Path(directory)
        started = time.monotonic()
        commands = {role: worker_command(root, role, run, args) for role in ROLES}
        print(f"pair workspace preparation {time.monotonic() - started:.3f}s", flush=True)
        for phase in [("serial",), ("left", "right")]:
            children = []
            try:
                for role in phase:
                    children.append(subprocess.Popen(commands[role]))
                codes = [child.wait() for child in children]
                if any(codes):
                    raise RuntimeError(f"failed workers {phase}: {codes}")
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.wait()
        receipts = {role: json.loads((root / role / "worker.json").read_text()) for role in ROLES}
        result = combine_pair(receipts, run, part, parts)
        for role, receipt in receipts.items():
            print(f"{role}: {len(receipt['ran'])} nodes, {sum(receipt['seconds'].values()):.2f}s")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
