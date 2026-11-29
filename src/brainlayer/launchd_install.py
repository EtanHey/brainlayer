"""Explicit installer entrypoint; transaction/revert custody stays in PR-B/PR-C."""

import argparse
import fcntl
import os
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .consolidation_plan import read_owned, rendered_launchers
from .migration_custody import migration_lock
from .script_copy_refresh import refresh_script_copies, restore_script_copies, script_payload

WRAPPER = b'#!/bin/sh\nset -eu\nrunner_dir=$(CDPATH= cd "$(dirname "$0")" && pwd)\nexec "$runner_dir/brainlayer-env-run.sh" "$@"\n'


@contextmanager
def installer_lock(home):
    """Share directory custody with legacy install.sh without making runtime roots."""
    if home.resolve() != home.absolute():
        raise ValueError("linked installer HOME refused")
    fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError("installer HOME custody refused")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def command(argv):
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            stdout, stderr = child.communicate()
        except (KeyboardInterrupt, SystemExit):
            while True:
                try:
                    child.communicate()  # Settle the owned launchctl operation before rollback.
                    break
                except (KeyboardInterrupt, SystemExit):
                    continue
            raise
        return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)


def install(*, home, **options):
    with installer_lock(home):
        return _install(home=home, **options)


def _install(*, home, templates, env_file, python, keg, domain, run=command):
    from .launchd_consolidation import migrate

    if not keg:
        raise ValueError("consolidation requires an identified keg")
    # Rendering validates the installed interpreter, plist identity and schedule.
    prepared = rendered_launchers(templates, home, python, env_file)
    helpers = {
        name: script_payload(templates / name)
        for name in ("brainlayer-env-run.sh", "backup-daily.sh", "jsonl-backup.sh")
    }
    helpers.update({"BrainLayer Daemon": WRAPPER, "BrainLayer Maintenance": WRAPPER})
    for raw in helpers.values():
        subprocess.run(["/bin/bash", "-n"], input=raw, capture_output=True, check=True)
    if os.uname().sysname == "Darwin":
        for raw in prepared.values():
            subprocess.run(["/usr/bin/plutil", "-lint", "--", "-"], input=raw, capture_output=True, check=True)
    lib = home / ".local/lib/brainlayer"

    def validate_lib():
        if lib.resolve() != lib.absolute():
            raise ValueError("helper directory must not traverse symlinks")
        lib.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = lib.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError("helper directory must be owned and not writable by others")

    with migration_lock(home):
        validate_lib()
        # Calendar helpers and the shared runner keep their pre-existing strict
        # byte identity and executable-mode contract, including on replay.
        missing = []
        for name, raw in helpers.items():
            path = lib / name
            if os.path.lexists(path):
                existing = read_owned(path)
                if existing != raw or stat.S_IMODE(path.stat().st_mode) != 0o755:
                    raise RuntimeError(f"helper differs; explicit operator reconciliation required: {path}")
            else:
                missing.append((path, raw))
        for path, raw in missing:
            fd, staging = tempfile.mkstemp(prefix=".install-", dir=lib)
            try:
                with os.fdopen(fd, "wb") as stream:
                    os.fchmod(stream.fileno(), 0o755)
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(staging, path)  # Refuse any concurrent arrival, including equal bytes.
            finally:
                os.unlink(staging)
        (home / "Library/LaunchAgents").mkdir(parents=True, exist_ok=True)
        (home / "Library/Logs/brainlayer").mkdir(parents=True, exist_ok=True)
    script_copies = {}
    undo = []
    attempted = False

    def refresh():
        nonlocal script_copies, attempted
        attempted = True
        try:
            validate_lib()
            script_copies = refresh_script_copies(lib, templates, undo=undo)
        except Exception as exc:
            script_copies = {"_error": {"status": "failed", "reason": str(exc)}}
            print(f"failed script-copy refresh: {exc}; receipt: {lib / 'script-copy-refresh.json'}", flush=True)

    def before_daemon_start(forward):
        # migrate already owns migration_lock. Undo before bootstrapping an old
        # daemon on recovery/fallback; no refreshed payload belongs to that keg.
        if forward:
            if not attempted:
                refresh()
        elif undo:
            restore_script_copies(lib, undo)

    try:
        outcome = migrate(
            home=home,
            templates=templates,
            env_file=env_file,
            python=python,
            keg=keg,
            domain=domain,
            run=run,
            before_daemon_start=before_daemon_start,
        )
    except BaseException:
        if undo:
            with migration_lock(home):
                restore_script_copies(lib, undo)
        raise
    if outcome["phase"] == "migrated" and not outcome.get("restart_fallback"):
        if not attempted:
            try:
                with migration_lock(home):
                    refresh()
            except Exception as exc:
                script_copies = {"_error": {"status": "failed", "reason": str(exc)}}
                print(f"failed script-copy refresh: {exc}; receipt: {lib / 'script-copy-refresh.json'}", flush=True)
        from . import job_alerts

        failures = {name: row for name, row in script_copies.items() if row["status"] in {"refused", "failed"}}
        try:
            job_alerts.report(
                "script-copy-refresh",
                str(failures) if failures else None,
                path=home / ".local/share/brainlayer/job-alerts.json",
            )
        except Exception as exc:
            print(f"failed script-copy refresh alert: {exc}; receipt: {lib / 'script-copy-refresh.json'}", flush=True)
    else:
        if undo:
            with migration_lock(home):
                restore_script_copies(lib, undo)
        script_copies = {}
    return {**outcome, "script_copies": script_copies}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("consolidate", "consolidation-rollback"))
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--domain", default=f"gui/{os.getuid()}")
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--keg")
    args = parser.parse_args(argv)
    if args.action == "consolidate" and any(
        value is None for value in (args.templates, args.env_file, args.python, args.keg)
    ):
        parser.error("consolidate requires --templates, --env-file, --python and --keg")
    locked = False
    try:
        with installer_lock(args.home):
            locked = True
            if args.action == "consolidation-rollback":
                from .launchd_consolidation import revert

                outcome = revert(
                    home=args.home,
                    journal=args.home / ".local/share/brainlayer/supervisor/migration.json",
                    domain=args.domain,
                    run=command,
                )
            else:
                outcome = _install(
                    home=args.home,
                    templates=args.templates,
                    env_file=args.env_file,
                    python=args.python,
                    keg=args.keg,
                    domain=args.domain,
                )
    except (KeyboardInterrupt, SystemExit):
        if not locked:
            message = f"{args.action} interrupted before any changes; nothing was stopped; re-run {args.action}"
        elif args.action == "consolidation-rollback":
            message = "revert interrupted; re-run consolidation-rollback to finish"
        else:
            message = "consolidate interrupted; re-run consolidate to finish or consolidation-rollback to back out"
        print(message, file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as refusal:
        print(str(refusal), file=sys.stderr)
        seen = {id(refusal)}
        cause = refusal.__cause__
        while cause is not None and id(cause) not in seen:
            print(f"Caused by: {cause}", file=sys.stderr)
            seen.add(id(cause))
            cause = cause.__cause__
        raise SystemExit(1) from None
    if args.action == "consolidate":
        print(f"{args.action}: {outcome['phase']}; restart fallback={outcome.get('restart_fallback')}")
    else:
        print(
            "nothing to roll back; legacy jobs own the install"
            if outcome["phase"] in {"none", "rolled_back"}
            else "consolidation-rollback: verified transaction finished"
        )


if __name__ == "__main__":
    main()
