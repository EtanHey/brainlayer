"""BrainLayer CLI - Command line interface for the knowledge pipeline."""

import hashlib
import json
import logging
import math
import os
import re as _re
import shlex
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Callable, Optional

import typer
from rich import print as rprint
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .. import __version__
from ..config import DEFAULT_REALTIME_ENRICH_SINCE_HOURS
from ..paths import get_db_path, mkdir_runtime_directory
from ..retired_services import RETIRED_ENRICHMENT_LABELS
from ..sqlite_uri import readonly_uri

app = typer.Typer(
    name="brainlayer",
    help="זיכרון - Local knowledge pipeline for Claude Code conversations",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # local variables can hold note text
)
console = Console()
_DEFAULT_INDEX_MAX_RUNTIME_S = 1800.0
agent_profile_app = typer.Typer(help="Manage per-agent search ranking profiles")
app.add_typer(agent_profile_app, name="agent-profile")
provenance_app = typer.Typer(help="Resolve provenance conflicts and pending confirmations")
app.add_typer(provenance_app, name="provenance")
sandbox_app = typer.Typer(help="Manage isolated sandbox BrainLayer databases")
app.add_typer(sandbox_app, name="sandbox")
jobs_app = typer.Typer(help="Inspect and restart installed BrainLayer LaunchAgents")
app.add_typer(jobs_app, name="jobs")
backup_app = typer.Typer(help="Manage BrainLayer backup authorization")
app.add_typer(backup_app, name="backup")
schedule_app = typer.Typer(help="Inspect and change the maintenance schedule")
app.add_typer(schedule_app, name="schedule")
mask_app = typer.Typer(help="Mask chosen stored values in place, with an undo file")
app.add_typer(mask_app, name="mask-at-rest")

from ..cli_jobs import register as register_jobs_commands
from ..cli_schedule import register_schedule

register_jobs_commands(app, jobs_app)
register_schedule(schedule_app)

from ..cli_drive_archive import register as register_drive_archive_commands
from ..cli_question_record import register as register_question_record_commands

register_drive_archive_commands(app)
register_question_record_commands(app)


@app.command("disk")
def disk_command(
    path: Path = typer.Option(Path.home(), "--path", exists=True, help="Path on the volume to measure."),
    json_output: bool = typer.Option(False, "--json", help="Print stable disk-space fields in bytes."),
) -> None:
    """Show Available, free now, and purgeable space (decimal GB)."""
    from dataclasses import asdict

    from ..disk_space import measure_disk_space

    space = measure_disk_space(path)
    typer.echo(json.dumps(asdict(space), sort_keys=True) if json_output else f"{space.describe()} [{space.source}]")


@backup_app.command("auth")
def backup_auth_command(
    status: bool = typer.Option(
        False, "--status", help="Ask Google whether the sign-in works; saves only a new or corrected deadline."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print one JSON result for BrainBar."),
) -> None:
    """Authorize the BrainLayer-owned Google Drive token in the system browser."""
    from .. import drive_credentials

    result = drive_credentials.credential_status() if status else drive_credentials.authorize()
    if json_output:
        typer.echo(json.dumps(result, sort_keys=True))
    else:
        typer.echo(result["reason"])
    if not status and result["status"] != "ok":
        raise typer.Exit(1)


brainbar_app = typer.Typer(help="Activate the installed BrainBar cask after Homebrew returns")
app.add_typer(brainbar_app, name="brainbar")


@brainbar_app.command("activate")
def brainbar_activate_command(
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Require real MCP verification after activation."),
    automatic: bool = typer.Option(False, "--automatic", hidden=True),
    timeout: float = typer.Option(
        90.0,
        "--timeout",
        envvar="BRAINLAYER_BRAINBAR_ACTIVATION_TIMEOUT_S",
        help="Startup and MCP deadline in seconds; separate from setup's verification deadline.",
    ),
) -> None:
    """Activate the cask's two LaunchAgents once and emit a JSON receipt."""
    from ..brainbar_activation import activate

    report = activate(
        Path.home() / "Library" / "LaunchAgents", timeout_seconds=timeout, verify=verify, automatic=automatic
    )
    if report["ok"] and verify and not automatic:
        from ..job_alerts import report as report_alert

        report_alert("brainbar-activation", None)
    typer.echo(json.dumps(report, sort_keys=True))
    if not report["ok"]:
        raise typer.Exit(1)


@brainbar_app.command("verify-running")
def brainbar_verify_running_command(
    app_path: Path = typer.Option(Path("/Applications/BrainBar.app"), "--app"),
) -> None:
    """Read-only check that both running executables belong to this installed build."""
    from ..brainbar_identity import app_identity, running_bundle_matches

    try:
        identity = app_identity(app_path)
        ok = running_bundle_matches(app_path)
        report = {"ok": ok, **identity, "reason": "" if ok else "running_bundle_mismatch"}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report = {"ok": False, "reason": str(exc)}
    typer.echo(json.dumps(report, sort_keys=True))
    if not report["ok"]:
        raise typer.Exit(1)


@jobs_app.command("restart")
def jobs_restart_command(
    all_jobs: bool = typer.Option(False, "--all", help="Select loaded BrainLayer jobs."),
    verify: bool = typer.Option(False, "--verify", help="Verify every running job maps the current keg."),
) -> None:
    """Restart loaded resident jobs after a Homebrew upgrade; emit a JSON receipt."""
    from ..jobs import installed_opt_path, restart_loaded_jobs

    if not all_jobs or not verify:
        raise typer.BadParameter("jobs restart requires --all --verify")
    try:
        report = restart_loaded_jobs(
            Path.home() / "Library" / "LaunchAgents",
            installed_opt_path(),
            uid=os.getuid(),
        )
    except (OSError, ValueError) as exc:
        report = {"ok": False, "errors": {"restart": str(exc)}}
    typer.echo(json.dumps(report, sort_keys=True))
    if not report["ok"]:
        raise typer.Exit(1)


@jobs_app.command("recover")
def jobs_recover_command() -> None:
    """Try now to bring back the BrainBar jobs that an ended maintenance run left down; emit a JSON receipt."""
    from ..maintenance_control import JobsStillDown, control_client, recover_hold

    reason, waiting = "", None
    try:
        waiting = recover_hold(control_client().path)
    except JobsStillDown as exc:
        waiting = exc.waiting
    except BlockingIOError:
        reason = "a maintenance run is still active"
    except Exception as exc:
        reason = f"the try failed ({type(exc).__name__}); BRAINLAYER_SUPERVISOR_SOCKET must name the running supervisor"
    ok = not waiting and not reason
    typer.echo(json.dumps({"ok": ok, "reason": reason, "jobs_waiting": waiting}, sort_keys=True))
    if not ok:
        raise typer.Exit(1)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"brainlayer {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True, help="Show the version and exit."),
    ] = False,
) -> None:
    """Configure global BrainLayer CLI options."""


@app.command("mcp-stdio-bridge")
def mcp_stdio_bridge_command() -> None:
    """Forward MCP stdio to the running BrainBar Unix socket."""
    from ..mcp_stdio_bridge import main

    main()


def _index_max_runtime_s() -> float:
    try:
        value = float(os.environ.get("BRAINLAYER_INDEX_MAX_RUNTIME_S", _DEFAULT_INDEX_MAX_RUNTIME_S))
    except (TypeError, ValueError):
        return _DEFAULT_INDEX_MAX_RUNTIME_S
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_INDEX_MAX_RUNTIME_S
    return value


def _calendar_index_budget_s(now: datetime | None = None) -> float:
    """Calendar passes cannot inherit an old four-hour cap or occupy 04:00–06:00."""
    from ..index_budget import calendar_index_budget_s

    budget = calendar_index_budget_s(_index_max_runtime_s(), now)
    custody_budget = float(os.environ.get("BRAINLAYER_INDEX_CALENDAR_BUDGET_S", budget))
    if not math.isfinite(custody_budget) or custody_budget < 0:
        raise ValueError("invalid calendar custody budget")
    return min(budget, custody_budget)


class _CheckpointIdentityChanged(Exception):
    """The checkpoint parsed cleanly but belongs to a different database identity.

    Not a ValueError on purpose: a mismatch is an expected replay (a replaced database, a
    legacy sidecar after a reboot, a no-birth-time platform after a device change), never an
    "unreadable" checkpoint. Real corruption keeps that warning.
    """


class _CalendarIndexCheckpoint:
    """Durable input offsets plus a separate, visible per-pass convergence record."""

    def __init__(self, db: Path, source: Path, project: str | None, force: bool):
        # Keep root --version/help free of the pipeline package's heavy imports.
        from ..pipeline.chunk import INDEX_PIPELINE_VERSION

        self.pipeline_version = INDEX_PIPELINE_VERSION
        identity = hashlib.sha256(f"{db.resolve()}\0{source.resolve()}\0{project}".encode()).hexdigest()[:16]
        self.path = db.parent / f"index-checkpoint-{identity}.json"
        self.backlog_path = db.parent / f"index-backlog-{identity}.json"
        self._db_stat = db.stat()
        self.database = self.database_identity(self._db_stat)
        self.files, self.current, self.catalog, self.hashes = {}, {}, {}, {}
        self.previous, self.failures = {}, {}
        self.pass_consumed = self.pass_completed = 0
        self.resource_faults = {}
        self.check = lambda: None
        self.rejected_chunks = 0
        self.backlog_before = None
        if not force:
            try:
                saved = json.loads(self.path.read_text())
                if (
                    not isinstance(saved, dict)
                    or saved.get("version") not in {1, 2}
                    or not isinstance(saved.get("files"), dict)
                ):
                    raise ValueError("invalid checkpoint shape")
                if not self.same_database(saved.get("database")):
                    raise _CheckpointIdentityChanged()
                if saved["version"] == 2:
                    for entry in saved["files"].values():
                        self.drop_device(entry)
                        if (
                            not isinstance(entry, dict)
                            or type(entry.get("next_chunk")) is not int
                            or entry["next_chunk"] < 0
                            or type(entry.get("done")) is not bool
                            or not self.valid_signature(entry.get("signature"))
                        ):
                            raise ValueError("invalid checkpoint entry")
                    self.files = saved["files"]
            except FileNotFoundError:
                pass
            except _CheckpointIdentityChanged:
                rprint("[yellow]Index checkpoint is for a different database identity; replay required[/]")
            except (OSError, ValueError, TypeError) as exc:
                rprint(f"[yellow]Warning: unreadable index checkpoint; replay required ({type(exc).__name__})[/]")
            try:
                previous = json.loads(self.backlog_path.read_text())
                if (
                    not isinstance(previous, dict)
                    or not isinstance(previous.get("catalog"), dict)
                    or not isinstance(previous.get("failures"), dict)
                ):
                    raise ValueError("invalid backlog history")
                for item in previous["catalog"].values():
                    self.drop_device(item)
                    if (
                        not isinstance(item, dict)
                        or (item.get("signature") is not None and not self.valid_signature(item["signature"]))
                        or (item.get("total") is not None and (type(item["total"]) is not int or item["total"] < 0))
                    ):
                        raise ValueError("invalid inventory entry")
                for failure in previous["failures"].values():
                    self.drop_device(failure)
                    if (
                        not isinstance(failure, dict)
                        or type(failure.get("count")) is not int
                        or failure["count"] < 0
                        or not self.valid_signature(failure.get("signature"))
                    ):
                        raise ValueError("invalid failure history")
                if type(previous.get("stalled_passes")) is not int or any(
                    type(previous.get(k)) is not int for k in ("files_remaining", "chunks_remaining", "uncounted_files")
                ):
                    raise ValueError("invalid backlog counters")
                best = previous.get("best_backlog")
                if best is not None and (
                    not isinstance(best, dict)
                    or any(type(best.get(k)) is not int or best[k] < 0 for k in self.backlog_keys())
                ):
                    raise ValueError("invalid best backlog")
                if (
                    self.same_database(previous.get("database"))
                    and previous.get("pipeline_version") == self.pipeline_version
                ):
                    self.previous = previous
                    self.failures = previous.get("failures", {})
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, AttributeError):
                rprint("[yellow]Warning: unreadable index backlog history; restarting measurement[/]")
        self._write()

    def _write(self):
        from ..drive_credentials import _atomic_write

        self.checkpoint_write_failed = True
        _atomic_write(self.path, dict(version=2, database=self.database, files=self.files))
        self.checkpoint_write_failed = False

    @staticmethod
    def database_identity(stat) -> dict | list[int]:
        """Identity that survives a reboot and still tells two database files apart.

        ``st_dev`` is assigned when a volume mounts, so on macOS it changes on every reboot;
        keying on it discarded all resume state and re-embedded the corpus after each one.
        The inode plus the file's birth time is stable across reboots, and a different
        database (a restored copy, another volume at the same path) differs in at least
        one of them even when an inode number is reused. Without a usable (positive) birth
        time, fall back to ``[st_dev, st_ino]``: not reboot-stable, but never wrong.
        """
        birth = getattr(stat, "st_birthtime", None)
        if isinstance(birth, (int, float)) and math.isfinite(birth):
            birth_us = round(birth * 1_000_000)
            if birth_us > 0:
                return dict(inode=stat.st_ino, birth_us=birth_us)
        return [stat.st_dev, stat.st_ino]

    def same_database(self, saved) -> bool:
        """Exact identity match only; anything else replays.

        A legacy ``[st_dev, st_ino]`` sidecar (pre-2026-12-10 releases) is trusted only on
        the same device, exactly as those releases did. After a reboot it replays one last
        time; there is no content-based migration (parked after #1989 review r2).
        """
        if isinstance(saved, dict):
            return (
                set(saved) == {"inode", "birth_us"}
                and type(saved["birth_us"]) is int
                and saved["birth_us"] > 0
                and saved == self.database
            )
        legacy = [self._db_stat.st_dev, self._db_stat.st_ino]
        return isinstance(saved, list) and all(type(part) is int for part in saved) and saved == legacy

    @staticmethod
    def drop_device(entry) -> None:
        # Older sidecars carried st_dev as a 4th signature element. It is stripped only once
        # the sidecar's DB identity has matched; a legacy identity matches only on the same
        # device, so the stripped value equalled today's device anyway.
        if isinstance(entry, dict) and isinstance(entry.get("signature"), list) and len(entry["signature"]) == 4:
            entry["signature"] = entry["signature"][:3]

    @staticmethod
    def valid_signature(value) -> bool:
        # Persisted state is untrusted: reject corrupt prefix lengths before reads
        # and scalar types before append comparisons, then recover by replaying.
        return (
            isinstance(value, list)
            and len(value) in {3, 4}
            and all(type(part) is int for part in value)
            and value[0] >= 0
            and value[1] >= 0
            and (len(value) == 3 or value[3] >= 0)
        )

    @staticmethod
    def signature(path: Path) -> list[int]:
        # No st_dev: it changes on every macOS reboot, and keeping it would make every file
        # look new after one. What still guards file identity: a file is skipped as done only
        # when its resolved path, inode, size and mtime_ns all match exactly; an appended
        # file keeps its offset only with the same inode, a newline boundary and a matching
        # sha256 of the previously indexed prefix (`entry`). Anything else replays the file.
        stat = path.stat()
        return [stat.st_ino, stat.st_size, stat.st_mtime_ns]

    def fingerprint(self, path: Path, size: int) -> str:
        key = (str(path), tuple(self.signature(path)), size)
        if key not in self.hashes:
            digest, remaining = hashlib.sha256(), size
            with path.open("rb") as stream:
                while remaining:
                    self.check()
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError("source truncated while fingerprinting")
                    digest.update(block)
                    remaining -= len(block)
            self.hashes[key] = digest.hexdigest()
        return self.hashes[key]

    def entry(self, path: Path, signature: list[int]) -> dict:
        saved = self.files.get(str(path.resolve()), {})
        # Unchanged inputs keep their state across releases. Only append-resume
        # reuses positions under newly parsed/chunked input and needs a version gate.
        if saved.get("signature") == signature:
            return saved
        old = saved.get("signature", [])
        # Only a verified same-inode, newline-terminated prefix may retain offsets.
        if (
            saved.get("pipeline_version") == self.pipeline_version
            and len(old) == 3
            and old[0] == signature[0]
            and signature[1] >= old[1]
            and saved.get("prefix_sha256")
            and saved.get("line_boundary")
        ):
            if self.fingerprint(path, old[1]) == saved["prefix_sha256"]:
                return dict(saved, done=False)
        return {}

    def begin(self, paths, check=lambda: None):
        self.check = check
        self.catalog = {str(path.resolve()): dict(signature=None, total=None) for path in paths}
        old_catalog = self.previous.get("catalog", {})
        for path in paths:
            self.check()
            key, signature = str(path.resolve()), self.signature(path)
            self.current[key] = self.entry(path, signature)
            old = old_catalog.get(key, {})
            total = old.get("total") if old.get("signature") == signature else None
            if self.current[key].get("done"):
                total = self.current[key]["next_chunk"]
            self.catalog[key] = dict(signature=signature, total=total)
            if not self.failure_matches(path, self.failures.get(key, {})):
                self.failures.pop(key, None)

    def measured(self, path, count):
        self.catalog[str(path.resolve())]["total"] = count

    def save(self, path: Path, signature: list[int], next_chunk: int, *, done: bool = False):
        if self.signature(path) != signature:
            return
        key = str(path.resolve())
        prior = self.current.get(key, self.entry(path, signature))
        self.pass_consumed += max(0, next_chunk - prior.get("next_chunk", 0))
        self.pass_completed += int(done and not prior.get("done"))
        with path.open("rb") as stream:
            if signature[1]:
                stream.seek(signature[1] - 1)
            boundary = not signature[1] or stream.read(1) == b"\n"
        self.files[key] = dict(
            pipeline_version=self.pipeline_version,
            signature=signature,
            next_chunk=next_chunk,
            done=done,
            prefix_sha256=self.fingerprint(path, signature[1]),
            line_boundary=boundary,
            rejected_chunks=prior.get("rejected_chunks", 0) + self.rejected_chunks,
        )
        self.rejected_chunks = 0
        self.current[key] = self.files[key]
        if done:
            self.failures.pop(key, None)
        self._write()

    @staticmethod
    def limit(name):
        value = int(os.environ.get(name, "3"))
        if value < 1:
            raise ValueError(f"{name} must be positive")
        return value

    def quarantined(self, path):
        return self.failures.get(str(path.resolve()), {}).get("count", 0) >= self.limit(
            "BRAINLAYER_INDEX_QUARANTINE_PASSES"
        )

    def failure_matches(self, path, old):
        if old.get("pipeline_version") != self.pipeline_version:
            return False
        signature, prior = self.signature(path), old.get("signature", [])
        if prior == signature:
            return True
        return (
            len(prior) == 3
            and prior[0] == signature[0]
            and signature[1] >= prior[1]
            and bool(old.get("prefix_sha256"))
            and old["prefix_sha256"] == self.fingerprint(path, prior[1])
        )

    @staticmethod
    def resource_cause(exc):
        # Explicit causes preserve encoder wrappers; unrelated handler context
        # is not evidence that this file's failure was a resource fault.
        seen = set()
        torch_oom = getattr(sys.modules.get("torch"), "OutOfMemoryError", None)
        while exc is not None and id(exc) not in seen:
            seen.add(id(exc))
            if isinstance(exc, (OSError, MemoryError)) or (isinstance(torch_oom, type) and isinstance(exc, torch_oom)):
                return type(exc).__name__
            exc = exc.__cause__
        return None

    def skip_resource(self, path, exc):
        cause = self.resource_cause(exc)
        if cause is None:
            return False
        key = str(path.resolve())
        self.failures.pop(key, None)
        self.resource_faults[key] = cause
        return True

    def failed(self, path, exc):
        if self.skip_resource(path, exc):
            return False
        key, signature = str(path.resolve()), self.signature(path)
        # Keep a fingerprint, not exception/source text, in persistent diagnostics.
        token = hashlib.sha256(f"{type(exc).__name__}:{exc}".encode()).hexdigest()
        old = self.failures.get(key, {})
        offset = self.current.get(key, {}).get("next_chunk", 0)
        count = (
            old.get("count", 0) + 1
            if self.failure_matches(path, old) and old.get("error") == token and old.get("offset") == offset
            else 1
        )
        self.failures[key] = dict(
            pipeline_version=self.pipeline_version,
            signature=signature,
            prefix_sha256=self.hashes.get((str(path), tuple(signature), signature[1])),
            error=token,
            count=count,
            error_type=type(exc).__name__,
            offset=offset,
        )
        return self.quarantined(path)

    def backlog(self):
        files = chunks = unknown = 0
        for key, item in self.catalog.items():
            saved = self.current.get(key, {})
            if saved.get("done"):
                continue
            files += 1
            if item["total"] is None:
                unknown += int(not self.quarantined(Path(key)))
            else:
                chunks += max(0, item["total"] - saved.get("next_chunk", 0))
        return dict(files_remaining=files, chunks_remaining=chunks, uncounted_files=unknown)

    def summary(self):
        return " ".join(f"{key}={value}" for key, value in self.backlog().items())

    def mark_backlog_before(self):
        self.backlog_before = self.backlog()

    def delta_summary(self):
        """Per-pass backlog before/after, so the next night's delta is measurable."""
        before = self.backlog_before
        if before is None:
            return "backlog_before=unmeasured"
        after = self.backlog()
        return (
            f"backlog_before_files={before['files_remaining']} "
            f"backlog_before_chunks={before['chunks_remaining']} "
            f"backlog_before_uncounted={before['uncounted_files']} "
            f"backlog_delta_files={after['files_remaining'] - before['files_remaining']} "
            f"backlog_delta_chunks={after['chunks_remaining'] - before['chunks_remaining']}"
        )

    @staticmethod
    def backlog_keys():
        return ("files_remaining", "chunks_remaining", "uncounted_files")

    def finish(self, *, deferred=False, timings_ms=None):
        from ..drive_credentials import _atomic_write

        backlog = self.backlog()
        stalled = self.previous.get("stalled_passes", 0)
        best = self.previous.get("best_backlog")
        growing = self.previous.get("growing_passes", 0)
        # Compare measured passes with their own inventory. Retain the legacy
        # baseline for older callers without a before measurement. Unknown
        # lower bounds carry both count and baseline.
        if (
            best is None
            and self.previous
            and not self.previous.get("deferred")
            and self.previous["uncounted_files"] == 0
        ):
            best = {key: self.previous[key] for key in self.backlog_keys()}
        growth_best = best
        measured = backlog["uncounted_files"] == 0
        if not deferred and measured:
            if not backlog["files_remaining"]:
                stalled, best = 0, backlog
            elif self.backlog_before is not None:
                before = self.backlog_before
                if before["uncounted_files"] == 0:
                    smaller = (backlog["chunks_remaining"], backlog["files_remaining"]) < (
                        before["chunks_remaining"],
                        before["files_remaining"],
                    )
                    stalled = 0 if smaller else stalled + 1
            elif best is None or best["uncounted_files"] or not best["files_remaining"]:
                best = backlog
            else:
                smaller = (backlog["chunks_remaining"], backlog["files_remaining"]) < (
                    best["chunks_remaining"],
                    best["files_remaining"],
                )
                stalled = 0 if smaller else stalled + 1
        best = growth_best
        if not deferred and measured:
            if not backlog["files_remaining"]:
                growing, best = 0, backlog
            elif best is None or best["uncounted_files"] or not best["files_remaining"]:
                growing, best = 0, backlog
            elif (backlog["chunks_remaining"], backlog["files_remaining"]) < (
                best["chunks_remaining"],
                best["files_remaining"],
            ):
                growing, best = 0, backlog
            else:
                growing += 1
        quarantined = [key for key in self.catalog if self.quarantined(Path(key))]
        state = dict(
            database=self.database,
            pipeline_version=self.pipeline_version,
            **backlog,
            backlog_before=self.backlog_before,
            stalled_passes=stalled,
            growing_passes=growing,
            best_backlog=best,
            deferred=deferred,
            quarantined=quarantined,
            resource_faults=self.resource_faults,
            failures=self.failures,
            catalog=self.catalog,
            timings_ms=timings_ms or {},
        )
        _atomic_write(self.backlog_path, state)
        rprint(
            f"INDEX_BACKLOG {self.summary()} stalled_passes={stalled} "
            f"quarantined_files={len(quarantined)} resource_files={len(self.resource_faults)} "
            f"{self.delta_summary()}"
        )
        if not deferred and measured and growing >= self.limit("BRAINLAYER_INDEX_STALL_PASSES"):
            rprint(
                f"INDEX_BACKLOG_GROWING passes={growing} "
                f"leftover_chunks={backlog['chunks_remaining']} best_chunks={best['chunks_remaining']}"
            )
        for path, cause in self.resource_faults.items():
            rprint(f"INDEX_RESOURCE_SKIPPED file={path} cause={cause}")
        for path in quarantined:
            rprint(f"INDEX_QUARANTINED file={path}")
        if deferred:
            # Calendar finish() alone owns rc75 streak escalation. An unstarted busy
            # pass is not evidence of non-converging work and must not alarm twice.
            return False
        if quarantined or (measured and stalled >= self.limit("BRAINLAYER_INDEX_STALL_PASSES")):
            code = "INDEX_FILE_QUARANTINED" if quarantined else "INDEX_BACKLOG_STALLED"
            rprint(f"[bold red]{code}[/] attention_required=true")
            return True
        if self.resource_faults and not (self.pass_consumed or self.pass_completed):
            rprint("[bold red]INDEX_RESOURCE_FAILED[/] attention_required=true progressed=false")
            return True
        return False


@app.command("observability")
def observability_command(
    ensure_indexes: bool = typer.Option(
        False, "--ensure-indexes", help="Build indexes explicitly while services are stopped."
    ),
    write: bool = typer.Option(False, "--write", help="Write observability.json beside the resolved database."),
    stdout: bool = typer.Option(False, "--stdout", help="Print the observability document instead of writing it."),
) -> None:
    """Produce the versioned BrainLayer observability document."""
    if ensure_indexes:
        if write or stdout:
            raise typer.BadParameter("--ensure-indexes cannot be combined with --write or --stdout")
        from ..observability_indexes import ensure_observability_indexes
        from ..paths import get_db_path

        typer.echo(json.dumps(ensure_observability_indexes(get_db_path()), sort_keys=True))
        return
    if write and stdout:
        raise typer.BadParameter("choose either --write or --stdout")
    from ..observability_surface import write_document

    write_document(stdout=stdout)


@app.command("writer-telemetry")
def writer_telemetry_command(
    action: Annotated[str, typer.Argument(help="Read mode: tail or summary.")] = "summary",
    lines: int = typer.Option(100, "--lines", min=1, help="Maximum newest JSONL lines to read."),
    path: Path | None = typer.Option(None, "--path", help="Telemetry JSONL path; defaults to the configured sink."),
) -> None:
    """Read local writer telemetry without opening the BrainLayer database."""
    from ..writer_telemetry import summarize_events, tail_event_lines

    if action == "tail":
        for line in tail_event_lines(path, lines=lines):
            typer.echo(line)
        return
    if action == "summary":
        typer.echo(json.dumps(summarize_events(path, lines=lines), sort_keys=True))
        return
    raise typer.BadParameter("action must be 'tail' or 'summary'", param_hint="action")


def _launchd_target(label: str) -> str:
    from ..launchd_primitive import launchd_target

    return launchd_target(label)


def _run_launchctl(args: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if result.returncode != 0 and result.stderr:
        typer.echo(result.stderr.strip(), err=True)
    return result


def _plist_for_launchd_label(
    label: str,
    *,
    watch: Path,
    drain: Path,
    health_check: Path,
    hotlane: Path | None = None,
) -> Path:
    if label == "com.brainlayer.watch":
        return watch.expanduser()
    if label == "com.brainlayer.drain":
        return drain.expanduser()
    if label == "com.brainlayer.health-check":
        return health_check.expanduser()
    if label == "com.brainlayer.hotlane-brainbar" and hotlane is not None:
        return hotlane.expanduser()
    return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()


def _reject_retired_labels(labels: list[str]) -> None:
    retired = sorted(set(labels) & RETIRED_ENRICHMENT_LABELS)
    if retired:
        typer.echo(f"enrichment services are retired: {','.join(retired)}", err=True)
        raise typer.Exit(1)


def _bootstrap_label(label: str, plist_path: Path) -> None:
    from ..launchd_primitive import install_and_verify_launchagent

    _reject_retired_labels([label])
    install_and_verify_launchagent(label, plist_path, command_runner=_run_launchctl)


def _bootstrap_labels_or_exit(
    label_plist_pairs: list[tuple[str, Path]], *, action: str, on_verified: Callable[[str], None] | None = None
) -> None:
    from ..launchd_primitive import LaunchdVerificationError

    _reject_retired_labels([label for label, _path in label_plist_pairs])
    failures: list[LaunchdVerificationError] = []
    for label, plist_path in label_plist_pairs:
        if not label:
            continue
        try:
            _bootstrap_label(label, plist_path)
        except LaunchdVerificationError as exc:
            failures.append(exc)
        else:
            if on_verified is not None:
                on_verified(label)
    if not failures:
        return

    for failure in failures:
        typer.echo(f"failed to {action} launchd label {failure.label}: {failure}", err=True)
    raise typer.Exit(1)


def _launchctl_returncode(result) -> int:
    if isinstance(result, int):
        return result
    return int(getattr(result, "returncode", 1) or 0)


@sandbox_app.command("start")
def sandbox_start_command(
    seed: str = typer.Option(..., "--seed", help="Named seed set to load."),
    token: str = typer.Option(..., "--token", help="Unique sandbox run token."),
) -> None:
    """Start a seeded sandbox DB and print an eval-able export block."""
    from ..sandbox_db import start_sandbox

    sandbox = start_sandbox(seed=seed, token=token)
    typer.echo(f"# brainlayer sandbox token={shlex.quote(token)}")
    typer.echo(f"export BRAINLAYER_DB={shlex.quote(str(sandbox.db_path))}")
    typer.echo(f"# db_path={shlex.quote(str(sandbox.db_path))}")


@sandbox_app.command("stop")
def sandbox_stop_command(
    token: str = typer.Option(..., "--token", help="Sandbox run token to tear down."),
) -> None:
    """Stop a sandbox DB and assert no DB residue remains."""
    from ..sandbox_db import stop_sandbox

    stop_sandbox(token=token)
    typer.echo(f"stopped sandbox token={token}")


@contextmanager
def _edit_pause(path: Path):
    from ..pause import pause_lock, read_holds

    try:
        mkdir_runtime_directory(path.parent)
        with pause_lock(path):
            yield read_holds(path)
    except (OSError, ValueError) as exc:
        typer.echo(f"Cannot safely update pause sentinel {path}: {exc}. Check the file before retrying.", err=True)
        raise typer.Exit(1) from exc


def _require_launchd(labels: list[str], action: str) -> None:
    from ..paths import supervisor_socket_path
    from ..supervisor_adapters import ALIASES, supervisor_owns_jobs

    _reject_retired_labels(labels)
    owned = [label for label in labels if label in ALIASES]
    if owned and (os.environ.get("BRAINLAYER_SUPERVISOR_SOCKET") or supervisor_owns_jobs()):
        requests = " and ".join(json.dumps({"action": action, "component": ALIASES[label]}) for label in owned)
        no_end = " A pause sent this way has no end: it lasts until a resume." if action == "pause" else ""
        typer.echo(
            f"The supervisor runs {', '.join(owned)}. NOT {action}d: {', '.join(labels)}. "
            f"Send {requests} to {supervisor_socket_path()}.{no_end}",
            err=True,
        )
        raise typer.Exit(1)


@app.command("pause")
def pause_command(
    labels: list[str] | None = typer.Option(None, "--label", help="launchd label to pause; repeatable."),
    pause_sentinel_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/pause.sentinel"),
        "--pause-sentinel-path",
        help="Pause sentinel path.",
    ),
    ttl_seconds: int = typer.Option(3600, "--ttl-seconds", min=1, help="Pause expiry in seconds."),
) -> None:
    """Record an intentional pause and bootout BrainLayer launchd labels."""
    from ..launchd_primitive import is_launchd_label_loaded
    from ..pause import write_holds

    selected_labels = list(dict.fromkeys(labels or []))
    if not selected_labels or any(not label.strip() for label in selected_labels):
        typer.echo("pause requires an explicit active service --label", err=True)
        raise typer.Exit(1)
    resolved = pause_sentinel_path.expanduser()
    with _edit_pause(resolved) as (payload, ends):
        _require_launchd(selected_labels, "pause")
        now = datetime.now(UTC)
        ends = {label: end for label, end in ends.items() if end is None or now <= end}
        if not ends:
            payload = {"created_at": now.isoformat()}
        held = set(ends)
        requested = now + timedelta(seconds=ttl_seconds)
        for label in selected_labels:
            if label not in ends or (ends[label] is not None and ends[label] < requested):
                ends[label] = requested
        write_holds(resolved, payload, ends)
        failed = []
        for label in selected_labels:
            if label in held and is_launchd_label_loaded(label, command_runner=_run_launchctl) is False:
                continue
            if _launchctl_returncode(_run_launchctl(["launchctl", "bootout", _launchd_target(label)])):
                # A job that is already down cannot be booted out; it is paused all the same.
                if is_launchd_label_loaded(label, command_runner=_run_launchctl) is not False:
                    failed.append(label)
        if failed:
            typer.echo(f"Could not confirm bootout of {','.join(failed)}. Pause holds remain recorded.", err=True)
            raise typer.Exit(1)
    # An earlier, longer hold wins over a shorter request, so print the end that applies.
    until = ",".join(
        ends[label].isoformat(timespec="seconds") if ends[label] else "resume" for label in selected_labels
    )
    typer.echo(f"paused labels={','.join(selected_labels)} until={until} sentinel={resolved}")


@app.command("resume")
def resume_command(
    pause_sentinel_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/pause.sentinel"),
        "--pause-sentinel-path",
        help="Pause sentinel path.",
    ),
    watch_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.watch.plist"),
        "--watch-plist-path",
    ),
    drain_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.drain.plist"),
        "--drain-plist-path",
    ),
    health_check_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.health-check.plist"),
        "--health-check-plist-path",
    ),
    hotlane_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.hotlane-brainbar.plist"),
        "--hotlane-plist-path",
    ),
    labels: list[str] | None = typer.Option(None, "--label", help="Resume only this recorded label. Repeatable."),
) -> None:
    """Resume recorded launchd labels, all by default."""
    from ..pause import write_holds

    resolved = pause_sentinel_path.expanduser()
    with _edit_pause(resolved) as (payload, ends):
        selected_labels = list(dict.fromkeys(labels or ends))
        if not selected_labels or not set(selected_labels) <= ends.keys():
            typer.echo("No matching pause for every requested label. Check the pause sentinel.", err=True)
            raise typer.Exit(1)
        _require_launchd(selected_labels, "resume")

        def release(label: str) -> None:
            # Still under _edit_pause's lock. A later failure must not keep
            # this verified job in the next resume's list.
            del ends[label]
            write_holds(resolved, payload, ends)

        _bootstrap_labels_or_exit(
            [
                (
                    label,
                    _plist_for_launchd_label(
                        label,
                        watch=watch_plist_path,
                        drain=drain_plist_path,
                        health_check=health_check_plist_path,
                        hotlane=hotlane_plist_path,
                    ),
                )
                for label in selected_labels
            ],
            action="resume",
            on_verified=release,
        )
    typer.echo(f"resumed labels={','.join(selected_labels)}")


@app.command("reconcile-launchd")
def reconcile_launchd_command(
    watch_label: str = typer.Option("com.brainlayer.watch", "--watch-label"),
    drain_label: str = typer.Option("com.brainlayer.drain", "--drain-label"),
    health_check_label: str = typer.Option("com.brainlayer.health-check", "--health-check-label"),
    hotlane_label: str = typer.Option("com.brainlayer.hotlane-brainbar", "--hotlane-label"),
    watch_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.watch.plist"),
        "--watch-plist-path",
    ),
    drain_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.drain.plist"),
        "--drain-plist-path",
    ),
    health_check_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.health-check.plist"),
        "--health-check-plist-path",
    ),
    hotlane_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.hotlane-brainbar.plist"),
        "--hotlane-plist-path",
    ),
) -> None:
    """Bootstrap BrainLayer launchd labels if absent."""
    _bootstrap_labels_or_exit(
        [
            (watch_label, watch_plist_path),
            (drain_label, drain_plist_path),
            (hotlane_label, hotlane_plist_path),
            (health_check_label, health_check_plist_path),
        ],
        action="reconcile",
    )
    typer.echo("reconciled launchd labels")


def _default_deploy_labels() -> list[str]:
    return [
        "com.mcplayer.brainlayer-proxy",
        "com.brainlayer.drain",
        "com.brainlayer.watch",
    ]


def _deploy_plist_for_label(
    label: str,
    *,
    proxy: Path,
    drain: Path,
    watch: Path,
) -> Path:
    if label == "com.mcplayer.brainlayer-proxy":
        return proxy.expanduser()
    if label == "com.brainlayer.drain":
        return drain.expanduser()
    if label == "com.brainlayer.watch":
        return watch.expanduser()
    return Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()


def _kickstart_label_or_raise(label: str) -> None:
    from ..launchd_primitive import LaunchdCommandError, verify_launchd_label_loaded

    _reject_retired_labels([label])
    command = ["launchctl", "kickstart", "-k", _launchd_target(label)]
    result = _run_launchctl(command)
    returncode = _launchctl_returncode(result)
    if returncode != 0:
        raise LaunchdCommandError(
            f"launchctl command failed for {label}: {' '.join(command)}",
            label=label,
            target=_launchd_target(label),
            reason="launchctl_command_failed",
            plist_path=Path(f"~/Library/LaunchAgents/{label}.plist").expanduser(),
            command=command,
            returncode=returncode,
            stdout=str(getattr(result, "stdout", "") or ""),
            stderr=str(getattr(result, "stderr", "") or ""),
        )
    verify_launchd_label_loaded(label, command_runner=_run_launchctl, context="after deploy kickstart")


def _restart_deploy_label(label: str, plist_path: Path) -> str:
    from ..launchd_primitive import LaunchdVerificationError, is_launchd_label_loaded

    loaded = is_launchd_label_loaded(label, command_runner=_run_launchctl)
    if loaded is True:
        _kickstart_label_or_raise(label)
        return f"kickstart:{label}"
    if loaded is False:
        _bootstrap_label(label, plist_path)
        return f"bootstrap:{label}"
    raise LaunchdVerificationError(
        f"could not determine whether {label} is loaded before deploy",
        label=label,
        target=_launchd_target(label),
        reason="unknown_loaded_state",
        plist_path=plist_path,
    )


def _record_deploy_provenance_for_label(*, label: str, plist_path: Path, provenance_dir: Path) -> None:
    from ..deploy_drift import record_deploy_provenance_for_label

    record_deploy_provenance_for_label(label=label, plist_path=plist_path, provenance_dir=provenance_dir)


def _brainbar_changed_for_deploy(provenance_dir: Path) -> bool:
    from ..deploy_drift import brainbar_changed_for_deploy

    return brainbar_changed_for_deploy(provenance_dir)


@app.command("deploy")
def deploy_command(
    labels: list[str] | None = typer.Option(None, "--label", help="launchd label to restart; repeatable."),
    provenance_dir: Optional[Path] = typer.Option(
        None,
        "--provenance-dir",
        help="Directory for daemon launch provenance JSON files.",
    ),
    proxy_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.mcplayer.brainlayer-proxy.plist"),
        "--proxy-plist-path",
    ),
    drain_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.drain.plist"),
        "--drain-plist-path",
    ),
    watch_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.watch.plist"),
        "--watch-plist-path",
    ),
) -> None:
    """Restart long-running BrainLayer daemons so merged code becomes live."""
    from ..deploy_drift import DeployProvenanceError, default_deploy_provenance_dir
    from ..launchd_primitive import LaunchdVerificationError

    selected_labels = labels or _default_deploy_labels()
    _reject_retired_labels(selected_labels)
    resolved_provenance_dir = (provenance_dir or default_deploy_provenance_dir()).expanduser()
    brainbar_changed = _brainbar_changed_for_deploy(resolved_provenance_dir)
    failures: list[LaunchdVerificationError | DeployProvenanceError] = []
    actions: list[str] = []
    for label in selected_labels:
        plist_path = _deploy_plist_for_label(
            label,
            proxy=proxy_plist_path,
            drain=drain_plist_path,
            watch=watch_plist_path,
        )
        try:
            actions.append(_restart_deploy_label(label, plist_path))
            _record_deploy_provenance_for_label(
                label=label,
                plist_path=plist_path,
                provenance_dir=resolved_provenance_dir,
            )
        except (LaunchdVerificationError, DeployProvenanceError) as exc:
            failures.append(exc)

    if brainbar_changed:
        rprint("[bold yellow]BrainBar source changed; rebuild BrainBar manually.[/]")

    for failure in failures:
        typer.echo(f"failed to deploy launchd label {failure.label}: {failure}", err=True)
    if failures:
        raise typer.Exit(1)
    typer.echo(f"deployed labels={','.join(selected_labels)} actions={','.join(actions)}")


@app.command()
def init(
    should_install_launchd: bool = typer.Option(
        False,
        "--install-launchd",
        help="After the interactive wizard, install launchd agents with scripts/launchd/install.sh.",
    ),
) -> None:
    """Interactive setup wizard — detects your environment and configures BrainLayer."""
    import subprocess

    from ..setup import ensure_spotlight_excluded_layout
    from ..setup import install_launchd as install_launchd_agents
    from .wizard import get_default_env_file, run_wizard

    try:
        if sys.platform == "darwin":
            ensure_spotlight_excluded_layout(env_file=get_default_env_file())
        config = run_wizard()
        if should_install_launchd:
            install_launchd_agents("all", env_file=config.gemini_env_file)
    except (
        FileNotFoundError,
        FileExistsError,
        PermissionError,
        TimeoutError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        rprint(f"[red]BrainLayer init failed:[/] {exc}")
        raise typer.Exit(1) from exc


def _report_ingest_denylist_overrides(resolved_env_file: Path) -> None:
    """Say, loudly, what an ingest denylist override is doing -- from the FILE, not just environ.

    The blanket this exists to catch lives in the env file launchd loads, which is not in a fresh
    shell's environment, so auditing os.environ alone would stay silent on the actual defect.
    """
    from ..ingest_denylist import (
        BRAINLAYER_INGEST_DENYLIST_ENV,
        MEMORY_READER_ATTRIBUTIONS,
        env_denylist_overreach,
        env_file_denylist_patterns,
        split_denylist_patterns,
    )

    override_sources: list[tuple[str, tuple[str, ...]]] = []
    file_patterns = env_file_denylist_patterns(resolved_env_file)
    if file_patterns is not None:
        override_sources.append((str(resolved_env_file), file_patterns))
    process_override = os.environ.get(BRAINLAYER_INGEST_DENYLIST_ENV)
    if process_override is not None:
        process_patterns = split_denylist_patterns(process_override)
        # config.load_brainlayer_env() copies the default env file into os.environ at import time,
        # so the process value is usually just an echo of the file. Report it only when it differs
        # and is therefore a second, independent source the operator has to reconcile.
        if process_patterns != (file_patterns or ()):
            override_sources.append(("process environment", process_patterns))

    readers = ", ".join(sorted(MEMORY_READER_ATTRIBUTIONS))
    for source, patterns in override_sources:
        rprint(
            f"[yellow]{BRAINLAYER_INGEST_DENYLIST_ENV} is set in {source} and adds path exclusions"
            f" to the ingest class rule[/] — {readers} transcripts remain excluded by their attribution."
        )
        overreaching = env_denylist_overreach(patterns=patterns)
        if not overreaching:
            continue
        rprint(f"[yellow]  {len(overreaching)} pattern(s) also exclude transcripts the class rule keeps:[/]")
        for finding in overreaching:
            rprint(f"[yellow]    overreaching pattern:[/] {finding.pattern}")
            rprint(f"      also excludes: {finding.kept_example}")
        rprint("  Narrow or drop those patterns to stop discarding ordinary subagent and workflow-agent memory.")


@app.command()
def setup(
    launchd: bool = typer.Option(False, "--launchd/--no-launchd", help="Install launchd agents after writing config."),
    migrate_mcp: bool = typer.Option(
        True,
        "--migrate-mcp/--no-migrate-mcp",
        help=(
            "Rewrite owned legacy and raw-socat BrainLayer MCP entries to "
            "brainlayer-mcp-stdio-bridge (backs up each file first)."
        ),
    ),
    verify_mcp: bool = typer.Option(
        False,
        "--verify-mcp/--no-verify-mcp",
        help="Require initialize and tools/list to succeed through the installed stdio bridge.",
    ),
    env_file: Path | None = typer.Option(
        None,
        "--env-file",
        help="BrainLayer env file path. Defaults to ~/.config/brainlayer/brainlayer.env.",
    ),
    google_api_key_op_ref: str | None = typer.Option(
        None,
        "--google-api-key-op-ref",
        envvar="BRAINLAYER_GOOGLE_API_KEY_OP_REF",
        help="1Password secret reference for GOOGLE_API_KEY. Plaintext keys are not accepted.",
    ),
    overwrite_google_key: bool = typer.Option(
        False,
        "--overwrite-google-key",
        help="Replace an existing GOOGLE_API_KEY line in the env file.",
    ),
    target: str = typer.Option("all", "--target", help="launchd install target passed to install.sh."),
) -> None:
    """Create brainlayer.env and optionally bootstrap launchd agents."""
    import subprocess

    from ..config import get_user_env_path
    from ..ingest_denylist import (
        BRAINLAYER_INGEST_DENYLIST_ENV,
        MEMORY_READER_ATTRIBUTIONS,
        env_denylist_overreach,
        env_file_denylist_patterns,
        split_denylist_patterns,
    )
    from ..setup import (
        McpMigrationReport,
        ensure_brainlayer_env,
        ensure_spotlight_excluded_layout,
        get_current_mcp_bridge_bin,
        install_launchd,
        migrate_legacy_mcp_configs,
        verify_mcp_transport,
    )

    try:
        if sys.platform == "darwin":
            ensure_spotlight_excluded_layout(env_file=env_file or get_user_env_path())
        resolved_env_file = ensure_brainlayer_env(
            env_file,
            google_api_key_op_ref=google_api_key_op_ref,
            overwrite_google_key=overwrite_google_key,
        )
        if launchd:
            install_launchd(target, env_file=resolved_env_file)
        bridge_command = get_current_mcp_bridge_bin() if migrate_mcp or verify_mcp else None
        migrated_configs = (
            migrate_legacy_mcp_configs(bridge_command=bridge_command) if migrate_mcp else McpMigrationReport()
        )
        tool_count = verify_mcp_transport(bridge_command=bridge_command) if verify_mcp else None
    except (
        FileNotFoundError,
        FileExistsError,
        PermissionError,
        TimeoutError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        rprint(f"[red]BrainLayer setup failed:[/] {exc}")
        raise typer.Exit(1) from exc
    rprint(f"[green]BrainLayer env file:[/] {resolved_env_file}")
    for migrated_config in migrated_configs.changed:
        rprint(f"[green]Migrated MCP config:[/] {migrated_config}")
    for skipped_path, reason in migrated_configs.skipped:
        rprint(f"[yellow]Skipped MCP config migration:[/] {skipped_path} ({reason})")
    if tool_count is not None:
        rprint(f"[green]MCP transport verified:[/] {tool_count} tools")
    _report_ingest_denylist_overrides(resolved_env_file)


@app.command()
def index(
    source: Path = typer.Argument(
        Path.home() / ".claude" / "projects", help="Source directory containing JSONL conversations"
    ),
    project: str = typer.Option(None, "--project", "-p", help="Only index specific project (folder name)"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index all files (ignore cache)"),
) -> None:
    """Index Claude Code conversations into the knowledge base (sqlite-vec)."""
    # Delegate to the sqlite-vec index implementation
    index_fast(source, project, force)


@app.command("bootstrap-db")
def bootstrap_db() -> None:
    """Create the configured BrainLayer database with the canonical schema -- only if it is absent.

    Refuses any existing path (file, partial file, foreign DB, symlink). `brainlayer index` never
    creates a database; run this once on a fresh install when index reports INDEX_BOOTSTRAP_REQUIRED.
    """
    from ..runtime_store import RuntimeBootstrapRefused, bootstrap_runtime_database

    db_path = get_db_path()
    try:
        fingerprint = bootstrap_runtime_database(db_path)
    except RuntimeBootstrapRefused as exc:
        rprint(f"BOOTSTRAP_REFUSED db={db_path} reason={exc}")
        raise typer.Exit(1) from exc
    rprint(f"BOOTSTRAP_CREATED db={db_path} schema_fingerprint={fingerprint}")


@app.command()
def dashboard() -> None:
    """Launch interactive dashboard for memory search and management."""
    try:
        from ..dashboard import DashboardApp

        app = DashboardApp()
        app.run()

    except ImportError as e:
        # The wheel and sdist exclude src/brainlayer/dashboard on purpose
        # (tests/test_engine_package_boundary.py), so an installed BrainLayer never has it.
        rprint(f"[red]Dashboard unavailable: {e}[/]")
        rprint(
            "[yellow]The dashboard ships only in a source checkout: in a BrainLayer clone, "
            "run `pip install -e .`, then `brainlayer dashboard`.[/]"
        )
        raise typer.Exit(1) from e
    except Exception as e:
        rprint(f"[red]Dashboard error: {e}[/]")
        raise typer.Exit(1) from e


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    n: int = typer.Option(5, "--num", "-n", help="Number of results", min=1, max=100),
    project: str = typer.Option(None, "--project", "-p", help="Filter by project"),
    content_type: str = typer.Option(None, "--type", "-t", help="Filter by content type"),
    agent_id: str = typer.Option(None, "--agent", help="Stable agent identifier for search ranking features"),
    text: bool = typer.Option(False, "--text", help="Use text-based search instead of semantic search"),
    hybrid: bool = typer.Option(
        True, "--hybrid/--no-hybrid", help="Use hybrid search (semantic + keyword). Default: hybrid"
    ),
) -> None:
    """Search the knowledge base (sqlite-vec). Uses hybrid search by default."""
    from ..cli_new import search_command

    search_command(query, n, project, content_type, agent_id, text, hybrid)


def _open_vector_store_for_cli():
    from ..vector_store import VectorStore

    return VectorStore(get_db_path())


@provenance_app.command("sweep")
def provenance_sweep(
    limit: int = typer.Option(100, "--limit", "-n", help="Maximum queued entities to resolve"),
    operational_evidence: bool = typer.Option(
        False,
        "--operational-evidence",
        help="Enable experimental OPERATIONAL-EVIDENCE for system-state attributes only",
    ),
) -> None:
    """Drain queued provenance resolutions and apply reversible supersedes."""
    from ..provenance_integration import sweep_provenance_queue

    store = _open_vector_store_for_cli()
    try:
        result = sweep_provenance_queue(
            store,
            limit=limit,
            enable_operational_evidence=operational_evidence,
        )
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    typer.echo(
        " ".join(
            [
                f"swept={result.swept}",
                f"superseded={result.superseded_count}",
                f"pending={result.pending_confirm_count}",
                f"skipped_personal={result.skipped_personal_count}",
            ]
        )
    )


@provenance_app.command("pending")
def provenance_pending() -> None:
    """List pending user confirmations from unanchored inferences."""
    from ..provenance_integration import list_pending_confirm

    store = _open_vector_store_for_cli()
    try:
        pending = list_pending_confirm(store)
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    if not pending:
        typer.echo("No pending provenance confirmations.")
        return
    for row in pending:
        typer.echo(
            f"{row['id']} · {row['entity']} · {row['attribute']} · {row['value']} · "
            f"chunk={row['chunk_id']} · confirm|reject"
        )


@provenance_app.command("confirm")
def provenance_confirm(claim_id: str = typer.Argument(..., help="Pending chunk_id or queue id to confirm")) -> None:
    """Promote a pending inference to direct authority and resolve its attribute."""
    from ..provenance_integration import confirm_pending

    store = _open_vector_store_for_cli()
    try:
        result = confirm_pending(store, claim_id)
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    if not result.entity_ids:
        for note in result.notes:
            typer.echo(note, err=True)
        raise typer.Exit(1)
    typer.echo(f"confirmed={claim_id} superseded={result.superseded_count} pending={result.pending_confirm_count}")


@provenance_app.command("reject")
def provenance_reject(claim_id: str = typer.Argument(..., help="Pending chunk_id or queue id to reject")) -> None:
    """Reject and reversibly archive a pending inference."""
    from ..provenance_integration import reject_pending

    store = _open_vector_store_for_cli()
    try:
        rejected = reject_pending(store, claim_id)
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    if not rejected:
        raise typer.Exit(1)
    typer.echo(f"rejected={claim_id}")


@agent_profile_app.command("show")
def agent_profile_show(agent_id: str = typer.Argument(..., help="Agent id to inspect")) -> None:
    """Show a stored agent ranking profile as JSON."""
    from ..vector_store import VectorStore

    db_path = get_db_path()
    if not db_path.exists():
        rprint(f"[yellow]No profile found for {agent_id}[/]")
        raise typer.Exit(1)

    store = VectorStore(db_path, readonly=True)
    try:
        profile = store.get_agent_profile(agent_id)
    finally:
        store.close()
    if profile is None:
        rprint(f"[yellow]No profile found for {agent_id}[/]")
        raise typer.Exit(1)
    typer.echo(json.dumps(profile, indent=2, sort_keys=True))


@agent_profile_app.command("set")
def agent_profile_set(
    agent_id: str = typer.Argument(..., help="Agent id to update"),
    json_file_or_stdin: str = typer.Argument(..., help="JSON file path, or '-' to read stdin"),
    notes: str | None = typer.Option(None, "--notes", help="Optional operator notes"),
) -> None:
    """Validate and persist an agent ranking profile."""
    from ..agent_profiles import load_profile_json
    from ..vector_store import VectorStore

    if json_file_or_stdin == "-":
        raw = sys.stdin.read()
    else:
        try:
            raw = Path(json_file_or_stdin).read_text()
        except (FileNotFoundError, PermissionError, OSError) as exc:
            rprint(f"[red]Could not read profile JSON:[/] {exc}")
            raise typer.Exit(2) from exc
    try:
        profile = load_profile_json(raw)
    except ValueError as exc:
        rprint(f"[red]Invalid profile:[/] {exc}")
        raise typer.Exit(1) from exc

    store = VectorStore(get_db_path())
    try:
        stored = store.set_agent_profile(agent_id, profile, notes=notes)
    finally:
        store.close()
    rprint(f"[green]Stored profile for {stored['agent_id']}[/]")


@app.command()
def context(
    chunk_id: str = typer.Argument(..., help="Chunk ID from a search result"),
    before: int = typer.Option(3, "--before", "-b", help="Chunks before target"),
    after: int = typer.Option(3, "--after", "-a", help="Chunks after target"),
) -> None:
    """Show surrounding conversation context for a search result."""
    try:
        from ..cli_new import _ensure_readonly_db_ready
        from ..vector_store import VectorStore

        rprint(f"[bold blue]זיכרון[/] - Context for chunk: [dim]{chunk_id[:40]}...[/]")

        with console.status("[bold green]Fetching context..."):
            db_path = get_db_path()
            _ensure_readonly_db_ready(db_path)
            store = VectorStore(db_path, readonly=True)
            try:
                result = store.get_context(chunk_id, before=before, after=after)
            finally:
                store.close()

        if result.get("error"):
            rprint(f"[yellow]{result['error']}[/]")
            return

        if not result.get("context"):
            rprint("[yellow]No context available for this chunk.[/]")
            return

        for chunk in result["context"]:
            marker = " [bold green]<< TARGET >>[/]" if chunk.get("is_target") else ""
            ctype = chunk.get("content_type", "unknown")
            if chunk.get("thinking"):
                ctype = f"{ctype}, agent thinking: not said aloud"
            pos = chunk.get("position", "?")
            rprint(f"\n[bold cyan]Position {pos}[/] [dim]({ctype})[/]{marker}")
            content = chunk.get("content", "")
            rprint(content[:1500] + ("..." if len(content) > 1500 else ""))
            rprint("[dim]---[/]")

    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command("health-check")
def health_check_command(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    state_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/health-check-state.json"),
        "--state-path",
        help="State file used to compare missing-vector progress between ticks.",
    ),
    socket_path: Path = typer.Option(Path("/tmp/brainbar.sock"), "--socket-path", help="BrainBar MCP socket path."),
    canary_query: str = typer.Option("agentopology", "--canary-query", help="brain_search canary query."),
    max_stalled_ticks: int = typer.Option(
        2,
        "--max-stalled-ticks",
        min=1,
        help="Number of unchanged missing-vector checks before alerting.",
    ),
    socket_timeout_seconds: Optional[float] = typer.Option(
        None,
        "--socket-timeout",
        min=0.5,
        help="Seconds to wait for the BrainBar socket canary (default: 10 s, hybrid search budget plus fallback margin).",
    ),
    heal: bool = typer.Option(False, "--heal/--no-heal", help="Kickstart launchd services for cheap self-heals."),
    watch_label: str = typer.Option("com.brainlayer.watch", "--watch-label", help="watch launchd label."),
    drain_label: str = typer.Option("com.brainlayer.drain", "--drain-label", help="drain launchd label."),
    health_check_label: str = typer.Option(
        "com.brainlayer.health-check", "--health-check-label", help="health-check launchd label."
    ),
    watch_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.watch.plist"),
        "--watch-plist-path",
        help="watch LaunchAgent plist path.",
    ),
    drain_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.drain.plist"),
        "--drain-plist-path",
        help="drain LaunchAgent plist path.",
    ),
    health_check_plist_path: Path = typer.Option(
        Path("~/Library/LaunchAgents/com.brainlayer.health-check.plist"),
        "--health-check-plist-path",
        help="health-check LaunchAgent plist path.",
    ),
    source_jsonl_globs: list[str] | None = typer.Option(
        None,
        "--source-jsonl-glob",
        help="Source JSONL glob used to detect active writes; repeatable.",
    ),
    pause_sentinel_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/pause.sentinel"),
        "--pause-sentinel-path",
        help="Pause sentinel path.",
    ),
    drain_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/drain-health.json"),
        "--drain-health-path",
        help="Drain health JSON path.",
    ),
    t3_health_path: Optional[Path] = typer.Option(
        None,
        "--t3-health-path",
        help="T3 ingestion health JSON path.",
    ),
    queue_dir: Path = typer.Option(Path("~/.brainlayer/queue"), "--queue-dir", help="Durable queue directory."),
    offsets_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/offsets.json"),
        "--offsets-path",
        help="Watcher offsets JSON path.",
    ),
    watcher_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/watcher-health.json"),
        "--watcher-health-path",
        help="Watcher health JSON path.",
    ),
    badge_state_path: Optional[Path] = typer.Option(
        None,
        "--badge-state-path",
        envvar="BRAINLAYER_BADGE_STATE_PATH",
        help="BrainBar badge state path; defaults beside the resolved database.",
    ),
    private_projects: bool = typer.Option(False, "--private", help="Show unusual project names locally (text only)."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Run the lightweight BrainLayer stability health-check."""
    from ..badge_state import badge_state_path as resolve_badge_state_path
    from ..health_check import (
        DEFAULT_SOCKET_TIMEOUT_SECONDS,
        HealthCheckConfig,
        health_event_logging,
        run_health_check,
    )
    from ..session_coverage import coverage_lines

    resolved_db_path = db or get_db_path()

    with health_event_logging(sys.stderr):
        result = run_health_check(
            HealthCheckConfig(
                db_path=resolved_db_path,
                state_path=state_path.expanduser(),
                private_projects=private_projects and not json_output,
                badge_state_path=(
                    badge_state_path.expanduser()
                    if badge_state_path is not None
                    else resolve_badge_state_path(resolved_db_path)
                ),
                socket_path=socket_path.expanduser(),
                canary_query=canary_query,
                watch_label=watch_label,
                drain_label=drain_label,
                health_check_label=health_check_label,
                watch_plist_path=watch_plist_path.expanduser(),
                drain_plist_path=drain_plist_path.expanduser(),
                health_check_plist_path=health_check_plist_path.expanduser(),
                source_jsonl_globs=source_jsonl_globs
                if source_jsonl_globs is not None
                else HealthCheckConfig().source_jsonl_globs,
                pause_sentinel_path=pause_sentinel_path.expanduser(),
                drain_health_path=drain_health_path.expanduser(),
                t3_health_path=t3_health_path,
                queue_dir=queue_dir.expanduser(),
                offsets_path=offsets_path.expanduser(),
                watcher_health_path=watcher_health_path.expanduser(),
                heal=heal,
                socket_timeout_seconds=(
                    DEFAULT_SOCKET_TIMEOUT_SECONDS if socket_timeout_seconds is None else socket_timeout_seconds
                ),
                max_stalled_ticks=max_stalled_ticks,
            )
        )
    payload = result.to_dict()
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
    else:
        status = "ok" if result.ok else "unhealthy"
        rprint(f"[bold]{status}[/] missing_vectors={result.missing_vectors} canary_ok={result.canary_ok}")
        for issue in result.issues:
            rprint(f"[red]{issue.severity}[/] {issue.code}: {issue.message}")
        for action in result.actions:
            rprint(f"[yellow]action[/] {action}")
        for note in [*result.session_coverage_notes, *filter(None, [result.fast_search_note])]:
            rprint(f"[yellow]note[/] {note}")
        if result.project_name_note:
            names = json.dumps(result.private_project_names) if result.private_project_names else ""
            typer.echo(f"{result.project_name_note} {names}".rstrip())
        for line in coverage_lines(result.session_coverage):
            typer.echo(line)
    raise typer.Exit(0 if result.ok else 1)


def _run_doctor_cli(config):
    from ..doctor import run_doctor

    return run_doctor(config)


DEFAULT_STATUS_DOCTOR_TIMEOUT_SECONDS = 12.0
DEFAULT_STATUS_DOCTOR_ROUNDTRIP_TIMEOUT_SECONDS = 3.0
DEFAULT_STATUS_DOCTOR_QUEUE_SAMPLE_SECONDS = 1.0
DEFAULT_STATUS_SQLITE_PROGRESS_TIMEOUT_SECONDS = 2.0


class StatusDoctorTimeoutError(TimeoutError):
    pass


_STATUS_DOCTOR_CHILD_CODE = r"""
import json
import os
import sys
from pathlib import Path

from brainlayer.doctor import DoctorConfig, run_doctor


def _float_env(name):
    return float(os.environ[name])


def _bool_env(name):
    return os.environ[name].lower() in {"1", "true", "yes", "on"}


try:
    config = DoctorConfig(
        db_path=Path(os.environ["BRAINLAYER_STATUS_DOCTOR_DB"]),
        queue_dir=Path(os.environ["BRAINLAYER_STATUS_DOCTOR_QUEUE_DIR"]),
        watcher_health_path=Path(os.environ["BRAINLAYER_STATUS_DOCTOR_WATCHER_HEALTH"]),
        drain_health_path=Path(os.environ["BRAINLAYER_STATUS_DOCTOR_DRAIN_HEALTH"]),
        roundtrip_timeout_seconds=_float_env("BRAINLAYER_STATUS_DOCTOR_ROUNDTRIP_TIMEOUT_SECONDS"),
        roundtrip_probe_enabled=_bool_env("BRAINLAYER_STATUS_DOCTOR_ROUNDTRIP_PROBE_ENABLED"),
        queue_movement_sample_seconds=_float_env("BRAINLAYER_STATUS_DOCTOR_QUEUE_SAMPLE_SECONDS"),
        mcp_config_check_enabled=False,
    )
    print(json.dumps(run_doctor(config).to_dict(), sort_keys=True))
except BaseException as exc:
    print(json.dumps({"__status_doctor_error__": f"{type(exc).__name__}: {exc}"}), file=sys.stdout)
    raise SystemExit(2)
"""


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value > 0 and math.isfinite(value) else default


def _status_doctor_timeout_seconds() -> float:
    return _positive_float_env("BRAINLAYER_STATUS_DOCTOR_TIMEOUT_SECONDS", DEFAULT_STATUS_DOCTOR_TIMEOUT_SECONDS)


def _status_doctor_roundtrip_timeout_seconds() -> float:
    return _positive_float_env(
        "BRAINLAYER_STATUS_DOCTOR_ROUNDTRIP_TIMEOUT_SECONDS",
        DEFAULT_STATUS_DOCTOR_ROUNDTRIP_TIMEOUT_SECONDS,
    )


def _status_doctor_queue_sample_seconds() -> float:
    return _positive_float_env(
        "BRAINLAYER_STATUS_DOCTOR_QUEUE_SAMPLE_SECONDS",
        DEFAULT_STATUS_DOCTOR_QUEUE_SAMPLE_SECONDS,
    )


def _status_sqlite_progress_timeout_seconds() -> float:
    return _positive_float_env(
        "BRAINLAYER_STATUS_SQLITE_PROGRESS_TIMEOUT_SECONDS",
        DEFAULT_STATUS_SQLITE_PROGRESS_TIMEOUT_SECONDS,
    )


def _status_doctor_result_from_payload(payload: dict[str, Any]) -> SimpleNamespace:
    issues = [
        SimpleNamespace(
            code=str(issue.get("code", "unknown")),
            severity=str(issue.get("severity", "unknown")),
            message=str(issue.get("message", "")),
            details=issue.get("details", {}) or {},
        )
        for issue in payload.get("issues", [])
        if isinstance(issue, dict)
    ]
    return SimpleNamespace(
        ok=bool(payload.get("ok", False)),
        exit_code=int(payload.get("exit_code", 1 if not payload.get("ok") else 0)),
        issues=issues,
        roundtrip_latency_seconds=payload.get("roundtrip_latency_seconds"),
    )


def _status_doctor_child_env(config) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "BRAINLAYER_STATUS_DOCTOR_DB": str(config.db_path),
            "BRAINLAYER_STATUS_DOCTOR_QUEUE_DIR": str(config.queue_dir),
            "BRAINLAYER_STATUS_DOCTOR_WATCHER_HEALTH": str(config.watcher_health_path),
            "BRAINLAYER_STATUS_DOCTOR_DRAIN_HEALTH": str(config.drain_health_path),
            "BRAINLAYER_STATUS_DOCTOR_ROUNDTRIP_TIMEOUT_SECONDS": str(config.roundtrip_timeout_seconds),
            "BRAINLAYER_STATUS_DOCTOR_ROUNDTRIP_PROBE_ENABLED": "1" if config.roundtrip_probe_enabled else "0",
            "BRAINLAYER_STATUS_DOCTOR_QUEUE_SAMPLE_SECONDS": str(config.queue_movement_sample_seconds),
        }
    )
    return env


def _status_doctor_payload_from_stdout(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("doctor returned a malformed verdict") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("doctor returned a malformed verdict")
        return payload
    raise RuntimeError("doctor exited without a verdict")


def _run_status_doctor_cli(config, *, timeout_seconds: float | None = None):
    timeout = timeout_seconds if timeout_seconds is not None else _status_doctor_timeout_seconds()
    command = [sys.executable, "-c", _STATUS_DOCTOR_CHILD_CODE]
    try:
        completed = subprocess.run(
            command,
            env=_status_doctor_child_env(config),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise StatusDoctorTimeoutError(f"doctor timed out after {timeout:g}s") from exc
    try:
        payload = _status_doctor_payload_from_stdout(completed.stdout)
    except RuntimeError as exc:
        stderr = completed.stderr.strip()
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(f"{exc} (exit code {completed.returncode}){detail}") from exc
    if "__status_doctor_error__" in payload:
        raise RuntimeError(str(payload["__status_doctor_error__"]))
    return _status_doctor_result_from_payload(payload)


@app.command("rerank-model")
def rerank_model_command(
    check: bool = typer.Option(False, "--check", help="Verify the cached files offline."),
    fetch: bool = typer.Option(False, "--fetch", help="Download and verify the pinned public model."),
) -> None:
    """Check or fetch the optional local search reranker."""
    from .. import rerank

    if check == fetch:
        raise typer.BadParameter("Choose either --check or --fetch")
    try:
        path = rerank.check(fetch=fetch)
    except rerank.WrongHash as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    except Exception as exc:
        typer.echo(
            f"Reranker unavailable ({type(exc).__name__}). Run brainlayer rerank-model --fetch to install.", err=True
        )
        raise typer.Exit(1) from None
    typer.echo(f"Verified {rerank.MODEL} at {path}")


@app.command("doctor")
def doctor_command(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    queue_dir: Path = typer.Option(Path("~/.brainlayer/queue"), "--queue-dir", help="Durable queue directory."),
    watcher_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/watcher-health.json"),
        "--watcher-health-path",
        help="Watcher health JSON path.",
    ),
    drain_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/drain-health.json"),
        "--drain-health-path",
        help="Drain health JSON path.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    read_only: bool = typer.Option(False, "--read-only", help="Skip the write probe and suppress alarm emission."),
    no_mcp_config_check: bool = typer.Option(
        False,
        "--no-mcp-config-check",
        help="Skip owned MCP config shape checks (socket migration gate).",
    ),
) -> None:
    """Run BrainLayer diagnostics. Use --read-only for inspection."""
    from ..doctor import DoctorConfig

    result = _run_doctor_cli(
        DoctorConfig(
            db_path=db.expanduser() if db else get_db_path(),
            queue_dir=queue_dir.expanduser(),
            watcher_health_path=watcher_health_path.expanduser(),
            drain_health_path=drain_health_path.expanduser(),
            mcp_config_check_enabled=not no_mcp_config_check,
            read_only=read_only,
        )
    )
    payload = result.to_dict()
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
    else:
        status = "ok" if result.ok else "unhealthy"
        rprint(
            f"[bold]{status}[/] chunks={result.chunk_count} "
            f"recent_unvectored={result.recent_unvectored_chunks} queue={result.queue_count}"
        )
        if result.cli_path_shadow and result.cli_path_shadow["state"] == "skipped":
            rprint(f"CLI PATH check skipped: {result.cli_path_shadow['reason']}")
        if result.personal_number_mask:
            mask = result.personal_number_mask
            behind = {True: "yes", False: "no"}.get(mask["brainbar_restart_needed"], "unknown")
            rprint(f"personal number mask: {mask['value']} ({mask['source']}); BrainBar restart needed: {behind}")
        for issue in result.issues:
            color = "red" if issue.severity == "fatal" else "yellow"
            rprint(f"[{color}]{issue.severity.upper()}[/] {issue.code}: {issue.message}")
    raise typer.Exit(result.exit_code)


@app.command("drain")
def drain_command(
    batch_size: int = typer.Option(50, "--batch-size", help="Queue files to consider per cycle.", min=1),
    interval: float = typer.Option(0.5, "--interval", help="Daemon sleep interval in seconds.", min=0.0),
    once: bool = typer.Option(False, "--once", help="Run one drain cycle and exit."),
    daemon: bool = typer.Option(False, "--daemon", help="Run continuously until interrupted."),
    burn: bool = typer.Option(False, "--burn", help="Use burn-drain mode for stale enrichment cleanup."),
    max_events_per_transaction: int = typer.Option(
        100,
        "--max-events-per-transaction",
        help="Maximum burn-drain events per transaction.",
        min=1,
    ),
) -> None:
    """Drain the durable write queue through the single writer."""
    from ..drain import burn_drain_once, drain_once, run_daemon

    if daemon and once:
        raise typer.BadParameter("--daemon and --once are mutually exclusive")
    if burn:
        result = burn_drain_once(batch_size=batch_size, max_events_per_transaction=max_events_per_transaction)
        typer.echo(json.dumps(result.__dict__, sort_keys=True))
        return
    if daemon:
        from ..parent_death import install_parent_death_watcher

        install_parent_death_watcher()
        try:
            from ..deploy_drift import record_launch_from_environment

            record_launch_from_environment()
        except Exception:
            logging.getLogger(__name__).debug("Failed to record drain launch provenance", exc_info=True)
        run_daemon(interval=interval, batch_size=batch_size)
        return

    drained = drain_once(batch_size=batch_size)
    typer.echo(str(drained))


@app.command("p0-counter")
def p0_counter_command() -> None:
    """Run the daily P0 longitudinal counter once."""
    from ..p0_longitudinal_count import main as run_p0_counter

    raise typer.Exit(code=run_p0_counter())


def _status_count_unembedded(db_path: Path) -> int | None:
    if not db_path.exists():
        return None
    uri = readonly_uri(db_path)
    with sqlite3.connect(uri, uri=True, timeout=1.0) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 1000")
        deadline = time.monotonic() + _status_sqlite_progress_timeout_seconds()

        def progress() -> int:
            return 1 if time.monotonic() >= deadline else 0

        progress_setter = getattr(conn, "set_progress_handler", None)
        if progress_setter is not None:
            progress_setter(progress, 1000)
        try:
            row = conn.execute(
                """
                SELECT COUNT(*)
                FROM chunks c
                LEFT JOIN chunk_vectors_rowids r ON c.id = r.id
                WHERE r.id IS NULL
                  AND c.content IS NOT NULL
                  AND c.content != ''
                  AND (c.archived_at IS NULL OR c.archived_at = '')
                  AND c.superseded_by IS NULL
                  AND c.aggregated_into IS NULL
                """
            ).fetchone()
        except sqlite3.Error:
            return None
        finally:
            if progress_setter is not None:
                progress_setter(None, 0)
    return int(row[0]) if row else None


def _status_queue_depth_by_source(queue_path: Path) -> dict[str, int] | None:
    try:
        if not queue_path.exists():
            return {}
        counts: dict[str, int] = {}
        for path in queue_path.glob("*.jsonl"):
            source = _status_queue_file_source(path)
            counts[source] = counts.get(source, 0) + 1
        return dict(sorted(counts.items()))
    except OSError:
        return None


def _status_queue_file_source(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8") as handle:
            first_line = handle.readline().strip()
        if first_line:
            data = json.loads(first_line)
            source = str(data.get("source") or "").strip()
            if source:
                return source
    except (OSError, json.JSONDecodeError, AttributeError, UnicodeDecodeError):
        pass
    stem = path.stem
    source = stem.rsplit("-", 1)[0]
    return source or stem or "unknown"


def _status_count_pending_store_lines(db_path: Path) -> int | None:
    pending_path = db_path.parent / "pending-stores.jsonl"
    try:
        if not pending_path.exists():
            return 0
        # Replay retains damaged records. Count them without decoding or rewriting them.
        with pending_path.open("rb") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return None


def _status_fallback_replay(gits_root: Path, scopes_path: Path) -> dict[str, Any]:
    from ..fallback_replay import inventory_fallbacks, load_scope_map

    try:
        inventory = inventory_fallbacks(gits_root.expanduser(), scope_map=load_scope_map(scopes_path.expanduser()))
    except Exception as exc:
        return {
            "green": False,
            "status": "error",
            "error": str(exc),
            "structured_count": None,
            "pending_count": None,
            "legacy_count": None,
            "pending_sample": [],
            "legacy_sample": [],
        }
    payload = inventory.summary(sample_limit=20)
    payload["status"] = "clear" if payload["green"] else "debt"
    payload["gits_root"] = str(gits_root.expanduser())
    payload["scopes"] = str(scopes_path.expanduser())
    return payload


def _status_expected_watch_providers() -> list[str]:
    from ..watcher import default_watch_roots

    return sorted({root.provider for root in default_watch_roots()})


def _status_watcher_freshness(
    watcher_snapshot: object,
    *,
    max_age_seconds: int = 300,
) -> dict[str, object]:
    if not isinstance(watcher_snapshot, dict):
        return {"fresh": False, "status": "missing", "age_seconds": None, "max_age_seconds": max_age_seconds}
    raw_updated_at = watcher_snapshot.get("updated_at")
    if not isinstance(raw_updated_at, str) or not raw_updated_at.strip():
        return {"fresh": False, "status": "missing_updated_at", "age_seconds": None, "max_age_seconds": max_age_seconds}
    try:
        updated_at = datetime.fromisoformat(raw_updated_at.replace("Z", "+00:00"))
    except ValueError:
        return {"fresh": False, "status": "invalid_updated_at", "age_seconds": None, "max_age_seconds": max_age_seconds}
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    age_seconds = max(0, int((datetime.now(UTC) - updated_at.astimezone(UTC)).total_seconds()))
    fresh = age_seconds <= max_age_seconds
    return {
        "fresh": fresh,
        "status": "fresh" if fresh else "stale",
        "age_seconds": age_seconds,
        "max_age_seconds": max_age_seconds,
    }


def _status_queue_oldest_age_seconds(queue_path: Path) -> int | None:
    try:
        if not queue_path.exists():
            return 0
        mtimes = [path.stat().st_mtime for path in queue_path.glob("*.jsonl") if path.is_file()]
    except OSError:
        return None
    if not mtimes:
        return 0
    return max(0, int(datetime.now(UTC).timestamp() - min(mtimes)))


def _status_issue_to_dict(issue: object) -> dict[str, Any]:
    raw = getattr(issue, "__dict__", {})
    return {
        "code": str(getattr(issue, "code", raw.get("code", "unknown"))),
        "severity": str(getattr(issue, "severity", raw.get("severity", "unknown"))),
        "message": str(getattr(issue, "message", raw.get("message", ""))),
        "details": getattr(issue, "details", raw.get("details", {})) or {},
    }


def _status_doctor_gate(
    doctor_result: object | None,
    doctor_error: str | None,
    doctor_error_code: str = "status_doctor_failed",
    *,
    roundtrip_probe_enabled: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if doctor_error is not None:
        doctor_gate = {
            "checked": True,
            "ok": False,
            "error": doctor_error,
            "issues": [
                {
                    "code": doctor_error_code,
                    "severity": "fatal",
                    "message": doctor_error,
                    "details": {},
                }
            ],
        }
        if roundtrip_probe_enabled:
            vector_roundtrip = {
                "checked": True,
                "status": "failed",
                "issue": doctor_gate["issues"][0],
                "latency_seconds": None,
            }
        else:
            vector_roundtrip = {
                "checked": False,
                "status": "not_checked_status_doctor_error",
                "blocked_by": doctor_gate["issues"][0],
                "green_gate": "Run `brainlayer doctor --json` for a full vector roundtrip probe.",
            }
        return doctor_gate, vector_roundtrip

    if doctor_result is None:
        return (
            {"checked": False, "ok": None, "issues": []},
            {
                "checked": False,
                "status": "not_checked_by_status",
                "green_gate": "Run `brainlayer status --check-doctor --json` or `brainlayer doctor --json`.",
            },
        )

    issues = [_status_issue_to_dict(issue) for issue in (getattr(doctor_result, "issues", None) or [])]
    roundtrip_issue = next((issue for issue in issues if issue.get("code") == "roundtrip_vector_probe_failed"), None)
    latency = getattr(doctor_result, "roundtrip_latency_seconds", None)
    doctor_ok = bool(getattr(doctor_result, "ok", False))
    doctor_gate = {
        "checked": True,
        "ok": doctor_ok,
        "exit_code": int(getattr(doctor_result, "exit_code", 1 if not doctor_ok else 0)),
        "issues": issues,
    }
    vector_roundtrip = {
        "checked": latency is not None or roundtrip_issue is not None,
        "status": "failed" if roundtrip_issue else ("passed" if latency is not None else "skipped_by_status_doctor"),
        "latency_seconds": latency,
    }
    if latency is None and roundtrip_issue is None:
        vector_roundtrip["green_gate"] = "Run `brainlayer doctor --json` for the write-probe vector roundtrip."
    if roundtrip_issue:
        vector_roundtrip["issue"] = roundtrip_issue
    return doctor_gate, vector_roundtrip


def _status_queue_health(
    *,
    queue_depth: int | None,
    queue_oldest_age_seconds: int | None,
    drain_freshness: dict[str, object],
    fresh_tail_count: int = 25,
    fresh_tail_max_age_seconds: int = 300,
) -> dict[str, object]:
    if queue_depth is None:
        return {"green": False, "status": "unknown", "reason": "queue_depth_unknown"}
    if queue_depth == 0:
        return {
            "green": True,
            "status": "empty",
            "oldest_age_seconds": queue_oldest_age_seconds,
            "fresh_tail_count": fresh_tail_count,
            "fresh_tail_max_age_seconds": fresh_tail_max_age_seconds,
        }
    fresh_tail = (
        queue_depth <= fresh_tail_count
        and queue_oldest_age_seconds is not None
        and queue_oldest_age_seconds <= fresh_tail_max_age_seconds
        and drain_freshness.get("fresh") is True
    )
    return {
        "green": fresh_tail,
        "status": "draining" if fresh_tail else "backlog",
        "oldest_age_seconds": queue_oldest_age_seconds,
        "fresh_tail_count": fresh_tail_count,
        "fresh_tail_max_age_seconds": fresh_tail_max_age_seconds,
        "drain_fresh": drain_freshness.get("fresh"),
    }


def _status_queue_health_with_doctor(queue_health: dict[str, object], doctor_gate: dict[str, Any]) -> dict[str, object]:
    if doctor_gate.get("checked") is not True or doctor_gate.get("ok") is not True:
        return queue_health
    moving_issue = None
    for issue in doctor_gate.get("issues", []):
        if issue.get("code") == "queue_backed_up_but_moving":
            moving_issue = issue
            break
    if moving_issue is None:
        return queue_health
    updated = dict(queue_health)
    updated.update(
        {
            "green": True,
            "status": "moving_backlog",
            "warning": True,
            "doctor_issue": moving_issue,
        }
    )
    return updated


@app.command("status")
def status_command(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    queue_dir: Path = typer.Option(Path("~/.brainlayer/queue"), "--queue-dir", help="Durable queue directory."),
    drain_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/drain-health.json"),
        "--drain-health-path",
        help="Drain health JSON path.",
    ),
    watcher_health_path: Path = typer.Option(
        Path("~/.local/share/brainlayer/watcher-health.json"),
        "--watcher-health-path",
        help="Watcher health JSON path.",
    ),
    check_doctor: bool = typer.Option(
        False,
        "--check-doctor",
        help="Run the bounded read-mostly doctor gate before computing operational_green.",
    ),
    fallback_gits_root: Path = typer.Option(
        Path("~/Gits"),
        "--fallback-gits-root",
        help="Repo root scanned for docs.local BrainLayer fallback replay debt.",
    ),
    fallback_scopes: Path = typer.Option(
        Path("~/.config/brainlayer/scopes.yaml"),
        "--fallback-scopes",
        help="Scopes file used to attribute docs.local fallback replay debt.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Show a lightweight BrainLayer transport status snapshot."""
    db_path = (db or get_db_path()).expanduser()
    queue_path = queue_dir.expanduser()
    drain_health = drain_health_path.expanduser()
    watcher_health = watcher_health_path.expanduser()

    try:
        queue_depth = len(list(queue_path.glob("*.jsonl"))) if queue_path.exists() else 0
    except OSError:
        queue_depth = None
    try:
        held_queue_files = sum(1 for path in queue_path.glob("*.jsonl.held") if path.is_file())
    except OSError:
        held_queue_files = None
    queue_depth_by_source = _status_queue_depth_by_source(queue_path)
    queue_oldest_age_seconds = _status_queue_oldest_age_seconds(queue_path)
    pending_store_lines = _status_count_pending_store_lines(db_path)
    try:
        unembedded = _status_count_unembedded(db_path)
    except sqlite3.Error:
        unembedded = None
    try:
        drain_snapshot = json.loads(drain_health.read_text(encoding="utf-8")) if drain_health.exists() else None
    except (OSError, json.JSONDecodeError):
        drain_snapshot = None
    try:
        watcher_snapshot = json.loads(watcher_health.read_text(encoding="utf-8")) if watcher_health.exists() else None
    except (OSError, json.JSONDecodeError):
        watcher_snapshot = None

    expected_watch_providers = _status_expected_watch_providers()
    watcher_providers = []
    watcher_alerting = None
    watcher_db_probe_failed = None
    if isinstance(watcher_snapshot, dict):
        raw_providers = watcher_snapshot.get("providers")
        if isinstance(raw_providers, list):
            watcher_providers = sorted(str(provider) for provider in raw_providers)
        watcher_alerting = bool(watcher_snapshot.get("alerting"))
        watcher_db_probe_failed = bool(watcher_snapshot.get("db_probe_failed"))
    watcher_missing_providers = sorted(set(expected_watch_providers) - set(watcher_providers))
    watcher_freshness = _status_watcher_freshness(watcher_snapshot)
    drain_freshness = _status_watcher_freshness(drain_snapshot)
    queue_health = _status_queue_health(
        queue_depth=queue_depth,
        queue_oldest_age_seconds=queue_oldest_age_seconds,
        drain_freshness=drain_freshness,
    )
    doctor_result = None
    doctor_error = None
    doctor_error_code = "status_doctor_failed"
    doctor_roundtrip_probe_enabled = False
    if check_doctor:
        from ..doctor import DoctorConfig

        try:
            doctor_result = _run_status_doctor_cli(
                DoctorConfig(
                    db_path=db_path,
                    queue_dir=queue_path,
                    watcher_health_path=watcher_health,
                    drain_health_path=drain_health,
                    roundtrip_timeout_seconds=_status_doctor_roundtrip_timeout_seconds(),
                    roundtrip_probe_enabled=doctor_roundtrip_probe_enabled,
                    queue_movement_sample_seconds=_status_doctor_queue_sample_seconds(),
                )
            )
        except TimeoutError as exc:
            doctor_error = str(exc)
            doctor_error_code = "status_doctor_timeout"
        except Exception as exc:
            doctor_error = str(exc)
    doctor_gate, vector_roundtrip = _status_doctor_gate(
        doctor_result,
        doctor_error,
        doctor_error_code,
        roundtrip_probe_enabled=doctor_roundtrip_probe_enabled,
    )
    queue_health = _status_queue_health_with_doctor(queue_health, doctor_gate)
    queue_green = queue_health["green"] is True if check_doctor else queue_depth == 0
    fallback_replay = _status_fallback_replay(fallback_gits_root, fallback_scopes)
    operational_green = all(
        (
            db_path.exists(),
            queue_green,
            unembedded == 0,
            pending_store_lines == 0,
            fallback_replay.get("green") is True,
            not watcher_missing_providers,
            watcher_freshness["fresh"] is True,
            watcher_alerting is False,
            watcher_db_probe_failed is False,
            doctor_gate["checked"] is True,
            doctor_gate["ok"] is True,
        )
    )

    payload = {
        "db": str(db_path),
        "db_exists": db_path.exists(),
        "queue_depth": queue_depth,
        "held_queue_files": held_queue_files,
        "queue_depth_by_source": queue_depth_by_source,
        "queue_oldest_age_seconds": queue_oldest_age_seconds,
        "queue_health": queue_health,
        "pending_store_lines": pending_store_lines,
        "unembedded_chunks": unembedded,
        "drain_health": drain_snapshot,
        "drain_freshness": drain_freshness,
        "watcher_health": watcher_snapshot,
        "watcher_freshness": watcher_freshness,
        "expected_watch_providers": expected_watch_providers,
        "watcher_missing_providers": watcher_missing_providers,
        "doctor_gate": doctor_gate,
        "vector_roundtrip": vector_roundtrip,
        "fallback_replay": fallback_replay,
        "operational_green": operational_green,
    }
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
        return

    rprint(f"[bold]DB:[/] {payload['db']} ({'present' if payload['db_exists'] else 'missing'})")
    rprint(f"[bold]Held queue files:[/] {held_queue_files if held_queue_files is not None else 'unknown'}")
    rprint(f"[bold]Queue depth:[/] {queue_depth if queue_depth is not None else 'unknown'}")
    rprint(f"[bold]Pending store lines:[/] {pending_store_lines if pending_store_lines is not None else 'unknown'}")
    rprint(
        "[bold]Fallback replay debt:[/] "
        f"{fallback_replay.get('pending_count', 'unknown')} pending structured, "
        f"{fallback_replay.get('legacy_count', 'unknown')} legacy"
    )
    if fallback_replay.get("held_count"):
        typer.echo(f"{fallback_replay['held_count']} held fallback paths")
        for path, reason in fallback_replay["held"].items():
            typer.echo(f"HELD {path!r} ({reason})")
        typer.echo(fallback_replay["held_action"])
    rprint(f"[bold]Unembedded chunks:[/] {unembedded if unembedded is not None else 'unknown'}")
    if watcher_missing_providers:
        rprint(f"[bold]Watcher missing providers:[/] {', '.join(watcher_missing_providers)}")
    if drain_snapshot:
        rprint(f"[bold]Drain cycles:[/] {drain_snapshot.get('drain_cycles', 'unknown')}")
        rprint(f"[bold]Drained total:[/] {drain_snapshot.get('drained_total', 'unknown')}")


@app.command("reembed-backfill")
def reembed_backfill_command(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    batch_size: int = typer.Option(64, "--batch-size", help="Model encode batch size", min=1),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum chunks to embed in this run", min=1),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count pending chunks without loading the model"),
    include_inactive: bool = typer.Option(
        False,
        "--include-inactive",
        help="Also embed archived, superseded, and aggregated chunks",
    ),
    progress_every: int = typer.Option(10, "--progress-every", help="Log progress every N batches", min=1),
    model_name: str = typer.Option("BAAI/bge-large-en-v1.5", "--model", help="Sentence-transformers model name"),
    skip_heavy_ml_check: bool = typer.Option(
        False,
        "--skip-heavy-ml-check",
        help="Bypass the local heavy-ML process mutex check",
    ),
) -> None:
    """Batch-embed active chunks that are missing semantic vectors."""
    from ..reembed_backfill import find_heavy_ml_processes, run_reembed_backfill
    from ..vector_repair import VectorRepairError, refuse_foreign_model

    try:
        refuse_foreign_model(model_name)
    except VectorRepairError as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from None

    db_path = db or get_db_path()
    if not dry_run:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not dry_run and not skip_heavy_ml_check:
        conflicts = find_heavy_ml_processes()
        if conflicts:
            rprint("[red]Heavy-ML mutex blocked reembed-backfill.[/]")
            rprint("[yellow]Stop these processes or rerun only when they are idle:[/]")
            for conflict in conflicts:
                rprint(f"  {conflict}")
            raise typer.Exit(2)

    result = run_reembed_backfill(
        db_path=db_path,
        model_name=model_name,
        batch_size=batch_size,
        limit=limit,
        dry_run=dry_run,
        include_inactive=include_inactive,
        progress_every=progress_every,
    )

    scope = "all chunks" if include_inactive else "active chunks"
    if dry_run:
        rprint(f"Unvectored {scope}: {result.before_count}")
        return

    rprint(f"Before unvectored {scope}: {result.before_count}")
    rprint(f"After unvectored {scope}: {result.after_count}")
    rprint(f"Processed: {result.processed}")
    rprint(f"Failed: {result.failed}")
    if result.skipped:
        rprint(f"Skipped (changed during the run, run again): {result.skipped}")
    rprint(f"Throughput: {result.chunks_per_second:.1f} chunks/sec")
    rprint(f"Wall-clock: {result.elapsed_seconds:.1f}s")
    if result.failed:
        rprint("Check the write warnings, fix the cause, then rerun reembed-backfill.")
        raise typer.Exit(1)


repair_vectors_app = typer.Typer(
    help="Repair notes whose stored vector came from another model (census, run, check, undo)"
)
app.add_typer(repair_vectors_app, name="repair-vectors")
_REPAIR_FILE_HELP = "Private repair file (mode 0600): the row list, and the old vectors for undo"


def _repair_vectors(action: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> None:
    """Run one step and print counts only: never ids, text or paths."""
    from ..vector_repair import VectorRepairError

    try:
        result = action(*args, **kwargs)
    except VectorRepairError as exc:
        typer.echo(f"Refused: {exc}", err=True)
        raise typer.Exit(2) from None
    for key, value in result.items():
        typer.echo(f"{key}: {value}")


@repair_vectors_app.command("census")
def repair_vectors_census(
    repair_file: Path = typer.Option(..., "--file", help=_REPAIR_FILE_HELP),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
) -> None:
    """Find the notes and write a new repair file. Reads the store only."""
    from ..vector_repair import census

    _repair_vectors(census, db or get_db_path(), repair_file)


@repair_vectors_app.command("run")
def repair_vectors_run(
    repair_file: Path = typer.Option(..., "--file", help=_REPAIR_FILE_HELP),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    apply: bool = typer.Option(False, "--apply", help="Write. Without it, only count what would be repaired"),
    limit: Optional[int] = typer.Option(None, "--limit", help="Repair at most this many notes", min=1),
    write_batch: int = typer.Option(16, "--write-batch", help="Notes per write transaction", min=1, max=256),
    pause_ms: int = typer.Option(50, "--pause-ms", help="Gap left for other writers after each write", min=0),
    skip_heavy_ml_check: bool = typer.Option(
        False, "--skip-heavy-ml-check", help="Bypass the local heavy-ML process mutex check"
    ),
    allow_mass_change: bool = typer.Option(
        False, "--allow-mass-change", help="Go on although the census lists more than 15% of the active notes"
    ),
) -> None:
    """Re-embed the listed notes. Dry run by default; run it again to continue."""
    if apply and not skip_heavy_ml_check:
        from ..reembed_backfill import find_heavy_ml_processes

        if conflicts := len(find_heavy_ml_processes()):
            typer.echo(f"Refused: {conflicts} other heavy-ML process(es) running", err=True)
            raise typer.Exit(2)
    from ..vector_repair import repair

    _repair_vectors(
        repair,
        db or get_db_path(),
        repair_file,
        apply=apply,
        limit=limit,
        write_batch=write_batch,
        pause=pause_ms / 1000,
        allow_mass_change=allow_mass_change,
        on_progress=lambda done, total: typer.echo(f"repaired {done} of {total}", err=True),
    )


@repair_vectors_app.command("check")
def repair_vectors_check(
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
) -> None:
    """Count the active notes whose float or binary vector is wrong or missing. Reads the store only."""
    from ..vector_repair import check

    _repair_vectors(check, db or get_db_path())


@repair_vectors_app.command("undo")
def repair_vectors_undo(
    repair_file: Path = typer.Option(..., "--file", help=_REPAIR_FILE_HELP),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to brainlayer.db"),
    apply: bool = typer.Option(False, "--apply", help="Write. Without it, only count what would be restored"),
) -> None:
    """Put the old vectors back where the repair's are still in place, untouched. Dry run by default."""
    from ..vector_repair import undo

    _repair_vectors(
        undo,
        db or get_db_path(),
        repair_file,
        apply=apply,
        on_integrity_check=lambda: typer.echo("Checking repair file integrity before undo.", err=True),
    )


# Known project renames/aliases - map old names to canonical names
# Example: pre-monorepo standalone repos → monorepo
PROJECT_ALIASES: dict[str, str] = {
    # Add your project aliases here.
    # Example: "my-old-repo": "my-project",
}

# Sub-package prefixes that should resolve to parent repo
# Example: "my-project-packages-api": "my-project"
_MONOREPO_PACKAGES: dict[str, str] = {
    "my-project-api": "my-project",
    "rudy-monorepo-apps-jem": "rudy-monorepo",
    "app-b-apps-public": "app-b",
}

# Regex for worktree/nightshift suffixes
_WORKTREE_SUFFIX = _re.compile(r"^(.+?)(?:-nightshift-\d+|-worktrees-.+|-haiku)$")


def _normalize_project_name(raw_name: str) -> str:
    """Normalize a raw project folder name to a clean canonical name.

    Used during indexing to store clean names in the database.
    Handles: path prefixes, sub-packages, worktree suffixes, aliases.
    """
    # First clean the path-style name (strips -Users-username-Gits- etc.)
    cleaned = _clean_project_name(raw_name)

    # Strip worktree/nightshift suffixes
    m = _WORKTREE_SUFFIX.match(cleaned)
    if m:
        cleaned = m.group(1)

    # Check sub-package mappings
    if cleaned in _MONOREPO_PACKAGES:
        return _MONOREPO_PACKAGES[cleaned]

    # Check aliases (pre-monorepo standalone repos)
    if cleaned in PROJECT_ALIASES:
        return PROJECT_ALIASES[cleaned]

    return cleaned


@app.command()
def review(
    limit: int = typer.Option(20, "--limit", "-n", help="Number of low-confidence chunks to review"),
    threshold: float = typer.Option(0.6, "--threshold", "-t", help="Confidence threshold"),
) -> None:
    """Review low-confidence auto-tagged chunks and correct labels."""
    try:
        import json
        from pathlib import Path

        from ..vector_store import VectorStore

        db_path = get_db_path()
        store = VectorStore(db_path)
        cursor = store.conn.cursor()

        # Count tagged chunks
        total = store.count()
        tagged = list(cursor.execute("SELECT COUNT(*) FROM chunks WHERE tags IS NOT NULL AND tags != '[]'"))[0][0]
        low_conf = list(
            cursor.execute(
                "SELECT COUNT(*) FROM chunks WHERE tag_confidence IS NOT NULL AND tag_confidence < ?",
                (threshold,),
            )
        )[0][0]

        rprint("[bold blue]זיכרון[/] - Tag Review Queue")
        rprint(f"Total: {total:,} | Tagged: {tagged:,} | Low confidence (<{threshold}): {low_conf:,}")

        if tagged == 0:
            rprint("[yellow]No chunks tagged yet. Run: python scripts/classify-all.py[/]")
            return

        # Show worst chunks
        rows = list(
            cursor.execute(
                """
            SELECT id, content, tags, tag_confidence, project, content_type
            FROM chunks
            WHERE tag_confidence IS NOT NULL AND tag_confidence < ?
            ORDER BY tag_confidence ASC
            LIMIT ?
        """,
                (threshold, limit),
            )
        )

        if not rows:
            rprint(f"[green]No chunks below {threshold} confidence![/]")
            return

        for i, row in enumerate(rows):
            chunk_id, content, tags_json, conf, proj, ct = row
            tags = json.loads(tags_json) if tags_json else []
            rprint(f"\n[bold cyan]{i + 1}.[/] [dim]({proj}/{ct})[/] conf={conf:.2f}")
            rprint(f"  Tags: {', '.join(tags) if tags else '[none]'}")
            rprint(f"  Content: {content[:200]}...")
            rprint(f"  [dim]ID: {chunk_id}[/]")

        rprint("\n[dim]Use label-chunks.py for interactive correction, then retrain.[/]")
        store.close()

    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


def _clean_project_name(name: str) -> str:
    """Clean up project names by extracting the repo name from path-style names.

    Examples:
        -Users-username-Gits-my-project -> my-project
        -Users-username-Desktop-Gits-another-project -> another-project
        -Users-username-Gits-my-site -> my-site
        -Users-username--config-myapp -> myapp
    """
    if not name.startswith("-Users-") and not name.startswith("-home-"):
        return name

    parts = name.split("-")

    # Find index of "Gits" or last occurrence of path markers
    markers = {"Gits", "Desktop", "projects", "config"}
    last_marker_idx = -1
    for i, part in enumerate(parts):
        if part in markers:
            last_marker_idx = i

    if last_marker_idx >= 0 and last_marker_idx < len(parts) - 1:
        # Take everything after the last marker
        repo_parts = [p for p in parts[last_marker_idx + 1 :] if p]
        if repo_parts:
            return "-".join(repo_parts)

    # Fallback: filter out common path parts and join remaining
    skip = {"Users", "home", "Desktop", "Gits", "projects", "config"}
    meaningful = [p for p in parts if p and p not in skip]
    if meaningful:
        return "-".join(meaningful[-2:]) if len(meaningful) > 1 else meaningful[-1]

    return name


@app.command()
def stats() -> None:
    """Show knowledge base statistics (sqlite-vec)."""
    from ..cli_new import stats_command

    stats_command()


@app.command()
def clear(confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation")) -> None:
    """Clear the entire knowledge base."""
    try:
        from pathlib import Path

        db_path = get_db_path()

        if not confirm:
            confirm = typer.confirm("Are you sure you want to clear the knowledge base?")

        if confirm:
            if db_path.exists():
                db_path.unlink()
                for suffix in ["-shm", "-wal"]:
                    p = db_path.parent / (db_path.name + suffix)
                    if p.exists():
                        p.unlink()
            rprint("[bold green]✓[/] Knowledge base cleared")
        else:
            rprint("[yellow]Cancelled[/]")

    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command()
def sentiment(
    batch_size: int = typer.Option(500, "--batch-size", "-b", help="Chunks per batch"),
    max_chunks: int = typer.Option(0, "--max", "-m", help="Max chunks (0=unlimited)"),
    stats_only: bool = typer.Option(False, "--stats", help="Show sentiment stats and exit"),
) -> None:
    """Run rule-based sentiment analysis on user_message chunks."""
    try:
        from ..paths import DEFAULT_DB_PATH
        from ..pipeline.sentiment import batch_analyze_sentiment
        from ..vector_store import VectorStore

        store = VectorStore(DEFAULT_DB_PATH)

        if stats_only:
            cursor = store.conn.cursor()
            total_user = list(cursor.execute("SELECT COUNT(*) FROM chunks WHERE content_type = 'user_message'"))[0][0]
            analyzed = list(cursor.execute("SELECT COUNT(*) FROM chunks WHERE sentiment_label IS NOT NULL"))[0][0]
            by_label = dict(
                cursor.execute(
                    "SELECT sentiment_label, COUNT(*) FROM chunks WHERE sentiment_label IS NOT NULL GROUP BY sentiment_label"
                )
            )
            console.print(f"[bold]User messages:[/] {total_user}")
            console.print(f"[bold]Analyzed:[/] {analyzed}")
            console.print(f"[bold]Remaining:[/] {total_user - analyzed}")
            if by_label:
                for label, count in sorted(by_label.items(), key=lambda x: -x[1]):
                    console.print(f"  {label}: {count}")
            store.close()
            return

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            # Count total to process
            cursor = store.conn.cursor()
            remaining = list(
                cursor.execute(
                    "SELECT COUNT(*) FROM chunks WHERE content_type = 'user_message' AND sentiment_label IS NULL"
                )
            )[0][0]
            if max_chunks > 0:
                remaining = min(remaining, max_chunks)

            task = progress.add_task("Analyzing sentiment...", total=remaining)
            processed = batch_analyze_sentiment(store, batch_size=batch_size, max_chunks=max_chunks)
            progress.update(task, completed=processed)

        console.print(f"[bold green]Done![/] Processed {processed} chunks.")
        store.close()
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command()
def digest(
    content: str = typer.Argument(None, help="Text content to digest (or use --file)"),
    file: Path = typer.Option(None, "--file", "-f", help="Read content from file"),
    title: str = typer.Option(None, "--title", "-t", help="Title for the content"),
    project: str = typer.Option(None, "--project", "-p", help="Project name"),
    participants: str = typer.Option(None, "--participants", help="Comma-separated participant names"),
) -> None:
    """Digest raw content into enriched knowledge (entities, faceted tags, sentiment, actions)."""
    try:
        from ..embeddings import get_embedding_model
        from ..paths import DEFAULT_DB_PATH
        from ..pipeline.digest import digest_content
        from ..vector_store import VectorStore

        # Get content from argument or file
        text = content
        if file:
            text = file.read_text(encoding="utf-8")
        if not text or not text.strip():
            rprint("[bold red]Error:[/] Provide content as argument or via --file")
            raise typer.Exit(1)

        store = VectorStore(DEFAULT_DB_PATH)
        try:
            model = get_embedding_model()
            participant_list = [p.strip() for p in participants.split(",")] if participants else None

            with console.status("Digesting content..."):
                result = digest_content(
                    content=text,
                    store=store,
                    embed_fn=lambda passage: model.embed_texts([passage])[0],
                    title=title,
                    project=project,
                    participants=participant_list,
                )

            console.print(f"[bold green]Digest complete![/] ID: {result['digest_id']}")
            console.print(f"[bold]Summary:[/] {result['summary']}")
            console.print(f"[bold]Sentiment:[/] {result['sentiment']['label']} ({result['sentiment']['score']:.2f})")
            if result.get("tags"):
                console.print(f"[bold]Tags:[/] {', '.join(result['tags'])}")
            if result.get("enrichment"):
                enrichment = result["enrichment"]
                console.print(
                    f"[bold]Enrichment:[/] {enrichment.get('status', 'unknown')} "
                    f"({enrichment.get('provider', 'n/a')}:{enrichment.get('model', 'n/a')})"
                )
            console.print(f"[bold]Entities:[/] {result['stats']['entities_found']}")
            console.print(f"[bold]Relations:[/] {result['stats']['relations_found']}")

            if result["entities"]:
                table = Table(title="Entities")
                table.add_column("Name")
                table.add_column("Type")
                table.add_column("Confidence")
                for e in result["entities"]:
                    table.add_row(e["name"], e["entity_type"], f"{e['confidence']:.2f}")
                console.print(table)

            if result["action_items"]:
                console.print("[bold]Action Items:[/]")
                for item in result["action_items"]:
                    console.print(f"  - {item}")

            if result["decisions"]:
                console.print("[bold]Decisions:[/]")
                for d in result["decisions"]:
                    console.print(f"  - {d}")
        finally:
            store.close()
    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command()
def analyze_style(
    whatsapp_limit: int = typer.Option(1000, "--whatsapp-limit", "-w", help="Number of WhatsApp messages to analyze"),
    claude_export: Path = typer.Option(
        None, "--claude-export", "-c", help="Path to Claude chat export JSON (optional)"
    ),
    output: Path = typer.Option(
        Path.home() / ".cursor/rules/communication-style.md",
        "--output",
        "-o",
        help="Output path for generated rules",
    ),
    export_analysis: bool = typer.Option(False, "--export-json", help="Also export full analysis as JSON"),
) -> None:
    """Analyze communication patterns from WhatsApp and Claude chats.

    Extracts your writing style and Claude's response patterns to generate
    personalized rules for desktop apps that help with text interactions.
    """
    try:
        from ..pipeline.analyze_communication import CommunicationAnalyzer
        from ..pipeline.extract_claude_desktop import extract_claude_chats
        from ..pipeline.extract_whatsapp import analyze_writing_style, extract_whatsapp_messages

        rprint("[bold blue]זיכרון[/] - Analyzing communication patterns\n")

        analyzer = CommunicationAnalyzer()

        # Extract WhatsApp messages
        with console.status("[bold green]Extracting WhatsApp messages..."):
            try:
                messages = list(
                    extract_whatsapp_messages(
                        limit=whatsapp_limit,
                        only_from_me=False,  # Get both sides for context
                        exclude_groups=True,
                    )
                )
                analyzer.add_whatsapp_messages(messages)
                rprint(f"[green]✓[/] Extracted {len(messages)} WhatsApp messages")
            except FileNotFoundError as e:
                rprint("[yellow]Warning:[/] WhatsApp database not found")
                rprint(f"[dim]  {e}[/]")
            except Exception as e:
                rprint(f"[yellow]Warning:[/] Failed to extract WhatsApp: {e}")

        # Extract Claude chats if export provided
        if claude_export and claude_export.exists():
            with console.status("[bold green]Extracting Claude conversations..."):
                try:
                    conversations = list(extract_claude_chats(method="manual"))
                    analyzer.add_claude_conversations(conversations)
                    rprint(f"[green]✓[/] Extracted {len(conversations)} Claude conversations")
                except Exception as e:
                    rprint(f"[yellow]Warning:[/] Failed to extract Claude chats: {e}")
        else:
            rprint("[dim]No Claude export provided (use --claude-export)[/]")
            rprint("[dim]To export from Claude.ai:[/]")
            rprint("[dim]  1. Go to Settings > Data & Privacy[/]")
            rprint("[dim]  2. Click 'Export my data'[/]")
            rprint("[dim]  3. Pass the file with --claude-export PATH[/]\n")

        # Check if we have enough data
        if not analyzer.user_messages:
            rprint("[bold red]Error:[/] No messages found to analyze")
            rprint("Make sure WhatsApp database is accessible or provide Claude export")
            raise typer.Exit(1)

        # Generate analysis
        with console.status("[bold green]Analyzing communication patterns..."):
            writing_style = analyzer.analyze_writing_style()
            response_patterns = analyzer.analyze_claude_response_patterns()
            clarifications = analyzer.extract_common_clarifications()

        # Display summary
        rprint("\n[bold]Analysis Summary:[/]\n")
        rprint(f"Messages analyzed: [bold]{writing_style.get('total_messages_analyzed', 0)}[/]")
        rprint(f"Avg message length: [bold]{writing_style.get('avg_message_length', 0):.0f}[/] chars")
        rprint(f"Formality score: [bold]{writing_style.get('formality_score', 0):.2f}[/] (0=informal, 1=formal)")
        rprint(f"Emoji rate: [bold]{writing_style.get('emoji_rate', 0):.2f}[/] per message")

        if response_patterns.get("total_responses_analyzed", 0) > 0:
            rprint(f"\nClaude responses analyzed: [bold]{response_patterns['total_responses_analyzed']}[/]")
            rprint(f"Common clarifications found: [bold]{len(clarifications)}[/]")

        # Generate rules
        with console.status("[bold green]Generating rules..."):
            rules = analyzer.generate_rules(output)

        rprint(f"\n[bold green]✓[/] Rules generated: [cyan]{output}[/]")

        # Export full analysis if requested
        if export_analysis:
            json_path = output.with_suffix(".json")
            analyzer.export_analysis(json_path)
            rprint(f"[bold green]✓[/] Analysis exported: [cyan]{json_path}[/]")

        # Show preview
        rprint("\n[bold]Preview of generated rules:[/]\n")
        preview_lines = rules.split("\n")[:25]
        for line in preview_lines:
            rprint(f"[dim]{line}[/]")
        total_lines = len(rules.split("\n"))
        if total_lines > 25:
            rprint(f"[dim]... ({total_lines - 25} more lines)[/]")

    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        import traceback

        traceback.print_exc()
        raise typer.Exit(1)


@app.command("list-chats")
def list_chats(
    output: Path = typer.Option(None, "--output", "-o", help="Save to CSV file (default: print only)"),
    source: str = typer.Option("whatsapp", "--source", "-s", help="Filter by source: whatsapp, claude, or all"),
    claude_export: Path = typer.Option(
        None, "--claude-export", "-c", help="Path to Claude export (for source=claude or all)"
    ),
) -> None:
    """List chats with message counts for tagging (family, friends, co-workers)."""
    try:
        from ..pipeline.unified_timeline import UnifiedTimeline

        rprint("[bold blue]זיכרון[/] - Listing chats\n")

        timeline = UnifiedTimeline()
        src_filter = None if source == "all" else source

        if source in ("whatsapp", "all"):
            with console.status("[bold green]Loading WhatsApp..."):
                try:
                    timeline.load_whatsapp()
                except FileNotFoundError as e:
                    rprint(f"[yellow]WhatsApp:[/] {e}")

        if source in ("claude", "all"):
            claude_path = claude_export or Path("/tmp/claude-export/conversations.json")
            if claude_path.exists():
                with console.status("[bold green]Loading Claude..."):
                    timeline.load_claude(claude_path)
            else:
                rprint("[yellow]Claude:[/] No export at /tmp/claude-export/")

        chats = timeline.get_chat_list(source=src_filter)
        if not chats:
            rprint("[yellow]No chats found[/]")
            raise typer.Exit(0)

        # Print table
        table = Table(title=f"Chats ({len(chats)} total)")
        table.add_column("chat_id", style="dim")
        table.add_column("contact_name")
        table.add_column("messages", justify="right")
        for chat_id, contact_name, count in chats[:30]:
            table.add_row(
                chat_id[:40] + "..." if len(str(chat_id)) > 43 else str(chat_id),
                str(contact_name)[:30],
                str(count),
            )
        if len(chats) > 30:
            table.add_row("...", f"... and {len(chats) - 30} more", "")
        console.print(table)

        # Save CSV if requested
        if output:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            import csv

            with open(output, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["chat_id", "contact_name", "message_count"])
                w.writerows(chats)
            rprint(f"\n[green]Saved to[/] {output}")
            rprint("[dim]Add a 'tag' column (family|friends|co-workers) and use for chat-tags.yaml[/]")

    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command("analyze-evolution")
def analyze_evolution(
    claude_export: Path = typer.Option(
        None, "--claude-export", "-c", help="Path to Claude.ai export (conversations.json)"
    ),
    instagram_export: Path = typer.Option(None, "--instagram", "-i", help="Path to Instagram export directory"),
    gemini_export: Path = typer.Option(None, "--gemini", "-g", help="Path to Gemini/Google Takeout export"),
    output_dir: Path = typer.Option(
        Path("/tmp/style-analysis"), "--output", "-o", help="Output directory for analysis files"
    ),
    granularity: str = typer.Option(
        "half", "--granularity", help="Time period granularity: year, half, quarter, month"
    ),
    model: str = typer.Option("qwen3-coder-64k", "--model", "-m", help="Ollama model for analysis"),
    chat_tags: Path = typer.Option(
        None,
        "--chat-tags",
        help="Path to chat-tags.yaml (default: ~/.config/brainlayer/chat-tags.yaml)",
    ),
    use_embeddings: bool = typer.Option(
        False,
        "--use-embeddings",
        "-e",
        help="Use StyleDistance for style-aware cluster sampling (best for style analysis)",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt (for background/scripted runs)"),
) -> None:
    """Analyze communication style evolution over time.

    Loads messages from WhatsApp, Claude, Instagram, and Gemini,
    batches them by time period, analyzes each batch with LLM,
    and generates evolution analysis with weighted master guide. The Ollama
    endpoint must be loopback; proxies and redirects are refused.
    """
    try:
        from ..pipeline.longitudinal_analyzer import loopback_ollama_url, run_full_analysis
        from ..pipeline.time_batcher import create_time_batches, format_batches_summary
        from ..pipeline.unified_timeline import UnifiedTimeline

        loopback_ollama_url()
        rprint("[bold blue]זיכרון[/] - Longitudinal Style Analysis\n")

        # Create unified timeline
        timeline = UnifiedTimeline()

        # Load WhatsApp
        with console.status("[bold green]Loading WhatsApp messages..."):
            try:
                wa_count = timeline.load_whatsapp()
                rprint(f"[green]✓[/] WhatsApp: {wa_count:,} messages")
            except FileNotFoundError as e:
                rprint(f"[yellow]⚠[/] WhatsApp not found: {e}")

        # Load Claude if provided
        if claude_export and claude_export.exists():
            with console.status("[bold green]Loading Claude conversations..."):
                try:
                    cl_count = timeline.load_claude(claude_export)
                    rprint(f"[green]✓[/] Claude: {cl_count:,} messages")
                except Exception as e:
                    rprint(f"[yellow]⚠[/] Claude error: {e}")

        # Load Instagram if provided
        if instagram_export and instagram_export.exists():
            with console.status("[bold green]Loading Instagram data..."):
                try:
                    ig_count = timeline.load_instagram(instagram_export)
                    rprint(f"[green]✓[/] Instagram: {ig_count:,} messages")
                except Exception as e:
                    rprint(f"[yellow]⚠[/] Instagram error: {e}")

        # Load Gemini if provided or auto-detect in data/google-takeout
        gemini_path = gemini_export
        if not gemini_path or not gemini_path.exists():
            takeout_dir = Path(__file__).resolve().parents[3] / "data" / "google-takeout"
            if takeout_dir.exists():
                for z in sorted(takeout_dir.glob("*.zip")):
                    if "-11-" in z.name:
                        gemini_path = z
                        break
                if not gemini_path:
                    gemini_path = next(takeout_dir.glob("*.zip"), None)
        if gemini_path and gemini_path.exists():
            with console.status("[bold green]Loading Gemini data..."):
                try:
                    ge_count = timeline.load_gemini(gemini_path)
                    rprint(f"[green]✓[/] Gemini: {ge_count:,} messages")
                except Exception as e:
                    rprint(f"[yellow]⚠[/] Gemini error: {e}")

        # Check if we have data
        if not timeline.messages:
            rprint("[bold red]Error:[/] No messages loaded")
            raise typer.Exit(1)

        # Apply chat tags if config exists
        tagged = timeline.apply_chat_tags(chat_tags)
        if tagged:
            rprint(f"[green]✓[/] Applied relationship tags to {tagged:,} messages")

        # Sort by time
        timeline.sort_by_time()

        # Embed and index if requested
        style_collection = None
        if use_embeddings:
            from ..pipeline.style_embed import embed_messages, ensure_model
            from ..pipeline.style_index import (
                clear_style_collection,
                get_style_client,
                get_style_collection,
                index_style_messages,
            )

            try:
                ensure_model()
            except ImportError as e:
                rprint(f"[bold red]Error:[/] {e}")
                rprint("[dim]Install: pip install sentence-transformers[/]")
                raise typer.Exit(1)

            def embed_progress(n, t):
                if n > 0 and n % 5000 == 0:
                    rprint(f"  [dim]Embedded {n:,} / {t:,}[/]")

            with console.status("[bold green]Embedding messages with StyleDistance..."):
                msg_embs = embed_messages(
                    timeline.messages,
                    on_progress=embed_progress,
                )
            rprint(f"[green]✓[/] Embedded {len(msg_embs):,} messages")
            client = get_style_client()
            coll = get_style_collection(client)
            clear_style_collection(coll)
            indexed = index_style_messages(msg_embs, coll)
            rprint(f"[green]✓[/] Indexed {indexed:,} messages to vector store")
            style_collection = coll

        # Show stats
        stats = timeline.get_stats()
        rprint("\n[bold]Timeline Stats:[/]")
        rprint(f"  Total messages: {stats['total_messages']:,}")
        rprint(f"  Sources: {', '.join(stats['sources'])}")
        rprint(f"  Languages: {stats['by_language']}")
        if stats["date_range"]:
            rprint(f"  Date range: {stats['date_range']['start'][:10]} to {stats['date_range']['end'][:10]}")

        # Create time batches
        rprint(f"\n[bold]Creating time batches (granularity: {granularity})...[/]")
        batches = create_time_batches(timeline, granularity=granularity)
        rprint(f"Created {len(batches)} batches")

        # Show batch summary
        rprint("\n" + format_batches_summary(batches))

        # Confirm before running LLM analysis
        rprint(f"\n[bold]Ready to analyze with {model}[/]")
        rprint(f"This will take approximately {len(batches) * 2} minutes.")

        if not yes and not typer.confirm("Continue with analysis?"):
            rprint("[yellow]Cancelled[/]")
            raise typer.Exit(0)

        # Run full analysis
        def progress_callback(msg, current, total):
            rprint(f"[dim][{current + 1}/{total}] {msg}[/]")

        rprint("\n[bold]Running analysis...[/]\n")
        results = run_full_analysis(
            batches,
            output_dir,
            languages=["hebrew", "english"],
            model=model,
            progress_callback=progress_callback,
            style_collection=style_collection,
        )

        rprint("\n[bold green]✓ Analysis complete![/]")
        rprint("\nOutput files:")
        for name, path in results.items():
            rprint(f"  [cyan]{path}[/]")

        # Show human summary
        rprint("\n[bold]Human Summary:[/]\n")
        summary_path = Path(results["summary_file"])
        if summary_path.exists():
            with open(summary_path) as f:
                summary = f.read()
            # Show first 30 lines
            for line in summary.split("\n")[:30]:
                rprint(f"[dim]{line}[/]")

    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        import traceback

        traceback.print_exc()
        raise typer.Exit(1)


@app.command("migrate")
def migrate(
    db_path: Path = typer.Argument(..., help="Unused offline database path for ChromaDB data."),
) -> None:
    """Migrate ChromaDB into an explicit offline sqlite-vec copy."""
    from ..cli_new import migrate_command

    migrate_command(db_path)


@app.command("migrate-store")
def migrate_store(
    db_path: Path = typer.Argument(..., help="Explicit offline database copy to initialize or migrate."),
) -> None:
    """Apply schema migrations to an offline copy, never canonical production."""
    from ..runtime_store import OfflineMigrator

    try:
        store = OfflineMigrator(db_path)
        store.close()
    except PermissionError as exc:
        rprint(f"[bold red]Migration refused:[/] {exc}")
        raise typer.Exit(1) from exc
    rprint(f"[green]Migrated offline copy:[/] {db_path}")


@app.command("consolidate")
def consolidate(
    execute: bool = typer.Option(False, "--execute", help="Apply changes (default: dry-run)"),
    generate_rollback: bool = typer.Option(False, "--generate-rollback", help="Save rollback SQL"),
) -> None:
    """Consolidate fragmented project names into canonical names."""
    import subprocess

    script = Path(__file__).parent.parent.parent.parent / "scripts" / "consolidate_projects.py"
    if not script.exists():
        rprint(f"[bold red]Error:[/] Script not found: {script}")
        raise typer.Exit(1)
    args = [sys.executable, str(script)]
    if execute:
        args.append("--execute")
    if generate_rollback:
        args.append("--generate-rollback")
    result = subprocess.run(args)
    raise typer.Exit(result.returncode)


@app.command("enrich", hidden=True)
def enrich(
    _mode: str = typer.Option("realtime", "--mode", help="Enrichment mode: realtime or batch"),
    _limit: Optional[int] = typer.Option(
        None,
        "--limit",
        "-n",
        help="Realtime: max chunks to process. Batch submit/run: optional sample size; defaults to all.",
    ),
    _since_hours: Optional[int] = typer.Option(
        None,
        "--since-hours",
        help=(
            f"Realtime mode: only enrich chunks from the last N hours. Default: {DEFAULT_REALTIME_ENRICH_SINCE_HOURS}h"
        ),
    ),
    _phase: str = typer.Option(
        "run",
        "--phase",
        help="Batch mode phase: submit, poll, import, run, status, drain-submit, drain-poll, drain-import, drain-run",
    ),
    _model: str = typer.Option(
        "models/gemini-2.5-flash-lite",
        "--model",
        help="Batch mode Gemini model override",
    ),
    _stats_only: bool = typer.Option(False, "--stats", help="Show progress and exit"),
    _supervisor: bool = typer.Option(False, "--supervisor", help="Run realtime enrichment as a long-lived supervisor"),
) -> None:
    """Compatibility error for retired enrichment commands."""
    rprint("[bold red]Enrichment has been retired.[/] Local indexing, embeddings and search remain available.")
    raise typer.Exit(1)


@app.command("decay")
def decay(
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
    quiet: bool = typer.Option(False, "--quiet", help="Silent unless error"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Compute changes without writing"),
    batch_size: int = typer.Option(10_000, "--batch-size", help="Rows per decay batch"),
) -> None:
    """Run the decay maintenance job through the BrainLayer CLI."""
    from ..decay_job import run_decay_job

    db_path = get_db_path()

    try:
        stats = run_decay_job(db_path, dry_run=dry_run, batch_size=batch_size)
    except Exception as e:
        if json_output:
            console.print_json(data={"error": str(e), "db": str(db_path)})
        elif not quiet:
            rprint(f"[bold red]Decay job failed:[/] {e}")
        raise typer.Exit(1)

    output = {"db": str(db_path), **stats}
    if json_output:
        console.print_json(data=output)
    elif not quiet:
        console.print(
            "Decay job complete: "
            f"rows={stats['rows_processed']} archived={stats['archived_rows']} "
            f"pinned={stats['pinned_rows']} avg_decay={stats['average_decay']:.4f} "
            f"duration_s={stats['duration_seconds']:.2f} dry_run={stats['dry_run']}"
        )


@app.command("wal-checkpoint")
def wal_checkpoint(
    mode: str = typer.Option("TRUNCATE", "--mode", help="Checkpoint mode"),
    retry_busy: bool = typer.Option(False, "--retry-busy", help="Retry busy TRUNCATE checkpoints with backoff"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
    quiet: bool = typer.Option(False, "--quiet", help="Silent unless error"),
) -> None:
    """Run a SQLite WAL checkpoint through the BrainLayer CLI."""
    from ..job_alerts import report as report_job_alert
    from ..wal_checkpoint import run_wal_checkpoint

    normalized_mode = mode.upper()
    if normalized_mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
        raise typer.BadParameter(f"Invalid checkpoint mode: {mode}")

    try:
        result = (
            run_wal_checkpoint(normalized_mode, retry_busy=True) if retry_busy else run_wal_checkpoint(normalized_mode)
        )
    except FileNotFoundError as e:
        report_job_alert("wal-checkpoint", "BrainLayer WAL checkpoint failed; check the job log")
        if json_output:
            console.print_json(data={"error": str(e)})
        elif not quiet:
            rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    except Exception as e:
        report_job_alert("wal-checkpoint", "BrainLayer WAL checkpoint failed; check the job log")
        if json_output:
            console.print_json(data={"error": str(e)})
        elif not quiet:
            rprint(f"[bold red]Checkpoint failed:[/] {e}")
        raise typer.Exit(1)

    if json_output:
        console.print_json(data=result)
    elif not quiet:
        console.print(f"DB: {result['db']}")
        console.print(f"WAL: {result['wal_before']} -> {result['wal_after']}")
        suffix = " (busy)" if result["busy"] else ""
        console.print(
            f"Checkpoint ({result['mode']}): {result['checkpointed_pages']}/{result['log_pages']} pages{suffix}"
        )
        if result.get("deferred"):
            console.print(
                "TRUNCATE deferred after bounded retries; PASSIVE checkpoint attempted; "
                "the WAL remains available for the next checkpoint."
            )

    if result.get("deferred"):
        report_job_alert("wal-checkpoint", None)
        return
    if result["busy"]:
        report_job_alert("wal-checkpoint", "BrainLayer WAL checkpoint was busy; check the job log")
        raise typer.Exit(1)
    report_job_alert("wal-checkpoint", None)


@app.command("scrub-at-rest")
def scrub_at_rest_command(
    db_path: Path = typer.Option(..., "--db", help="Explicit database path; live apply requires guarded opt-in."),
    providers: str = typer.Option(
        "google_oauth",
        "--providers",
        help="Provider mode: google_oauth, context7, or exa_labeled (EXA key labels only).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count matches without writing."),
    batch_size: int = typer.Option(100, "--batch-size", min=1, max=1000),
    allow_live_db: bool = typer.Option(
        False, "--allow-live-db", help="Apply with maintenance safety gates and writer quiescence."
    ),
    expect_rows: int | None = typer.Option(
        None, "--expect-rows", min=0, help="Required guarded apply total from the preceding dry run."
    ),
    wait_for_backup_seconds: int = typer.Option(
        0,
        "--wait-for-backup-seconds",
        min=0,
        help="Wait for a verified backup before guarded apply; dry runs ignore this option.",
    ),
) -> None:
    """Redact provider credentials on a copy or a guarded runtime DB; print counts only."""
    from ..scrub_at_rest import scrub_at_rest

    try:
        result = scrub_at_rest(
            db_path,
            providers=providers,
            dry_run=dry_run,
            batch_size=batch_size,
            allow_live_db=allow_live_db,
            expect_rows=expect_rows,
            wait_for_backup_seconds=wait_for_backup_seconds,
        )
    except Exception as exc:
        _refuse_at_rest(exc)
    typer.echo(json.dumps(result, sort_keys=True))


def _refuse_at_rest(exc: Exception, what: str = "at-rest scrub") -> None:
    refusal = {
        "error": f"{what} refused or failed",
        "error_type": type(exc).__name__,
        "reason": getattr(exc, "reason", "scrub-failed"),
        "detail": getattr(exc, "detail", None),
        # Fixed allowlisted labels only (#1129); never exception text.
        "cause": getattr(exc, "cause", "unknown"),
        "gate": getattr(exc, "gate", None),
        # Whether a masking run had already committed, and where it left an undo file behind.
        **getattr(exc, "outcome", {}),
    }
    typer.echo(json.dumps(refusal))
    raise typer.Exit(1) from None


_MASK_DB = typer.Option(..., "--db", help="Explicit database path.")
_MASK_UNDO = typer.Option(..., "--undo-file", help="Private 0600 file with the old fields. HOLDS THE OLD VALUES.")
_MASK_APPLY = typer.Option(False, "--apply", help="Write. Without it the command only reports what would change.")
_MASK_EXPECT = typer.Option(
    None, "--expect-rows", min=0, help="Rows that match now, from the dry run; required with --apply."
)
_MASK_APPROVAL = typer.Option(
    None, "--live-approval", help="Who approved changing the live store, when and where. Refused there without it."
)


def _mask_progress(line: str) -> None:
    typer.echo(line, err=True)


def _mask_warnings(result: dict):
    """What apply saw but does not change, by count only."""
    if new := sum(result["new_rows_with_a_value"].values()):
        yield f"At least {new} rows arrived after prepare and hold a key: they stay readable."
    if result["store_rebuilt_since_prepare"]:
        yield "The store was rebuilt or its tables changed since prepare, so the count of new rows is not reliable."
    yield result["new_rows_note"]
    if waiting := result.get("queue_files_waiting"):
        yield f"{waiting} files wait in the store queue. Apply refuses until they are stored."


@mask_app.command("prepare")
def mask_prepare(
    db_path: Path = _MASK_DB,
    plan_path: Path = typer.Option(..., "--plan", help="New 0600 plan file: row ids, keyed hashes, shapes, counts."),
    undo_path: Path = typer.Option(
        ..., "--undo-file", help="Where apply will write the undo file. The plan's 0600 key goes beside it, as .key."
    ),
    kind: str = typer.Option("credentials", "--kind", help="What to mask: credentials."),
) -> None:
    """Read-only: choose keys, tokens and passwords, number them, and list every place they stand."""
    from ..mask_at_rest import prepare

    try:
        result = prepare(db_path, plan_path, undo_path, kind=kind, progress=_mask_progress)
    except Exception as exc:
        _refuse_at_rest(exc, "masking")
    typer.echo(json.dumps(result, sort_keys=True))


@mask_app.command("apply")
def mask_apply(
    db_path: Path = _MASK_DB,
    plan_path: Path = typer.Option(..., "--plan", help="Plan file from prepare."),
    undo_path: Path = _MASK_UNDO,
    apply: bool = _MASK_APPLY,
    expect_rows: int | None = _MASK_EXPECT,
    live_approval: str | None = _MASK_APPROVAL,
    drop_vectors: bool = typer.Option(
        False, "--drop-vectors", help="Delete the vectors of changed chunks instead of computing new ones."
    ),
    leave_out: list[int] = typer.Option(
        [], "--leave-out", help="Number of a value in the plan that stays readable. Repeat it for more."
    ),
) -> None:
    """Mask the planned rows in one transaction and write the undo file."""
    from ..mask_at_rest import UNDO_WARNING, apply_plan

    try:
        result = apply_plan(
            db_path,
            plan_path,
            undo_path,
            apply=apply,
            expect_rows=expect_rows,
            live_approval=live_approval,
            drop_vectors=drop_vectors,
            leave_out=tuple(leave_out),
        )
    except Exception as exc:
        if getattr(exc, "outcome", {}).get("undo_file_written"):
            typer.echo(f"{UNDO_WARNING} {undo_path}", err=True)
        _refuse_at_rest(exc, "masking")
    if not result["dry_run"]:
        typer.echo(f"{UNDO_WARNING} {result['undo_file']}", err=True)
    for line in _mask_warnings(result):
        typer.echo(line, err=True)
    typer.echo(json.dumps(result, sort_keys=True))


@mask_app.command("undo")
def mask_undo(
    db_path: Path = _MASK_DB,
    undo_path: Path = _MASK_UNDO,
    apply: bool = _MASK_APPLY,
    expect_rows: int | None = _MASK_EXPECT,
    live_approval: str | None = _MASK_APPROVAL,
    restored_store: bool = typer.Option(
        False,
        "--restored-store",
        help="The masked store was put back from a backup, so it is another file. Every row is still checked.",
    ),
) -> None:
    """Put the old text back where a row still stands as apply left it; name every row that does not."""
    from ..mask_at_rest import undo

    try:
        result = undo(
            db_path,
            undo_path,
            apply=apply,
            expect_rows=expect_rows,
            live_approval=live_approval,
            restored_store=restored_store,
        )
    except Exception as exc:
        _refuse_at_rest(exc, "masking")
    typer.echo(json.dumps(result, sort_keys=True))


@mask_app.command("forget-undo")
def mask_forget_undo(
    undo_path: Path = _MASK_UNDO,
    apply: bool = typer.Option(False, "--apply", help="Remove. Without it the command only says what would go."),
    owner_approval: str | None = typer.Option(
        None, "--owner-approval", help="Who said the undo is no longer needed, when and where. Refused without it."
    ),
) -> None:
    """Remove the undo file, which holds the old values, its key and the plan beside it. No undo or verify after it."""
    from ..mask_at_rest import forget_undo

    try:
        result = forget_undo(undo_path, apply=apply, owner_approval=owner_approval)
    except Exception as exc:
        _refuse_at_rest(exc, "masking")
    typer.echo(json.dumps(result, sort_keys=True))
    if result.get("changed"):
        raise typer.Exit(1)


@mask_app.command("verify")
def mask_verify(db_path: Path = _MASK_DB, undo_path: Path = _MASK_UNDO) -> None:
    """Read-only: search every text column for the values themselves; exit 1 unless none is left."""
    from ..mask_at_rest import verify

    try:
        result = verify(db_path, undo_path, progress=_mask_progress)
    except Exception as exc:
        _refuse_at_rest(exc, "masking")
    typer.echo(json.dumps(result, sort_keys=True))
    if not result["clean"]:
        raise typer.Exit(1)


@app.command("repair-fts")
def repair_fts(
    db_path: Path | None = typer.Argument(None, help="Offline database copy; omitted means read-only FTS count check."),
) -> None:
    """Check live FTS counts read-only, or rebuild an explicit offline copy."""
    from ..job_alerts import report as report_job_alert
    from ..runtime_store import OfflineMigrator, check_fts_counts

    try:
        if db_path is None:
            result = check_fts_counts(get_db_path())
        else:
            store = OfflineMigrator(db_path)
            try:
                result = store.repair_fts(rebuild_trigram=True)
            finally:
                store.close()
    except PermissionError as exc:
        report_job_alert("repair-fts", "BrainLayer FTS repair failed; check the job log")
        rprint(f"[bold red]Repair refused:[/] {exc}")
        raise typer.Exit(1) from exc
    except Exception:
        report_job_alert("repair-fts", "BrainLayer FTS repair failed; check the job log")
        raise
    report_job_alert("repair-fts", None)
    console.print_json(data=result)


@app.command("git-overlay")
def git_overlay(
    project: str = typer.Option(None, "--project", "-p", help="Only process specific project slug"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-process sessions that already have context"),
    max_sessions: int = typer.Option(0, "--max", "-m", help="Max sessions to process (0=all)"),
    stats_only: bool = typer.Option(False, "--stats", help="Show stats and exit"),
    file_timeline: str = typer.Option(None, "--file", help="Show timeline for a specific file"),
) -> None:
    """Build git overlay: cross-reference sessions with git history (Phase 8b)."""
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)

    try:
        if file_timeline:
            results = store.get_file_timeline(file_timeline, project=project)
            if not results:
                console.print(f"[dim]No interactions found for '{file_timeline}'[/]")
                return

            table = Table(title=f"File Timeline: {file_timeline}")
            table.add_column("Timestamp", style="cyan")
            table.add_column("Action", style="yellow")
            table.add_column("Project", style="green")
            table.add_column("Branch", style="magenta")
            table.add_column("PR", style="blue")
            table.add_column("Session", style="dim")

            for r in results:
                ts = (r["timestamp"] or "")[:19]
                table.add_row(
                    ts,
                    r["action"],
                    r["project"] or "",
                    r["branch"] or "",
                    f"#{r['pr_number']}" if r["pr_number"] else "",
                    (r["session_id"] or "")[:8],
                )
            console.print(table)
            return

        if stats_only:
            s = store.get_git_overlay_stats()
            console.print(f"[bold]Sessions with context:[/] {s['sessions_with_context']}")
            console.print(f"[bold]File interactions:[/] {s['file_interactions']}")
            console.print(f"[bold]Unique files tracked:[/] {s['unique_files']}")
            return

        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        from ..pipeline.git_overlay import run_git_overlay as _run

        console.print("[bold]Running git overlay...[/]")
        result = _run(
            vector_store=store,
            project=project,
            force=force,
            max_sessions=max_sessions,
        )
        unfinished = result.get("sessions_unfinished", 0)
        label = "[yellow]Incomplete[/]" if unfinished else "[green]Done![/]"
        console.print(
            f"{label} Sessions: {result['sessions_processed']}, File interactions: {result['file_interactions_added']}"
        )
        if unfinished:
            console.print(f"Unfinished sessions: {unfinished}. Rerun with --force to retry.")
            raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        store.close()


def _run_brain_learn_git(repos_config: Path | None, since: str) -> None:
    from ..git_learning import learn_git_history, load_repos_config
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)
    try:
        repos = load_repos_config(repos_config)
        result = learn_git_history(store=store, repos=repos, since=since)
    finally:
        store.close()

    console.print(
        f"[bold green]brain-learn[/] learned={result['learned']} "
        f"skipped={result['skipped']} invalidations={result['invalidations']}"
    )


@app.command("brain-learn")
def brain_learn(
    git_mode: bool = typer.Option(False, "--git", help="Learn from git history"),
    since: str = typer.Option("30d", "--since", help="Git history window, e.g. 30d"),
    repos_config: Path = typer.Option(None, "--repos-config", help="Path to repos.json"),
) -> None:
    """Continuously learn patterns and migrations from git history."""
    try:
        if not git_mode:
            raise typer.BadParameter("brain-learn currently requires --git")
        _run_brain_learn_git(repos_config=repos_config, since=since)
    except typer.BadParameter:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command("brain_learn", hidden=True)
def brain_learn_alias(
    git_mode: bool = typer.Option(False, "--git", help="Learn from git history"),
    since: str = typer.Option("30d", "--since", help="Git history window, e.g. 30d"),
    repos_config: Path = typer.Option(None, "--repos-config", help="Path to repos.json"),
) -> None:
    """Alias for brain-learn to match existing plan notation."""
    brain_learn(git_mode=git_mode, since=since, repos_config=repos_config)


@app.command("group-operations")
def group_operations(
    project: str = typer.Option(None, "--project", "-p", help="Only process specific project name"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-process sessions with existing operations"),
    max_sessions: int = typer.Option(0, "--max", "-m", help="Max sessions to process (0=all)"),
    stats_only: bool = typer.Option(False, "--stats", help="Show stats and exit"),
    session: str = typer.Option(None, "--session", "-s", help="Show operations for a specific session"),
) -> None:
    """Group chunks into logical operations (Phase 8a)."""
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)

    try:
        if session:
            ops = store.get_session_operations(session)
            if not ops:
                console.print(f"[dim]No operations for session '{session[:8]}...'[/]")
                return

            table = Table(title=f"Operations: {session[:8]}...")
            table.add_column("Type", style="cyan")
            table.add_column("Summary", style="white")
            table.add_column("Steps", style="yellow")
            table.add_column("Outcome", style="green")
            table.add_column("Started", style="dim")

            for op in ops:
                outcome_style = {
                    "success": "[green]success[/]",
                    "failure": "[red]failure[/]",
                }.get(
                    op["outcome"],
                    f"[dim]{op['outcome']}[/]",
                )
                ts = (op["started_at"] or "")[:19]
                table.add_row(
                    op["operation_type"],
                    op["summary"],
                    str(op["step_count"]),
                    outcome_style,
                    ts,
                )
            console.print(table)
            return

        if stats_only:
            s = store.get_operations_stats()
            console.print(f"[bold]Total operations:[/] {s['total_operations']}")
            console.print(f"[bold]Sessions with operations:[/] {s['sessions_with_operations']}")
            if s["by_type"]:
                table = Table(title="By Type")
                table.add_column("Type", style="cyan")
                table.add_column("Count", style="yellow")
                for t, c in s["by_type"].items():
                    table.add_row(t, str(c))
                console.print(table)
            return

        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        from ..pipeline.operation_grouping import (
            run_operation_grouping as _run,
        )

        console.print("[bold]Grouping operations...[/]")
        result = _run(
            vector_store=store,
            project=project,
            force=force,
            max_sessions=max_sessions,
        )
        console.print(
            f"[green]Done![/] Sessions: {result['sessions_processed']}, Operations: {result['operations_added']}"
        )
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        store.close()


@app.command("topic-chains")
def topic_chains(
    project: str = typer.Option(None, "--project", "-p", help="Filter by project name"),
    force: bool = typer.Option(False, "--force", "-f", help="Clear and rebuild chains"),
    stats_only: bool = typer.Option(False, "--stats", help="Show stats and exit"),
    file_query: str = typer.Option(None, "--file", help="Show chains for a specific file"),
    regression: str = typer.Option(None, "--regression", help="Show regression analysis for a file"),
) -> None:
    """Build topic chains + regression detection (Phase 8d)."""
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)

    try:
        if regression:
            result = store.get_file_regression(regression, project=project)
            if not result["timeline"]:
                console.print(f"[dim]No interactions for '{regression}'[/]")
                return

            console.print(f"[bold]Regression: {regression}[/]")
            console.print(f"Timeline entries: {len(result['timeline'])}")

            if result["last_success"]:
                ls = result["last_success"]
                console.print(
                    f"[green]Last success:[/]"
                    f" {ls['timestamp']}"
                    f" (session {ls['session_id'][:8]},"
                    f" branch {ls.get('branch', '?')})"
                )
            else:
                console.print("[yellow]No successful operations found[/]")

            if result["changes_after"]:
                table = Table(title="Changes After Last Success")
                table.add_column("Timestamp", style="cyan")
                table.add_column("Action", style="yellow")
                table.add_column("Branch", style="magenta")
                table.add_column("Session", style="dim")
                for c in result["changes_after"][:20]:
                    ts = (c["timestamp"] or "")[:19]
                    table.add_row(
                        ts,
                        c["action"] or "?",
                        c.get("branch") or "",
                        (c["session_id"] or "")[:8],
                    )
                console.print(table)
            return

        if file_query:
            chains = store.get_file_chains(file_query)
            if not chains:
                console.print(f"[dim]No chains for '{file_query}'[/]")
                return

            table = Table(title=f"Topic Chains: {file_query}")
            table.add_column("Session A", style="cyan")
            table.add_column("Session B", style="green")
            table.add_column("Delta (hrs)", style="yellow")
            table.add_column("Shared", style="magenta")
            table.add_column("Branch A", style="dim")
            table.add_column("Branch B", style="dim")
            for c in chains:
                delta = f"{c['time_delta_hours']:.1f}" if c["time_delta_hours"] is not None else "?"
                table.add_row(
                    (c["session_a"] or "")[:8],
                    (c["session_b"] or "")[:8],
                    delta,
                    str(c["shared_actions"]),
                    c.get("branch_a") or "",
                    c.get("branch_b") or "",
                )
            console.print(table)
            return

        if stats_only:
            s = store.get_topic_chain_stats()
            console.print(f"[bold]Total chains:[/] {s['total_chains']}")
            console.print(f"[bold]Unique files:[/] {s['unique_files']}")
            return

        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        from ..pipeline.temporal_chains import (
            run_temporal_chains as _run,
        )

        console.print("[bold]Building topic chains...[/]")
        result = _run(
            vector_store=store,
            project=project,
            force=force,
        )
        console.print(f"[green]Done![/] Files: {result['files_analyzed']}, Chains: {result['chains_created']}")
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        store.close()


@app.command("plan-linking")
def plan_linking(
    project: str = typer.Option(None, "--project", "-p", help="Filter by project name"),
    force: bool = typer.Option(False, "--force", "-f", help="Clear and rebuild plan links"),
    stats_only: bool = typer.Option(False, "--stats", help="Show stats and exit"),
    plan_query: str = typer.Option(None, "--plan", help="Show sessions for a specific plan"),
    session_query: str = typer.Option(None, "--session", help="Show plan info for a session ID"),
    repo_root: str = typer.Option(None, "--repo", help="Repo root path (auto-detected)"),
) -> None:
    """Link sessions to active plans (Phase 8c)."""
    from .._helpers import escape_like
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)

    try:
        if session_query:
            ctx = store.get_session_context(session_query)
            if not ctx:
                # Try prefix match
                cursor = store.conn.cursor()
                rows = list(
                    cursor.execute(
                        "SELECT session_id FROM session_context WHERE session_id LIKE ? ESCAPE '\\'",
                        (f"{escape_like(session_query)}%",),
                    )
                )
                if len(rows) == 1:
                    ctx = store.get_session_context(rows[0][0])
                elif len(rows) > 1:
                    console.print(f"[yellow]Multiple sessions match '{session_query}':[/]")
                    for r in rows[:10]:
                        console.print(f"  {r[0]}")
                    return
            if not ctx:
                console.print(f"[dim]No context for session '{session_query[:8]}'[/]")
                return
            console.print(f"[bold]Session:[/] {ctx['session_id'][:8]}")
            console.print(f"  Branch: {ctx.get('branch') or '?'}")
            console.print(f"  PR: #{ctx.get('pr_number') or '?'}")
            console.print(f"  Plan: {ctx.get('plan_name') or '(none)'}")
            console.print(f"  Phase: {ctx.get('plan_phase') or '(none)'}")
            console.print(f"  Story: {ctx.get('story_id') or '(none)'}")
            return

        if plan_query:
            sessions = store.get_sessions_by_plan(plan_name=plan_query, project=project)
            if not sessions:
                console.print(f"[dim]No sessions for plan '{plan_query}'[/]")
                return

            table = Table(title=f"Sessions: {plan_query}")
            table.add_column("Session", style="cyan")
            table.add_column("Branch", style="green")
            table.add_column("PR", style="yellow")
            table.add_column("Phase", style="magenta")
            table.add_column("Started", style="dim")
            for s in sessions:
                table.add_row(
                    (s["session_id"] or "")[:8],
                    s.get("branch") or "",
                    f"#{s['pr_number']}" if s.get("pr_number") else "",
                    s.get("plan_phase") or "",
                    (s.get("started_at") or "")[:19],
                )
            console.print(table)
            return

        if stats_only:
            s = store.get_plan_linking_stats()
            console.print(f"[bold]Total sessions:[/] {s['total_sessions']}")
            console.print(f"[bold]Linked:[/] {s['linked_sessions']}")
            console.print(f"[bold]Unlinked:[/] {s['unlinked_sessions']}")
            if s["plans"]:
                table = Table(title="Plans")
                table.add_column("Plan", style="cyan")
                table.add_column("Sessions", style="green")
                for name, count in s["plans"].items():
                    table.add_row(name, str(count))
                console.print(table)
            return

        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        from ..pipeline.plan_linking import (
            run_plan_linking as _run,
        )

        console.print("[bold]Linking sessions to plans...[/]")
        result = _run(
            vector_store=store,
            repo_root=repo_root,
            project=project,
            force=force,
        )
        console.print(f"[green]Done![/] Checked: {result['sessions_checked']}, Linked: {result['sessions_linked']}")
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        store.close()


@app.command("export-obsidian")
def export_obsidian(
    vault_path: str = typer.Option(
        None, "--vault", "-v", help="Obsidian vault path (default: ~/.brainlayer-brain/BrainLayer)"
    ),
    project: str = typer.Option(None, "--project", "-p", help="Filter by project name"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing notes"),
) -> None:
    """Export BrainLayer data to Obsidian vault (Phase 9)."""
    from ..vector_store import VectorStore

    db_path = get_db_path()
    store = VectorStore(db_path)

    try:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        from ..pipeline.obsidian_export import (
            export_obsidian as _export,
        )

        console.print("[bold]Exporting to Obsidian vault...[/]")
        result = _export(
            vector_store=store,
            vault_path=vault_path,
            project=project,
            force=force,
        )
        status = "[red]Incomplete[/]" if result.get("failed") else "[green]Done![/]"
        console.print(
            f"{status} Sessions: {result['sessions']},"
            f" Files: {result['files']},"
            f" Plans: {result['plans']},"
            f" Dashboards: {result['dashboards']}"
        )
        console.print(f"Repaired: {result.get('repaired', 0)}, Failed: {result.get('failed', 0)}")
        for identifier in result.get("failed_ids", []):
            console.print(f"Could not write {identifier}")
        vault = vault_path or str(Path.home() / ".brainlayer-brain" / "BrainLayer")
        console.print(f"[dim]Vault: {vault}[/]")
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        store.close()
    if result.get("failed"):
        raise typer.Exit(1)


class _RewindArchiveBatcher:
    """Buffer rewind intents and durably hand them to the single writer."""

    def __init__(
        self,
        batch_size: int,
        flush_interval_ms: int,
        enqueue_batch=None,
        wall_clock=time.time,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.flush_interval_ms = max(1, int(flush_interval_ms))
        if enqueue_batch is None:
            from ..queue_io import enqueue_rewind_archive_batch

            enqueue_batch = enqueue_rewind_archive_batch
        self._enqueue_batch = enqueue_batch
        self._wall_clock = wall_clock
        self._pending: list[dict[str, object]] = []
        self._last_flush_at = time.perf_counter()

    def add(self, filepath: str, session_id: str, old_offset: int, new_offset: int) -> None:
        if not filepath or not session_id or old_offset <= new_offset or new_offset < 0:
            return
        self._pending.append(
            {
                "filepath": filepath,
                "session_id": session_id,
                "old_offset": int(old_offset),
                "new_offset": int(new_offset),
                "rewind_detected_at": float(self._wall_clock()),
            }
        )

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def flush(self, reason: str) -> int:
        if not self._pending:
            self._last_flush_at = time.perf_counter()
            return 0
        pending = [dict(intent) for intent in self._pending]
        self._enqueue_batch(pending)
        queued = len(pending)
        del self._pending[:queued]
        self._last_flush_at = time.perf_counter()
        rprint(f"  Queued {queued} offset-bounded rewind archive intent(s) ({reason})")
        return queued

    def maybe_flush(self, reason: str) -> int:
        now = time.perf_counter()
        if not self._pending:
            return 0
        if len(self._pending) >= self.batch_size:
            return self.flush(f"batch={self.batch_size}")
        elapsed_ms = int((now - self._last_flush_at) * 1000)
        if elapsed_ms >= self.flush_interval_ms:
            return self.flush(reason)
        return 0

    def close(self) -> None:
        pass


@app.command()
def watch(
    source: Optional[list[Path]] = typer.Option(
        None,
        "--source",
        "-s",
        help="Directory to watch for .jsonl files. Repeat to override default multi-provider roots.",
    ),
    poll_interval: float = typer.Option(
        30.0, "--poll", help="Poll interval in seconds (>=30s batching; see R3 constraints)"
    ),
    batch_size: int = typer.Option(10, "--batch-size", help="Flush after this many lines"),
    flush_interval: int = typer.Option(500, "--flush-ms", help="Flush interval in milliseconds"),
) -> None:
    """Watch for new JSONL conversations and index in real-time.

    Tail-follows Claude, Codex, Cursor, and Gemini JSONL roots by default,
    processes new lines through the classification/chunking pipeline, and
    enqueues chunks for the single-writer drain.

    This is a persistent process — run it as a LaunchAgent or in a terminal.
    """
    import signal

    from ..parent_death import install_parent_death_watcher
    from ..paths import get_db_path
    from ..watcher import JSONLWatcher, WatchRoot, default_watch_roots, enforce_min_poll_interval
    from ..watcher_bridge import create_flush_callback

    # Without this the root logger has no handler, so logging's lastResort emits only
    # WARNING+ and every logger.info in watcher.py -- the 60s liveness heartbeat and the
    # started/stopped markers -- is discarded. This is the one long-running daemon command
    # that was missing it, which is why watch.out.log held 1200 startup banners and no
    # evidence of what happened after any of them. Timestamps are load-bearing here: their
    # absence is what made a three-month-old restart pattern impossible to reconstruct.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )

    # After basicConfig, so a clamp warning is timestamped in watch.err.log rather than
    # emitted bare by logging's lastResort handler.
    requested_poll_interval = poll_interval
    poll_interval = enforce_min_poll_interval(poll_interval)
    if poll_interval != requested_poll_interval:
        rprint(
            f"[bold red]--poll {requested_poll_interval} violates the R3 >=30s batching constraint; "
            f"clamping to {poll_interval}s.[/] Re-run [bold]scripts/launchd/install.sh watch[/] to fix the caller."
        )

    install_parent_death_watcher()
    os.environ.setdefault("BRAINLAYER_ARBITRATED", "1")
    try:
        from ..deploy_drift import record_launch_from_environment

        record_launch_from_environment()
    except Exception:
        logging.getLogger(__name__).debug("Failed to record watcher launch provenance", exc_info=True)

    db_path = get_db_path()
    offsets_path = db_path.parent / "offsets.json"
    health_path = Path(os.environ.get("BRAINLAYER_WATCHER_HEALTH_PATH", str(db_path.parent / "watcher-health.json")))
    watch_roots = [WatchRoot("custom", item) for item in source] if source else default_watch_roots()

    rprint("[bold blue]זיכרון[/] Real-time JSONL watcher")
    for root in watch_roots:
        rprint(f"  Watching {root.provider}: [bold]{root.resolved_path}[/]")
    rprint(f"  Database: [bold]{db_path}[/]")
    rprint(f"  Offsets:  [bold]{offsets_path}[/]")
    rprint(f"  Health:   [bold]{health_path}[/]")
    rprint(f"  Poll: {poll_interval}s | Batch: {batch_size} | Flush: {flush_interval}ms")
    rprint("  Writer:   queue arbitration (drain owns DB writes)")
    rprint()

    on_flush = create_flush_callback(db_path, arbitrated=True)
    rewind_archive_batch_size = 50
    rewind_archive_interval_ms = flush_interval * 3
    if env_batch := os.environ.get("BRAINLAYER_REWIND_ARCHIVE_BATCH"):
        try:
            rewind_archive_batch_size = max(1, int(env_batch))
        except ValueError:
            rprint(
                f"[yellow]Invalid BRAINLAYER_REWIND_ARCHIVE_BATCH={env_batch}, using default {rewind_archive_batch_size}[/]"
            )
    if env_interval := os.environ.get("BRAINLAYER_REWIND_ARCHIVE_INTERVAL_MS"):
        try:
            rewind_archive_interval_ms = max(1, int(env_interval))
        except ValueError:
            rprint(
                f"[yellow]Invalid BRAINLAYER_REWIND_ARCHIVE_INTERVAL_MS={env_interval}, using default {rewind_archive_interval_ms}ms[/]"
            )

    rewind_archiver = _RewindArchiveBatcher(
        batch_size=rewind_archive_batch_size,
        flush_interval_ms=rewind_archive_interval_ms,
    )

    def on_rewind(filepath: str, session_id: str, old_offset: int, new_offset: int):
        """Handle checkpoint restore — soft-archive chunks from reverted timeline."""
        rprint(f"[bold yellow]Rewind detected:[/] {session_id} ({old_offset}→{new_offset})")
        rewind_archiver.add(filepath, session_id, old_offset, new_offset)
        try:
            rewind_archiver.maybe_flush(f"interval={rewind_archive_interval_ms}ms")
        except Exception as e:
            rprint(f"  [red]Failed to queue reverted-chunk archival; will retry on tick: {e}[/]")

    def on_tick() -> None:
        try:
            rewind_archiver.maybe_flush(f"interval={rewind_archive_interval_ms}ms")
        except Exception as e:
            rprint(f"  [red]Failed to queue reverted-chunk archival; will retry on tick: {e}[/]")

    watcher = JSONLWatcher(
        watch_roots=watch_roots,
        registry_path=offsets_path,
        on_flush=on_flush,
        on_rewind=on_rewind,
        on_tick=on_tick,
        db_path=db_path,
        poll_interval_s=poll_interval,
        batch_size=batch_size,
        flush_interval_ms=flush_interval,
        health_path=health_path,
    )

    def handle_signal(signum, frame):
        rprint("\n[bold yellow]Stopping watcher...[/]")
        watcher.stop()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        watcher.start()
    finally:
        try:
            rewind_archiver.flush("shutdown")
        except Exception as e:
            rprint(f"  [red]Failed to queue pending rewind archival during shutdown: {e}[/]")
        rewind_archiver.close()
    rprint(f"[bold green]Done.[/] Total flushed: {watcher.indexer.total_flushed}")


@app.command("watch-backfill")
def watch_backfill(
    source: Optional[list[Path]] = typer.Option(
        None,
        "--source",
        "-s",
        help="Directory to scan for .jsonl files. Repeat to override default multi-provider roots.",
    ),
    home: Optional[Path] = typer.Option(
        None,
        "--home",
        help="Home directory used to build default watch roots.",
    ),
    registry: Optional[Path] = typer.Option(
        None,
        "--registry",
        help="Offset registry path. Defaults to the live BrainLayer offsets file.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report files that would be replayed without writing."),
    max_cycles: int = typer.Option(100, "--max-cycles", min=1, help="Maximum poll cycles to run."),
) -> None:
    """One-shot replay for watched JSONL roots using the durable queue writer path."""
    from ..paths import get_db_path
    from ..watcher import JSONLWatcher, WatchRoot, default_watch_roots
    from ..watcher_bridge import create_flush_callback

    db_path = get_db_path()
    registry_path = registry.expanduser() if registry else db_path.parent / "offsets.json"
    watch_roots = [WatchRoot("custom", item) for item in source] if source else default_watch_roots(home=home)

    if dry_run:
        watcher = JSONLWatcher(
            watch_roots=watch_roots,
            registry_path=registry_path,
            on_flush=lambda items: None,
            db_path=db_path,
        )
        files = watcher._discover_jsonl_files()
        provider_counts: dict[str, int] = {}
        for path in files:
            provider = watcher.provider_for_file(path)
            provider_counts[provider] = provider_counts.get(provider, 0) + 1
        provider_summary = " ".join(f"{provider}={count}" for provider, count in sorted(provider_counts.items()))
        rprint(f"candidate_files={len(files)} {provider_summary} processed_entries=0 registry={registry_path}")
        return

    watcher = JSONLWatcher(
        watch_roots=watch_roots,
        registry_path=registry_path,
        on_flush=create_flush_callback(db_path, arbitrated=True),
        db_path=db_path,
    )
    processed = 0
    cycles = 0
    try:
        while cycles < max_cycles:
            cycles += 1
            count = watcher.poll_once()
            processed += count
            if count == 0 and not watcher.last_poll_made_progress:
                break
        watcher.indexer.flush()
        watcher.registry.flush()
    finally:
        watcher.stop()  # Reap retained zstd decoders on budget exits and failures.
    pending = watcher.archive_status()
    unfinished = sum(value for key, value in pending.items() if key != "represented_cold")
    if sum(pending.values()):
        breakdown = " ".join(f"{key}={value}" for key, value in pending.items())
        rprint(f"held_archives={sum(pending.values())} {breakdown} processed_entries={processed} cycles={cycles}")
    if unfinished:
        raise typer.Exit(2)
    rprint(f"processed_entries={processed} cycles={cycles} registry={registry_path}")


def _looks_like_watchdog_interrupt(exc: BaseException) -> bool:
    """Is this exception the interrupt the watchdog asked for, rather than a real failure?

    apsw raises `InterruptError` out of the statement `sqlite3_interrupt` aborted. Matched by
    name so this module needs no apsw import and still recognises a wrapped equivalent.
    """
    return type(exc).__name__ in {"InterruptError", "IndexDeadlineExceeded"}


def _discover_jsonl_files(entries, watchdog) -> list[Path]:
    """Materialise a discovery walk while staying answerable to the cap.

    `list(source.rglob(...))` is one opaque call: a walk that stalls on a slow mount returns
    nothing to check against the deadline until it finishes. Consuming the generator lets the
    cap be checked as the walk proceeds, and keeps `phase=discover` current in the heartbeat.
    """
    found: list[Path] = []
    for position, entry in enumerate(entries):
        # Every 64 entries: often enough to bound a stalled walk, cheap enough not to add a
        # clock read per file on a 12,000-file tree.
        if position % 64 == 0:
            watchdog.raise_if_expired()
        found.append(entry)
    watchdog.note_progress()
    return found


def _attach_interrupt(watchdog):
    """Hand the writer connection's interrupt to the watchdog, loudly if it cannot be had."""

    def hook(conn) -> None:
        try:
            interrupt = getattr(conn, "interrupt", None)
            if not callable(interrupt):
                watchdog.note_uninterruptible(f"connection {type(conn).__name__} exposes no interrupt()")
                return
            watchdog.set_interrupt(interrupt)
        except Exception as exc:
            # Never let attaching the lever break the open -- but never lose the fact either.
            watchdog.note_uninterruptible(f"{type(exc).__name__}: {exc}")

    return hook


def _exit_on_index_deadline(
    cause: BaseException,
    *,
    watchdog: object | None,
    max_runtime_s: float,
    start_monotonic: float,
    committed_chunks: int,
    files_completed: int,
    current_file: Path | None,
    unwind_error: str | None = None,
    checkpoint: _CalendarIndexCheckpoint | None = None,
    finalize: Callable[[], None] | None = None,
) -> typer.Exit:
    """Emit the cap alarm once and return the Exit the caller should raise.

    The watchdog alarms the moment the deadline passes, so the run is on the record even
    while a stuck phase is still unwinding. When it already did, this adds the final
    committed counts as a plain line instead of a second alarm -- one cap, one alarm.
    """
    from ..alarm import build_alarm, emit_alarm

    if finalize is not None:
        finalize()
    escalated = watchdog is not None and getattr(watchdog, "escalation_attempted", False)
    if (
        checkpoint is not None
        and (committed_chunks > 0 or checkpoint.pass_consumed > 0)
        and _looks_like_watchdog_interrupt(cause)
        and not escalated
    ):
        rprint(
            "[bold yellow]INDEX_CHECKPOINTED[/] status=checkpointed "
            f"committed_chunks={committed_chunks} files_completed={files_completed} "
            f"checkpoint={checkpoint.path} {checkpoint.summary()}"
        )
        return typer.Exit(0)

    recorded = watchdog is not None and getattr(
        watchdog, "alarm_emitted" if checkpoint is None else "escalation_emitted", False
    )
    if recorded:
        rprint(
            "[bold red]INDEX_RUNTIME_EXCEEDED[/] final: "
            f"phase={watchdog.phase} committed_chunks={committed_chunks} "
            f"files_completed={files_completed} cause={type(cause).__name__}"
            + (f" unwind_error={unwind_error}" if unwind_error else "")
        )
        return typer.Exit(1)

    alarm_context: dict[str, object] = {
        "max_runtime_s": max_runtime_s,
        "elapsed_s": round(max(0.0, time.monotonic() - start_monotonic), 3),
        "committed_chunks": committed_chunks,
        "files_completed": files_completed,
        "source_file": str(current_file) if current_file else None,
    }
    if unwind_error is not None:
        alarm_context["unwind_error"] = unwind_error
    if watchdog is not None:
        alarm_context["phase"] = watchdog.phase
    alarm = build_alarm(
        "INDEX_RUNTIME_EXCEEDED",
        "brainlayer index exceeded its maximum runtime and stopped at a transaction boundary",
        alarm_context,
    )
    emit_alarm(alarm)
    return typer.Exit(alarm.exit_code)


@app.command("index-fast", hidden=True)
def index_fast(
    source: Path = typer.Argument(
        Path.home() / ".claude" / "projects", help="Source directory containing JSONL conversations"
    ),
    project: str = typer.Option(None, "--project", "-p", help="Only index specific project (folder name)"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-index all files (ignore cache)"),
) -> None:
    """Index using new fast sqlite-vec backend."""
    watchdog = None
    checkpoint = None
    calendar_embeddings = None
    skipped_empty_chunks = 0
    rejected_chunks = 0
    pass_deferred = False
    admission = None
    finalized = False
    custody_deadline = None
    timings_ms = dict(model_load_ms=0.0, encode_ms=0.0, write_ms=0.0, checkpoint_ms=0.0)

    def record_timing(name: str, milliseconds: float) -> None:
        timings_ms[name] = timings_ms.get(name, 0.0) + milliseconds

    def save_checkpoint(*args, **kwargs) -> None:
        watchdog.set_phase("checkpoint")
        started = time.perf_counter()
        try:
            checkpoint.save(*args, **kwargs)
        finally:
            record_timing("checkpoint_ms", (time.perf_counter() - started) * 1000)
        watchdog.note_progress()

    def finalize_checkpoint() -> None:
        nonlocal finalized
        if checkpoint is None or finalized:
            return
        # A failed publication is never retried as a healthy completion by finally.
        finalized = True
        watchdog.set_phase("publish_backlog")
        started = time.perf_counter()
        try:
            failed = checkpoint.finish(deferred=pass_deferred, timings_ms=timings_ms)
        except Exception as exc:
            rprint(f"[red]INDEX_FINALIZATION_FAILED[/] {type(exc).__name__}: {exc}")
            raise typer.Exit(1) from exc
        rprint(
            "INDEX_FINALIZED "
            + " ".join(f"{key}={value:.3f}" for key, value in timings_ms.items())
            + f" publication_ms={(time.perf_counter() - started) * 1000:.3f}"
        )
        if time.monotonic() >= custody_deadline or watchdog.escalation_attempted:
            from ..alarm import build_alarm, emit_alarm

            if not watchdog.escalation_emitted:
                emit_alarm(
                    build_alarm(
                        "INDEX_RUNTIME_EXCEEDED",
                        "brainlayer index finalization exceeded calendar custody",
                        watchdog.context(),
                    )
                )
            raise typer.Exit(1)
        if failed:
            raise typer.Exit(1)

    def note_skipped_empty(count: int) -> None:
        nonlocal skipped_empty_chunks
        skipped_empty_chunks += count

    def note_rejected(count: int) -> None:
        nonlocal rejected_chunks
        rejected_chunks += count
        if checkpoint is not None:
            checkpoint.rejected_chunks += count

    calendar = os.environ.get("BRAINLAYER_LAUNCHD_SERVICE") == "index"
    try:
        from contextlib import ExitStack

        import apsw

        from ..hotlane_budget import index_max_load
        from ..index_admission import AdmissionBackoff, IndexAdmissionExhausted
        from ..index_budget import CALENDAR_INDEX_UNWIND_S, calendar_index_work_budget_s
        from ..index_new import CalendarEmbeddings, IndexLoadDeferred, index_chunks_to_sqlite
        from ..index_watchdog import IndexWatchdog
        from ..note_project import encoded_project, repository_project, session_folder
        from ..pipeline.chunk import chunk_content
        from ..pipeline.classify import classify_content
        from ..pipeline.extract import parse_jsonl
        from ..runtime_store import ReadonlyStore, open_writer_store
        from ..vector_store import IndexDeadlineExceeded, WriterInUseError, temporary_write_busy_timeout_ms

        if not source.exists():
            rprint(f"[bold red]Error:[/] Source directory not found: {source}")
            raise typer.Exit(1)

        # #1349 first-calendar policy: the scheduled pass never creates a database. Decide BEFORE
        # the checkpoint sidecar (which stats the DB) or the writer (which refuses an absent DB)
        # are built, so an absent DB is one actionable rc78 instead of two unrelated tracebacks.
        # `brainlayer bootstrap-db` is the explicit creator. Interactive runs keep the writer's
        # own fail-closed refusal.
        if calendar:
            db_path = get_db_path()
            if os.path.lexists(db_path) and not db_path.exists():
                rprint(f"INDEX_DB_UNAVAILABLE db={db_path} reason=dangling_symlink")
                raise typer.Exit(1)
            if not os.path.lexists(db_path):
                rprint(f'INDEX_BOOTSTRAP_REQUIRED db={db_path} run="brainlayer bootstrap-db"')
                raise typer.Exit(78)

        start_time = time.time()
        start_monotonic = time.monotonic()
        max_runtime_s = _index_max_runtime_s()
        if calendar:
            max_runtime_s = _calendar_index_budget_s()
            if max_runtime_s <= 0:
                rprint("[yellow]INDEX_DEFERRED maintenance_window=04:00-06:00[/]")
                raise typer.Exit(75)
            custody_deadline = start_monotonic + max_runtime_s + CALENDAR_INDEX_UNWIND_S
            max_runtime_s = calendar_index_work_budget_s(max_runtime_s)
        deadline_monotonic = start_monotonic + max_runtime_s
        if calendar:
            rprint(
                f"INDEX_BUDGET work_s={max_runtime_s:.3f} "
                f"custody_s={custody_deadline - start_monotonic:.3f} "
                f"finalization_reserve_s={custody_deadline - deadline_monotonic:.3f}"
            )

        # Find JSONL files
        total_chunks = 0
        files_completed = 0
        current_file: Path | None = None

        # Armed BEFORE discovery, not after: a hung directory walk is a silent phase like any
        # other, and charging it against the cap without watching it only fixed the arithmetic.
        with ExitStack() as stack:
            # Owned by the outer finally, so close and durable publication stay watched.
            watchdog = IndexWatchdog(
                # The CLI's clock and the CLI's start, so there is ONE deadline shared with
                # the CLI rather than a fresh budget granted at arming time.
                started_at=start_monotonic,
                max_runtime_s=max_runtime_s,
                monotonic=time.monotonic,
                counters=lambda: {
                    "committed_chunks": total_chunks,
                    "files_completed": files_completed,
                    "source_file": str(current_file) if current_file else None,
                },
                phase="discover",
                yield_grace_s=custody_deadline - deadline_monotonic if calendar else 0,
                # A calendar deadline is a planned yield. The main thread decides
                # checkpointed vs failed only AFTER the writer has unwound.
                emit=(lambda alarm: rprint(f"INDEX_PASS_CAP_REACHED phase={alarm.context['phase']}"))
                if calendar
                else None,
            ).start()

            if project:
                project_dir = source / project
                if not project_dir.exists():
                    rprint(f"[bold red]Error:[/] Project directory not found: {project_dir}")
                    raise typer.Exit(1)
                jsonl_files = _discover_jsonl_files(project_dir.glob("*.jsonl"), watchdog)
                if not jsonl_files:
                    rprint(f"[bold red]Error:[/] No JSONL files found in project: {project_dir}")
                    raise typer.Exit(1)
            else:
                jsonl_files = _discover_jsonl_files(source.rglob("*.jsonl"), watchdog)
                if not jsonl_files:
                    rprint(f"[bold red]Error:[/] No JSONL files found in: {source}")
                    raise typer.Exit(1)

            if calendar:
                jsonl_files.sort()
                calendar_embeddings = CalendarEmbeddings(get_db_path(), index_max_load())
                checkpoint = _CalendarIndexCheckpoint(get_db_path(), source, project, force)
                checkpoint.begin(jsonl_files, watchdog.raise_if_expired)
                # Inventory counts, never embeddings, within the same watchdog budget.
                # Cache unchanged totals; explicitly report uncounted files if the cap interrupts discovery.
                for path in jsonl_files:
                    watchdog.raise_if_expired()
                    key = str(path.resolve())
                    if checkpoint.catalog[key]["total"] is not None or checkpoint.quarantined(path):
                        continue
                    try:
                        from ..system_prompt_guard import looks_like_system_prompt

                        count = 0
                        for record in parse_jsonl(path):
                            watchdog.raise_if_expired()
                            classified = classify_content(record)
                            if classified is not None:
                                count += sum(
                                    1
                                    for c in chunk_content(classified)
                                    if not c.metadata.get("is_system_prompt")
                                    and not looks_like_system_prompt(c.content)
                                )
                        checkpoint.measured(path, count)
                    except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                        if watchdog.expired or _looks_like_watchdog_interrupt(exc):
                            raise
                        checkpoint.skip_resource(path, exc)
                        # Count and classify deterministic failures only once in the actual file attempt.
                        continue
                checkpoint.mark_backlog_before()
            rprint(f"[bold blue]זיכרון[/] - Fast Indexing: [bold]{len(jsonl_files)}[/] files")

            watchdog.set_phase("open_store")
            if calendar:
                # Reuse the resident writer's bounded SQLite coordination. Keep
                # retries within this pass, then yield without discarding progress.
                stack.enter_context(temporary_write_busy_timeout_ms(1000, deadline=deadline_monotonic))
                # Resident writers commit around us; one lost race is not the night.
                # Back off and retry inside this budget -- never a second concurrent
                # writer, never a longer busy_timeout -- and defer only if no
                # writer-idle window opens before the deadline.
                admission = AdmissionBackoff(
                    deadline_monotonic,
                    on_wait=lambda retry, delay, exc: rprint(
                        f"INDEX_ADMISSION_WAIT retry={retry} delay_s={delay:.1f} cause={type(exc).__name__}"
                    ),
                )

            # sqlite3_interrupt is the only lever that reaches the inner statements FTS5 and
            # vec0 drive; apsw documents calling it from another thread as safe. The hook hands
            # it over BEFORE the schema probe runs, so open_store -- which has no cap of its
            # own and is the likeliest phase behind the M1's 12h run -- is abortable too.
            def open_store():
                return stack.enter_context(open_writer_store(get_db_path(), on_connection=_attach_interrupt(watchdog)))

            # Detach only AFTER the writer closes; never interrupt a closed connection.
            stack.callback(watchdog.set_interrupt, None)
            runtime_store = admission.run(open_store) if admission is not None else open_store()
            stack.callback(watchdog.set_phase, "close_store")
            if calendar:
                # The sidecar may survive a host crash. Commit its rows durably
                # BEFORE publishing a skip offset: EXTRA equals FULL in WAL and
                # also syncs the rollback-journal directory in DELETE mode.
                # Connection-local, so resident/interactive writers retain their policy.
                runtime_store.conn.execute("PRAGMA synchronous = EXTRA")
                runtime_store.conn.execute("PRAGMA fullfsync = ON")
            progress = stack.enter_context(
                Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TaskProgressColumn(),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                )
            )
            task = progress.add_task("Processing files...", total=len(jsonl_files))

            work = calendar_embeddings.files(jsonl_files, deadline_monotonic) if calendar else enumerate(jsonl_files)
            for i, jsonl_file in work:
                current_file = jsonl_file
                watchdog.set_phase(f"parse:{jsonl_file.name}")
                watchdog.raise_if_expired()
                signature = checkpoint.signature(jsonl_file) if checkpoint else None
                saved = checkpoint.entry(jsonl_file, signature) if checkpoint else {}
                if checkpoint:
                    key = str(jsonl_file.resolve())
                    checkpoint.current[key] = saved
                    if checkpoint.catalog[key]["signature"] != signature:
                        checkpoint.catalog[key] = dict(signature=signature, total=None)
                if saved.get("done"):
                    progress.update(task, completed=i + 1)
                    continue
                if checkpoint and (
                    checkpoint.quarantined(jsonl_file) or str(jsonl_file.resolve()) in checkpoint.resource_faults
                ):
                    continue
                try:
                    if checkpoint:
                        # Fingerprint before embedding/COMMIT so a post-commit deadline cannot
                        # interrupt publication of an already proven complete input batch.
                        checkpoint.fingerprint(jsonl_file, signature[1])
                    raw_proj = jsonl_file.parent.name if jsonl_file.parent != source else None
                    folder = jsonl_file.relative_to(source).parts[0] if raw_proj else None
                    old_project = _normalize_project_name(raw_proj) if raw_proj else None
                    proj_name = None

                    # Parse, classify, and chunk each entry
                    all_chunks = []
                    for entry in parse_jsonl(jsonl_file):
                        watchdog.raise_if_expired()
                        if folder and proj_name is None:
                            if start := session_folder(folder, entry.get("cwd")):
                                proj_name = repository_project(start) or old_project
                        classified = classify_content(entry)
                        if classified is not None:  # Skip noise entries
                            chunks = chunk_content(classified)
                            all_chunks.extend(chunks)

                    if all_chunks:
                        if folder and proj_name is None:
                            proj_name = encoded_project(folder) or old_project

                        # Index with progress callback
                        def progress_callback(embedded_count, total_embed):
                            pass  # Could update sub-progress here

                        watchdog.set_phase(f"embed_and_upsert:{jsonl_file.name}")
                        if checkpoint:
                            from ..system_prompt_guard import looks_like_system_prompt

                            # Match the adapter's admission BEFORE assigning global positions.
                            all_chunks = [
                                c
                                for c in all_chunks
                                if not c.metadata.get("is_system_prompt") and not looks_like_system_prompt(c.content)
                            ]
                            checkpoint.measured(jsonl_file, len(all_chunks))
                            offset = saved.get("next_chunk", 0)
                            for start in range(offset, len(all_chunks), 64):
                                watchdog.raise_if_expired()
                                batch = all_chunks[start : start + 64]
                                try:
                                    total_chunks += index_chunks_to_sqlite(
                                        batch,
                                        source_file=str(jsonl_file),
                                        project=proj_name,
                                        alias_project=old_project if old_project != proj_name else None,
                                        on_progress=progress_callback,
                                        deadline_monotonic=deadline_monotonic,
                                        store=runtime_store,
                                        start_position=start,
                                        calendar_embeddings=calendar_embeddings,
                                        on_skipped_empty=note_skipped_empty,
                                        on_rejected=note_rejected,
                                        on_busy=admission.wait if admission is not None else None,
                                        on_timing=record_timing,
                                        on_phase=watchdog.set_phase,
                                    )
                                    if admission is not None:
                                        admission.admitted()
                                except (IndexAdmissionExhausted, apsw.BusyError) as exc:
                                    # Rows committed before the lost race are durable:
                                    # count them and resume after them, never replay them.
                                    cause = getattr(exc, "cause", exc)
                                    durable = getattr(cause, "committed_count", 0)
                                    if durable:
                                        total_chunks += durable
                                        save_checkpoint(jsonl_file, signature, cause.next_position)
                                    raise
                                except IndexDeadlineExceeded as exc:
                                    if exc.completed_input_count == len(batch):
                                        save_checkpoint(
                                            jsonl_file,
                                            signature,
                                            start + len(batch),
                                            done=start + len(batch) == len(all_chunks),
                                        )
                                    raise
                                save_checkpoint(
                                    jsonl_file,
                                    signature,
                                    start + len(batch),
                                    done=start + len(batch) == len(all_chunks),
                                )
                                watchdog.raise_if_expired()
                        else:
                            indexed = index_chunks_to_sqlite(
                                all_chunks,
                                source_file=str(jsonl_file),
                                project=proj_name,
                                alias_project=old_project if old_project != proj_name else None,
                                on_progress=progress_callback,
                                deadline_monotonic=deadline_monotonic,
                                store=runtime_store,
                                on_skipped_empty=note_skipped_empty,
                                on_rejected=note_rejected,
                            )
                            total_chunks += indexed
                        watchdog.raise_if_expired(processed_count=0)
                    if checkpoint:
                        save_checkpoint(jsonl_file, signature, len(all_chunks), done=True)
                    files_completed = i + 1
                    watchdog.note_progress()
                    watchdog.raise_if_expired()
                except IndexLoadDeferred:
                    calendar_embeddings.pending.append((i, jsonl_file))
                    continue
                except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                    if (
                        not checkpoint
                        or checkpoint.checkpoint_write_failed
                        or watchdog.expired
                        or time.monotonic() >= deadline_monotonic
                        or _looks_like_watchdog_interrupt(exc)
                    ):
                        raise
                    if checkpoint.skip_resource(jsonl_file, exc):
                        continue
                    if not checkpoint.failed(jsonl_file, exc):
                        raise
                    rprint(f"[red]INDEX_QUARANTINED[/] file={jsonl_file} cause={type(exc).__name__}")
                    continue
                # Update progress
                elapsed = time.time() - start_time
                files_done = i + 1
                rate_per_min = (files_done / elapsed) * 60 if elapsed > 0 else 0
                chunks_per_min = (total_chunks / elapsed) * 60 if elapsed > 0 else 0

                progress.update(
                    task,
                    completed=files_done,
                    description=f"[cyan]{jsonl_file.name[:30]}[/] • {total_chunks:,} chunks • {rate_per_min:.1f} f/m • {chunks_per_min:.0f} c/m",
                )

        finalize_checkpoint()
        elapsed_total = time.time() - start_time
        rprint(
            f"\n[bold green]✓[/] Indexed [bold]{total_chunks:,}[/] chunks from [bold]{len(jsonl_files):,}[/] files in [bold]{elapsed_total / 60:.1f}[/] minutes"
        )

    except IndexDeadlineExceeded as exc:
        raise _exit_on_index_deadline(
            exc,
            watchdog=watchdog,
            max_runtime_s=max_runtime_s,
            start_monotonic=start_monotonic,
            committed_chunks=total_chunks + exc.processed_count,
            files_completed=files_completed,
            current_file=current_file,
            checkpoint=checkpoint,
            finalize=finalize_checkpoint,
        ) from exc
    except typer.Exit:
        raise
    except Exception as e:
        if calendar and isinstance(e, IndexLoadDeferred):
            pass_deferred = not (total_chunks or checkpoint.pass_consumed)
            label = "INDEX_DEFERRED" if pass_deferred else "INDEX_CHECKPOINTED"
            rprint(f"{label} embedding reason={e} committed_chunks={total_chunks} {checkpoint.delta_summary()}")
            raise typer.Exit(75 if pass_deferred else 0) from e
        if calendar and isinstance(e, IndexAdmissionExhausted):
            # rc75 means exactly this: the budget ran out without a writer-idle window.
            pass_deferred = True
            rprint(
                "[yellow]INDEX_DEFERRED resident_writer_busy[/] "
                f"committed_chunks={total_chunks} files_completed={files_completed} "
                f"cause={type(e.cause).__name__} admission_retries={e.retries} "
                f"admission_wait_s={e.waited_s:.1f} {checkpoint.delta_summary() if checkpoint else ''}"
            )
            raise typer.Exit(75) from e
        if calendar and isinstance(e, (apsw.BusyError, WriterInUseError)):
            # Attribute a deadline-shaped busy error to the cap; genuine writer
            # contention before that deadline still defers with rc75.
            if (
                watchdog is not None
                and (watchdog.expired or time.monotonic() >= watchdog.deadline_monotonic)
                and (total_chunks == 0 or isinstance(e, apsw.BusyError))
            ):
                raise _exit_on_index_deadline(
                    IndexDeadlineExceeded(0),
                    watchdog=watchdog,
                    max_runtime_s=max_runtime_s,
                    start_monotonic=start_monotonic,
                    committed_chunks=total_chunks,
                    files_completed=files_completed,
                    current_file=current_file,
                    checkpoint=checkpoint,
                    finalize=finalize_checkpoint,
                ) from e
            pass_deferred = True
            rprint(
                "[yellow]INDEX_DEFERRED resident_writer_busy[/] "
                f"committed_chunks={total_chunks} files_completed={files_completed} "
                f"cause={type(e).__name__} admission_retries={admission.retries if admission else 0} "
                f"{checkpoint.delta_summary() if checkpoint else ''}"
            )
            raise typer.Exit(75) from e
        # An expired watchdog means the cap is part of the story -- but NOT that this
        # exception is the cap. An interrupt we asked for is; a schema mismatch, an I/O error
        # or an OOM during the unwind is a real failure that happens to land late, and
        # relabelling it INDEX_RUNTIME_EXCEEDED would throw away the only actionable cause.
        # So: report the cap alarm AND keep the original error's type, message and exit path.
        if watchdog is not None and watchdog.expired:
            unwind_error = f"{type(e).__name__}: {e}"
            if not _looks_like_watchdog_interrupt(e):
                rprint(f"[bold red]Error after the cap:[/] {unwind_error}")
            raise _exit_on_index_deadline(
                e,
                watchdog=watchdog,
                max_runtime_s=max_runtime_s,
                start_monotonic=start_monotonic,
                committed_chunks=total_chunks,
                files_completed=files_completed,
                current_file=current_file,
                unwind_error=unwind_error,
                checkpoint=checkpoint,
                finalize=finalize_checkpoint,
            ) from e
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    finally:
        try:
            if calendar_embeddings is not None:
                rprint(
                    f"INDEX_VECTORS checked={calendar_embeddings.checked} current={calendar_embeddings.current} "
                    f"watcher_current={calendar_embeddings.watcher}"
                )
            rprint(f"Index admission: skipped_empty_chunks={skipped_empty_chunks} rejected_chunks={rejected_chunks}")
            finalize_checkpoint()
        finally:
            if watchdog is not None:
                watchdog.stop()


@app.command("ingest-t3")
def ingest_t3_command(
    state_db: Optional[Path] = typer.Option(
        None,
        "--state-db",
        help="Read-only T3 state SQLite database.",
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="BrainLayer destination database."),
    health_path: Optional[Path] = typer.Option(
        None,
        "--health-path",
        help="T3 ingestion health JSON path.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Read and plan chunks without writing BrainLayer."),
    projection_version: Optional[int] = typer.Option(
        None,
        "--projection-version",
        min=1,
        max=2,
        help="Override automatic T3 projection selection: 1 (legacy) or 2 (V2).",
    ),
) -> None:
    """Ingest the live T3 thread projection into BrainLayer."""
    from ..ingest.t3 import ingest_t3
    from ..paths import get_db_path, resolve_t3_health_path

    resolved_db = db.expanduser() if db is not None else get_db_path()
    from ..vector_store import WriterInUseError

    try:
        result = ingest_t3(
            state_db.expanduser() if state_db is not None else None,
            db_path=resolved_db,
            health_path=resolve_t3_health_path(resolved_db, health_path),
            dry_run=dry_run,
            projection_version=projection_version,
        )
    except WriterInUseError:
        rprint("[yellow]T3 ingest deferred: destination writer busy; retry next interval. See T3 health.[/]")
        return
    mode = "dry-run " if dry_run else ""
    rprint(
        f"{mode}threads_seen={result.threads_seen} "
        f"threads_ingested={result.threads_ingested} "
        f"messages_seen={result.messages_seen} "
        f"messages_ingested={result.messages_ingested} "
        f"chunks_planned={result.chunks_planned} "
        f"chunks_indexed={result.chunks_indexed} "
        f"chunks_deferred={result.chunks_deferred} "
        f"duplicates_accepted={result.duplicates_accepted}"
    )


@app.command("t3-audit")
def t3_audit_command(
    state_db: Optional[Path] = typer.Option(None, "--state-db"),
    db: Optional[Path] = typer.Option(None, "--db"),
    health_path: Optional[Path] = typer.Option(None, "--health-path"),
    projection_version: Optional[int] = typer.Option(None, "--projection-version", min=1, max=2),
) -> None:
    """Read-only daily check that old T3 messages have stored text coverage."""
    from ..ingest.t3_audit import audit_t3
    from ..paths import get_db_path, resolve_t3_health_path

    resolved = db.expanduser() if db else get_db_path()
    result = audit_t3(
        state_db,
        db_path=resolved,
        health_path=resolve_t3_health_path(resolved, health_path),
        projection_version=projection_version,
    )
    rprint(
        f"uncovered_new = {result['uncovered_new']} uncovered_known = {result['uncovered_known']} checked = {result['checked']}"
    )
    if result["uncovered_new"]:
        raise typer.Exit(1)


@app.command("ingest-codex")
def ingest_codex(
    path: Optional[Path] = typer.Argument(
        None,
        help="Codex session JSONL file or sessions directory (default: ~/.codex/sessions)",
    ),
    project: str = typer.Option(None, "--project", "-p", help="Override project name"),
    since_days: int = typer.Option(None, "--since-days", "-d", help="Only process last N days"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Parse but do not write to DB"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print each classified entry"),
    receipts_out: Optional[Path] = typer.Option(
        None, "--receipts-out", help="New durable JSONL receipt file; required for non-dry manifest replay."
    ),
    from_manifest: Optional[Path] = typer.Option(
        None, "--from-manifest", help="Admit only stat-pinned compressed files in this JSONL manifest."
    ),
    manifest_machine: Optional[str] = typer.Option(
        None, "--manifest-machine", help="Select this machine's manifest rows."
    ),
    manifest_start: int = typer.Option(
        0, "--manifest-start", min=0, help="Start at this zero-based row within the selected machine."
    ),
    max_files: int = typer.Option(2, "--max-files", min=1, help="Manifest file admission cap."),
    max_decoded_bytes: int = typer.Option(
        1048576, "--max-decoded-bytes", min=1, help="Manifest total decoded-byte budget."
    ),
) -> None:
    """Ingest Codex (GPT-5.4) session transcripts into BrainLayer.

    Normalizes ~/.codex/sessions/YYYY/MM/DD/*.jsonl into searchable chunks
    with source='codex_cli'. Already-indexed sessions are skipped automatically.
    """
    from ..ingest.codex import ingest_codex_dir, ingest_codex_session
    from ..paths import DEFAULT_DB_PATH

    db_path = DEFAULT_DB_PATH

    if from_manifest:
        from ..ingest.codex_manifest import ingest_codex_manifest
        from ..paths import resolve_db_path

        if path or project or since_days:
            raise typer.BadParameter("--from-manifest cannot be combined with path, --project or --since-days")
        if not from_manifest.is_file():
            raise typer.BadParameter(f"manifest file not found: {from_manifest}")
        if manifest_machine not in {None, "M1", "M4"}:
            raise typer.BadParameter("--manifest-machine must be M1 or M4")
        if not dry_run and receipts_out is None:
            raise typer.BadParameter("--receipts-out is required for non-dry manifest runs")
        failed = False
        try:
            for receipt in ingest_codex_manifest(
                from_manifest,
                resolve_db_path(),
                dry_run=dry_run,
                max_files=max_files,
                max_decoded_bytes=max_decoded_bytes,
                machine=manifest_machine,
                start_at=manifest_start,
                receipts_out=receipts_out,
            ):
                print(json.dumps(receipt, sort_keys=True))
                failed |= bool(receipt["skip_reason"])
        except (OSError, ValueError) as error:
            raise typer.BadParameter(str(error)) from error
        if failed:
            raise typer.Exit(2)
        return

    if receipts_out is not None:
        raise typer.BadParameter("--receipts-out requires --from-manifest")
    try:
        if path and path.is_file():
            rprint(f"[bold blue]זיכרון[/] — Ingesting Codex session: [bold]{path.name}[/]")
            with console.status("Indexing..."):
                n = ingest_codex_session(
                    path,
                    db_path=db_path,
                    project_override=project,
                    dry_run=dry_run,
                    verbose=verbose,
                )
            rprint(f"[bold green]✓[/] Indexed [bold]{n}[/] chunks from {path.name}")
        else:
            sessions_root = path if path else None
            label = str(sessions_root) if sessions_root else "~/.codex/sessions"
            rprint(f"[bold blue]זיכרון[/] — Ingesting Codex sessions from: [bold]{label}[/]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Scanning sessions...", total=None)
                failed_files = []
                files, chunks = ingest_codex_dir(
                    sessions_dir=sessions_root,
                    db_path=db_path,
                    project_override=project,
                    since_days=since_days,
                    dry_run=dry_run,
                    verbose=verbose,
                    failed_files=failed_files,
                )
                status = "Incomplete" if failed_files else "Done"
                progress.update(task, description=f"{status} — {files} files, {chunks:,} chunks")
            tag = " [dim](dry run)[/]" if dry_run else ""
            if failed_files:
                rprint(
                    f"[bold red]Incomplete[/] — {files} files processed, {len(failed_files)} failed, {chunks:,} chunks{tag}"
                )
                raise typer.Exit(1)
            rprint(f"[bold green]✓[/] Processed [bold]{files}[/] session files, [bold]{chunks:,}[/] chunks{tag}")
    except typer.Exit:
        raise
    except FileNotFoundError as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        raise typer.Exit(1)


@app.command("analyze-semantic")
def analyze_semantic(
    whatsapp_limit: int = typer.Option(5000, "--whatsapp-limit", "-w", help="Number of WhatsApp messages to analyze"),
    claude_export: Path = typer.Option(
        None, "--claude-export", "-c", help="Path to Claude chat export JSON (optional)"
    ),
    output_dir: Path = typer.Option(
        Path.home() / ".local/share/brainlayer/style",
        "--output",
        "-o",
        help="Output directory for semantic style rules",
    ),
    min_cluster: int = typer.Option(10, "--min-cluster", "-m", help="Minimum messages per topic cluster"),
) -> None:
    """Analyze communication style by topic using semantic clustering.

    Clusters your messages by topic (technical, casual, professional, etc.)
    and analyzes writing style patterns within each context. Generates
    context-aware rules for better cover letters and outreach.

    Requires: sentence-transformers, scikit-learn
    """
    try:
        from ..pipeline.analyze_communication import CommunicationAnalyzer
        from ..pipeline.extract_whatsapp import extract_whatsapp_messages

        rprint("[bold blue]זיכרון[/] - Semantic Style Analysis\n")

        analyzer = CommunicationAnalyzer()

        # Extract WhatsApp messages
        with console.status("[bold green]Extracting WhatsApp messages..."):
            try:
                messages = list(
                    extract_whatsapp_messages(
                        limit=whatsapp_limit,
                        only_from_me=True,  # Only user's messages
                        exclude_groups=True,
                    )
                )
                analyzer.add_whatsapp_messages(messages)
                rprint(f"[green]✓[/] Extracted {len(messages)} WhatsApp messages")
            except FileNotFoundError as e:
                rprint("[yellow]Warning:[/] WhatsApp database not found")
                rprint(f"[dim]  {e}[/]")
            except Exception as e:
                rprint(f"[yellow]Warning:[/] Failed to extract WhatsApp: {e}")

        # Extract Claude chats if provided
        if claude_export and claude_export.exists():
            with console.status("[bold green]Extracting Claude conversations..."):
                try:
                    import json

                    with open(claude_export) as f:
                        data = json.load(f)
                    conversations = data if isinstance(data, list) else data.get("conversations", [])
                    analyzer.add_claude_conversations(conversations)
                    rprint(f"[green]✓[/] Extracted {len(conversations)} Claude conversations")
                except Exception as e:
                    rprint(f"[yellow]Warning:[/] Failed to extract Claude chats: {e}")
        else:
            rprint("[dim]No Claude export provided (use --claude-export)[/]")

        # Check if we have enough data
        if len(analyzer.user_messages) < min_cluster * 2:
            rprint(f"[bold red]Error:[/] Need at least {min_cluster * 2} messages, have {len(analyzer.user_messages)}")
            raise typer.Exit(1)

        rprint(f"\n[bold]Analyzing {len(analyzer.user_messages)} messages...[/]\n")

        # Run semantic analysis
        rules_path = analyzer.generate_semantic_rules(
            output_dir=output_dir,
            min_cluster_size=min_cluster,
        )

        if rules_path is None:
            rprint("[bold red]Error:[/] Semantic analysis failed")
            rprint("[dim]Install dependencies: pip install sentence-transformers scikit-learn[/]")
            raise typer.Exit(1)

        rprint("\n[bold green]✓[/] Semantic style rules generated!")
        rprint(f"  Markdown: [cyan]{rules_path}[/]")
        rprint("  JSON: [cyan]semantic-style-data.json[/]")

        # Show preview
        rprint("\n[bold]Preview:[/]\n")
        preview = rules_path.read_text()
        for line in preview.split("\n")[:30]:
            rprint(f"[dim]{line}[/]")
        if len(preview.split("\n")) > 30:
            rprint(f"[dim]... ({len(preview.split(chr(10))) - 30} more lines)[/]")

    except typer.Exit:
        raise
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        import traceback

        traceback.print_exc()
        raise typer.Exit(1)


@app.command("brain-export")
def brain_export(
    output: str = typer.Option(None, "--output", "-o", help="Output directory (default: ~/.brainlayer-brain)"),
    project: str = typer.Option(None, "--project", "-p", help="Only include sessions from this project"),
) -> None:
    """Generate brain graph (graph.json) for 3D visualization.

    Aggregates sessions → computes similarity → runs Leiden communities → UMAP 3D layout.
    Requires: pip install -e '.[brain]' (igraph, leidenalg, umap-learn)
    """
    try:
        import logging

        from ..pipeline.brain_graph import generate_brain_graph

        logging.basicConfig(level=logging.INFO, format="%(message)s")

        path = generate_brain_graph(output_dir=output, project=project)
        rprint(f"[bold green]Brain graph exported to {path}[/]")

        import json

        meta_path = path.parent / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            rprint(f"  Nodes: {meta['node_count']}, Edges: {meta['edge_count']}")
            rprint(f"  Communities: {meta['community_counts']}")
    except ImportError as e:
        rprint(f"[bold red]Missing dependency:[/] {e}")
        rprint("[dim]Install brain extras: pip install -e '.[brain]'[/]")
        raise typer.Exit(1)
    except Exception as e:
        rprint(f"[bold red]Error:[/] {e}")
        import traceback

        traceback.print_exc()
        raise typer.Exit(1)


@app.command("hooks")
def hooks(
    action: str = typer.Argument(..., help="Action: install"),
) -> None:
    """Manage BrainLayer git hooks."""
    if action != "install":
        rprint(f"[red]Unknown action: {action}. Use 'install'.[/]")
        raise typer.Exit(1)

    import subprocess

    # Find repo root
    try:
        repo_root = Path(
            subprocess.check_output(["git", "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL).decode().strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        rprint("[red]Not in a git repository.[/]")
        raise typer.Exit(1)

    hooks_dir = repo_root / ".git" / "hooks"
    if not hooks_dir.exists():
        rprint(f"[red]Git hooks directory not found: {hooks_dir}[/]")
        raise typer.Exit(1)

    # Find our post-commit hook
    hook_source = Path(__file__).parent.parent.parent.parent / "hooks" / "post-commit.py"
    if not hook_source.exists():
        # Try relative to package
        import brainlayer

        pkg_root = Path(brainlayer.__file__).parent.parent.parent
        hook_source = pkg_root / "hooks" / "post-commit.py"

    if not hook_source.exists():
        rprint("[red]Cannot find hooks/post-commit.py in BrainLayer repo.[/]")
        raise typer.Exit(1)

    target = hooks_dir / "post-commit"
    if target.is_symlink() and target.exists() and target.resolve() == hook_source.resolve():
        if not os.access(hook_source, os.X_OK):
            hook_source.chmod(0o755)  # Git skips a hook without the execute bit.
        rprint("[green]BrainLayer post-commit hook already installed.[/]")
        return

    backed_up = False
    if target.exists() or target.is_symlink():
        backup = hooks_dir / "post-commit.bak"
        try:
            # Reserve the backup without replacing even a dangling symlink.
            os.link(target, backup, follow_symlinks=False)
        except FileExistsError:
            found = f"a link to {target.readlink()}" if target.is_symlink() else "a hook of its own"
            rprint("[red]Both post-commit and post-commit.bak exist. Nothing was changed.[/]")
            rprint(f"post-commit is {found}. post-commit.bak is most likely the hook an earlier install saved.")
            rprint("Keep the one you wrote: move post-commit.bak to another name, then install again.")
            raise typer.Exit(1) from None
        except OSError as exc:
            rprint(f"[red]Could not back up post-commit. Original hook left in place: {exc.strerror}[/]")
            raise typer.Exit(1) from exc
        target.unlink()
        backed_up = True
        rprint("[yellow]Backed up existing hook to post-commit.bak[/]")

    try:
        target.symlink_to(hook_source.resolve())
    except OSError as exc:
        rprint(f"[red]Could not install the post-commit hook: {exc.strerror}[/]")
        if backed_up:
            rprint("Your hook is saved as post-commit.bak. Rename it to post-commit to use it again.")
        raise typer.Exit(1) from exc
    hook_source.chmod(0o755)
    rprint(f"[green]Installed post-commit hook: {target} → {hook_source.resolve()}[/]")


@app.command("flush")
def flush(
    pending_only: Annotated[
        bool,
        typer.Option(
            "--pending-only",
            help="Move independent waiting notes to the unified queue without draining it.",
        ),
    ] = False,
) -> None:
    """Flush pending store queues and the unified arbitration queue."""
    from contextlib import ExitStack

    import apsw

    from ..drain import drain_once
    from ..mcp.store_handler import _consume_pending_stores, _pending_store_fields, _replay_pending_item
    from ..paths import get_db_path
    from ..pending_store import delivered, matches_reservation
    from ..queue_io import enqueue_store, get_queue_dir
    from ..runtime_store import open_writer_store

    db_path = get_db_path()
    queue_path = db_path.parent / "pending-stores.jsonl"
    try:
        with ExitStack() as stack:
            reader = writer = None

            def consume(item, key):
                nonlocal reader, writer
                if not pending_only:
                    # A replacement can refer to an earlier reservation in this very file.
                    if writer is None:
                        writer = open_writer_store(db_path)
                        stack.callback(writer.close)
                    return _replay_pending_item(writer, None, item, key)
                if db_path.exists():
                    if reader is None:
                        reader = apsw.Connection(str(db_path), flags=apsw.SQLITE_OPEN_READONLY)
                        stack.callback(reader.close)
                    if kept := delivered(reader.cursor(), key):
                        return matches_reservation(reader.cursor(), key, item.get("chunk_id"), kept)
                if not item["content"] or (not item.get("conversation_id") and not item.get("chunk_id")):
                    return False
                metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                enqueue_store(
                    **_pending_store_fields(item, key),
                    source_file=item.get("source_file") or metadata.get("source_file"),
                    source="pending",
                    brainbar_queue_id=key,
                )
                return True

            failures: list[Exception] = []
            processed, skipped, held = _consume_pending_stores(
                queue_path, consume, failures=failures, pending_only=pending_only
            )

        drained = 0
        if pending_only and skipped:
            rprint(
                "Run [bold]brainlayer flush[/] without --pending-only to keep related notes in order and old copies separate."
            )
        if not pending_only:
            queue_dir = get_queue_dir()

            def count_holds(count):
                nonlocal held
                held += count

            while True:
                count = drain_once(db_path=db_path, queue_dir=queue_dir, hold_reporter=count_holds)
                if count == 0:
                    break
                drained += count
        if failures:
            raise RuntimeError(f"{len(failures)} pending store(s) retained. First failure: {failures[0]}")
    except Exception as exc:
        rprint(f"[bold red]Error flushing queues:[/] {exc}")
        raise typer.Exit(1)

    rprint(
        f"[green]Processed {processed} pending store(s); drained {drained} unified queue item(s); "
        f"held {held} item(s), skipped {skipped} retained item(s).[/]"
    )


@app.command("code-intel")
def code_intel(
    base_dir: Path = typer.Option(Path.home() / "Gits", "--base-dir", "-d", help="Directory containing repos to scan"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show changes without applying"),
) -> None:
    """Scan repos for project metadata and populate KG entities."""
    from ..pipeline.code_intelligence import enrich_projects

    db_path = get_db_path()
    rprint(f"[bold blue]זיכרון[/] - Code intelligence scan: [italic]{base_dir}[/]")

    result = enrich_projects(db_path=str(db_path), base_dir=base_dir, dry_run=dry_run)

    prefix = "[dim][DRY RUN][/] " if dry_run else ""
    rprint(f"\n{prefix}[bold]Scan complete:[/]")
    rprint(f"  Projects scanned:       {result['projects_scanned']}")
    rprint(f"  Entities created:       [green]{result['entities_created']}[/]")
    rprint(f"  Entities updated:       [yellow]{result['entities_updated']}[/]")
    rprint(f"  Relations added:        [blue]{result['relations_added']}[/]")
    rprint(f"  Library entities added: [cyan]{result['dep_entities_created']}[/]")


if __name__ == "__main__":
    app()
