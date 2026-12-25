"""Explicit consolidated launcher and component CLI commands."""

import asyncio
import datetime as dt
import json
import os
import sys
from pathlib import Path

import typer


def register(app, jobs_app):
    @app.command("maintenance-calendar")
    def maintenance_calendar(
        lib_dir: Path = typer.Option(Path(__file__).parent / "launchd", "--lib-dir"),
        scheduled_date: str | None = typer.Option(None, "--date"),
        state_dir: Path | None = typer.Option(None, "--state-dir"),
        logs_dir: Path = typer.Option(Path.home() / "Library/Logs/brainlayer", "--logs-dir"),
        dispatch_schedules: bool = typer.Option(False, "--dispatch-schedules", hidden=True),
        recover_transcripts: bool = typer.Option(False, "--recover-transcripts"),
        recover_upload: bool = typer.Option(False, "--recover-upload"),
        recover_snapshot: bool = typer.Option(False, "--recover-snapshot", hidden=True),
        recover_failed: bool = typer.Option(False, "--recover-failed"),
        status: bool = typer.Option(
            False, "--status", help="Check failed-step recovery admission without running steps"
        ),
    ):
        """Run BrainLayer Maintenance for one scheduled date."""
        from .brainbar_update_custody import UpdateInProgress, update_custody, update_root

        try:
            # A check is enough. The updater takes custody and then looks for a live maintenance-calendar
            # process: this run either sees that custody and leaves, or the updater sees this run and waits.
            # Holding the lock through a long backup would block cancelling a waiting update.
            with update_custody(update_root()):
                pass
        except UpdateInProgress:
            reason = "BrainBar is updating. Try again when the update finishes."
            if recover_failed:
                typer.echo(json.dumps({"status": "refused", "reason": reason, "steps": []}, sort_keys=True))
                raise typer.Exit(0) from None
            typer.echo(f"Maintenance did not start: {reason}", err=True)
            # The installed launcher asks again every minute and its due work stays due.
            raise typer.Exit(0 if dispatch_schedules else 75) from None
        from .maintenance_calendar import calendar_steps, run_calendar
        from .paths import supervisor_socket_path

        try:
            date = dt.date.fromisoformat(scheduled_date) if scheduled_date else dt.date.today()
        except ValueError as exc:
            raise typer.BadParameter("date must be ISO YYYY-MM-DD") from exc
        if sum((recover_failed, recover_transcripts, recover_upload, recover_snapshot)) > 1:
            raise typer.BadParameter("Choose only one recovery mode")
        if status and not recover_failed:
            raise typer.BadParameter("--status requires --recover-failed")
        if (recover_failed or recover_snapshot) and scheduled_date:
            raise typer.BadParameter("Recovery selects its own scheduled date; omit --date")
        result = {}
        directory = state_dir or supervisor_socket_path().parent / "calendar"
        if directory.resolve() == supervisor_socket_path().parent.resolve():
            raise typer.BadParameter("calendar custody directory must differ from resident supervisor")
        from .job_schedules import directory_for, installation_uses_dispatch

        home = Path.home()
        per_job = dispatch_schedules or (
            directory.resolve() == directory_for(home).resolve() and installation_uses_dispatch(home)
        )
        if per_job and scheduled_date:
            raise typer.BadParameter("The installed dispatcher selects the due occurrence; omit --date.")
        scheduled = not scheduled_date and not (recover_failed or recover_transcripts or recover_upload)
        snapshot_options = {}
        if scheduled and (per_job or recover_snapshot or os.environ.get("BRAINLAYER_LAUNCHD_SERVICE") == "maintenance"):
            from .backup_heavy_gate import _host

            if _host() == "m4":
                snapshot_options = {"snapshot_recovery" if recover_snapshot else "snapshot_schedule": True}
            elif recover_snapshot:
                raise typer.Exit(0)
        try:
            plan = calendar_steps(sys.executable, str(Path(sys.executable).with_name("brainlayer")), lib_dir, date)
            code = asyncio.run(
                run_calendar(
                    plan,
                    directory,
                    logs_dir,
                    install_signals=True,
                    transcript_recovery=recover_transcripts,
                    **snapshot_options,
                    **({"per_job": True} if per_job else {}),
                    **(dict(upload_recovery=True) if recover_upload else {}),
                    **(
                        dict(failed_recovery=True, recovery_status=status, recovery_result=result)
                        if recover_failed
                        else {}
                    ),
                )
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            if not recover_failed:
                raise
            from .maintenance_calendar import recovery_refusal_reason

            results = result.get("results") or {}
            if result.get("status") == "accepted" and results and all(v == "ok" for v in results.values()):
                # The retried steps finished and were journaled; only cleanup after them failed.
                result.update(
                    reason="Retried successfully; maintenance cleanup afterwards had a problem (see the log)."
                )
                code = 0
            elif results:
                # The steps ran and did not all succeed: keep their outcome and reason, not an
                # availability error. A cleanup failure afterwards does not change what ran.
                if result.get("status") != "failed":
                    result.update(reason="Retry did not finish successfully; see the step results and logs")
                result.update(status="failed")
                code = 1
            else:
                status = "failed" if result.get("status") in {"accepted", "failed"} else "refused"
                result.update(status=status, reason=recovery_refusal_reason(exc), steps=[])
                code = 1
        if recover_failed:
            typer.echo(json.dumps(result, sort_keys=True))
        raise typer.Exit(code)

    @app.command("daemon")
    def daemon(manifest: Path = typer.Option(..., "--manifest"), socket: Path | None = typer.Option(None, "--socket")):
        """Run BrainLayer Daemon from a private command manifest."""
        from .supervisor_jobs import run_daemon

        run_daemon(manifest, socket)

    @jobs_app.command("component")
    def component(
        name: str,
        action: str,
        manifest: Path | None = typer.Option(None, "--manifest"),
        socket: Path | None = typer.Option(None, "--socket"),
    ):
        """Status/restart or configured env/log paths for one component."""
        from .component_jobs import component_action

        try:
            result = component_action(name, action, manifest=manifest, path=socket)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            typer.echo(json.dumps({"error": str(exc)}))
            raise typer.Exit(1) from exc
        typer.echo(json.dumps(result, sort_keys=True))
