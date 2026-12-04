"""CLI for reading and changing the daily maintenance schedule."""

import json
from pathlib import Path

import typer


def _schedule_runtime():
    import os

    from .backup_schedule import ScheduleError
    from .launchd_install import command
    from .migration_runtime import LaunchdRuntime

    try:
        return LaunchdRuntime(f"gui/{os.getuid()}", command)
    except ValueError as failure:
        raise ScheduleError("Schedule requires a logged-in macOS GUI user.") from failure


def register_schedule(schedule_app):
    @schedule_app.command("list")
    def schedule_list(json_output: bool = typer.Option(False, "--json")):
        """Read the loaded daily maintenance schedule."""
        from .backup_schedule import ScheduleError, _job, list_schedule

        code = 0
        try:
            result = list_schedule(Path.home(), _schedule_runtime())
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            reason = (
                str(exc)
                if isinstance(exc, ScheduleError)
                else "The current maintenance schedule could not be verified."
            )
            result = {"schema": 1, "jobs": [_job(reason=reason)]}
            code = 1
        job = result["jobs"][0]
        message = job["reason"] or (
            f"Maintenance runs daily at {job['time']}." if job["enabled"] else "Maintenance is off."
        )
        typer.echo(json.dumps(result) if json_output else message)
        if code:
            raise typer.Exit(code)

    @schedule_app.command("set")
    def schedule_set(
        job_id: str,
        time: str | None = typer.Option(None, "--time"),
        off: bool = typer.Option(False, "--off"),
        on: bool = typer.Option(False, "--on"),
        default: bool = typer.Option(False, "--default"),
        json_output: bool = typer.Option(False, "--json"),
    ):
        """Change or disable the daily maintenance schedule."""
        from .backup_schedule import ScheduleError, _job, set_schedule

        try:
            result = set_schedule(Path.home(), _schedule_runtime(), job_id, time=time, off=off, on=on, default=default)
        except (OSError, RuntimeError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ScheduleError) else "The maintenance schedule could not be locked."
            result = {"status": "error", "reason": reason, "job": _job(reason=reason)}
        typer.echo(json.dumps(result) if json_output else result.get("reason", "Maintenance schedule saved."))
        if result["status"] != "ok":
            raise typer.Exit(1)
