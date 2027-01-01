"""``brainlayer questions-record status``: whether questions are recorded, and how many. Never one of them."""

from __future__ import annotations

import json

import typer

question_record_app = typer.Typer(help="The record of agents' search questions (off by default)", no_args_is_help=True)


@question_record_app.callback()
def _group() -> None:
    """Keeps ``status`` a subcommand while it is the only one."""


@question_record_app.command("status")
def status_command(json_output: bool = typer.Option(False, "--json", help="Print one JSON object.")) -> None:
    """On or off, the last day and the counts. Never a question's text."""
    from .paths import resolve_db_path
    from .question_record import status

    found = status(resolve_db_path())
    if json_output:
        typer.echo(json.dumps(found, sort_keys=True))
        return
    typer.echo(f"Recording questions: {found['state']}")
    typer.echo(f"Last day: {found['last_day'] or 'not set'}")
    typer.echo(f"File: {found['file']} ({found['bytes']:,} bytes)")
    if found["problem"]:
        typer.echo(f"Problem: {found['problem']}")
    group = found["without_row"]
    endings = ", ".join(f"{n} {state}" for state, n in group["endings"].items())
    typer.echo(f"Written {found['written']}, without a row {group['total']}")
    typer.echo(f"Endings: {endings}. {group['empty']} found nothing.")
    typer.echo(found["notice"])


def register(app: typer.Typer) -> None:
    app.add_typer(question_record_app, name="questions-record")
