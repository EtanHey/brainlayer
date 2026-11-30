"""`brainlayer drive-archive pack|upload|verify|finalize`: a resumable, verified big-file path to Brain Drive."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

drive_archive_app = typer.Typer(
    help="Archive a folder to Brain Drive: pack, upload (resumable), verify (live), finalize (remove local copy)",
    no_args_is_help=True,
)

_JSON = typer.Option(False, "--json", help="Print one JSON result object.")


def _emit(result: dict[str, Any], json_output: bool, human: str) -> None:
    typer.echo(json.dumps(result, sort_keys=True) if json_output else human)


def _run(step: str, json_output: bool, action: Callable[[], dict[str, Any]], human: Callable[[dict], str]) -> None:
    """stdout carries exactly one result line; every progress, retry and diagnostic print goes to stderr."""
    from .drive_archive import DriveArchiveRefused, _safe_error

    try:
        with contextlib.redirect_stdout(sys.stderr):  # includes the reused backup uploader's prints
            result = action()
    except DriveArchiveRefused as exc:
        _emit({"step": step, "status": "refused", "error": str(exc)}, json_output, f"{step}: REFUSED: {exc}")
        raise typer.Exit(2) from None
    except Exception as exc:  # an operational error: one safe object, never a traceback carrying credentials
        error = _safe_error(exc)
        _emit({"step": step, "status": "failed", "error": error}, json_output, f"{step}: FAILED: {error}")
        raise typer.Exit(1) from None
    if result.get("status") == "partial":
        still = ", ".join(result.get("still_here") or [])
        _emit(
            result, json_output, f"{step}: PARTIAL: kept {result['local_path']} entries: {still}; stub {result['stub']}"
        )
        raise typer.Exit(1)
    _emit(result, json_output, human(result))


@drive_archive_app.command("pack")
def pack_command(
    directory: Path = typer.Argument(..., help="Folder to pack."),
    out: Path | None = typer.Option(None, "--out", help="Archive path (default <dir>.tar.zst beside the folder)."),
    allow_recent: bool = typer.Option(False, "--allow-recent", help="Pack even if something changed in 14 days."),
    json_output: bool = _JSON,
) -> None:
    """Pack a folder into a deterministic tar.zst, with a listing and a sha256; secret-like names are excluded."""
    from . import drive_archive

    def human(r: dict) -> str:
        excluded = f"; excluded {len(r['excluded'])}: {', '.join(r['excluded'])}" if r["excluded"] else ""
        return f"pack: {r['archive']} {r['bytes']} bytes sha256 {r['sha256']}{excluded}"

    _run("pack", json_output, lambda: drive_archive.pack(directory, out=out, allow_recent=allow_recent), human)


@drive_archive_app.command("upload")
def upload_command(
    file: Path = typer.Argument(..., help="Archive to upload."),
    folder: str = typer.Option(..., "--folder", help='Drive folder path, e.g. "Brain Drive/06_ARCHIVE/m4-purge".'),
    json_output: bool = _JSON,
) -> None:
    """Upload one archive (resumable; a re-run resumes the same file)."""
    from . import drive_archive

    def human(r: dict) -> str:
        return f"upload: {Path(r['archive']).name} -> {r['drive_folder']} id {r['drive_id']} ({r['bytes']} bytes)"

    _run("upload", json_output, lambda: drive_archive.upload(file, folder=folder), human)


@drive_archive_app.command("verify")
def verify_command(
    file: Path = typer.Argument(..., help="Uploaded archive to verify live on Drive."),
    json_output: bool = _JSON,
) -> None:
    """Verify name, size, md5, not-trashed and parent folder on Drive, live."""
    from . import drive_archive

    def human(r: dict) -> str:
        return f"verify: OK {Path(r['archive']).name} id {r['drive_id']} md5 {r['md5']} at {r['verified_at']}"

    _run("verify", json_output, lambda: drive_archive.verify(file), human)


@drive_archive_app.command("finalize")
def finalize_command(
    directory: Path = typer.Argument(..., help="The packed folder to remove after a live verify."),
    archive: Path = typer.Option(..., "--archive", help="The uploaded archive of that folder."),
    json_output: bool = _JSON,
) -> None:
    """Re-verify live, write ARCHIVED.md, then remove the folder and the local archive."""
    from . import drive_archive

    def human(r: dict) -> str:
        kept = f"; kept in place: {', '.join(r['kept_in_place'])}" if r["kept_in_place"] else ""
        return f"finalize: removed {r['local_path']} (Drive id {r['drive_id']}); stub {r['stub']}{kept}"

    _run("finalize", json_output, lambda: drive_archive.finalize(directory, archive=archive), human)


def register(app: typer.Typer) -> None:
    app.add_typer(drive_archive_app, name="drive-archive")
