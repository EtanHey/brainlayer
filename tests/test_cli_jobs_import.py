"""Registration and execution boundaries for the calendar command."""

import asyncio  # noqa: F401  # loaded before patch.dict(sys.modules) restores the table, so it stays one copy
import builtins
import datetime as dt
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

import typer
from typer.testing import CliRunner

from brainlayer import cli_jobs


class CalendarRegistrationTests(TestCase):
    def test_registration_does_not_request_asyncio(self):
        # Observe only imports originating in this module, even if asyncio is already cached.
        spec = importlib.util.spec_from_file_location(cli_jobs.__name__, cli_jobs.__file__)
        module = importlib.util.module_from_spec(spec)
        original = builtins.__import__

        def check_import(name, *args, **kwargs):
            self.assertNotEqual(name.partition(".")[0], "asyncio")
            return original(name, *args, **kwargs)

        module.__builtins__ = dict(vars(builtins), __import__=check_import)
        spec.loader.exec_module(module)
        app = typer.Typer()
        module.register(app, typer.Typer())
        self.assertIn("maintenance-calendar", [cmd.name for cmd in app.registered_commands])

    def calendar(self, outcome):
        root = Path("invented-calendar")
        plan = object()
        steps = Mock(return_value=plan)
        run = AsyncMock()
        if isinstance(outcome, Exception):
            run.side_effect = outcome
        else:
            run.return_value = outcome
        modules = {
            "brainlayer.maintenance_calendar": SimpleNamespace(calendar_steps=steps, run_calendar=run),
            "brainlayer.job_schedules": SimpleNamespace(
                directory_for=lambda home: root / "unused", installation_uses_dispatch=Mock(side_effect=AssertionError)
            ),
            "brainlayer.paths": SimpleNamespace(supervisor_socket_path=lambda: root / "resident" / "off"),
        }
        app = typer.Typer()
        cli_jobs.register(app, typer.Typer())
        args = [
            "maintenance-calendar",
            "--date",
            "2030-02-03",
            "--lib-dir",
            str(root / "lib"),
            "--state-dir",
            str(root / "state"),
            "--logs-dir",
            str(root / "logs"),
        ]
        # Keep asyncio.Runner from installing a SIGINT handler.
        with patch.dict(sys.modules, modules), patch("signal.getsignal", return_value=None):
            result = CliRunner().invoke(app, args)
        steps.assert_called_once_with(
            sys.executable, str(Path(sys.executable).with_name("brainlayer")), root / "lib", dt.date(2030, 2, 3)
        )
        run.assert_awaited_once_with(
            plan, root / "state", root / "logs", install_signals=True, transcript_recovery=False
        )
        return result

    def test_calendar_success(self):
        self.assertEqual(self.calendar(0).exit_code, 0)

    def test_calendar_nonzero_status(self):
        self.assertEqual(self.calendar(7).exit_code, 7)

    def test_calendar_failure_propagates(self):
        error = RuntimeError("invented calendar failure")
        result = self.calendar(error)
        self.assertEqual(result.exit_code, 1)
        self.assertIs(result.exception, error)
