"""Pytest plugin: run one part of the suite and write a receipt of the tests that really ran.

``python -m pytest -p scripts.ci.suite_part_plugin --suite-part 2/4 --suite-receipt FILE tests/ ...``
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.ci.suite_parts import ROLES, TIMES, assign, file_of, pair_groups


def parse_part(value):
    part, _, parts = value.partition("/")
    if not (part.isdigit() and parts.isdigit() and 1 <= int(part) <= int(parts)):
        raise argparse.ArgumentTypeError(f"expected PART/PARTS such as 2/4, got {value!r}")
    return int(part), int(parts)


def pytest_addoption(parser):
    group = parser.getgroup("suite parts")
    group.addoption("--suite-part", type=parse_part, metavar="PART/PARTS", required=True)
    group.addoption("--suite-receipt", type=Path, metavar="FILE", required=True)
    group.addoption("--pair-worker", choices=ROLES)
    group.addoption("--pair-run")
    group.addoption("--suite-start", type=float)


def pytest_configure(config):
    config.pluginmanager.register(SuitePart(config), "suite-part")


class SuitePart:
    def __init__(self, config):
        self.part, self.parts = config.getoption("--suite-part")
        self.receipt = config.getoption("--suite-receipt").absolute()
        self.receipt.unlink(missing_ok=True)  # A timeout may never reach sessionfinish.
        self.ran = []
        self.seconds = defaultdict(float)
        self.worker = config.getoption("--pair-worker")
        self.run = config.getoption("--pair-run")
        self.errors = 0
        self.launch = config.getoption("--suite-start")

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection(self):
        self.started = time.monotonic()
        if self.launch is not None:
            print(f"suite {self.worker or 'single'} startup {self.started - self.launch:.3f}s", flush=True)

    @pytest.hookimpl(trylast=True)  # after -m, so files with nothing selected do not count
    def pytest_collection_modifyitems(self, config, items):
        times = json.loads(TIMES.read_text())
        where = assign((file_of(item.nodeid) for item in items), self.parts, times)
        if self.worker:
            files = {name for name, part in where.items() if part == self.part}
            solo = {file_of(item.nodeid) for item in items if item.get_closest_marker("embedding_model")}
            # With no marked file, reserve the lightest file so serial still produces a real receipt.
            if files and not files & solo:
                solo.add(min(files, key=lambda name: (times.get(name, 1), name)))
            groups = pair_groups(files, times, solo)
            owner = {name: role for role, names in groups.items() for name in names}
            self.plan = {role: [] for role in ROLES}
        mine, others = [], []
        for item in items:
            name = file_of(item.nodeid)
            selected = where[name] == self.part
            if self.worker and selected:
                self.plan[owner[name]].append(item.nodeid)
                selected = owner[name] == self.worker
            (mine if selected else others).append(item)
        items[:] = mine
        config.hook.pytest_deselected(items=others)

    def pytest_collection_finish(self):
        print(f"suite {self.worker or 'single'} collection {time.monotonic() - self.started:.3f}s", flush=True)

    def pytest_collectreport(self, report):
        self.errors += int(report.failed)
        self._show_failure(report)

    @staticmethod
    def _show_failure(report):
        # A later thread timeout can kill pytest before its final summary.
        if report.failed:
            print(f"\n{report.nodeid}\n{report.longreprtext}", file=sys.stderr, flush=True)

    def pytest_runtest_logreport(self, report):
        self._show_failure(report)
        self.seconds[file_of(report.nodeid)] += report.duration

    def pytest_runtest_logstart(self, nodeid):
        if self.worker:
            # The deadline reader must never see a partial path or depend on pytest's output buffering.
            pending = self.receipt.with_suffix(".pending")
            pending.write_text(file_of(nodeid))
            pending.replace(self.receipt.with_suffix(".active"))

    def pytest_runtest_logfinish(self, nodeid):
        if self.worker:
            self.receipt.with_suffix(".active").unlink(missing_ok=True)
        self.ran.append(nodeid)

    def pytest_sessionfinish(self, exitstatus):
        if exitstatus != pytest.ExitCode.OK or self.errors:
            return
        receipt = {
            "python": "{}.{}".format(*sys.version_info),
            "part": self.part,
            "parts": self.parts,
            "exit": int(exitstatus),
            "ran": self.ran,
            "seconds": {name: round(value, 2) for name, value in sorted(self.seconds.items())},
        }
        if self.worker:
            receipt.update(worker=self.worker, run=self.run, plan=self.plan, collection_errors=self.errors)
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        self.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
