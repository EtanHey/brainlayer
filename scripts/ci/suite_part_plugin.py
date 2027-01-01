"""Pytest plugin: run one part of the suite and write a receipt of the tests that really ran.

``python -m pytest -p scripts.ci.suite_part_plugin --suite-part 2/4 --suite-receipt FILE tests/ ...``
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.ci.suite_parts import TIMES, assign, file_of


def parse_part(value):
    part, _, parts = value.partition("/")
    if not (part.isdigit() and parts.isdigit() and 1 <= int(part) <= int(parts)):
        raise argparse.ArgumentTypeError(f"expected PART/PARTS such as 2/4, got {value!r}")
    return int(part), int(parts)


def pytest_addoption(parser):
    group = parser.getgroup("suite parts")
    group.addoption("--suite-part", type=parse_part, metavar="PART/PARTS", required=True)
    group.addoption("--suite-receipt", type=Path, metavar="FILE", required=True)


def pytest_configure(config):
    config.pluginmanager.register(SuitePart(config), "suite-part")


class SuitePart:
    def __init__(self, config):
        self.part, self.parts = config.getoption("--suite-part")
        self.receipt = config.getoption("--suite-receipt").absolute()
        self.receipt.unlink(missing_ok=True)  # A timeout may never reach sessionfinish.
        self.ran = []
        self.seconds = defaultdict(float)

    @pytest.hookimpl(trylast=True)  # after -m, so files with nothing selected do not count
    def pytest_collection_modifyitems(self, config, items):
        where = assign((file_of(item.nodeid) for item in items), self.parts, json.loads(TIMES.read_text()))
        mine, others = [], []
        for item in items:
            (mine if where[file_of(item.nodeid)] == self.part else others).append(item)
        items[:] = mine
        config.hook.pytest_deselected(items=others)

    def pytest_collectreport(self, report):
        self._show_failure(report)

    @staticmethod
    def _show_failure(report):
        # A later thread timeout can kill pytest before its final summary.
        if report.failed:
            print(f"\n{report.nodeid}\n{report.longreprtext}", file=sys.stderr, flush=True)

    def pytest_runtest_logreport(self, report):
        self._show_failure(report)
        self.seconds[file_of(report.nodeid)] += report.duration

    def pytest_runtest_logfinish(self, nodeid):
        self.ran.append(nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        empty = exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and session.testscollected == 0
        if exitstatus != pytest.ExitCode.OK and not empty:
            return
        receipt = {
            "python": "{}.{}".format(*sys.version_info),
            "part": self.part,
            "parts": self.parts,
            "exit": int(exitstatus),
            "ran": self.ran,
            "seconds": {name: round(value, 2) for name, value in sorted(self.seconds.items())},
        }
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        self.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
