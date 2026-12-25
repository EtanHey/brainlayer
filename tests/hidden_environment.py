"""Pytest plugin: a failing test never writes the process environment into the log.

CI logs are public. Pytest shows the values inside a failed assert, so an assert that touches
``os.environ`` or a dict copy of it used to print every variable. ``tests/conftest.py`` registers this
plugin for the whole suite.

Covered, for every failed test, subtest and collection: the assert explanation, the traceback, the
one-line summary, the arguments and locals, and the captured output.
Not covered: a list of variable names alone, one variable's value on its own (``assert 'a' == 'b'`` must
stay readable), warnings, and output that is not captured (``-s``).
"""

import itertools
import os
import re

import pytest

HIDDEN = "<environment hidden>"
DUMP = 3  # NAME=value text is only a dump of the environment when several variables show up
_known: dict[str, set[str]] = {}


def _short_repr(self):
    return f"environ(<{len(self)} variables hidden>)"


def _remember():
    for name, value in os.environ.items():
        _known.setdefault(name, set()).add(value)


def _plain(text):
    return text.replace("\\", "")  # a diff inside a repr escapes its quotes once more


def _starts_like(text, name):
    """Does the text go on with this variable's value, also when it was cut short or escaped?"""
    shown = _plain(text[:12]).lstrip("'\"").split("...")[0][:4]
    return any(_plain(value).startswith(shown) if value else shown[:1] in ",)}]" for value in _known[name])


class _Hider:
    def __init__(self, text):
        names = "|".join(sorted(map(re.escape, _known), key=len, reverse=True)) or "(?!)"
        quote = r"\\*['\"]"
        self.pair = re.compile(rf"{quote}({names}){quote}(?::|,) (?:\(?(?={quote})|['\"]?$)")
        self.line = re.compile(rf"(?<![\w'\"])({names})=")
        self.alone = re.compile(rf"(?:E )?[\s+?-]*{quote}({names}){quote},")
        shown = {match[1] for match in self.line.finditer(text) if _starts_like(text[match.end() :], match[1])}
        self.dump = len(shown) >= DUMP
        # A long diff of (name, value) pairs gives the name and the value a line each.
        self.split = any(
            (match := self.alone.fullmatch(line)) and _starts_like(following.lstrip("E +-?"), match[1])
            for line, following in itertools.pairwise(text.split("\n"))
        )
        self.values = [_plain(value) for values in _known.values() for value in values if value]
        self.inside = False  # the line before was hidden, so a long value may go on here

    def _hide(self, line):
        """What to keep of a line that shows the environment, else None."""
        for match in self.pair.finditer(line):
            if match.end() == len(line) or _starts_like(line[match.end() :], match[1]):
                opening = max(line.rfind("{", 0, match.start()), line.rfind("[", 0, match.start()))
                return line[: opening if opening >= 0 else match.start()]
        if self.dump:
            for match in self.line.finditer(line):
                if _starts_like(line[match.end() :], match[1]):
                    return line[: match.start()]
        start = re.match(r"(?:E )?[\s+?-]*", line).end()
        if self.split and self.alone.fullmatch(line):
            return line[:start]
        if self.inside and line[start : start + 1] in ("'", '"'):
            rest = _plain(line[start:].replace("\\n", "")).strip("'\",)}] ")
            if any(rest in value for value in self.values):
                return line[:start]
        return None

    def _without_tail(self, match):
        """``'/us...7f3a'``: pytest keeps both ends of a long value; the end of a real one goes."""
        return f"...{match[2]}" if any(value.endswith(_plain(match[1])) for value in self.values) else match[0]

    def __call__(self, text):
        lines = []
        for line in text.split("\n"):
            kept = self._hide(line)
            self.inside = kept is not None
            line = line if kept is None else kept + HIDDEN
            line = re.sub(r"\.\.\.([^'\"\s]+)(['\"])", self._without_tail, line)
            if not (self.inside and lines and lines[-1].split() == line.split()):
                lines.append(line)
        return "\n".join(lines)


def _clean(value, hide):
    if isinstance(value, str):
        return hide(value)
    if isinstance(value, (list, tuple)):
        cleaned = [_clean(item, hide) for item in value]
        if isinstance(value, list):
            # A diff of the whole environment becomes one line.
            cleaned = [
                item
                for index, item in enumerate(cleaned)
                if not (index and isinstance(item, str) and item.endswith(HIDDEN) and item == cleaned[index - 1])
            ]
        return type(value)(cleaned) if type(value) in (list, tuple) else value
    if type(value).__module__.startswith("_pytest._code"):
        for name, item in list(vars(value).items()):
            object.__setattr__(value, name, _clean(item, hide))
    return value


def _clean_report(report):
    _remember()
    if report.failed:
        text = "\n".join([report.longreprtext, *(content for _, content in report.sections)])
        report.longrepr = _clean(report.longrepr, _Hider(text))
        report.sections = [(name, _Hider(text)(content)) for name, content in report.sections]


@pytest.hookimpl(tryfirst=True)  # before the terminal, the XML report and an xdist worker see it
def pytest_runtest_logreport(report):
    _clean_report(report)


@pytest.hookimpl(tryfirst=True)
def pytest_collectreport(report):
    _clean_report(report)


def pytest_configure():
    _remember()
    type(os.environ).__repr__ = _short_repr
