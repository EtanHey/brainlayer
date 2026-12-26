"""Pytest plugin: keep the process environment out of what a failing test writes into the log.

CI logs are public. Pytest shows the values inside a failed assert, so an assert that touches
``os.environ`` or a dict copy of it used to print every variable. ``tests/conftest.py`` registers this
plugin for the whole suite.

Two rules, for the whole report of every phase, whether it passed or not (assert explanation, traceback,
summary line, skip and xfail reason, locals, captured output):

1. By value: what the process started with is replaced where it appears on its own, in a repr, in JSON,
   shortened by pytest, or going on after a line break or in the next captured section.
   Left alone are values under 8 characters, only letters, only digits, a path that exists, and the names
   in ``PUBLIC``: hiding those everywhere would make unrelated failures unreadable. So a password of
   letters only, or a PIN, is not hidden when it stands alone.
2. By shape: a variable's name with its value in quotes behind it (a dict, JSON, pairs) is hidden, also for
   the values that rule 1 leaves alone. ``NAME=value`` lines are hidden from three variables on.

This guards the usual accidents. It is no general secret scanner. Not covered: a list of variable names
alone, a value a test itself sets and shows on its own, a value the program printed in pieces with other text
between them, an encoded value (base64, percent signs), warnings, output that is not captured (``-s``), and
what is written past the reports (the pytest header, a crash handler).
"""

import collections
import functools
import itertools
import json
import os
import re

import pytest

HIDDEN = "<environment hidden>"
DUMP = 3  # NAME=value text is only a dump of the environment when several variables show up
SHORT = 8  # characters
# The same on every runner, and part of links and names that tests compare.
PUBLIC = {f"GITHUB_{name}" for name in ("SERVER_URL", "API_URL", "GRAPHQL_URL", "REPOSITORY", "REF", "JOB")}
_known: dict[str, set[str]] = {}
_secret: dict[str, re.Pattern] = {}  # value: how it can begin in a text
_BORDER = "\ue000"  # between two captured sections while they are read as one text
_DOTS = re.compile(r"(?<!\.)\.\.\.(?!\.)")
# A long value goes on in a new string after a space, in a diff also behind the margin of the next line.
_WRAP = re.compile(r"\\*['\"](?:[\sE+?\-\"']|\\+n)*['\"]")


@functools.lru_cache(maxsize=None)
def _forms(character):
    """The character as it is, and what a repr or JSON puts behind the backslash instead."""
    return {character, *(text[1:-1].lstrip("\\") for text in (json.dumps(character), ascii(character)))}


def _beginning(value):
    return re.compile(
        rf"[\n{_BORDER}]*".join(rf"\\*(?:{'|'.join(map(re.escape, sorted(_forms(c))))})" for c in value[:4])
    )


def _remember_secrets():
    for name, value in os.environ.items():
        if name in PUBLIC or os.path.exists(value):
            continue
        for line in map(str.strip, value.splitlines()):  # a traceback puts its own margin between the lines
            if len(line) >= SHORT and not re.fullmatch("[A-Za-z]+|[0-9]+", line):
                _secret[line] = _beginning(line)


def _end_of(value, text, at):
    """Where the value ends that begins here, in any format, or where ``...`` cuts it short. Else None."""
    for index, character in enumerate(value):
        if index and value[index - 1] == " " and (wrap := _WRAP.match(text, at)):
            at = wrap.end()
        while index and text[at : at + 1] in ("\n", _BORDER):
            at += 1
        if character != "\\" and text.startswith(character, at):
            at += 1
            continue
        start = at
        while text.startswith("\\", at):
            at += 1
        if character == "\\" and (at > start or value[index - 1] == "\\"):
            continue
        form = next((form for form in _forms(character) if form and text.startswith(form, at)), None)
        if form is None:
            return start if index >= 4 and _DOTS.match(text, start + (text[start : start + 1] in ("'", '"'))) else None
        at += len(form)
    return at


def _hide_values(text):
    for value in sorted(_secret, key=len, reverse=True):  # one value can hold another
        kept, done = [], 0
        for match in _secret[value].finditer(text):
            if match.start() >= done and (end := _end_of(value, text, match.start())):
                kept += [text[done : match.start()], HIDDEN, _BORDER * text.count(_BORDER, match.start(), end)]
                done = end
        text = "".join([*kept, text[done:]])
    return _without_ends(text) if "..." in text else text


def _without_ends(text):
    """pytest keeps both ends of a long value, as in ``'plan...z9qx'``: what follows the dots goes too."""
    ends = collections.defaultdict(set)
    for value in _secret:
        for form in (value, repr(value)[1:-1], json.dumps(value)[1:-1]):
            ends[form[-4:]].add(form)
    end = re.compile(f"(?=({'|'.join(map(re.escape, ends))}))")
    kept, done = [], 0
    for dots in _DOTS.finditer(text):
        after = text[dots.end() : dots.end() + 500].split("...")[0]
        lengths = [
            match.end(1)
            for match in end.finditer(after)
            if any(form.endswith(after[: match.end(1)]) for form in ends[match[1]])
        ]
        length = max(lengths, default=0)
        if length and dots.end() >= done:
            kept += [text[done : dots.end()], HIDDEN]
            done = dots.end() + length
    return "".join([*kept, text[done:]])


def _short_repr(self):
    return f"environ(<{len(self)} variables hidden>)"


def _remember():
    for name, value in os.environ.items():
        _known.setdefault(name, set()).add(value)


def _plain(text):
    return text.replace("\\", "")  # a diff inside a repr escapes its quotes once more


def _starts_like(text, name):
    """Does the text go on with this variable's value, also when it was cut short or escaped?"""
    if text.lstrip("\\'\"").startswith(HIDDEN):
        return True
    shown = _plain(text[:24]).lstrip("'\"").split("...")[0][:4]
    return any(_plain(value).startswith(shown) if value else shown[:1] in ",)}]" for value in _known[name])


class _Shapes:
    def __init__(self, text):
        present = [name for name in _known if name and name in text]
        names = "|".join(sorted(map(re.escape, present), key=len, reverse=True)) or "(?!)"
        quote = r"\\*['\"]"
        self.pair = re.compile(rf"{quote}({names}){quote}(?:(?::|,) ['\"]?$|\s*[:,]\s*\(?(?={quote}))")
        self.line = re.compile(rf"(?<![\w'\"])({names})(?:=|:\s+)")
        self.alone = re.compile(rf"(?:E )?[\s+?-]*{quote}({names}){quote},")
        shown = {
            match[1]
            for match in self.line.finditer(text)
            if _starts_like(text[match.end() : match.end() + 60], match[1])
        }
        self.dump = len(shown) >= DUMP
        # A long diff of (name, value) pairs gives the name and the value a line each.
        self.split = any(
            (match := self.alone.fullmatch(line)) and _starts_like(following.lstrip("E +-?"), match[1])
            for line, following in itertools.pairwise(text.split("\n"))
        )
        self.values = [_plain(value) for values in _known.values() for value in values if value]

    def _hide(self, line):
        """What to keep of a line that shows the environment, else None."""
        for match in self.pair.finditer(line):
            if match.end() == len(line) or _starts_like(line[match.end() : match.end() + 60], match[1]):
                opening = max(line.rfind("{", 0, match.start()), line.rfind("[", 0, match.start()))
                return line[: opening if opening >= 0 else match.start()]
        if self.dump:
            for match in self.line.finditer(line):
                if _starts_like(line[match.end() : match.end() + 60], match[1]):
                    return line[: match.start()]
        start = re.match(r"(?:E )?[\s+?-]*", line).end()
        if self.split and self.alone.fullmatch(line):
            return line[:start]
        if self.inside and line[start : start + 1] in ("'", '"'):
            rest = _plain(line[start:].replace("\\n", "")).strip("'\",)}] ")
            if any(rest in value for value in self.values):
                return line[:start]
        return None

    def __call__(self, text):
        self.inside = False  # the line before was hidden, so a long value may go on here
        lines = []
        for line in text.split("\n"):
            kept = self._hide(line)
            self.inside = kept is not None
            line = line if kept is None else kept + HIDDEN
            if not (self.inside and lines and lines[-1].split() == line.split()):
                lines.append(line)
        return "\n".join(lines)


def _clean(value, hide):
    if isinstance(value, str):
        return hide(value)
    if type(value) is list and value and all(isinstance(item, str) for item in value):
        return hide("\n".join(value)).split("\n")  # the lines of one text: a value can go over several
    if type(value) in (list, tuple):
        return type(value)(_clean(item, hide) for item in value)
    if type(value).__module__.startswith("_pytest._code"):
        for name, item in list(vars(value).items()):
            object.__setattr__(value, name, _clean(item, hide))
    return value


def _clean_report(report):
    """Also for a phase that passed: pytest shows its output when another phase of the test failed."""
    _remember()
    reason = getattr(report, "wasxfail", "")
    text = "\n".join([report.longreprtext, reason, *(content for _, content in report.sections)])
    if not text.strip():
        return
    shapes = _Shapes(_hide_values(text))

    def hide(part):
        return shapes(_hide_values(part))

    report.longrepr = _clean(report.longrepr, hide)
    contents = _hide_values(_BORDER.join(content.replace(_BORDER, "") for _, content in report.sections))
    report.sections = [(name, shapes(content)) for (name, _), content in zip(report.sections, contents.split(_BORDER))]
    if reason:
        report.wasxfail = hide(reason)


@pytest.hookimpl(tryfirst=True)  # before the terminal, the XML report and an xdist worker see it
def pytest_runtest_logreport(report):
    _clean_report(report)


@pytest.hookimpl(tryfirst=True)
def pytest_collectreport(report):
    _clean_report(report)


def pytest_configure():
    _remember()
    _remember_secrets()
    type(os.environ).__repr__ = _short_repr
