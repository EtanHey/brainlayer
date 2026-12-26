"""A failing test must not write the environment into the public CI log.

The nested tests run in a process whose whole environment is invented. Their output is never part of an
assert here: only counts and yes/no answers are, so a failure of this file shows nothing either.
"""

import string
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALUE = "planted-value-z9qx"
LONG = ":".join(f"/invented/long/part-{number}" for number in range(12))
INVENTED = {
    "PLANTED_VARIABLE": VALUE,
    "OTHER_INVENTED_NAME": "another-invented-value",
    "INVENTED_LONG_PATH": LONG,
    "INVENTED_JSON": '{"field": "json-invented-field", "it\'s": 1}',
    "INVENTED_EMPTY": "",
    "INVENTED_SENTENCE": "first-invented-piece " * 9 + "last-invented-piece",
    "INVENTED_SPLIT": "inventedA1-segmentB2",
    "INVENTED_WORD": "configuration",
    "INVENTED_NUMBER": "12345678",
    "INVENTED_MIXED": "configurati0n",
    "INVENTED_LINES": "upper-invented-line\nlower-invented-line",
    "INVENTED_ACCENT": "accent\u00e9-invented\tvalue",
}
# Names, values, and the ends that pytest keeps of a shortened value.
PIECES = [VALUE, VALUE[-4:], "another-invented-value", "/invented/long/part-", "/inv", "json-invented-field"]
PIECES += ["invented-piece", "invented-line", "-invented\\tvalue", "-invented\tvalue"]
PIECES += ["inventedA1", "segmentB2", "configurati0n"]
# Match the number where a string or a setting starts (its end can be escaped), never inside an address.
NUMBER = INVENTED["INVENTED_NUMBER"]
WORDS = [*INVENTED, *PIECES, f"'{NUMBER}", f'"{NUMBER}', f"={NUMBER}"]
# name: (body, text that must stay readable)
SHAPES = {
    "get": ("assert os.environ.get('MISSING_ONE') == 'wanted-get'", "None == 'wanted-get'"),
    "not_get": ("assert not os.environ.get('PYTHONPATH'), 'my own message'", "my own message"),
    "in": ("assert 'MISSING_TWO' in os.environ", "assert 'MISSING_TWO' in environ("),
    "item": ("assert os.environ['MISSING_THREE'] == 'x'", "KeyError: 'MISSING_THREE'"),
    "equal": ("assert os.environ == {'WANTED': 'four'}", "'WANTED': 'four'"),
    "copy_in": ("env = {**os.environ}\n    assert 'MISSING_FIVE' in env", "assert 'MISSING_FIVE' in "),
    "copy_get": ("env = os.environ.copy()\n    assert env.get('MISSING_SIX') == 'wanted-six'", "'wanted-six'"),
    "copy_equal": ("assert dict(os.environ) == {'WANTED': 'seven'}", "'WANTED': 'seven'"),
    "copy_nested": (
        "calls = [('run', {'env': dict(os.environ)})]\n    assert calls == ['wanted-eight']",
        "wanted-eight",
    ),
    "items": ("assert sorted(os.environ.items()) == ['wanted-nine']", "wanted-nine"),
    "raised": ("raise ValueError(f'problem ten with {dict(os.environ)}')", "ValueError: problem ten with "),
    "unittest": ("unittest.TestCase().assertEqual(dict(os.environ), {'WANTED': 'eleven'})", "{'WANTED': 'eleven'}"),
    "printed": ("print('before', os.environ, dict(os.environ))\n    assert 0, 'twelve'", "twelve"),
    "child": ("subprocess.run(['/usr/bin/env'])\n    assert 0, 'thirteen'", "thirteen"),
    "finalizer": ("assert 0, 'fourteen'", "fourteen"),  # the output comes from a finalizer that passes
    "json": ("print(json.dumps(dict(os.environ)))\n    assert 0, 'fifteen'", "fifteen"),
    "json_compact": ("print(COMPACT)\n    assert 0, 'sixteen'", "sixteen"),
    "json_lines": ("print(json.dumps(dict(os.environ), indent=1))\n    assert 0, 'seventeen'", "seventeen"),
    "json_spaced": (
        "print(json.dumps(dict(os.environ), separators=(' ,  ', '  :   ')))\n    assert 0, 'eighteen'",
        "eighteen",
    ),
    "json_escaped": ("print(json.dumps([json.dumps(COMPACT)]))\n    assert 0, 'nineteen'", "nineteen"),
    "json_raised": ("raise ValueError('problem twenty with ' + COMPACT)", "ValueError: problem twenty with "),
    "single_quotes": (
        "print('{' + ','.join(f'{n!r}:{v!r}' for n, v in os.environ.items()) + '}')\n    assert 0, 'twenty-one'",
        "twenty-one",
    ),
    "child_json": (
        "code = 'import json, os; print(json.dumps(dict(os.environ), separators=(chr(44), chr(58))))'\n"
        "    subprocess.run([sys.executable, '-c', code])\n    assert 0, 'twenty-two'",
        "twenty-two",
    ),
    "logged": ("logging.warning('%s', COMPACT)\n    assert 0, 'twenty-three'", "twenty-three"),
    "wrapped": ("pprint.pprint(dict(os.environ), width=40)\n    assert 0, 'twenty-four'", "twenty-four"),
    "expected_failure": ("pytest.xfail('problem twenty-five with ' + COMPACT)", "problem twenty-five with "),
    "skipped": ("pytest.skip('problem twenty-six with ' + COMPACT)", "problem twenty-six with "),
}
NOT_FAILED = {"expected_failure", "skipped"}
# Forms that nothing recognises as an environment: the names stay, the values must not.
UNKNOWN_FORMS = {
    "table": "print(*(f'{n} | {v}' for n, v in os.environ.items()), sep='\\n')\n    assert 0",
    "values": "print(list(os.environ.values()))\n    assert 0",
    "one_value": "assert os.environ['OTHER_INVENTED_NAME'] == 'wanted'",
    "one_shortened": "assert os.environ['INVENTED_LONG_PATH'] == 'wanted'",
    "one_wrapped": "assert [os.environ['INVENTED_SENTENCE']] == ['wanted']",
    "message": "raise ValueError(os.environ['INVENTED_LINES'])",
    "split_line": "value = os.environ['INVENTED_SPLIT']\n    print(value[:11])\n    print(value[11:])\n    assert 0",
    "split_sections": (
        "value = os.environ['INVENTED_SPLIT']\n    sys.stdout.write(value[:11])\n    sys.stderr.write(value[11:])\n"
        "    assert 0"
    ),
}
SOURCE = """import json, logging, os, pprint, subprocess, sys, unittest

import pytest

COMPACT = json.dumps(dict(os.environ), separators=(",", ":"))


@pytest.fixture
def finalizer():
    yield
    print(dict(os.environ))
    logging.warning("%s", COMPACT)

"""


def nested(folder, plugin, *options, bodies=None):
    bodies = bodies or {name: body for name, (body, _) in SHAPES.items()}
    tests = (
        f"\ndef test_{name}({'finalizer' if name == 'finalizer' else ''}):\n    {body}\n"
        for name, body in bodies.items()
    )
    (folder / "test_shapes.py").write_text(SOURCE + "".join(tests))
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(folder), "PYTHONPATH": str(ROOT), **INVENTED}
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-c", "/dev/null", "--rootdir", str(folder)]
    done = subprocess.run(
        [*command, *plugin, *options, "test_shapes.py"], cwd=folder, env=environment, capture_output=True, text=True
    )
    return done.returncode, done.stdout + done.stderr


def per_test(output):
    """The failure text of each nested test, by its name."""
    blocks = {}
    for part in output.split("\n____")[1:]:
        title, _, text = part.partition("\n")
        blocks[title.strip("_ ").removeprefix("test_")] = text.split("\n====")[0]
    return blocks


def test_environment_markers_cannot_match_hex_digits():
    assert all(set(word) - set(string.hexdigits) for word in WORDS)


@pytest.mark.parametrize("options", [("-v", "--tb=short"), ("-vv", "--tb=long", "--showlocals", "-rA"), ("-q", "-rxs")])
def test_no_shape_of_failure_shows_the_environment(tmp_path, options):
    code, output = nested(tmp_path, ["-p", "tests.hidden_environment"], *options)
    ran_and_failed = f"{len(SHAPES) - len(NOT_FAILED)} failed" in output and "error" not in output.splitlines()[-1]
    assert (code, ran_and_failed) == (1, True)
    shown = [word for word in WORDS if word in output]
    assert shown == []
    blocks = per_test(output)
    unreadable = [
        name for name, (_, text) in SHAPES.items() if text not in blocks.get(name, "") and name not in NOT_FAILED
    ]
    assert unreadable == []
    without_source_line = [name for name in SHAPES if name not in NOT_FAILED and "test_shapes.py:" not in blocks[name]]
    assert without_source_line == []


@pytest.mark.parametrize("options", [("-v", "--tb=short"), ("-vv", "--tb=long", "--showlocals"), ("-q",)])
def test_a_value_is_hidden_in_a_form_that_nothing_recognises(tmp_path, options):
    shown = {}
    for plugin in ([], ["-p", "tests.hidden_environment"]):
        code, output = nested(tmp_path, plugin, *options, bodies=UNKNOWN_FORMS)
        all_failed = f"{len(UNKNOWN_FORMS)} failed" in output
        assert (code, all_failed) == (1, True)
        shown[len(plugin)] = {name for name, text in per_test(output).items() if any(piece in text for piece in PIECES)}
    assert shown == {0: set(UNKNOWN_FORMS), 2: set()}


def test_ordinary_values_stay_readable(tmp_path):
    """A folder that exists, a word, a number and what a test sets itself stay as they are on their own."""
    bodies = {
        "folder": "assert os.environ['HOME'] == 'wanted'",
        "word": "configuration = 'configuration'\n    assert configuration == 12345678",
        "mixed": "assert os.environ['INVENTED_MIXED'] == 1",
        "own": "os.environ['SET_BY_TEST'] = 'set-by-the-test-1'\n    assert os.environ['SET_BY_TEST'] == 'wanted'",
    }
    code, output = nested(tmp_path, ["-p", "tests.hidden_environment"], "-vv", bodies=bodies)
    stays = [f"'{tmp_path}' == 'wanted'", "'set-by-the-test-1' == 'wanted'", "assert 'configuration' == 12345678"]
    changed = [text for text in stays if text not in output]
    assert (code, changed) == (1, [])
    mixed_is_shown = INVENTED["INVENTED_MIXED"] in output
    assert not mixed_is_shown


def test_the_same_failures_do_show_it_without_the_plugin(tmp_path):
    """The control: every shape really leaks, and this file can see it."""
    code, output = nested(tmp_path, [], "-vv", "--tb=long")
    ran_and_failed = f"{len(SHAPES) - len(NOT_FAILED)} failed" in output
    assert (code, ran_and_failed) == (1, True)
    blocks = per_test(output)
    silent = {name for name in SHAPES if not any(word in blocks.get(name, "") for word in WORDS)} - NOT_FAILED
    assert silent <= {"item"}  # a missing key only names itself


def test_the_whole_suite_uses_the_plugin(request):
    assert request.config.pluginmanager.hasplugin("hidden-environment")
