"""A failing test must not write the environment into the public CI log.

The nested tests run in a process whose whole environment is invented. Their output is never part of an
assert here: only counts and yes/no answers are, so a failure of this file shows nothing either.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALUE = "planted-value-7f3a"
LONG = ":".join(f"/invented/long/part-{number}" for number in range(12))
INVENTED = {
    "PLANTED_VARIABLE": VALUE,
    "OTHER_INVENTED_NAME": "another-invented-value",
    "INVENTED_LONG_PATH": LONG,
    "INVENTED_JSON": '{"field": "json-invented-field", "it\'s": 1}',
    "INVENTED_EMPTY": "",
}
# Names, values, and the ends that pytest keeps of a shortened value.
WORDS = [*INVENTED, VALUE, "7f3a", "another-invented-value", "/invented/long/part-", "/inv", "json-invented-field"]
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
}


def nested(folder, plugin, *options):
    source = "import os, subprocess, unittest\n\n"
    source += "".join(f"\ndef test_{name}():\n    {body}\n" for name, (body, _) in SHAPES.items())
    (folder / "test_shapes.py").write_text(source)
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


@pytest.mark.parametrize("options", [("-v", "--tb=short"), ("-vv", "--tb=long", "--showlocals"), ("-q",)])
def test_no_shape_of_failure_shows_the_environment(tmp_path, options):
    code, output = nested(tmp_path, ["-p", "tests.hidden_environment"], *options)
    ran_and_failed = f"{len(SHAPES)} failed" in output and "error" not in output.splitlines()[-1]
    assert (code, ran_and_failed) == (1, True)
    shown = [word for word in WORDS if word in output]
    assert shown == []
    blocks = per_test(output)
    unreadable = [name for name, (_, text) in SHAPES.items() if text not in blocks.get(name, "")]
    assert unreadable == []
    without_source_line = [name for name in SHAPES if "test_shapes.py:" not in blocks[name]]
    assert without_source_line == []


def test_the_same_failures_do_show_it_without_the_plugin(tmp_path):
    """The control: every shape really leaks, and this file can see it."""
    code, output = nested(tmp_path, [], "-vv", "--tb=long")
    ran_and_failed = f"{len(SHAPES)} failed" in output
    assert (code, ran_and_failed) == (1, True)
    blocks = per_test(output)
    silent = {name for name in SHAPES if not any(word in blocks[name] for word in WORDS)}
    assert silent <= {"item"}  # a missing key only names itself


def test_the_whole_suite_uses_the_plugin(request):
    assert request.config.pluginmanager.hasplugin("hidden-environment")
