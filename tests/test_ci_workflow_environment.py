"""No workflow step writes the whole environment into a public CI log.

This reads the text of the steps, not the scripts they start. It knows the usual ways, not every way.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github").rglob("*.y*ml"))
# What may stand before a command: shell words that start one, and assignments such as A=1.
_BEFORE = re.compile(r"^(?:(?:if|then|else|elif|do|while|until|time|sudo|exec|command|builtin|!|\w+=\S*)\s+)*")
_COMMAND_DUMPS = [
    re.compile(pattern)
    for pattern in (
        r"(?:/usr/bin/)?printenv\b",
        # With a command behind it, env only sets variables.
        r"(?:/usr/bin/)?env(?:\s+(?:-0|--null|--|-u\s*\w+|--unset=\w+|\w+=\S*))*\s*(?:[<>].*)?$",
        r"set\s*(?:[<>].*)?$",
        r"export(?:\s+-p)?\s*(?:[<>].*)?$",
        r"(?:declare|typeset)(?:\s+-[xp]+)*\s*(?:[<>].*)?$",
        r"compgen\s+-[ev]\b",
        # Tracing writes every command with its variables filled in.
        r"set\s(?:.*\s)?-(?:[a-zA-Z]*x[a-zA-Z]*|[a-zA-Z]*o\s+xtrace)(?:\s|$)",
        r"(?:/\S*/)?(?:ba|da|z)?sh\s+(?:-\S+\s+)*-(?:[a-zA-Z]*x[a-zA-Z]*|o\s+xtrace)(?:\s|$)",
    )
]
_TEXT_DUMPS = [
    re.compile(pattern)
    for pattern in (
        r"/proc/[^/\s]+/environ\b",
        r"\bos\.environ(?:b|\.copy\(\)|\.items\(\)|\.values\(\))?\s*[),}]",  # print(os.environ), dict(os.environ)
        r"\bprocess\.env\s*[),}]",
        r"\bENV\.(?:to_h|inspect|each)\b",
        r"toJSON\(\s*(?:env|secrets|github)\s*\)",
    )
]


def dumps(script):
    """The parts of a step that would write out the whole environment."""
    found = [match[0] for pattern in _TEXT_DUMPS for match in pattern.finditer(script)]
    joined = script.replace("\\\n", " ")
    for part in re.split(r"\n|;|&&|\|\|?|&(?!\d)|\$\(|[(){}`]", joined):
        command = _BEFORE.sub("", re.sub(r"(^|\s)#.*", "", part).strip())
        if any(pattern.match(command) for pattern in _COMMAND_DUMPS):
            found.append(command)
    return found


def texts(node):
    """Every text in a workflow: scripts, and values handed to actions or variables."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from texts(value)
    elif isinstance(node, list):
        for value in node:
            yield from texts(value)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_no_workflow_step_writes_out_the_environment(path):
    jobs = yaml.safe_load(path.read_text()).get("jobs", {})
    steps = [step for job in jobs.values() for step in job.get("steps", [])]
    scripts = [step[key] for step in steps for key in ("run", "shell") if key in step]
    found = [dump for script in scripts for dump in dumps(script)]
    found += [match[0] for text in texts(jobs) for pattern in _TEXT_DUMPS for match in pattern.finditer(text)]
    assert found == []


def test_the_check_reads_real_workflows():
    assert {"ci.yml", "ratchet.yml", "publish.yml"} <= {path.name for path in WORKFLOWS}


@pytest.mark.parametrize(
    "line",
    [
        "env",
        "env | sort",
        "env --",
        "env -u HOME",
        "env NAME=value",
        "set -x",
        "set -euxo pipefail",
        "set -e -o xtrace",
        "bash -ex script.sh",
        "echo start && env > all.txt",
        "printenv",
        "sudo printenv HOME",
        "set",
        "set | grep RUNNER",
        "export",
        "export -p",
        "declare -x",
        "declare -p",
        "compgen -e",
        "if true; then env; fi",
        "all=$(env)",
        "python3 -c 'import os; print(os.environ)'",
        "python3 -c 'import os; print(dict(os.environ))'",
        "node -e 'console.log(process.env)'",
        "tr '\\0' '\\n' < /proc/self/environ",
        "echo '${{ toJSON(env) }}'",
    ],
)
def test_an_invented_step_that_writes_it_out_is_found(line):
    workflow = yaml.safe_load(yaml.safe_dump({"steps": [{"run": f"set -euo pipefail\n{line}\necho done\n"}]}))
    assert dumps(workflow["steps"][0]["run"]) != []


@pytest.mark.parametrize(
    "line",
    [
        "set -euo pipefail",
        "set +e",
        "set +x",
        "set -o pipefail",
        "bash -e extra-x.sh",
        "env -- python3 script.py",
        "env NAME=value python3 script.py",
        "export NAME=value",
        "declare -A seen",
        "echo set up the env",
        "# env",
        "python3 -c 'import os; print(os.environ[\"RUNNER_TEMP\"])'",
        "echo '${{ toJSON(github.event.pull_request.labels.*.name) }}'",
    ],
)
def test_an_ordinary_step_is_left_alone(line):
    assert dumps(line) == []
