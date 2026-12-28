"""Check workflow action pins and guard against writing the whole environment into a public CI log.

This reads the text of the steps, not the scripts they start. It knows the usual ways, not every way.
"""

import hashlib
import os
import re
import subprocess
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


def grants_write(permissions):
    return permissions == "write-all" or (isinstance(permissions, dict) and "write" in permissions.values())


def publish_workflow():
    return yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text())


def test_publish_workflow_and_checkout():
    workflow = publish_workflow()
    assert set(workflow) == {"name", True, "jobs"}  # PyYAML reads "on" as True.
    assert workflow[True] == {"push": {"tags": ["v*"]}}
    checkout = workflow["jobs"]["build"]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"persist-credentials": False}


def test_only_the_file_comparison_runs_with_publish_rights():
    jobs = publish_workflow()["jobs"]
    assert set(jobs) == {"build", "publish"}
    build, publish = jobs["build"], jobs["publish"]
    assert build["permissions"] == {"actions": "read", "contents": "read"}
    assert "environment" not in build
    assert publish["permissions"] == {"id-token": "write"}
    assert publish["environment"] == "pypi"
    assert publish["needs"] == "build"
    assert set(publish) == {"needs", "runs-on", "permissions", "environment", "steps"}
    assert publish["runs-on"] == "ubuntu-latest"

    download, compare, upload = publish["steps"]
    assert set(download) == {"uses", "with"}
    assert download["uses"].startswith("actions/download-artifact@")
    assert download["with"] == {"name": "distributions", "path": "dist"}
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish@")
    assert set(upload) == {"uses"}
    # Allow only the runner's file comparison in the job that can publish.
    assert compare == {
        "name": "Verify the two distributions",
        "env": {"EXPECTED": "${{ needs.build.outputs.manifest }}"},
        "run": """\
set -euo pipefail
refuse() { echo "::error title=Distribution check failed::$1" >&2; exit 1; }
shopt -s dotglob
files=(dist/*)
[[ ${#files[@]} -eq 2 ]] || refuse "Expected exactly two files in dist."
for file in "${files[@]}"; do
  [[ -f "$file" && ! -L "$file" ]] || refuse "Expected regular files without symlinks."
done
[[ -n "$EXPECTED" ]] || refuse "Missing build manifest."
actual=$(sha256sum dist/*.whl dist/*.tar.gz) || refuse "Cannot read a wheel and a source archive."
[[ "$actual" == "$EXPECTED" ]] || refuse "A filename or SHA-256 sum differs from the build manifest."
""",
    }


def test_release_checks_and_pinned_build_precede_handoff():
    build = publish_workflow()["jobs"]["build"]
    steps = build["steps"]
    scripts = [step["run"] for step in steps if "run" in step]
    sweep, tag, stamp, install, package, audit, manifest, imports = scripts
    assert "crash_sweep_gate.py verify-release" in sweep
    assert "GITHUB_REF_NAME" in tag
    assert "BUILD_SHA" in stamp
    assert install == (
        "python -m pip install --require-hashes -r .github/requirements-publish.txt --only-binary=:all: --force-reinstall"
    )
    assert package == "python -m build --no-isolation"
    assert "wheel stamp mismatch" in audit
    assert "sha256sum" in manifest
    assert "installed_import_gate.sh" in imports
    assert not any("if" in step or "continue-on-error" in step for step in steps)
    assert build["outputs"]["manifest"] == "${{ steps.checksums.outputs.manifest }}"
    assert steps[-1]["uses"].startswith("actions/upload-artifact@")
    assert steps[-1]["with"] == {
        "name": "distributions",
        "path": "dist/*.whl\ndist/*.tar.gz\n",
        "if-no-files-found": "error",
    }


def test_publish_build_requirements_pin_every_wheel():
    lines = (ROOT / ".github/requirements-publish.txt").read_text().splitlines()
    pins = [line for line in lines if line and not line.startswith("#")]
    for line in pins:
        assert re.fullmatch(r"[a-z0-9-]+==\d+(?:\.\d+)+(?: --hash=sha256:[a-f0-9]{64})+", line)
    assert {line.split("==")[0] for line in pins} == {
        "build",
        "hatchling",
        "packaging",
        "pathspec",
        "pluggy",
        "pyproject-hooks",
        "tomlkit",
        "trove-classifiers",
    }


@pytest.mark.parametrize(
    "change,reason",
    [
        ("none", None),
        ("changed", "filename or SHA-256"),
        ("missing", "exactly two files"),
        ("extra", "exactly two files"),
        ("hidden", "exactly two files"),
        ("renamed", "filename or SHA-256"),
        ("symlink", "regular files"),
        ("two-wheels", "wheel and a source archive"),
        ("no-manifest", "Missing build manifest"),
    ],
)
def test_publish_compares_the_download_to_the_build(tmp_path, change, reason):
    jobs = publish_workflow()["jobs"]
    record = next(step for step in jobs["build"]["steps"] if step.get("id") == "checksums")
    compare = jobs["publish"]["steps"][1]
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "brainlayer-1.0-py3-none-any.whl"
    sdist = dist / "brainlayer-1.0.tar.gz"
    wheel.write_bytes(b"wheel")
    sdist.write_bytes(b"source")
    output = tmp_path / "output"
    env = {"PATH": os.environ["PATH"]}
    subprocess.run(["bash", "-c", record["run"]], cwd=tmp_path, env={**env, "GITHUB_OUTPUT": str(output)}, check=True)
    expected = "\n".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  dist/{path.name}" for path in (wheel, sdist)
    )
    assert output.read_text() == f"manifest<<EOF\n{expected}\nEOF\n"
    if change == "changed":
        wheel.write_bytes(b"different")
    elif change == "missing":
        sdist.unlink()
    elif change in ("extra", "hidden"):
        (dist / ("other.txt" if change == "extra" else ".hidden")).touch()
    elif change == "renamed":
        wheel.rename(dist / "other.whl")
    elif change == "symlink":
        target = wheel.rename(tmp_path / "target")
        wheel.symlink_to(target)
    elif change == "two-wheels":
        sdist.rename(dist / "brainlayer-2.0-py3-none-any.whl")
    elif change == "no-manifest":
        expected = ""
    result = subprocess.run(
        ["bash", "-c", compare["run"]], cwd=tmp_path, env={**env, "EXPECTED": expected}, capture_output=True, text=True
    )
    if reason is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert "::error title=Distribution check failed::" in result.stderr
        assert reason in result.stderr
    if change in {"missing", "extra", "hidden", "renamed", "symlink", "two-wheels"}:
        output.unlink()
        result = subprocess.run(
            ["bash", "-c", record["run"]],
            cwd=tmp_path,
            env={**env, "GITHUB_OUTPUT": str(output)},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "::error title=Distribution check failed::" in result.stderr
        assert ("Unexpected distribution filename" if change == "renamed" else reason) in result.stderr
        assert not output.exists()


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_job_states_its_permissions(path):
    """Without a block a job takes the repository's default, which a settings page can widen."""
    assert jobs_without_stated_permissions(yaml.safe_load(path.read_text())) == []


def jobs_without_stated_permissions(workflow):
    """An empty ``permissions:`` line states nothing; ``permissions: {}`` states "none"."""
    top = workflow.get("permissions")
    return [name for name, job in workflow["jobs"].items() if job.get("permissions", top) is None]


@pytest.mark.parametrize(
    ("text", "unstated"),
    [
        ("jobs: {a: {}}", ["a"]),
        ("jobs: {a: {uses: ./x.yml}}", ["a"]),
        ("permissions:\njobs: {a: {}, b: {permissions: {contents: read}}}", ["a"]),
        ("permissions: {contents: read}\njobs: {a: {permissions: }, b: {}}", ["a"]),
        ("permissions: {}\njobs: {a: {}}", []),
        ("jobs: {a: {permissions: {}}}", []),
    ],
)
def test_an_empty_permissions_line_states_nothing(text, unstated):
    assert jobs_without_stated_permissions(yaml.safe_load(text)) == unstated


def test_the_changed_files_step_may_read_the_pull_request():
    """Naming one right takes every other away, and paths-filter lists a PR's files through GitHub."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    for name, job in workflow["jobs"].items():
        if any("paths-filter" in step.get("uses", "") for step in job.get("steps", [])):
            assert job.get("permissions", {}).get("pull-requests") == "read", name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflows_with_write_permissions_pin_actions_to_commits(path):
    workflow = yaml.safe_load(path.read_text())
    jobs = workflow.get("jobs", {}).values()
    if not any(grants_write(scope.get("permissions")) for scope in (workflow, *jobs)):
        return

    # A write grant anywhere covers the entire workflow, including reusable workflow calls.
    unpinned = [
        step["uses"]
        for job in jobs
        for step in (job, *job.get("steps", []))
        if "uses" in step and not re.fullmatch(r"[^@\s]+@[0-9a-fA-F]{40}", step["uses"])
    ]
    assert not unpinned, f"{path.name} must pin each action to a full commit: {unpinned}"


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


@pytest.mark.parametrize("model, function", [("backup-verdict", "sync_report"), ("ingest-coverage", "sync_problems")])
def test_pr_pin_preflight_before_tlc(model, function, tmp_path):
    import subprocess
    import sys

    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"][f"{model}-tla"]["steps"]
    preflight = next(step for step in steps if step.get("name") == "Check source pins")
    assert preflight["if"] == "github.event_name == 'pull_request'"
    assert preflight["working-directory"] == f"formal/{model}"
    java = next(step for step in steps if step.get("uses") == "actions/setup-java@v4")
    full = next(step for step in steps if step.get("run") == f"python3 formal/{model}/check.py --require-sync")
    assert steps.index(preflight) < steps.index(java) < steps.index(full)
    assert "if" not in full
    for stale in (False, True):
        findings = ["SYNC STALE: health_facts.py" if model == "ingest-coverage" else "health_facts.py"] if stale else []
        (tmp_path / "check.py").write_text(f"def {function}(): return {findings!r}\n")
        result = subprocess.run(
            ["bash", "-e", "-c", preflight["run"]],
            cwd=tmp_path,
            env={"PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )
        assert result.returncode == int(stale), result.stderr
        if stale:
            assert "SYNC STALE" in result.stdout and "health_facts.py" in result.stdout
