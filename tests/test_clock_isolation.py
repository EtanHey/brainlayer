"""Keep fake clocks out of unrelated threads, including asyncio's event loop.

Static names only. A private object named time can match too. Dynamic imports
(including import_module), setitem(vars(time), ...), computed names and code
inside strings are outside this check.
"""

import ast
from collections import Counter
from pathlib import Path

import pytest

CLOCK_FUNCTIONS = {
    "time",
    "sleep",
    "monotonic",
    "perf_counter",
    "time_ns",
    "monotonic_ns",
    "perf_counter_ns",
    "clock_gettime",
    "clock_gettime_ns",
    "process_time",
    "process_time_ns",
}


def clock_patches(source):
    tree = ast.parse(source)
    aliases = {"time", "_time"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            aliases.update(a.asname or a.name for a in node.names if a.name == "time")
    for call in ast.walk(tree):
        if isinstance(call, ast.Attribute) and isinstance(call.ctx, (ast.Store, ast.Del)):
            if call.attr in CLOCK_FUNCTIONS and ast.unparse(call.value).split(".")[-1] in aliases:
                yield call.lineno
        if not isinstance(call, ast.Call):
            continue
        method = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
        if method == "delattr":
            method = "setattr"  # Same target and name arguments.
        if method not in {"patch", "setattr", "object", "multiple"}:
            continue
        keywords = {kw.arg: kw.value for kw in call.keywords}
        target = call.args[0] if call.args else keywords.get("target")
        if target is None:
            continue
        if method == "multiple":
            owner = target.value if isinstance(target, ast.Constant) else ast.unparse(target)
            names = set(keywords)
            for kw in call.keywords:
                if kw.arg is None and isinstance(kw.value, ast.Dict):
                    names.update(key.value for key in kw.value.keys if isinstance(key, ast.Constant))
        elif method in {"patch", "setattr"} and isinstance(target, ast.Constant) and isinstance(target.value, str):
            owner, _, name = target.value.rpartition(".")
            names = {name}
        elif method in {"object", "setattr"}:
            owner = ast.unparse(target)
            attribute = (
                call.args[1] if len(call.args) >= 2 else keywords.get("name" if method == "setattr" else "attribute")
            )
            names = {attribute.value} if isinstance(attribute, ast.Constant) else set()
        else:
            continue
        if isinstance(owner, str) and owner.split(".")[-1] in aliases and CLOCK_FUNCTIONS.intersection(names):
            yield call.lineno


@pytest.mark.parametrize(
    "source",
    [
        'monkeypatch.setattr(module.time, "sleep", fake)',
        'monkeypatch.setattr("brainlayer.cli.time.monotonic", fake)',
        'import time as t\nmonkeypatch.setattr(t, "time", fake)',
        'patch.object(time, "perf_counter", fake)',
        'patch("time.sleep")',
        "time.sleep = fake",
        "patch.multiple(time, sleep=fake)",
        'mock.patch.multiple("consumer._time", time_ns=fake)',
        'monkeypatch.setattr(target=time, name="perf_counter_ns", value=fake)',
        'monkeypatch.setattr(module.time, name="sleep", value=fake)',
        'patch("brainlayer.session_repo._time.time")',
        'patch("time.monotonic_ns")',
        'patch("time.clock_gettime")',
        'patch("time.process_time")',
        "del time.sleep",
        'monkeypatch.delattr(time, "sleep")',
        'patch.multiple(time, **{"sleep": fake})',
    ],
)
def test_detect_clock_patch(source):
    assert list(clock_patches(source))


def test_no_shared_clock_patches():
    root = Path(__file__).parent
    unexpected = []
    for path in root.rglob("*.py"):
        source = path.read_text()
        if "time" not in source:
            continue
        relative = path.relative_to(root).as_posix()
        allowed = Counter(EXISTING.get(relative, ()))
        lines = source.splitlines()
        for line in clock_patches(source):
            statement = lines[line - 1].strip()
            allowed[statement] -= 1
            if allowed[statement] < 0:
                unexpected.append(f"{relative}:{line}")
        if +allowed:
            unexpected.append(f"{relative} (remove stale clock exceptions)")
    assert not unexpected, "Use tests._clock.patch_clock instead at " + ", ".join(sorted(unexpected))


# Only the opt-in child clock and fixtures with private module bindings are exempt.
EXISTING = {
    # Opt-in child interpreter needs a consistent process clock.
    "clock_support/sitecustomize.py": {"time.time = lambda: epoch + time.monotonic() - mono": 1},
    # The stray-copy fixture replaces the module's time with its own SimpleNamespace.
    "test_brainbar_stray_copy.py": {"stray_copy.time.sleep = readable_again": 1},
    # Admission fixture shares a private clock between gate and backup.
    "test_backup_heavy_gate.py": {
        'monkeypatch.setattr(gate.time, "sleep", sleep)': 6,
        'monkeypatch.setattr(gate.time, "sleep", release)': 1,
        'monkeypatch.setattr(gate.time, "sleep", lambda seconds: pytest.fail("the gate waited"))': 1,
        'monkeypatch.setattr(gate.time, "sleep", lambda seconds: signal.raise_signal(signal.SIGTERM))': 1,
    },
    # Uses the same private admission fixture as test_backup_heavy_gate.
    "test_backup_lock_custody.py": {'monkeypatch.setattr(gate.time, "sleep", retry)': 1},
    # Autouse fixture installs a private clock.
    "test_brainbar_activation.py": {
        'monkeypatch.setattr(activation.time, "monotonic", lambda: next(ticks, 100))': 1,
        'monkeypatch.setattr(activation.time, "sleep", lambda _: None)': 2,
        'monkeypatch.setattr(activation.time, "sleep", lambda _: pytest.fail("automatic activation must not wait"))': 1,
        'monkeypatch.setattr(activation.time, "sleep", release)': 1,
    },
}


def test_misspelled_clock_override_is_rejected(monkeypatch):
    import time
    from types import SimpleNamespace

    from tests._clock import patch_clock

    with pytest.raises(AttributeError, match="monotnic"):
        patch_clock(monkeypatch, SimpleNamespace(time=time), monotnic=lambda: 0)
