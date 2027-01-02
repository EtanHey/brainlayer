"""Exercise helper publication with invented releases, scratch homes and fake launchd."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from brainlayer import launchd_consolidation, launchd_install, script_copy_refresh
from tests.test_launchd_consolidation import Launchctl

pytest_plugins = ["tests.test_launchd_install"]

NAMES = ("brainlayer-env-run.sh", "backup-daily.sh", "jsonl-backup.sh", "BrainLayer Daemon", "BrainLayer Maintenance")
OLD = {name: f"#!/bin/sh\n# old {name}\n".encode() for name in NAMES}


def install(options, runner):
    hashes = {name: {hashlib.sha256(raw).hexdigest()} for name, raw in OLD.items()}
    migrate = launchd_consolidation.migrate
    with (
        patch.object(script_copy_refresh, "RELEASED_HELPERS", hashes, create=True),
        patch.object(
            launchd_consolidation, "migrate", lambda **kw: migrate(**kw, alive=lambda _: False, verify=lambda: None)
        ),
    ):
        return launchd_install.install(**(options | {"run": runner}))


def seed(options, names=NAMES):
    lib = options["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True, exist_ok=True)
    for name in names:
        (lib / name).write_bytes(OLD[name])
        (lib / name).chmod(0o755)
    return lib


def current(options, lib):
    for name in NAMES:
        expected = (options["templates"] / name).read_bytes() if name.endswith(".sh") else launchd_install.WRAPPER
        assert (lib / name).read_bytes() == expected
        assert (lib / name).stat().st_mode & 0o7777 == 0o755


def test_released_helpers_upgrade(inputs):
    runner = Launchctl()
    lib = seed(inputs)
    with (lib / NAMES[0]).open("rb") as running:
        assert install(inputs, runner)["phase"] == "migrated"
        assert running.read() == OLD[NAMES[0]]
    current(inputs, lib)
    before = [(lib / name).stat().st_ino for name in NAMES]
    install(inputs, runner)
    assert before == [(lib / name).stat().st_ino for name in NAMES]


@pytest.mark.parametrize("kind", ["edit", "mode", "symlink", "hardlink", "other-name"])
def test_refusal_precedes_any_publication(inputs, kind):
    lib = seed(inputs, NAMES[:2])
    bad = lib / NAMES[1]
    if kind == "mode":
        bad.chmod(0o700)
    elif kind == "symlink":
        bad.unlink()
        bad.symlink_to(lib / NAMES[0])
    elif kind == "hardlink":
        os.link(bad, lib / "alias")
    else:
        bad.write_bytes(OLD[NAMES[0]] if kind == "other-name" else b"saved edits")
    before = {p.name: (p.lstat().st_ino, p.read_bytes()) for p in lib.iterdir()}
    runner = Launchctl()
    with pytest.raises((RuntimeError, ValueError, OSError)) as error:
        install(inputs, runner)
    if kind not in {"symlink", "hardlink"}:
        assert hashlib.sha256(bad.read_bytes()).hexdigest() in str(error.value)
        assert "rerun consolidate" in str(error.value)
    assert not runner.calls
    assert before == {p.name: (p.lstat().st_ino, p.read_bytes()) for p in lib.iterdir()}


@pytest.mark.parametrize("restart", [False, True])
def test_failed_handoff_restores_old_helpers(inputs, restart):
    runner = Launchctl()
    if restart:
        install(inputs, runner)
        inputs["keg"] = "keg2"
    lib = seed(inputs)
    runner.fail = "com.brainlayer.daemon"
    with pytest.raises(RuntimeError, match="restored"):
        install(inputs, runner)
    assert not runner.fail
    assert {name: (lib / name).read_bytes() for name in NAMES} == OLD


def test_explicit_revert_recovers_legacy_helpers(inputs):
    runner = Launchctl()
    for path in (inputs["home"] / "Library/LaunchAgents").glob("*.plist"):
        path.write_bytes(path.read_bytes().replace(b"/bin/true", b"/usr/bin/true"))
    lib = seed(inputs)
    install(inputs, runner)
    install(inputs | {"keg": "keg2"}, runner)
    journal = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
    hashes = {name: {hashlib.sha256(raw).hexdigest()} for name, raw in OLD.items()}
    with patch.object(script_copy_refresh, "RELEASED_HELPERS", hashes):
        launchd_consolidation.revert(inputs["home"], journal, inputs["domain"], runner, alive=lambda _: False)
    assert {name: (lib / name).read_bytes() for name in NAMES} == OLD


def cut_after_replace(options, loaded, cut):
    runner = Launchctl()
    runner.loaded = set(loaded)
    replace = os.replace

    def interrupted(source, destination, **kwargs):
        replace(source, destination, **kwargs)
        if destination == cut:
            (options["home"] / "loaded.json").write_text(json.dumps(sorted(runner.loaded)))
            os._exit(73)  # No exception handlers, rollback or lock cleanup.

    with patch.object(os, "replace", interrupted):
        install(options, runner)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("cut", [*NAMES, "fallback"])
def test_plain_rerun_after_each_helper_rename(inputs, restart, cut):
    runner = Launchctl()
    if restart:
        install(inputs, runner)
        inputs["keg"] = "keg2"
    lib = seed(inputs)
    args = {k: str(v) for k, v in inputs.items() if k != "run"}
    boundary = NAMES[-1] if cut == "fallback" else cut
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.test_helper_upgrade",
            json.dumps(args),
            json.dumps(sorted(runner.loaded)),
            boundary,
        ],
        timeout=30,
    )
    assert result.returncode == 73
    runner.loaded = set(json.loads((inputs["home"] / "loaded.json").read_text()))
    if cut == "fallback":
        runner.fail = "com.brainlayer.daemon"
        if restart:
            assert install(inputs, runner)["restart_fallback"]["restored_keg"] == "keg1"
        else:
            with pytest.raises(RuntimeError, match="restored"):
                install(inputs, runner)
        assert {name: (lib / name).read_bytes() for name in NAMES} == OLD
        return
    outcome = install(inputs, runner)
    assert outcome["phase"] == "migrated" and outcome["keg"] == inputs["keg"]
    assert not outcome.get("restart_fallback")
    current(inputs, lib)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_edit_after_plan_preserves_services_and_other_helpers(inputs, restart, late, monkeypatch, capsys):
    runner = Launchctl()
    if restart:
        install(inputs, runner)
        inputs["keg"] = "keg2"
    loaded = runner.loaded.copy()
    runner.calls.clear()
    lib = seed(inputs)
    edited = lib / NAMES[1]
    plan = launchd_consolidation.helper_plan
    replace = script_copy_refresh._replace

    def edit_after_plan(*args):
        result = plan(*args)
        edited.write_bytes(b"local edits")
        return result

    def edit_after_first_rename(directory, fd, name, raw, previous, mode):
        replace(directory, fd, name, raw, previous, mode)
        if name == NAMES[0] and raw != OLD[name]:
            edited.write_bytes(b"local edits")

    if late:
        monkeypatch.setattr(script_copy_refresh, "_replace", edit_after_first_rename)
    else:
        monkeypatch.setattr(launchd_consolidation, "helper_plan", edit_after_plan)
    with pytest.raises(RuntimeError) as error:
        install(inputs, runner)
    assert runner.loaded == loaded
    assert any(call[0] == "bootout" for call in runner.calls) == late
    if late:
        assert f"Rollback left {edited} untouched" in capsys.readouterr().err
    else:
        assert str(edited) in str(error.value)
    assert {name: (lib / name).read_bytes() for name in NAMES} == OLD | {edited.name: b"local edits"}


@pytest.mark.parametrize("deleted", [False, True])
def test_revert_explains_helper_repair_before_bootout(inputs, deleted):
    runner = Launchctl()
    for path in (inputs["home"] / "Library/LaunchAgents").glob("*.plist"):
        path.write_bytes(path.read_bytes().replace(b"/bin/true", b"/usr/bin/true"))
    lib = seed(inputs)
    install(inputs, runner)
    runner.calls.clear()
    path = lib / NAMES[0]
    if deleted:
        path.unlink()
    else:
        path.write_bytes(b"local edits")
    journal = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
    hashes = {name: {hashlib.sha256(raw).hexdigest()} for name, raw in OLD.items()}
    with patch.object(script_copy_refresh, "RELEASED_HELPERS", hashes), pytest.raises(RuntimeError) as error:
        launchd_consolidation.revert(inputs["home"], journal, inputs["domain"], runner, alive=lambda _: False)
    assert str(path) in str(error.value)
    assert "restore" in str(error.value) and "0755" in str(error.value)
    assert not any(call[0] == "bootout" for call in runner.calls)


def test_next_install_removes_only_its_staging_files(inputs):
    lib = seed(inputs)
    stale = lib / ".refresh-abc_1234"
    stale.write_bytes(b"partial")
    target = lib / ".refresh-abc_12345"
    target.write_bytes(b"local")
    link = lib / ".refresh-01234567"
    link.symlink_to(target)
    folder = lib / ".refresh-abcdefgh"
    folder.mkdir()
    alias = lib / ".refresh-abcdefgi"
    os.link(target, alias)
    install(inputs, Launchctl())
    assert not stale.exists()
    assert link.is_symlink() and folder.is_dir()
    assert target.read_bytes() == alias.read_bytes() == b"local"


if __name__ == "__main__":
    options = json.loads(sys.argv[1])
    for key in ("home", "templates", "env_file", "python"):
        options[key] = Path(options[key])
    cut_after_replace(options, json.loads(sys.argv[2]), sys.argv[3])
