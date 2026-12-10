"""Consolidation refreshes existing copies under a scratch HOME only."""

import hashlib
import json
import os
import stat

import pytest

pytest_plugins = ["tests.test_launchd_install"]


def test_consolidate_refreshes_stale_watchdog(inputs, monkeypatch, capsys):
    from brainlayer import launchd_consolidation, launchd_install

    assert str(launchd_install.__file__).startswith(str(inputs["templates"].parents[1]))
    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"stale watchdog\n")
    copy.chmod(0o750)
    source = (inputs["templates"] / copy.name).read_bytes()
    result = launchd_install.install(**inputs)
    assert copy.read_bytes() == source
    assert stat.S_IMODE(copy.stat().st_mode) == 0o750
    assert "refreshed fleet-watchdog.sh" in capsys.readouterr().out
    assert result["script_copies"][copy.name]["status"] == "refreshed"
    assert (
        json.loads((lib / "script-copy-refresh.json").read_text())[copy.name]["new"]
        == hashlib.sha256(source).hexdigest()[:8]
    )
    before = copy.stat().st_mtime_ns
    result = launchd_install.install(**inputs)
    assert result["script_copies"][copy.name]["status"] == "same"
    assert copy.stat().st_mtime_ns == before
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory", "fifo", "owner", "missing"])
def test_refresh_refuses_unsafe_or_absent_copy(inputs, monkeypatch, kind):
    from brainlayer import launchd_consolidation, launchd_install

    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    target = inputs["home"] / "untouched"
    target.write_bytes(b"do not change\n")
    if kind == "symlink":
        copy.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, copy)
    elif kind == "directory":
        copy.mkdir()
    elif kind == "fifo":
        os.mkfifo(copy)
    elif kind == "owner":
        copy.write_bytes(b"stale\n")
        original = os.fstat
        # Identity captured once: the patch is process-wide until monkeypatch undoes it, and
        # teardown (HOME removal, finalizers, other threads) calls os.fstat after the copy is gone.
        copied = copy.lstat()

        def foreign(fd):
            info = original(fd)
            if (info.st_dev, info.st_ino) == (copied.st_dev, copied.st_ino):
                values = list(info)
                values[4] = os.getuid() + 1
                return os.stat_result(values)
            return info

        monkeypatch.setattr(os, "fstat", foreign)
    result = launchd_install.install(**inputs)
    row = result["script_copies"][copy.name]
    assert row["status"] == ("missing" if kind == "missing" else "refused")
    assert target.read_bytes() == b"do not change\n"
    if kind == "missing":
        assert not copy.exists()
    elif kind == "owner":
        assert copy.read_bytes() == b"stale\n"
        # The patched fstat must survive the copy's removal, as it does during teardown.
        copy.unlink()
        with open(target, "rb") as handle:
            assert os.fstat(handle.fileno()).st_size == len(b"do not change\n")


def test_mapping_comes_from_installers_literal_destinations(inputs):
    from brainlayer.script_copy_refresh import script_sources

    sources = script_sources(inputs["templates"])
    assert set(sources) == {
        "brainlayer-env-run.sh",
        "backup-daily.sh",
        "jsonl-backup.sh",
        "fleet-watchdog.sh",
        "throughput-watchdog.py",
        "tier0-watchdog.sh",
        "hotlane_brainbar_daemon.py",
    }
    assert all(path.is_file() for path in sources.values())


def test_consolidate_refreshes_all_existing_packaged_copies(inputs, monkeypatch):
    from brainlayer import launchd_consolidation, launchd_install
    from brainlayer.script_copy_refresh import script_sources

    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    sources = script_sources(inputs["templates"])
    helpers = {"brainlayer-env-run.sh", "backup-daily.sh", "jsonl-backup.sh"}
    for name in sources:
        (lib / name).write_bytes(sources[name].read_bytes() if name in helpers else b"old script\n")
        (lib / name).chmod(0o755 if name in helpers else 0o750)
    result = launchd_install.install(**inputs)
    for name, source in sources.items():
        assert (lib / name).read_bytes() == source.read_bytes()
        assert stat.S_IMODE((lib / name).stat().st_mode) == (0o755 if name in helpers else 0o750)
        assert result["script_copies"][name]["status"] == ("same" if name in helpers else "refreshed")


def test_linked_receipt_is_refused_before_refresh(inputs, monkeypatch):
    from brainlayer import launchd_consolidation, launchd_install

    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"old script\n")
    (lib / "script-copy-refresh.json").symlink_to(copy)
    result = launchd_install.install(**inputs)
    assert result["phase"] == "migrated"
    assert result["script_copies"]["_error"]["status"] == "failed"
    assert copy.read_bytes() == b"old script\n"


def test_doctor_reports_copy_drift_without_refreshing(inputs):
    from brainlayer.doctor import DoctorResult, _check_script_copy_drift

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"stale\n")
    (lib / "backup-daily.sh").symlink_to(copy)
    result = DoctorResult(checked_at="test", ok=True, exit_code=0)
    _check_script_copy_drift(result, home=inputs["home"], templates=inputs["templates"])
    assert [issue.code for issue in result.issues] == ["script_copy_check_failed", "script_copy_drift"]
    assert "supervisor-run copy differs from the keg" in result.issues[1].message
    assert copy.read_bytes() == b"stale\n"


def test_doctor_symlink_loop_is_a_check_failure_not_a_crash(inputs, monkeypatch):
    # Before Python 3.13, Path.resolve() raises RuntimeError on a symlink loop.
    # Emulate that on every version so the case is pinned on the 3.13 keg too.
    import pathlib

    from brainlayer.doctor import DoctorResult, _check_script_copy_drift

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    loop = lib / "backup-daily.sh"
    loop.symlink_to(loop)
    (lib / "fleet-watchdog.sh").write_bytes(b"stale\n")
    real_resolve = pathlib.Path.resolve

    def resolve(self, strict=False):
        if self == loop:
            raise RuntimeError(f"Symlink loop from {str(self)!r}")
        return real_resolve(self, strict)

    monkeypatch.setattr(pathlib.Path, "resolve", resolve)
    result = DoctorResult(checked_at="test", ok=True, exit_code=0)
    _check_script_copy_drift(result, home=inputs["home"], templates=inputs["templates"])
    assert [(issue.code, issue.details.get("name")) for issue in result.issues] == [
        ("script_copy_check_failed", "backup-daily.sh"),
        ("script_copy_drift", "fleet-watchdog.sh"),
    ]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_forward_consolidate_never_refreshes(inputs, monkeypatch, capsys, failure):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"legacy watchdog\n")

    def fail(**kw):
        assert copy.read_bytes() == b"legacy watchdog\n"
        raise failure("transaction failed")

    monkeypatch.setattr(launchd_consolidation, "migrate", fail)
    with pytest.raises(failure):
        launchd_install.install(**inputs)
    assert copy.read_bytes() == b"legacy watchdog\n"
    assert not (lib / "script-copy-refresh.json").exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("phase", ["migrating", "migrated", "rolled_back", "reverted"])
def test_recovered_and_same_keg_consolidation_refreshes(inputs, monkeypatch, capsys, phase):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"legacy watchdog\n")
    receipt = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
    receipt.parent.mkdir(
        mode=0o700, parents=True, exist_ok=True
    )  # migration custody requires an owner-only control dir
    receipt.write_text(json.dumps({"phase": phase, "keg": inputs["keg"]}))
    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    assert launchd_install.install(**inputs)["script_copies"][copy.name]["status"] == "refreshed"
    assert copy.read_bytes() == (inputs["templates"] / copy.name).read_bytes()
    assert (lib / "script-copy-refresh.json").exists()
    assert "refreshed fleet-watchdog.sh" in capsys.readouterr().out


def test_explicit_rollback_never_refreshes(inputs, monkeypatch, capsys):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"legacy watchdog\n")
    monkeypatch.setattr(launchd_consolidation, "revert", lambda **kw: {"phase": "rolled_back"})
    monkeypatch.setattr(launchd_install, "refresh_script_copies", lambda *a: pytest.fail("refreshed during rollback"))
    launchd_install.main(["consolidation-rollback", "--home", str(inputs["home"]), "--domain", inputs["domain"]])
    assert copy.read_bytes() == b"legacy watchdog\n"
    assert capsys.readouterr().out.strip() == "nothing to roll back; legacy jobs own the install"


@pytest.mark.parametrize("failure", ["lock", "receipt-link", "receipt-write", "lib"])
def test_refresh_failure_keeps_migration_result_alerts_and_retries(inputs, monkeypatch, capsys, failure):
    from contextlib import contextmanager

    from brainlayer import job_alerts, launchd_consolidation, launchd_install, script_copy_refresh

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"stale\n")
    journal = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
    original_lock = launchd_install.migration_lock
    original_replace = script_copy_refresh._replace

    @contextmanager
    def busy(home):
        raise RuntimeError("migration busy; retry later")
        yield

    def migrate(**kw):
        journal.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        journal.write_text(json.dumps({"phase": "migrated", "keg": inputs["keg"]}))
        if failure == "lock":
            monkeypatch.setattr(launchd_install, "migration_lock", busy)
        elif failure == "receipt-link":
            (lib / "script-copy-refresh.json").symlink_to(copy)
        elif failure == "receipt-write":

            def refuse(*args):
                if args[2] == "script-copy-refresh.json":
                    raise OSError("receipt write refused")
                return original_replace(*args)

            monkeypatch.setattr(script_copy_refresh, "_replace", refuse)
        elif failure == "lib":
            lib.chmod(0o777)
        return {"phase": "migrated", "keg": inputs["keg"]}

    monkeypatch.setattr(launchd_consolidation, "migrate", migrate)
    result = launchd_install.install(**inputs)
    assert result["phase"] == "migrated"
    assert result["script_copies"]["_error"]["status"] == "failed"
    alerts = inputs["home"] / ".local/share/brainlayer/job-alerts.json"
    assert "script-copy-refresh" in job_alerts.active_alerts(alerts)
    assert "failed script-copy refresh:" in capsys.readouterr().out
    monkeypatch.setattr(launchd_install, "migration_lock", original_lock)
    monkeypatch.setattr(script_copy_refresh, "_replace", original_replace)
    lib.chmod(0o700)
    if failure == "receipt-link":
        (lib / "script-copy-refresh.json").unlink()
    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    assert launchd_install.install(**inputs)["script_copies"][copy.name]["status"] in {"refreshed", "same"}
    assert copy.read_bytes() == (inputs["templates"] / copy.name).read_bytes()
    assert "script-copy-refresh" not in job_alerts.active_alerts(alerts)


def test_restart_fallback_never_refreshes(inputs, monkeypatch):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"old keg\n")
    monkeypatch.setattr(
        launchd_consolidation,
        "migrate",
        lambda **kw: {"phase": "migrated", "restart_fallback": {"restored_keg": "old"}},
    )
    assert launchd_install.install(**inputs)["script_copies"] == {}
    assert copy.read_bytes() == b"old keg\n"


@pytest.mark.parametrize("name", ["fleet-watchdog.sh", "backup-daily.sh"])
def test_unrendered_payload_never_installed(inputs, monkeypatch, tmp_path, name):
    import shutil

    from brainlayer import launchd_consolidation, launchd_install

    templates = tmp_path / "payloads"
    shutil.copytree(inputs["templates"], templates)
    # The source-tree fixture keeps some payloads one directory above launchd.
    (templates / name).write_bytes(b"#!/bin/sh\necho __HOME__\n")
    inputs["templates"] = templates
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / name
    copy.write_bytes(b"existing\n")
    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    if name == "backup-daily.sh":
        with pytest.raises(ValueError, match="unrendered install placeholder"):
            launchd_install.install(**inputs)
    else:
        result = launchd_install.install(**inputs)
        assert result["script_copies"][name]["status"] == "refused"
    assert copy.read_bytes() == b"existing\n"


def test_refresh_runs_once_after_migration_returns(inputs, monkeypatch):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    old = b"old watchdog\n"
    copy.write_bytes(old)
    source = (inputs["templates"] / copy.name).read_bytes()
    calls = []
    refresh = launchd_install.refresh_script_copies

    def migrate(**kw):
        assert copy.read_bytes() == old
        assert "before_daemon_start" not in kw
        calls.append("migration returned")
        return {"phase": "migrated"}

    def after_migration(*args):
        assert calls == ["migration returned"]
        calls.append("refresh")
        return refresh(*args)

    monkeypatch.setattr(launchd_consolidation, "migrate", migrate)
    monkeypatch.setattr(launchd_install, "refresh_script_copies", after_migration)
    launchd_install.install(**inputs)
    assert copy.read_bytes() == source
    assert calls == ["migration returned", "refresh"]


@pytest.mark.parametrize("reentry", ["same", "upgrade", "reverted", "interrupted"])
def test_real_migration_reentry_refreshes(inputs, monkeypatch, reentry):
    from brainlayer import launchd_consolidation, launchd_install
    from tests.test_launchd_consolidation import Launchctl

    migrate = launchd_consolidation.migrate
    monkeypatch.setattr(
        launchd_consolidation,
        "migrate",
        lambda **kw: migrate(**kw, alive=lambda pid: False, verify=lambda: None),
    )
    runner = Launchctl()
    inputs["run"] = runner
    # This Mac has true under /usr/bin; match the existing installer/revert fixture.
    for path in (inputs["home"] / "Library/LaunchAgents").glob("*.plist"):
        path.write_bytes(path.read_bytes().replace(b"/bin/true", b"/usr/bin/true"))
    launchd_install.install(**inputs)
    copy = inputs["home"] / ".local/lib/brainlayer/fleet-watchdog.sh"
    copy.write_bytes(b"stale on reentry\n")
    if reentry != "same":
        inputs["keg"] = "keg2"
    if reentry == "reverted":
        launchd_consolidation.revert(
            inputs["home"],
            inputs["home"] / ".local/share/brainlayer/supervisor/migration.json",
            inputs["domain"],
            runner,
            alive=lambda pid: False,
        )
    elif reentry == "interrupted":
        journal = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
        previous = json.loads(journal.read_bytes())
        daemon = inputs["home"] / "Library/LaunchAgents/com.brainlayer.daemon.plist"
        journal.write_text(
            json.dumps(
                previous
                | dict(
                    phase="migrating",
                    requested_keg="keg2",
                    restart_preimage=previous,
                    restart_state={"loaded": True, "pid": 4242},
                    requested_daemon=daemon.read_bytes().hex(),
                )
            )
        )
        runner.loaded.remove("com.brainlayer.daemon")
    result = launchd_install.install(**inputs)
    assert result["phase"] == "migrated"
    assert result["keg"] == inputs["keg"]
    assert copy.read_bytes() == (inputs["templates"] / copy.name).read_bytes()
    assert result["script_copies"][copy.name]["status"] == "refreshed"


def test_receipt_read_access_time_does_not_refuse_refresh(inputs, monkeypatch):
    from brainlayer import script_copy_refresh

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    original = script_copy_refresh._snapshot
    receipt = lib / "script-copy-refresh.json"
    receipt.write_text("{}")
    reads = 0

    def snapshot(directory, name):
        nonlocal reads
        info, raw = original(directory, name)
        if name == "script-copy-refresh.json":
            values = list(info)
            reads += 1
            values[7] += reads * 10  # Reading may change atime, not identity or content.
            info = os.stat_result(values)
        return info, raw

    monkeypatch.setattr(script_copy_refresh, "_snapshot", snapshot)
    result = script_copy_refresh.refresh_script_copies(lib, inputs["templates"])
    assert json.loads(receipt.read_text()) == result
    assert reads == 2
