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

        def foreign(fd):
            info = original(fd)
            if info.st_ino == copy.lstat().st_ino:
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
    for name in sources:
        (lib / name).write_bytes(b"old script\n")
        (lib / name).chmod(0o750)
    result = launchd_install.install(**inputs)
    for name, source in sources.items():
        assert (lib / name).read_bytes() == source.read_bytes()
        assert stat.S_IMODE((lib / name).stat().st_mode) == 0o750
        assert result["script_copies"][name]["status"] == "refreshed"


def test_linked_receipt_is_refused_before_refresh(inputs, monkeypatch):
    from brainlayer import launchd_consolidation, launchd_install

    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"old script\n")
    (lib / "script-copy-refresh.json").symlink_to(copy)
    with pytest.raises(OSError):
        launchd_install.install(**inputs)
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
def test_replayed_consolidation_never_refreshes(inputs, monkeypatch, capsys, phase):
    from brainlayer import launchd_consolidation, launchd_install

    lib = inputs["home"] / ".local/lib/brainlayer"
    lib.mkdir(parents=True)
    copy = lib / "fleet-watchdog.sh"
    copy.write_bytes(b"legacy watchdog\n")
    receipt = inputs["home"] / ".local/share/brainlayer/supervisor/migration.json"
    receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # migration custody requires an owner-only control dir
    receipt.write_text(json.dumps({"phase": phase, "keg": inputs["keg"]}))
    monkeypatch.setattr(launchd_consolidation, "migrate", lambda **kw: {"phase": "migrated"})
    assert launchd_install.install(**inputs)["script_copies"] == {}
    assert copy.read_bytes() == b"legacy watchdog\n"
    assert not (lib / "script-copy-refresh.json").exists()
    assert capsys.readouterr().out == ""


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
