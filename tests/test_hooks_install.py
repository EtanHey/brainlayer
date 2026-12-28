"""Exercise the registered installer without touching a checkout or packaged hook."""

import stat
import subprocess

import pytest
from typer.testing import CliRunner


@pytest.fixture
def hook_paths(tmp_path, monkeypatch):
    from brainlayer import cli

    repo = tmp_path / "repo"
    target = repo / ".git" / "hooks" / "post-commit"
    target.parent.mkdir(parents=True)
    source = tmp_path / "pkg" / "hooks" / "post-commit.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture")
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "pkg/src/brainlayer/cli/__init__.py"))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: bytes(repo))
    monkeypatch.chdir(repo)
    return source, target, target.with_suffix(".bak")


def install():
    from brainlayer import cli

    return CliRunner().invoke(cli.app, ["hooks", "install"])


def hook_state(path):
    info = path.lstat()
    content = path.readlink() if path.is_symlink() else path.read_bytes()
    return info.st_ino, info.st_mode, info.st_mtime_ns, info.st_ctime_ns, content


def test_install_twice_preserves_original_hook(hook_paths):
    source, target, backup = hook_paths
    target.write_bytes(b"original")
    target.chmod(0o751)
    assert install().exit_code == 0
    assert target.is_symlink() and target.resolve() == source.resolve()
    assert stat.S_IMODE(source.stat().st_mode) == 0o755
    before = hook_state(target), hook_state(source)
    assert install().exit_code == 0
    assert backup.read_bytes() == b"original"
    assert stat.S_IMODE(backup.stat().st_mode) == 0o751
    assert (hook_state(target), hook_state(source)) == before


@pytest.mark.parametrize("dangling_target", [True, False])
@pytest.mark.parametrize("dangling_backup", [True, False])
def test_hook_backup_conflict_leaves_both_entries_alone(hook_paths, dangling_target, dangling_backup):
    source, target, backup = hook_paths
    if dangling_target:
        target.symlink_to("missing-target")
    else:
        target.write_bytes(b"custom")
    if dangling_backup:
        backup.symlink_to("missing-backup")
    else:
        backup.write_bytes(b"previous")
    before = hook_state(target), hook_state(backup), hook_state(source)
    result = install()
    assert result.exit_code == 1
    assert "post-commit.bak" in result.output
    assert (hook_state(target), hook_state(backup), hook_state(source)) == before


def test_install_without_previous_hook(hook_paths):
    source, target, backup = hook_paths
    assert install().exit_code == 0
    assert target.is_symlink() and target.resolve() == source.resolve()
    assert not backup.exists() and not backup.is_symlink()


def test_install_preserves_dangling_hook_as_link(hook_paths):
    source, target, backup = hook_paths
    target.symlink_to("missing-target")
    assert install().exit_code == 0
    assert backup.is_symlink() and str(backup.readlink()) == "missing-target"
    assert target.is_symlink() and target.resolve() == source.resolve()


def test_repeat_install_restores_a_lost_execute_bit(hook_paths):
    source, _, _ = hook_paths
    assert install().exit_code == 0
    source.chmod(0o644)
    assert install().exit_code == 0
    assert stat.S_IMODE(source.stat().st_mode) == 0o755


def test_conflict_says_what_each_entry_is(hook_paths):
    _, target, backup = hook_paths
    target.symlink_to("other-checkout")
    backup.write_bytes(b"original")
    output = " ".join(install().output.split())
    assert "post-commit is a link to other-checkout." in output
    assert "post-commit.bak is most likely the hook an earlier install saved." in output


def test_failed_last_step_says_where_the_hook_is(hook_paths, monkeypatch):
    _, target, backup = hook_paths
    target.write_bytes(b"original")

    def refuse(self, *args, **kwargs):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(type(target), "symlink_to", refuse)
    result = install()
    assert result.exit_code == 1
    assert "Your hook is saved as post-commit.bak." in " ".join(result.output.split())
    assert backup.read_bytes() == b"original" and not target.exists()
