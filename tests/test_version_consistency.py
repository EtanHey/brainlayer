"""BrainBar release metadata consistency guard."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "brainlayer-version-check.sh"


# Every subprocess in this file goes through this one env. Two prefixes have to go:
# GIT_* because an inherited GIT_DIR/GIT_WORK_TREE OVERRIDES `-C`, so the fixture repos would
# answer for the real checkout; and BRAINLAYER_VERSION_CHECK_* because those are the script's own
# knobs and a release operator really does export them. With the lag reason inherited, the script
# allowed the lag and returned 0, so the two "fails without a reason" tests below went RED for an
# unrelated change. Scrub the whole prefix, not just the one variable that bit us: REPO_ROOT,
# TAP_ROOT and GIT_TAG would steer these fixtures elsewhere exactly the same way. A test that
# WANTS a knob passes it explicitly through `extra_env` / `git_tag`, which override this base.
_SCRUBBED_ENV_PREFIXES = ("GIT_", "BRAINLAYER_VERSION_CHECK_")


def _script_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith(_SCRUBBED_ENV_PREFIXES)}


def _copy_version_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    fixture_root = tmp_path / "brainlayer"
    tap_root = tmp_path / "homebrew-layers"
    package_version = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    for rel_path in (
        "pyproject.toml",
        "src/brainlayer/__init__.py",
        "server.json",
        "brain-bar/bundle/Info.plist",
    ):
        source = REPO_ROOT / rel_path
        target = fixture_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    cask_target = tap_root / "Casks" / "brainbar.rb"
    cask_target.parent.mkdir(parents=True, exist_ok=True)
    cask_target.write_text(
        f"""cask "brainbar" do
  version "{package_version}"
  sha256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

  url "https://example.invalid/BrainBar.zip"
  name "BrainBar"
  app "BrainBar.app"
end
""",
        encoding="utf-8",
    )
    (tap_root / "Formula").mkdir()
    _write_formula(tap_root, package_version)
    return fixture_root, tap_root, package_version


def _write_formula(tap_root: Path, version: str) -> None:
    (tap_root / "Formula/brainlayer.rb").write_text(
        f'class Brainlayer < Formula\n  url "https://example.invalid/brainlayer-{version}.tar.gz"\nend\n'
    )


def _run(
    fixture_root: Path,
    tap_root: Path,
    *,
    args: tuple[str, ...] = (),
    git_tag: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **_script_env(),
        "BRAINLAYER_VERSION_CHECK_REPO_ROOT": str(fixture_root),
        "BRAINLAYER_VERSION_CHECK_TAP_ROOT": str(tap_root),
        **(extra_env or {}),
    }
    if git_tag is not None:
        env["BRAINLAYER_VERSION_CHECK_GIT_TAG"] = git_tag
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=30)


def _write_cask_version(tap_root: Path, version: str) -> None:
    cask = tap_root / "Casks" / "brainbar.rb"
    cask.write_text(
        re.sub(r'version "[^"]+"', f'version "{version}"', cask.read_text(encoding="utf-8"), count=1),
        encoding="utf-8",
    )


def _repo_git_env() -> dict[str, str]:
    git_dir = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-dir"],
        text=True,
        env=_script_env(),
    ).strip()
    git_dir_path = Path(git_dir)
    if not git_dir_path.is_absolute():
        git_dir_path = REPO_ROOT / git_dir_path
    return {
        "GIT_DIR": str(git_dir_path),
        "GIT_WORK_TREE": str(REPO_ROOT),
        "GIT_INDEX_FILE": str(git_dir_path / "index"),
        "GIT_PREFIX": "hooks/",
        "GIT_CONFIG_COUNT": "1",
    }


def _init_git_repo(path: Path, tag: str) -> None:
    env = _script_env()
    subprocess.run(["git", "-C", str(path), "init"], check=True, capture_output=True, text=True, env=env)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, capture_output=True, text=True, env=env)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=BrainLayer Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    subprocess.run(["git", "-C", str(path), "tag", tag], check=True, capture_output=True, text=True, env=env)


def test_version_check_passes_when_release_metadata_matches(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 0, result.stderr
    assert f"PASS: BrainLayer/BrainBar {package_version} release metadata is consistent" in result.stdout


def test_version_check_accepts_four_part_interim_with_three_part_bundle_short_version(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    interim_version = f"{package_version}.1"
    for relative_path in ("pyproject.toml", "src/brainlayer/__init__.py", "server.json"):
        path = fixture_root / relative_path
        path.write_text(path.read_text(encoding="utf-8").replace(package_version, interim_version), encoding="utf-8")
    plist = fixture_root / "brain-bar" / "bundle" / "Info.plist"
    plist.write_text(
        plist.read_text(encoding="utf-8").replace(
            f"<key>BrainLayerReleaseVersion</key>\n    <string>{package_version}</string>",
            f"<key>BrainLayerReleaseVersion</key>\n    <string>{interim_version}</string>",
        ),
        encoding="utf-8",
    )
    cask = tap_root / "Casks" / "brainbar.rb"
    cask.write_text(cask.read_text(encoding="utf-8").replace(package_version, interim_version), encoding="utf-8")

    _write_formula(tap_root, interim_version)
    result = _run(fixture_root, tap_root, git_tag=f"v{interim_version}")

    assert result.returncode == 0, result.stderr
    assert f"PASS: BrainLayer/BrainBar {interim_version} release metadata is consistent" in result.stdout


def test_version_check_fails_loudly_when_cask_version_drifts(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    cask = tap_root / "Casks" / "brainbar.rb"
    cask.write_text(cask.read_text(encoding="utf-8").replace(package_version, "0.0.0", 1), encoding="utf-8")

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 1
    assert f"Casks/brainbar.rb version is '0.0.0', expected '{package_version}'" in result.stderr


def test_version_check_allows_lagging_cask_with_a_stated_reason(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    _write_cask_version(tap_root, "1.5.9")

    result = _run(
        fixture_root,
        tap_root,
        git_tag=f"v{package_version}",
        extra_env={"BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON": f"no BrainBar release for {package_version}"},
    )

    assert result.returncode == 0, result.stderr
    assert (
        f"WARN: Casks/brainbar.rb is 1.5.9 (package {package_version}) "
        f"— allowed: no BrainBar release for {package_version}" in result.stdout
    )
    assert (
        f"PASS: BrainLayer/BrainBar {package_version} release metadata is consistent "
        f"(cask 1.5.9 lag allowed: no BrainBar release for {package_version})" in result.stdout
    )


def test_version_check_still_fails_for_a_lagging_cask_without_a_reason(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    _write_cask_version(tap_root, "1.5.9")

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 1
    assert f"Casks/brainbar.rb version is '1.5.9', expected '{package_version}'" in result.stderr
    assert "WARN" not in result.stdout


def test_version_check_fails_when_cask_is_ahead_even_with_a_reason(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    _write_cask_version(tap_root, "99.0.0")

    result = _run(
        fixture_root,
        tap_root,
        git_tag=f"v{package_version}",
        extra_env={"BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON": f"no BrainBar release for {package_version}"},
    )

    assert result.returncode == 1
    assert f"Casks/brainbar.rb version is '99.0.0', expected '{package_version}'" in result.stderr
    assert "WARN" not in result.stdout


def test_version_check_fails_for_an_uncomparable_cask_version_even_with_a_reason(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    _write_cask_version(tap_root, "1.5.9-beta")

    result = _run(
        fixture_root,
        tap_root,
        git_tag=f"v{package_version}",
        extra_env={"BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON": f"no BrainBar release for {package_version}"},
    )

    assert result.returncode == 1
    assert f"Casks/brainbar.rb version is '1.5.9-beta', expected '{package_version}'" in result.stderr


def test_version_check_fails_loudly_when_checked_in_info_plist_drifts(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    plist = fixture_root / "brain-bar" / "bundle" / "Info.plist"
    plist.write_text(
        plist.read_text(encoding="utf-8").replace(
            f"<key>CFBundleShortVersionString</key>\n    <string>{package_version}</string>",
            "<key>CFBundleShortVersionString</key>\n    <string>0.0.0</string>",
        ),
        encoding="utf-8",
    )

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 1
    assert f"Info.plist CFBundleShortVersionString is '0.0.0', expected '{package_version}'" in result.stderr


def test_version_check_fails_loudly_when_server_manifest_drifts(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    server_path = fixture_root / "server.json"
    server = json.loads(server_path.read_text(encoding="utf-8"))
    server["packages"][0]["version"] = "0.0.0"
    server_path.write_text(json.dumps(server), encoding="utf-8")

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 1
    assert f"server.json packages[0].version is '0.0.0', expected '{package_version}'" in result.stderr


def test_version_check_fails_loudly_when_latest_git_tag_drifts(tmp_path: Path) -> None:
    fixture_root, tap_root, _package_version = _copy_version_fixture(tmp_path)

    result = _run(fixture_root, tap_root, git_tag="v0.0.0")

    assert result.returncode == 1
    assert "latest git tag is 'v0.0.0'" in result.stderr


def test_version_check_reports_controlled_error_outside_git_checkout(
    outside_repo_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_root, tap_root, _package_version = _copy_version_fixture(outside_repo_dir)
    repo_git_path = REPO_ROOT / ".git"
    if repo_git_path.is_file():
        git_dir = repo_git_path.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
    else:
        git_dir = str(repo_git_path)
    if not Path(git_dir).is_absolute():
        git_dir = str(repo_git_path.parent / git_dir)
    monkeypatch.setenv("GIT_DIR", git_dir)
    monkeypatch.setenv("GIT_WORK_TREE", str(REPO_ROOT))

    result = _run(fixture_root, tap_root)

    assert result.returncode == 1
    assert "latest git tag could not be determined" in result.stderr
    assert "fatal:" not in result.stderr


def test_version_check_ignores_parent_git_env_outside_git_checkout(outside_repo_dir: Path) -> None:
    fixture_root, tap_root, _package_version = _copy_version_fixture(outside_repo_dir)

    result = _run(fixture_root, tap_root, extra_env=_repo_git_env())

    assert result.returncode == 1
    assert "latest git tag could not be determined" in result.stderr
    assert "fatal:" not in result.stderr


def test_version_check_ignores_parent_git_env_inside_valid_checkout(tmp_path: Path) -> None:
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    _init_git_repo(fixture_root, f"v{package_version}")

    result = _run(fixture_root, tap_root, extra_env=_repo_git_env())

    assert result.returncode == 0, result.stderr
    assert f"PASS: BrainLayer/BrainBar {package_version} release metadata is consistent" in result.stdout


def test_version_check_scrubs_all_git_local_env_vars_declared_by_git() -> None:
    git_local_vars = subprocess.check_output(
        ["git", "rev-parse", "--local-env-vars"],
        text=True,
        env=_script_env(),
    ).splitlines()
    script = SCRIPT.read_text(encoding="utf-8")

    missing = [name for name in git_local_vars if name not in script]
    assert missing == []


def test_version_check_ignores_an_inherited_cask_lag_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A release operator exports the lag reason; pytest must not inherit it.

    `BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON` is a real operator export -- they need it for the
    release check. With the subprocess env inherited, pre-push -> pytest -> the script saw that
    reason, allowed the lag, returned 0, and this file's two "fails without a reason" tests went
    RED for a change that had nothing to do with them.
    """
    fixture_root, tap_root, package_version = _copy_version_fixture(tmp_path)
    monkeypatch.setenv("BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON", f"no BrainBar release for {package_version}")
    _write_cask_version(tap_root, "1.5.9")

    result = _run(fixture_root, tap_root, git_tag=f"v{package_version}")

    assert result.returncode == 1
    assert f"Casks/brainbar.rb version is '1.5.9', expected '{package_version}'" in result.stderr
    assert "WARN" not in result.stdout


def test_script_env_scrubs_every_version_check_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scrub is by prefix, not by one named variable.

    Every knob the script reads is `BRAINLAYER_VERSION_CHECK_*`, and any of them exported in an
    operator's shell would steer these fixtures somewhere else. Scrubbing only the lag reason
    would leave REPO_ROOT/TAP_ROOT/GIT_TAG as the next non-hermetic-env failure.
    """
    monkeypatch.setenv("BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON", "x")
    monkeypatch.setenv("BRAINLAYER_VERSION_CHECK_REPO_ROOT", "/nonexistent")
    monkeypatch.setenv("BRAINLAYER_VERSION_CHECK_TAP_ROOT", "/nonexistent")
    monkeypatch.setenv("BRAINLAYER_VERSION_CHECK_GIT_TAG", "v0.0.0")
    monkeypatch.setenv("GIT_DIR", "/nonexistent/.git")

    leaked = [name for name in _script_env() if name.startswith(("GIT_", "BRAINLAYER_VERSION_CHECK_"))]

    assert leaked == []


def test_installed_mode_ignores_stale_sibling_checkout_and_git_tag(tmp_path):
    import plistlib

    fixture, stale_tap, version = _copy_version_fixture(tmp_path)
    installed_tap = tmp_path / "installed-tap"
    (installed_tap / "Casks").mkdir(parents=True)
    # A tap AHEAD of this Mac means an update is available; installed mode must not consult it.
    (installed_tap / "Casks/brainbar.rb").write_text('cask "brainbar" do\n  version "99.0.0"\nend\n')
    (stale_tap / "Casks/brainbar.rb").write_text('version "0.0.1"\n')
    app = tmp_path / "Info.plist"
    app.write_bytes(plistlib.dumps({"BrainLayerReleaseVersion": version}))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    brew = bin_dir / "brew"
    brew.write_text(
        f'#!/bin/sh\n[ "$1" = "--repo" ] && [ "$2" = "etanhey/layers" ] || exit 2\nprintf "%s\\n" "{installed_tap}"\n'
    )
    brew.chmod(0o755)
    env = _script_env()
    env.update(
        PATH=f"{bin_dir}:{env['PATH']}",
        BRAINLAYER_VERSION_CHECK_REPO_ROOT=str(fixture),
        BRAINLAYER_VERSION_CHECK_TAP_ROOT=str(stale_tap),
        BRAINLAYER_VERSION_CHECK_GIT_TAG="v0.0.1",
    )
    result = subprocess.run(
        ["bash", str(SCRIPT), "--installed", version, str(app)], env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    app.write_bytes(plistlib.dumps({"BrainLayerReleaseVersion": "0.0.1"}))
    result = subprocess.run(
        ["bash", str(SCRIPT), "--installed", version, str(app)], env=env, text=True, capture_output=True
    )
    assert result.returncode == 1
    assert "BrainBar=0.0.1" in result.stderr


@pytest.mark.parametrize("lag", [False, True])
@pytest.mark.parametrize("actual", ["0.0.1", "99.0.0", "missing", "unreadable", "unresolved"])
def test_formula_required_even_with_cask_allowance(tmp_path, actual, lag):
    root, tap, version = _copy_version_fixture(tmp_path)
    formula = tap / "Formula/brainlayer.rb"
    if actual == "missing":
        formula.unlink()
    elif actual == "unreadable":
        formula.write_bytes(b"\xff")
    elif actual == "unresolved":
        formula.write_text(f'class Brainlayer < Formula\n  resource "other" do\n    version "{version}"\n  end\nend\n')
    else:
        _write_formula(tap, actual)
    env = {}
    if lag:
        _write_cask_version(tap, "0.0.1")
        env["BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON"] = f"no BrainBar release for {version}"
    result = _run(root, tap, git_tag=f"v{version}", extra_env=env)
    assert result.returncode == 1
    assert f"Formula/brainlayer.rb version is '{actual}', expected '{version}'" in result.stderr


@pytest.mark.parametrize("reason", ["because", "no BrainBar release for 0.0.1", "no BrainBar release for {version} "])
def test_lag_requires_exact_reason(tmp_path, reason):
    root, tap, version = _copy_version_fixture(tmp_path)
    _write_cask_version(tap, "0.0.1")
    result = _run(
        root,
        tap,
        git_tag=f"v{version}",
        extra_env={"BRAINLAYER_VERSION_CHECK_CASK_LAG_REASON": reason.format(version=version)},
    )
    assert result.returncode == 1
    assert f"no BrainBar release for {version}" in result.stderr


def test_stable_version_stanza_overrides_url(tmp_path):
    root, tap, version = _copy_version_fixture(tmp_path)
    formula = tap / "Formula/brainlayer.rb"
    formula.write_text(
        'class Brainlayer < Formula\n  stable do\n    url "https://example.invalid/latest"\n'
        f'    version "{version}"\n  end\nend\n'
    )
    assert _run(root, tap, git_tag=f"v{version}").returncode == 0
    _write_formula(tap, version)
    formula.write_text(formula.read_text().replace("\nend", '\n  version "0.0.1"\nend'))
    assert _run(root, tap, git_tag=f"v{version}").returncode == 1


@pytest.mark.parametrize("actual", ["0.0.1", "99.0.0", "unknown"])
def test_before_tap_update_only_allows_older_formula(tmp_path, actual):
    root, tap, version = _copy_version_fixture(tmp_path)
    _write_formula(tap, actual)
    result = _run(root, tap, git_tag=f"v{version}", args=("--before-tap-update",))
    if actual == "0.0.1":
        assert result.returncode == 0
        assert "PASS: --before-tap-update only" in result.stdout
        assert "WARN" in result.stdout
    else:
        assert result.returncode == 1


@pytest.mark.parametrize("cask", ["0.0.1", "99.0.0"])
def test_before_tap_update_allows_formula_and_cask_to_be_older(tmp_path, cask):
    # The app is built from the tag, so both tap files are still old in every normal release.
    root, tap, version = _copy_version_fixture(tmp_path)
    _write_formula(tap, "0.0.1")
    _write_cask_version(tap, cask)
    assert _run(root, tap, git_tag=f"v{version}").returncode == 1
    result = _run(root, tap, git_tag=f"v{version}", args=("--before-tap-update",))
    if cask == "0.0.1":
        assert result.returncode == 0
        assert result.stdout.count("WARN") == 2
    else:
        assert result.returncode == 1
        assert f"Casks/brainbar.rb version is '{cask}'" in result.stderr


def test_commented_formula_line_does_not_count(tmp_path):
    root, tap, version = _copy_version_fixture(tmp_path)
    _write_formula(tap, "0.0.1")
    formula = tap / "Formula/brainlayer.rb"
    good = f'  # url "https://example.invalid/brainlayer-{version}.tar.gz"\n'
    formula.write_text(formula.read_text().replace("  url", good + "  url", 1))
    assert _run(root, tap, git_tag=f"v{version}").returncode == 1
