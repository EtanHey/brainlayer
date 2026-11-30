from __future__ import annotations

import tomllib
from pathlib import Path

import tests.conftest as test_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_declares_pure_engine_package_boundary() -> None:
    payload = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    wheel_config = payload["tool"]["hatch"]["build"]["targets"]["wheel"]
    sdist_config = payload["tool"]["hatch"]["build"]["targets"]["sdist"]

    assert payload["project"]["name"] == "brainlayer"
    assert payload["project"]["scripts"] == {
        "brainlayer": "brainlayer.cli:app",
        "brainlayer-mcp-stdio-bridge": "brainlayer.mcp_stdio_bridge:main",
        "brainlayer-scrub": "brainlayer.scrub_cli:main",
    }
    assert wheel_config["packages"] == ["src/brainlayer"]
    assert "src/brainlayer/cli" not in wheel_config.get("exclude", [])
    assert "src/brainlayer/cli_new.py" not in wheel_config.get("exclude", [])
    assert wheel_config["force-include"]["scripts/launchd"] == "brainlayer/launchd"
    assert (
        wheel_config["force-include"]["scripts/hotlane_brainbar_daemon.py"]
        == "brainlayer/launchd/hotlane_brainbar_daemon.py"
    )
    assert wheel_config["force-include"]["scripts/tier0-watchdog.sh"] == "brainlayer/launchd/tier0-watchdog.sh"
    assert "src/brainlayer/dashboard" in wheel_config["exclude"]
    assert sdist_config["only-include"] == [
        "src/brainlayer",
        "scripts/launchd",
        "scripts/hotlane_brainbar_daemon.py",
        "scripts/tier0-watchdog.sh",
        "scripts/brainbar-update.sh",
        # The wheel force-includes this script, so the sdist must carry its source too.
        "scripts/release-verify-signatures.sh",
        "scripts/brainlayer-version-check.sh",
        "README.md",
        "LICENSE",
        "server.json",
    ]
    assert "src/brainlayer/cli/**" not in sdist_config.get("exclude", [])
    assert "src/brainlayer/cli_new.py" not in sdist_config.get("exclude", [])
    assert "src/brainlayer/dashboard/**" in sdist_config["exclude"]
    assert "docs.local/**" in sdist_config["exclude"]
    assert "brain-bar/docs.local/**" in sdist_config["exclude"]


def test_engine_suite_selection_is_explicit_and_excludes_root_surfaces() -> None:
    assert test_config.ENGINE_TEST_MARK == "engine"
    assert "tests/test_vector_store.py" in test_config.ENGINE_TEST_FILES
    assert "tests/test_search_quality.py" in test_config.ENGINE_TEST_FILES
    assert "tests/test_hybrid_helper_contract.py" in test_config.ENGINE_TEST_FILES

    assert "tests/test_cli_direct_sqlite.py" not in test_config.ENGINE_TEST_FILES
    assert "tests/test_cli_enrich.py" not in test_config.ENGINE_TEST_FILES
    assert "tests/test_dashboard.py" not in test_config.ENGINE_TEST_FILES
    assert "tests/test_brainbar_build_app_guards.py" not in test_config.ENGINE_TEST_FILES
    assert "tests/test_launchd_hygiene.py" not in test_config.ENGINE_TEST_FILES
