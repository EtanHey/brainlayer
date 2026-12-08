"""Public identity and the registry's executable selection must survive releases."""

import json
import plistlib
import re
import runpy
import shutil
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]


def test_registry_identity_and_bridge_entrypoint():
    manifest = json.loads((ROOT / "server.json").read_text())
    assert 0 < len(manifest["description"]) <= 100
    assert manifest["icons"] == [
        {
            "src": "https://brainlayer.etanheyman.com/logos/brainlayer.svg",
            "mimeType": "image/svg+xml",
            "sizes": ["any"],
        }
    ]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["readme"] == "README.md"
    assert f"mcp-name: {manifest['name']}" in (ROOT / project["readme"]).read_text()
    package = manifest["packages"][0]
    # The package's own console script receives fixed positional package arguments.
    assert package["runtimeHint"] == "uvx"
    assert not package.get("runtimeArguments")
    assert package["packageArguments"] == [{"type": "positional", "value": "mcp-stdio-bridge"}]
    assert project["scripts"]["brainlayer"] == "brainlayer.cli:app"
    assert project["scripts"]["brainlayer-mcp-stdio-bridge"] == "brainlayer.mcp_stdio_bridge:main"


def test_release_bump_updates_manifest_and_bundle(tmp_path):
    for name in ("pyproject.toml", "src/brainlayer/__init__.py", "brain-bar/bundle/Info.plist", "server.json"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    bump = runpy.run_path(str(ROOT / "scripts/bump_release_version.py"))["bump"]
    bump(tmp_path, "1.6.27")
    assert tomllib.loads((tmp_path / "pyproject.toml").read_text())["project"]["version"] == "1.6.27"
    assert runpy.run_path(str(tmp_path / "src/brainlayer/__init__.py"))["__version__"] == "1.6.27"
    with (tmp_path / "brain-bar/bundle/Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    for key in ("CFBundleShortVersionString", "CFBundleVersion", "BrainLayerReleaseVersion"):
        assert info[key] == "1.6.27"
    manifest = json.loads((tmp_path / "server.json").read_text())
    assert manifest["version"] == "1.6.27"
    assert all(package["version"] == "1.6.27" for package in manifest["packages"])
    assert manifest["packages"][0]["packageArguments"][0]["value"] == "mcp-stdio-bridge"


def test_registry_named_arguments_have_explicit_values():
    manifest = json.loads((ROOT / "server.json").read_text())

    def check_arguments(value):
        if isinstance(value, dict):
            if value.get("type") == "named":
                assert value.get("value"), f"Named argument {value['name']} must have an explicit value"
            for child in value.values():
                check_arguments(child)
        elif isinstance(value, list):
            for child in value:
                check_arguments(child)

    check_arguments(manifest)


@pytest.mark.parametrize("exit_code", [0, 23])
def test_cli_mcp_stdio_bridge_delegates_without_stdout_noise(monkeypatch, exit_code):
    from brainlayer import cli, mcp_stdio_bridge

    request = '{"jsonrpc":"2.0","id":1,"method":"initialize"}\n'
    response = '{"jsonrpc":"2.0","id":1,"result":{}}\n'
    calls = []

    def bridge_main():
        calls.append(sys.stdin.read())
        sys.stdout.write(response)
        raise SystemExit(exit_code)

    monkeypatch.setattr(mcp_stdio_bridge, "main", bridge_main)
    result = CliRunner().invoke(cli.app, ["mcp-stdio-bridge"], input=request)
    assert calls == [request]
    assert result.exit_code == exit_code
    assert result.stdout == response


def test_router_description_matches_registry():
    router = (ROOT / "brain-bar/Sources/BrainBar/MCPRouter.swift").read_text()
    server_info = router.split('"serverInfo": [', 1)[1]
    literal = re.search(r'"description": ("(?:[^"\\]|\\.)*")', server_info)
    assert literal is not None, "Initialize must advertise a description string literal"
    manifest = json.loads((ROOT / "server.json").read_text())
    assert json.loads(literal.group(1)) == manifest["description"]
