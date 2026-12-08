"""Public identity and the registry's executable selection must survive releases."""

import json
import plistlib
import runpy
import shutil
import tomllib
from pathlib import Path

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
    # Runtime flags precede the registry-supplied identifier/version; package arguments follow it.
    assert package["runtimeHint"] == "uvx"
    assert package["runtimeArguments"] == [{"type": "named", "name": "--from"}]
    assert package["packageArguments"] == [{"type": "positional", "value": "brainlayer-mcp-stdio-bridge"}]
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
    assert manifest["packages"][0]["packageArguments"][0]["value"] == "brainlayer-mcp-stdio-bridge"
