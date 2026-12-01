"""Render-only owner-installer contract; no launchctl or installed paths."""

import plistlib
import shutil

import pytest

from tests import test_consolidation_plan, test_launchd_install

setup = test_consolidation_plan.setup
inputs = test_launchd_install.inputs


@pytest.mark.parametrize("label", ["com.brainlayer.daemon", "com.brainlayer.maintenance"])
@pytest.mark.parametrize("mode", ["present", "absent", "failure", "invalid", "wrong-type", "truncated-xml"])
def test_consolidated_job_app_render(inputs, monkeypatch, capsys, label, mode):
    from brainlayer.consolidation_plan import rendered_launchers

    home = inputs["home"]
    root = home / "golems with spaces"
    monkeypatch.setenv("GOLEMS_ROOT", str(root))
    monkeypatch.setenv("NODE_BIN", shutil.which("node"))
    helper = root / "launchd/job-app-program.mjs"
    if mode != "absent":
        helper.parent.mkdir(parents=True)
        helper.write_text(
            """import fs from 'node:fs';
const [file, flag, owner] = process.argv.slice(2);
if (flag !== '--owner' || owner !== 'brainlayer') process.exit(9);
let text = fs.readFileSync(file, 'utf8');
const label = text.match(/<key>Label<\\/key>\\s*<string>([^<]+)/)[1];
text = text.replace(/(<key>ProgramArguments<\\/key>\\s*<array>\\s*<string>)[^<]+/,
  '$1/synthetic/Named Job.app/Contents/MacOS/JobLauncher');
text = text.replace(/(<key>AssociatedBundleIdentifiers<\\/key>\\s*<array>)/,
  '$1<string>' + label + '.app</string>');
// Existing associations must stay in their original order.
text = text.replace('<string>' + label + '.app</string>', '')
  .replace('<string>com.brainlayer.brainbar</string>',
    '<string>com.brainlayer.brainbar</string><string>' + label + '.app</string>');
fs.writeFileSync(file, text);
"""
            + ("process.exit(1);" if mode == "failure" else "")
            + ("fs.writeFileSync(file, 'not a plist');" if mode == "invalid" else "")
            + ("fs.writeFileSync(file, '<plist><dict>');" if mode == "truncated-xml" else "")
            + (
                "fs.writeFileSync(file, text.replace('<string>/synthetic/Named Job.app/Contents/MacOS/JobLauncher</string>', '<integer>42</integer>'));"
                if mode == "wrong-type"
                else ""
            )
        )
    args = (inputs["templates"], home, inputs["python"], inputs["env_file"])
    before = rendered_launchers(*args)[label]
    rendered = rendered_launchers(*args, job_apps=True)[label]
    if mode == "present":
        expected = plistlib.loads(before)
        expected["ProgramArguments"][0] = "/synthetic/Named Job.app/Contents/MacOS/JobLauncher"
        expected["AssociatedBundleIdentifiers"].append(f"{label}.app")
        assert plistlib.loads(rendered) == expected
        assert not capsys.readouterr().err
    else:
        assert rendered == before
        assert capsys.readouterr().err.count(f"WARNING: {label}:") == 1
    assert not list(home.glob(".job-app-render-*"))
