"""Acceptance checks use synthetic credentials and a fake home only."""

import hashlib
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

VALUE = "figd_" + "q7Jm2Wz9r4Ht8Kv3Nc6Bx1Dy5Lp0Sa"
SPECIAL = "demo" + "aZ9/+_bK2" * 4 + "="
ROOT = os.environ.get("BRAINLAYER_SCRUB_TEST_SOURCE", str(Path(__file__).resolve().parents[1] / "src"))


def env_for(home):
    return {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": ROOT,
        "BRAINLAYER_SCRUB_INDEX": str(home / "index.json"),
        "BRAINLAYER_SCRUB_PROJECT_ROOTS": str(home / "projects"),
    }


def cli(home, *args, data=b""):
    return subprocess.run(
        [sys.executable, "-m", "brainlayer.scrub_cli", *args],
        input=data,
        capture_output=True,
        env=env_for(home),
        timeout=15,
    )


def build(home, value=VALUE):
    source = home / "synthetic.env"
    source.write_text(f'export API_TOKEN="{value}"\nSHORT_TOKEN=short\nDISPLAY_NAME={value}\n')
    result = cli(home, "--index", "--source", str(source))
    assert result.returncode == 0, result.stderr
    return result


def test_known_only_and_embedded(tmp_path):
    build(tmp_path)
    from brainlayer.pipeline.secret_scrub import redact_known_values

    index = [
        {
            "sha256": hashlib.sha256(VALUE.encode()).hexdigest(),
            "length": len(VALUE),
            "anchor": VALUE[:4],
            "source": "synthetic.env:API_TOKEN",
        }
    ]
    assert redact_known_values(VALUE, [])[0] == VALUE
    assert redact_known_values(VALUE, index) == ("[REDACTED:known]", 1)
    for value in (VALUE, SPECIAL):
        build(tmp_path, value)
        for form in (f"KEY={value}", f'"X-Token": "{value}"', f"--access-token {value}", f"?key={value}&x=1"):
            result = cli(tmp_path, data=form.encode())
            assert result.returncode == 0
            assert value.encode() not in result.stdout
            assert b"[REDACTED:" in result.stdout


def test_index_private_and_output_safe(tmp_path):
    result = build(tmp_path)
    raw = (tmp_path / "index.json").read_bytes()
    assert VALUE.encode() not in raw
    assert (tmp_path / "index.json").stat().st_mode & 0o777 == 0o600
    assert b"API_TOKEN" in result.stdout
    assert VALUE.encode() not in result.stdout + result.stderr
    assert VALUE[:4].encode() not in result.stdout + result.stderr
    entries = json.loads(raw)
    assert len(entries) == 1
    assert set(entries[0]) == {"sha256", "length", "anchor", "source"}


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_corrupt_and_strict(tmp_path, corrupt):
    if corrupt:
        (tmp_path / "index.json").write_text("{bad")
    result = cli(tmp_path, data=("sbp_" + "a" * 40 + "\n").encode() * 2)
    assert result.returncode == 0
    assert result.stdout.count(b"[REDACTED:supabase]") == 2
    assert result.stderr.count(b"brainlayer-scrub --index") == 1
    strict = cli(tmp_path, "--strict", data=VALUE.encode())
    assert strict.returncode == 78
    assert strict.stdout == b""


def test_streaming_and_invalid_utf8(tmp_path):
    build(tmp_path)
    with subprocess.Popen(
        [sys.executable, "-m", "brainlayer.scrub_cli"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_for(tmp_path),
    ) as proc:
        try:
            proc.stdin.write(VALUE.encode() + b"\xff\n")
            proc.stdin.flush()
            assert select.select([proc.stdout], [], [], 10)[0], "line not flushed before EOF"
            assert proc.stdout.readline() == b"[REDACTED:known]\xff\n"
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
    assert cli(tmp_path, data=b"\x80\xffplain\n").stdout == b"\x80\xffplain\n"


def test_defaults_and_selection(tmp_path):
    envdir = tmp_path / ".config/golems"
    envdir.mkdir(parents=True)
    (envdir / "test.env.local").write_text(
        f"PAT={VALUE}\nPATH_TOKEN=/some/very/long/path/here\n"
        "URL_TOKEN=https://example.com/long/path\nNUMBER_TOKEN=1234567890123456\nFLAG_TOKEN=true\n"
    )
    braindir = tmp_path / ".config/brainlayer"
    braindir.mkdir()
    (braindir / "test.env").write_text(f"OTHER=sbp_{'a' * 40}\n")
    project = tmp_path / "projects/demo"
    project.mkdir(parents=True)
    config = {
        "mcpServers": {"demo": {"env": {"API_KEY": VALUE, "DISPLAY": VALUE}, "headers": {"Authorization": SPECIAL}}}
    }
    (project / ".mcp.json").write_text(json.dumps(config))
    (tmp_path / ".claude.json").write_text(json.dumps(config))
    codex = tmp_path / ".codex"
    codex.mkdir()
    (codex / "config.toml").write_text(f'[mcp_servers.demo.env]\nCREDENTIAL="{VALUE}"\n')
    result = cli(tmp_path, "--index")
    assert result.returncode == 0, result.stderr
    entries = json.loads((tmp_path / "index.json").read_text())
    assert len(entries) == 7
    assert all(
        not e["source"].endswith((":DISPLAY", ":PATH_TOKEN", ":URL_TOKEN", ":NUMBER_TOKEN", ":FLAG_TOKEN"))
        for e in entries
    )


def test_cli_import_is_light(tmp_path):
    script = (
        "import sys; import brainlayer.scrub_cli; "
        'assert "brainlayer.pipeline.semantic_style" not in sys.modules; '
        'assert "sentence_transformers" not in sys.modules; '
        'assert "brainlayer.embeddings" not in sys.modules'
    )
    result = subprocess.run([sys.executable, "-c", script], env=env_for(tmp_path), capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("payload", [b"{}", b"[{}]", b"[null]", b"not json"])
def test_malformed_index_never_echoes_content(tmp_path, payload):
    (tmp_path / "index.json").write_bytes(payload)
    result = cli(tmp_path, "--strict", data=VALUE.encode())
    assert result.returncode == 78
    assert result.stdout == b""
    assert VALUE.encode() not in result.stderr


def test_multiple_lengths_shared_and_overlapping_anchors():
    from brainlayer.pipeline.secret_scrub import redact_known_values

    values = ["abcd" + "x" * 16, "abcd" + "x" * 20, "x" * 20 + "end"]
    entries = [
        {"anchor": v[:4], "length": len(v), "sha256": hashlib.sha256(v.encode()).hexdigest(), "source": "demo:TOKEN"}
        for v in values
    ]
    text = values[1] + "end"
    assert redact_known_values(text, entries)[0] == "[REDACTED:known]"


def test_source_error_does_not_echo_value_or_replace_index(tmp_path):
    build(tmp_path)
    old = (tmp_path / "index.json").read_bytes()
    source = tmp_path / "bad.json"
    source.write_text('{"mcpServers":' + VALUE)
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 78
    assert VALUE.encode() not in result.stdout + result.stderr
    assert VALUE[:4].encode() not in result.stdout + result.stderr
    assert (tmp_path / "index.json").read_bytes() == old
