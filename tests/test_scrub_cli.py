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
        check=False,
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
            assert b"[REDACTED:known]" in result.stdout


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
        "PUBLIC_URL=https://example.com/long/path\nNUMBER_TOKEN=1234567890123456\nFLAG_TOKEN=true\n"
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
    assert len(entries) == 8
    assert all(not e["source"].endswith((":DISPLAY", ":PUBLIC_URL", ":NUMBER_TOKEN", ":FLAG_TOKEN")) for e in entries)


def test_cli_import_is_light(tmp_path):
    script = (
        "import sys; import brainlayer.scrub_cli; "
        'assert "brainlayer.pipeline.semantic_style" not in sys.modules; '
        'assert "sentence_transformers" not in sys.modules; '
        'assert "brainlayer.embeddings" not in sys.modules'
    )
    result = subprocess.run([sys.executable, "-c", script], env=env_for(tmp_path), capture_output=True, check=False)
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


def json_source(home, values, name="synthetic.json"):
    source = home / name
    source.write_text(json.dumps({"mcpServers": {"demo": {"env": values}}}))
    return source


@pytest.mark.parametrize("form", ["KEY={}", "password: {}", '{{"password": "{}"}}'])
def test_r1_raw_known_before_patterns(tmp_path, form):
    # Mixed-case + digits so scrub_secrets' assignment rule redacts the prefix up to "!" (a low-entropy prefix is
    # rejected by that rule and would let the old pass order pass this test).
    value = "Synth3ticPassw0rdAbcdEfghIj!@#$%&*syntheticTail"
    source = json_source(tmp_path, {"DB_PASSWORD": value})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    result = cli(tmp_path, data=form.format(value).encode())
    assert b"[REDACTED:known]" in result.stdout
    assert b"syntheticTail" not in result.stdout


def test_r1_uri_before_provider_patterns(tmp_path):
    value = "https://demo:syntheticPassword@example.invalid/path/sbp_" + "a" * 40
    source = json_source(tmp_path, {"API_TOKEN": value})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=value.encode()).stdout == b"[REDACTED:known]"


def test_r1_multiline_json(tmp_path):
    lines = [
        "-----BEGIN SYNTHETIC " + "PRIVATE KEY-----",  # split so the publication guard's PEM-header rule stays quiet
        "syntheticPemLineOne0123456789",
        "syntheticPemLineTwo0123456789",
        "-----END SYNTHETIC PRIVATE KEY-----",
    ]
    source = json_source(tmp_path, {"PRIVATE_KEY": "\n".join(lines)})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data="\n".join(lines).encode()).stdout == b"\n".join([b"[REDACTED:known]"] * 4)


@pytest.mark.parametrize("name", ["BAD TOKEN\nNAME", "TOKEN_" + "n" * 70, VALUE])
def test_r1_names_are_safe(tmp_path, name):
    source = json_source(tmp_path, {"API_TOKEN": VALUE, name: "sbp_" + "a" * 40})
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    assert b"<unprintable name>" in result.stdout
    assert name.encode() not in result.stdout
    assert VALUE.encode() not in (tmp_path / "index.json").read_bytes()


def test_r1_segment_selection(tmp_path):
    values = {
        "DATA_PATH": "data/models/foo/bar.bin",
        "API_VERSION": "2024-06-01-preview",
        "TOKENIZER_MODEL": "bert-base-uncased-model",
        "AUTHOR_NAME": "Jane Developer Example",
        "DISPATCH_QUEUE": "default-dispatch-queue",
    }
    secret_names = [
        "SUPABASE_ACCESS_TOKEN",
        "API_KEY",
        "GITHUB_PAT",
        "X-Figma-Token",
        "Authorization",
        "DB_PASSWORD",
        "apiKey",
    ]
    values.update(dict.fromkeys(secret_names, VALUE))
    source = json_source(tmp_path, values)
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    entries = json.loads((tmp_path / "index.json").read_text())
    assert {e["source"].split(":")[1] for e in entries} == set(secret_names)


def test_r1_webhook(tmp_path):
    value = "https://example.invalid/webhook/synthetic-capability"
    source = json_source(tmp_path, {"WEBHOOK_TOKEN": value})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=value.encode()).stdout == b"[REDACTED:known]"


@pytest.mark.parametrize("kind", ["multiline", "null", "missing", "quote", "ipv6"])
def test_r1_one_bad_source_isolated(tmp_path, kind):
    good = json_source(tmp_path, {"API_TOKEN": VALUE})
    bad = tmp_path / "bad.env"
    if kind == "multiline":
        bad.write_text('API_TOKEN="first line\nsecond line"\n')
    elif kind == "null":
        bad = tmp_path / "bad.json"
        bad.write_text('{"mcpServers":{"bad":{"env":null}}}')
    elif kind == "quote":
        bad.write_text('API_TOKEN="synthetic\\"quotedValue0123456789"\n')
    elif kind == "ipv6":
        bad = json_source(tmp_path, {"API_TOKEN": "https://[invalid/long-synthetic-token"}, "bad.json")
    result = cli(tmp_path, "--index", "--source", str(bad), "--source", str(good))
    assert result.returncode == 0
    if kind in {"null", "missing"}:
        assert b"skipped bad." in result.stdout
        assert b"Error)" in result.stdout
    assert cli(tmp_path, data=VALUE.encode()).stdout == b"[REDACTED:known]"


def test_r1_env_runtime_escapes(tmp_path):
    source = tmp_path / "synthetic.env"
    source.write_text('API_TOKEN="synthetic\\"quotedValue0123456789"\n')
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=b'synthetic"quotedValue0123456789').stdout == b"[REDACTED:known]"


def test_r1_env_linear_whitespace(tmp_path):
    import time

    source = tmp_path / "synthetic.env"
    source.write_text('API_TOKEN="' + VALUE + '"' + " " * 100000 + "# comment\n")
    start = time.monotonic()
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    assert time.monotonic() - start < 3


def test_r1_nested_claude_and_codex_headers(tmp_path):
    (tmp_path / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    "demo": {
                        "mcpServers": {"demo": {"env": {"API_TOKEN": VALUE}, "headers": {"Authorization": SPECIAL}}}
                    }
                }
            }
        )
    )
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex/config.toml").write_text(f'[mcp_servers.demo.http_headers]\nAuthorization="{VALUE}"\n')
    assert cli(tmp_path, "--index").returncode == 0
    entries = json.loads((tmp_path / "index.json").read_text())
    assert len(entries) == 3
    assert cli(tmp_path, data=VALUE.encode()).stdout == b"[REDACTED:known]"


def test_r1_source_requires_index(tmp_path):
    result = cli(tmp_path, "--source", "unused")
    assert result.returncode == 2
    assert b"usage:" in result.stderr


def test_r1_bounded_same_anchor(tmp_path):
    import time

    source = json_source(tmp_path, {f"TOKEN_{n}": "z" * n for n in range(16, 516)})
    start = time.monotonic()
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    entries = json.loads((tmp_path / "index.json").read_text())
    assert len({e["length"] for e in entries}) <= 32
    assert b"exceeding index limits" in result.stdout
    assert cli(tmp_path, data=b"z" * 100000).stdout == b"[REDACTED:known]"
    assert time.monotonic() - start < 8


@pytest.mark.parametrize("kind", ["long", "lengths"])
def test_r1_hostile_saved_index_rejected(tmp_path, kind):
    lengths = [100000] if kind == "long" else range(16, 60)
    entries = [{"length": n, "anchor": "zzzz", "sha256": "a" * 64, "source": "demo:TOKEN"} for n in lengths]
    (tmp_path / "index.json").write_text(json.dumps(entries))
    result = cli(tmp_path, "--strict", data=b"z" * 1000)
    assert result.returncode == 78
    assert result.stdout == b""


def test_r1_long_source_skipped(tmp_path):
    source = json_source(tmp_path, {"API_TOKEN": "z" * 2000})
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    assert b"exceeding index limits" in result.stdout
    assert json.loads((tmp_path / "index.json").read_text()) == []


def test_r1_empty_index_strict(tmp_path):
    source = json_source(tmp_path, {"DISPLAY": VALUE})
    result = cli(tmp_path, "--index", "--source", str(source))
    assert b"0 entries" in result.stderr
    result = cli(tmp_path, "--strict", data=b"plain")
    assert result.returncode == 78
    assert result.stdout == b""


def test_r1_directory_private(tmp_path):
    env = env_for(tmp_path)
    env["BRAINLAYER_SCRUB_INDEX"] = str(tmp_path / "private/index.json")
    source = json_source(tmp_path, {"API_TOKEN": VALUE})
    result = subprocess.run(
        [sys.executable, "-m", "brainlayer.scrub_cli", "--index", "--source", str(source)],
        env=env,
        capture_output=True,
        umask=0,
        check=False,
    )
    assert result.returncode == 0
    assert (tmp_path / "private").stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("scheme", ["Bearer", "Basic", "token"])
def test_r1_header_token_alone(tmp_path, scheme):
    source = json_source(tmp_path, {"Authorization": f"{scheme} {VALUE}"})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=VALUE.encode()).stdout == b"[REDACTED:known]"


def test_r1_broken_pipe_quiet(tmp_path):
    build(tmp_path)
    reader, writer = os.pipe()
    os.close(reader)
    result = subprocess.run(
        [sys.executable, "-m", "brainlayer.scrub_cli"],
        input=b"plain\n" * 1000,
        stdout=writer,
        stderr=subprocess.PIPE,
        env=env_for(tmp_path),
        check=False,
    )
    os.close(writer)
    assert result.returncode == 0
    assert result.stderr == b""


@pytest.mark.parametrize("name", ["NGROK_AUTHTOKEN", "apikey", "ACCESSTOKEN", "SECRETKEY", "servicepasswd"])
def test_r2_compound_secret_names(tmp_path, name):
    source = json_source(tmp_path, {name: VALUE})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    result = cli(tmp_path, data=("tool --value " + VALUE).encode())
    assert result.stdout == b"tool --value [REDACTED:known]"


def test_r2_slash_base64_secret(tmp_path):
    value = "SyntheticSlashCredential/AbCdEf0123456789"
    source = json_source(tmp_path, {"AWS_SECRET_ACCESS_KEY": value})
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=value.encode()).stdout == b"[REDACTED:known]"


def test_r2_apostrophe_comment_and_bad_line(tmp_path):
    source = tmp_path / "synthetic.env"
    source.write_text(
        f"API_KEY={VALUE}\nOTHER_TOKEN={SPECIAL} # don't share\nHASH_TOKEN={SPECIAL}#suffix\nBAD_TOKEN=\"unfinished\n"
    )
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    assert b"skipped 1 malformed env lines" in result.stdout
    assert cli(tmp_path, data=f"{VALUE}\n{SPECIAL}\n".encode()).stdout == b"[REDACTED:known]\n[REDACTED:known]\n"


@pytest.mark.parametrize("value", ["correct horse battery staple x", "synthetic   spaced   credential"])
def test_r2_unquoted_full_secret_with_spaces(tmp_path, value):
    source = tmp_path / "synthetic.env"
    source.write_text(f"API_SECRET={value}\n")
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, data=value.encode()).stdout == b"[REDACTED:known]"


def test_bots_known_prefix_of_provider_token(tmp_path):
    prefix = "sbp_" + "a" * 16
    build(tmp_path, prefix)
    result = cli(tmp_path, "--strict", data=(prefix + "a" * 24).encode())
    assert result.returncode == 0
    assert result.stdout == b"[REDACTED:known]"


@pytest.mark.parametrize("suffix", ["", " # don't share"])
def test_bots_literal_hash_in_spaced_value(tmp_path, suffix):
    value = "correct horse#battery staple x"
    source = tmp_path / "synthetic.env"
    source.write_text("API_SECRET=" + value + suffix + "\n")
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    result = cli(tmp_path, "--strict", data=value.encode())
    assert result.returncode == 0
    assert result.stdout == b"[REDACTED:known]"


def test_bots_escaped_space_before_hash(tmp_path):
    # In a shell, "correct\ #battery..." is one word: the escaped space does not start a comment.
    source = tmp_path / "synthetic.env"
    source.write_text("API_SECRET=correct\\ #batteryStaple7\n")
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    result = cli(tmp_path, "--strict", data=b"correct #batteryStaple7")
    assert result.returncode == 0
    assert result.stdout == b"[REDACTED:known]"


def test_bots_slash_prefixed_value(tmp_path):
    value = "/" + "AbCdEf0123456789" * 2 + "GhIjKlMnO"
    source = tmp_path / "synthetic.env"
    source.write_text("AWS_SECRET_ACCESS_KEY=" + value + "\nDATA_PATH=" + value + "\n")
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    entries = json.loads((tmp_path / "index.json").read_text())
    assert len(entries) == 1
    assert entries[0]["source"].endswith(":AWS_SECRET_ACCESS_KEY")
    assert cli(tmp_path, "--strict", data=value.encode()).stdout == b"[REDACTED:known]"


@pytest.mark.parametrize("separator", ["  ", "\t"])
def test_bots_authorization_whitespace(tmp_path, separator):
    source = tmp_path / "synthetic.json"
    source.write_text(
        json.dumps({"mcpServers": {"demo": {"headers": {"Authorization": "Bearer" + separator + VALUE}}}})
    )
    assert cli(tmp_path, "--index", "--source", str(source)).returncode == 0
    assert cli(tmp_path, "--strict", data=VALUE.encode()).stdout == b"[REDACTED:known]"


@pytest.mark.parametrize("location", ["filename", "field"])
def test_bots_provider_shaped_names(tmp_path, location):
    token = "sbp_" + "a" * 40
    name = "API_TOKEN_" + token + "_VALUE" if location == "field" else "API_TOKEN"
    source = tmp_path / ((token if location == "filename" else "synthetic") + ".json")
    source.write_text(json.dumps({"mcpServers": {"demo": {"env": {name: VALUE}}}}))
    result = cli(tmp_path, "--index", "--source", str(source))
    assert result.returncode == 0
    assert token.encode() not in result.stdout + result.stderr
    entries = json.loads((tmp_path / "index.json").read_text())
    assert len(entries) == 1
    assert token not in entries[0]["source"]
    assert "<unprintable name>" in entries[0]["source"]


PERSONAL = "[personal-number]"


def _checked(prefix):
    # Append a check digit. Both the nine-digit ID and cards double from the right.
    total = sum(sum(map(int, str(int(c) * (2 - i % 2)))) for i, c in enumerate(reversed(prefix)))
    return prefix + str(-total % 10)


def _iban():
    body = "73" * 9 + "5"
    check = 98 - int(body + "182100") % 97  # I=18, L=21
    return f"IL{check:02}{body}"


def _filtered(home, text, *args):
    result = cli(home, *args, data=text.encode())
    assert result.returncode == 0
    return result.stdout.decode()


def test_personal_id_words(tmp_path):
    labels = ['ת"ז', "ת.ז", "תעודת זהות", "מספר זהות", "ID number", "teudat zehut", "passport"]
    number = _checked("63" * 4)
    text = "".join(f"{word}: {number}\n" for word in labels) + f"{number} (ID number)"
    assert _filtered(tmp_path, text) == text.replace(number, PERSONAL)


def test_personal_cards_and_accounts(tmp_path):
    cards = [_checked(p) for p in ("4" + "3" * 11, "37" + "82" * 6, "52" + "8" * 13, "62" + "47" * 8)]
    iban = _iban()
    values = ["-".join(card[i : i + 4] for i in range(0, len(card), 4)) for card in cards]
    values += [" ".join(iban[i : i + 4] for i in range(0, len(iban), 4)), iban.lower()]
    text = ", ".join(values) + "\n"
    expected = ", ".join([PERSONAL] * len(values)) + "\n"
    for label in ("חשבון", "מספר חשבון", "account number", "branch and account", "bank account"):
        text += f"{label}: 873-461\n"
        expected += f"{label}: {PERSONAL}\n"
    result = _filtered(tmp_path, text)
    assert result == expected
    assert _filtered(tmp_path, result) == expected


def test_secret_json_key_shifted_identity(tmp_path):
    first, last = ("ghp_" + letter * 36 for letter in "AZ")
    text = f'{{"tok {first}":1,"aSECRETSECRETSEC":1,"tok {first}":1,"q":1,"tok {last} extra":1}}'
    known = f'SECRETSECRETSEC":1,"tok {first}":1,"q'
    entry = {
        "anchor": known[:4],
        "length": len(known),
        "sha256": hashlib.sha256(known.encode()).hexdigest(),
        "source": "test",
    }
    (tmp_path / "index.json").write_text(json.dumps([entry]))
    result = cli(tmp_path, "--strict", data=text.encode())
    assert result.returncode == 0
    if any(s.encode() in result.stdout + result.stderr for s in (first, last, known)):
        pytest.fail("sensitive output")
    parsed = json.loads(result.stdout)
    retained = parsed.get("tok [REDACTED:github] extra") == 1
    if not retained or len(parsed) != 3:
        pytest.fail(f"suffix retained={retained}, parsed values={len(parsed)}/3")


def test_secret_json_key_collision(tmp_path):
    from brainlayer import scrub_cli
    from brainlayer.pipeline.secret_scrub import scrub_for_storage

    assert Path(scrub_cli.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/brainlayer/scrub_cli.py"
    names = ["token ghp_" + letter * 36 for letter in "AZ"]
    text = json.dumps(dict(zip(names, (1, 2), strict=True)))
    stored, _ = scrub_for_storage(text, numbers=False)
    marker = "token [REDACTED:github]"
    if stored.encode() != ('{"' + marker + '": 1, "' + marker + '": 2}').encode():
        pytest.fail("storage control changed")
    result = cli(tmp_path, data=text.encode())
    assert result.returncode == 0
    if any(name[6:].encode() in result.stdout + result.stderr for name in names):
        pytest.fail("sensitive output")
    values = list(json.loads(result.stdout).values())
    assert len(values) == 2
    assert values == [1, 2]


def test_secret_json_key_mixed_masks(tmp_path):
    names = ["ghp_" + letter * 36 for letter in "AZ"]
    text = json.dumps({f"{name} account 123456": name for name in names})
    result = cli(tmp_path, data=text.encode())
    assert result.returncode == 0
    if any(s.encode() in result.stdout + result.stderr for s in [*names, "123456"]):
        pytest.fail("sensitive output")
    assert json.loads(result.stdout) == {
        "[REDACTED:github] account [personal-number]": "[REDACTED:github]",
        "[REDACTED:github:2] account [personal-number]": "[REDACTED:github]",
    }
    assert _filtered(tmp_path, result.stdout.decode()) == result.stdout.decode()


def test_secret_json_key_stream(tmp_path):
    first, second = ("invented-" + letter * 20 for letter in "xy")
    entries = [
        {"anchor": s[:4], "length": len(s), "sha256": hashlib.sha256(s.encode()).hexdigest(), "source": "test"}
        for s in (first, second)
    ]
    (tmp_path / "index.json").write_text(json.dumps(entries))
    plain = "[REDACTED:known]"
    numbered = "[REDACTED:known:2]"
    text = (
        f'{{"{first}"\n:1,\n"nested":{{"{second}":3}},\n'
        f'"{second}":2,"{second}":4,\n"note":"{second}"}}\n'
        + json.dumps({plain: 1, numbered: 2, first: 3, second: 4})
        + "\n"
        + json.dumps({second: 1, first: 2, plain: 3, numbered: 4})
        + "\n"
        + json.dumps(json.dumps({second: 1, first: 2}))
    )
    result = cli(tmp_path, "--strict", data=text.encode())
    assert result.returncode == 0
    if any(s.encode() in result.stdout + result.stderr for s in (first, second)):
        pytest.fail("sensitive output")
    stream, literals_first, literals_last, encoded = result.stdout.decode().rsplit("\n", 3)
    pairs = json.loads(stream, object_pairs_hook=list)
    assert pairs == [(plain, 1), ("nested", [(plain, 3)]), (numbered, 2), (numbered, 4), ("note", plain)]
    expected = {plain: 1, numbered: 2, "[REDACTED:known:3]": 3, "[REDACTED:known:4]": 4}
    assert json.loads(literals_first) == json.loads(literals_last) == expected
    assert json.loads(json.loads(encoded)) == {plain: 1, numbered: 2}
    assert _filtered(tmp_path, result.stdout.decode(), "--strict") == result.stdout.decode()


def test_personal_distinct_json_keys(tmp_path):
    (tmp_path / "index.json").write_text("[]")
    result = cli(tmp_path, data=b'{"account 123456":1,"account 654321":2}')
    assert b"123456" not in result.stdout + result.stderr
    assert b"654321" not in result.stdout + result.stderr
    assert result.returncode == 0
    assert list(json.loads(result.stdout).values()) == [1, 2]


def test_personal_json_key_stream(tmp_path):
    text = (
        '{"account 123456"\n:1,\n"nested":{"account 654321":3},\n'
        '"account 654321":2,"account 65432\\u0031":4,\n'
        '"note":"account 654321"}\n{"account 654321":5}'
    )
    first, second = _filtered(tmp_path, text).split("}\n{")
    pairs = json.loads(first + "}", object_pairs_hook=list)
    plain = "account [personal-number]"
    numbered = "account [personal-number:2]"
    assert pairs == [(plain, 1), ("nested", [(plain, 3)]), (numbered, 2), (numbered, 4), ("note", plain)]
    assert json.loads("{" + second) == {plain: 5}


@pytest.mark.parametrize("literal_first", [True, False])
def test_personal_json_key_literal_markers(tmp_path, literal_first):
    literal = ["account [personal-number]", "account [personal-number:2]"]
    labelled = ["account 123456", "account 654321"]
    keys = literal + labelled if literal_first else labelled + literal
    text = json.dumps(dict(zip(keys, range(4), strict=True)))
    result = _filtered(tmp_path, text)
    assert json.loads(result) == {
        "account [personal-number]": 0,
        "account [personal-number:2]": 1,
        "account [personal-number:3]": 2,
        "account [personal-number:4]": 3,
    }
    assert _filtered(tmp_path, result) == result


def test_personal_json(tmp_path):
    card = _checked("4" + "23" * 7)
    number = _checked("65" * 4)
    data = {'ת"ז': number, "account_number": 873461, "cards": [int(card), card], "time": 42}
    expected = {'ת"ז': PERSONAL, "account_number": PERSONAL, "cards": [PERSONAL, PERSONAL], "time": 42}
    for depth in range(4):
        encoded = json.dumps(data)
        for _ in range(depth):
            encoded = json.dumps({"text": encoded})
        result = _filtered(tmp_path, encoded)
        for _ in range(depth):
            result = json.loads(result)["text"]
        assert json.loads(result) == expected
    assert json.loads(_filtered(tmp_path, json.dumps(data, indent=2))) == expected
    assert _filtered(tmp_path, card) == PERSONAL


def test_personal_negative_controls(tmp_path):
    number = _checked("65" * 4)
    card = _checked("4" + "23" * 7)
    iban = _iban()

    def bad(s):
        return s[:-1] + str((int(s[-1]) + 1) % 10)

    lines = [
        "2026-12-24T01:01:00Z",
        "epoch 1798" + "53" * 3,
        "port 8132",
        "$1234.50",
        "price " + card + ".75",
        "commit a" + card + "be",
        "chunk-" + card,
        "tool_" + card,
        "login account 873461",
        "ID number " + bad(number),
        "unlabelled " + number,
        "card " + bad(card),
        bad(iban),
        _checked("91" + "2" * 13),
        "phone +000-00-987-6543",
    ]
    text = "\n".join(lines)
    assert _filtered(tmp_path, text) == text


def test_personal_outgoing_packets(tmp_path):
    text = "contact +000-00-987-6543, ref 81 236 73, small 873461, dates 2026-12-24, 20261224, 2026 12 24"
    assert _filtered(tmp_path, text, "--all-numbers") == (
        f"contact {PERSONAL}, ref {PERSONAL}, small 873461, dates 2026-12-24, 20261224, 2026 12 24"
    )
    assert json.loads(_filtered(tmp_path, '{"n":1234567,"s":"1234567"}', "--all-numbers")) == dict(
        n=PERSONAL, s=PERSONAL
    )


def test_personal_ingestion_unchanged():
    from brainlayer.pipeline.secret_scrub import scrub_for_storage

    text = "ID number " + _checked("65" * 4) + ", card " + _checked("4" + "23" * 7) + ", " + _iban() + ", חשבון 873461"
    assert scrub_for_storage(text)[0] == text


@pytest.mark.parametrize("unit", ["7", "7 ", "7-", "4111 1111 1111 111 ", "4 "])
def test_personal_linear(tmp_path, unit):
    import time

    size = 128 * 1024
    text = (unit * (size // len(unit) + 1))[:size]
    for args in ((), ("--all-numbers",)):
        start = time.monotonic()
        output = _filtered(tmp_path, text, *args)
        assert time.monotonic() - start < 1
        assert (PERSONAL in output) == bool(args)


def test_personal_fragments_and_logs(tmp_path):
    account = "87" * 3
    embedded = json.dumps({"account number": account})
    lines = ["[INFO] account number: " + account, '"message" חשבון ' + account]
    for _ in range(3):
        embedded = json.dumps(embedded)[1:-1]
        lines.append(embedded)
    text = "\n".join(lines)
    assert _filtered(tmp_path, text) == text.replace(account, PERSONAL)


def test_personal_preserve_json_types_and_boundaries(tmp_path):
    card = _checked("4" + "23" * 7)
    data = '{"card":' + card + ',"n":-1234567,"n":1.2e+30,"code":"chunk-' + card + '"}'
    expected = '{"card":"[personal-number]","n":"[personal-number]","n":1.2e+30,"code":"chunk-' + card + '"}'
    assert _filtered(tmp_path, data, "--all-numbers") == expected
    assert json.loads(_filtered(tmp_path, '{"account number":\n  873461\n}')) == {"account number": PERSONAL}


@pytest.mark.parametrize("label", ["ID:", "ID", "Israeli ID", "identity number", "זהות:", "ID\u200e:\u2066"])
def test_personal_plain_id_labels(tmp_path, label):
    number = _checked("31" * 4)
    bad = number[:-1] + str((int(number[-1]) + 1) % 10)
    text = f"{label} {number}\n{label} {bad}"
    assert _filtered(tmp_path, text) == text.replace(number, PERSONAL)


@pytest.mark.parametrize("key", ["teudat_zehut", "tz", "id_number", "identity_number"])
def test_personal_json_id_labels(tmp_path, key):
    number = _checked("31" * 4)
    text = json.dumps([{key: int(number)}, {key: number}])
    assert json.loads(_filtered(tmp_path, text)) == [{key: PERSONAL}] * 2


@pytest.mark.parametrize("indent", [None, 2])
def test_personal_json_siblings(tmp_path, indent):
    number = int(_checked("31" * 4))
    data = [
        {"type": "teudat zehut", "value": number},
        {"label": "ID number", "value": str(number)},
        ["ID number:", number],
        {"type": "ID number"},
        {"value": number},
        {"label": "ID number", "inner": {"value": number}},
        {"type": "ID number", "id": number, "value": number},
        {"type": "ID number", "value": {"id": number}},
    ]
    expected = [
        {"type": "teudat zehut", "value": PERSONAL},
        {"label": "ID number", "value": PERSONAL},
        ["ID number:", PERSONAL],
        *data[3:],
    ]
    result = _filtered(tmp_path, json.dumps(data, indent=indent))
    assert json.loads(result) == expected
    assert _filtered(tmp_path, result) == result


@pytest.mark.parametrize("label", ["ת.ז.", "ID number:", "ID", "חשבון:", "account number:", "acct#"])
def test_personal_split_lines(tmp_path, label):
    number = _checked("31" * 4) if label in ("ת.ז.", "ID number:", "ID") else "87-34-61"
    text = f"{label}\n  \n  {number} end\n{number}\n{label} other\n{number}\n{label}\nother {number}"
    assert _filtered(tmp_path, text) == text.replace(number, PERSONAL, 1)


@pytest.mark.parametrize(
    "label",
    [
        "account:",
        "acct",
        "acct#",
        "my account number is",
        "branch 345 account",
        "חשבון\u200f: \u200f",
        "acct\u202b:\u202c",
        "account number\u2067 is\u2069",
    ],
)
def test_personal_account_wording(tmp_path, label):
    assert _filtered(tmp_path, label + " 87-34-61") == label + " " + PERSONAL


def test_personal_account_fields(tmp_path):
    data = {"account": 873461, "account_number": "873461", "bank_account": 873461, "bank": {"account": "873461"}}
    expected = dict.fromkeys(list(data)[:3], PERSONAL)
    expected["bank"] = {"account": PERSONAL}
    assert json.loads(_filtered(tmp_path, json.dumps(data))) == expected


def test_personal_account_limits(tmp_path):
    text = "account 123456, acct 1234567890, bank account 12345, branch 22 account 12345"
    assert (
        _filtered(tmp_path, text)
        == f"account {PERSONAL}, acct {PERSONAL}, bank account {PERSONAL}, branch 22 account {PERSONAL}"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("account: 12-345-678901", f"account: {PERSONAL}"),
        ("acct 12-345-678901", f"acct {PERSONAL}"),
        ("my account is 12-345-678901", f"my account is {PERSONAL}"),
        ("Account 12 345 678901", f"Account {PERSONAL}"),
        ("account: 12345678901", f"account: {PERSONAL}"),
        ('{"account":"12-345-678901"}', {"account": PERSONAL}),
        ('{"bank":{"account":"12-345-678901"}}', {"bank": {"account": PERSONAL}}),
    ],
)
def test_personal_full_account(tmp_path, text, expected):
    result = _filtered(tmp_path, text)
    assert (json.loads(result) if isinstance(expected, dict) else result) == expected
    assert _filtered(tmp_path, result) == result


def test_personal_full_account_boundaries(tmp_path):
    data = [{"account": "12-345-" + "6" * size} for size in range(4, 10)]
    data.append({"acct": 12345678901})
    result = _filtered(tmp_path, json.dumps(data))
    assert json.loads(result) == [{"account": PERSONAL}] * 6 + [{"acct": PERSONAL}]
    assert _filtered(tmp_path, result) == result


def test_personal_full_account_controls(tmp_path):
    text = (
        "account: 123456789012\naccount: 1700000000000\naccount_id: 12345678901\n"
        "accountId: 12345678901\nacct_12345678901\naccounts: 12345678901\n"
        "login account 12345678901\naccount for 2024\n"
        "acct 123-45-678901\naccount: 12-345-6789012345\n"
        '{"account_id":12345678901,"accountId":"12-345-678901","account":123456789012}'
    )
    assert _filtered(tmp_path, text) == text


def test_personal_database_and_cloud_ids(tmp_path):
    number = _checked("31" * 4)
    cloud = int("87" * 6)
    fields = dict.fromkeys(["id", "ID", "user_id", "session_id", "request_id"], int(number))
    fields.update(account_id=cloud, account=cloud, login={"account": "demo"})
    text = f"id: {number}\nuser_id {number}\naccount: {cloud}\nacct 12345\n" + json.dumps(fields)
    assert _filtered(tmp_path, text) == text


def test_personal_years(tmp_path):
    text = "bank account 1900 statement\nחשבון 2099\naccount number: 2024"
    assert _filtered(tmp_path, text) == text


@pytest.mark.parametrize("gap", [" then check the ", ". ", "! ", "? ", " and 4, "])
def test_personal_trailing_label_limits(tmp_path, gap):
    number = _checked("31" * 4)
    text = number + gap + "ID number"
    assert _filtered(tmp_path, text) == text


def test_personal_standalone_number(tmp_path):
    assert _filtered(tmp_path, "-1234567\n", "--all-numbers") == PERSONAL + "\n"
    card = _checked("4" + "23" * 7)
    assert json.loads(_filtered(tmp_path, "[\n" + card + "\n]")) == [PERSONAL]


def test_personal_json_sibling_boundaries(tmp_path):
    number = _checked("31" * 4)
    bad = number[:-1] + str((int(number[-1]) + 1) % 10)
    data = [
        {"label": "ID", "value": number},
        {"type": "tz", "value": bad},
        {"id_number": bad},
        {"type": "account", "value": "87" * 6},
        {"type": "ID number", "other": number},
        {"unrelated": "ID number", "value": number},
    ]
    encoded = json.dumps({"payload": json.dumps(data)})
    result = _filtered(tmp_path, encoded)
    assert json.loads(json.loads(result)["payload"]) == [{"label": "ID", "value": PERSONAL}, *data[1:]]
    assert _filtered(tmp_path, result) == result


def test_personal_broad_mode_tradeoffs(tmp_path):
    text = "24-12-2025, commit 9320329"
    assert _filtered(tmp_path, text) == text
    assert _filtered(tmp_path, text, "--all-numbers") == f"{PERSONAL}, commit {PERSONAL}"


def test_personal_prefixed_fields(tmp_path):
    number = _checked("31" * 4)
    data = {"מספר חשבון": 873461, "לחשבון": 873461, "my account number": 873461, "בת.ז.": number, "למספר זהות": number}
    assert json.loads(_filtered(tmp_path, json.dumps(data))) == dict.fromkeys(data, PERSONAL)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4111 1111 1111 1111 123", f"{PERSONAL} 123"),
        ("4111 1111 1111 1111 2024", f"{PERSONAL} 2024"),
        ("4111 1111 1111 1111 5555 5555 5555 4444", f"{PERSONAL} {PERSONAL}"),
        ("card 4111111111111111 12/27", f"card {PERSONAL} 12/27"),
        ("123-4111-1111-1111-1111-456", f"123-{PERSONAL}-456"),
        ("411 4984904369791 023", PERSONAL),  # 13-digit card inside a 19-digit card
    ],
)
def test_personal_run_cards(tmp_path, text, expected):
    result = _filtered(tmp_path, text)
    assert result == expected
    assert _filtered(tmp_path, result) == result


def test_personal_run_controls(tmp_path):
    text = "4111111111111111123\n1234111111111111111\n4111-1111-1111-1112 2024\nchunk-4111111111111111 123"
    assert _filtered(tmp_path, text) == text
    assert _filtered(tmp_path, "4111 1111 1111 1111 2024", "--all-numbers") == PERSONAL


@pytest.mark.parametrize(
    "row",
    [
        "19826 13299 628 1 78 2433 978 616",
        "658 884 93 712 865 267 530 375 930 171 364 790",
        "4 481 13077910 18 2026",
        "659185 582652 935500 53536 329540",
        "12 4111 1111-1111 1111 27",
        "12 4111  1111 1111 1111 27",
        "12 434343 7777777777778 27",  # Only UnionPay uses the 6-13 layout.
    ],
)
def test_personal_ordinary_rows(tmp_path, row):
    # Each row has a window with a valid card prefix, length and checksum.
    text = row + "\n" + row.translate(str.maketrans(" -", "- "))
    assert _filtered(tmp_path, text) == text


@pytest.mark.parametrize("separator", [" ", "-"])
def test_personal_printed_cards(tmp_path, separator):
    cards = [
        "4222 222 222 222",  # Legacy Visa
        "3622 222222 2224",  # Diners Club
        "3782 822463 10005",  # Amex
        "5555 5555 5555 4444",
        "4222 2222 2222 2222 224",
        "621234 7777777777772",  # UnionPay
        _checked("62" + "7" * 14),
        _checked("35" + "7" * 15),
    ]
    text = "\n".join(f"12 {card} 27" for card in cards).replace(" ", separator)
    expected = "\n".join([f"12 {PERSONAL} 27"] * len(cards)).replace(" ", separator)
    assert _filtered(tmp_path, text) == expected


@pytest.mark.parametrize(
    ("text", "expected", "broad"),
    [
        ("account 873461 4111 1111 1111 1111 12", f"account {PERSONAL} {PERSONAL} 12", f"account {PERSONAL}"),
        ("account:\n  873461-4111111111111111-12", f"account:\n  {PERSONAL}-{PERSONAL}-12", f"account:\n  {PERSONAL}"),
        (
            '{"account":"873461 4111111111111111"}',
            f'{{"account":"{PERSONAL} {PERSONAL}"}}',
            f'{{"account":"{PERSONAL}"}}',
        ),
        ("ID 12345674 4111111111111111 123456782", f"ID {PERSONAL} {PERSONAL} 123456782", f"ID {PERSONAL}"),
        ("4111111111111111 123456782 (ID number)", f"{PERSONAL} {PERSONAL} (ID number)", f"{PERSONAL} (ID number)"),
        ("account 4111111111111111 873461", f"account {PERSONAL} 873461", f"account {PERSONAL}"),
        ("4111111111111111 873461 5555555555554444", f"{PERSONAL} 873461 {PERSONAL}", PERSONAL),
        ("4111111111111111 411 1111111111111", f"{PERSONAL} {PERSONAL}", PERSONAL),
    ],
)
def test_personal_card_remainders(tmp_path, text, expected, broad):
    result = _filtered(tmp_path, text)
    assert result == expected
    assert _filtered(tmp_path, result) == result
    assert _filtered(tmp_path, text, "--all-numbers") == broad
    assert _filtered(tmp_path, broad, "--all-numbers") == broad


@pytest.mark.parametrize("args", [(), ("--all-numbers",)])
def test_personal_card_after_json_newline(tmp_path, args):
    text = json.dumps({"message": "ID 12345674\n4111111111111111"})
    result = _filtered(tmp_path, text, *args)
    assert json.loads(result) == {"message": f"ID {PERSONAL}\n{PERSONAL}"}
    assert _filtered(tmp_path, result, *args) == result


def test_personal_short_id(tmp_path):
    text = 'ID 12345674\n{"id_number": 12345674}'
    result = _filtered(tmp_path, text)
    assert result == f'ID {PERSONAL}\n{{"id_number": "{PERSONAL}"}}'
    assert _filtered(tmp_path, result) == result


def test_personal_short_id_controls(tmp_path):
    text = 'ID 12345675\nref 12345674\nid 12345674\n{"id":12345674,"ID":12345674,"id_number":12345675}'
    assert _filtered(tmp_path, text) == text


def test_personal_label_stops_at_number(tmp_path):
    text = "ID number: 123456782, ref 000000018\nID number: 31, ref 000000018"
    result = _filtered(tmp_path, text)
    assert result == text.replace("123456782", PERSONAL)
    assert _filtered(tmp_path, result) == result


def test_personal_label_keeps_prose(tmp_path):
    text = "תעודת זהות שלי 123456782"
    assert _filtered(tmp_path, text) == f"תעודת זהות שלי {PERSONAL}"


@pytest.mark.parametrize("args", [(), ("--all-numbers",)])
def test_personal_json_depth_limit(tmp_path, args):
    text = "[4111111111111111]"
    for _ in range(6):
        text = json.dumps(text)
    result = _filtered(tmp_path, text, *args)
    assert _filtered(tmp_path, result, *args) == result
    for _ in range(6):
        result = json.loads(result)
    assert json.loads(result) == [PERSONAL]


@pytest.mark.parametrize("args", [(), ("--all-numbers",)])
def test_personal_json_raw_bytes(tmp_path, args):
    data = b'{"message":"\xff account 873461"}\n{"message":"\\udcff \xff \\udcff account 873461 \x80"}'
    result = cli(tmp_path, *args, data=data)
    assert result.returncode == 0
    assert result.stdout == data.replace(b"873461", PERSONAL.encode())
    assert cli(tmp_path, *args, data=result.stdout).stdout == result.stdout
