"""Masking chosen stored values in place: synthetic values on synthetic stores only."""

import base64
import fcntl
import hashlib
import json
import os
import random
import signal
import string
import subprocess
import sys
import textwrap
from collections import Counter
from types import SimpleNamespace
from urllib.parse import quote, quote_plus, unquote, unquote_plus

import pytest
from typer.testing import CliRunner

from brainlayer import mask_at_rest as mask
from brainlayer import number_mask, personal_numbers
from brainlayer.cli import app
from brainlayer.scrub_at_rest import ScrubAtRestError
from brainlayer.vector_store import VectorStore, serialize_f32
from tests.test_scrub_at_rest_command import live_guard  # noqa: F401
from tests.test_writer_telemetry import kernel_says_store_is_open

FTS = ("chunks_fts", "chunks_fts_trigram", "chunks_fts_operational")
APPROVAL = "owner, 24 Dec, made-up test note"


def _clean_git_env():
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def made_up(seed: int, length: int = 40, prefix: str = "") -> str:
    """A credential-shaped string. Built at run time, so none is written in this file."""
    rng = random.Random(seed)
    while True:
        value = prefix + "".join(rng.choices(string.ascii_letters + string.digits, k=length))
        if mask._is_credential(value, "api_key", "google" if prefix else "assignment"):
            return value


VALUE = made_up(1)
SLASHED = made_up(2, prefix="1//0")
PUBLIC = len("1//0")


def fake_embed(texts):
    return [[float(len(text) % 7 + 1), float(text.count("[REDACTED:"))] + [0.5] * 1022 for text in texts]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINLAYER_BACKUP_STAGING_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(mask, "_embed", fake_embed)
    store = VectorStore(tmp_path / "copy.db")
    store.conn.execute(
        "CREATE TABLE injection_events(id INTEGER PRIMARY KEY, session_id TEXT, query TEXT, chunk_ids TEXT)"
    )
    # BrainBar owns this trigger; masking must neither depend on it nor run it.
    store.conn.execute(
        "CREATE TRIGGER chunks_preview_text_update AFTER UPDATE OF content, summary ON chunks BEGIN "
        "UPDATE chunks SET preview_text = substr(new.content, 1, 220) WHERE rowid = new.rowid; END"
    )
    yield store
    store.close()


def add(db, chunk_id, content, vector=False, **columns):
    row = {"id": chunk_id, "content": content, "metadata": "{}", "source_file": "fixture", **columns}
    row.setdefault("created_at", "2026-03-01")
    db.conn.execute(f"INSERT INTO chunks({','.join(row)}) VALUES({','.join('?' * len(row))})", tuple(row.values()))
    if vector:
        db._upsert_chunk_vector(db.conn, chunk_id, [1.0] * 1024)


def add_query(db, text):
    db.conn.execute("INSERT INTO injection_events(query) VALUES(?)", (text,))


def queries(db):
    return [row[0] for row in db.conn.execute("SELECT query FROM injection_events ORDER BY id")]


def files(db):
    folder = db.db_path.parent
    return SimpleNamespace(plan=folder / "run.plan.json", undo=folder / "run.undo.json")


def prepare(db):
    at = files(db)
    return at, mask.prepare(db.db_path, at.plan, at.undo)


def apply(db, at, rows, **options):
    return mask.apply_plan(db.db_path, at.plan, at.undo, apply=True, expect_rows=rows, **options)


def undo(db, at, rows, **options):
    return mask.undo(db.db_path, at.undo, apply=True, expect_rows=rows, **options)


def run(db, **options):
    at, summary = prepare(db)
    return at, summary, apply(db, at, summary["rows"], **options)


def dump(db):
    """Every stored value, vectors included."""
    names = [r[1] for r in db.conn.execute("PRAGMA table_list") if r[2] != "shadow"]
    return {
        name: sorted(map(repr, db.conn.execute(f'SELECT * FROM "{name}"')))
        for name in names
        if not name.startswith("sqlite_") and "vector_chunks" not in name
    }


def one(db, sql, *params):
    return db.conn.execute(sql, params).fetchone()[0]


def content(db, chunk_id):
    return one(db, "SELECT content FROM chunks WHERE id=?", chunk_id)


def outside(code, *args):
    """Run in another process: two SQLite libraries in one process do not lock each other out."""
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], stderr=subprocess.PIPE)


def outside_ok(code, *args):
    done = outside(code, *args)
    message = done.communicate(timeout=60)[1].decode()[-800:]
    assert done.returncode == 0, message


# ── Choosing and finding ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,chosen",
    [
        ("api_key = {v}", True),
        ('{{"access_token": "{v}"}}', True),
        (r"{{\"client_secret\": \"{v}\"}}", True),
        ("the value {v} has no label", False),
        ("cache_key = {v}", False),
        ("access_token_hash = {v}", False),
        ("session_id_token = {v}", False),
        ("key-ish note: {v}", False),
        ("api_key = example{v}", False),
        ("api_key = " + "a1" * 20, False),
    ],
)
def test_only_strongly_labelled_values_are_chosen(text, chosen):
    found = mask.select_credentials(text.format(v=VALUE))
    assert [item.value for item in found] == ([VALUE] if chosen else [])


def shaped(seed: int, start: str, alphabet: str, length: int) -> str:
    """A made-up value of a provider's shape, never checked for randomness."""
    return start + "".join(random.Random(seed).choices(alphabet, k=length))


ALNUM, HEX = string.ascii_letters + string.digits, "0123456789abcdef"
# Provider, start, alphabet, length. The starts are put together at run time.
SHAPES = {
    "context7": ("ctx7sk" + "-", HEX, 32),
    "anthropic": ("sk-" + "ant-api03-", ALNUM, 90),
    "stripe": ("sk_" + "live_", ALNUM, 24),
    "stripe short": ("rk_" + "live_", string.ascii_lowercase + string.digits, 16),
    "stripe test mode": ("sk_" + "test_", ALNUM, 24),
    "openai": ("sk-" + "proj-", ALNUM, 48),
    "openai hex": ("sk" + "-", HEX, 32),
    "aws": ("AK" + "IA", string.ascii_uppercase + "234567", 16),
    "github": ("gh" + "p_", ALNUM, 36),
    "slack": ("xox" + "b-1029384756-", ALNUM, 24),
    "google": ("AI" + "zaSy", ALNUM, 33),
    "google_oauth_access": ("ya" + "29.a0", ALNUM, 60),
    "google_oauth_refresh": ("1/" + "/0", ALNUM, 60),
    "google_client_secret": ("GOC" + "SPX-", ALNUM, 28),
    "gitlab": ("gl" + "pat-", ALNUM, 20),
    "supabase": ("sb" + "p_", HEX, 40),
    "supabase secret": ("sb_" + "secret_", ALNUM, 31),
    "sendgrid": ("S" + "G.aB3dE5gH7jK9mN1pQ2rS4t.", ALNUM, 43),
    "groq": ("gs" + "k_", ALNUM, 52),
    "tailscale": ("ts" + "key-auth-k7Rt2mQx9CNTRL-", ALNUM, 32),
    "vercel": ("vc" + "p_", ALNUM, 24),
    "notion": ("nt" + "n_", ALNUM, 46),
    "telegram_bot": ("918273645" + ":AA", ALNUM, 33),
    "elevenlabs": ("sk" + "_", HEX, 48),
    "firecrawl": ("fc" + "-", HEX, 32),
    "huggingface": ("hf" + "_", ALNUM, 34),
    "npm": ("npm" + "_", ALNUM, 36),
    "linear": ("lin_" + "api_", ALNUM, 40),
    "perplexity": ("pplx" + "-", ALNUM, 48),
    "xai": ("xai" + "-", ALNUM, 80),
    "replicate": ("r8" + "_", ALNUM, 37),
}


def web_token(seed: int = 40, form=json.dumps, **claims) -> str:
    """A made-up web token whose body holds these claims. Its signature is random text."""
    parts = (json.dumps({"alg": "HS256", "typ": "JWT"}), form(claims))
    head = [base64.urlsafe_b64encode(p.encode()).decode().rstrip("=") for p in parts]
    return ".".join([*head, made_up(seed, 43)])


def values_chosen(text):
    return [item.value for item in mask.select_credentials(text)]


@pytest.mark.parametrize("size", [32, 40, 64, 128])
@pytest.mark.parametrize(
    "text",
    [
        "VENDOR_API_KEY={v}",
        "Client Secret: {v}.",
        "API key: {v}",
        "cache_key=/notes/api_key={v}",
        '{{"apiKey": "{v}"}}',
        r"{{\"clientSecret\": \"{v}\"}}",
    ],
)
def test_labelled_hex_is_chosen(text, size):
    value = shaped(277, "", HEX, size)
    for spelling in (value, value.upper()):
        assert values_chosen(text.format(v=spelling)) == [spelling]


def test_hex_requires_a_clear_label_and_a_realistic_value():
    value = shaped(278, "", HEX, 40)
    for label in ("access_token", "api_key_sha256", "secret_hash", "session_id", "cache_key", "commit", "sha256"):
        assert values_chosen(f"{label} = {value}") == []
    uuid = "-".join((value[:8], value[8:12], value[12:16], value[16:20], value[20:32]))
    for example in (uuid, "b" * 32, HEX * 2, "abcdef" + value, value[:31], value * 4, "09" * 20):
        assert values_chosen(f"api_key={example}") == []
    assert values_chosen(f"cache_key={value} password={VALUE}") == [VALUE]


def test_labelled_hex_copies_round_trip(db):
    value = shaped(279, "", HEX, 40)
    add(db, "label", f"VENDOR_API_KEY={value}")
    add(db, "copy", f"copied {value} here", source_file=f"notes/{value}/draft.md")
    add(db, "long", f"sha256: ae{value}df83")
    for size in (8, 12, 15, 16):
        add_query(db, "commit " + value[:size])
    before = dump(db)
    at, summary, _ = run(db)
    assert summary["values"] == 1 and summary["cut_places"] == 1
    assert content(db, "label") == f"VENDOR_API_KEY={GONE}"
    assert content(db, "copy") == f"copied {GONE} here"
    assert one(db, "SELECT source_file FROM chunks WHERE id='copy'") == f"notes/{GONE}/draft.md"
    assert content(db, "long") == f"sha256: ae{GONE}"
    assert queries(db) == ["commit " + value[:size] for size in (8, 12, 15)] + ["commit " + GONE]
    assert summary["number_places_left"] == 0
    assert mask.verify(db.db_path, at.undo)["clean"]
    add_query(db, "cut " + value[:16])
    assert not mask.verify(db.db_path, at.undo)["clean"]
    db.conn.execute("DELETE FROM injection_events WHERE query=?", ("cut " + value[:16],))
    assert undo(db, at, summary["rows"])["complete"] and dump(db) == before


def test_labelled_hex_in_an_id_blocks_apply(db):
    value = shaped(280, "", HEX, 64)
    add(db, "label", f"Client Secret: {value}")
    add(db, value, "ordinary")
    at, summary = prepare(db)
    assert summary["blocked_places_by_column"].get("chunks.id") == 1
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "blocked-places"
    assert content(db, "label") == f"Client Secret: {value}"


def test_hex_cut_needs_a_letter_even_after_sixteen_digits():
    value = digits(281, 16) + shaped(282, "b", HEX, 23)
    assert spoken("number " + value[:16], value) == "number " + value[:16]
    assert spoken("cut " + value[:17], value) == "cut " + GONE


@pytest.mark.parametrize("text", ["the note says {v} and no more", "cache_id = {v}", "https://x.test/?q={v}&n=1"])
@pytest.mark.parametrize("name", SHAPES)
def test_a_known_provider_shape_needs_no_label_and_no_randomness(name, text):
    for seed in range(20):
        start, alphabet, length = SHAPES[name]
        value = shaped(seed, start, alphabet, length)
        assert values_chosen(text.format(v=value)) == [value]


def test_every_provider_family_can_be_chosen_without_a_label():
    from brainlayer.pipeline import secret_scrub

    families = {p.provider for p in secret_scrub._PROVIDER_PATTERNS} - {"exa_labeled"}  # an ordinary UUID
    assert set(secret_scrub._STARTS) == families
    assert {name.split()[0] for name in SHAPES} | {"service_role"} == families


@pytest.mark.parametrize(
    "value",
    [
        "gh" + "p_" + "0" * 36,
        "gh" + "p_" + "x" * 36,
        "gh" + "p_" + "abc1" * 9,
        "sk" + "-" + "1234567890" + "abcdef" + "1234567890" + "abcdef",
        "sk-" + "proj-" + "your-key-goes-right-here-please",
        "sk-" + "ant-api03-" + "example" + "aB3dE5gH7jK9mN1pQ2rS",
        "AK" + "IA" + "IOSFODNN7" + "EXAMPLE",
        "sk" + "-estimator-doc-link-fitted",
        "sk" + "-toggleable__content--fitted",
        "sk" + "-container-id-10-parallel-item",
        "1/" + "/some-folder-with-a-long-name",
        "1/" + "/0f3a9c1e-1b2c-4d5e-8f90-a1b2c3d4e5f7",
        "pk_" + "live_" + "aB3dE5gH7jK9mN1pQ2rS4tU6",
        "sb_" + "publishable_" + "aB3dE5gH7jK9mN1pQ2rS4tU6",
    ],
)
@pytest.mark.parametrize("text", ["see {v} there", "api_key = {v}"])
def test_examples_names_and_public_values_stay_out(value, text):
    assert values_chosen(text.format(v=value)) == []


@pytest.mark.parametrize(
    "claims,bare,weak_label,secret_label",
    [
        ({"iss": "supabase", "role": "service_role"}, True, True, True),
        ({"iss": "supabase", "role": "anon"}, False, False, False),
        ({"iss": "supabase-demo", "role": "service_role"}, False, False, False),  # printed in Supabase's docs
        ({"iss": "somebody", "role": "authenticated"}, False, False, True),
        ({"iss": "somebody", "sub": "service_role"}, False, False, True),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        json.dumps,
        lambda claims: json.dumps(claims, indent=4),  # Supabase's own key generator signs indented text
        lambda claims: json.dumps(claims, indent=4).replace("{\n", "{  \n"),
        lambda claims: json.dumps(claims, indent="\t").replace("\n", "\r\n"),
        lambda claims: "{\t" + json.dumps(claims)[1:],
    ],
    ids=["compact", "indented", "spaced", "windows", "tab"],
)
def test_a_web_token_is_chosen_by_its_own_role(claims, bare, weak_label, secret_label, form):
    token = web_token(form=form, **claims)
    for text, expected in (
        (f"here {token} stands", bare),
        (f"api={token}", weak_label),
        (f"SERVICE_ROLE_KEY={token}", weak_label),
        (f"api_key={token}", secret_label),
    ):
        assert values_chosen(text) == ([token] if expected else [])


def test_a_web_token_with_an_unreadable_body_needs_a_label_that_names_a_secret():
    head, _, signature = web_token(role="service_role").split(".")
    broken = f"{head}.eyJ{made_up(41, 60)}.{signature}"
    assert values_chosen(f"here {broken} stands") == [] and values_chosen(f"cache_key={broken}") == []
    assert values_chosen(f"access_token={broken}") == [broken]


def test_an_unlabelled_provider_key_is_masked_verified_and_put_back(db):
    keys = [shaped(50, *SHAPES["stripe"]), shaped(51, *SHAPES["supabase"]), web_token(role="service_role")]
    public = web_token(43, role="anon")
    for number, key in enumerate([*keys, public]):
        add(db, f"c{number}", f"the note holds {key} here")
    before = dump(db)
    at, summary, _ = run(db)
    assert summary["values"] == 3
    assert [content(db, f"c{n}") for n in range(3)] == [
        f"the note holds [REDACTED:{kind}] here" for kind in ("stripe", "supabase", "service_role")
    ]
    assert content(db, "c3") == f"the note holds {public} here"
    assert mask.verify(db.db_path, at.undo)["clean"]
    assert undo(db, at, summary["rows"])["complete"] and dump(db) == before


def test_the_quick_filter_never_hides_a_choice(monkeypatch):
    from brainlayer.pipeline import secret_scrub

    samples = [
        made_up(3, 24, "sk_live_"),
        made_up(4, 36, "ghp_"),
        made_up(5, 20, "ctx7sk-"),
        SLASHED,
        VALUE,
    ]
    texts = [f"my-token: '{value}'" for value in samples]
    texts.append("EXA_API_KEY=0f1e2d3c-1234-5678-9abc-def012345678")
    quick = [mask.select_credentials(text) for text in texts]
    monkeypatch.setattr(mask, "_VALUE_AFTER_SEPARATOR", mask.re.compile(""))
    monkeypatch.setattr(mask, "_LABELLED_VALUE", mask.re.compile("(?s)^.*$"))
    monkeypatch.setattr(secret_scrub, "_STARTS", {family: ("",) for family in secret_scrub._STARTS})
    assert quick == [mask.select_credentials(text + " A1----") for text in texts]
    assert all(len(found) == 1 for found in quick)


@pytest.mark.parametrize(
    "place",
    [
        "Bearer {raw}",
        "the token is {raw}.",
        "prefix{raw} suffix",
        "{json} end",
        "{nested} end",
        "https://x.test/?t={url}&n=1",
        "https://x.test/?t={url_lower} end",
        "https://x.test/?t={url_twice} end",
        "unicode escape {escaped} end",
        "{escaped_upper} end",
        "{escaped_twice} end",
        "{lower_twice} end",
        "{four} end",
    ],
)
def test_a_chosen_value_is_masked_and_verified_in_every_form(db, place):
    url = quote(SLASHED, safe="")
    forms = {
        "raw": SLASHED,
        "json": SLASHED.replace("/", r"\/"),
        "nested": SLASHED.replace("/", r"\\\/"),
        "url": url,
        "url_lower": url.replace("%2F", "%2f"),
        "url_twice": quote(url, safe=""),
        "escaped": SLASHED.replace("/", r"\u002f"),
        "escaped_upper": SLASHED.replace("/", r"\u002F"),
        "escaped_twice": SLASHED.replace("/", r"\\u002f"),
        "lower_twice": quote(url, safe="").replace("%252F", "%252f"),
        "four": SLASHED.replace("/", "\\" * 4 + "/"),
    }
    add(db, "labelled", f"refresh_token: {SLASHED}")
    add(db, "elsewhere", place.format(**forms))
    at, _, _ = run(db)
    assert content(db, "elsewhere") == place.format(**dict.fromkeys(forms, "[REDACTED:google_oauth_refresh]"))
    assert mask.verify(db.db_path, at.undo)["clean"]
    # Put back, verify sees it, and so does each of the two matchers alone.
    text = place.format(**forms)
    db.conn.execute("UPDATE chunks SET content=? WHERE id='elsewhere'", (text,))
    left = mask.verify(db.db_path, at.undo)
    assert not left["clean"] and left["places_left"]["chunks.content"] == 1
    assert mask._Needle(0, mask.Selection(SLASHED, "", "")).full.search(text)
    assert list(mask._Spelled(SLASHED).spans(text))


@pytest.mark.parametrize("blind", ["full", "spans"])
def test_verify_counts_what_only_one_matcher_sees(db, monkeypatch, blind):
    add(db, "c", f"refresh_token: {SLASHED}")
    at, _, _ = run(db)
    db.conn.execute("UPDATE chunks SET content=?", (f"back again: {SLASHED} end",))
    if blind == "spans":
        monkeypatch.setattr(mask._Spelled, "spans", lambda self, text: [])
    else:
        real = mask._Needle.__init__

        def never(self, ref, chosen):
            real(self, ref, chosen)
            self.full = mask.re.compile(r"(?!)")

        monkeypatch.setattr(mask._Needle, "__init__", never)
    assert mask.verify(db.db_path, at.undo)["places_left"]["chunks.content"] == 1


def test_no_tail_is_left_when_a_chosen_value_starts_a_longer_secret(db):
    add(db, "a", f"api_key: {VALUE}")
    add(db, "b", f"auth_blob_access = {VALUE + made_up(6)}")
    run(db)
    assert content(db, "b") == "auth_blob_access = [REDACTED:assignment]"


def test_verify_knows_a_value_that_starts_with_another(db):
    longer = VALUE + "-" + made_up(9)
    add(db, "short", f"api_key={VALUE}")
    add(db, "long", f"api_key={longer}")
    at, summary, _ = run(db)
    assert summary["values"] == 2
    result = mask.verify(db.db_path, at.undo)
    assert result["clean"] and result["values_checked"] == 2


@pytest.mark.parametrize("kept", [PUBLIC + 7, PUBLIC + 8, 20, len(SLASHED) - 1])
def test_a_cut_off_start_is_masked_in_previews_and_queries(db, kept):
    lead = "x " * 90
    start = SLASHED[:kept]
    add(db, "c", f"{lead}refresh_token: {SLASHED} end", preview_text=lead + start)
    add_query(db, "y " * 400 + start)
    add_query(db, "z " + start.replace("/", r"\/"))
    at, summary, _ = run(db)
    preview = one(db, "SELECT preview_text FROM chunks")
    if kept < PUBLIC + 8:
        assert preview == lead + start and summary["cut_places"] == 0
        return
    marker = "[REDACTED:google_oauth_refresh]"
    assert preview == lead + marker
    assert queries(db) == ["y " * 400 + marker, "z " + marker]
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_plan_holds_no_value_and_is_private(db):
    add(db, "c", f"api_key={VALUE} and refresh_token={SLASHED}", tags=json.dumps(["x", VALUE]))
    at, summary = prepare(db)
    text = at.plan.read_text() + json.dumps(summary)
    # A tag is exactly the value: a plain hash of it would confirm a guess.
    assert mask.hashlib.sha256(VALUE.encode()).hexdigest() not in text
    key = at.undo.with_name(at.undo.name + ".key")
    assert key.stat().st_mode & 0o777 == 0o600 and json.loads(key.read_text())["key"] not in text
    for value in (VALUE, SLASHED):
        assert not any(value[start : start + 6] in text for start in range(len(value) - 5))
    assert at.plan.stat().st_mode & 0o777 == 0o600
    assert summary["values"] == 2


def test_every_row_is_read_when_pages_are_small_or_interrupted(db, monkeypatch):
    for index in range(9):
        add(db, f"c{index}", f"note {index} {VALUE}")
    add(db, "z", f"api_key={VALUE}")
    interrupted = []

    class Impatient:
        """The first read of every page is cut off, as a read past the limit would be."""

        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, params=()):
            if "LIMIT ?" in sql and params[-1] > 2:
                interrupted.append(params[-1])
                raise mask.apsw.InterruptError("read limit")
            return self.conn.execute(sql, params)

    timing = {}
    pages = list(mask._pages(Impatient(db.conn), "chunks", ["id", "content"], ["_rowid_"], timing))
    assert interrupted and max(map(len, pages)) <= 2
    assert sorted(texts[0] for page in pages for _, texts in page) == [f"c{i}" for i in range(9)] + ["z"]


def test_a_read_past_the_limit_is_cut_off(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    monkeypatch.setattr(mask, "PAGE_LIMIT_SECONDS", -1.0)
    monkeypatch.setattr(mask, "PAGE_LIMIT_CHECK_STEPS", 1)
    with pytest.raises(ScrubAtRestError) as refused:
        prepare(db)
    assert refused.value.reason == "read-limit"


def test_a_value_in_an_id_blocks_the_run(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, f"note-{VALUE}", "ordinary")
    at, summary = prepare(db)
    assert summary["blocked_places_by_column"]["chunks.id"] == 1
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "blocked-places"


# ── Applying ────────────────────────────────────────────────────────────


def test_every_copy_changes_together_and_nothing_else_does(db):
    from brainlayer.pipeline.secret_scrub import scrub_secrets
    from brainlayer.scrub_at_rest import _content_fields

    old = f"note api_key={VALUE} about widgets"
    tags = json.dumps(["deploy", VALUE])
    add(db, "c", old, vector=True, summary=f"uses {VALUE} here", tags=tags, preview_text="kept as is")
    add(db, "other", "ordinary widgets text", vector=True)
    pointers = list(db.conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY chunk_id"))
    untouched = repr(list(db.conn.execute("SELECT * FROM chunks WHERE id='other'")))
    at, _, report = run(db)

    new = "note api_key=[REDACTED:assignment] about widgets"
    row = db.conn.execute("SELECT content,summary,tags,preview_text FROM chunks WHERE id='c'").fetchone()
    assert row == (new, "uses [REDACTED:assignment] here", '["deploy", "[REDACTED:assignment]"]', "kept as is")
    fields = _content_fields(new, "2026-03-01")
    assert db.conn.execute(f"SELECT {','.join(fields)} FROM chunks WHERE id='c'").fetchone() == tuple(fields.values())
    # A second reading of the same session is scrubbed to the same hash, so it merges.
    assert _content_fields(scrub_secrets(old).text, None)["content_hash"] == fields["content_hash"]
    for table in FTS[:2]:
        assert db.conn.execute(f"SELECT content,summary,tags FROM {table} WHERE chunk_id='c'").fetchone() == row[:3]
        assert one(db, f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", f'"{VALUE}"') == 0
        assert one(db, f"SELECT count(*) FROM {table} WHERE {table} MATCH 'widgets'") == 2
    assert sorted(r[0] for r in db.conn.execute("SELECT tag FROM chunk_tags")) == ["[REDACTED:assignment]", "deploy"]
    assert list(db.conn.execute("SELECT * FROM chunk_fts_rowids ORDER BY chunk_id")) == pointers
    assert repr(list(db.conn.execute("SELECT * FROM chunks WHERE id='other'"))) == untouched
    assert report["whole_plan_applied"] and report["committed"] and at.undo.stat().st_mode & 0o777 == 0o600
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_both_vectors_are_replaced_and_found_by_meaning(db):
    add(db, "c", f"api_key={VALUE}", vector=True)
    add(db, "no-vector", f"password={VALUE}")
    add(db, "other", "ordinary", vector=True)
    _, _, report = run(db)
    vector = serialize_f32(fake_embed(["api_key=[REDACTED:assignment]"])[0])
    assert (report["vectors_replaced"], report["vectors_removed"]) == (1, 0)
    assert bytes(one(db, "SELECT embedding FROM chunk_vectors WHERE chunk_id='c'")) == vector
    binary = one(db, "SELECT embedding FROM chunk_vectors_binary WHERE chunk_id='c'")
    assert bytes(binary) == bytes(one(db, "SELECT vec_quantize_binary(?)", vector))
    assert one(db, "SELECT chunk_id FROM chunk_vectors WHERE embedding MATCH ? AND k=1", vector) == "c"
    assert one(db, "SELECT count(*) FROM chunk_vectors WHERE chunk_id='no-vector'") == 0


@pytest.mark.parametrize("drop_vectors", [False, True])
def test_a_vector_that_never_saw_the_value_is_kept(db, drop_vectors):
    from brainlayer.embeddings import MAX_PASSAGE_CHARS

    old = "long text " * (MAX_PASSAGE_CHARS // 10 + 1) + f"api_key={VALUE}"
    add(db, "c", old, vector=True)
    vectors = dump(db)["chunk_vectors"], dump(db)["chunk_vectors_binary"]
    at, summary, report = run(db, drop_vectors=drop_vectors)
    assert VALUE not in content(db, "c")
    assert (dump(db)["chunk_vectors"], dump(db)["chunk_vectors_binary"]) == vectors
    assert [report[f"vectors_{what}"] for what in ("replaced", "removed", "kept")] == [0, 0, 1]
    assert undo(db, at, summary["rows"])["complete"] and content(db, "c") == old
    assert (dump(db)["chunk_vectors"], dump(db)["chunk_vectors_binary"]) == vectors


def test_dropped_vectors_leave_a_gap_the_pending_job_fills(db):
    from brainlayer.reembed_backfill import fetch_unvectored_batch

    add(db, "c", f"api_key={VALUE}", vector=True)
    before = dump(db)
    at, summary, report = run(db, drop_vectors=True)
    assert report["vectors_removed"] == 1
    assert [chunk.chunk_id for chunk in fetch_unvectored_batch(db, batch_size=5)] == ["c"]
    assert one(db, "SELECT count(*) FROM chunk_vectors_binary") == 0
    undo(db, at, summary["rows"])
    assert bytes(one(db, "SELECT embedding FROM chunk_vectors")) == serialize_f32([1.0] * 1024)
    assert dump(db)["chunk_vectors_binary"] == before["chunk_vectors_binary"]


@pytest.mark.parametrize("count, table", [(1, "chunk_vectors"), (2, "chunk_vectors_binary")])
def test_undo_checks_all_saved_vectors_before_writing(db, monkeypatch, count, table):
    for i in range(count):
        add(db, str(i), f"api_key={VALUE} row {i}", vector=True)
    at, summary, _ = run(db)
    masked = dump(db)
    data = json.loads(at.undo.read_text())
    rows = [row for row in data["rows"] if row.get("vectors")]
    assert len(rows) == count
    saved = rows[-1]["vectors"]
    raw = bytearray(base64.b64decode(saved[table], validate=True))
    raw[0] ^= 1
    saved[table] = base64.b64encode(raw).decode("ascii")
    size = at.undo.stat().st_size
    at.undo.write_text(json.dumps(data))
    assert at.undo.stat().st_size == size and at.undo.stat().st_mode & 0o777 == 0o600
    writes = []
    write_row = mask._write_row

    def record_write(*args):
        writes.append(True)
        return write_row(*args)

    monkeypatch.setattr(mask, "_write_row", record_write)
    with pytest.raises(ScrubAtRestError) as refused:
        undo(db, at, summary["rows"])
    assert refused.value.reason == "invalid-undo-vectors"
    assert not writes and dump(db) == masked


@pytest.mark.parametrize("missing", ["manifest", "digest", "vectors"])
def test_undo_refuses_incomplete_vector_records(db, missing):
    add(db, "c", f"api_key={VALUE}", vector=True)
    at, _, _ = run(db)
    data = json.loads(at.undo.read_text())
    if missing == "manifest":
        del data["vector_sha256"]
    elif missing == "digest":
        del next(iter(data["vector_sha256"].values()))["chunk_vectors"]
    else:
        del next(row for row in data["rows"] if "vectors" in row)["vectors"]
    at.undo.write_text(json.dumps(data))
    assert refusal(mask.undo, db.db_path, at.undo) == "invalid-undo-vectors"


@pytest.mark.parametrize("legacy", [False, True])
def test_undo_vector_round_trip(db, capsys, legacy):
    for i in range(2):
        add(db, str(i), f"api_key={VALUE} row {i}", vector=True)
    before = dump(db)
    at, summary, _ = run(db)
    data = json.loads(at.undo.read_text())
    assert data["format"] == "brainlayer-mask-undo-3"
    assert len(data["vector_sha256"]) == 2
    for index, digests in data["vector_sha256"].items():
        vectors = data["rows"][int(index)]["vectors"]
        assert set(digests) == {"chunk_vectors", "chunk_vectors_binary"}
        assert digests == {t: hashlib.sha256(base64.b64decode(raw)).hexdigest() for t, raw in vectors.items()}
    if legacy:
        data["format"] = "brainlayer-mask-undo-2"
        del data["vector_sha256"]
        at.undo.write_text(json.dumps(data))
    assert mask.verify(db.db_path, at.undo)["clean"]
    assert mask.forget_undo(at.undo)["dry_run"]
    preview = mask.undo(db.db_path, at.undo)
    assert preview["would_change_rows"]["chunks"] == 2 and preview["vectors_checked"] is not legacy
    assert capsys.readouterr().err.count("Saved vectors cannot be checked") == int(legacy)
    done = undo(db, at, summary["rows"])
    assert done["vectors_restored"] == 2 and done["vectors_checked"] is not legacy
    assert capsys.readouterr().err.count("Saved vectors cannot be checked") == int(legacy)
    assert dump(db) == before


def test_failed_embedding_refuses_before_anything_is_written(db, monkeypatch):
    def fail(texts):
        raise RuntimeError(texts[0])

    add(db, "c", f"api_key={VALUE}", vector=True)
    at, summary = prepare(db)
    before = dump(db)
    monkeypatch.setattr(mask, "_embed", fail)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "embedding-failed" and not at.undo.exists() and dump(db) == before


def test_a_row_changed_after_the_scan_is_skipped_with_its_copies(db):
    add(db, "changed", f"api_key={VALUE} one", vector=True)
    add(db, "same", f"api_key={VALUE} two")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks SET content=? WHERE id='changed'", (f"api_key={VALUE} edited",))
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])  # the planned total is no longer what would change
    assert refused.value.reason == "expected-row-count-mismatch" and not at.undo.exists()
    now = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert now["expect_rows"] == 3 and now["skipped"] == [
        {"table": "chunks", "row": {"id": "changed"}, "changed": ["row"]}
    ]
    report = apply(db, at, now["expect_rows"])
    assert content(db, "changed") == f"api_key={VALUE} edited"
    assert content(db, "same") == "api_key=[REDACTED:assignment] two"
    assert report["skipped_rows"] == {"chunks": 1, "chunks_fts": 1, "chunks_fts_trigram": 1}
    left = mask.verify(db.db_path, at.undo)
    assert not report["whole_plan_applied"] and not left["clean"] and left["places_left"]["chunks.content"] == 1


def test_a_chunk_and_its_search_copy_never_part(db):
    add(db, "c", f"api_key={VALUE} text", summary=f"about {VALUE} too")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks_fts SET summary='drifted' WHERE chunk_id='c'")
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "nothing-to-change"
    assert VALUE in content(db, "c") and VALUE in one(db, "SELECT content FROM chunks_fts_trigram")


def test_search_copies_that_moved_are_still_found(db):
    add(db, "c", f"api_key={VALUE} text")
    at, summary = prepare(db)
    add(db, "later", "ordinary")
    db.conn.execute("UPDATE chunks SET tags='[\"new\"]' WHERE id='c'")  # rewrites its search copies at new rows
    assert apply(db, at, summary["rows"])["whole_plan_applied"]
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_a_writer_during_the_transaction_waits_and_is_kept(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    real, seen = mask._write_undo, {}
    insert = (
        "import sqlite3, sys; c = sqlite3.connect(sys.argv[1], timeout=float(sys.argv[3])); "
        "c.execute('INSERT INTO injection_events(query) VALUES(?)', (sys.argv[2],)); c.commit()"
    )

    def during(path, text):
        db.close()  # so that only the masking transaction can hold the lock
        assert kernel_says_store_is_open(path.parent / "copy.db")
        impatient = outside(insert, db.db_path, "impatient", 0)
        seen["impatient"] = b"locked" in impatient.communicate(timeout=60)[1]
        seen["patient"] = outside(insert, db.db_path, "patient", 30)
        with pytest.raises(subprocess.TimeoutExpired):
            seen["patient"].wait(1)  # still waiting for this transaction
        real(path, text)

    monkeypatch.setattr(mask, "_write_undo", during)
    assert apply(db, at, summary["rows"])["whole_plan_applied"]
    assert seen["patient"].wait(60) == 0
    after = mask.apsw.Connection(str(db.db_path))
    assert seen["impatient"] and list(after.execute("SELECT query FROM injection_events")) == [("patient",)]


def test_replaced_store_files_abort_everything(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)
    real = mask._write_undo

    def replaced(path, text):
        real(path, text)
        monkeypatch.setattr(mask, "_wal_files", lambda path: [1, 1])

    monkeypatch.setattr(mask, "_write_undo", replaced)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "store-files-replaced" and refused.value.outcome["committed"] is False
    assert dump(db) == before


@pytest.mark.parametrize("trap", ["row", "insert", "trigger"])
def test_a_write_outside_the_plan_aborts_everything(db, monkeypatch, trap):
    add(db, "c", f"api_key={VALUE}")
    add(db, "other", "ordinary")
    at, summary = prepare(db)
    before = dump(db)
    real = mask._write_row

    def write(conn, watch, *rest):
        if trap == "row":
            conn.execute("UPDATE chunks SET importance=1 WHERE id='other'")
        elif trap == "insert":
            conn.execute("INSERT INTO injection_events(query) VALUES('x')")
        else:
            conn.config(mask.apsw.SQLITE_DBCONFIG_ENABLE_TRIGGER, 1)
        real(conn, watch, *rest)

    monkeypatch.setattr(mask, "_write_row", write)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"])
    assert refused.value.reason == "unexpected-write" and refused.value.outcome["committed"] is False
    assert dump(db) == before and not at.undo.exists()


def test_text_that_is_not_valid_utf8_survives_masking_and_undo(db):
    raw = b"api_key=" + VALUE.encode() + b" \xff\xfe tail"
    db.conn.execute("INSERT INTO injection_events(query) VALUES(CAST(? AS TEXT))", (raw,))
    at, summary, _ = run(db)
    query = "SELECT CAST(query AS BLOB) FROM injection_events"
    assert bytes(one(db, query)) == b"api_key=[REDACTED:assignment] \xff\xfe tail"
    undo(db, at, summary["rows"])
    assert bytes(one(db, query)) == raw


KILL = """
import os, signal, sys
from pathlib import Path
from brainlayer import mask_at_rest as mask
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
real_undo, real_checkpoint, calls = mask._write_undo, mask._checkpoint, []
def write_undo(path, text):
    real_undo(path, text)
    if sys.argv[4] == "before": die()
def checkpoint(store):
    calls.append(1)
    if len(calls) == 2: die()
    real_checkpoint(store)
mask._write_undo, mask._checkpoint = write_undo, checkpoint
db, plan, undo = map(Path, sys.argv[1:4])
mask.apply_plan(db, plan, undo, apply=True, expect_rows=int(sys.argv[5]))
"""


@pytest.mark.parametrize("moment", ["before", "after"])
def test_killed_around_the_commit(db, moment):
    add(db, "c", f"api_key={VALUE} text")
    at, summary = prepare(db)
    before = dump(db)
    db.close()
    args = [db.db_path, at.plan, at.undo, moment, summary["rows"]]
    command = [sys.executable, "-c", textwrap.dedent(KILL), *map(str, args)]
    done = subprocess.run(command, capture_output=True, check=False)
    assert done.returncode == -signal.SIGKILL, done.stderr.decode()[-500:]
    again = VectorStore(db.db_path)
    try:
        assert one(again, "PRAGMA integrity_check") == "ok"
        masked = moment == "after"
        assert (VALUE not in content(again, "c")) is masked
        # The undo file was on disk before the commit, and is safe to use in both cases.
        result = undo(again, at, summary["rows"] if masked else 0)
        assert sum(result["rows"].values()) == (summary["rows"] if masked else 0)
        assert result["already_original_rows"] == (0 if masked else summary["rows"]) and result["complete"]
        assert dump(again) == before
    finally:
        again.close()


# ── Undo ────────────────────────────────────────────────────────────────


def test_undo_restores_exactly_and_newer_rows_survive(db):
    tags = json.dumps([VALUE])
    add(db, "c", f"api_key={VALUE} about widgets", vector=True, summary=f"uses {VALUE} here", tags=tags)
    add(db, "op", f"password: {VALUE} op", content_class="operational")
    add_query(db, f"find {VALUE} now")
    before = dump(db)
    at, summary, _ = run(db)
    assert dump(db) != before

    add(db, "newer", "written after the masking", vector=True)
    add_query(db, "newer query")
    assert mask.undo(db.db_path, at.undo)["would_change_rows"]["chunks"] == 2  # a dry run by default
    assert VALUE not in content(db, "c")
    result = undo(db, at, summary["rows"])
    assert result["complete"] and result["vectors_restored"] == 1

    assert content(db, "newer") == "written after the masking"
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'masking'") == 1
    assert one(db, "SELECT count(*) FROM chunk_vectors WHERE chunk_id='newer'") == 1
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", f'"{VALUE}"') == 1
    db.conn.execute("DELETE FROM chunks WHERE id='newer'")
    db._delete_chunk_vector(db.conn, "newer")
    db.conn.execute("DELETE FROM injection_events WHERE query='newer query'")
    after = dump(db)
    assert {name for name in before if after[name] != before[name]} == set()
    assert at.undo.exists()  # never removed by itself


def test_undo_leaves_a_row_that_was_edited_after_the_masking(db):
    add(db, "edited", f"api_key={VALUE} one")
    add(db, "same", f"api_key={VALUE} two")
    at, summary, _ = run(db)
    db.conn.execute("UPDATE chunks SET content='rewritten by hand' WHERE id='edited'")
    with pytest.raises(ScrubAtRestError) as refused:
        undo(db, at, summary["rows"])
    assert refused.value.reason == "expected-row-count-mismatch"
    result = undo(db, at, 3)
    assert result["skipped_rows"] == {"chunks": 1, "chunks_fts": 1, "chunks_fts_trigram": 1}
    assert [item["row"] for item in result["skipped"]] == [{"id": "edited"}]
    assert content(db, "edited") == "rewritten by hand" and content(db, "same") == f"api_key={VALUE} two"


def test_undo_finds_chunks_after_their_rows_were_renumbered(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary, _ = run(db)
    db.conn.execute("UPDATE chunks SET _rowid_ = _rowid_ + 100")  # as a VACUUM may do
    assert undo(db, at, summary["rows"])["complete"]
    assert content(db, "c") == f"api_key={VALUE}"


# ── The other rollbacks in the store ────────────────────────────────────


def test_index_repair_rollback_brings_no_value_back(db):
    add(db, "c", f"api_key={VALUE} text")
    # A second, stale document: the repair deletes it and keeps its text for a rollback.
    db.conn.execute("INSERT INTO chunks_fts(content,chunk_id) VALUES(?,'c')", (f"stale copy of {VALUE} here",))
    code = "import sys; from brainlayer.index_completeness import "
    outside_ok(code + "repair_index_completeness as f; f(sys.argv[1], git_sha='0' * 40, apply=True)", db.db_path)
    assert one(db, "SELECT count(*) FROM index_completeness_preimage WHERE instr(payload,?)", VALUE)
    at, summary, _ = run(db)
    assert summary["rows_by_table"]["index_completeness_preimage"]
    outside_ok(code + "rollback_repair as f; f(sys.argv[1])", db.db_path)
    stale = "stale copy of [REDACTED:assignment] here"
    assert one(db, "SELECT count(*) FROM chunks_fts WHERE content=?", stale) == 1
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_duplicate_merge_rollback_brings_no_value_back(db):
    text = "the same memory text in both rows"
    add(db, "rich", text, conversation_id="s", key_facts="[]", tags="[]", intent="i", importance=5)
    add(db, "poor", text, conversation_id="s", summary=f"api_key={VALUE}")
    code = "import sys; from brainlayer.dedupe_merge import "
    outside_ok(code + "merge_duplicates as f; f(sys.argv[1], git_sha='0' * 40, apply=True)", db.db_path)
    kept = [r[0] for r in db.conn.execute("SELECT id FROM dedupe_merge_preimage WHERE instr(summary,?)", (VALUE,))]
    assert kept
    db.conn.execute("UPDATE chunks SET summary='gone from here'")
    at, summary, _ = run(db)
    assert summary["rows_by_table"] == {"dedupe_merge_preimage": len(kept)}
    outside_ok(code + "rollback_migration as f; f(sys.argv[1])", db.db_path)
    assert one(db, "SELECT summary FROM chunks WHERE id=?", kept[0]) == "api_key=[REDACTED:assignment]"
    assert mask.verify(db.db_path, at.undo)["clean"]


# ── Refusals ────────────────────────────────────────────────────────────


def test_apply_is_a_dry_run_unless_told(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)
    result = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert result["dry_run"] and sum(result["would_change_rows"].values()) == summary["rows"]
    assert dump(db) == before and not at.undo.exists()


@pytest.mark.parametrize("rows", [None, 0, 99])
def test_apply_needs_the_expected_row_total(db, rows):
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    before = dump(db)
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, rows)
    assert refused.value.reason.startswith("expected-row-count") and dump(db) == before


def test_a_plan_for_another_file_is_refused(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    db.conn.execute("VACUUM INTO ?", (str(tmp_path / "twin.db"),))
    with pytest.raises(ScrubAtRestError) as refused:
        mask.apply_plan(tmp_path / "twin.db", at.plan, at.undo, apply=True, expect_rows=summary["rows"])
    assert refused.value.reason == "plan-db-mismatch"


@pytest.mark.parametrize("place,refuses", [("seen", True), ("ignored", False), (".git", True)])
def test_undo_file_is_refused_where_git_could_pick_it_up(db, tmp_path, place, refuses):
    repo = tmp_path / "repo"
    (repo / "seen").mkdir(parents=True)
    (repo / "ignored").mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_clean_git_env())
    (repo / ".gitignore").write_text("ignored/\n")
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    key = at.undo.with_name(at.undo.name + ".key").read_text()
    at.undo = repo / place / "undo.json"
    if not refuses:
        private = at.undo.with_name(at.undo.name + ".key")
        private.write_text(key)
        private.chmod(0o600)
        assert mask.apply_plan(db.db_path, at.plan, at.undo)["dry_run"]
        return
    with pytest.raises(ScrubAtRestError) as refused:
        mask.apply_plan(db.db_path, at.plan, at.undo)
    assert refused.value.reason == "undo-path-not-ignored"


def test_verify_fails_when_it_cannot_know_a_value(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, "gone", f"api_key={made_up(9)}")
    at, summary = prepare(db)
    db.conn.execute("UPDATE chunks SET content='edited' WHERE id='gone'")
    assert summary["rows"] == 6
    apply(db, at, 3)
    left = mask.verify(db.db_path, at.undo)
    assert left["values_not_in_undo_file"] == 1 and not left["clean"]


@pytest.mark.parametrize("approval", [None, "", "yes"])
@pytest.mark.parametrize("command", ["apply", "undo"])
def test_the_live_store_needs_a_named_approval(db, live_guard, command, approval):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    if command == "undo":
        empty = {"rows": [], "chunks": {}, "key": "", "db": mask._store_identity(db.db_path)}
        at.undo.write_text(json.dumps({"format": mask.UNDO_FORMAT, **empty}))
        at.undo.chmod(0o600)
    before = dump(db)
    with pytest.raises(ScrubAtRestError) as refused:
        if command == "apply":
            apply(db, at, summary["rows"], live_approval=approval)
        else:
            undo(db, at, 0, live_approval=approval)
    assert refused.value.reason == "live-approval-required"
    assert live_guard.events == [] and dump(db) == before


def test_a_live_run_stops_services_holds_both_locks_and_resumes(db, live_guard, monkeypatch, tmp_path):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    real, held = mask._write_undo, {}

    def during(path, text):
        held["stopped"] = bool(live_guard.loaded) and not any(live_guard.loaded.values())
        for name in (tmp_path / "backups/.backup.lock", db.db_path.parent / ".maintenance.lock"):
            with open(name, "a+b") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held["locks"] = True
        real(path, text)

    monkeypatch.setattr(mask, "_write_undo", during)
    result = apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert result["whole_plan_applied"] and held == {"stopped": True, "locks": True}
    assert json.loads(at.undo.read_text())["approval"] == APPROVAL
    stopped = {e[1] for e in live_guard.events if e[0] == "stop"}
    assert stopped and stopped - {"enrichment"} == {e[1] for e in live_guard.events if e[0] == "resume"}


def test_a_live_run_without_a_verified_backup_is_refused(db, live_guard):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    live_guard.backup.unlink()
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert refused.value.reason == "verified-backup-required" and live_guard.events == []


def test_a_running_backup_refuses_before_any_service_stops(db, live_guard, tmp_path):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    (tmp_path / "backups").mkdir()
    with open(tmp_path / "backups/.backup.lock", "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ScrubAtRestError) as refused:
            apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert refused.value.reason == "backup-running" and live_guard.events == []


@pytest.mark.parametrize("command", ["scrub-at-rest", "mask-at-rest"])
@pytest.mark.parametrize("fault", ["listing", "stat", "missing"])
def test_writer_queue_admission(db, live_guard, tmp_path, monkeypatch, command, fault):  # noqa: F811
    from pathlib import Path

    from brainlayer import maintenance, scrub_at_rest

    queue = tmp_path / "private-queue"
    entry = queue / "private-entry.jsonl"
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(queue))
    monkeypatch.delenv("BRAINLAYER_SUPERVISOR_SOCKET", raising=False)
    monkeypatch.setattr(scrub_at_rest, "supervisor_owns_jobs", lambda: False)
    monkeypatch.setattr(maintenance, "_run_gates", live_guard.real_run_gates)
    quiet_window = maintenance._check_quiet_window
    scans, stats, services = [], [], []
    scan, stat = os.scandir, Path.stat

    def check_window(config):
        quiet_window(config)
        config.idle_sample_seconds = 0
        # A publication can arrive after masking's initial empty-queue check.
        if fault != "missing":
            queue.mkdir()
            entry.write_text("private contents")

    def scan_queue(path):
        if path == queue or path == str(queue):
            scans.append(path)
            if fault == "listing":
                raise PermissionError("private detail", str(queue))
        return scan(path)

    def stat_entry(path, *args, **kwargs):
        if path == entry and fault == "stat":
            stats.append(path)
            raise PermissionError("private detail", str(entry))
        return stat(path, *args, **kwargs)

    def stop(names, booted_out):
        services.append("stop")
        live_guard.loaded.update(dict.fromkeys(names, False))

    def resume(*args):
        services.append("resume")
        return []

    monkeypatch.setattr(maintenance, "_check_quiet_window", check_window)
    monkeypatch.setattr(maintenance, "_quiesce_services", stop)
    monkeypatch.setattr(maintenance, "_resume_services", resume)
    args = ["--db", str(db.db_path)]
    if command == "mask-at-rest":
        add(db, "k", f"api_key={VALUE}")
        at, summary = prepare(db)
        args = ["apply", *args, "--plan", str(at.plan), "--undo-file", str(at.undo), "--apply"]
        args += ["--live-approval", APPROVAL, "--expect-rows", str(summary["rows"])]
    else:
        args += ["--allow-live-db", "--expect-rows", str(live_guard.total)]

    original = content(db, "c")
    before, version = dump(db), one(db, "PRAGMA data_version")
    monkeypatch.setattr(os, "scandir", scan_queue)
    monkeypatch.setattr(Path, "stat", stat_entry)
    result = CliRunner().invoke(app, [command, *args])
    assert scans and bool(stats) == (fault == "stat")
    payload = json.loads(result.stdout)
    if fault == "missing":
        assert result.exit_code == 0
        assert services == ["stop", "resume"]
        if command == "mask-at-rest":
            assert payload["whole_plan_applied"] and payload["committed"]
            assert VALUE not in content(db, "k")
        else:
            assert payload["tables"]["chunks"]["rows"] == 1
            assert original != content(db, "c")
        return

    assert result.exit_code == 1
    assert payload["cause"] == "maintenance-abort" and payload["gate"] == "queue-idle"
    assert services == []
    assert one(db, "PRAGMA data_version") == version and dump(db) == before
    if command == "mask-at-rest":
        assert not payload["committed"] and not payload["undo_file_written"] and not at.undo.exists()
    for private in (str(tmp_path), queue.name, entry.name, "private detail", "private contents", original, VALUE):
        assert private not in result.output


def test_command_line_round_trip_prints_no_value(db):
    add(db, "c", f"api_key={VALUE}")
    add_query(db, VALUE)
    at = files(db)
    out = []

    def cli(*args, code=0):
        result = CliRunner().invoke(app, ["mask-at-rest", *map(str, args)])
        out.append(result.output)
        assert result.exit_code == code, result.output
        return json.loads(result.stdout.strip().splitlines()[-1])

    base = ["--db", db.db_path]
    rows = cli("prepare", *base, "--plan", at.plan, "--undo-file", at.undo)["rows"]
    write = ["--undo-file", at.undo, "--apply", "--expect-rows"]
    assert cli("apply", *base, "--plan", at.plan, "--undo-file", at.undo)["dry_run"]
    assert cli("apply", *base, "--plan", at.plan, *write, rows + 1, code=1)["committed"] is False
    assert cli("apply", *base, "--plan", at.plan, *write, rows)["committed"]
    assert "HOLDS THE OLD VALUES" in out[-1]
    assert cli("verify", *base, "--undo-file", at.undo)["clean"]
    assert cli("undo", *base, *write, rows)["complete"]
    assert not cli("verify", *base, "--undo-file", at.undo, code=1)["clean"]
    assert VALUE[:8] not in "".join(out)


# ── Undo touches only what apply changed ────────────────────────────────


def refusal(call, *args, **options):
    with pytest.raises(ScrubAtRestError) as refused:
        call(*args, **options)
    return refused.value.reason


def test_undo_is_refused_for_another_store(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    add_query(db, f"find {VALUE} now")
    at, summary, _ = run(db)
    twin = tmp_path / "twin.db"
    db.conn.execute("VACUUM INTO ?", (str(twin),))
    assert refusal(mask.undo, twin, at.undo) == "undo-db-mismatch"  # the dry run too
    options = {"apply": True, "expect_rows": summary["rows"]}
    assert refusal(mask.undo, twin, at.undo, **options) == "undo-db-mismatch"
    other = VectorStore(twin)
    try:
        assert queries(other) == ["find [REDACTED:assignment] now"]
        args = ["mask-at-rest", "undo", "--db", twin, "--undo-file", at.undo, "--apply", "--expect-rows"]
        result = CliRunner().invoke(app, [*map(str, args), str(summary["rows"]), "--restored-store"])
        assert result.exit_code == 0 and json.loads(result.stdout.splitlines()[-1])["complete"]
        assert queries(other) == [f"find {VALUE} now"]
    finally:
        other.close()


def test_undo_leaves_a_new_row_that_reuses_a_row_number(db):
    db.conn.execute("INSERT INTO injection_events(session_id,query) VALUES('old',?)", (f"api_key={VALUE}",))
    at, _, _ = run(db)
    masked = queries(db)[0]
    db.conn.execute("DELETE FROM injection_events")
    db.conn.execute("INSERT INTO injection_events(session_id,query) VALUES('new',?)", (masked,))
    result = undo(db, at, 0)
    assert queries(db) == [masked] and not result["complete"]
    assert result["skipped"] == [{"table": "injection_events", "row": {"id": 1}, "changed": ["row"]}]


@pytest.fixture(params=["declared key", "row number only"])
def numbered(request, db):
    """A table whose rows are known by a number, with one labelled value, and one other planned chunk."""
    table = "injection_events"
    if request.param == "row number only":
        table = "some_log"
        db.conn.execute("CREATE TABLE some_log(session_id TEXT, query TEXT, uses INTEGER, ratio REAL, raw BLOB)")
    write = f"INSERT INTO {table}(session_id,query) VALUES(?,?)"
    db.conn.execute(write, ("old", f"api_key={VALUE}"))
    add(db, "c", f"api_key={VALUE}")

    def replace():
        db.conn.execute(f"DELETE FROM {table}")
        db.conn.execute(write, ("new", f"api_key={VALUE}"))
        assert one(db, f"SELECT _rowid_ FROM {table}") == 1  # the number is used again

    def rows():
        return list(db.conn.execute(f"SELECT session_id,query FROM {table}"))

    name = {"id": 1} if table == "injection_events" else {"_rowid_": 1}
    return SimpleNamespace(table=table, replace=replace, rows=rows, name=name)


def test_apply_leaves_a_new_row_that_reuses_a_row_number(db, numbered):
    at, summary = prepare(db)
    numbered.replace()
    before = dump(db)
    assert refusal(apply, db, at, summary["rows"]) == "expected-row-count-mismatch" and dump(db) == before
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert dry["skipped"] == [{"table": numbered.table, "row": numbered.name, "changed": ["row"]}]
    report = apply(db, at, dry["expect_rows"])
    assert numbered.rows() == [("new", f"api_key={VALUE}")] and content(db, "c") == "api_key=[REDACTED:assignment]"
    assert report["skipped"] == dry["skipped"] and not report["whole_plan_applied"]


def test_a_row_replaced_just_before_the_lock_is_not_masked(db, numbered, monkeypatch):
    at, summary = prepare(db)
    real = mask._new_vectors

    def replaced_meanwhile(*args):
        numbered.replace()
        return real(*args)

    monkeypatch.setattr(mask, "_new_vectors", replaced_meanwhile)
    assert refusal(apply, db, at, summary["rows"]) == "expected-row-count-mismatch" and not at.undo.exists()
    assert numbered.rows() == [("new", f"api_key={VALUE}")] and content(db, "c") == f"api_key={VALUE}"


def test_a_row_replaced_while_prepare_reads_is_not_masked(db, numbered, monkeypatch):
    real, done = mask._anchor, []

    def replaced_meanwhile(conn, table, key, cells):
        if table == numbered.table and not done:
            done.append(numbered.replace())
        return real(conn, table, key, cells)

    monkeypatch.setattr(mask, "_anchor", replaced_meanwhile)
    at, summary = prepare(db)
    assert done and refusal(apply, db, at, summary["rows"]) == "expected-row-count-mismatch"
    assert numbered.rows() == [("new", f"api_key={VALUE}")]


def test_a_planned_row_known_by_a_number_is_masked_and_put_back(db, numbered):
    before = dump(db)
    at, summary, report = run(db)
    assert report["whole_plan_applied"] and numbered.rows() == [("old", "api_key=[REDACTED:assignment]")]
    assert undo(db, at, summary["rows"])["complete"] and dump(db) == before


def test_only_rows_known_by_a_number_need_their_other_columns_unchanged(db):
    entity = "INSERT INTO kg_entities(id,entity_type,name,metadata) VALUES('e1','tool',?,'{}')"
    db.conn.execute(entity, (f"made {VALUE}",))
    add(db, "c", f"api_key={VALUE}", tags=json.dumps([VALUE]))
    session = "INSERT INTO session_enrichments(session_id,session_summary,message_count) VALUES('s',?,1)"
    db.conn.execute(session, (f"about {VALUE}",))
    at, _ = prepare(db)
    rows = json.loads(at.plan.read_text())["rows"]
    assert {row["table"] for row in rows if "others" in row} == {"session_enrichments"}
    assert {"chunks", "chunk_tags", "chunks_fts", "kg_entities", "kg_entities_fts"} < {row["table"] for row in rows}
    db.conn.execute("UPDATE kg_entities SET description='new'")
    db.conn.execute("UPDATE chunks SET retrieval_count=7")
    db.conn.execute("UPDATE session_enrichments SET message_count=2")
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert [item["table"] for item in dry["skipped"]] == ["session_enrichments"]


@pytest.mark.parametrize("version", [2, 4, 5])  # 4 and 5 could mask a personal number
def test_a_plan_from_before_this_check_is_refused(db, version):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    plan = json.loads(at.plan.read_text())
    at.plan.write_text(json.dumps({**plan, "format": f"brainlayer-mask-plan-{version}"}))
    assert refusal(apply, db, at, summary["rows"]) == "invalid-file"


def tags_of(db, chunk_id):
    return [r[0] for r in db.conn.execute("SELECT tag FROM chunk_tags WHERE chunk_id=? ORDER BY tag", (chunk_id,))]


def test_undo_never_writes_into_another_chunks_tag(db):
    add(db, "a", f"api_key={VALUE}")
    add(db, "c", "ordinary", tags=json.dumps([VALUE]))
    at, _, _ = run(db)
    db.conn.execute("UPDATE chunks SET tags='[]' WHERE id='c'")
    add(db, "new", "written later", tags='["[REDACTED:assignment]"]')
    result = undo(db, at, 3)
    assert tags_of(db, "new") == ["[REDACTED:assignment]"] and tags_of(db, "c") == []
    assert content(db, "a") == f"api_key={VALUE}"
    assert [item["row"] for item in result["skipped"]] == [{"id": "c"}]


def test_undo_finds_each_search_document_after_the_index_was_rebuilt(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, "d", f"api_key={SECOND}")  # masked, both read the same
    at, summary, _ = run(db)
    for table in ("chunks_fts", "chunks_fts_trigram", "chunk_fts_rowids"):
        db.conn.execute(f"DELETE FROM {table}")
    for chunk_id in ("d", "c"):  # the other order, so each takes the other's old row number
        db.conn.execute("UPDATE chunks SET content=content WHERE id=?", (chunk_id,))
    assert undo(db, at, summary["rows"])["complete"]
    for table in ("chunks", "chunks_fts", "chunks_fts_trigram"):
        name = "id" if table == "chunks" else "chunk_id"
        assert list(db.conn.execute(f"SELECT {name},content FROM {table} ORDER BY 1")) == [
            ("c", f"api_key={VALUE}"),
            ("d", f"api_key={SECOND}"),
        ]


def test_a_planned_row_is_looked_up_and_never_searched_for(db):
    add(db, "c", f"api_key={VALUE}", tags=json.dumps([VALUE]))
    at, _ = prepare(db)
    for row in json.loads(at.plan.read_text())["rows"]:
        for where, params in mask._candidates(db.conn, row):
            sql = f'EXPLAIN QUERY PLAN SELECT _rowid_ FROM "{row["table"]}" WHERE {where}'
            steps = [step[3] for step in db.conn.execute(sql, params)]
            assert all(step.startswith("SEARCH") or "VIRTUAL TABLE INDEX 0:=" in step for step in steps), steps


def test_a_chunk_and_its_tag_go_back_together_or_not_at_all(db):
    add(db, "c", f"api_key={VALUE}", tags=json.dumps([VALUE]))
    at, _, _ = run(db)
    db.conn.execute("UPDATE chunks SET content='edited by hand' WHERE id='c'")
    before = dump(db)
    assert not undo(db, at, 0)["complete"] and dump(db) == before


def test_tags_that_moved_to_new_row_numbers_are_still_restored(db):
    tags = json.dumps(["deploy", VALUE])
    add(db, "c", f"api_key={VALUE}", tags=tags)
    before = dump(db)
    at, summary, _ = run(db)
    add(db, "later", "ordinary", tags='["x"]')
    db.conn.execute("UPDATE chunks SET tags=tags WHERE id='c'")  # writes its tag rows again
    assert undo(db, at, summary["rows"])["complete"]
    assert tags_of(db, "c") == sorted(["deploy", VALUE])
    db.conn.execute("DELETE FROM chunks WHERE id='later'")
    assert dump(db)["chunks"] == before["chunks"]


@pytest.mark.parametrize(
    "change,named",
    [
        ("archive", ["archived_at", "vectors"]),
        ("supersede", ["superseded_by", "vectors"]),
        ("merge", ["aggregated_into", "archived_at"]),
        ("devector", ["vectors"]),
        ("reclass", ["content_class", "row", "search_documents"]),
        ("delete", ["gone", "row"]),
    ],
)
def test_undo_skips_and_names_a_chunk_that_moved_on(db, change, named):
    add(db, "c", f"api_key={VALUE}", vector=True, tags=json.dumps([VALUE]))
    add(db, "other", "ordinary")
    add(db, "same", f"password={VALUE}")
    at, _, _ = run(db)
    if change == "archive":
        db.archive_chunk("c")
    elif change == "supersede":
        db.supersede_chunk("c", "other")
    elif change == "merge":
        db.conn.execute("UPDATE chunks SET aggregated_into='other', archived_at='2026-12-24' WHERE id='c'")
    elif change == "devector":
        db._delete_chunk_vector(db.conn, "c")
    elif change == "reclass":
        db.conn.execute("UPDATE chunks SET content_class='operational' WHERE id='c'")
    else:
        db.conn.execute("DELETE FROM chunks WHERE id='c'")
    before = {name: [row for row in rows if "'same'" not in row] for name, rows in dump(db).items()}
    result = undo(db, at, 3)
    after = {name: [row for row in rows if "'same'" not in row] for name, rows in dump(db).items()}
    assert after == before and content(db, "same") == f"password={VALUE}"
    assert result["skipped"] == [{"table": "chunks", "row": {"id": "c"}, "changed": named}]


def test_undo_keeps_later_changes_to_fields_it_did_not_mask(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary, _ = run(db)
    db.conn.execute("UPDATE chunks SET importance=9, retrieval_count=4 WHERE id='c'")
    assert undo(db, at, summary["rows"])["complete"]
    row = db.conn.execute("SELECT content,importance,retrieval_count FROM chunks").fetchone()
    assert row == (f"api_key={VALUE}", 9, 4)


def test_undo_replaces_a_vector_that_filled_the_gap_apply_left(db):
    add(db, "c", f"api_key={VALUE}", vector=True)
    at, summary, _ = run(db, drop_vectors=True)
    db._upsert_chunk_vector(db.conn, "c", [0.25] * 1024)  # the pending-embed job
    assert undo(db, at, summary["rows"])["complete"]
    assert bytes(one(db, "SELECT embedding FROM chunk_vectors")) == serialize_f32([1.0] * 1024)


def test_an_entity_and_its_search_copy_go_back_together(db):
    add(db, "a", f"api_key={VALUE}")
    entity = "INSERT INTO kg_entities(id,entity_type,name,metadata) VALUES(?,'tool',?,'{}')"
    db.conn.execute(entity, ("e1", f"made {VALUE}"))
    before = dump(db)["kg_entities"]
    at, summary, _ = run(db)
    assert summary["rows_by_table"]["kg_entities"] == summary["rows_by_table"]["kg_entities_fts"] == 1
    db.conn.execute("UPDATE kg_entities SET description='new'")
    result = undo(db, at, 3)
    assert one(db, "SELECT name FROM kg_entities") == one(db, "SELECT name FROM kg_entities_fts")
    assert result["skipped"] == [{"table": "kg_entities", "row": {"id": "e1"}, "changed": ["row"]}]
    db.conn.execute("UPDATE kg_entities SET description=NULL")
    assert undo(db, at, 2)["already_original_rows"] == 3 and dump(db)["kg_entities"] == before


# ── What is left behind ─────────────────────────────────────────────────


def sampled(db, table="chunk_tags"):
    return " ".join(text for name, texts in mask._samples(db.conn) if name == table for text in texts)


def test_values_in_sqlites_own_samples_are_cleared_and_searched(db):
    for index in range(300):
        add(db, f"n{index}", f"ordinary {index}", tags=json.dumps([f"tag-{index}"]))
    for chunk_id in ("c", "d", "e"):  # the most frequent tag is always sampled
        add(db, chunk_id, f"api_key={VALUE}", tags=json.dumps([VALUE]))
    db.conn.execute("ANALYZE")
    kept = "SELECT count(*) FROM sqlite_stat4 WHERE tbl='schema_migrations'"
    assert VALUE in sampled(db)
    others = one(db, kept)
    at, _, report = run(db)
    assert VALUE not in sampled(db) and report["samples_cleared"] and one(db, kept) == others
    assert mask.verify(db.db_path, at.undo)["clean"]
    db.conn.execute("UPDATE chunks SET tags=? WHERE id IN ('c','d','e')", (json.dumps([VALUE]),))
    db.conn.execute("ANALYZE")
    db.conn.execute("UPDATE chunks SET tags='[]'")
    left = mask.verify(db.db_path, at.undo)
    assert not left["clean"] and list(left["places_left"]) == ["sqlite_stat4:chunk_tags"]


def test_an_old_sample_of_a_table_that_no_longer_holds_the_value_is_cleared(db):
    add(db, "c", f"api_key={VALUE}", tags=json.dumps([VALUE]))
    db.conn.execute("ANALYZE")
    db.conn.execute("UPDATE chunks SET tags='[]' WHERE id='c'")
    assert VALUE in sampled(db)
    at, summary, _ = run(db)
    assert "chunk_tags" not in summary["rows_by_table"] and VALUE not in sampled(db)
    assert mask.verify(db.db_path, at.undo)["clean"]


PUBLIC_STARTS = [
    ("lin_api_", 40),
    ("sk-ant-api03-", 40),
    ("sk-proj-", 40),
    ("github_pat_", 22),
    ("sk_live_", 24),
    ("sb_secret_", 24),
    ("ghp_", 36),
    ("AIzaSy", 33),
    ("1//0", 40),
]


@pytest.mark.parametrize("start,length", PUBLIC_STARTS)
def test_text_that_ends_in_a_public_start_is_left_alone(db, start, length):
    token = start + made_up(21, length)
    if start == "github_pat_":
        token += "_" + made_up(22, 40)
    harmless = f"Rotate every key that starts with {start}"
    add(db, "c", f"my_token = {token}")
    add(db, "harmless", harmless)
    add(db, "cut", f"it ends in {token[: len(start) + 8]}")
    at, summary, _ = run(db)
    assert summary["values"] == 1
    assert content(db, "harmless") == harmless
    assert content(db, "cut").startswith("it ends in [REDACTED:")
    assert mask.verify(db.db_path, at.undo)["clean"]
    db.conn.execute("UPDATE chunks SET content=? WHERE id='cut'", (f"it ends in {token[: len(start) + 8]}",))
    assert mask.verify(db.db_path, at.undo)["cut_places_left"]["chunks.content"] == 1


def test_a_jwt_header_alone_is_neither_chosen_nor_masked(db):
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    add(db, "c", f"access_token={header}.{made_up(23)}.{made_up(24)}")
    add(db, "header", f"auth_token={header}")
    harmless = f"Every HS256 JWT starts with {header}"
    add(db, "harmless", harmless)
    at, summary, _ = run(db)
    assert summary["values"] == 1 and content(db, "harmless") == harmless
    assert content(db, "header") == f"auth_token={header}"
    assert content(db, "c") == "access_token=[REDACTED:assignment]"
    assert mask.verify(db.db_path, at.undo)["clean"]


def test_a_longer_copy_of_a_cut_off_value_leaves_no_end(db):
    short = made_up(11, 31)
    full = short + "x9Y8z7W6v"
    add(db, "cut", f"api_key={short}")
    add(db, "full", f"the value is {full}. Next")
    add(db, "path", f"https://x.test/{short}/path?a=1")
    run(db)
    assert content(db, "full") == "the value is [REDACTED:assignment]. Next"
    assert content(db, "path") == "https://x.test/[REDACTED:assignment]/path?a=1"


# ── Personal numbers stay readable ──────────────────────────────────────


def digits(seed: int, length: int) -> str:
    return shaped(seed, "", "0123456789", length)


def checked(row: str) -> str:
    """The row of digits with the last digit that an ID or a card number needs."""
    return next(row + last for last in "0123456789" if personal_numbers._luhn(row + last))


def iban(row: str) -> str:
    bank = "NWBK" + row
    expanded = "".join(str(int(char, 36)) for char in bank + "GB00")
    return f"GB{98 - int(expanded) % 97:02d}{bank}"


def in_fours(row: str) -> str:
    return " ".join(row[at : at + 4] for at in range(0, len(row), 4))


# Made while the tests run, like every other value here.
NUMBERS = {
    "ID number": checked(digits(60, 8)),
    "bank account": digits(61, 8),
    "account number": digits(62, 9),
    "IBAN": iban(digits(63, 14)),
    "phone": "05" + digits(64, 8),
    "card": checked("4" + digits(65, 14)),
}


@pytest.mark.parametrize("collision", [True, False], ids=["same start", "unrelated"])
@pytest.mark.parametrize("place", ["end", "middle"])
@pytest.mark.parametrize("labelled", [True, False], ids=["label", "no label"])
@pytest.mark.parametrize("kind", NUMBERS)
def test_a_personal_number_that_a_password_starts_with_stays_readable(db, kind, labelled, place, collision):
    number = NUMBERS[kind]
    line = (f"{kind}: " if labelled else "we wrote down ") + number + (" and more" if place == "middle" else "")
    password = (number if collision else "") + made_up(66)
    add(db, "number", line)
    add_query(db, line)
    add(db, "password", f"password={password}")
    before = dump(db)
    at, summary = prepare(db)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    report = apply(db, at, dry["expect_rows"])
    kept = content(db, "number") == line and queries(db) == [line]
    assert kept
    assert content(db, "password") == "password=[REDACTED:assignment]"
    assert summary["rows"] == dry["expect_rows"] == sum(report["rows"].values())
    assert mask.verify(db.db_path, at.undo)["clean"]
    assert undo(db, at, dry["expect_rows"])["complete"]
    same = dump(db) == before
    assert same


@pytest.mark.parametrize("kept,masked", [(8, False), (10, False), (11, True), (20, True)])
def test_a_cut_off_password_that_starts_with_digits_needs_its_first_letter(db, kept, masked):
    # The first six digits stand apart from the rest, so they could be a number and stay.
    password = digits(67, 6) + "-" + digits(68, 3) + made_up(69)
    while not password[10].isalpha():
        password = password[:10] + password[11:]
    add(db, "c", f"password={password}")
    add_query(db, f"ends in {password[:kept]}")
    at, summary, report = run(db)
    right = queries(db) == [f"ends in {password[:6] + '[REDACTED:assignment]' if masked else password[:kept]}"]
    assert right
    assert mask.verify(db.db_path, at.undo)["clean"]
    db.conn.execute("UPDATE injection_events SET query=?", (f"ends in {password[:kept]}",))
    assert mask.verify(db.db_path, at.undo)["clean"] is not masked  # it sees what prepare would mask


@pytest.mark.parametrize("place,left", [("end", 4), ("middle", 0)])  # the chunk, its two search copies, the query
@pytest.mark.parametrize("kind", ["phone", "IBAN"])
def test_the_reports_count_the_numbers_that_were_left(db, kind, place, left):
    line = f"{kind} {NUMBERS[kind]}" + (" and more" if place == "middle" else "")
    add(db, "number", line)
    add_query(db, line)
    add(db, "password", f"password={NUMBERS[kind]}{made_up(66)}")
    at, summary = prepare(db)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    report = apply(db, at, dry["expect_rows"])
    assert [part["number_places_left"] for part in (summary, dry, report)] == [left] * 3


def test_a_number_is_counted_once_and_not_for_a_value_that_is_left_out(db):
    number = NUMBERS["phone"]
    add(db, "one", f"password={number}{made_up(70)}")
    add(db, "two", f"password={number}{made_up(71)}")
    add_query(db, f"call {number}")
    at, summary = prepare(db)

    def left(*numbers):
        return mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=numbers)["number_places_left"]

    assert summary["values"] == 2 and summary["number_places_left"] == 1
    assert [left(), left(0), left(1), left(0, 1)] == [1, 1, 1, 0]


def spoken(text: str, *values) -> str:
    """The masked text. ``values`` are chosen from labelled text of their own."""
    chosen = [mask.select_credentials(f"password={value}")[0] for value in values]
    known = mask.KnownValues(chosen)
    return mask._splice(text, [(s.start, s.end, s.placeholder) for s in known.spans(text)])


# A labelled value with a slash is taken for a path and never chosen; dots are allowed.
INSIDE = shaped(72, "", ALNUM, 16) + "." + shaped(73, "", ALNUM, 16) + "x"
GONE = "[REDACTED:assignment]"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("{v}.{n} id number", GONE + "{n} id number"),  # the tail runs on over a dot
        ("{v}.{iban}.{more} end", GONE + "{iban}" + GONE + " end"),
        ("password={v}:{n} id number", "password=" + GONE + "{n} id number"),  # the public rule takes both
        ('{{"note": "{v}.{n} id number"}}', '{{"note": "' + GONE + '{n} id number"}}'),
        ("{v}.{iban}", GONE + "{iban}"),
        ("{v}{n} id number", GONE + " id number"),  # no sign between them: a longer copy
        ("{v}.{phone}", GONE + "{phone}"),  # only its shape counts
        ("{v}.12345", GONE),  # too short to be a number of a person
        ("{v}.2FA", GONE),
        ("{v}.{n}.5abc end", GONE + "{n}" + GONE + " end"),  # the sign after the number parts it from "5abc"
        ("{v}-{n}_12345 end", GONE + "{n}" + GONE + " end"),
        ("{v}-{iban}_{n}", GONE + "{iban}_{n}"),  # a sign alone between two numbers is no secret
    ],
    ids=[
        "tail",
        "tail goes on",
        "wider",
        "json",
        "iban",
        "joined",
        "no label",
        "five digits",
        "word",
        "goes on with a digit",
        "digits after it",
        "dash",
    ],
)
def test_a_number_behind_a_whole_value(text, expected):
    more = {"v": INSIDE, "n": NUMBERS["ID number"], "iban": NUMBERS["IBAN"], "phone": NUMBERS["phone"]}
    more["more"] = shaped(74, "m", ALNUM, 12)
    right = spoken(text.format(**more), INSIDE) == expected.format(**more)
    assert right


def test_digits_behind_the_number_that_a_cut_off_password_starts_with_are_replaced():
    number = NUMBERS["ID number"]
    password = f"{number}=77{made_up(92, 24)}"
    right = spoken(f"see {number}=77", password) == f"see {number}{GONE}"
    assert right


def test_a_password_that_holds_a_number_is_replaced_with_it_whole_or_cut_off():
    letters = shaped(75, "", string.ascii_letters, 9)
    password = f"{letters}.{NUMBERS['ID number']}.{shaped(76, 'x', ALNUM, 20)}"
    text = f"id number {password} end"
    assert spoken(text, password) == f"id number {GONE} end"
    for size in (12, 19, 20, 24):  # inside the number, at its end and behind it
        right = spoken(text[: text.index(password) + size], password) == f"id number {GONE}"
        assert right


def test_only_a_key_with_its_label_can_be_digits_alone_and_never_a_cut_copy_of_it():
    for length in (9, 16, 24, 40):
        assert values_chosen(f"password={digits(77, length)}") == []
    row = digits(78, 32)
    key = "-".join((row[:8], row[8:12], row[12:16], row[16:20], row[20:]))
    known = mask.KnownValues(mask.select_credentials(f"EXA_API_KEY={key}"))
    assert len(known.chosen) == 1 and len(known.spans(f"here {key} stands")) == 1
    for size in range(8, len(key)):
        spans, left = known.look(f"ID number {key[:size]}")
        assert spans == [] and left == [[0]]


@pytest.mark.parametrize("setting", ["off", "labelled"])
def test_which_numbers_stay_does_not_depend_on_the_setting(monkeypatch, setting):
    monkeypatch.setenv(number_mask.SETTING, setting)
    right = spoken(f"{INSIDE}.{NUMBERS['ID number']} id number", INSIDE) == f"{GONE}{NUMBERS['ID number']} id number"
    assert right


@pytest.mark.parametrize(
    "line",
    [
        "{digit}.{id} id number",
        "{v}-{id} id number",
        "{v}.{bank} \u05de\u05e1\u05e4\u05e8 \u05d7\u05e9\u05d1\u05d5\u05df",
        "{v}.{id}%20id%20number",
        "{plus}%252B{id}",
    ],
    ids=["ends in a digit", "dash", "bank", "encoded label", "encoded sign"],
)
def test_a_number_behind_a_password_stays_in_the_chunk_and_its_search_copies(db, line):
    parts = {"v": INSIDE, "digit": INSIDE + "7", "id": NUMBERS["ID number"], "bank": NUMBERS["bank account"]}
    parts["plus"] = made_up(90, 20) + "+" + made_up(91, 20)
    password = parts[line[1 : line.index("}")]]
    number = parts["bank" if "{bank}" in line else "id"]
    add(db, "password", f"password={password}")
    add(db, "line", line.format(**parts))
    before = dump(db)
    at, summary = prepare(db)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    report = apply(db, at, dry["expect_rows"])
    copies = [content(db, "line")]
    copies += [one(db, f"SELECT content FROM {table} WHERE chunk_id='line'") for table in FTS[:2]]
    assert [(number in copy, INSIDE in copy) for copy in copies] == [(True, False)] * 3
    assert [part["number_places_left"] for part in (summary, dry, report)] == [3] * 3
    assert mask.verify(db.db_path, at.undo)["clean"]
    assert undo(db, at, dry["expect_rows"])["complete"]
    same = dump(db) == before
    assert same


def test_nothing_of_a_cut_off_password_stays_behind_the_number_inside_it(db):
    tail = digits(88, 10)
    password = f"{made_up(89)}.{NUMBERS['IBAN']}.{tail}xY"
    add(db, "password", f"password={password}")
    add_query(db, password[:-2])
    at, summary, _ = run(db)
    gone = queries(db) == [GONE]
    assert gone and summary["number_places_left"] == 0 and mask.verify(db.db_path, at.undo)["clean"]


# ── Texts put together from known parts ─────────────────────────────────

BETWEEN = ["", " ", ".", "-", "_", "/", ":", "=", "\n"] + ["-", "_", ".", "="]  # more of what a password goes on over
WORDS = ["report", "see", "3rd", "2FA", "note", "\u05d4\u05e2\u05e8\u05d4"]
BEFORE = [
    "",
    "",
    "password=",
    "token: ",
    "id number ",
    "ID: ",
    "\u05de\u05e1\u05e4\u05e8 \u05d7\u05e9\u05d1\u05d5\u05df: ",
]
BEHIND = ["", "", " id number", " \u05de\u05e1\u05e4\u05e8 \u05d7\u05e9\u05d1\u05d5\u05df", " \u05ea.\u05d6."]
FORMS = {
    "raw": (str, str),
    "json": (json.dumps, json.loads),
    "json readable": (lambda text: json.dumps(text, ensure_ascii=False), json.loads),
    "url": (lambda text: quote(text, safe=""), unquote),
    "url twice": (lambda text: quote(quote(text, safe=""), safe=""), lambda text: unquote(unquote(text))),
    "form": (quote_plus, unquote_plus),
}


def a_number(rng) -> str:
    row = lambda length: "".join(rng.choices(string.digits, k=length))  # noqa: E731
    letters = lambda length: "".join(rng.choices(string.ascii_uppercase, k=length))  # noqa: E731
    kind = rng.randrange(11)
    if kind == 0:
        return checked(row(8))
    if kind == 8:
        return in_fours(iban(row(14)))
    if kind == 9:  # three to five digits in all
        return rng.choice((f"LU{row(2)}{row(1)}{letters(15)}", f"BG{row(2)}{letters(4)}{row(3)}{letters(11)}"))
    if kind == 10:
        return in_fours(f"LU{row(2)}{row(3)}{letters(13)}")
    if kind == 1:
        return row(rng.randint(6, 9))
    if kind == 2:
        return f"{row(3)}{rng.choice('-/')}{row(6)}"
    if kind == 3:
        return f"{row(2)}-{row(3)}-{row(6)}"
    if kind == 4:
        return iban(row(14))
    if kind == 5:
        return "IL" + row(21)
    if kind == 6:
        return rng.choice(" -").join(row(4) for _ in range(4))
    return "AB" + row(7)


def a_password(rng) -> tuple[str, str, str]:
    """A value, the number it begins with and the number that stands anywhere in it, if any."""
    chars = lambda length: "".join(rng.choices(ALNUM, k=length))  # noqa: E731
    number = a_number(rng).replace(" ", "-")
    letter = rng.choice(string.ascii_letters)
    while True:
        kind = rng.randrange(10)
        value, first = chars(40), ""
        if kind == 1:
            value = chars(16) + rng.choice(".+=") + chars(16) + letter
        elif kind == 2:
            value, first = number + rng.choice(".-_=+") + letter + chars(30), number
        elif kind == 3:
            first = number.replace("-", "")
            value = first + letter + chars(30)
        elif kind == 4:
            value = chars(12) + letter + "." + number + "." + letter + chars(20)
        elif kind == 9:
            number = iban("".join(rng.choices(string.digits, k=14)))
            value = chars(12) + letter + "." + number + "." + "".join(rng.choices(string.digits, k=9)) + letter
        elif kind == 5:
            value = chars(30) + letter + rng.choice(".-") + number
        elif kind == 6:
            value = chars(30) + letter + rng.choice(string.digits)
        elif kind == 7:
            value = "1/" + "/0" + chars(40)
        elif kind == 8:
            value = chars(38) + "=="
        if values_chosen(f"password={value}") == [value] and not (kind not in (2, 3) and value[:6].isdigit()):
            return value, first, first or (number if number in value else "")


def is_proof(start: str) -> bool:
    return len(start.removeprefix("1/" + "/0")) >= 8 and any(char not in "0123456789 -./" for char in start)


class Composed:
    """A text of which the test knows every part: what must go, what must stay and how much is counted."""

    def __init__(self, seed: int) -> None:
        rng = random.Random(f"composed {seed}")
        passwords = [a_password(rng) for _ in range(rng.choice((1, 1, 2)))]
        self.values = [value for value, _, _ in passwords]
        shared = [first for _, first, _ in passwords if first]
        self.held = [held for _, _, held in passwords if held]
        self.gone, self.kept, self.words, self.begins = [], [], [], []
        self.form = rng.choice(list(FORMS))
        parts = []  # what stands before it, its kind, its text
        for _ in range(rng.randint(2, 5)):
            kind = rng.choice(("value", "value", "longer", "number", "number", "number", "word"))
            text = rng.choice(WORDS)
            if kind in ("value", "longer"):
                text = rng.choice(self.values)
                if kind == "longer":
                    more = rng.choice(string.ascii_letters) + "".join(rng.choices(ALNUM, k=9))
                    self.gone.append(more)
                    text += more
            elif kind == "number":
                text = rng.choice(shared) if shared and rng.random() < 0.3 else a_number(rng)
            parts.append((rng.choice(BETWEEN) if parts else "", kind, text))
        self.cut = rng.random() < 0.4
        first = ""
        if self.cut:
            value, first, _ = rng.choice(passwords)
            sizes = [size for size in range(8, len(value)) if is_proof(value[:size])]
            size = rng.choice(sizes)
            parts.append((rng.choice(BETWEEN), "cut", value[:size]))
            start = value[:size]
            if start[:2].isupper() and start[2:].isdigit() and size >= 8:
                first = start  # cut inside a number behind two letters: what is there has the shape itself
            elif size < len(first) or value[len(first)].isalnum() and size > len(first):
                first = ""  # an IBAN that is cut itself, or a number that goes on as the password
            rest = start[len(first) + 1 if first else 0 :]
            self.gone += [rest] if rest else []
            self.gone_to_the_end = bool(rest)
        before, behind = rng.choice(BEFORE), "" if self.cut else rng.choice(BEHIND)
        self.parts = parts
        for at, (between, kind, text) in enumerate(parts):
            apart = (between or not at) and (at + 1 == len(parts) or parts[at + 1][0])
            if kind == "number" and apart:
                self.kept.append(text)
            if kind == "cut" and first and apart:
                self.kept.append(text[: len(first)])
                self.begins = [text[: len(first)]]
            alone = (between in (" ", "\n") or not at) and (at + 1 == len(parts) or parts[at + 1][0] in (" ", "\n"))
            if kind == "word" and alone and self.form != "form":  # a plus sign can belong to a password
                self.words.append(text)
        body = "".join(between + text for between, _, text in parts)
        self.text = FORMS[self.form][0](before + body + behind)
        if self.cut and self.form.startswith("json"):
            self.text = self.text[:-1]  # the field ends before the quote
        # The exact count is known unless a part is joined to its neighbour, a label makes the public
        # rule reach further, or the text happens to end in what a password starts with.
        ends_like_a_start = (
            parts[-1][1] == "number" and not behind and any(v.startswith(parts[-1][2]) for v in self.values)
        )
        joined = any(not between for between, _, _ in parts[1:])
        labelled = mask.scrub_secrets(self.text).redactions  # random letters can spell one too: "KeY...="
        self.count = None if joined or ends_like_a_start or labelled else self.places(first)

    def read(self, text: str) -> str:
        if self.cut and self.form.startswith("json"):
            text += '"'
        return FORMS[self.form][1](text)

    def leaves_a_part(self, text: str) -> bool:
        apart = [number for _, kind, number in self.parts if kind == "number"] + self.begins
        inside = any(text.count(held) > sum(held in number for number in apart) for held in self.held)
        behind = self.cut and self.gone_to_the_end and not text.endswith("]")
        for number in apart:  # a password can begin with the same digits
            text = text.replace(number, " ")
        # A few letters stand in any word; for them it counts that the text ends in a placeholder.
        return behind or inside or any(part in text for part in self.gone if len(part) > 4)

    def places(self, first: str) -> int:
        """How many numbers hang on a whole password, by the signs between, or begin the cut one."""
        reach, count, before, counted = [], 0, "", False
        for between, kind, text in self.parts:
            if self.form == "form":  # there a space is written as a plus sign
                between, text = between.replace(" ", "+"), text.replace(" ", "+")
            solid = "NWBK" in before and before[-14:].isdigit()  # an IBAN with no row of digits at its end
            goes_on = before[-1:].isdigit() and not solid and between in list(" +./-")
            reach = [signs for signs in reach if between in signs | {"-", "_"}]
            if kind == "number":
                counted = counted if goes_on and text[0].isdigit() else False
                if reach and not counted:
                    count, counted = count + 1, True
            before = text if kind == "number" else ""
            reach = [
                signs for signs in reach if all(c.isascii() and c.isalnum() or c in signs | {"-", "_"} for c in text)
            ]
            if kind in ("value", "longer"):
                value = max((v for v in self.values if text.startswith(v)), key=len)
                reach.append(set("./+=:") & set(value.removeprefix("1/" + "/0")))
            if kind == "cut":
                count += bool(first)
        return count


COMPOSED = 4000


def test_composed_texts_lose_every_password_and_no_number_that_stands_apart():
    wrong, seen = Counter(), Counter()
    for seed in range(COMPOSED):
        made = Composed(seed)
        known = mask.KnownValues([mask.Selection(value, "assignment", "") for value in made.values])
        spans, left = known.look(made.text)
        masked = mask._splice(made.text, [(s.start, s.end, s.placeholder) for s in spans])
        text = made.read(masked)
        wrong["a whole password is left"] += any(value in text or value in masked for value in made.values)
        wrong["a part of a password is left"] += made.leaves_a_part(text)
        wrong["a number is lost"] += any(text.count(n) < made.kept.count(n) for n in set(made.kept))
        wrong["a word is lost"] += any(word not in text for word in made.words)
        wrong["the count is wrong"] += made.count is not None and len(left) != made.count
        wrong["a second run finds more"] += bool(known.spans(masked))
        wrong["verify disagrees"] += any(
            mask._count_left(masked, needle, mask._Spelled(value)) != (0, 0)
            for needle, value in zip(known.needles, made.values)
        )
        seen.update({made.form: 1, "numbers": len(made.kept), "cut": made.cut, "counted": made.count is not None})
        seen["left"] += made.count or 0
    assert not +wrong
    assert min(seen[form] for form in FORMS) > COMPOSED / 10 and seen["cut"] > COMPOSED / 4
    assert seen["numbers"] > COMPOSED and seen["counted"] > COMPOSED / 5 and seen["left"] > COMPOSED / 8


def test_composed_texts_go_through_a_store_and_back(db):
    texts = []
    seed = COMPOSED
    while len(texts) < 20:
        made, seed = Composed(seed), seed + 1
        if "password=" not in made.text and "token" not in made.text and made.kept:  # a label chooses the cut itself
            texts.append(made)
    for number, made in enumerate(texts):
        add(db, f"t{number}", made.text)
        add_query(db, made.text)
        for ref, value in enumerate(made.values):
            add(db, f"p{number}-{ref}", f"password={value}")
    before = dump(db)
    at, summary = prepare(db)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    report = apply(db, at, dry["expect_rows"])
    assert len({part["number_places_left"] for part in (summary, dry, report)}) == 1
    assert summary["number_places_left"] > 0 and any(made.cut for made in texts)
    asked = queries(db)
    for number, made in enumerate(texts):
        copies = [content(db, f"t{number}"), asked[number]]
        copies += [one(db, f"SELECT content FROM {table} WHERE chunk_id=?", f"t{number}") for table in FTS[:2]]
        for copy in map(made.read, copies):
            gone = not made.leaves_a_part(copy) and not any(value in copy for value in made.values)
            stays = all(copy.count(n) >= made.kept.count(n) for n in made.kept)
            assert gone and stays
    assert mask.verify(db.db_path, at.undo)["clean"]
    assert undo(db, at, dry["expect_rows"])["complete"]
    same = dump(db) == before
    assert same


@pytest.mark.parametrize("sign,letter", [("\U0001f600", False), ("\U00010400", True)], ids=["emoji", "letter"])
def test_a_character_json_writes_as_a_pair_reads_the_same_in_every_form(sign, letter):
    known = mask.KnownValues(mask.select_credentials(f"password={INSIDE}"))
    text = f"{INSIDE}.{NUMBERS['bank account']}{sign}"
    found = [len(known.look(form(text))[1]) for form, _ in FORMS.values()]
    assert found == [0 if letter else 1] * len(FORMS)


@pytest.mark.parametrize("end", ["\n", " "], ids=["lines", "one line"])
def test_the_work_grows_in_step_with_the_text(monkeypatch, end):
    """Counted, not timed: Python lines run and characters read, for a text and one twice as long."""
    line = f"{INSIDE}.{NUMBERS['ID number']} id number " + "ordinary text " * 5 + end
    known = mask.KnownValues(mask.select_credentials(f"password={INSIDE}"))

    def work(times):
        ran = 0

        def step(frame, event, _):
            nonlocal ran
            ran += event == "line"
            return step if "brainlayer" in frame.f_code.co_filename else None

        before = sys.gettrace()
        sys.settrace(step)
        try:
            spans, left = known.look(line * times)
        finally:
            sys.settrace(before)
        assert len(spans) == len(left) == times
        return ran

    once, twice = work(50), work(100)
    assert twice < 2.2 * once
    read, reading = [], mask._Reading
    monkeypatch.setattr(mask, "_Reading", lambda text, whole: read.append(len(text)) or reading(text, whole))
    known.look(line * 50)
    assert read == [len(line) * 50]  # one pass


# ── No entry is lost ────────────────────────────────────────────────────

SECOND = made_up(12)


def without_numbers(summary):
    return [{part: value for part, value in row.items() if part != "values"} for row in summary["blocked_rows"]]


@pytest.mark.parametrize(
    "columns,table,column",
    [
        ({"metadata": json.dumps({VALUE: 11, SECOND: 22})}, "chunks", "metadata"),
        ({"metadata": json.dumps({"deep": [{VALUE: 11, SECOND: 22}]})}, "chunks", "metadata"),
        ({"metadata": json.dumps({"text": json.dumps({VALUE: 11, SECOND: 22})})}, "chunks", "metadata"),
        ({"metadata": json.dumps({VALUE: 11, "[REDACTED:assignment]": 22})}, "chunks", "metadata"),
        ({"tags": json.dumps([VALUE, SECOND])}, "chunk_tags", "tag"),
        ({"tags": json.dumps([VALUE, "[REDACTED:assignment]"])}, "chunk_tags", "tag"),
    ],
)
def test_entries_that_would_become_one_are_named_and_block(db, columns, table, column):
    add(db, "labels", f"api_key={VALUE} password={SECOND}")
    add(db, "c", "ordinary", **columns)
    before = dump(db)
    at, summary = prepare(db)
    assert refusal(apply, db, at, summary["rows"]) == "blocked-places" and dump(db) == before
    row = {"chunk_id": "c"} if table == "chunk_tags" else {"id": "c"}
    named = {"table": table, "column": column, "row": row, "why": "entries-would-merge"}
    assert named in without_numbers(summary)
    if table == "chunk_tags":  # the list the chunk itself keeps is a second place
        assert {**summary["blocked_rows"][0], "table": "chunks", "column": "tags", "row": {"id": "c"}} in summary[
            "blocked_rows"
        ]
    assert mask.apply_plan(db.db_path, at.plan, at.undo)["blocked_rows"] == summary["blocked_rows"]


def test_two_names_that_would_become_one_are_named_and_block(db):
    add(db, "labels", f"api_key={VALUE} password={SECOND}")
    entity = "INSERT INTO kg_entities(id,entity_type,name,metadata) VALUES(?,?,?,'{}')"
    db.conn.execute(entity, ("e1", "tool", VALUE))
    db.conn.execute(entity, ("e2", "person", SECOND))
    assert prepare(db)[1]["blocked_rows"] == []  # not of one type, so both stay
    files(db).plan.unlink()
    files(db).undo.with_name("run.undo.json.key").unlink()
    db.conn.execute("UPDATE kg_entities SET entity_type='tool'")
    _, summary = prepare(db)
    assert [r["row"] for r in summary["blocked_rows"] if r["table"] == "kg_entities"] == [{"id": "e2"}]


def test_a_name_taken_after_the_scan_refuses_before_the_write(db):
    entity = "INSERT INTO kg_entities(id,entity_type,name,metadata) VALUES(?,'tool',?,'{}')"
    add(db, "labels", f"api_key={VALUE}")
    db.conn.execute(entity, ("e1", VALUE))
    at, summary = prepare(db)
    db.conn.execute(entity, ("e2", "[REDACTED:assignment]"))
    assert refusal(apply, db, at, summary["rows"]) == "entries-would-merge"
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert dry["rows_that_would_merge"] == [{"table": "kg_entities", "column": "name", "row": {"id": "e1"}}]


def test_a_name_taken_just_before_the_lock_is_refused_by_name(db, monkeypatch):
    entity = "INSERT INTO kg_entities(id,entity_type,name,metadata) VALUES(?,'tool',?,'{}')"
    add(db, "labels", f"api_key={VALUE}")
    db.conn.execute(entity, ("e1", VALUE))
    at, summary = prepare(db)
    real = mask._new_vectors

    def taken_meanwhile(*args):
        db.conn.execute(entity, ("e2", "[REDACTED:assignment]"))
        return real(*args)

    monkeypatch.setattr(mask, "_new_vectors", taken_meanwhile)
    assert refusal(apply, db, at, summary["rows"]) == "entries-would-merge" and not at.undo.exists()
    assert one(db, "SELECT name FROM kg_entities WHERE id='e1'") == VALUE
    assert one(db, "SELECT count(*) FROM kg_entities") == 2 and content(db, "labels") == f"api_key={VALUE}"


def test_masked_json_keeps_every_other_member(db):
    old = {"note": f"api_key={VALUE}", "n": [1, 2.5, None, True], VALUE: {"x": "é"}, "nested": json.dumps({"k": VALUE})}
    add(db, "c", "ordinary", metadata=json.dumps(old))
    at, summary, _ = run(db)
    new = json.loads(one(db, "SELECT metadata FROM chunks"))
    assert new == json.loads(json.dumps(old).replace(VALUE, "[REDACTED:assignment]"))
    assert len(new) == len(old) and undo(db, at, summary["rows"])["complete"]
    assert json.loads(one(db, "SELECT metadata FROM chunks")) == old


def test_a_value_in_an_id_and_its_text_is_located_without_showing_it(db):
    add(db, f"note-{VALUE}", f"api_key={VALUE}", tags=json.dumps([VALUE]))
    at, summary = prepare(db)
    named = {"table": "chunks", "column": "id", "row": {"_rowid_": 1}, "why": "inside-an-id"}
    assert named in without_numbers(summary)
    assert VALUE[:6] not in at.plan.read_text() + json.dumps(summary)
    assert refusal(apply, db, at, summary["rows"]) == "blocked-places"


# ── Nothing unplanned commits ───────────────────────────────────────────


class Conn:
    """A connection whose planned UPDATE does more than it should."""

    def __init__(self, conn, change):
        self.conn, self.change = conn, change

    def __getattr__(self, name):
        return getattr(self.conn, name)

    def execute(self, sql, params=()):
        if sql.startswith('UPDATE "chunks" SET '):
            if self.change == "column":
                sql = sql.replace(" SET ", " SET importance=0.75,", 1)
            else:
                self.conn.execute(sql, params)
        return self.conn.execute(sql, params)


@pytest.mark.parametrize("trap", ["afterwards", "same text", "tag", "column", "twice", "vector"])
def test_a_second_write_to_a_planned_chunk_aborts_everything(db, monkeypatch, trap):
    add(db, "c", f"api_key={VALUE}", vector=True, importance=0.25, tags='["kept"]')
    add(db, "other", "ordinary", vector=True)
    at, summary = prepare(db)
    before = dump(db)
    real, real_delete = mask._write_row, VectorStore._delete_chunk_vector
    extra = {
        "afterwards": "UPDATE chunks SET importance=0.75 WHERE id='c'",
        "same text": "UPDATE chunks SET content=content WHERE id='c'",
        "tag": "DELETE FROM chunk_tags WHERE chunk_id='c'",
    }

    def write(conn, watch, *rest):
        real(Conn(conn, trap) if trap in {"column", "twice"} else conn, watch, *rest)
        if trap in extra:
            conn.execute(extra[trap])

    def delete(self, cursor, chunk_id):
        real_delete(self, cursor, chunk_id)
        real_delete(self, cursor, "other")

    monkeypatch.setattr(mask, "_write_row", write)
    if trap == "vector":
        monkeypatch.setattr(VectorStore, "_delete_chunk_vector", delete)
    assert refusal(apply, db, at, summary["rows"]) == "unexpected-write"
    assert dump(db) == before and not at.undo.exists()


@pytest.mark.parametrize("step", ["apply", "undo"])
def test_a_row_that_does_not_read_back_aborts_everything(db, monkeypatch, step):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    if step == "undo":
        apply(db, at, summary["rows"])
    before, real = dump(db), mask._write_row

    def write(conn, watch, row, texts, fields):
        real(conn, watch, row, {column: text + "!" for column, text in texts.items()}, fields)

    monkeypatch.setattr(mask, "_write_row", write)
    reason = refusal(apply if step == "apply" else undo, db, at, summary["rows"])
    assert reason == ("mask-incomplete" if step == "apply" else "undo-incomplete") and dump(db) == before


def test_a_vector_that_does_not_read_back_aborts_everything(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}", vector=True)
    at, summary = prepare(db)
    before, real = dump(db), mask._put_vectors

    def lost(store, watch, chunk_id, vectors):
        read = mask._read_vectors
        with monkeypatch.context() as patched:
            patched.setattr(mask, "_read_vectors", lambda *args: dict(list(read(*args).items())[:1]))
            real(store, watch, chunk_id, vectors)

    monkeypatch.setattr(mask, "_put_vectors", lost)
    assert refusal(apply, db, at, summary["rows"]) == "unexpected-write" and dump(db) == before


def test_a_field_that_would_stop_being_json_blocks(db, monkeypatch):
    add(db, "c", "ordinary", metadata=json.dumps({"a": f"api_key={VALUE}"}))
    real = mask.KnownValues.look

    def one_too_far(self, text, needles=None):
        found, left = real(self, text, needles)
        for span in found if text.startswith("{") else ():
            span.end += 1  # takes the closing quote
        return found, left

    monkeypatch.setattr(mask.KnownValues, "look", one_too_far)
    at, summary = prepare(db)
    assert summary["blocked_rows"] == [
        {"table": "chunks", "column": "metadata", "row": {"id": "c"}, "why": "breaks-json", "values": [0]}
    ]


@pytest.mark.parametrize("rule,reason", [("_splice", "mask-incomplete"), ("_shape", "plan-holds-value")])
def test_prepare_never_plans_a_leftover_or_writes_a_value(db, monkeypatch, rule, reason):
    add(db, "c", f"api_key={VALUE}")
    monkeypatch.setattr(mask, rule, lambda text, *_: text)
    assert refusal(prepare, db) == reason
    assert not list(db.db_path.parent.glob("run.*"))


# ── Files ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("which", ["plan", "key", "undo"])
def test_a_file_others_can_read_is_refused(db, which):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    if which == "undo":
        apply(db, at, summary["rows"])
    {"plan": at.plan, "key": at.undo.with_name("run.undo.json.key"), "undo": at.undo}[which].chmod(0o644)
    call = undo if which == "undo" else apply
    assert refusal(call, db, at, summary["rows"]) == "file-not-private"


def test_an_existing_undo_file_is_never_replaced(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    at.undo.write_text("an earlier undo")
    assert refusal(mask.apply_plan, db.db_path, at.plan, at.undo) == "undo-file-exists"
    assert refusal(apply, db, at, summary["rows"]) == "undo-file-exists"
    assert at.undo.read_text() == "an earlier undo" and VALUE in content(db, "c")


@pytest.mark.parametrize("change,reason", [("gone", "plan-key-missing"), ("other", "plan-key-mismatch")])
def test_a_plan_needs_its_own_key(db, change, reason):
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    key = at.undo.with_name("run.undo.json.key")
    key.unlink()
    if change == "other":
        key.write_text(json.dumps({"format": mask.KEY_FORMAT, "key": "00" * 32}))
        key.chmod(0o600)
    assert refusal(mask.apply_plan, db.db_path, at.plan, at.undo) == reason


@pytest.mark.parametrize("removable", [True, False])
def test_an_unfinished_undo_file_is_removed_or_named(db, monkeypatch, removable):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)

    def full(fd):
        raise OSError(28, "no space")

    def stuck(path):
        raise PermissionError(1, "cannot remove")

    base = ["--db", db.db_path, "--plan", at.plan, "--undo-file", at.undo, "--apply", "--expect-rows", summary["rows"]]
    with monkeypatch.context() as patched:
        patched.setattr(mask.os, "fsync", full)
        if not removable:
            patched.setattr(mask.os, "unlink", stuck)
        result = CliRunner().invoke(app, ["mask-at-rest", "apply", *map(str, base)])
    said = json.loads(result.stdout.splitlines()[-1])
    assert result.exit_code == 1 and dump(db) == before and said["committed"] is False
    assert at.undo.exists() is not removable and said["undo_file_written"] is not removable
    assert ("HOLDS THE OLD VALUES" in result.output) is not removable
    assert said.get("undo_file") == (None if removable else str(at.undo))


def test_an_interrupt_after_the_undo_file_names_it(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    real = mask._write_undo

    def interrupted(path, text):
        real(path, text)
        raise KeyboardInterrupt

    monkeypatch.setattr(mask, "_write_undo", interrupted)
    with pytest.raises((ScrubAtRestError, KeyboardInterrupt)) as refused:
        apply(db, at, summary["rows"])
    assert refused.type is ScrubAtRestError
    assert refused.value.outcome == {"committed": False, "undo_file_written": True, "undo_file": str(at.undo)}
    assert VALUE in content(db, "c")


def test_plan_and_key_are_refused_where_git_could_pick_them_up(db, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_clean_git_env())
    add(db, "c", f"api_key={VALUE}")
    at = files(db)
    assert refusal(mask.prepare, db.db_path, repo / "plan.json", at.undo) == "plan-path-not-ignored"
    assert refusal(mask.prepare, db.db_path, at.plan, repo / "undo.json") == "undo-path-not-ignored"
    (repo / ".gitignore").write_text("undo.json\n")  # not its key
    assert refusal(mask.prepare, db.db_path, at.plan, repo / "undo.json") == "key-path-not-ignored"
    assert not list(repo.glob("*.json*"))


@pytest.mark.parametrize("trick", ["other repository", "ceiling"])
def test_inherited_git_settings_cannot_hide_the_repository(db, tmp_path, monkeypatch, trick):
    repo, other = tmp_path / "repo", tmp_path / "other"
    (repo / "seen").mkdir(parents=True)
    for folder in (repo, other):
        subprocess.run(["git", "init", "-q", str(folder)], check=True, env=_clean_git_env())
    (other / ".git/info").mkdir(exist_ok=True)
    (other / ".git/info/exclude").write_text("*\n")
    if trick == "ceiling":
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(repo))
    else:
        monkeypatch.setenv("GIT_DIR", str(other / ".git"))
        monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    assert refusal(mask._private_target, repo / "seen/undo.json", "undo") == "undo-path-not-ignored"


# ── Live gates ──────────────────────────────────────────────────────────


def test_a_target_that_became_the_live_store_is_refused(db, monkeypatch):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    answers = iter([False, True])
    monkeypatch.setattr(mask, "_is_live", lambda path: next(answers))
    assert refusal(apply, db, at, summary["rows"]) == "live-approval-required"
    assert VALUE in content(db, "c")


@pytest.mark.parametrize("where", ["queue", "fallback", "queue after the stop"])
def test_a_live_run_is_refused_while_memories_wait(db, live_guard, monkeypatch, where):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    folder = mask.maintenance.MaintenanceConfig(db_path=db.db_path).queue_dir
    waiting = db.db_path.parent / "pending-stores.jsonl" if where == "fallback" else folder / "one.jsonl"
    waiting.parent.mkdir(parents=True, exist_ok=True)
    if where == "queue after the stop":
        real = mask.maintenance._quiesce_services

        def stop(*args):
            real(*args)
            waiting.write_text("{}\n")

        monkeypatch.setattr(mask.maintenance, "_quiesce_services", stop)
    else:
        waiting.write_text("{}\n")
    assert refusal(apply, db, at, summary["rows"], live_approval=APPROVAL) == "queue-not-empty"
    assert VALUE in content(db, "k") and not at.undo.exists()
    kinds = [event[0] for event in live_guard.events if isinstance(event, tuple)]
    assert ("resume" in kinds) if where == "queue after the stop" else not kinds


# ── Leaving a value out, new rows, the store queue, and the end of the undo file ──

STRIPE = shaped(60, *SHAPES["stripe"])


def number_of(summary, kind):
    (number,) = [value["number"] for value in summary["numbered_values"] if value["kind"] == kind]
    return number


def test_a_value_is_left_out_by_its_number_only(db):
    add(db, "both", f"api_key={VALUE} and {STRIPE}", vector=True)
    add(db, "kept", f"only {STRIPE} here", tags=json.dumps([STRIPE]))
    db.conn.execute("CREATE TABLE some_log(first TEXT, second TEXT)")
    db.conn.execute("INSERT INTO some_log VALUES(?,?)", (f"a {STRIPE}", f"b {VALUE}"))
    before = dump(db)
    at, summary = prepare(db)
    named = {value["kind"]: value for value in summary["numbered_values"]}
    assert named["stripe"].keys() == {"number", "kind", "tables"}
    assert named["stripe"]["tables"]["chunks"] == 3 and named["assignment"]["tables"]["some_log"] == 1
    out = (number_of(summary, "stripe"),)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    assert dry["left_out"] == [named["stripe"]] and 0 < dry["expect_rows"] < summary["rows"]
    result = apply(db, at, dry["expect_rows"], leave_out=out)
    assert result["whole_plan_applied"] and result["left_out"] == [named["stripe"]]
    assert content(db, "both") == f"api_key=[REDACTED:assignment] and {STRIPE}"
    assert content(db, "kept") == f"only {STRIPE} here"
    assert list(db.conn.execute("SELECT * FROM some_log")) == [(f"a {STRIPE}", "b [REDACTED:assignment]")]
    assert mask.verify(db.db_path, at.undo)["clean"]
    shown = json.dumps([summary, dry, result])
    assert not any(part in shown for value in (VALUE, STRIPE) for part in (value[:12], value[-8:]))
    assert STRIPE not in json.dumps(json.loads(at.undo.read_text())["values"])
    assert undo(db, at, dry["expect_rows"])["complete"] and dump(db) == before


def test_a_number_the_plan_does_not_have_is_refused(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary = prepare(db)
    before = dump(db)
    assert refusal(apply, db, at, summary["rows"], leave_out=(99,)) == "unknown-value-number"
    assert dump(db) == before and not at.undo.exists()


def test_a_row_edited_in_the_column_that_was_left_out_is_not_masked(db):
    db.conn.execute("CREATE TABLE some_log(first TEXT, second TEXT)")
    db.conn.execute("INSERT INTO some_log VALUES(?,?)", (f"a {STRIPE}", f"b {VALUE}"))
    add(db, "labels", f"api_key={VALUE}")
    at, summary = prepare(db)
    db.conn.execute("UPDATE some_log SET first='edited'")
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=(number_of(summary, "stripe"),))
    assert [item["table"] for item in dry["skipped"]] == ["some_log"]


def test_leaving_out_a_value_lifts_the_block_it_caused(db):
    add(db, "c", f"api_key={VALUE}")
    add(db, f"id-{STRIPE}", "ordinary")
    at, summary = prepare(db)
    assert refusal(apply, db, at, summary["rows"]) == "blocked-places"
    out = (number_of(summary, "stripe"),)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    assert dry["blocked_rows"] == []
    assert apply(db, at, dry["expect_rows"], leave_out=out)["whole_plan_applied"]
    assert content(db, "c") == "api_key=[REDACTED:assignment]"


def leave_out_all_ways(db, at, out):
    """Dry run and real run with these numbers left out. Both must say the same, and undo must work."""
    before = dump(db)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    assert dry["blocked_rows"] == dry["rows_that_would_merge"] == dry["skipped"] == []
    result = apply(db, at, dry["expect_rows"], leave_out=out)
    assert result["whole_plan_applied"] and dict(result["rows"]) == dry["would_change_rows"]
    masked = dump(db)
    shown = json.dumps([dry, result])
    assert undo(db, at, dry["expect_rows"])["complete"] and dump(db) == before
    return masked, shown


@pytest.mark.parametrize("left", [VALUE, SECOND], ids=["first", "second"])
@pytest.mark.parametrize(
    "columns",
    [
        {"tags": json.dumps([VALUE, SECOND, "plain"])},
        {"metadata": json.dumps({VALUE: 11, SECOND: 22})},
        {"tags": json.dumps([VALUE, SECOND]), "summary": f"{VALUE} and {SECOND}"},
    ],
)
def test_leaving_one_of_two_out_masks_the_entry_that_no_longer_merges(db, columns, left):
    add(db, "labels", f"api_key={VALUE} password={SECOND}")
    add(db, "c", "ordinary", vector=True, **columns)
    at, summary = prepare(db)
    assert refusal(apply, db, at, summary["rows"]) == "blocked-places"
    key = mask._read_key(at.undo, json.loads(at.plan.read_text()))
    (number,) = [v["ref"] for v in json.loads(at.plan.read_text())["values"] if v["id"] == mask._mac(key, left)]
    masked, shown = leave_out_all_ways(db, at, (number,))
    masked_value = SECOND if left == VALUE else VALUE
    everything = repr(masked)
    assert masked_value not in everything and left in repr(masked["chunks"]) and VALUE[:12] not in shown
    if "tags" in columns:
        assert left in repr(masked["chunk_tags"]) and "[REDACTED:assignment]" in repr(masked["chunk_tags"])
    for table in FTS[:2] if "tags" in columns else ():
        assert "[REDACTED:assignment]" in repr([row for row in masked[table] if left in row])


def test_a_collision_that_remains_still_blocks_after_another_value_is_left_out(db):
    add(db, "labels", f"api_key={VALUE} password={SECOND} {STRIPE}")
    add(db, "c", "ordinary", tags=json.dumps([VALUE, SECOND, STRIPE]))
    at, summary = prepare(db)
    out = (number_of(summary, "stripe"),)
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    where = {(row["table"], row["column"], row["why"]) for row in dry["blocked_rows"]}
    assert ("chunks", "tags", "entries-would-merge") in where
    assert all(out[0] not in row["values"] for row in dry["blocked_rows"])
    assert refusal(apply, db, at, dry["expect_rows"], leave_out=out) == "blocked-places"


def test_a_dry_run_shows_the_store_at_one_moment(db, monkeypatch):
    """Entries change and a note arrives between its steps: it counts what stood there at the start."""
    add(db, "labels", f"api_key={VALUE} password={SECOND} {STRIPE}")
    db.conn.execute("CREATE TABLE sample(tags TEXT)")
    entries = json.dumps([VALUE, SECOND, STRIPE])
    db.conn.execute("INSERT INTO sample VALUES(?)", (entries,))
    at, summary = prepare(db)
    out = (number_of(summary, "stripe"),)
    db.conn.execute("UPDATE sample SET tags='[]'")
    steps, leave, sort = [], mask._leave_out, mask._sort_rows

    def between(*args):
        plan = leave(*args)
        db.conn.execute("UPDATE sample SET tags=?", (entries,))
        add(db, "new", f"api_key={VALUE}")
        return plan

    def writer_is_free(store, *args):
        steps.append(store.conn.getautocommit())  # False: still inside the one read transaction.
        return sort(store, *args)

    with monkeypatch.context() as patched:
        patched.setattr(mask, "_leave_out", between)
        patched.setattr(mask, "_sort_rows", writer_is_free)
        dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    assert steps == [False] and dry["would_skip_rows"] == {"sample": 1}
    assert "sample" not in dry["would_change_rows"] and dry["rows_since_prepare"] == 0
    after = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    assert after["blocked_rows"] and after["rows_since_prepare"] >= 1
    assert refusal(apply, db, at, dry["expect_rows"], leave_out=out) == "blocked-places"


def test_a_row_that_could_not_be_planned_again_stays_skipped(db):
    add(db, "labels", f"api_key={VALUE} password={SECOND} {STRIPE}")
    db.conn.execute("CREATE TABLE sample(tags TEXT)")
    entries = json.dumps([VALUE, SECOND, STRIPE])
    db.conn.execute("INSERT INTO sample VALUES(?)", (entries,))
    at, summary = prepare(db)
    plan, key = json.loads(at.plan.read_text()), bytes.fromhex(json.loads(mask._key_path(at.undo).read_text())["key"])
    db.conn.execute("UPDATE sample SET tags='[]'")
    plan = mask._leave_out(db.conn, plan, (number_of(summary, "stripe"),), key)
    db.conn.execute("UPDATE sample SET tags=?", (entries,))  # As planned once more, but never checked.
    ready, skipped = mask._sort_rows(db, plan["rows"], "old", key)
    assert [row["table"] for row, _ in skipped] == ["sample"] and all(at.row["table"] != "sample" for at in ready)


def test_a_row_whose_id_holds_the_value_left_out_is_masked_and_never_named_by_it(db):
    name = f"id-{STRIPE}"
    add(db, name, f"api_key={VALUE}", vector=True, tags=json.dumps(["plain", VALUE]))
    at, _ = prepare(db)
    out = (number_of({"numbered_values": mask._name_values(json.loads(at.plan.read_text())["values"])}, "stripe"),)
    assert STRIPE not in at.plan.read_text()
    masked, shown = leave_out_all_ways(db, at, out)
    assert VALUE not in repr(masked) and name in repr(masked["chunks"]) and STRIPE[:14] not in shown


@pytest.mark.parametrize("edited", ["chunks", "chunk_tags"])
def test_copies_of_a_row_whose_id_holds_the_value_left_out_are_skipped_together(db, edited):
    name = f"id-{STRIPE}"
    add(db, "labels", f"api_key={VALUE}")
    add(db, name, f"api_key={VALUE}", tags=json.dumps([VALUE]))
    at, _ = prepare(db)
    out = (number_of({"numbered_values": mask._name_values(json.loads(at.plan.read_text())["values"])}, "stripe"),)
    change = {"chunks": "UPDATE chunks SET content='edited' WHERE id=?"}
    change["chunk_tags"] = "UPDATE chunk_tags SET tag='edited' WHERE chunk_id=?"
    db.conn.execute(change[edited], (name,))
    tables = ("chunks", "chunk_tags", *FTS)
    before = {table: [row for row in dump(db)[table] if STRIPE in row] for table in tables}
    dry = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)
    result = apply(db, at, dry["expect_rows"], leave_out=out)
    assert not result["whole_plan_applied"] and content(db, "labels") == "api_key=[REDACTED:assignment]"
    assert {table: [row for row in dump(db)[table] if STRIPE in row] for table in tables} == before
    assert STRIPE[:14] not in json.dumps([dry, result])


@pytest.mark.parametrize("known", [True, False])
def test_a_note_that_arrives_after_prepare_is_counted(db, known):
    add(db, "old", f"api_key={VALUE}")
    at, summary = prepare(db)
    add(db, "plain", "nothing to hide")
    add(db, "new", f"api_key={VALUE}" if known else f"api_key={made_up(61)}")
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert dry["new_rows_with_a_value"]["chunks"] == 1 and dry["values_not_in_plan"] == (0 if known else 1)
    result = apply(db, at, summary["rows"])
    assert result["committed"] and result["new_rows_with_a_value"]["chunks"] == 1
    assert result["rows_since_prepare"] >= 2 and "[REDACTED" not in content(db, "new")


def test_a_value_of_the_plan_is_known_even_when_none_of_its_rows_is_ready(db):
    add(db, "a", f"api_key={VALUE}")
    add(db, "b", f"password={SECOND}")
    at, _ = prepare(db)
    db.conn.execute("DELETE FROM chunks WHERE id='a'")
    add_query(db, f"api_key={VALUE}")
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert dry["new_rows_with_a_value"] == {"injection_events": 1} and dry["values_not_in_plan"] == 0


def test_a_note_that_arrives_just_before_the_lock_is_counted(db, monkeypatch):
    add(db, "old", f"api_key={VALUE}")
    at, summary = prepare(db)
    real = mask._new_vectors

    def meanwhile(*args):
        add(db, "new", f"password={made_up(62)}")
        return real(*args)

    monkeypatch.setattr(mask, "_new_vectors", meanwhile)
    result = apply(db, at, summary["rows"])
    assert result["committed"] and result["new_rows_with_a_value"]["chunks"] == 1


def test_new_notes_without_a_value_or_with_one_left_out_do_not_spoil_the_run(db):
    add(db, "old", f"api_key={VALUE} {STRIPE}")
    at, summary = prepare(db)
    add(db, "plain", "nothing to hide")
    add(db, "kept", f"again {STRIPE}")
    out = (number_of(summary, "stripe"),)
    rows = mask.apply_plan(db.db_path, at.plan, at.undo, leave_out=out)["expect_rows"]
    result = apply(db, at, rows, leave_out=out)
    assert result["committed"] and result["rows_since_prepare"] >= 2 and result["new_rows_with_a_value"] == {}


def test_only_rows_after_the_plan_are_read_again(db):
    for number in range(300):
        add(db, f"filler-{number}", "ordinary text")
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    assert mask.apply_plan(db.db_path, at.plan, at.undo)["rows_since_prepare"] == 0


def test_a_rebuilt_store_is_named(db):
    add(db, "c", f"api_key={VALUE}")
    at, _ = prepare(db)
    db.conn.execute("CREATE TABLE made_after_prepare(x TEXT)")
    dry = mask.apply_plan(db.db_path, at.plan, at.undo)
    assert dry["store_rebuilt_since_prepare"] and apply(db, at, dry["expect_rows"])["store_rebuilt_since_prepare"]


@pytest.mark.parametrize("rebuilt", [False, True])
@pytest.mark.parametrize("table", ["chunks", "injection_events"])
def test_nothing_is_claimed_about_a_new_row_that_got_the_number_of_a_deleted_one(db, table, rebuilt):
    def put(name, text):
        add(db, name, text) if table == "chunks" else add_query(db, text)

    add(db, "first", f"api_key={VALUE}")
    put("last", "ordinary")
    at, summary = prepare(db)
    number = one(db, f"SELECT max(rowid) FROM {table}")
    db.conn.execute(f"DELETE FROM {table} WHERE rowid=?", (number,))
    if rebuilt:
        db.conn.execute("VACUUM")
    put("new", f"api_key={made_up(64)}")
    assert one(db, f"SELECT max(rowid) FROM {table}") == number  # given out again
    told = [mask.apply_plan(db.db_path, at.plan, at.undo), apply(db, at, summary["rows"])]
    assert made_up(64) in repr(dump(db)[table]) and told[1].get("complete") is not True
    for result in told:
        assert table not in result["new_rows_with_a_value"]  # not counted, so nothing may say all is done
        assert "complete" not in result and "minimum" in result["new_rows_note"]
    # What the note says to do does find it.
    again = mask.prepare(db.db_path, at.plan.with_name("again.json"), at.undo.with_name("again.undo.json"))
    assert again["values"] == 1 and again["rows_by_table"][table] == 1


def test_waiting_store_files_are_counted(db, live_guard):  # noqa: F811
    add(db, "k", f"api_key={VALUE}")
    at, summary = prepare(db)
    folder = mask.maintenance.MaintenanceConfig(db_path=db.db_path).queue_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "note.jsonl.held").write_text("{}\n")
    assert mask.apply_plan(db.db_path, at.plan, at.undo)["queue_files_waiting"] == 0
    for name in ("one.jsonl", "two.jsonl"):
        (folder / name).write_text("{}\n")
    (db.db_path.parent / "pending-stores.jsonl").write_text("{}\n")
    assert mask.apply_plan(db.db_path, at.plan, at.undo)["queue_files_waiting"] == 3
    with pytest.raises(ScrubAtRestError) as refused:
        apply(db, at, summary["rows"], live_approval=APPROVAL)
    assert refused.value.reason == "queue-not-empty" and refused.value.outcome["queue_files_waiting"] == 3


def test_the_undo_file_goes_only_when_the_owner_says_so(db):
    add(db, "c", f"api_key={VALUE}")
    at, summary, result = run(db)
    key = mask._key_path(at.undo)
    assert result["undo_file"] == str(at.undo) and at.undo.exists() and key.exists()
    dry = mask.forget_undo(at.undo)
    everything = [str(at.undo), str(key), str(at.plan)]
    assert dry["dry_run"] and dry["files"] == everything and dry["holds_values"] == 1
    for approval in (None, "", "yes"):
        assert refusal(mask.forget_undo, at.undo, apply=True, owner_approval=approval) == "owner-approval-required"
    assert at.undo.exists() and key.exists() and at.plan.exists()
    done = mask.forget_undo(at.undo, apply=True, owner_approval=APPROVAL)
    assert done["removed"] == everything and not any(map(os.path.lexists, everything))
    assert content(db, "c") == "api_key=[REDACTED:assignment]"
    assert VALUE[:8] not in json.dumps([dry, done])


def test_only_an_undo_file_and_its_own_key_are_removed(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    at, _, _ = run(db)
    options = {"apply": True, "owner_approval": APPROVAL}
    assert refusal(mask.forget_undo, at.plan, **options) == "invalid-file" and at.plan.exists()
    link = tmp_path / "link.json"
    link.symlink_to(at.undo)
    assert refusal(mask.forget_undo, link, **options) and at.undo.exists()
    key = mask._key_path(at.undo)
    key.write_text(json.dumps({**json.loads(key.read_text()), "key": "of another run"}))
    assert mask.forget_undo(at.undo, **options)["removed"] == [str(at.undo), str(at.plan)] and key.exists()


def test_forget_undo_leaves_every_file_it_cannot_prove_is_this_maskings(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    folder = tmp_path / "masking"
    folder.mkdir()
    at = SimpleNamespace(plan=folder / "run.plan.json", undo=folder / "run.undo.json")
    rows = mask.prepare(db.db_path, at.plan, at.undo)["rows"]
    mask.apply_plan(db.db_path, at.plan, at.undo, apply=True, expect_rows=rows)
    text = at.plan.read_text()

    def beside(name, content, mode=0o600):
        (folder / name).write_text(content)
        (folder / name).chmod(mode)

    beside("edited.json", text + " ")
    beside("not-a-plan.json", "{}")
    beside("readable.json", text, 0o644)
    beside("other-store.db", text)
    beside("other-store.db-wal", "")
    (folder / "link.json").symlink_to(at.plan)
    os.mkfifo(folder / "pipe", 0o600)
    (folder / "folder").mkdir()
    dry = mask.forget_undo(at.undo)
    assert dry["files"] == [str(at.undo), str(mask._key_path(at.undo)), str(at.plan)]
    assert dry["other_files"] == 7 and dry["others"].startswith("7 other files beside it")
    assert not any(name in json.dumps(dry) for name in ("edited", "readable", "link.json", "pipe"))
    os.link(at.plan, folder / "second-name.json")  # one content, two names: neither goes
    dry = mask.forget_undo(at.undo)
    assert str(at.plan) not in dry["files"] and dry["other_files"] == 9
    done = mask.forget_undo(at.undo, apply=True, owner_approval=APPROVAL)
    assert len(done["removed"]) == 2 and at.plan.read_text() == text and len(list(folder.iterdir())) == 10


def test_forget_undo_never_chooses_between_two_copies_of_the_plan(db):
    add(db, "c", f"api_key={VALUE}")
    at, _, _ = run(db)
    others = mask.forget_undo(at.undo)["other_files"]
    copy = at.plan.with_name("private-backup.json")
    copy.write_text(at.plan.read_text())
    copy.chmod(0o600)
    kept = [str(at.undo), str(mask._key_path(at.undo))]
    dry = mask.forget_undo(at.undo)
    assert dry["files"] == kept and dry["other_files"] == others + 2
    assert "Several files hold this plan" in dry["others"] and "not found" not in dry["others"]
    done = mask.forget_undo(at.undo, apply=True, owner_approval=APPROVAL)
    assert done["removed"] == kept and at.plan.exists() and copy.exists()
    assert not any(file.name in json.dumps([dry, done]) for file in (at.plan, copy))


@pytest.mark.parametrize("as_link", [False, True])
@pytest.mark.parametrize("swapped", ["undo", "key", "plan"])
def test_forget_undo_keeps_a_file_that_was_swapped_after_the_check(db, tmp_path, monkeypatch, swapped, as_link):
    add(db, "c", f"api_key={VALUE}")
    at, _, _ = run(db)
    everything = {"undo": at.undo, "key": mask._key_path(at.undo), "plan": at.plan}
    target = everything[swapped]
    aside = tmp_path / "aside"
    aside.mkdir()

    def swap():
        if (aside / "checked").exists():
            return
        target.rename(aside / "checked")
        if as_link:
            target.symlink_to(aside / "checked")
        else:
            target.write_text("unrelated")

    unlink, look = os.unlink, mask._beside_undo

    def swap_after_first(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        swap()

    def swap_after_check(*args):
        found = look(*args)
        swap()
        return found

    if swapped == "undo":
        monkeypatch.setattr(mask, "_beside_undo", swap_after_check)
    else:
        monkeypatch.setattr(mask.os, "unlink", swap_after_first)
    if swapped == "undo":
        assert refusal(mask.forget_undo, at.undo, apply=True, owner_approval=APPROVAL) == "undo-file-changed"
        assert all(map(os.path.lexists, everything.values())) and (aside / "checked").exists()
        return
    result = CliRunner().invoke(
        app, ["mask-at-rest", "forget-undo", "--undo-file", str(at.undo), "--apply", "--owner-approval", APPROVAL]
    )
    done = json.loads(result.stdout.splitlines()[-1])
    assert result.exit_code == 1 and done["changed"] == 1
    assert target.is_symlink() if as_link else target.read_text() == "unrelated"
    assert (aside / "checked").exists()
    assert done["removed"] == [str(file) for name, file in everything.items() if name != swapped]
    assert "1 file changed meanwhile and stayed" in done["others"]


def test_forget_undo_without_the_plan_beside_it_says_so(db, tmp_path):
    add(db, "c", f"api_key={VALUE}")
    at, _, _ = run(db)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    at.plan.rename(elsewhere / "plan.json")
    dry = mask.forget_undo(at.undo)
    assert dry["files"] == [str(at.undo), str(mask._key_path(at.undo))]
    assert "plan was not found" in dry["others"]
    data = json.loads(at.undo.read_text())
    del data["plan_sha256"]  # no proof, no removal
    at.undo.write_text(json.dumps(data))
    (elsewhere / "plan.json").rename(at.plan)
    assert str(at.plan) not in mask.forget_undo(at.undo)["files"]


def test_the_command_line_says_what_was_left_and_where_the_undo_is(db):
    add(db, "c", f"api_key={VALUE} {STRIPE}")
    at = files(db)
    out = []

    def cli(*args, code=0):
        result = CliRunner().invoke(app, ["mask-at-rest", *map(str, args)])
        out.append(result.output)
        assert result.exit_code == code, result.output
        return json.loads(result.stdout.strip().splitlines()[-1])

    base = ["--db", db.db_path, "--plan", at.plan, "--undo-file", at.undo]
    number = number_of(cli("prepare", *base), "stripe")
    add(db, "new", f"api_key={made_up(63)}")
    rows = cli("apply", *base, "--leave-out", number)["expect_rows"]
    assert cli("apply", *base, "--leave-out", number, "--apply", "--expect-rows", rows)["committed"]
    assert "At least 3 rows arrived after prepare and hold a key" in out[-1] and "only a new prepare" in out[-1]
    assert str(at.undo) in out[-1] and "brainlayer mask-at-rest forget-undo" in out[-1]
    assert content(db, "c") == f"api_key=[REDACTED:assignment] {STRIPE}"
    assert cli("forget-undo", "--undo-file", at.undo)["dry_run"] and at.undo.exists()
    assert cli("forget-undo", "--undo-file", at.undo, "--apply", code=1)["reason"] == "owner-approval-required"
    assert cli("forget-undo", "--undo-file", at.undo, "--apply", "--owner-approval", APPROVAL)["removed"]
    assert not at.undo.exists() and VALUE[:8] not in "".join(out) and STRIPE[:14] not in "".join(out)
