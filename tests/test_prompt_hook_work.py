"""The prompt hook runs before every prompt: these tests count its work, never its time."""

import importlib.util
import itertools
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "hooks/brainlayer-prompt-search.py"
PROMPT = "please look at what changed in Marlowe Quill since the last release"

# The two tables as vector_store.py creates them: which index exists decides which row wins a tie.
SCHEMA = """
    CREATE TABLE kg_entities(id TEXT PRIMARY KEY, entity_type TEXT NOT NULL, name TEXT NOT NULL,
                             UNIQUE(entity_type, name));
    CREATE INDEX idx_kg_entities_type ON kg_entities(entity_type);
    CREATE INDEX idx_kg_entities_name ON kg_entities(name);
    CREATE TABLE kg_entity_aliases(alias TEXT NOT NULL, entity_id TEXT NOT NULL, alias_type TEXT DEFAULT 'name',
                                   PRIMARY KEY (alias, entity_id));
    CREATE INDEX idx_kg_alias_entity ON kg_entity_aliases(entity_id);
    CREATE INDEX idx_kg_alias_type ON kg_entity_aliases(alias_type);
"""


@pytest.fixture
def hook():
    spec = importlib.util.spec_from_file_location("brainlayer_prompt_hook_work", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def names_db(entities=(), aliases=(), path=":memory:"):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO kg_entities(id, entity_type, name) VALUES (?, ?, ?)", entities)
    conn.executemany("INSERT INTO kg_entity_aliases(alias, entity_id) VALUES (?, ?)", aliases)
    conn.commit()
    return conn


def run_process(args, tmp_path, **env):
    keep = {key: value for key, value in os.environ.items() if not key.startswith("BRAINLAYER_ENTITY")}
    keep.update(HOME=str(tmp_path), PYTHONPATH=str(ROOT / "src"), **env)
    prompt = json.dumps({"prompt": PROMPT, "session_id": ""})
    return subprocess.run([sys.executable, *args], input=prompt, capture_output=True, text=True, check=True, env=keep)


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "store.db"
    conn = names_db([("e1", "person", "Marlowe Quill")], path=path)
    conn.executescript(
        "CREATE TABLE kg_entity_chunks(entity_id, chunk_id, relevance);"
        "CREATE TABLE chunks(id, content, created_at, project, tags);"
    )
    conn.close()
    return {"BRAINLAYER_DB": str(path), "BRAINLAYER_PROMPT_CLASSIFICATION_LOG": str(tmp_path / "prompts.jsonl")}


def test_a_prompt_without_hebrew_does_not_load_abydos(tmp_path, store):
    done = run_process(["-X", "importtime", str(HOOK)], tmp_path, **store)

    assert done.stdout == "[Entity: Marlowe Quill -- person]\n"
    loaded = {line.rsplit("|", 1)[-1].strip() for line in done.stderr.splitlines()}
    assert "brainlayer.classify" in loaded  # The list is a real one.
    assert not {name for name in loaded if name.split(".")[0] in {"abydos", "tempfile"}}


def test_importing_phonetic_does_not_load_abydos(tmp_path):
    code = "import sys, brainlayer.phonetic as p; assert 'abydos' not in sys.modules; print(p.phonetic_match('Noa', 'נועה'))"
    assert run_process(["-c", code], tmp_path).stdout == "True\n"


def test_the_name_look_up_does_not_grow_with_the_store(hook):
    """Fails when a statement reads the whole entity or alias table."""

    def steps(others):
        conn = names_db(
            [("e1", "person", "Marlowe Quill")] + [(f"x{i}", "tool", f"Zephyr {i}") for i in range(others)],
            [("mq", "e1")] + [(f"zed{i}", f"x{i}") for i in range(others)],
        )
        count = itertools.count()
        conn.set_progress_handler(lambda: next(count) and None, 1)
        assert [match["id"] for match in hook.detect_entities_in_prompt(PROMPT, conn)] == ["e1"]
        return next(count)

    assert steps(3000) < 2 * steps(30)


def test_a_busy_entity_costs_one_note_not_all_its_notes(hook):
    conn = sqlite3.connect(":memory:")
    read = []
    conn.create_function("read_note", 1, lambda tags: read.append(1) or tags)
    conn.executescript("""
        CREATE TABLE kg_entity_chunks(entity_id, chunk_id, relevance);
        CREATE TABLE notes(id PRIMARY KEY, content, created_at, project, tags);
        CREATE VIEW chunks AS SELECT id, content, created_at, project, read_note(tags) AS tags FROM notes;
    """)
    conn.executemany(
        "INSERT INTO notes VALUES (?, ?, '2026-01-01', NULL, NULL)", [(i, f"note {i}") for i in range(300)]
    )
    conn.executemany("INSERT INTO kg_entity_chunks VALUES ('e1', ?, ?)", [(i, i % 7) for i in range(300)])

    assert hook.get_entity_chunks("e1", conn, limit=1) == [("note 6", "2026-01-01", None, 6)]
    assert len(read) == 1


ODD_ENTITIES = [
    # Three types share one name, also in other letters: the first row of the full read wins.
    ("t1", "tool", "Quill Desk"),
    ("p1", "project", "quill desk"),
    ("p0", "project", "Quill  Desk"),
    ("a1", "agent", "QUILL DESK"),
    ("c1", "concept", "Quill"),
    ("t2", "technology", "Quill"),
    ("o1", "company", "Quill"),
    ("s1", "person", "\u00a0Ember\u2003Vale\n"),
    ("k1", "person", "\u212aestrel"),
    ("i1", "person", "\u0130lex"),
    ("h1", "person", "נועה"),
    ("n1", "person", "a"),
    ("e1", "person", " "),
]
ODD_ALIASES = [("QD", "t1"), ("qd", "a1"), ("qd", "p1"), ("\x1fqd", "o1"), ("orphan", "gone"), ("Ember", "p0")]


@pytest.mark.parametrize("analyze", [False, True], ids=["no-statistics", "statistics"])
@pytest.mark.parametrize(
    "prompt",
    [
        "is QUILL desk done",
        "quill or quill desk or quill",
        "qd",
        "ask ember  vale and ember",
        "a kestrel",
        "Ilex and ilex",
        "what does נועה say about QD",
        "orphan",
        "?!",
    ],
)
def test_the_narrow_look_up_finds_what_the_full_read_finds(hook, prompt, analyze):
    conn = names_db(ODD_ENTITIES, ODD_ALIASES)
    if analyze:
        conn.execute("ANALYZE")
    narrow = hook.detect_entities_in_prompt(prompt, conn)
    hook._ENTITY_CACHE = hook._ENTITY_CACHE_DB_PATH = None
    hook._MAX_NAME_STARTS = -1  # Every prompt counts as too long for the narrow look-up.
    assert narrow == hook.detect_entities_in_prompt(prompt, conn)


def test_an_unknown_index_choice_falls_back_to_the_full_read(hook, monkeypatch):
    monkeypatch.setattr(hook, "_ENTITY_ORDERS", {})
    conn = names_db(ODD_ENTITIES)
    assert [match["id"] for match in hook.detect_entities_in_prompt("quill desk", conn)] == ["a1"]


def test_the_name_ranges_hold_every_character_that_folds_to_a_prompt_word(hook):
    ranges = hook._name_ranges({"ink", "ks-", "42a", "נעה"})

    def held(text):
        return any(low <= text < high for low, high in ranges)

    for char in map(chr, itertools.chain(range(0xD800), range(0xE000, 0x110000))):
        assert held(char) or not char.isspace(), hex(ord(char))
        if char.lower() == "k":
            assert held(f"in{char}") and held(f"{char}s-"), hex(ord(char))
        elif len(char.lower()) == 1 and hook.ENTITY_TOKEN_RE.fullmatch(char.lower()):
            assert char.lower() in (char, char.swapcase()), hex(ord(char))


def test_the_last_log_row_has_the_time_and_nothing_of_the_prompt(tmp_path, store):
    run_process([str(HOOK)], tmp_path, **store)

    *rows, last = map(json.loads, Path(store["BRAINLAYER_PROMPT_CLASSIFICATION_LOG"]).read_text().splitlines())
    assert [row["classification"] for row in rows] == ["knowledge_question", "entity_lookup"]
    assert set(last) == {"event", "route", "hook_ms", "store_write_ms", "timestamp"}
    assert (last["event"], last["route"], last["store_write_ms"]) == ("hook_time", "entity_lookup", 0.0)
    assert last["hook_ms"] > 0


@pytest.mark.parametrize(("redirect", "code"), [(">&-", 0), ("| exit 0", 120)], ids=["no-stdout", "reader-gone"])
def test_the_quick_exit_keeps_the_exit_code(tmp_path, store, redirect, code):
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "src"), **store}
    # The prompt arrives after the reader has gone.
    command = f"(sleep 0.3; cat) | ('{sys.executable}' '{HOOK}'; echo $? >&2) {redirect}"
    done = subprocess.run(
        ["/bin/bash", "-c", command], input=json.dumps({"prompt": PROMPT}), capture_output=True, text=True, env=env
    )
    assert done.stderr.splitlines()[-1] == str(code)
