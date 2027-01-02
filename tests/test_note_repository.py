"""Repository attribution through real note producers, with invented session files."""

import json
import re

import pytest

from brainlayer import scoping
from brainlayer import watcher_bridge as bridge
from brainlayer.hooks.indexer import RealtimeIndexer
from brainlayer.ingest.codex import parse_codex_session
from brainlayer.note_project import encode_folder
from brainlayer.vector_store import VectorStore
from tests.test_stop_hook_queue import run_hook

TEXT = "The gardener measured the water levels in all six beds before planning the next irrigation cycle."
SLUG = "new-lane-0123456789abcdef"
GUEST = encode_folder("/home/guest")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BRAINLAYER_QUEUE_DIR", str(tmp_path / "queue"))
    config = tmp_path / ".config/brainlayer/scopes.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "scopes:\n  ~/Gits/site.com: website\n  ~/Gits/site.com/docs: manual\n  ~/Gits/tool-maker: makers\n  ~/Gits/tool: short\n"
    )
    monkeypatch.setattr(scoping, "_SCOPES_PATH", config)
    monkeypatch.setattr(scoping, "_cached_scopes", None)
    return tmp_path


def flush(home, source):
    db = home / "test.db"
    VectorStore(db).close()
    entry = {"type": "user", "message": {"role": "user", "content": TEXT}, "_source_file": str(source)}
    bridge.create_flush_callback(db, arbitrated=True)([entry])
    return json.loads(next((home / "queue").glob("watcher-*.jsonl")).read_text())


@pytest.mark.parametrize(
    "relative,expected,has_cwd",
    [
        (f".t3/worktrees/tool-maker/{SLUG}", "makers", True),
        (f".t3/worktrees/Gits/{SLUG}/site.com", "website", False),
        ("Gits/brainlayer/.worktrees/r42/src", "brainlayer", False),
        ("Gits/golems/packages/coach", "golems", True),
        ("Gits/site.com", "website", False),
        ("Gits/brainlayer-new/subdir", "brainlayer-new", True),
        ("Gits/new.site/.worktrees/r42/src", "new.site", True),
        ("Gits/site.com/docs/page", "manual", True),
        ("Gits/site.com/docs", "manual", False),
        (".t3/scratch/2027-01-01-secret-title", "t3-scratch", False),
        (".t3/scratch/2027-01-01-secret-title", "t3-scratch", True),
        (".t3/worktrees/Gits/t3-01234567-abcdef0123456789/site.com", "website", False),
    ],
)
def test_claude_folder(home, relative, expected, has_cwd):
    cwd = str(home / relative)
    folder = re.sub(r"[^a-zA-Z0-9]", "-", cwd)
    source = home / ".claude/projects" / folder / "session.jsonl"
    source.parent.mkdir(parents=True)
    lines = [{"cwd": str(home / "Gits/other")}]
    if has_cwd:
        lines.insert(0, {"cwd": cwd})
    source.write_text("".join(json.dumps(x) + "\n" for x in lines))
    row = flush(home, source)
    assert row["project"] == expected
    assert row["chunk_id"] == bridge._realtime_chunk_id(
        "session", bridge._normalize_project_name(folder), bridge.normalized_exact_hash(TEXT)[:16]
    )


@pytest.mark.parametrize(
    "relative,expected",
    [
        (".t3/worktrees/my-repo/t3-abcdef12", "my-repo"),
        (f".t3/worktrees/Gits/{SLUG}/site.com/docs/src", "manual"),
        ("Gits/site.com/.worktrees/lane/docs", "manual"),
        ("elsewhere/src", "src"),
        (".t3/scratch/2027-01-01-secret-title", "t3-scratch"),
    ],
)
def test_codex_session(home, relative, expected):
    cwd = str(home / relative)
    source = home / ".codex/sessions/rollout.jsonl"
    source.parent.mkdir(parents=True)
    lines = [
        {"type": "session_meta", "payload": {"cwd": cwd, "id": "example"}},
        {"type": "turn_context", "payload": {"cwd": str(home / "Gits/other")}},
        {
            "type": "response_item",
            "payload": {"role": "user", "type": "message", "content": [{"type": "input_text", "text": TEXT}]},
        },
    ]
    source.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert [row["project"] for row in parse_codex_session(source)] == [expected]
    row = flush(home, source)
    assert row["project"] == expected
    assert row["chunk_id"] == bridge._realtime_chunk_id(
        "rollout", relative.split("/")[-1], bridge.normalized_exact_hash(TEXT)[:16]
    )


def test_stop_and_indexer(home):
    cwd = str(home / "Gits/site.com/.worktrees/r42/src")
    run_hook(home, TEXT, cwd=cwd).check_returncode()
    assert json.loads(next((home / ".brainlayer/queue").glob("*.jsonl")).read_text())["project"] == "website"
    assert RealtimeIndexer._extract_project(cwd) == "website"


def test_scratch_after_cd(home):
    from brainlayer.note_project import encoded_project, repository_project

    cwd = "/home/guest/.t3/scratch/2027-01-01-secret-title"
    source = home / "projects" / encode_folder(cwd) / "session.jsonl"
    assert hook_project(home, home / "Gits/other", source) == "t3-scratch"
    assert RealtimeIndexer._extract_project(cwd) == "t3-scratch"
    assert encoded_project(encode_folder(cwd)[1:]) == "t3-scratch"
    assert repository_project("~/.t3/scratchpad/chat") is None
    assert repository_project("~/Gits/example/.t3/scratch/chat") == "example"


def test_exact_folder_only(home, monkeypatch):
    from brainlayer import note_project

    root = home / "Gits"
    root.mkdir()
    folder = GUEST + "-Gits-river-shop"
    monkeypatch.setattr(note_project, "monotonic", lambda: 0, raising=False)
    assert note_project.encoded_project(folder) is None
    (root / "river.shop").mkdir()
    (root / "river_shop").touch()
    monkeypatch.setattr(note_project, "monotonic", lambda: 3600)
    assert note_project.encoded_project(folder) == "river.shop"
    assert note_project.encoded_project(folder + "-src") is None
    assert note_project.encoded_project(folder + "--worktrees-lane") is None
    (root / "river-shop").mkdir()
    monkeypatch.setattr(note_project, "monotonic", lambda: 7200)
    assert note_project.encoded_project(folder) is None


def test_invalid_session(home):
    result = run_hook(home, TEXT, session_id="bad\ud800")
    assert result.returncode == 1
    assert "refused invalid session identifier" in result.stderr
    assert not (home / ".brainlayer/queue").exists()


@pytest.mark.parametrize("written, queued", [(False, False), (False, True), (True, True)])
def test_replay_old_row_and_alias(home, monkeypatch, written, queued):
    from brainlayer.drain import drain_once

    monkeypatch.setenv("BRAINLAYER_DRAIN_EMBED", "0")
    db = home / "replay.db"
    queue = home / "queue"
    VectorStore(db).close()
    entries = []
    for stem in ("first", "second"):
        source = home / ".codex/sessions" / (stem + ".jsonl")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(
            json.dumps({"type": "session_meta", "payload": {"cwd": str(home / ".t3/worktrees/my-repo/t3-abcdef12")}})
            + "\n"
        )
        entries.append({"type": "user", "message": {"role": "user", "content": TEXT}, "_source_file": str(source)})

    def read_files(queued):
        callback = bridge.create_flush_callback(db, arbitrated=queued)
        for entry in entries:
            callback([entry.copy()])
            if queued:
                assert drain_once(db_path=db, queue_dir=queue, log_path=home / "log") == 1
        store = VectorStore(db)
        try:
            return (
                list(store.conn.execute("SELECT id,project,aggregated_into FROM chunks ORDER BY rowid")),
                list(store.conn.execute("SELECT old_chunk_id,canonical_chunk_id FROM chunk_id_alias")),
            )
        finally:
            store.close()

    # Reproduce the previous basename assignment through the real writer.
    with monkeypatch.context() as legacy:
        legacy.setattr(bridge, "repository_project", lambda _: None)
        rows, aliases = read_files(written)
    # The queue keeps the second session's turn as its own shared row. Older stores hold an alias.
    assert {row[1] for row in rows} == {"t3-abcdef12"}
    assert (len(rows), len(aliases)) == ((2, 0) if written else (1, 1))
    assert (rows[1][2] if written else aliases[0][1]) == rows[0][0]
    assert read_files(queued) == (rows, aliases)


@pytest.mark.parametrize("mode", ["cli", "codex", "calendar", "new", "override"])
def test_batch_replay_old_alias(home, monkeypatch, mode):
    from typer.testing import CliRunner

    from brainlayer import cli, index_new, note_project
    from brainlayer.embeddings import EmbeddedChunk
    from brainlayer.ingest.codex import ingest_codex_session

    db = home / "batch.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setenv("BRAINLAYER_HOTLANE_BACKLOG_MAX_LOAD", "100000")
    monkeypatch.setattr(cli, "get_db_path", lambda: db)
    encoded = []

    def embed(chunks, **kwargs):
        encoded.extend(c.content for c in chunks)
        return [EmbeddedChunk(c, [0.5] * 1024) for c in chunks]

    monkeypatch.setattr(index_new, "embed_chunks", embed)
    cwd = str(home / ".t3/worktrees/bright.site/t3-abcdef12")

    def index(stem, override=None):
        root = home / stem
        path = root / encode_folder(cwd) / f"{stem}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode in ("codex", "override"):
            lines = [
                {"type": "session_meta", "payload": {"cwd": cwd, "id": stem}},
                {
                    "type": "response_item",
                    "payload": {"role": "user", "type": "message", "content": [{"type": "input_text", "text": TEXT}]},
                },
            ]
        else:
            lines = [{"type": "user", "cwd": cwd, "message": {"role": "user", "content": TEXT}}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        if mode in ("codex", "override"):
            ingest_codex_session(path, db, project_override=override)
        else:
            result = CliRunner().invoke(cli.app, ["index", str(root), "--force"])
            assert result.exit_code == 0, result.output
            if mode == "calendar" and note_project.repository_project(cwd):
                assert "INDEX_VECTORS checked=1 current=1" in result.output
        with VectorStore(db) as store:
            return (
                list(store.conn.execute("SELECT id,project FROM chunks ORDER BY id")),
                list(store.conn.execute("SELECT old_chunk_id,canonical_chunk_id FROM chunk_id_alias")),
            )

    with monkeypatch.context() as legacy:
        legacy.setattr(note_project, "repository_project", lambda _: None)
        index("first")
        rows, aliases = index("second")
    assert len(rows) == len(aliases) == 1
    assert rows[0][1] != "bright.site"
    assert aliases[0][1] == rows[0][0]
    if mode == "override":
        overridden, _ = index("second", override="explicit")
        assert [project for _, project in overridden] == [rows[0][1], "explicit"]
        return
    if mode == "new":
        new_rows, new_aliases = index("third")
        assert [project for _, project in new_rows] == [rows[0][1], "bright.site"]
        assert new_aliases == aliases
        return
    if mode == "calendar":
        monkeypatch.setenv("BRAINLAYER_LAUNCHD_SERVICE", "index")
        monkeypatch.setattr(cli, "_calendar_index_budget_s", lambda: 90)
    encoded.clear()
    replay = index("second")
    if mode == "calendar":
        assert encoded == []
    assert replay == (rows, aliases)


def test_stop_uses_original_folder_after_cd(home):
    folder = re.sub(r"[^a-zA-Z0-9]", "-", str(home / "Gits/site.com"))
    source = home / ".claude/projects" / folder / "session.jsonl"
    run_hook(home, TEXT, cwd=str(home / "Gits/other"), transcript_path=str(source)).check_returncode()
    assert json.loads(next((home / ".brainlayer/queue").glob("*.jsonl")).read_text())["project"] == "website"


def test_quoted_scope_matches_search(home, monkeypatch):
    from brainlayer.note_project import repository_project

    config = home / ".config/brainlayer/scopes.yaml"
    config.write_text('scopes:\n  "~/Gits/site.com": "public site" # full YAML\n')
    main = home / "Gits/site.com"
    main.mkdir(parents=True)
    monkeypatch.chdir(main)
    monkeypatch.setattr(scoping, "canonical_workspace_path", lambda cwd: cwd)
    assert (
        repository_project(str(home / ".t3/worktrees/site.com/id/src"))
        == scoping.resolve_project_scope()
        == "public site"
    )


def test_unrecognized_and_ambiguous_encoded_names(home):
    from brainlayer.note_project import encoded_project

    assert encoded_project(GUEST + "-Gits-brainlayerx-src") is None
    assert encoded_project(GUEST[1:] + "-Gits-brainlayer") == "brainlayer"
    assert encoded_project(GUEST + "--t3-worktrees-Gits-unknown-brainlayer") is None
    assert encoded_project(GUEST + "--t3-worktrees-tool-maker-t3-cafebabe") == "makers"
    config = home / ".config/brainlayer/scopes.yaml"
    config.write_text("scopes:\n  ~/Gits/site.com: dot\n  ~/Gits/site-com: dash\n")
    assert encoded_project(GUEST + "-Gits-site-com") is None


@pytest.mark.parametrize(
    "relative,expected",
    [(".t3/worktrees/bright.site/t3-abcdef12", "bright.site"), (".t3/scratch/2027-01-01-title", "t3-scratch")],
)
def test_batch_index_keeps_launch_project(home, monkeypatch, relative, expected):
    from typer.testing import CliRunner

    from brainlayer import index_new
    from brainlayer.cli import app

    cwd = str(home / relative)
    source = home / "projects"
    folder = source / re.sub(r"[^a-zA-Z0-9]", "-", cwd)
    folder.mkdir(parents=True)
    (folder / "session.jsonl").write_text(
        "".join(
            json.dumps({"type": "user", "cwd": path, "message": {"role": "user", "content": TEXT}}) + "\n"
            for path in [cwd, str(home / "Gits/other")]
        )
    )
    db = home / "batch.db"
    VectorStore(db).close()
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    projects = []

    def capture(chunks, **kwargs):
        projects.append(kwargs["project"])
        return len(chunks)

    monkeypatch.setattr(index_new, "index_chunks_to_sqlite", capture)
    result = CliRunner().invoke(app, ["index", str(source), "--force"])
    assert result.exit_code == 0, result.output
    assert projects == [expected]


def hook_project(home, cwd, source):
    run_hook(home, TEXT, cwd=str(cwd), transcript_path=str(source)).check_returncode()
    return json.loads(next((home / ".brainlayer/queue").glob("*.jsonl")).read_text())["project"]


@pytest.mark.parametrize(
    "name", ["golems-dashboard", "brainlayer-phoenix", "cmux-mcp-standalone", "brainlayer-grill", "golems-bake-a55"]
)
def test_round_one_ambiguous(home, name):
    folder = f"{GUEST}-Gits-{name}"
    source = home / ".claude/projects" / folder / "session.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"cwd": str(home / "Gits/other")}))
    assert flush(home, source)["project"] == name
    launch = home / "Gits" / name
    source = source.parents[1] / re.sub("[^a-zA-Z0-9]", "-", str(launch)) / "session.jsonl"
    assert hook_project(home, launch / "src", source) == name


@pytest.mark.parametrize(
    "config",
    [
        "scopes: [a,b]",
        "scopes: 3",
        "scopes:\n  ~/Gits/demo: 123",
        "scopes: [",
        None,
        "42",
        "scopes:\n  5: test\n  ~/Gits/demo: label",
    ],
)
def test_round_one_config(home, config):
    path = home / ".config/brainlayer/scopes.yaml"
    if config is None:
        path.unlink()
    else:
        path.write_text(config)
    cwd = home / "Gits/demo/src"
    source = home / ".claude/projects" / re.sub("[^a-zA-Z0-9]", "-", str(cwd)) / "session.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"cwd": str(cwd)}))
    expected = "label" if config and "label" in config else "demo"
    assert hook_project(home, cwd, source) == expected
    assert flush(home, source)["project"] == expected


@pytest.mark.parametrize("padding,expected", [(0, "brand.new"), (65536, "src")])
def test_round_one_start(home, padding, expected):
    cwd = home / "Gits/brand.new"
    source = home / ".claude/projects" / re.sub("[^a-zA-Z0-9]", "-", str(cwd)) / "session.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("broken\n" + " " * padding + json.dumps({"cwd": str(cwd)}))
    assert hook_project(home, home / "Gits/other/src", source) == expected


def test_round_one_t3(home):
    from brainlayer.note_project import encoded_project

    assert encoded_project(GUEST + "--t3-worktrees-tokenlayer-t3-abcdef12-0123456789abcdef") == "tokenlayer"
    assert encoded_project(GUEST + "--t3-worktrees-unknown-some-slug-0123456789abcdef") is None
    # brainlayer/phoenix-t3-abcdef12 encodes alike
    assert encoded_project(GUEST + "--t3-worktrees-brainlayer-phoenix-t3-abcdef12") is None
    assert encoded_project(GUEST + "--t3-worktrees-Gits-t3-abcdef12-golems-dashboard") is None


@pytest.mark.parametrize(
    "name",
    ["golems-dashboard", "brainlayer-phoenix", "cmux-mcp-standalone", "brainlayer-grill", "golems-bake-a55", "golems"],
)
def test_free_slug_needs_a_path_from_the_session(home, name):
    from brainlayer.note_project import encoded_project

    launch = home / ".t3/worktrees" / name / "fix-x-0123456789abcdef"
    folder = re.sub("[^a-zA-Z0-9]", "-", str(launch))
    assert encoded_project(folder) is None
    # A subagent after a cd names only a folder below the launch folder.
    source = home / "projects" / folder / "session.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"cwd": str(launch / "src/deep")}))
    assert flush(home, source)["project"] == name
    assert hook_project(home, launch / "app", source) == name


def test_round_one_import(home, monkeypatch):
    from tests import test_stop_hook_queue as stop

    env = stop.environment(home)
    monkeypatch.setattr(stop, "environment", lambda _: dict(env, PYTHONPROFILEIMPORTTIME="1"))
    (home / ".config/brainlayer/scopes.yaml").write_text(
        '# mapping\nscopes:\n  ~/Gits/demo: "6pm-mini"\n# end\ndefault: "all"\n'
    )
    result = run_hook(home, TEXT, cwd=str(home / "Gits/demo/src"))
    result.check_returncode()
    assert "brainlayer.note_project" in result.stderr
    assert "yaml" not in result.stderr
    assert json.loads(next((home / ".brainlayer/queue").glob("*.jsonl")).read_text())["project"] == "6pm-mini"


@pytest.mark.parametrize(
    "relative",
    [
        "Gits/golems/packages/coach",
        "Gits/site.com/docs/page",
        ".t3/worktrees/Gits/t3-01234567-abcdef0123456789/site.com/src",
    ],
)
def test_ambiguous_subpath_keeps_previous_name(home, relative):
    from brainlayer.note_project import encoded_project

    folder = re.sub("[^a-zA-Z0-9]", "-", str(home / relative))
    source = home / ".claude/projects" / folder / "session.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("{}\n")
    assert encoded_project(folder) is None
    assert flush(home, source)["project"] == bridge._normalize_project_name(folder)


def test_hook_skips_unreadable_transcript(home):
    source = home / ".claude/projects/session.jsonl"
    source = source.parent / re.sub("[^a-zA-Z0-9]", "-", str(home / "Gits/brainlayer-phoenix")) / source.name
    source.mkdir(parents=True)
    assert hook_project(home, home / "Gits/brainlayer-phoenix/src", source) == "brainlayer-phoenix"
