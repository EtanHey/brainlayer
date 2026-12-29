from pathlib import Path

import apsw
import pytest
import yaml


class InventedStore:
    def __init__(self, paths):
        self.conn = apsw.Connection(":memory:")
        self.conn.execute("CREATE TABLE session_context(session_id, started_at, project)")
        self.conn.execute("CREATE TABLE file_interactions(session_id, file_path, project)")
        for i, path in enumerate(paths):
            sid = f"sample{i}"
            self.conn.execute("INSERT INTO session_context VALUES (?, ?, 'demo')", (sid, i))
            self.conn.executemany("INSERT INTO file_interactions VALUES (?, ?, 'demo')", [(sid, path)] * (i + 1))

    def get_session_context(self, sid):
        return {"session_id": sid}

    def get_session_operations(self, sid):
        return []

    def get_file_timeline(self, path, *, project, limit, exact):
        assert exact
        return [{"action": f"edited {path}"}]

    def get_plan_linking_stats(self):
        return {}


@pytest.mark.parametrize("force", [False, True])
def test_distinct_file_histories(tmp_path, isolate_brainlayer_runtime_paths, force):
    import brainlayer
    from brainlayer.pipeline import obsidian_export

    src = Path(__file__).resolve().parents[1] / "src"
    assert Path(brainlayer.__file__).resolve() == src / "brainlayer/__init__.py"
    assert Path(obsidian_export.__file__).resolve() == src / "brainlayer/pipeline/obsidian_export.py"
    paths = ["api/index.ts", "web/index.ts"]
    store = InventedStore(paths)
    counts = obsidian_export.export_obsidian(store, str(tmp_path), force=force)
    notes = list((tmp_path / "Files").glob("*.md"))
    assert (counts["files"], len(notes)) == (2, 2)
    for i, path in enumerate(paths):
        (note,) = [n for n in notes if f"Full path: `{path}`" in n.read_text()]
        assert f"| edited {path} |" in note.read_text()
        session = (tmp_path / "Sessions" / f"unknown session (sample{i}).md").read_text()
        assert f"[[Files/{note.stem}]]" in session
        assert f'file_paths: ["{path}"]' in session
        assert f'WHERE contains(file_paths, "{path}")' in note.read_text()


def test_stable_sanitized_names_and_incremental_edits(tmp_path, isolate_brainlayer_runtime_paths):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    paths = ["api/index.ts", "web/index.ts", "a/b:c.js", "b/b?c.py", "single.txt"]
    destinations = []
    for order in (paths, paths[::-1]):
        vault = tmp_path / order[0].split("/")[0]
        store = InventedStore(order)
        assert export_obsidian(store, str(vault), project="demo")["files"] == len(paths)
        notes = list((vault / "Files").glob("*.md"))
        assert len(notes) == len(paths)
        destinations.append({n.read_text(): n.name for n in notes})
        assert (vault / "Files/single.md").is_file()
        for note in notes:
            note.write_text("invented user edit")
        legacy = vault / "Files/index.md"
        legacy.write_text("legacy edit")
        assert export_obsidian(store, str(vault))["files"] == 0
        assert all(note.read_text() == "invented user edit" for note in notes)
        assert export_obsidian(store, str(vault), force=True)["files"] == len(paths)
        assert legacy.read_text() == "legacy edit"
        assert {n.read_text(): n.name for n in notes} == destinations[-1]
    assert destinations[0] == destinations[1]


@pytest.fixture
def export_store(tmp_path, isolate_brainlayer_runtime_paths):
    import brainlayer
    from brainlayer import session_repo
    from brainlayer.vector_store import VectorStore

    src = Path(__file__).resolve().parents[1] / "src/brainlayer"
    assert Path(brainlayer.__file__).resolve() == src / "__init__.py"
    assert Path(session_repo.__file__).resolve() == src / "session_repo.py"
    store = VectorStore(tmp_path / "invented.db")
    try:
        yield store
    finally:
        store.close()


def record(store, sid, paths):
    store.store_session_context(sid, "demo")
    store.store_file_interactions(
        [
            {"session_id": sid, "project": "demo", "file_path": path, "action": sid, "timestamp": "2026-01-01"}
            for path in paths
        ]
    )


@pytest.mark.parametrize(
    "path,other",
    [
        ("api/index.ts", "web/api/index.ts"),
        ("/p/index.ts", "/p/Index.ts"),
        ("a_b.ts", "axb.ts"),
        ("a%b.ts", "axyzb.ts"),
    ],
)
def test_literal_timeline(tmp_path, export_store, path, other):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    record(export_store, "foreign", [other])
    record(export_store, "mine", [path])
    # The default lookup is a literal fragment: "_" and "%" match only themselves.
    found = {path} if "_" in path or "%" in path else {path, other}
    assert {i["file_path"] for i in export_store.get_file_timeline(path)} == found
    vault = tmp_path / "vault"
    export_obsidian(export_store, str(vault), project="demo")
    (note,) = [n for n in (vault / "Files").glob("*.md") if f"Full path: `{path}`" in n.read_text()]
    assert "| mine |" in note.read_text()
    assert "| foreign |" not in note.read_text()


@pytest.mark.parametrize("force", [False, True])
def test_top_100_keeps_suffix(tmp_path, export_store, force):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    vault = tmp_path / "vault"
    path = "api/index.ts"
    record(export_store, "first", [path, "web/index.ts"])
    export_obsidian(export_store, str(vault))
    (note,) = [n for n in (vault / "Files").glob("index-*.md") if f"Full path: `{path}`" in n.read_text()]
    note.write_text(note.read_text() + "my remarks")
    record(export_store, "new", [path])
    record(export_store, "filler", [f"other/{i}.ts" for i in range(99)] * 2)
    counts = export_obsidian(export_store, str(vault), force=force)
    session = (vault / "Sessions/unknown session (new).md").read_text()
    assert f"[[Files/{note.stem}]]" in session
    assert not (vault / "Files/index.md").exists()
    assert counts["files"] == (100 if force else 99)
    assert ("my remarks" in note.read_text()) is not force


def linked_stems(session):
    return [
        line.removeprefix("- [[Files/").removesuffix("]]")
        for line in session.splitlines()
        if line.startswith("- [[Files/")
    ]


def frontmatter(note):
    return yaml.safe_load(note.split("---\n", 2)[1])


def test_export3_wiki_targets(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    paths = ["a/n#me.ts", "b/n[me.ts", "c/n]me.ts", "d/n^me.ts", "e/n-me.ts", "f/safe.ts"]
    record(export_store, "symbols", paths)
    vault = tmp_path / "vault"
    counts = export_obsidian(export_store, str(vault))
    session = (vault / "Sessions/unknown session (symbols).md").read_text()
    stems = linked_stems(session)
    assert counts["files"] == len(set(stems)) == len(paths)
    broken = [s for s in stems if set(s) & set("#[]^") or not (vault / "Files" / f"{s}.md").is_file()]
    assert len(broken) == 0, broken
    assert "safe" in stems
    assert set(frontmatter(session)["file_paths"]) == set(paths)
    for path, stem in zip(frontmatter(session)["file_paths"], stems, strict=True):
        note = (vault / "Files" / f"{stem}.md").read_text()
        assert frontmatter(note)["file"] == path
        if stem != "safe":
            assert f'WHERE contains(file_paths, "{path}")' in note
    edited = vault / "Files" / f"{stems[0]}.md"
    edited.write_text("keep this remark")
    assert export_obsidian(export_store, str(vault))["files"] == 0
    assert edited.read_text() == "keep this remark"
    assert export_obsidian(export_store, str(vault), force=True)["files"] == len(paths)
    assert linked_stems((vault / "Sessions/unknown session (symbols).md").read_text()) == stems
    assert frontmatter(edited.read_text())["file"] == frontmatter(session)["file_paths"][0]


def test_export3_quoted_frontmatter(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    path = "#draft[1]^note.ts"
    record(export_store, "quoted", [path])
    vault = tmp_path / "vault"
    export_obsidian(export_store, str(vault))
    session = (vault / "Sessions/unknown session (quoted).md").read_text()
    (stem,) = linked_stems(session)
    assert frontmatter((vault / "Files" / f"{stem}.md").read_text())["file"] == path
    assert frontmatter(session)["files"] == [path]
    assert frontmatter(session)["file_paths"] == [path]


def test_export3_path_limit(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    paths = [f"folder{i:02}/index.ts" for i in range(1, 32)]
    record(export_store, "many", paths)
    vault = tmp_path / "vault"
    assert export_obsidian(export_store, str(vault))["files"] == 31
    session = (vault / "Sessions/unknown session (many).md").read_text()
    stems = linked_stems(session)
    assert len(stems) == len(set(stems)) == 30
    notes = [(vault / "Files" / f"{stem}.md").read_text() for stem in stems]
    linked = [frontmatter(note)["file"] for note in notes]
    listed = frontmatter(session)["file_paths"]
    missing = set(linked) - set(listed)
    assert len(missing) == 0, missing
    assert listed == linked
    assert len(set(paths) - set(listed)) == 1
    for position in (21, 30):
        assert f'WHERE contains(file_paths, "{listed[position - 1]}")' in notes[position - 1]


@pytest.mark.parametrize("projection", ["file", "session"])
@pytest.mark.parametrize(
    "source,expected",
    [
        pytest.param("\x7f", "\x7f", id="del"),
        pytest.param("\x85", "\x85", id="nel"),
        pytest.param(" \u2028 ", " \u2028 ", id="ls"),
        pytest.param(" \u2029 ", " \u2029 ", id="ps"),
        pytest.param("\ud800", "\ufffd", id="surrogate"),
        pytest.param("שלום🚀", "שלום🚀", id="unicode"),
    ],
)
def test_path_frontmatter_utf8(tmp_path, isolate_brainlayer_runtime_paths, projection, source, expected):
    import brainlayer
    from brainlayer.pipeline import obsidian_export

    src = Path(__file__).resolve().parents[1] / "src/brainlayer"
    assert Path(brainlayer.__file__).resolve() == src / "__init__.py"
    assert Path(obsidian_export.__file__).resolve() == src / "pipeline/obsidian_export.py"
    path = f"demo/start{source}end.ts"
    stem = f"start{expected}end"
    original = f"demo/{stem}.ts"
    if projection == "file":
        note = obsidian_export.generate_file_note(path, [], disambiguated=True)
    else:
        note = obsidian_export.generate_session_note({"session_id": "example"}, [], [path], {path: stem})

    target = tmp_path / f"{projection}.md"
    target.write_text(note, encoding="utf-8")
    emitted = target.read_text(encoding="utf-8")
    metadata = frontmatter(emitted)
    if projection == "file":
        assert metadata["file"] == original
        assert f"# {stem}.ts" in emitted
    else:
        assert metadata["files"] == [f"{stem}.ts"]
        assert metadata["file_paths"] == [original]
        assert f"[[Files/{stem}]]" in emitted


def test_surrogate_file_destination(tmp_path, isolate_brainlayer_runtime_paths):
    from brainlayer.pipeline import obsidian_export

    src = Path(__file__).resolve().parents[1] / "src/brainlayer"
    assert Path(obsidian_export.__file__).resolve() == src / "pipeline/obsidian_export.py"
    path = "demo/part\udcffend.ts"
    names = obsidian_export._file_note_names([path], tmp_path)
    assert names[path] == "part\ufffdend"
    target = tmp_path / f"{names[path]}.md"
    target.write_text(obsidian_export.generate_file_note(path, []), encoding="utf-8")
    session = obsidian_export.generate_session_note({"session_id": "sample"}, [], [path], names)
    assert linked_stems(session) == [target.stem]
    assert frontmatter(target.read_text(encoding="utf-8"))["file"] == "demo/part\ufffdend.ts"
