import re
from pathlib import Path

import apsw
import pytest
import yaml


class InventedStore:
    def __init__(self, paths):
        self.conn = apsw.Connection(":memory:")
        self.conn.execute(
            "CREATE TABLE session_context(session_id, started_at, project, branch, plan_name, plan_phase)"
        )
        self.conn.execute("CREATE TABLE file_interactions(session_id, file_path, project)")
        for i, path in enumerate(paths):
            sid = f"sample{i}"
            self.conn.execute("INSERT INTO session_context VALUES (?, ?, 'demo', NULL, NULL, NULL)", (sid, i))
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
        (note,) = [n for n in notes if f"Full path: `{path}`" in n.read_text(encoding="utf-8")]
        assert f"| edited {path} |" in note.read_text(encoding="utf-8")
        session = (tmp_path / "Sessions" / f"unknown session (sample{i}).md").read_text(encoding="utf-8")
        assert f"[[Files/{note.stem}]]" in session
        assert f'file_paths: ["{path}"]' in session
        assert f'WHERE contains(file_paths, "{path}")' in note.read_text(encoding="utf-8")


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
        destinations.append({n.read_text(encoding="utf-8"): n.name for n in notes})
        assert (vault / "Files/single.md").is_file()
        for note in notes:
            note.write_text("invented user edit")
        legacy = vault / "Files/index.md"
        legacy.write_text("legacy edit")
        assert export_obsidian(store, str(vault))["files"] == 0
        assert all(note.read_text(encoding="utf-8") == "invented user edit" for note in notes)
        assert export_obsidian(store, str(vault), force=True)["files"] == len(paths)
        assert legacy.read_text(encoding="utf-8") == "legacy edit"
        assert {n.read_text(encoding="utf-8"): n.name for n in notes} == destinations[-1]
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
    (note,) = [n for n in (vault / "Files").glob("*.md") if f"Full path: `{path}`" in n.read_text(encoding="utf-8")]
    assert "| mine |" in note.read_text(encoding="utf-8")
    assert "| foreign |" not in note.read_text(encoding="utf-8")


@pytest.mark.parametrize("force", [False, True])
def test_top_100_keeps_suffix(tmp_path, export_store, force):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    vault = tmp_path / "vault"
    path = "api/index.ts"
    record(export_store, "first", [path, "web/index.ts"])
    export_obsidian(export_store, str(vault))
    (note,) = [
        n for n in (vault / "Files").glob("index-*.md") if f"Full path: `{path}`" in n.read_text(encoding="utf-8")
    ]
    note.write_text(note.read_text(encoding="utf-8") + "my remarks")
    record(export_store, "new", [path])
    record(export_store, "filler", [f"other/{i}.ts" for i in range(99)] * 2)
    counts = export_obsidian(export_store, str(vault), force=force)
    session = (vault / "Sessions/unknown session (new).md").read_text(encoding="utf-8")
    assert f"[[Files/{note.stem}]]" in session
    assert not (vault / "Files/index.md").exists()
    assert counts["files"] == (100 if force else 99)
    assert ("my remarks" in note.read_text(encoding="utf-8")) is not force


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
    session = (vault / "Sessions/unknown session (symbols).md").read_text(encoding="utf-8")
    stems = linked_stems(session)
    assert counts["files"] == len(set(stems)) == len(paths)
    broken = [s for s in stems if set(s) & set("#[]^") or not (vault / "Files" / f"{s}.md").is_file()]
    assert len(broken) == 0, broken
    assert "safe" in stems
    assert set(frontmatter(session)["file_paths"]) == set(paths)
    for path, stem in zip(frontmatter(session)["file_paths"], stems, strict=True):
        note = (vault / "Files" / f"{stem}.md").read_text(encoding="utf-8")
        assert frontmatter(note)["file"] == path
        if stem != "safe":
            assert f'WHERE contains(file_paths, "{path}")' in note
    edited = vault / "Files" / f"{stems[0]}.md"
    edited.write_text("keep this remark")
    assert export_obsidian(export_store, str(vault))["files"] == 0
    assert edited.read_text(encoding="utf-8") == "keep this remark"
    assert export_obsidian(export_store, str(vault), force=True)["files"] == len(paths)
    assert linked_stems((vault / "Sessions/unknown session (symbols).md").read_text(encoding="utf-8")) == stems
    assert frontmatter(edited.read_text(encoding="utf-8"))["file"] == frontmatter(session)["file_paths"][0]


def test_export3_quoted_frontmatter(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    path = "#draft[1]^note.ts"
    record(export_store, "quoted", [path])
    vault = tmp_path / "vault"
    export_obsidian(export_store, str(vault))
    session = (vault / "Sessions/unknown session (quoted).md").read_text(encoding="utf-8")
    (stem,) = linked_stems(session)
    assert frontmatter((vault / "Files" / f"{stem}.md").read_text(encoding="utf-8"))["file"] == path
    assert frontmatter(session)["files"] == [path]
    assert frontmatter(session)["file_paths"] == [path]


def test_export3_path_limit(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    paths = [f"folder{i:02}/index.ts" for i in range(1, 32)]
    record(export_store, "many", paths)
    vault = tmp_path / "vault"
    assert export_obsidian(export_store, str(vault))["files"] == 31
    session = (vault / "Sessions/unknown session (many).md").read_text(encoding="utf-8")
    stems = linked_stems(session)
    assert len(stems) == len(set(stems)) == 30
    notes = [(vault / "Files" / f"{stem}.md").read_text(encoding="utf-8") for stem in stems]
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


def test_mixed_export(tmp_path, isolate_brainlayer_runtime_paths):
    import json

    from brainlayer.pipeline import obsidian_export

    assert (
        Path(obsidian_export.__file__).resolve()
        == Path(__file__).resolve().parents[1] / "src/brainlayer/pipeline/obsidian_export.py"
    )
    bad = json.loads(r'"private\ud800"')
    control = "a\x7fb\x85c"
    paths = ["demo/a\nb.ts", "demo/a-b.ts", "demo/good.ts"]

    class JsonStore(InventedStore):
        def get_session_context(self, sid):
            if sid == "sample1":
                return {"session_id": sid, "branch": bad, "plan_name": bad, "plan_phase": control}
            return {"session_id": sid, "branch": control if sid == "sample0" else ""}

        def get_session_operations(self, sid):
            return [{"summary": bad, "outcome": bad}] if sid == "sample0" else []

        def get_file_timeline(self, path, **kwargs):
            return [{"action": bad, "branch": bad}] if path == paths[0] else []

        def get_plan_linking_stats(self):
            return {"plans": {bad: 1}}

        def get_sessions_by_plan(self, **kwargs):
            return [self.get_session_context("sample1")]

    store = JsonStore(paths)
    with pytest.raises(UnicodeEncodeError):
        store.conn.execute("SELECT ?", (bad,))
    assert store.conn.execute("SELECT ?", (r"\ud800",)).fetchone() == (r"\ud800",)
    vault = tmp_path / "vault"
    result = obsidian_export.export_obsidian(store, str(vault))
    assert [result[key] for key in ("sessions", "files", "plans", "dashboards")] == [3, 3, 1, 3]
    assert result["repaired"] == 4
    ids = result["repaired_ids"]
    assert len(set(ids)) == 4
    assert {"session:sample0", "session:sample1"} <= set(ids)
    assert any(value.startswith("file:") for value in ids)
    assert any(value.startswith("plan:") for value in ids)
    assert "private" not in str(result)
    sessions = {
        frontmatter(note.read_text(encoding="utf-8"))["session_id"]: note for note in (vault / "Sessions").glob("*.md")
    }
    assert set(sessions) == {"sample0", "sample1", "sample2"}
    assert frontmatter(sessions["sample0"].read_text(encoding="utf-8"))["branch"] == control
    assert frontmatter(sessions["sample1"].read_text(encoding="utf-8"))["phase"] == control
    assert "private\ufffd" in sessions["sample0"].read_text(encoding="utf-8")
    plan = next((vault / "Plans").glob("*.md"))
    assert frontmatter(plan.read_text(encoding="utf-8"))["plan"] == "private\ufffd"
    assert f"[[{sessions['sample1'].stem}]]" in plan.read_text(encoding="utf-8")
    assert f"[[{plan.stem}]]" in sessions["sample1"].read_text(encoding="utf-8")
    for i, path in enumerate(paths):
        (stem,) = linked_stems(sessions[f"sample{i}"].read_text(encoding="utf-8"))
        note = (vault / "Files" / f"{stem}.md").read_text(encoding="utf-8")
        assert frontmatter(note)["file"] == path
        if i == 0:
            assert "private\ufffd" in note
        if i == 2:
            assert stem == "good"


def test_line_break_destinations(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    paths = ["demo/a\nb.ts", "demo/a-b.ts", "demo/good.ts"]
    paths.extend(f"demo/start{char}end.ts" for char in ("\x7f", "\x85", " \u2028 ", " \u2029 "))
    record(export_store, "ordinary", paths)
    control = "a\x7fb\x85c"
    export_store.store_session_context("controls", "demo", branch=control, plan_name=control, plan_phase=control)
    vault = tmp_path / "vault"
    result = export_obsidian(export_store, str(vault))
    session = (vault / "Sessions/unknown session (ordinary).md").read_text(encoding="utf-8")
    stems = linked_stems(session)
    assert len(set(stems)) == result["files"] == len(paths)
    assert "good" in stems
    linked = [frontmatter((vault / "Files" / f"{stem}.md").read_text(encoding="utf-8"))["file"] for stem in stems]
    assert linked == frontmatter(session)["file_paths"]
    assert set(linked) == set(paths)
    meta = frontmatter(next((vault / "Sessions").glob("*(controls).md")).read_text(encoding="utf-8"))
    assert meta["branch"] == meta["plan"] == meta["phase"] == control
    assert frontmatter(next((vault / "Plans").glob("*.md")).read_text(encoding="utf-8"))["plan"] == control


@pytest.mark.parametrize("case", ["slash", "long", "session", "links"])
def test_export_destinations(tmp_path, isolate_brainlayer_runtime_paths, case):
    import json

    from brainlayer.pipeline import obsidian_export

    assert (
        Path(obsidian_export.__file__).resolve()
        == Path(__file__).resolve().parents[1] / "src/brainlayer/pipeline/obsidian_export.py"
    )
    plans = {
        "slash": ["a/b"],
        "long": ["a" * 300],
        "session": [],
        "links": ["a/b", "a-b", "a?b", 'quote"\\line\nend#[]|^', "界" * 100 + "1", "界" * 100 + "2", "ordinary"],
    }[case]
    contexts = (
        {f"sameid00{i}": {"session_id": f"sameid00{i}", "plan_name": plan} for i, plan in enumerate(plans)}
        if case == "links"
        else {}
    )
    if case == "session":
        contexts["demo"] = {"session_id": "demo", "branch": "界" * 300}

    class Store(InventedStore):
        def get_session_context(self, sid):
            return contexts[sid]

        def get_plan_linking_stats(self):
            return {"plans": dict.fromkeys(plans)}

        def get_sessions_by_plan(self, plan_name, project):
            return [ctx for ctx in contexts.values() if ctx.get("plan_name") == plan_name]

    store = Store([])
    store.conn.executemany(
        "INSERT INTO session_context VALUES (?, 0, 'demo', NULL, NULL, NULL)", [(sid,) for sid in contexts]
    )
    result = obsidian_export.export_obsidian(store, str(tmp_path))
    assert result["sessions"] == len(contexts)
    assert result["plans"] == len(plans)
    assert result["dashboards"] == 3
    notes = list(tmp_path.rglob("*.md"))
    assert len(notes) == len(contexts) + len(plans) + 3
    assert all(len(n.name.encode()) <= 255 and n.parent.parent == tmp_path for n in notes)
    if case == "links":
        assert (tmp_path / "Plans/ordinary.md").is_file()
        assert (tmp_path / "Sessions/unknown ordinary (sameid00).md").is_file()
        for note in (tmp_path / "Plans").glob("*.md"):
            plan = frontmatter(note.read_text(encoding="utf-8"))["plan"]
            assert plan in plans
            assert f"WHERE plan = {json.dumps(plan, ensure_ascii=False)}\n" in note.read_text(encoding="utf-8")
            session = note.read_text(encoding="utf-8").split("[[", 1)[1].split("]]", 1)[0]
            text = (tmp_path / "Sessions" / f"{session}.md").read_text(encoding="utf-8")
            assert frontmatter(text)["plan"] == plan
            assert f"[[{note.stem}]]" in text
            assert not set("#[]|^") & set(note.stem + session)


@pytest.mark.parametrize("force", [False, True])
def test_bad_destination(tmp_path, isolate_brainlayer_runtime_paths, force):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    # A directory used to raise IsADirectoryError with force or silently skip without it.
    # Both must report the failure while preserving later notes and user edits.
    store = InventedStore(["bad.ts", "later.ts"])
    blocked = tmp_path / "Sessions/unknown session (sample0).md"
    blocked.mkdir(parents=True)
    edited = tmp_path / "Files/bad.md"
    edited.parent.mkdir()
    edited.write_text("edited")
    result = export_obsidian(store, str(tmp_path), force=force)
    assert result["failed"] == 1
    assert result["failed_ids"] == ["session:" + _note_id("sample0")]
    assert "sample0" not in str(result)
    assert result["sessions"] == 1 and result["dashboards"] == 3
    assert result["files"] == 1 + force
    assert (edited.read_text(encoding="utf-8") == "edited") is (not force)
    assert blocked.is_dir()


@pytest.mark.parametrize("force", [False, True])
def test_project_export_keeps_other_plan_notes(tmp_path, export_store, force):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    for project in ("red", "blue"):
        export_store.store_session_context(project, project, plan_name=project + "plan")
    other = tmp_path / "Plans/blueplan.md"
    if force:
        export_obsidian(export_store, str(tmp_path))
        original = other.read_bytes()
        assert b"blue" in original

    result = export_obsidian(export_store, str(tmp_path), project="red", force=force)
    assert result["plans"] == 1
    assert (tmp_path / "Plans/redplan.md").is_file()
    if force:
        assert other.read_bytes() == original
    else:
        assert not other.exists()


def test_shared_session_titles(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    vault = tmp_path / "vault"
    title = "2026-12-29 shared (019b2c3d)"
    late, early = "019b2c3d-late", "019b2c3d-early"

    def add(sid, project, number):
        export_store.store_session_context(
            sid, project, branch="main", plan_name="shared", pr_number=number, started_at=f"2026-12-29T00:00:0{number}"
        )

    add(late, "two", 2)
    export_obsidian(export_store, str(vault))
    original = vault / "Sessions" / f"{title}.md"
    before = original.read_bytes()
    add(early, "one", 1)
    assert export_obsidian(export_store, str(vault))["sessions"] == 2
    assert original.read_bytes() == before
    for project, expected in [(None, [early, late]), ("one", [early]), ("two", [late])]:
        fresh = tmp_path / str(project)
        assert export_obsidian(export_store, str(fresh), project=project)["sessions"] == len(expected)
        plan = (fresh / "Plans/shared.md").read_text(encoding="utf-8")
        for sid in (early, late):
            stem = f"{title}-{_note_id(sid)}"
            assert (f"[[{stem}]]" in plan) == (sid in expected)
            note = fresh / "Sessions" / f"{stem}.md"
            assert note.exists() == (sid in expected)
            if sid in expected:
                assert note.read_bytes() == (vault / "Sessions" / note.name).read_bytes()
                assert frontmatter(note.read_text(encoding="utf-8"))["pr"] == (1 if sid == early else 2)
                assert "[[shared]]" in note.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["partial", "short", "rename", "permission"])
def test_publish_note(tmp_path, isolate_brainlayer_runtime_paths, monkeypatch, failure):
    import errno
    import os

    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    store = InventedStore(["first.ts", "second.ts", "later.ts"])
    folder = tmp_path / "Sessions"
    folder.mkdir()
    targets = tmp_path / "targets"
    targets.mkdir()
    existing = targets / "existing.md"
    existing.write_text("original")
    existing.chmod(0o640)
    new = targets / "new.md"
    links = [folder / f"unknown session (sample{i}).md" for i in range(2)]
    links[0].symlink_to(existing)
    links[1].symlink_to(new)
    real_open, real_replace = Path.open, os.replace
    attempts = []

    def injected_open(path, mode="r", *args, **kwargs):
        if (path.parent != targets and path not in links) or mode not in ("wb", "xb"):
            return real_open(path, mode, *args, **kwargs)
        if mode == "xb" and failure == "permission":
            attempts.append(path)
            raise PermissionError(errno.EACCES, "synthetic")
        stream = real_open(path, mode, *args, **kwargs)
        write = stream.write

        def interrupted(data):
            size = write(data[:10])
            if failure == "partial":
                raise OSError(errno.ENOSPC, "synthetic")
            return size

        if failure in ("partial", "short"):
            stream.write = interrupted
        return stream

    def injected_replace(src, dst):
        if Path(dst).parent == targets:
            raise PermissionError(errno.EACCES, "synthetic rename")
        return real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", injected_open)
        if failure == "rename":
            patch.setattr(os, "replace", injected_replace)
        result = export_obsidian(store, str(tmp_path), force=True)
    if failure == "permission":
        assert len(attempts) == 2
        assert frontmatter(existing.read_text(encoding="utf-8"))["session_id"] == "sample0"
        failed = ["sample1"]
    else:
        assert existing.read_text(encoding="utf-8") == "original"
        failed = ["sample0", "sample1"]
    assert result["failed_ids"] == ["session:" + _note_id(sid) for sid in failed]
    assert result["sessions"] == 3 - len(failed) and result["dashboards"] == 3
    assert list(targets.iterdir()) == [existing]
    assert existing.stat().st_mode & 0o777 == 0o640
    assert all(link.is_symlink() for link in links)
    assert export_obsidian(store, str(tmp_path), force=True)["sessions"] == 3
    assert existing.stat().st_mode & 0o777 == 0o640
    assert frontmatter(new.read_text(encoding="utf-8"))["session_id"] == "sample1"
    assert all(link.is_symlink() for link in links)


@pytest.mark.parametrize(
    "kind,key,relative",
    [
        ("session", "sample0", "Sessions/unknown session (sample0).md"),
        ("file", "bad.ts", "Files/bad.md"),
        ("dashboard", "Recent Sessions", "Dashboards/Recent Sessions.md"),
    ],
)
def test_loop_fails_one_note_and_keeps_exporting(tmp_path, isolate_brainlayer_runtime_paths, kind, key, relative):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    store = InventedStore(["bad.ts", "later.ts"])
    link = tmp_path / relative
    link.parent.mkdir()
    link.symlink_to(link.name)
    result = export_obsidian(store, str(tmp_path))
    assert result["failed"] == 1
    assert result["failed_ids"] == [f"{kind}:{_note_id(key)}"]
    assert link.is_symlink()
    assert (tmp_path / "Dashboards/Plans Overview.md").is_file()


def test_linked_folder(tmp_path, isolate_brainlayer_runtime_paths):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    target = tmp_path / "synced"
    target.mkdir()
    folder = tmp_path / "Sessions"
    folder.symlink_to(target, target_is_directory=True)
    result = export_obsidian(InventedStore(["demo.ts"]), str(tmp_path))
    assert result["sessions"] == 1 and not result.get("failed")
    assert folder.is_symlink()
    assert frontmatter((target / "unknown session (sample0).md").read_text(encoding="utf-8"))["session_id"] == "sample0"


def test_linked_notes(tmp_path, isolate_brainlayer_runtime_paths):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    store = InventedStore(["existing.ts", "new.ts", "missing.ts", "later.ts"])
    folder = tmp_path / "Sessions"
    folder.mkdir()
    existing = tmp_path / "edited.md"
    existing.write_text("user edit")
    new = tmp_path / "new.md"
    missing = tmp_path / "absent" / "private.md"
    links = [folder / f"unknown session (sample{i}).md" for i in range(3)]
    for link, target in zip(links, (existing, new, missing), strict=True):
        link.symlink_to(target)

    result = export_obsidian(store, str(tmp_path))
    assert existing.read_text(encoding="utf-8") == "user edit"
    assert result["failed_ids"] == ["session:" + _note_id("sample2")]
    assert result["failed"] == 1 and result["sessions"] == 2 and result["dashboards"] == 3
    assert frontmatter(new.read_text(encoding="utf-8"))["session_id"] == "sample1"
    assert (folder / "unknown session (sample3).md").is_file()
    assert all(link.is_symlink() for link in links)

    forced = export_obsidian(store, str(tmp_path), force=True)
    assert forced["sessions"] == 3 and forced["failed_ids"] == result["failed_ids"]
    assert frontmatter(existing.read_text(encoding="utf-8"))["session_id"] == "sample0"
    assert not missing.parent.exists()
    assert all(link.is_symlink() for link in links)


@pytest.mark.parametrize("blocked", [False, True])
def test_export_cli(tmp_path, isolate_brainlayer_runtime_paths, monkeypatch, blocked):
    from typer.testing import CliRunner

    from brainlayer import cli, vector_store
    from brainlayer.pipeline.obsidian_export import _note_id

    class Store(InventedStore):
        def __init__(self, db_path):
            assert tmp_path.parent in Path(db_path).parents
            super().__init__(["private.ts", "later.ts"])

        def get_session_operations(self, sid):
            return [{"summary": "broken\ud800"}] if sid == "sample1" else []

        def close(self):
            self.conn.close()

    monkeypatch.setattr(vector_store, "VectorStore", Store)
    if blocked:
        (tmp_path / "Files/private.md").mkdir(parents=True)
    result = CliRunner().invoke(cli.app, ["export-obsidian", "--vault", str(tmp_path)])
    assert result.exit_code == int(blocked), result.output
    assert "Repaired: 1" in result.output and f"Failed: {int(blocked)}" in result.output
    assert "private" not in result.output and "broken" not in result.output
    if blocked:
        assert "file:" + _note_id("private.ts") in result.output
    assert len(list((tmp_path / "Dashboards").glob("*.md"))) == 3


@pytest.mark.parametrize("force", [False, True])
def test_late_literal_plan(tmp_path, export_store, force):
    from brainlayer.pipeline.obsidian_export import _note_name, export_obsidian

    vault = tmp_path / "vault"
    original = "a?b"
    literal = _note_name(original)
    assert literal < original
    export_store.store_session_context("first", "demo", plan_name=original)
    export_obsidian(export_store, str(vault))
    existing = vault / "Plans" / f"{literal}.md"
    before = existing.read_bytes()
    export_store.store_session_context("second", "demo", plan_name=literal)
    result = export_obsidian(export_store, str(vault), force=force)
    assert existing.read_bytes() == before
    assert result["plans"] == 1 + force
    assert len(list((vault / "Plans").glob("*.md"))) == 2
    for note in (vault / "Plans").glob("*.md"):
        text = note.read_text(encoding="utf-8")
        target = text.split("[[", 1)[1].split("]]", 1)[0]
        session = (vault / "Sessions" / f"{target}.md").read_text(encoding="utf-8")
        assert frontmatter(session)["plan"] == frontmatter(text)["plan"]
        assert f"[[{note.stem}]]" in session


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("project", [None, "demo"])
def test_formerly_shared_title(tmp_path, export_store, force, project):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    vault = tmp_path / "vault"
    keep, moved = "same-id1-keep", "same-id1-moved"
    for sid, group in [(keep, "demo"), (moved, "other")]:
        export_store.store_session_context(sid, group, plan_name="shared", pr_number=1, started_at="2026-12-29")
    export_obsidian(export_store, str(vault), project=project)
    title = "2026-12-29 shared (same-id1)"
    hashed = vault / "Sessions" / f"{title}-{_note_id(keep)}.md"
    before = hashed.read_bytes()
    short = vault / "Sessions" / f"{title}.md"
    short.write_text("older note", encoding="utf-8")
    export_store.conn.execute("UPDATE session_context SET plan_name='moved' WHERE session_id=?", (moved,))
    export_store.conn.execute("UPDATE session_context SET pr_number=2 WHERE session_id=?", (keep,))
    (vault / "Plans/shared.md").unlink()
    export_obsidian(export_store, str(vault), project=project, force=force)
    assert short.read_text(encoding="utf-8") == "older note"
    assert (hashed.read_bytes() == before) is not force
    assert frontmatter(hashed.read_text(encoding="utf-8"))["pr"] == (2 if force else 1)
    assert f"[[{hashed.stem}]]" in (vault / "Plans/shared.md").read_text(encoding="utf-8")


def test_redirected_plan_with_edited_header_keeps_its_note(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _hashed_stem, _note_name, export_obsidian

    vault = tmp_path / "vault"
    literal = _note_name("a?b")
    export_store.store_session_context("first", "demo", plan_name="a?b")
    export_obsidian(export_store, str(vault))
    export_store.store_session_context("second", "demo", plan_name=literal)
    export_obsidian(export_store, str(vault))
    note = vault / "Plans" / f"{_hashed_stem(literal, literal)}.md"
    assert frontmatter(note.read_text(encoding="utf-8"))["plan"] == literal
    notes = sorted(vault.rglob("*.md"))
    note.write_text("my notes", encoding="utf-8")
    export_obsidian(export_store, str(vault))
    assert note.read_text(encoding="utf-8") == "my notes"
    assert sorted(vault.rglob("*.md")) == notes
    session = next((vault / "Sessions").glob("*(second).md")).read_text(encoding="utf-8")
    assert f"[[{note.stem}]]" in session
    export_obsidian(export_store, str(vault), force=True)  # "Overwrite existing notes"
    assert frontmatter(note.read_text(encoding="utf-8"))["plan"] == literal
    assert sorted(vault.rglob("*.md")) == notes


@pytest.mark.parametrize("edit", ["'{}'", '"{}" # remark', "'{}' # remark"])
def test_requoted_owner_keeps_its_note(tmp_path, export_store, edit):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    vault = tmp_path / "vault"
    record(export_store, "demo", ["src/a.py"])
    export_store.conn.execute("UPDATE session_context SET plan_name='plain'")
    export_obsidian(export_store, str(vault))
    notes = sorted(vault.rglob("*.md"))
    changed = 0
    for note in notes:
        text = note.read_text(encoding="utf-8")
        for field, value in (("session_id", "demo"), ("plan", "plain"), ("file", "src/a.py")):
            text, count = re.subn(f'(?m)^{field}: "{value}"$', f"{field}: " + edit.format(value), text)
            changed += count
        note.write_text(text, encoding="utf-8")
    assert changed >= 3
    result = export_obsidian(export_store, str(vault), force=True)
    assert result.get("failed_ids", []) == []
    assert sorted(vault.rglob("*.md")) == notes


def test_first_export_bytes(tmp_path, export_store):
    import hashlib

    from brainlayer.pipeline.obsidian_export import export_obsidian

    vault = tmp_path / "vault"
    for sid in ("same-id1-a", "same-id1-b"):
        record(export_store, sid, ["demo/שלום\nשם.ts"])
    export_store.conn.execute("UPDATE session_context SET plan_name=?, started_at='2026-12-29'", ("תכנית\nא",))
    export_obsidian(export_store, str(vault))
    # Paths and contents captured from cea05f1a9 on the same invented store.
    digest = hashlib.sha256()
    for path in sorted(vault.rglob("*.md")):
        digest.update(str(path.relative_to(vault)).encode() + b"\0" + path.read_bytes() + b"\0")
    assert digest.hexdigest() == "a84576dc08116610cef7b6c45e5f0a0542369254edf02fb43d0a948be5b54b32"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("kind", ["plan", "session"])
def test_unreadable_candidate(tmp_path, export_store, monkeypatch, force, kind):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    vault = tmp_path / "vault"
    export_store.store_session_context("demo", "demo", plan_name="plain")
    export_obsidian(export_store, str(vault))
    target = vault / ("Plans/plain.md" if kind == "plan" else "Sessions/unknown plain (demo).md")
    before = target.read_bytes()
    real_open = Path.open

    def deny(path, *args, **kwargs):
        if path == target:
            raise PermissionError("synthetic read failure")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny)
        result = export_obsidian(export_store, str(vault), force=force)
    assert result["failed_ids"] == [kind + ":" + _note_id("plain" if kind == "plan" else "demo")]
    assert result[kind + "s"] == 0
    assert target.read_bytes() == before


def test_preserve_edited_hashed_session(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    vault = tmp_path / "vault"
    for sid in ("same-id1-a", "same-id1-b"):
        export_store.store_session_context(sid, "demo", plan_name="shared")
    export_obsidian(export_store, str(vault))
    hashed = next((vault / "Sessions").glob(f"*-{_note_id('same-id1-a')}.md"))
    hashed.write_text("my notes", encoding="utf-8")
    export_store.conn.execute("DELETE FROM session_context WHERE session_id='same-id1-b'")
    assert export_obsidian(export_store, str(vault))["sessions"] == 0
    assert hashed.read_text(encoding="utf-8") == "my notes"
    assert len(list((vault / "Sessions").glob("*.md"))) == 2


@pytest.mark.parametrize("force", [False, True])
def test_separate_project_exports_keep_file_owners(tmp_path, export_store, force):
    from brainlayer.pipeline.obsidian_export import export_obsidian

    for project in ("api", "web"):
        export_store.store_session_context(project, project)
        export_store.store_file_interactions(
            [
                dict(
                    session_id=project,
                    project=project,
                    file_path=f"{project}/index.ts",
                    action="Edit",
                    timestamp="2026-01-01",
                )
            ]
        )
        export_obsidian(export_store, str(tmp_path), project=project, force=force)
    for project in ("api", "web"):
        session = (tmp_path / f"Sessions/unknown session ({project}).md").read_text()
        (stem,) = linked_stems(session)
        note = (tmp_path / f"Files/{stem}.md").read_text()
        assert frontmatter(note)["file"] == f"{project}/index.ts"


def test_absent_plan_still_owns_note(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _note_name, export_obsidian

    vault = tmp_path / "vault"
    original = "שאלה?\nשם"
    literal = _note_name(original)
    export_store.store_session_context("first", "demo", plan_name=original)
    export_obsidian(export_store, str(vault))
    export_store.conn.execute("UPDATE session_context SET plan_name=?", (literal,))
    export_obsidian(export_store, str(vault), force=True)
    existing = vault / "Plans" / f"{literal}.md"
    assert frontmatter(existing.read_text(encoding="utf-8"))["plan"] == original
    (new,) = [note for note in (vault / "Plans").glob("*.md") if note != existing]
    assert frontmatter(new.read_text(encoding="utf-8"))["plan"] == literal


def test_unreserved_session_plain_title(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _note_id, export_obsidian

    vault = tmp_path / "vault"
    first, second = "dddd0000-a", "dddd0000-b"
    for sid in (first, second):
        export_store.store_session_context(sid, "demo", plan_name="Q", started_at="2026-12-29")
    export_obsidian(export_store, str(vault))
    title = "2026-12-29 Q (dddd0000)"
    (vault / "Sessions" / f"{title}-{_note_id(first)}.md").write_bytes(b"---\nsession_id: \xff\n---\n")
    (vault / "Sessions" / f"{title}.md").write_text("personal", encoding="utf-8")
    plan = vault / "Plans/Q.md"
    plan.unlink()
    assert export_obsidian(export_store, str(vault))["failed_ids"] == [f"session:{_note_id(first)}"]
    text = plan.read_text(encoding="utf-8")
    assert f"| {title} |" in text
    assert f"[[{title}]]" not in text
    assert f"[[{title}-{_note_id(second)}]]" in text


def test_unreserved_plan_plain_title(tmp_path, export_store):
    from brainlayer.pipeline.obsidian_export import _hashed_stem, _note_id, _note_name, export_obsidian

    vault = tmp_path / "vault"
    export_store.store_session_context("first", "demo", plan_name="a:b")
    export_obsidian(export_store, str(vault))
    literal = _note_name("a:b")
    export_store.store_session_context("second", "demo", plan_name=literal)
    (vault / "Plans" / f"{_hashed_stem(literal, literal)}.md").mkdir()
    assert export_obsidian(export_store, str(vault))["failed_ids"] == [f"plan:{_note_id(literal)}"]
    session = next((vault / "Sessions").glob("*(second).md")).read_text(encoding="utf-8")
    assert f"- {literal}\n" in session
    assert f"[[{literal}]]" not in session


@pytest.mark.parametrize("prefix", [b"", b"---\nplan: ", b"---\n" + b"other: 1\n" * 10000])
def test_bounded_note_header(tmp_path, prefix):
    from brainlayer.pipeline.obsidian_export import _note_owner

    path = tmp_path / "large.md"
    path.write_bytes(prefix + b"x" * 1000000 + b"\xff\nplan: other\n---\n")
    assert _note_owner(path, "plan") == (True, None)


def test_omitted_name_maps_keep_links():
    from brainlayer.pipeline.obsidian_export import generate_plan_note, generate_session_note

    ctx = {"session_id": "demo", "plan_name": "Q"}
    assert "[[Q]]" in generate_session_note(ctx, [], [])
    assert "[[unknown Q (demo)]]" in generate_plan_note("Q", [ctx])
