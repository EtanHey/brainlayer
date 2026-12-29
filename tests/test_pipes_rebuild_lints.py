"""Source ratchets for the pipes rebuild's audited invalidation and oracle boundaries."""

import ast
import builtins
import io
import os
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Replacement and lifecycle deletion are intentional; content invalidation is guarded below.
VECTOR_SITES = {
    ("vector_store.py", "_upsert_chunk_vector"): 2,
    ("vector_store.py", "_delete_chunk_vector"): 2,
    ("vector_store.py", "upsert_chunks"): 2,
    ("vector_store.py", "archive_chunk"): 1,
    ("vector_store.py", "supersede_chunk"): 1,
    ("drain.py", "_insert_precomputed_embedding"): 2,
    ("dedupe.py", "_invalidate_merged_vectors"): 1,
    ("dedupe.py", "merge_duplicate_chunk"): 2,
    ("dedupe.py", "merge_existing_chunk_content"): 1,
    ("source_class_migration.py", "_remove_brain_worker_fts_rows"): 1,
    ("source_class_migration.py", "_remove_brain_worker_vector_rows"): 1,
    ("doctor.py", "_cleanup_probe"): 1,
    ("index_completeness.py", "_delete_index_row"): 1,
    ("index_completeness.py", "_undo_one_run"): 1,
    ("vector_repair.py", "replace_pair"): 2,
    ("mask_at_rest.py", "_put_vectors"): 1,
}


def functions(source):
    return {n.name: n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}


@cache
def vector_sites(source):
    tree = ast.parse(source)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        sql = ast.unparse(node.args[0]).upper() if node.args else ""
        if name not in ("_delete_chunk_vector", "_invalidate_merged_vectors") and not (
            name == "execute" and "DELETE FROM" in sql and ("CHUNK_VECTORS" in sql or "{TABLE}" in sql)
        ):
            continue
        parent = node
        while parent in parents and not isinstance(parent, ast.FunctionDef):
            parent = parents[parent]
        sites.append(parent.name if isinstance(parent, ast.FunctionDef) else "<module>")
    return tuple(sites)


SOURCE_REPLACEMENT = """
skipped_duplicates = 0
old_ids = {row[0] for row in cursor.execute("SELECT id FROM chunks WHERE source_file = ?", (replace_source_file,))}
if replace_source_file.startswith("youtube:"):
    prefix = replace_source_file + ":"
    aliases = list(
        cursor.execute(
            "SELECT old_chunk_id, canonical_chunk_id FROM chunk_id_alias WHERE old_chunk_id >= ? AND old_chunk_id < ?",
            (prefix + "0", prefix + ":"),
        )
    )
    incoming = {chunk["id"] for chunk, _ in sub_batch}
    for alias, target in aliases:
        if not alias[len(prefix) :].isdecimal():
            continue
        if target in old_ids:
            cursor.execute("DELETE FROM chunk_id_alias WHERE old_chunk_id = ?", (alias,))
        elif alias in incoming:
            skip_foreign_match(cursor, target)
for old_id in old_ids:
    self._delete_chunk_vector(cursor, old_id)
cursor.execute("DELETE FROM chunks WHERE source_file = ?", (replace_source_file,))
"""


def check_vector_sources(sources):
    inventory = {}
    for path, source in sources.items():
        for function in vector_sites(source):
            key = (path, function)
            inventory[key] = inventory.get(key, 0) + 1
    assert inventory == VECTOR_SITES, "new vector deletion site requires an audited guard"
    for path, function in [("dedupe.py", "merge_duplicate_chunk"), ("dedupe.py", "merge_existing_chunk_content")]:
        fn = functions(sources[path])[function]
        expected = "embedding_changed = content_changed and embedding_input(str(existing_content)) != embedding_input(merged_content)"
        assert any(isinstance(n, ast.Assign) and ast.unparse(n) == expected for n in ast.walk(fn))
        calls = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_invalidate_merged_vectors"
        ]
        guarded = [
            n
            for guard in ast.walk(fn)
            if isinstance(guard, ast.If) and ast.unparse(guard.test) == "embedding_changed"
            for stmt in guard.body
            for n in ast.walk(stmt)
        ]
        assert all(call in guarded for call in calls), "merge invalidation must compare embedding inputs"
    masking = functions(sources["mask_at_rest.py"])
    assert ast.unparse(masking["_embedding_changed"].body[-1]) == (
        "return _changes_chunk_text(at.row) and embedding_input(at.texts['content']) != embedding_input(new['content'])"
    )
    # Masking replaces or drops a vector only for a changed input; undo only puts back what masking took.
    for call, callers in [
        ("_mask_vectors", {"_mask_row": "_embedding_changed(at, new)"}),
        ("_put_vectors", {"_mask_vectors": None, "_undo_rows": "'vectors' in at.row"}),
    ]:
        for name, fn in masking.items():
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == call]
            assert not calls or name in callers, f"unaudited caller of {call}: {name}"
            guarded = [
                n
                for guard in ast.walk(fn)
                if isinstance(guard, ast.If) and ast.unparse(guard.test) == callers.get(name)
                for stmt in guard.body
                for n in ast.walk(stmt)
            ]
            assert callers.get(name) is None or (calls and all(n in guarded for n in calls)), (
                "masking must compare embedding inputs"
            )
    fn = functions(sources["vector_store.py"])["upsert_chunks"]
    assert any(
        isinstance(n, ast.Assign)
        and ast.unparse(n)
        == (
            "same_embedding_input = previous is not None and embedding_input(previous[0]) == embedding_input(prepared['content'])"
        )
        for n in ast.walk(fn)
    )
    guarded = [
        n
        for guard in ast.walk(fn)
        if isinstance(guard, ast.If) and ast.unparse(guard.test) == "same_embedding_input"
        for stmt in guard.orelse
        for n in ast.walk(stmt)
    ]
    calls = [
        n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_delete_chunk_vector"
    ]
    # Replacing a whole source drops the vectors of exactly the notes it deletes in the same transaction.
    replacing = [
        guard
        for guard in ast.walk(fn)
        if isinstance(guard, ast.If)
        and ast.unparse(guard.test) == "replace_source_file is not None"
        and [ast.dump(stmt) for stmt in guard.body] == [ast.dump(stmt) for stmt in ast.parse(SOURCE_REPLACEMENT).body]
    ]
    assert len(replacing) == 1, "source replacement guard"
    replaced = [n for stmt in replacing[0].body for n in ast.walk(stmt)]
    assert sum(call in replaced for call in calls) == 1, "source replacement guard"
    assert calls and all(call in guarded or call in replaced for call in calls)
    # Repair and undo: no write before the note is compared, inside the same write transaction.
    body = functions(sources["vector_repair.py"])["replace_pair"].body
    guards = [ast.unparse(n.test) for n in body[1:3] if isinstance(n, ast.If)]
    assert guards == ["not self.conn.in_transaction", "self.look(chunk_id) != seen"], "repair guard"
    assert isinstance(body[1].body[-1], ast.Raise) and isinstance(body[2].body[-1], ast.Return)


def check_identity(source):
    # Exact-hash dedupe and same-id repost admission retain their existing normalization.
    # Original-record membership and merge assembly must never use that lossy normalization.
    allowed = {"normalize_for_exact_hash", "normalized_exact_hash", "merge_existing_chunk_seen"}
    for name, fn in functions(source).items():
        if name not in allowed:
            assert not any(isinstance(n, ast.Name) and n.id == "normalize_for_exact_hash" for n in ast.walk(fn)), name
    assert ast.unparse(functions(source)["_whitespace_normalized"].body[-1]) == "return ' '.join(content.split())"


def check_oracle(source):
    # A stdlib-only import allowlist also blocks indirect production re-exports.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            assert all(m in {"datetime", "json", "sys", "pathlib", "collections"} for m in modules), modules
        if isinstance(node, ast.Call):
            assert getattr(node.func, "id", "") not in {"__import__", "eval", "exec"}


@pytest.fixture(scope="module")
def sources():
    root = ROOT / "src/brainlayer"
    return {p.relative_to(root).as_posix(): p.read_text() for p in root.rglob("*.py")}


def test_vector_deletions_are_allowlisted_and_content_guarded(sources):
    check_vector_sources(sources)


def test_original_identity_never_uses_lossy_exact_hash():
    check_identity((ROOT / "src/brainlayer/dedupe.py").read_text())


@pytest.mark.parametrize("path", ["tests/verdict_replay_oracle.py", "tests/fixtures/verdict_replay/build_oracle.py"])
def test_verdict_oracle_imports_are_independent(path):
    check_oracle((ROOT / path).read_text())


@pytest.mark.parametrize(
    "rule",
    [
        "vector",
        "guard",
        "replace",
        "replace-id",
        "replace-source",
        "repair",
        "masking",
        "undo",
        "identity",
        "oracle",
        "reexport",
    ],
)
def test_planted_violations_are_rejected(rule, sources):
    if rule == "identity":
        with pytest.raises(AssertionError, match="bad_identity"):
            check_identity(sources["dedupe.py"] + "\ndef bad_identity(text):\n return normalize_for_exact_hash(text)\n")
        return
    if rule in {"oracle", "reexport"}:
        with pytest.raises(AssertionError, match="brainlayer"):
            check_oracle("from brainlayer import " + ("health_verdict" if rule == "oracle" else "health_check"))
        return

    changed = sources.copy()
    if rule == "vector":
        assert "planted.py" not in sources
        changed["planted.py"] = 'def bad(cursor):\n cursor.execute("DELETE FROM chunk_vectors")'
        message = "new vector deletion site"
    else:
        path, guard, message = {
            "guard": ("dedupe.py", "if embedding_changed:", "merge invalidation"),
            "replace": (
                "vector_store.py",
                'cursor.execute("DELETE FROM chunks WHERE source_file = ?", (replace_source_file,))',
                "source replacement guard",
            ),
            "replace-id": ("vector_store.py", "_delete_chunk_vector(cursor, old_id)", "source replacement guard"),
            "replace-source": ("vector_store.py", "old_ids = {", "source replacement guard"),
            "repair": ("vector_repair.py", "if self.look(chunk_id) != seen:", "repair guard"),
            "masking": ("mask_at_rest.py", "if _embedding_changed(at, new):", "masking must compare"),
            "undo": ("mask_at_rest.py", 'if "vectors" in at.row:', "masking must compare"),
        }[rule]
        assert guard in sources[path], "the planted violation changes nothing"
        planted = {
            "replace": "pass",
            "replace-id": "_delete_chunk_vector(cursor, chunk_id)",
            "replace-source": "replace_source_file = 'other'; old_ids = {",
            "repair": "if False:",
        }
        changed[path] = sources[path].replace(guard, planted.get(rule, "if True:"))
    with pytest.raises(AssertionError, match=message):
        check_vector_sources(changed)


# Capture before the isolation fixture rewrites HOME and module-level Paths.
PROTECTED = str(Path.home() / ".local/share/brainlayer")


@pytest.mark.parametrize("opener", ["builtin", "io", "path", "os"])
@pytest.mark.parametrize("relative", ["job-alerts.json", "logs/maintenance.log"])
def test_production_runtime_write_is_refused(opener, relative):
    path = Path(PROTECTED) / relative
    with pytest.raises(RuntimeError, match="production BrainLayer runtime write refused"):
        if opener == "os":
            os.open(path, os.O_WRONLY | os.O_CREAT)
        else:
            {"builtin": builtins.open, "io": io.open, "path": lambda p, mode: p.open(mode)}[opener](path, "w")


def test_job_alert_report_hits_write_guard():
    from brainlayer.job_alerts import report

    with pytest.raises(RuntimeError, match="production BrainLayer runtime write refused"):
        report("planted", "must not write", path=Path(PROTECTED) / "job-alerts.json")


def test_maintenance_main_hits_write_guard(monkeypatch):
    from brainlayer import maintenance

    monkeypatch.setenv("BRAINLAYER_MAINTENANCE_LOG_PATH", str(Path(PROTECTED) / "logs/maintenance.log"))

    def abort(*args, **kwargs):
        raise maintenance.MaintenanceAbort("planted refusal", code=1)

    monkeypatch.setattr(maintenance, "run_maintenance", abort)
    with pytest.raises(RuntimeError, match="production BrainLayer runtime write refused"):
        maintenance.main(["--light"])


def test_health_check_hits_write_guard():
    from brainlayer.health_check import HealthCheckConfig, run_health_check

    with pytest.raises(RuntimeError, match="production BrainLayer runtime write refused"):
        run_health_check(HealthCheckConfig(state_path=Path(PROTECTED) / "logs/health-check-state.json"))


def test_symlinked_protected_root_stays_protected(tmp_path, monkeypatch):
    """CodeRabbit #1603: a root that is itself a symlink must not let resolved writes through."""
    import tests.conftest as guard

    real_root = tmp_path / "real-runtime"
    real_root.mkdir()
    link_root = tmp_path / "home" / ".local" / "share" / "brainlayer"
    link_root.parent.mkdir(parents=True)
    link_root.symlink_to(real_root, target_is_directory=True)
    monkeypatch.setattr(guard, "_PROTECTED_BRAINLAYER_ROOTS", (link_root,))

    assert guard._is_protected_runtime_path(real_root / "job-alerts.json")  # resolved target of the root
    assert guard._is_protected_runtime_path(link_root / "job-alerts.json")  # lexical path through the root
    escaped = tmp_path / "elsewhere.json"
    (real_root / "out").symlink_to(escaped)
    assert guard._is_protected_runtime_path(link_root / "out")  # inside the root, even if it points out
    assert not guard._is_protected_runtime_path(tmp_path / "unrelated.json")
