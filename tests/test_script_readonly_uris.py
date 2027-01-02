"""Exercise each script's real SQLite open, stopping before subsequent work."""

import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest


@pytest.mark.parametrize(
    "script,flags",
    [
        ("dedup_entities", ["--dry-run"]),
        ("backfill-created-at", ["--dry-run"]),
        ("calibrate_importance", ["--dry-run"]),
        ("kg_cleanup", []),
        ("kg_cleanup", ["--stats"]),
        ("kg_cleanup", ["--stats", "--apply"]),
        ("promote_tag_entities", ["--dry-run"]),
    ],
)
@pytest.mark.parametrize("state", ["missing", "old", "current"])
def test_maintenance_preview(tmp_path, monkeypatch, capsys, script, flags, state):
    from brainlayer import paths
    from brainlayer.vector_store import VectorStore

    db = tmp_path / "preview.db"
    monkeypatch.setattr(paths, "DEFAULT_DB_PATH", db)
    monkeypatch.setenv("BRAINLAYER_DB", str(db))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [script, *flags])
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{script}.py"
    if state == "current":
        VectorStore(db).close()
    elif state == "old":
        with closing(sqlite3.connect(db)) as conn:
            tables = ("chunks", "chunk_tags", "kg_entities", "kg_relations", "kg_entity_chunks", "kg_entity_aliases")
            for table in tables:
                conn.execute(f"CREATE TABLE {table}(id TEXT)")
    before = db.read_bytes() if db.exists() else None
    try:
        runpy.run_path(str(path), run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code
    assert (db.read_bytes() if db.exists() else None) == before
    if state == "current":
        assert code == 0
    else:
        assert code
        message = capsys.readouterr().err + str(code)
        assert ("not found" if state == "missing" else "no such column") in message.lower()


class ReadVerified(Exception):
    """Stop the script once its connection has proved file identity and access mode."""


@pytest.mark.parametrize("site", ["sample", "parity", "cleanup", "flag", "quarantine"])
@pytest.mark.parametrize(
    "folder",
    ["literal#hash", "literal?query", "literal%23escape", "ordinary", "relative", "missing#file", "missing?dir"],
)
def test_script_readonly_uri(site, folder, tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    import apsw

    import brainlayer

    monkeypatch.setattr(sys, "path", sys.path.copy())
    from scripts import embed_tier_parity, kg_cleanup_dryrun, kg_flag_batch, quarantine_noise

    root = Path(__file__).resolve().parents[1]
    assert Path(brainlayer.__file__).resolve() == root / "src/brainlayer/__init__.py"
    monkeypatch.chdir(tmp_path)
    db = Path(folder) / "sample.db"
    if folder != "relative":
        db = tmp_path / db
    missing = folder.startswith("missing")
    if folder != "missing?dir":
        db.parent.mkdir()
    sentinel = uuid4().hex
    if not missing:
        with closing(sqlite3.connect(db)) as seed:
            seed.execute("CREATE TABLE marker(value TEXT)")
            seed.execute("INSERT INTO marker VALUES (?)", (sentinel,))
            seed.commit()
    before = set(tmp_path.rglob("*"))

    if site in ("sample", "parity"):
        driver, name = apsw, "Connection"
    else:
        driver, name = sqlite3, "connect"
    original = getattr(driver, name)

    def verify(*args, **kwargs):
        with closing(original(*args, **kwargs)) as conn:
            assert conn.execute("SELECT value FROM marker").fetchone()[0] == sentinel
            with pytest.raises((sqlite3.OperationalError, apsw.ReadOnlyError), match="readonly"):
                conn.execute("UPDATE marker SET value = value WHERE 0")
        raise ReadVerified

    if site == "parity":
        from brainlayer import embeddings, vector_store

        monkeypatch.setattr(embed_tier_parity, "sample_queries", lambda *_: [])
        monkeypatch.setattr(embeddings, "EmbeddingModel", lambda device: None)
        monkeypatch.setattr(vector_store, "VectorStore", lambda *a, **kw: None)
    monkeypatch.setattr(driver, name, verify)
    expected = apsw.CantOpenError if driver is apsw else sqlite3.OperationalError
    with pytest.raises(expected if missing else ReadVerified, match="unable to open" if missing else None):
        if site == "sample":
            embed_tier_parity.sample_queries(db, 1)
        elif site == "parity":
            embed_tier_parity.main(["--db", str(db)])
        elif site == "quarantine":
            quarantine_noise._connect(db, apply=False)
        else:
            script = kg_flag_batch if site == "flag" else kg_cleanup_dryrun
            monkeypatch.setattr(script, "DB", db)
            monkeypatch.setattr(kg_flag_batch, "parse_output_path", lambda: tmp_path / "unused.json")
            script.main()
    assert set(tmp_path.rglob("*")) == before
