"""In-process KG reports must leave an older database intact."""

import runpy
import sys
from contextlib import closing
from pathlib import Path

import apsw
import pytest

import brainlayer
from brainlayer.paths import get_db_path
from brainlayer.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
MODES = [("kg_rebuild", "--stats"), ("kg_backfill", "--dry-run"), ("kg_dedup", None)]


@pytest.fixture
def database(tmp_path, monkeypatch, isolate_brainlayer_runtime_paths):
    assert Path(brainlayer.__file__).resolve().parent == ROOT / "src/brainlayer"
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.account_home", lambda: tmp_path / "account")
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.live_canonical_db_path", lambda: tmp_path / "canonical.db")
    path = tmp_path / "invented.db"
    monkeypatch.setenv("BRAINLAYER_DB", str(path))
    assert get_db_path() == path
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [])
    return path


def preview(script, flag):
    path = str(ROOT / "scripts" / f"{script}.py")
    sys.argv[:] = [path, flag] if flag else [path]
    runpy.run_path(path, run_name="__main__")


def snapshot(path):
    with closing(VectorStore(path, readonly=True)) as store:
        return (
            list(store.conn.execute("SELECT name, sql FROM sqlite_schema ORDER BY name")),
            list(store.conn.execute("SELECT * FROM kg_entities")),
        )


@pytest.mark.parametrize("script,flag", MODES)
def test_missing(database, script, flag):
    with pytest.raises(apsw.CantOpenError):
        preview(script, flag)
    assert not database.exists()


@pytest.mark.parametrize("script,flag", MODES)
def test_older_graph(database, script, flag, capsys):
    with closing(VectorStore(database)) as store:
        store.conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('a','topic','Example')")
        store.conn.execute("ALTER TABLE kg_entities DROP COLUMN entity_subtype")
    before = snapshot(database)
    try:
        if script == "kg_dedup":
            with pytest.raises(SystemExit) as error:
                preview(script, flag)
            assert error.value.code == 1
            message = capsys.readouterr().err
            assert "incomplete" in message and "entity_subtype" in message
        else:
            preview(script, flag)
            output = capsys.readouterr().out
            assert "1 entities, 0 relations" in output
            assert ("Found 0 unlinked chunks" if flag == "--dry-run" else "'topic': 1") in output
    finally:
        assert snapshot(database) == before


@pytest.mark.parametrize("script,flag", MODES)
def test_incomplete_graph(database, script, flag, capsys):
    with closing(apsw.Connection(str(database))) as conn:
        conn.execute("CREATE TABLE kg_entities(id TEXT, entity_type TEXT, name TEXT)")
        conn.execute("INSERT INTO kg_entities VALUES ('a', 'topic', 'Example')")
    before = snapshot(database)
    with pytest.raises(SystemExit) as error:
        preview(script, flag)
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert "incomplete" in message and "no such" in message
    assert snapshot(database) == before


def test_current_dedup_preview(database, capsys):
    with closing(VectorStore(database)) as store:
        store.conn.execute("INSERT INTO kg_entities(id, entity_type, name) VALUES ('a','topic','Example')")
    before = snapshot(database)
    preview("kg_dedup", None)
    assert "Current KG (unchanged)" in capsys.readouterr().out
    assert snapshot(database) == before
