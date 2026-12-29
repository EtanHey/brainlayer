"""Regression checks for SQLite filenames and routed FTS diagnostics."""

import ast
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def synthetic_account(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    from brainlayer import chunk_origin_wipe, paths

    assert Path(paths.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "src/brainlayer"
    account = tmp_path / "account"
    canonical = account / "canonical.db"
    monkeypatch.setattr(chunk_origin_wipe, "account_home", lambda: account)
    monkeypatch.setattr(chunk_origin_wipe, "live_canonical_db_path", lambda: canonical)
    monkeypatch.setattr(paths, "get_canonical_db_path", lambda: canonical)
    monkeypatch.setattr(paths, "resolve_db_path", lambda: canonical)


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("name", ["db#1", "db?1", "db%41", "שם space#?%41"])
def test_readers_open_only_requested_file(tmp_path, monkeypatch, name, relative):
    from brainlayer import doctor, health_check
    from brainlayer.eval.experiment_store import ExperimentStore

    monkeypatch.chdir(tmp_path)
    db = tmp_path / name
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE marker AS SELECT 42 AS n")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    path = alias / name
    if relative:
        path = path.relative_to(tmp_path)
    before = set(tmp_path.iterdir())
    for reader in (doctor._ro_conn, ExperimentStore._open_snapshot_readonly):
        with closing(reader(path)) as conn:
            assert Path(conn.execute("PRAGMA database_list").fetchone()[2]).samefile(db)
            assert conn.execute("SELECT n FROM marker").fetchone() == (42,)
            conn.execute("PRAGMA query_only=OFF")
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute("CREATE TABLE forbidden(n)")
    assert health_check._read_only_count(path, "SELECT n FROM marker", stage="test") == 42
    assert set(tmp_path.iterdir()) == before


def test_cli_ignores_existing_decoded_sibling(tmp_path):
    from brainlayer.cli import _status_count_unembedded

    target = tmp_path / "db%41"
    sibling = tmp_path / "dbA"
    for db, visible in ((target, 1), (sibling, 0)):
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE chunk_vectors_rowids(id)")
            conn.execute(
                "CREATE TABLE chunks AS SELECT 1 id, 'sample' content, NULL archived_at, "
                "NULL superseded_by, NULL aggregated_into WHERE ?",
                (visible,),
            )
    assert _status_count_unembedded(target) == 1
    assert _status_count_unembedded(sibling) == 0


def test_tilde_expansion_belongs_to_caller(tmp_path, monkeypatch):
    from brainlayer import doctor
    from brainlayer.eval.experiment_store import ExperimentStore

    monkeypatch.chdir(tmp_path)
    literal = Path("~/db#1")
    literal.parent.mkdir()
    for db in (literal, literal.expanduser()):
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE marker(n)")
    with closing(doctor._ro_conn(literal)) as conn:
        assert Path(conn.execute("PRAGMA database_list").fetchone()[2]).samefile(literal.expanduser())
    with closing(ExperimentStore._open_snapshot_readonly(literal)) as conn:
        assert Path(conn.execute("PRAGMA database_list").fetchone()[2]).samefile(literal)


def test_missing_file_is_not_created(tmp_path):
    from brainlayer import doctor

    before = set(tmp_path.iterdir())
    with pytest.raises(sqlite3.OperationalError):
        with closing(doctor._ro_conn(tmp_path / "missing#?%41")):
            pass
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    "module",
    [
        "agy_attribution.py",
        "cli/__init__.py",
        "cli_new.py",
        "cloud_backfill.py",
        "doctor.py",
        "eval/benchmark.py",
        "eval/enrichment_quality_benchmark.py",
        "eval/experiment_store.py",
        "health_check.py",
        "health_facts.py",
        "index_completeness.py",
        "kg_judge.py",
        "maintenance.py",
        "p0_longitudinal_count.py",
        "pipeline/extract_whatsapp.py",
        "pipeline/unified_timeline.py",
        "watcher.py",
    ],
)
def test_no_raw_sqlite_readonly_uri(module):
    source = Path(__file__).resolve().parents[1] / "src/brainlayer" / module
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            literals = [part.value for part in node.values if isinstance(part, ast.Constant)]
            assert not ("file:" in literals and "?mode=ro" in literals), (module, node.lineno)


def test_doctor_explains_operational_orphan(tmp_path, monkeypatch):
    from brainlayer import doctor

    config = SimpleNamespace(
        db_path=tmp_path / "example.db",
        version_check_enabled=False,
        spotlight_check_enabled=False,
        mcp_config_check_enabled=False,
        read_only=False,
        index_completeness_enabled=False,
        roundtrip_probe_enabled=False,
    )
    store = MagicMock()
    store.count.return_value = 3
    store.check_fts5_health.return_value = doctor.VectorStore._build_fts5_health_result(
        3, 3, "emergency", operational_chunk_count=0, operational_fts_count=1
    )
    monkeypatch.setattr(doctor, "VectorStore", lambda *args, **kwargs: store)
    for name in (
        "_check_cli_path_shadow",
        "_check_personal_number_mask",
        "get_brainlayer_db_config_error",
        "_check_vector_coverage",
        "_check_vector_model",
        "_check_fast_search_limit",
        "_check_services",
        "_check_queue_drain",
        "_check_reranker",
    ):
        monkeypatch.setattr(doctor, name, lambda *args: None)
    result = doctor.run_doctor(config)
    store.check_fts5_health.assert_called_once_with(cache_ttl_seconds=0, auto_rebuild=False)
    assert not result.ok and result.exit_code == 1
    (issue,) = result.issues
    assert (issue.code, issue.severity) == ("fts5_desync", "fatal")
    assert "knowledge 3/3" in issue.message
    assert "operational 1/0" in issue.message
    assert "100.0%" in issue.message
    assert issue.details == dict(
        chunk_count=3, fts_count=3, operational_chunk_count=0, operational_fts_count=1, desync_pct=100.0
    )


@pytest.mark.parametrize(
    "counts,trigram,pct,success",
    [
        ((0, 1, 0, 0), None, 100, False),
        ((3, 3, 0, 1), None, 100, False),
        ((0, 0, 0, 0), 1, 100, False),
        ((0, 0, 0, 0), 0, 0, True),
        ((3, 2, 2, 2), 3, 33.33, False),
        ((3, 3, 3, 1), 3, 66.67, False),
        ((3, 3, 3, 3), 2, 33.33, False),
        ((100000, 99999, 0, 0), None, 0, False),
    ],
)
def test_rebuild_drift(counts, trigram, pct, success):
    from brainlayer.vector_store import VectorStore

    store = MagicMock(spec=VectorStore)
    store.db_path = "synthetic.db"
    store.conn = MagicMock()
    store._trigram_fts_available = trigram is not None
    store.conn.cursor.return_value.execute.return_value.fetchone.return_value = (trigram,)
    store._get_fts5_health_counts.return_value = counts
    result = VectorStore.rebuild_fts5(store)
    assert result["success"] is success
    assert result["desync_pct"] == pct
