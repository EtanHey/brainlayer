"""Reusable isolation-proof harness for Happy Camper scoping."""

from contextlib import closing

import apsw
import pytest

from brainlayer.isolation_proof import (
    BASIC_PROOF_EXPECTATIONS,
    EXTENSION_PROOF_EXPECTATIONS,
    ScopeProbe,
    main,
    run_basic_isolation_proof,
    run_full_isolation_proof,
    seed_isolation_proof_db,
)


def test_cli_preserves_existing_database(tmp_path, capsys):
    path = tmp_path / "caller.db"
    with closing(apsw.Connection(str(path))) as db:
        db.execute("CREATE TABLE keepsake(value TEXT)")
        db.execute("INSERT INTO keepsake VALUES ('violet')")
    original = path.read_bytes()

    result = main(["--db", str(path)])

    with closing(apsw.Connection(str(path), flags=apsw.SQLITE_OPEN_READONLY)) as db:
        assert db.execute("SELECT name FROM sqlite_schema WHERE name='keepsake'").fetchall() == [("keepsake",)]
        assert db.execute("SELECT value FROM keepsake").fetchall() == [("violet",)]
    assert path.read_bytes() == original
    assert result != 0
    assert "fresh" in capsys.readouterr().err


def test_cli_requires_a_fresh_path_each_run(tmp_path, capsys):
    path = tmp_path / "proof.db"
    assert main(["--db", str(path)]) == 0
    assert "PASS" in capsys.readouterr().out
    original = path.read_bytes()
    inode = path.stat().st_ino
    assert main(["--db", str(path)]) == 2
    assert "fresh" in capsys.readouterr().err
    assert path.stat().st_ino == inode
    assert path.read_bytes() == original


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
def test_seed_preserves_existing_artifacts(tmp_path, suffix):
    path = tmp_path / "proof.db"
    artifact = tmp_path / f"proof.db{suffix}"
    artifact.write_bytes(b"caller artifact")
    with pytest.raises(FileExistsError):
        seed_isolation_proof_db(path)
    assert artifact.read_bytes() == b"caller artifact"
    if suffix:
        assert not path.exists()


@pytest.mark.parametrize("suffix", ["", "-wal"])
def test_seed_preserves_dangling_links(tmp_path, suffix):
    target = tmp_path / "missing"
    link = tmp_path / f"proof.db{suffix}"
    link.symlink_to(target)
    with pytest.raises(FileExistsError):
        seed_isolation_proof_db(tmp_path / "proof.db")
    assert link.readlink() == target
    assert not target.exists()


def test_seeded_isolation_proof_db_exercises_basic_split(tmp_path):
    db_path = tmp_path / "happy-camper-isolation-proof.db"

    fixture = seed_isolation_proof_db(db_path)
    report = run_basic_isolation_proof(
        fixture.db_path,
        probes=[
            ScopeProbe(name="worker-repo-a", consumer="worker", project="repo-a"),
            ScopeProbe(name="orchestrator", consumer="orchestrator", project=None, include_checkpoints=True),
            ScopeProbe(name="coach", consumer="coach", project=None),
        ],
    )

    assert fixture.seeded_ids == {
        "repo-a-main-proof",
        "repo-a-worktree-proof",
        "repo-a-checkpoint-proof",
        "repo-b-main-proof",
        "repo-b-worktree-proof",
        "repo-b-checkpoint-proof",
        "personal-checkpoint-proof",
        "null-user-local-proof",
    }
    assert report.visible_ids_by_probe == BASIC_PROOF_EXPECTATIONS
    assert report.failures == []


def test_full_isolation_proof_db_exercises_extension_roles(tmp_path):
    db_path = tmp_path / "happy-camper-full-isolation-proof.db"

    fixture = seed_isolation_proof_db(db_path)
    report = run_full_isolation_proof(fixture.db_path)

    assert report.visible_ids_by_probe == {
        **BASIC_PROOF_EXPECTATIONS,
        **EXTENSION_PROOF_EXPECTATIONS,
    }
    assert report.failures == []


def test_extension_isolation_proof_reports_expectation_failures(tmp_path):
    db_path = tmp_path / "happy-camper-extension-failure-proof.db"

    fixture = seed_isolation_proof_db(db_path)
    report = run_basic_isolation_proof(
        fixture.db_path,
        probes=[
            ScopeProbe(
                name="lead-repo-a",
                consumer="lead",
                project="repo-a",
                project_filters=("repo-a",),
            )
        ],
        expectations=EXTENSION_PROOF_EXPECTATIONS,
    )

    assert report.failures == [
        "lead-repo-a: expected ['repo-a-main-proof', 'repo-a-worktree-proof', "
        "'repo-b-main-proof', 'repo-b-worktree-proof'], got ['repo-a-main-proof']"
    ]
