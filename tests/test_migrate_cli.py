import sqlite3
import sys
from contextlib import closing
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner


@pytest.fixture
def synthetic_account(isolate_brainlayer_runtime_paths, tmp_path, monkeypatch):
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.account_home", lambda: tmp_path / "account")
    monkeypatch.setattr("brainlayer.chunk_origin_wipe.live_canonical_db_path", lambda: tmp_path / "protected.db")
    monkeypatch.setattr("brainlayer.runtime_store._canonical_db_path", lambda: tmp_path / "protected.db")
    monkeypatch.setattr("brainlayer.paths.get_canonical_db_path", lambda: tmp_path / "protected.db")


@pytest.fixture
def migrate(synthetic_account, monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    from brainlayer import migrate

    return migrate


@pytest.fixture
def target(migrate, tmp_path, monkeypatch):
    path = tmp_path / "offline.db"
    monkeypatch.setattr("sys.argv", ["brainlayer.migrate", str(path)])
    monkeypatch.setattr("builtins.input", lambda _: "y")
    monkeypatch.setattr(migrate, "CHROMADB_PATH", tmp_path / "absent")
    monkeypatch.setattr(migrate, "CHROMADB_AVAILABLE", False)
    monkeypatch.setattr(migrate, "chromadb", None, raising=False)
    return path


@pytest.mark.parametrize("entry", ["module", "command"])
@pytest.mark.parametrize("missing", ["package", "source"])
def test_failed_migration_preserves_database_and_sidecars(migrate, target, monkeypatch, capsys, missing, entry):
    if missing == "source":
        monkeypatch.setattr(migrate, "CHROMADB_AVAILABLE", True)
    else:
        migrate.CHROMADB_PATH.mkdir()

    with closing(sqlite3.connect(target)) as db:
        db.execute("CREATE TABLE notes AS SELECT 'keep me' AS content")
        db.commit()
    for suffix in ("-shm", "-wal"):
        target.with_name(target.name + suffix).write_bytes(suffix.encode())
    before = {path: path.read_bytes() for path in target.parent.glob("offline.db*")}

    if entry == "module":
        with pytest.raises(SystemExit) as error:
            migrate.main()
        assert error.value.code == 1
        output = capsys.readouterr().err
    else:
        from brainlayer.cli import app

        result = CliRunner().invoke(app, ["migrate", str(target)], input="y\n")
        assert result.exit_code == 1
        output = result.output
    assert {path: path.read_bytes() for path in target.parent.glob("offline.db*")} == before
    assert "unused" in output


@pytest.mark.parametrize("entry", ["module", "command"])
@pytest.mark.parametrize("suffix", ["-shm", "-wal", "-journal"])
def test_lone_sidecar_blocks_import(migrate, target, monkeypatch, suffix, entry):
    sidecar = target.with_name(target.name + suffix)
    sidecar.write_bytes(b"keep")
    importer = Mock(return_value=True)
    monkeypatch.setattr(migrate, "migrate_from_chromadb", importer)
    if entry == "module":
        with pytest.raises(SystemExit) as error:
            migrate.main()
        assert error.value.code == 1
    else:
        from brainlayer.cli import app

        assert CliRunner().invoke(app, ["migrate", str(target)]).exit_code == 1
    importer.assert_not_called()
    assert sidecar.read_bytes() == b"keep"
    assert not target.exists()


def test_fresh_target_reaches_importer(migrate, target, monkeypatch, capsys):
    importer = Mock(return_value=True)
    monkeypatch.setattr(migrate, "migrate_from_chromadb", importer)
    migrate.main()
    importer.assert_called_once_with(target.resolve())
    assert "completed successfully" in capsys.readouterr().out


def test_registered_command_accepts_fresh_target(migrate, target, monkeypatch):
    from brainlayer.cli import app

    importer = Mock(return_value=True)
    monkeypatch.setattr(migrate, "migrate_from_chromadb", importer)
    result = CliRunner().invoke(app, ["migrate", str(target)])
    assert result.exit_code == 0
    importer.assert_called_once_with(target.resolve())


@pytest.mark.parametrize("suffix", ["", "-wal"])
def test_dangling_link_is_not_unused(migrate, target, suffix):
    link = target.with_name(target.name + suffix)
    link.symlink_to(target.parent / "absent.db")
    with pytest.raises(FileExistsError, match="unused"):
        migrate.unused_migration_target(target)
    assert link.is_symlink()


@pytest.mark.parametrize("entry", ["module", "command"])
def test_protected_target_rejected_before_import(migrate, target, monkeypatch, capsys, entry):
    monkeypatch.setattr("brainlayer.runtime_store._canonical_db_path", lambda: target)
    importer = Mock()
    monkeypatch.setattr(migrate, "migrate_from_chromadb", importer)
    if entry == "module":
        with pytest.raises(SystemExit) as error:
            migrate.main()
        assert error.value.code == 1
        output = capsys.readouterr().err
    else:
        from brainlayer.cli import app

        result = CliRunner().invoke(app, ["migrate", str(target)])
        assert result.exit_code == 1
        output = result.output
    assert "canonical" in output
    assert "Traceback" not in output
    importer.assert_not_called()
    assert not target.exists()


@pytest.mark.parametrize("entry", ["module", "command"])
def test_partial_import_reports_destination(migrate, target, monkeypatch, capsys, entry):
    def fail(path):
        path.write_bytes(b"partial")
        return False

    monkeypatch.setattr(migrate, "migrate_from_chromadb", fail)
    if entry == "module":
        with pytest.raises(SystemExit) as error:
            migrate.main()
        assert error.value.code == 1
        output = capsys.readouterr().out
    else:
        from brainlayer.cli import app

        result = CliRunner().invoke(app, ["migrate", str(target)])
        assert result.exit_code == 1
        output = result.output
    assert target.read_bytes() == b"partial"
    assert "partial database" in output.lower()
    assert str(target.resolve()) in output
    assert "another unused" in output


@pytest.mark.parametrize("entry", ["module", "command"])
def test_mid_import_failure_reported_once(migrate, target, monkeypatch, capsys, caplog, entry):
    migrate.CHROMADB_PATH.mkdir()
    collection = Mock()
    collection.name = "example"
    collection.count.return_value = 1
    collection.get.side_effect = RuntimeError("batch read failed")
    client = Mock()
    client.list_collections.return_value = [collection]
    monkeypatch.setattr(migrate, "CHROMADB_AVAILABLE", True)
    monkeypatch.setattr(migrate, "chromadb", Mock(PersistentClient=Mock(return_value=client)))
    monkeypatch.setattr(migrate, "Settings", Mock(), raising=False)
    monkeypatch.setattr(migrate, "OfflineMigrator", lambda path: path.touch())
    if entry == "module":
        with pytest.raises(SystemExit) as error:
            migrate.main()
        assert error.value.code == 1
        captured = capsys.readouterr()
        output = captured.out + captured.err
    else:
        from brainlayer.cli import app

        result = CliRunner().invoke(app, ["migrate", str(target)])
        assert result.exit_code == 1
        output = result.output
    collection.get.assert_called_once()
    assert target.exists()
    assert "partial database" in output.lower()
    assert (output + caplog.text).count("batch read failed") == 1


def test_command_failure_has_no_duplicate_exit_error(migrate, target, monkeypatch):
    from brainlayer.cli import app

    monkeypatch.setattr(migrate, "migrate_from_chromadb", Mock(return_value=False))
    result = CliRunner().invoke(app, ["migrate", str(target)])
    assert result.exit_code == 1
    assert "Migration failed" in result.output
    assert "Error: 1" not in result.output
    assert "partial database" not in result.output.lower()


def test_migrate_help_requires_unused_path(target):
    from brainlayer.cli import app

    result = CliRunner().invoke(app, ["migrate", "--help"])
    assert result.exit_code == 0
    assert "unused offline database path" in result.output.lower()
