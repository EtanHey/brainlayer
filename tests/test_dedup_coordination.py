"""Tests for session-scoped dedup coordination between BrainLayer hooks.

Covers:
- Coordination file read/write/atomic semantics
- Chunk registration and dedup
- Handoff prompt detection
- Graceful degradation on missing/corrupt files
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

# Add hooks dir to path so we can import dedup_coordination
HOOKS_DIR = os.path.join(os.path.dirname(__file__), "..", "hooks")
sys.path.insert(0, HOOKS_DIR)

import dedup_coordination
from dedup_coordination import (
    _lock_path,
    coord_path,
    get_injected_ids,
    is_handoff_prompt,
    mark_handoff_session,
    read_coord,
    register_chunks,
    write_coord,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module", autouse=True)
def isolated_coord_dir(tmp_path_factory):
    """Give each pytest process its own hook coordination directory."""
    production_coord_dir = dedup_coordination._COORD_DIR
    dedup_coordination._COORD_DIR = str(tmp_path_factory.mktemp("dedup-coordination"))
    yield
    dedup_coordination._COORD_DIR = production_coord_dir


@pytest.fixture
def session_id():
    return "test-session-abc123"


@pytest.fixture(autouse=True)
def cleanup_coord_file(session_id):
    """Remove coordination and lock files after each test."""
    yield
    for path in [coord_path(session_id), _lock_path(session_id)]:
        try:
            os.unlink(path)
        except OSError:
            pass


def test_concurrent_run_worker(session_id, pytestconfig, monkeypatch):
    """Exercise one side of the cross-pytest-run coordination collision."""
    run_id = os.environ.get("BRAINLAYER_CONCURRENCY_RUN_ID")
    barrier_dir = os.environ.get("BRAINLAYER_CONCURRENCY_BARRIER_DIR")
    if not run_id or not barrier_dir:
        pytest.skip("only used by the concurrent pytest reproduction")

    chunk_id = f"chunk-{run_id}"
    register_chunks(session_id, [chunk_id], source_hook="SessionStart")
    with open(os.path.join(barrier_dir, run_id), "w"):
        pass

    deadline = time.monotonic() + 10
    while len(os.listdir(barrier_dir)) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert len(os.listdir(barrier_dir)) == 2, "both pytest workers must reach the barrier"
    assert get_injected_ids(session_id) == {chunk_id}

    # pytest's numbered-directory retention cleans the shared pytest-of-USER parent.
    # Hold both cleaners after their dead-link check, before unlink, so sharing that
    # parent deterministically raises FileNotFoundError in one process.
    from _pytest.pathlib import cleanup_dead_symlinks

    factory = pytestconfig._tmp_path_factory
    base = factory.getbasetemp()
    retention_root = base if factory._given_basetemp is not None else base.parent
    dead_link = retention_root / "surge-dead-current"
    try:
        dead_link.symlink_to(retention_root / "surge-missing-target")
    except FileExistsError:
        pass
    cleaners = Path(barrier_dir).parent / "cleaners"
    cleaners.mkdir(exist_ok=True)
    unlink = Path.unlink

    def synchronized_unlink(path, *args, **kwargs):
        if path == dead_link:
            (cleaners / run_id).write_text(str(retention_root))
            deadline = time.monotonic() + 10
            while len(list(cleaners.iterdir())) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(list(cleaners.iterdir())) == 2, "both cleaners must reach unlink"
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(dead_link), "unlink", synchronized_unlink)
    cleanup_dead_symlinks(retention_root)
    assert not dead_link.is_symlink()


def test_concurrent_pytest_runs_do_not_share_coordination_state(tmp_path):
    """Two independent pytest processes must not read each other's hook state."""
    barrier_dir = tmp_path / "barrier"
    barrier_dir.mkdir()
    test_path = os.path.abspath(__file__)
    processes = []
    results = []
    try:
        for run_id in ("run-a", "run-b"):
            env = os.environ.copy()
            env["BRAINLAYER_CONCURRENCY_RUN_ID"] = run_id
            env["BRAINLAYER_CONCURRENCY_BARRIER_DIR"] = str(barrier_dir)
            process = subprocess.Popen(
                # Select only the worker so child runs cannot recursively spawn children.
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "--basetemp",
                    str(tmp_path / run_id),
                    "-q",
                    test_path,
                    "-k",
                    "concurrent_run_worker",
                ],
                cwd=os.path.dirname(os.path.dirname(test_path)),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            processes.append(process)
        results = [process.communicate(timeout=30) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()
    failures = [output for process, (output, _) in zip(processes, results) if process.returncode != 0]
    assert not failures, "\n".join(failures)
    roots = [(tmp_path / "cleaners" / run_id).read_text() for run_id in ("run-a", "run-b")]
    assert len(set(roots)) == 2, "nested pytest cleaners must own different retention roots"


# ── Coordination File Read/Write ─────────────────────────────────────────────


class TestCoordFileIO:
    def test_production_coord_path_defaults_to_tmp(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    f"sys.path.insert(0, {HOOKS_DIR!r}); "
                    "from dedup_coordination import coord_path; "
                    "print(coord_path('production-default'))"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert os.path.dirname(result.stdout.strip()) == "/tmp"

    def test_write_and_read(self, session_id):
        data = {
            "session_id": session_id,
            "injected_chunks": [],
            "injected_ids_set": [],
            "total_tokens_injected": 0,
        }
        ok = write_coord(session_id, data)
        assert ok is True

        result = read_coord(session_id)
        assert result is not None
        assert result["session_id"] == session_id
        assert result["schema_version"] == 1

    def test_read_nonexistent_returns_none(self):
        result = read_coord("nonexistent-session-xyz")
        assert result is None

    def test_read_corrupt_returns_none(self, session_id):
        path = coord_path(session_id)
        with open(path, "w") as f:
            f.write("not valid json{{{")
        result = read_coord(session_id)
        assert result is None

    def test_read_wrong_schema_version_returns_none(self, session_id):
        path = coord_path(session_id)
        with open(path, "w") as f:
            json.dump({"schema_version": 999, "session_id": session_id}, f)
        result = read_coord(session_id)
        assert result is None

    def test_read_non_dict_json_returns_none(self, session_id):
        """JSON arrays or strings should not crash — return None."""
        path = coord_path(session_id)
        with open(path, "w") as f:
            json.dump([1, 2, 3], f)
        result = read_coord(session_id)
        assert result is None

    def test_atomic_write(self, session_id, tmp_path, monkeypatch):
        """A successful write leaves no temporary files in the private directory."""
        monkeypatch.setattr(dedup_coordination, "_COORD_DIR", str(tmp_path))
        assert Path(coord_path(session_id)).parent == tmp_path
        data = {"injected_chunks": [], "injected_ids_set": [], "total_tokens_injected": 0}
        assert write_coord(session_id, data)
        assert read_coord(session_id) == data

        # mkstemp uses its default prefix, independent of the final filename.
        assert [entry.name for entry in tmp_path.iterdir() if entry.name.endswith(".tmp")] == []


# ── Chunk Registration ───────────────────────────────────────────────────────


class TestRegisterChunks:
    def test_register_new_chunks(self, session_id):
        data = register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-1", "chunk-2"],
            source_hook="SessionStart",
            briefs=["Decision about auth", "Milestone: shipped v2"],
            token_estimate=150,
        )
        assert "chunk-1" in data["injected_ids_set"]
        assert "chunk-2" in data["injected_ids_set"]
        assert data["total_tokens_injected"] == 150
        assert len(data["injected_chunks"]) == 2

    def test_register_dedup_existing(self, session_id):
        # First registration
        register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-1", "chunk-2"],
            source_hook="SessionStart",
            token_estimate=100,
        )

        # Second registration with overlap
        data = register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-2", "chunk-3"],
            source_hook="UserPromptSubmit",
            token_estimate=50,
        )
        # chunk-2 should NOT be duplicated
        assert data["injected_ids_set"].count("chunk-2") == 1
        assert "chunk-3" in data["injected_ids_set"]
        # Only chunk-3 should be added as new entry
        assert len(data["injected_chunks"]) == 3  # 2 from first + 1 new
        assert data["total_tokens_injected"] == 125  # 100 + 25 (50 * 1/2 new chunks)

    def test_register_preserves_source_hook(self, session_id):
        register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-1"],
            source_hook="SessionStart",
        )
        data = register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-2"],
            source_hook="UserPromptSubmit",
        )
        sources = [c["source_hook"] for c in data["injected_chunks"]]
        assert "SessionStart" in sources
        assert "UserPromptSubmit" in sources


# ── Get Injected IDs ─────────────────────────────────────────────────────────


class TestGetInjectedIds:
    def test_returns_empty_for_new_session(self, session_id):
        ids = get_injected_ids(session_id)
        assert ids == set()

    def test_returns_registered_ids(self, session_id):
        register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-a", "chunk-b"],
            source_hook="SessionStart",
        )
        ids = get_injected_ids(session_id)
        assert ids == {"chunk-a", "chunk-b"}


# ── Handoff Detection ────────────────────────────────────────────────────────


class TestHandoffDetection:
    def test_handoff_keyword(self):
        assert is_handoff_prompt("Please handoff to coachClaude")

    def test_session_handoff(self):
        assert is_handoff_prompt("This is a session-handoff from brainClaude")

    def test_pick_up_where(self):
        assert is_handoff_prompt("Pick up where we left off with the auth refactor")

    def test_resume_session(self):
        assert is_handoff_prompt("Resume session from yesterday")

    def test_normal_prompt_not_handoff(self):
        assert not is_handoff_prompt("Fix the bug in the authentication module")

    def test_short_prompt_not_handoff(self):
        assert not is_handoff_prompt("hello")

    def test_code_prompt_not_handoff(self):
        assert not is_handoff_prompt("Add a new test for the vector store search function")

    def test_case_insensitive(self):
        assert is_handoff_prompt("HANDOFF to the next agent")

    def test_bare_agent_name_not_handoff(self):
        """Bare agent names should NOT trigger handoff — only multi-word patterns."""
        assert not is_handoff_prompt("Ask coachClaude about the schedule")
        assert not is_handoff_prompt("orcClaude said the tests pass")


# ── Mark Handoff Session ─────────────────────────────────────────────────────


class TestMarkHandoffSession:
    def test_mark_creates_file(self, session_id):
        mark_handoff_session(session_id)
        data = read_coord(session_id)
        assert data is not None
        assert data["is_handoff_session"] is True

    def test_mark_preserves_existing_data(self, session_id):
        register_chunks(
            session_id=session_id,
            chunk_ids=["chunk-1"],
            source_hook="SessionStart",
        )
        mark_handoff_session(session_id)
        data = read_coord(session_id)
        assert data["is_handoff_session"] is True
        assert "chunk-1" in data["injected_ids_set"]
