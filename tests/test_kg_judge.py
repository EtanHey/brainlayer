from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest


def _insert_chunk(
    conn: sqlite3.Connection,
    chunk_id: str,
    content: str,
    *,
    project: str = "brainlayer",
    created_at: str = "2026-06-05T10:00:00Z",
    summary: str = "",
) -> None:
    conn.execute(
        """INSERT INTO chunks
           (id, content, summary, tags, resolved_query, key_facts, resolved_queries, created_at, project)
           VALUES (?, ?, ?, '', '', '', '', ?, ?)""",
        (chunk_id, content, summary, created_at, project),
    )
    conn.execute(
        """INSERT INTO chunks_fts
           (content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
           VALUES (?, ?, '', '', '', '', ?)""",
        (content, summary, chunk_id),
    )


def _create_judge_fixture_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE kg_entities (
            id TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            status TEXT DEFAULT 'active'
        );
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            summary TEXT,
            tags TEXT,
            resolved_query TEXT,
            key_facts TEXT,
            resolved_queries TEXT,
            created_at TEXT,
            project TEXT
        );
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id UNINDEXED
        );
        CREATE TABLE kg_entity_chunks (
            entity_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            relevance REAL DEFAULT 1.0,
            context TEXT,
            PRIMARY KEY (entity_id, chunk_id)
        );
        CREATE TABLE kg_relations (
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            fact TEXT,
            properties TEXT DEFAULT '{}',
            confidence REAL DEFAULT 1.0,
            expired_at TEXT,
            source_chunk_id TEXT
        );
        """
    )
    entities = [
        ("person-etan", "person", "Etan Heyman"),
        ("easysend-org", "organization", "EasySend"),
        ("easysend-project", "project", "EasySend"),
        ("cantaloupe-org", "organization", "Cantaloupe"),
        ("cantaloupe-person", "person", "Cantaloupe"),
        ("claude-web-tool", "tool", "Claude Web"),
        ("claude-web-project", "project", "Claude-Web"),
    ]
    conn.executemany("INSERT INTO kg_entities (id, entity_type, name) VALUES (?, ?, ?)", entities)

    _insert_chunk(
        conn,
        "chunk-easysend-1",
        "Etan used EasySend as a vendor company/product in delivery work; repo notes are usage records, not ownership.",
        project="easysend-notes",
        summary="EasySend is a company/product Etan used, not his owned project.",
    )
    _insert_chunk(
        conn,
        "chunk-easysend-2",
        "EasySend implementation notes describe customer onboarding and vendor integration constraints.",
        project="client-work",
    )
    _insert_chunk(
        conn,
        "chunk-cantaloupe-1",
        "Cantaloupe was the now-dead/renamed company where Etan worked before later cleanup tasks.",
        project="career",
        summary="Work history says Cantaloupe was an organization, not a person.",
    )
    _insert_chunk(
        conn,
        "chunk-claude-web-1",
        "Claude Web is the claude.ai app/container Etan uses; it contains projects but is not itself his project.",
        project="golems",
    )
    _insert_chunk(
        conn,
        "chunk-claude-web-2",
        "Claude Web research sessions contain project work inside the app container.",
        project="research",
    )
    conn.executemany(
        "INSERT INTO kg_entity_chunks (entity_id, chunk_id, relevance, context) VALUES (?, ?, ?, ?)",
        [
            ("easysend-org", "chunk-easysend-1", 0.98, "company/product usage"),
            ("easysend-project", "chunk-easysend-2", 0.40, "repo presence only"),
            ("cantaloupe-org", "chunk-cantaloupe-1", 0.99, "employment context"),
            ("cantaloupe-person", "chunk-cantaloupe-1", 0.15, "bad person duplicate"),
            ("claude-web-tool", "chunk-claude-web-1", 0.99, "tool container"),
            ("claude-web-project", "chunk-claude-web-2", 0.40, "contains project work"),
        ],
    )
    conn.executemany(
        """INSERT INTO kg_relations
           (id, source_id, target_id, relation_type, fact, confidence, source_chunk_id)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                "rel-easysend-uses",
                "person-etan",
                "easysend-org",
                "uses",
                "Etan used EasySend; usage does not imply ownership.",
                0.95,
                "chunk-easysend-1",
            ),
            (
                "rel-cantaloupe-worked",
                "person-etan",
                "cantaloupe-org",
                "worked_at",
                "Etan worked at Cantaloupe during the company period.",
                0.96,
                "chunk-cantaloupe-1",
            ),
            (
                "rel-claude-web-uses",
                "person-etan",
                "claude-web-tool",
                "uses",
                "Etan uses Claude Web as the claude.ai product/app.",
                0.93,
                "chunk-claude-web-1",
            ),
        ],
    )
    conn.commit()
    conn.close()


def _create_repo(root: Path, name: str, readme: str, commit_messages: list[str]) -> None:
    repo = root / name
    repo.mkdir(parents=True)
    _test_git(repo, "init", "-b", "main")
    _test_git(repo, "config", "user.name", "Fixture User")
    _test_git(repo, "config", "user.email", "fixture@example.com")
    (repo / "README.md").write_text(readme, encoding="utf-8")
    for index, message in enumerate(commit_messages):
        (repo / f"note-{index}.txt").write_text(message, encoding="utf-8")
        _test_git(repo, "add", "README.md", f"note-{index}.txt")
        _assert_no_github_remote(repo)
        _test_git(repo, "commit", "-m", message)


def _clean_test_git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _test_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_clean_test_git_env(),
        check=check,
        capture_output=True,
        text=True,
    )


def _assert_no_github_remote(repo: Path) -> None:
    result = _test_git(repo, "remote", "-v", check=False)
    remote_text = f"{result.stdout}\n{result.stderr}"
    assert "github.com" not in remote_text, remote_text


def _cluster(stem: str, members: list[dict]) -> dict:
    return {"stem": stem, "category": "diagnosis-flag", "members": members}


@pytest.fixture
def judge_fixture(tmp_path: Path) -> dict[str, Path]:
    db_path = tmp_path / "brainlayer.db"
    gits_root = tmp_path / "Gits"
    _create_judge_fixture_db(db_path)
    _create_repo(
        gits_root,
        "EasySend",
        "# EasySend\n\nVendor integration notes.\nEtan used this product for client delivery.\n",
        ["vendor import", "capture usage notes"],
    )
    _create_repo(
        gits_root,
        "claude-web-research",
        "# Claude Web Research\n\nResearch sessions inside claude.ai, not an owned app repo.\n",
        ["record claude.ai container behavior"],
    )
    return {"db_path": db_path, "gits_root": gits_root}


def test_fixture_repo_helper_ignores_parent_git_env_and_has_no_github_remote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    parent_repo = tmp_path / "parent"
    parent_repo.mkdir()
    _test_git(parent_repo, "init", "-b", "main")
    (parent_repo / "README.md").write_text("# parent\n", encoding="utf-8")
    _test_git(parent_repo, "add", "README.md")
    _test_git(parent_repo, "config", "user.name", "Parent User")
    _test_git(parent_repo, "config", "user.email", "parent@example.com")
    _test_git(parent_repo, "commit", "-m", "parent poison commit")
    _test_git(parent_repo, "remote", "add", "origin", "https://github.com/EtanHey/brainlayer.git")

    monkeypatch.setenv("GIT_DIR", str(parent_repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(parent_repo))

    gits_root = tmp_path / "Gits"
    _create_repo(
        gits_root,
        "EasySend",
        "# EasySend\n\nVendor integration notes.\n",
        ["vendor import"],
    )

    fixture_repo = gits_root / "EasySend"
    fixture_log = _test_git(fixture_repo, "log", "--oneline", "-1")
    parent_log = _test_git(parent_repo, "log", "--oneline", "--all")

    assert "vendor import" in fixture_log.stdout
    assert "vendor import" not in parent_log.stdout
    _assert_no_github_remote(fixture_repo)


def test_fixture_remote_guard_rejects_github_remote(tmp_path: Path):
    gits_root = tmp_path / "Gits"
    _create_repo(gits_root, "EasySend", "# EasySend\n", ["vendor import"])
    fixture_repo = gits_root / "EasySend"
    _test_git(fixture_repo, "remote", "add", "origin", "https://github.com/EtanHey/brainlayer.git")

    with pytest.raises(AssertionError, match="github.com"):
        _assert_no_github_remote(fixture_repo)


def test_local_repo_evidence_ignores_parent_git_hook_env(
    judge_fixture: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from brainlayer.kg_judge import gather_evidence_for_cluster

    parent_repo = tmp_path / "parent"
    parent_repo.mkdir()
    _test_git(parent_repo, "init", "-b", "main")
    (parent_repo / "README.md").write_text("# parent\n", encoding="utf-8")
    _test_git(parent_repo, "add", "README.md")
    _test_git(parent_repo, "config", "user.name", "Parent User")
    _test_git(parent_repo, "config", "user.email", "parent@example.com")
    _test_git(parent_repo, "commit", "-m", "parent poison commit")

    monkeypatch.setenv("GIT_DIR", str(parent_repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(parent_repo))

    packet = gather_evidence_for_cluster(
        _cluster(
            "EasySend",
            [
                {"id": "easysend-org", "name": "EasySend", "type": "organization", "chunks": 1},
                {"id": "easysend-project", "name": "EasySend", "type": "project", "chunks": 1},
            ],
        ),
        db_path=judge_fixture["db_path"],
        gits_root=judge_fixture["gits_root"],
    )

    packet_text = packet.to_prompt_text()
    assert "parent poison commit" not in packet_text
    assert "vendor import" in packet_text


def _drops_inherited_git_env(text: str) -> bool:
    """True only when the file DROPS GIT_*-prefixed vars — the polarity IS the contract.

    `if key.startswith("GIT_")` is a keep-ONLY filter: it names the same prefix and does the
    exact opposite, handing the fixture repos the parent checkout's GIT_DIR. So a substring test
    for the prefix alone is a fail-open, which is what relaxing this guard for the prefix-tuple
    spelling first introduced (#772 round-1 review, medium). Both accepted spellings therefore
    carry `if not`, and the tuple spelling additionally has to lead with "GIT_" — a tuple that
    dropped it would scrub something else entirely under a name that reads right.
    """
    return 'if not key.startswith("GIT_")' in text or (
        "if not key.startswith(_SCRUBBED_ENV_PREFIXES)" in text and '_SCRUBBED_ENV_PREFIXES = ("GIT_"' in text
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('{k: v for k, v in os.environ.items() if not key.startswith("GIT_")}', True),
        # Inverted: names the prefix, KEEPS it. The whole reason a substring check is not enough.
        ('{k: v for k, v in os.environ.items() if key.startswith("GIT_")}', False),
        (
            '_SCRUBBED_ENV_PREFIXES = ("GIT_", "BRAINLAYER_VERSION_CHECK_")\n'
            "x = {k: v for k, v in e if not key.startswith(_SCRUBBED_ENV_PREFIXES)}",
            True,
        ),
        (
            '_SCRUBBED_ENV_PREFIXES = ("GIT_", "BRAINLAYER_VERSION_CHECK_")\n'
            "x = {k: v for k, v in e if key.startswith(_SCRUBBED_ENV_PREFIXES)}",
            False,
        ),
        # A tuple that no longer leads with GIT_ scrubs something else under a right-looking name.
        (
            '_SCRUBBED_ENV_PREFIXES = ("BRAINLAYER_VERSION_CHECK_",)\n'
            "x = {k: v for k, v in e if not key.startswith(_SCRUBBED_ENV_PREFIXES)}",
            False,
        ),
        ('subprocess.run(["git", "log"])  # no scrub at all', False),
    ],
)
def test_git_env_scrub_predicate_requires_the_dropping_polarity(source: str, expected: bool) -> None:
    assert _drops_inherited_git_env(source) is expected


def test_git_shellout_tests_scrub_inherited_git_env():
    test_root = Path(__file__).parent
    git_shellout_files = {
        path.name: path.read_text(encoding="utf-8")
        for path in test_root.glob("test_*.py")
        if '["git",' in path.read_text(encoding="utf-8")
    }

    assert set(git_shellout_files) == {
        "test_brainbar_build_app_guards.py",
        "test_brainbar_update.py",
        "test_build_sha.py",
        "test_ci_ratchet_table.py",
        "test_crash_sweep_gate.py",  # Registered with _clean_git_env; validated below.
        "test_doctor.py",
        "test_drive_archive.py",  # live-reference test: a repo with tracked files; scrubs GIT_*
        "test_full_suite_receipt.py",
        "test_git_env_containment.py",
        "test_git_learning.py",
        "test_golems_approve_release.py",  # Registered with _clean_git_env; validated below.
        "test_health_relay.py",
        "test_kg_judge.py",
        "test_local_suite.py",
        "test_maintenance_code_freshness.py",
        "test_mask_at_rest.py",
        "test_release_tag_contains.py",
        "test_release_worktree.py",
        "test_released_helpers.py",
        "test_retirement_artifact.py",
        "test_retirement_dependency.py",
        "test_root_scratch_hygiene.py",
        "test_run_tests_script.py",
        "test_prepush_mapping_coverage.py",
        "test_scoping.py",
        "test_signing_environment.py",
        "test_t3_ownership.py",
        "test_version_consistency.py",
        "test_write_queue.py",
    }
    for name, text in git_shellout_files.items():
        # The contract is "GIT_* is DROPPED", not "one exact line of code": a file that must also
        # scrub its own knobs names the prefixes in a tuple rather than inlining one literal
        # (test_version_consistency.py scrubs BRAINLAYER_VERSION_CHECK_* the same way, because a
        # release operator really does export the cask-lag reason). Both spellings keep `if not`,
        # so an inverted keep-only filter still fails here -- see the parametrized test above.
        assert _drops_inherited_git_env(text), name
        assert any(f"env={helper}()" in text for helper in ("_clean_git_env", "_clean_test_git_env", "_script_env")), (
            name
        )


def test_working_branch_history_has_no_fixture_git_identity():
    repo_root = Path(__file__).resolve().parents[1]
    authors = _test_git(repo_root, "log", "--format=%an%n%cn").stdout.splitlines()

    assert "Fixture User" not in authors


def test_gathers_decisive_evidence_for_required_fixture_clusters(judge_fixture: dict[str, Path]):
    from brainlayer.kg_judge import gather_evidence_for_cluster

    clusters = {
        "easysend": _cluster(
            "EasySend",
            [
                {"id": "easysend-org", "name": "EasySend", "type": "organization", "chunks": 1},
                {"id": "easysend-project", "name": "EasySend", "type": "project", "chunks": 1},
            ],
        ),
        "cantaloupe": _cluster(
            "Cantaloupe",
            [
                {"id": "cantaloupe-org", "name": "Cantaloupe", "type": "organization", "chunks": 1},
                {"id": "cantaloupe-person", "name": "Cantaloupe", "type": "person", "chunks": 1},
            ],
        ),
        "claude_web": _cluster(
            "Claude Web",
            [
                {"id": "claude-web-tool", "name": "Claude Web", "type": "tool", "chunks": 1},
                {"id": "claude-web-project", "name": "Claude-Web", "type": "project", "chunks": 1},
            ],
        ),
    }

    packets = {
        key: gather_evidence_for_cluster(
            cluster, db_path=judge_fixture["db_path"], gits_root=judge_fixture["gits_root"]
        )
        for key, cluster in clusters.items()
    }

    easysend_text = packets["easysend"].to_prompt_text()
    assert "Etan used EasySend" in easysend_text
    assert "usage does not imply ownership" in easysend_text
    assert "README.md first lines" in easysend_text

    cantaloupe_text = packets["cantaloupe"].to_prompt_text()
    assert "worked_at" in cantaloupe_text
    assert "Etan worked at Cantaloupe" in cantaloupe_text
    assert "bad person duplicate" in cantaloupe_text

    claude_web_text = packets["claude_web"].to_prompt_text()
    assert "claude.ai app/container" in claude_web_text
    assert "contains projects but is not itself his project" in claude_web_text
    assert "rel-claude-web-uses" in claude_web_text


def test_builds_worker_prompt_with_closed_enum_schema_and_self_gathering_instructions(
    judge_fixture: dict[str, Path],
):
    from brainlayer.kg_judge import build_judge_prompt, gather_evidence_for_cluster

    packet = gather_evidence_for_cluster(
        _cluster(
            "Cantaloupe",
            [
                {"id": "cantaloupe-org", "name": "Cantaloupe", "type": "organization", "chunks": 1},
                {"id": "cantaloupe-person", "name": "Cantaloupe", "type": "person", "chunks": 1},
            ],
        ),
        db_path=judge_fixture["db_path"],
        gits_root=judge_fixture["gits_root"],
    )

    prompt = build_judge_prompt(packet, worker_mode=True)

    assert 'Person ("could I message/meet this individual?", never auto-merge)' in prompt
    assert "D1 Concept→tag" in prompt
    assert "D2 Transient→drop" in prompt
    assert '"proposed_type"' in prompt
    assert '"evidence_cited"' in prompt
    assert '"evidence_degraded"' in prompt
    assert "Run brain_search on the stem" in prompt
    assert "retry once" in prompt
    assert "grep ~/Gits" in prompt
    assert "worked_at" in prompt


def test_mocked_llm_judge_retries_schema_violation_and_requires_cited_evidence(
    judge_fixture: dict[str, Path],
):
    from brainlayer.kg_judge import gather_evidence_for_cluster, judge_cluster_with_llm

    packet = gather_evidence_for_cluster(
        _cluster(
            "EasySend",
            [
                {"id": "easysend-org", "name": "EasySend", "type": "organization", "chunks": 1},
                {"id": "easysend-project", "name": "EasySend", "type": "project", "chunks": 1},
            ],
        ),
        db_path=judge_fixture["db_path"],
        gits_root=judge_fixture["gits_root"],
    )
    first_ref = packet.evidence_refs()[0]
    calls: list[str] = []

    def fake_llm(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"stem": "EasySend", "proposed_type": "Project", "evidence_cited": []})
        return json.dumps(
            {
                "stem": "EasySend",
                "proposed_type": "Organization",
                "identity": "EasySend is a company/product Etan used.",
                "merge_disposition": "merge",
                "canonical_suggestion": "EasySend",
                "confidence": "high",
                "evidence_cited": [first_ref],
                "reasoning": "The packet cites vendor usage and no ownership evidence.",
                "evidence_degraded": False,
            }
        )

    verdict = judge_cluster_with_llm(packet, llm=fake_llm, max_attempts=2)

    assert verdict["proposed_type"] == "Organization"
    assert len(calls) == 2
    assert "No verdict without evidence" in calls[0]
    assert "Organization (group acting as one agent" in calls[0]
    assert first_ref in verdict["evidence_cited"]


def test_emit_prompt_files_write_one_self_contained_prompt_per_cluster(
    judge_fixture: dict[str, Path],
    tmp_path: Path,
):
    from brainlayer.kg_judge import emit_prompt_files

    out_dir = tmp_path / "prompts"
    written = emit_prompt_files(
        [
            _cluster(
                "Claude Web",
                [
                    {"id": "claude-web-tool", "name": "Claude Web", "type": "tool", "chunks": 1},
                    {"id": "claude-web-project", "name": "Claude-Web", "type": "project", "chunks": 1},
                ],
            )
        ],
        out_dir,
        db_path=judge_fixture["db_path"],
        gits_root=judge_fixture["gits_root"],
    )

    assert len(written) == 1
    prompt_text = written[0].read_text(encoding="utf-8")
    assert "Claude Web" in prompt_text
    assert "claude.ai product/app" in prompt_text
    assert "Run brain_search on the stem" in prompt_text
    assert "evidence_degraded:true" in prompt_text
    assert "Required verdict JSON schema" in prompt_text


def test_collect_validates_worker_jsons_and_writes_json_plus_markdown(tmp_path: Path):
    from brainlayer.kg_judge import collect_worker_verdicts

    verdict_dir = tmp_path / "worker-verdicts"
    verdict_dir.mkdir()
    (verdict_dir / "001-easysend.json").write_text(
        json.dumps(
            {
                "stem": "EasySend",
                "proposed_type": "Organization",
                "identity": "EasySend is a company/product Etan used.",
                "merge_disposition": "merge",
                "canonical_suggestion": "EasySend",
                "confidence": "high",
                "evidence_cited": ["linked-1"],
                "reasoning": "Usage evidence and no ownership evidence support Organization.",
                "evidence_degraded": False,
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "merged.json"
    out_md = tmp_path / "merged.md"

    verdicts = collect_worker_verdicts(verdict_dir, out_json=out_json, markdown_path=out_md)

    assert verdicts[0]["stem"] == "EasySend"
    assert json.loads(out_json.read_text(encoding="utf-8"))["verdicts"][0]["proposed_type"] == "Organization"
    markdown = out_md.read_text(encoding="utf-8")
    assert "| stem | proposed type | identity | disposition | confidence | top evidence |" in markdown
    assert (
        "| EasySend | Organization | EasySend is a company/product Etan used. | merge | high | linked-1 |" in markdown
    )


def test_collect_rejects_invalid_worker_json(tmp_path: Path):
    from brainlayer.kg_judge import JudgeSchemaError, collect_worker_verdicts

    verdict_dir = tmp_path / "worker-verdicts"
    verdict_dir.mkdir()
    (verdict_dir / "bad.json").write_text(
        json.dumps(
            {
                "stem": "Cantaloupe",
                "proposed_type": "Person",
                "identity": "Invalid because no cited evidence.",
                "merge_disposition": "merge",
                "canonical_suggestion": "Cantaloupe",
                "confidence": "high",
                "evidence_cited": [],
                "reasoning": "Missing evidence.",
                "evidence_degraded": False,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(JudgeSchemaError, match="evidence_cited"):
        collect_worker_verdicts(verdict_dir)


def test_collect_rejects_canonical_suggestion_outside_cluster_members(tmp_path: Path):
    from brainlayer.kg_judge import JudgeSchemaError, collect_worker_verdicts

    verdict_dir = tmp_path / "worker-verdicts"
    verdict_dir.mkdir()
    (verdict_dir / "001-easysend.json").write_text(
        json.dumps(
            {
                "stem": "EasySend",
                "proposed_type": "Organization",
                "identity": "EasySend is a company/product Etan used.",
                "merge_disposition": "merge",
                "canonical_suggestion": "Not In Cluster",
                "confidence": "high",
                "evidence_cited": ["linked-1"],
                "reasoning": "Usage evidence supports Organization.",
                "evidence_degraded": False,
            }
        ),
        encoding="utf-8",
    )
    clusters = [
        _cluster(
            "EasySend",
            [
                {"id": "easysend-org", "name": "EasySend", "type": "organization", "chunks": 1},
                {"id": "easysend-project", "name": "EasySend Notes", "type": "project", "chunks": 1},
            ],
        )
    ]

    with pytest.raises(JudgeSchemaError, match="canonical_suggestion"):
        collect_worker_verdicts(verdict_dir, clusters=clusters)


def test_validate_verdict_requires_evidence_degraded_bool():
    from brainlayer.kg_judge import JudgeSchemaError, validate_verdict

    verdict = {
        "stem": "EasySend",
        "proposed_type": "Organization",
        "identity": "EasySend is a company/product Etan used.",
        "merge_disposition": "merge",
        "canonical_suggestion": "EasySend",
        "confidence": "high",
        "evidence_cited": ["linked-1"],
        "reasoning": "Usage evidence supports Organization.",
    }

    with pytest.raises(JudgeSchemaError, match="evidence_degraded"):
        validate_verdict(verdict, cluster_member_names=["EasySend", "EasySend Notes"])

    verdict["evidence_degraded"] = "false"
    with pytest.raises(JudgeSchemaError, match="evidence_degraded"):
        validate_verdict(verdict, cluster_member_names=["EasySend", "EasySend Notes"])


def test_validate_verdict_restricts_canonical_suggestion_to_member_names():
    from brainlayer.kg_judge import JudgeSchemaError, validate_verdict

    base_verdict = {
        "stem": "EasySend",
        "proposed_type": "Organization",
        "identity": "EasySend is a company/product Etan used.",
        "merge_disposition": "merge",
        "canonical_suggestion": "Not In Cluster",
        "confidence": "high",
        "evidence_cited": ["linked-1"],
        "reasoning": "Usage evidence supports Organization.",
        "evidence_degraded": False,
    }

    with pytest.raises(JudgeSchemaError, match="canonical_suggestion"):
        validate_verdict(base_verdict, cluster_member_names=["EasySend", "EasySend Notes"])

    base_verdict["canonical_suggestion"] = ""
    with pytest.raises(JudgeSchemaError, match="canonical_suggestion"):
        validate_verdict(base_verdict, cluster_member_names=["EasySend", "EasySend Notes"])

    base_verdict["canonical_suggestion"] = None
    with pytest.raises(JudgeSchemaError, match="canonical_suggestion"):
        validate_verdict(base_verdict, cluster_member_names=["EasySend", "EasySend Notes"])


def test_validate_verdict_allows_null_canonical_for_d1_d2_and_split():
    from brainlayer.kg_judge import validate_verdict

    base_verdict = {
        "stem": "fuzzy",
        "proposed_type": "D1 Concept→tag",
        "identity": "A concept tag, not a rigid entity.",
        "merge_disposition": "keep",
        "canonical_suggestion": None,
        "confidence": "medium",
        "evidence_cited": ["linked-1"],
        "reasoning": "The supplied context reads naturally as a concept.",
        "evidence_degraded": False,
    }

    assert validate_verdict(base_verdict, cluster_member_names=["fuzzy"])["canonical_suggestion"] is None

    transient = {**base_verdict, "proposed_type": "D2 Transient→drop"}
    assert validate_verdict(transient, cluster_member_names=["fuzzy"])["canonical_suggestion"] is None

    split = {**base_verdict, "proposed_type": "Organization", "merge_disposition": "split"}
    assert validate_verdict(split, cluster_member_names=["fuzzy"])["canonical_suggestion"] is None


def test_direct_kg_backend_is_removed():
    from brainlayer import kg_judge

    assert not hasattr(kg_judge, "_llm_for_backend")
    assert not hasattr(kg_judge, "judge_clusters_with_backend")


def test_kg_judge_cli_rejects_direct_backend_before_any_work(tmp_path, monkeypatch):
    import sys

    from brainlayer import kg_judge
    from scripts import kg_entity_judge

    calls = []
    monkeypatch.setattr(kg_judge, "gather_evidence_for_cluster", lambda *a, **k: calls.append("evidence"))
    monkeypatch.setenv("BRAINLAYER_JUDGE_BACKEND", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-retirement-key")
    monkeypatch.setattr(sys, "argv", ["kg_entity_judge", "--judge", "groq"])
    with pytest.raises(SystemExit) as error:
        kg_entity_judge.main()
    assert error.value.code == 2
    assert calls == []


def test_kg_judge_cli_emit_and_collect_remain_local(judge_fixture, tmp_path, monkeypatch, capsys):
    import sys

    from scripts import kg_entity_judge

    cluster = _cluster("EasySend", [{"id": "easysend-org", "name": "EasySend", "type": "organization"}])
    flag_batch = tmp_path / "flags.json"
    flag_batch.write_text(json.dumps({"diagnosis-flag": [cluster]}))
    prompts = tmp_path / "prompts"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kg_entity_judge",
            "--flag-batch",
            str(flag_batch),
            "--emit-prompts",
            str(prompts),
            "--db",
            str(judge_fixture["db_path"]),
            "--gits-root",
            str(judge_fixture["gits_root"]),
        ],
    )
    kg_entity_judge.main()
    assert "EMITTED 1 prompts" in capsys.readouterr().out
    assert "EasySend" in next(prompts.glob("*.md")).read_text()

    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    (verdicts / "001.json").write_text(
        json.dumps(
            {
                "stem": "EasySend",
                "proposed_type": "Organization",
                "identity": "Synthetic vendor.",
                "merge_disposition": "keep",
                "canonical_suggestion": "EasySend",
                "confidence": "high",
                "evidence_cited": ["linked-1"],
                "reasoning": "Synthetic usage evidence.",
                "evidence_degraded": False,
            }
        )
    )
    out = tmp_path / "merged.json"
    monkeypatch.setattr(sys, "argv", ["kg_entity_judge", "--collect", str(verdicts), "--out", str(out)])
    kg_entity_judge.main()
    assert "COLLECTED 1 verdicts" in capsys.readouterr().out
    assert json.loads(out.read_text())["mode"] == "collect"
