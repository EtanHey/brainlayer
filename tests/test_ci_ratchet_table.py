"""The ratchet table prints a measured value or a named `n/a` — never a guessed number (w14)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from scripts import ci_ratchet_table as ratchet
from scripts import sprint_gate


@pytest.fixture(autouse=True)
def isolate_native_view_row(monkeypatch):
    # These older unit fixtures isolate other table contracts. They cannot render macOS views.
    # The report handoff's fail-closed cases live in test_brainbar_no_enrichment_ratchet.py;
    # real native render/mutation receipts, not this fixture, prove the new row.
    monkeypatch.setattr(
        ratchet,
        "row_brainbar_no_enrichment",
        lambda *_: ratchet.Row(
            "BrainBar renders no enrichment status",
            ratchet.GREEN,
            "isolated unit fixture",
            "unit fixture",
            "not native proof",
        ),
    )
    # Other table unit fixtures do not run a native watcher/consumer. Its real proof is separate.
    monkeypatch.setattr(
        ratchet,
        "row_watcher_heartbeat",
        lambda *_: ratchet.Row(
            "Watcher heartbeat freshness and recovery",
            ratchet.GREEN,
            "isolated unit fixture",
            "unit fixture",
            "not native proof",
        ),
    )


def _clean_git_env() -> dict[str, str]:
    # An inherited GIT_DIR/GIT_WORK_TREE (a git hook runs the suite) overrides `-C`, so the decoy
    # repo's commits would land in the REAL repo. Same guard as tests/test_build_sha.py and
    # src/brainlayer/deploy_drift.py.
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ratchet.yml"
CORPUS = json.loads((ROOT / "tests" / "fixtures" / "sprint_gate" / "corpus.json").read_text(encoding="utf-8"))
HEAD = "a" * 40
NOW = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)


def retirement_receipt(tmp_path, sha):
    from tests.test_retirement_report import valid

    report = valid()
    report["source_sha"] = report["source"]["sha"] = sha
    report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    for profile in report["profiles"]:
        profile["source_sha"] = sha
    path = tmp_path / "retirement-unit-receipt.json"
    path.write_text(json.dumps(report))
    return path


def make_wheel(tmp_path: Path, stamp: str | None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    wheel = tmp_path / "brainlayer-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("brainlayer/__init__.py", "")
        if stamp is not None:
            archive.writestr(ratchet.STAMP_MEMBER, f'BUILD_SHA = "{stamp}"\n')
    return wheel


def linux_probe(tmp_path: Path, **overrides) -> ratchet.Probe:
    """A GitHub ubuntu runner: no socket, no DB, no keg, a freshly built wheel."""
    base = ratchet.Probe(
        os_name="Linux",
        architecture="x86_64",
        hostname="fv-az123-456",
        socket_path=tmp_path / "absent.sock",
        db_path=tmp_path / "absent.db",
        wheel=make_wheel(tmp_path, HEAD),
        head_sha=HEAD,
        tree_dirty=False,
        # Pinned, never inherited. conftest.py:127 re-points HOME per test so the default already
        # resolves inside tmp -- but that lives in an unrelated autouse fixture and is skipped for
        # `integration`/`live` tests (conftest.py:117), and a row that walks Etan's real ~/Gits
        # would make these assertions depend on his machine's debt. State it here instead.
        fallback_gits_root=tmp_path / "no-such-gits",
    )
    return replace(base, **overrides)


def mac_probe(tmp_path: Path, **overrides) -> ratchet.Probe:
    """An installed Mac with everything the socket rows need present."""
    sock = tmp_path / "brainbar.sock"
    sock.touch()
    db = tmp_path / "brainlayer.db"
    db.touch()
    ready = {
        "os_name": "Darwin",
        "architecture": "arm64",
        "hostname": CORPUS["latency_baseline_ms"]["hostname"],
        "socket_path": sock,
        "db_path": db,
    }
    return replace(linux_probe(tmp_path), **{**ready, **overrides})


def workflow_document() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def workflow_jobs() -> dict[str, dict]:
    return workflow_document()["jobs"]


def workflow_steps(job: str = "table") -> dict[str, dict]:
    """One job's steps parsed as YAML, keyed by name.

    Counting `if: always()` occurrences is not a contract — it says nothing about WHICH step carries
    it, and it rejected the correct fix. These assertions read the real conditions.
    """
    return {step["name"]: step for step in workflow_jobs()[job]["steps"] if "name" in step}


def signature_report(**overrides) -> ratchet.SignatureReport:
    base = {
        "status": ratchet.SIGNATURE_MEASURED,
        "valid": 442,
        "invalid": 0,
        "keg": "brainlayer 1.5.11",
        "runner": "macos-15 · arm64",
        "install_outcome": "success",
    }
    return ratchet.SignatureReport(**{**base, **overrides})


def write_report(tmp_path: Path, payload) -> Path:
    path = tmp_path / "signature.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def workflow_code() -> str:
    """The workflow with whole-line comments stripped.

    These assertions are about what the job DOES. A comment explaining why `set +e` and
    `$(ls dist/*.whl)` were removed must not read as the job still using them.
    """
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def row(rows: list[ratchet.Row], name: str) -> ratchet.Row:
    (found,) = [item for item in rows if item.name == name]
    return found


# --- provenance: the one row a runner can actually measure ----------------------------------


def test_provenance_is_green_when_the_wheel_stamp_matches_head(tmp_path: Path) -> None:
    result = ratchet.row_provenance(linux_probe(tmp_path), CORPUS)
    assert result.status == ratchet.GREEN
    assert HEAD[:12] in result.value


def test_provenance_is_red_when_the_wheel_ships_no_stamp(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, wheel=make_wheel(tmp_path / "bare", stamp=None))
    result = ratchet.row_provenance(probe, CORPUS)
    assert result.status == ratchet.RED
    assert ratchet.STAMP_MEMBER in result.value


def test_provenance_is_red_when_the_wheel_is_unreadable(tmp_path: Path) -> None:
    # A truncated wheel used to crash the collector, costing the whole table (Macroscope, #752).
    corrupt = tmp_path / "corrupt" / "brainlayer-0.0.0-py3-none-any.whl"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"PK\x03\x04 not actually a zip")
    result = ratchet.row_provenance(linux_probe(tmp_path, wheel=corrupt), CORPUS)
    assert result.status == ratchet.RED
    # Unreadable is its own finding, never blurred into "ships no stamp".
    assert "could not be read" in result.value and "ships no" not in result.value


def test_provenance_is_red_when_the_stamp_declares_no_sha(tmp_path: Path) -> None:
    odd = tmp_path / "odd" / "brainlayer-0.0.0-py3-none-any.whl"
    odd.parent.mkdir(parents=True)
    with zipfile.ZipFile(odd, "w") as archive:
        archive.writestr(ratchet.STAMP_MEMBER, "BUILD_SHA = None\n")
    result = ratchet.row_provenance(linux_probe(tmp_path, wheel=odd), CORPUS)
    assert result.status == ratchet.RED
    assert "declares no 40-hex BUILD_SHA" in result.value


def test_collect_still_renders_a_table_when_the_wheel_is_unreadable(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt2" / "brainlayer-0.0.0-py3-none-any.whl"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"")
    probe = linux_probe(tmp_path, wheel=corrupt)
    table = ratchet.render(ratchet.collect(probe, CORPUS), probe, None, NOW)
    assert table.startswith(ratchet.MARKER)
    assert "1 RED row(s) to clear:" in table


def test_provenance_is_red_when_the_stamp_is_a_different_commit(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, wheel=make_wheel(tmp_path / "skew", stamp="b" * 40))
    result = ratchet.row_provenance(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "b" * 12 in result.value and HEAD[:12] in result.value


def test_provenance_is_red_when_stamping_dirtied_the_tree(tmp_path: Path) -> None:
    # _build.py is gitignored; if it ever stops being, the release stamps a dirty tree.
    result = ratchet.row_provenance(linux_probe(tmp_path, tree_dirty=True), CORPUS)
    assert result.status == ratchet.RED
    assert "gitignored" in result.value


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"wheel": None}, "no packaged wheel"),  # nobody asked this job to package anything
        ({"head_sha": None}, "git HEAD"),
        ({"tree_dirty": None}, "git status"),
    ],
)
def test_provenance_says_na_with_a_reason_when_it_cannot_measure(
    tmp_path: Path, overrides: dict, expected: str
) -> None:
    result = ratchet.row_provenance(linux_probe(tmp_path, **overrides), CORPUS)
    assert result.status == ratchet.NA
    assert result.value.startswith("n/a — ")
    assert expected in result.value


def test_git_ignores_an_inherited_GIT_DIR_from_another_repo(tmp_path: Path, monkeypatch) -> None:
    """An inherited GIT_DIR/GIT_WORK_TREE OVERRIDES `-C`, so HEAD would come from the wrong repo — a
    stamp matching it is a false GREEN, one that does not is a false RED. Same guard as
    tests/test_build_sha.py and src/brainlayer/deploy_drift.py.

    The decoy is built with GIT_* stripped for the same reason the code under test strips it. An
    earlier draft of this test inherited the pre-push hook's GIT_DIR and committed into the REAL
    repo — it fell into the exact footgun it exists to catch. The `--git-dir` assertion below is
    what makes that impossible to repeat silently.
    """
    other = tmp_path / "other"
    other.mkdir()
    # Identity via -c, never via GIT_* env: GIT_DIR/GIT_WORK_TREE would redirect these writes.

    def decoy_git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(other), "-c", "user.name=t", "-c", "user.email=t@e", *args],
            check=True,
            capture_output=True,
            text=True,
            env=_clean_git_env(),
        ).stdout.strip()

    decoy_git("init", "-q")
    # Fail loudly if the decoy is not self-contained, rather than writing into whatever repo we are in.
    git_dir = Path(decoy_git("rev-parse", "--absolute-git-dir")).resolve()
    assert git_dir.is_relative_to(tmp_path.resolve()), f"decoy git dir escaped the tmp dir: {git_dir}"

    decoy_git("commit", "-q", "--allow-empty", "-m", "decoy repo")
    decoy = decoy_git("rev-parse", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", decoy), "decoy repo did not produce a commit"

    monkeypatch.setenv("GIT_DIR", str(git_dir))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    head = ratchet.git_head()
    assert head is not None and head != decoy, "provenance read HEAD from the inherited GIT_DIR"


def test_git_tree_dirty_sees_untracked_files_when_show_untracked_is_no(tmp_path: Path, monkeypatch) -> None:
    """`status.showUntrackedFiles=no` would hide an untracked `_build.py` and GREEN a dirty stamp."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def repo_git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e", *args],
            check=True,
            capture_output=True,
            text=True,
            env=_clean_git_env(),
        ).stdout.strip()

    repo_git("init", "-q")
    repo_git("commit", "-q", "--allow-empty", "-m", "init")
    repo_git("config", "status.showUntrackedFiles", "no")
    (repo / "src-brainlayer-_build.py").write_text("BUILD_SHA = x\n", encoding="utf-8")
    monkeypatch.setattr(ratchet, "ROOT", repo)
    assert ratchet.git_tree_dirty() is True


def test_git_invalid_pathname_bytes_are_a_capability_gap_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")

    monkeypatch.setattr(ratchet.subprocess, "run", boom)
    assert ratchet.git_head() is None
    assert ratchet.git_tree_dirty() is None


# --- commit provenance: which commit is this table even about? --------------------------------
#
# #759 is the receipt. Its ratchet comment ended `checked-out HEAD \`13fa724278bf\``, while the PR's
# head was `4632f979f164`: `13fa7242` is GitHub's synthetic merge commit (parents
# `3126ac1b` = base tip and `4632f979` = PR head), a sha that appears on no PR page anywhere. A
# reviewer could not tell that table from one measured three pushes ago.

MERGE_BASE = "1" * 40
MERGE_HEAD = "2" * 40
MERGE_REF = "3" * 40


def commit_probe(tmp_path: Path, **overrides) -> ratchet.Probe:
    """A table job on the merge ref: HEAD is the merge commit, its second parent is the PR head."""
    ready = {
        "head_sha": MERGE_REF,
        "head_lineage": (MERGE_REF, MERGE_BASE, MERGE_HEAD),
        "measured_sha": MERGE_HEAD,
        "pr_head_sha": MERGE_HEAD,
    }
    return replace(linux_probe(tmp_path), **{**ready, **overrides})


def commit_row(tmp_path: Path, **overrides) -> ratchet.Row:
    return ratchet.row_commit_provenance(commit_probe(tmp_path, **overrides), CORPUS)


def test_commit_provenance_names_the_pr_head_the_merge_ref_stands_for(tmp_path: Path) -> None:
    """The value has to carry the sha a reviewer can see on the PR, not the merge commit's."""
    result = commit_row(tmp_path)
    assert result.status == ratchet.GREEN
    assert MERGE_HEAD[:12] in result.value
    assert "== PR head" in result.value
    # ...and the merge ref is still named, labelled as the checkout, so the two are never confused.
    assert MERGE_REF[:12] in result.value


def test_commit_provenance_is_red_when_the_table_describes_a_superseded_commit(tmp_path: Path) -> None:
    """The #753 shape: an all-green table that belongs to a commit the branch has moved past."""
    result = commit_row(tmp_path, pr_head_sha="9" * 40)
    assert result.status == ratchet.RED
    assert "superseded commit" in result.value
    assert MERGE_HEAD[:12] in result.value and ("9" * 12) in result.value


def test_commit_provenance_is_red_when_the_live_head_could_not_be_read(tmp_path: Path) -> None:
    """A run asked to prove it is current and unable to has a finding, not a capability gap.

    `n/a` here would be the worst of both: a table that names its commit and quietly declines to say
    whether that commit is still the one under review.
    """
    result = commit_row(tmp_path, pr_head_sha=None, commit_unresolved="the REST call timed out")
    assert result.status == ratchet.RED
    assert "the REST call timed out" in result.value
    assert MERGE_HEAD[:12] in result.value


def test_commit_provenance_is_red_when_the_checkout_is_not_the_triggering_commit(tmp_path: Path) -> None:
    result = commit_row(tmp_path, head_lineage=(MERGE_REF, MERGE_BASE, "8" * 40))
    assert result.status == ratchet.RED
    assert "does not have checked out" in result.value


def test_the_base_tip_is_not_accepted_as_the_commit_this_table_describes(tmp_path: Path) -> None:
    """`measured in lineage` also accepted `lineage[1]` — the BASE tip — which proves nothing about
    the PR head (reviewer 79c16541, F4). GitHub always builds `Merge <head> into <base>`, so the PR
    head is the SECOND parent; position is the proof, not membership."""
    result = commit_row(tmp_path, measured_sha=MERGE_BASE, pr_head_sha=MERGE_BASE)
    assert result.status == ratchet.RED
    assert not ratchet.checkout_stands_for((MERGE_REF, MERGE_BASE, MERGE_HEAD), MERGE_BASE)
    assert ratchet.checkout_stands_for((MERGE_REF, MERGE_BASE, MERGE_HEAD), MERGE_HEAD)
    assert ratchet.checkout_stands_for((MERGE_HEAD, MERGE_BASE), MERGE_HEAD)
    # A one-parent checkout whose PARENT is the measured commit is a descendant, not a merge ref.
    assert not ratchet.checkout_stands_for((MERGE_REF, MERGE_HEAD), MERGE_HEAD)


def test_commit_provenance_is_red_when_git_cannot_say_what_is_checked_out(tmp_path: Path) -> None:
    result = commit_row(tmp_path, head_lineage=None)
    assert result.status == ratchet.RED
    assert "git could not say" in result.value


def test_commit_provenance_accepts_a_direct_head_checkout_too(tmp_path: Path) -> None:
    """`ref: <head sha>` instead of the merge ref: HEAD *is* the PR head. Still provable."""
    result = commit_row(tmp_path, head_sha=MERGE_HEAD, head_lineage=(MERGE_HEAD, MERGE_BASE))
    assert result.status == ratchet.GREEN


def test_a_run_that_is_not_a_pull_request_is_a_capability_gap(tmp_path: Path) -> None:
    result = ratchet.row_commit_provenance(linux_probe(tmp_path), CORPUS)
    assert result.status == ratchet.NA
    assert result.value.startswith("n/a — not a pull-request run")


@pytest.mark.parametrize(
    ("measured", "pr_head", "unresolved", "expected"),
    [
        (None, "a" * 40, "reason", "mutually exclusive"),
        (None, None, "reason", "no `--measured-sha`"),
        ("not-a-sha", "a" * 40, None, "not a 40-hex commit sha"),
        ("a" * 40, "not-a-sha", None, "not a 40-hex commit sha"),
        ("a" * 40, None, None, "no PR head to check it against"),
    ],
)
def test_a_broken_commit_hand_off_is_a_finding_not_a_capability_gap(
    tmp_path: Path, measured: str | None, pr_head: str | None, unresolved: str | None, expected: str
) -> None:
    claim = ratchet.select_commit(measured, pr_head, unresolved)
    assert claim.problem is not None and expected in claim.problem
    result = ratchet.row_commit_provenance(commit_probe(tmp_path, commit_problem=claim.problem), CORPUS)
    assert result.status == ratchet.RED


def test_a_measured_sha_alone_cannot_pass_as_proof_of_currency(tmp_path: Path) -> None:
    """Printing a sha is not the feature. Showing it is STILL the PR's head is."""
    probe = ratchet.Probe.detect(
        json.loads((ROOT / "tests" / "fixtures" / "sprint_gate" / "corpus.json").read_text(encoding="utf-8")),
        None,
        None,
        measured_sha="a" * 40,
    )
    assert ratchet.row_commit_provenance(probe, CORPUS).status == ratchet.RED


def test_git_head_lineage_reports_the_merge_parents_in_order(tmp_path: Path, monkeypatch) -> None:
    """`git rev-list --parents -n 1 HEAD` on a real merge, because the row's whole proof rests on it.

    Mocking the parent list would test the row and leave the git invocation — the part that has to
    survive a shallow clone and an inherited GIT_DIR — unmeasured.
    """
    repo = tmp_path / "merge-repo"
    repo.mkdir()

    def repo_git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e", *args],
            check=True,
            capture_output=True,
            text=True,
            env=_clean_git_env(),
        ).stdout.strip()

    repo_git("init", "-q", "-b", "base")
    repo_git("commit", "-q", "--allow-empty", "-m", "base tip")
    base = repo_git("rev-parse", "HEAD")
    repo_git("checkout", "-q", "-b", "pr")
    repo_git("commit", "-q", "--allow-empty", "-m", "pr head")
    pr_head = repo_git("rev-parse", "HEAD")
    repo_git("checkout", "-q", "base")
    # `--no-ff`, so this is the two-parent commit GitHub's merge ref actually is.
    repo_git("merge", "-q", "--no-ff", "-m", "Merge pr into base", "pr")
    merge = repo_git("rev-parse", "HEAD")

    monkeypatch.setattr(ratchet, "ROOT", repo)
    assert ratchet.git_head_lineage() == (merge, base, pr_head)
    # ...and that is exactly what the row needs to accept the PR head as measured.
    probe = commit_probe(
        tmp_path, head_sha=merge, head_lineage=(merge, base, pr_head), measured_sha=pr_head, pr_head_sha=pr_head
    )
    assert ratchet.row_commit_provenance(probe, CORPUS).status == ratchet.GREEN


def test_git_head_lineage_is_a_capability_gap_when_git_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(ratchet.shutil, "which", lambda _name: None)
    assert ratchet.git_head_lineage() is None


def test_the_two_shas_in_the_table_say_which_is_which(tmp_path: Path) -> None:
    """Two rows now print a sha, and they are deliberately different shas. A reader who cannot tell
    the merge ref from the PR head is back in #759, just with more numbers."""
    rows = ratchet.collect(commit_probe(tmp_path), CORPUS)
    assert "commit provenance" in row(rows, "provenance").notes
    assert "explicit PR head in ratchet.yml" in row(rows, "provenance").notes


def test_the_commit_row_leads_the_table(tmp_path: Path) -> None:
    """Every other row's value belongs to the commit this one names, so it is read first."""
    assert ratchet.collect(commit_probe(tmp_path), CORPUS)[0].name == "commit provenance"


def footer_for(tmp_path: Path, **overrides) -> str:
    probe = commit_probe(tmp_path, **overrides)
    table = ratchet.render(ratchet.collect(probe, CORPUS), probe, None, NOW)
    (footer,) = [line for line in table.splitlines() if line.startswith("_Measured on ")]
    return footer


def test_the_footer_labels_the_pr_head_and_the_merge_ref_separately(tmp_path: Path) -> None:
    """#759 printed one unlabelled sha, and it was the one nobody could look up."""
    footer = footer_for(tmp_path)
    assert f"measured `{MERGE_HEAD[:12]}`" in footer
    assert f"PR head `{MERGE_HEAD[:12]}`" in footer
    assert f"checkout `{MERGE_REF[:12]}`" in footer
    assert "checked-out HEAD" not in footer


def test_the_footer_never_labels_a_superseded_sha_as_the_pr_head(tmp_path: Path) -> None:
    """The one case the row exists for, and the footer used to contradict the row four lines down.

    `measured_sha` is the commit the run was TRIGGERED for. Calling it `PR head` while the row says
    the PR head is something else is #759's defect re-committed one line lower (reviewer 79c16541).
    """
    footer = footer_for(tmp_path, pr_head_sha="9" * 40)
    assert f"measured `{MERGE_HEAD[:12]}`" in footer
    assert f"PR head `{'9' * 12}`" in footer
    assert f"PR head `{MERGE_HEAD[:12]}`" not in footer


def test_the_footer_says_unread_when_the_live_head_was_never_read(tmp_path: Path) -> None:
    """Worse than the mismatch: the run states it could not read the PR head, and the footer
    printed one anyway."""
    footer = footer_for(tmp_path, pr_head_sha=None, commit_unresolved="the REST call timed out")
    assert "PR head unread" in footer
    assert f"measured `{MERGE_HEAD[:12]}`" in footer
    assert not re.search(r"PR head `[0-9a-f]{12}`", footer)


def test_the_footer_claims_no_commit_on_a_non_pr_run(tmp_path: Path) -> None:
    footer_line = footer_for(tmp_path, measured_sha=None, pr_head_sha=None)
    assert "measured `" not in footer_line and "PR head" not in footer_line
    assert f"checkout `{MERGE_REF[:12]}`" in footer_line


def test_main_reds_the_whole_table_when_it_was_measured_on_a_superseded_commit(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """End to end: the flags the workflow passes, the exit code the job reads, the words a reviewer
    sees. This is the test that fails on `d04cb310`, where no flag, row or sha existed."""
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    head = ratchet.git_head()
    assert head is not None
    wheel = make_wheel(tmp_path, head)
    rc = ratchet.main(["--wheel", str(wheel), "--measured-sha", head, "--pr-head-sha", "d" * 40])
    captured = capsys.readouterr()
    assert rc == 1
    assert "| commit provenance | " in captured.out
    assert "superseded commit" in captured.out and head[:12] in captured.out
    assert "::error title=Ratchet RED: commit provenance::" in captured.err


def test_main_is_green_on_the_commit_it_was_triggered_for(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    head = ratchet.git_head()
    assert head is not None
    wheel = make_wheel(tmp_path, head)
    assert (
        ratchet.main(
            [
                "--wheel",
                str(wheel),
                "--measured-sha",
                head,
                "--pr-head-sha",
                head,
                "--retirement-report",
                str(retirement_receipt(tmp_path, head)),
            ]
        )
        == 0
    )
    assert f"measured `{head[:12]}` == PR head" in capsys.readouterr().out


# --- fail-closed wheel selection: a promised wheel that never arrived is RED, not n/a ---


def test_no_wheel_argument_at_all_is_a_capability_gap(tmp_path: Path) -> None:
    assert ratchet.select_wheel(None, None) == ratchet.WheelSelection()


def test_a_glob_matching_nothing_is_a_finding_not_a_capability_gap(tmp_path: Path) -> None:
    selection = ratchet.select_wheel(None, str(tmp_path / "empty" / "*.whl"))
    assert selection.path is None
    assert selection.problem is not None and "should have produced exactly one" in selection.problem


def test_an_ambiguous_glob_is_a_finding(tmp_path: Path) -> None:
    for name in ("brainlayer-1.0-py3-none-any.whl", "brainlayer-2.0-py3-none-any.whl"):
        (tmp_path / name).write_bytes(b"")
    selection = ratchet.select_wheel(None, str(tmp_path / "*.whl"))
    assert selection.path is None
    assert selection.problem is not None and "needs exactly one" in selection.problem


def test_an_explicit_wheel_that_is_not_there_is_a_finding(tmp_path: Path) -> None:
    selection = ratchet.select_wheel(tmp_path / "gone.whl", None)
    assert selection.problem is not None and "produced none" in selection.problem


def test_wheel_and_wheel_glob_together_is_a_finding(tmp_path: Path) -> None:
    # An explicit wheel must not hide a glob that matched zero or many. The CI job only
    # passes --wheel-glob; both together is an ambiguous promise and stays RED.
    wheel = make_wheel(tmp_path / "stale", HEAD)
    selection = ratchet.select_wheel(wheel, str(tmp_path / "empty" / "*.whl"))
    assert selection.path is None
    assert selection.problem is not None and "mutually exclusive" in selection.problem


def test_main_exits_one_when_both_wheel_flags_are_passed(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, HEAD)
    assert ratchet.main(["--wheel", str(wheel), "--wheel-glob", str(tmp_path / "*.whl")]) == 1
    err = capsys.readouterr().err
    assert "::error title=Ratchet RED: provenance::" in err
    assert "mutually exclusive" in err


def test_a_glob_matching_one_wheel_resolves_it(tmp_path: Path) -> None:
    wheel = make_wheel(tmp_path / "one", HEAD)
    assert ratchet.select_wheel(None, str(tmp_path / "one" / "*.whl")) == ratchet.WheelSelection(path=wheel)


def test_a_missing_wheel_makes_provenance_RED_so_the_job_cannot_go_green(tmp_path: Path) -> None:
    # The regression this pins: an empty --wheel used to render `n/a — no packaged wheel`, exit 0,
    # and a GREEN job. The only measurable row would vanish while CI reported success.
    probe = linux_probe(
        tmp_path,
        wheel=None,
        wheel_problem="no wheel matched `dist/*.whl` — the build step should have produced exactly one",
    )
    result = ratchet.row_provenance(probe, CORPUS)
    assert result.status == ratchet.RED
    assert not result.value.startswith("n/a")


def test_main_exits_one_when_the_wheel_glob_matches_nothing(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    assert ratchet.main(["--wheel-glob", str(tmp_path / "nothing" / "*.whl")]) == 1
    captured = capsys.readouterr()
    assert "::error title=Ratchet RED: provenance::" in captured.err
    assert "1 RED row(s) to clear:" in captured.out


def test_a_glob_matching_a_non_file_is_a_finding(tmp_path: Path) -> None:
    named_like_a_wheel = tmp_path / "brainlayer-0.0.0-py3-none-any.whl"
    named_like_a_wheel.mkdir()
    selection = ratchet.select_wheel(None, str(tmp_path / "*.whl"))
    assert selection.path is None
    assert selection.problem is not None and "not a file" in selection.problem


def test_a_selected_wheel_that_is_gone_is_red_not_na(tmp_path: Path) -> None:
    gone = tmp_path / "vanished.whl"
    probe = linux_probe(tmp_path, wheel=gone, wheel_problem=None)
    result = ratchet.row_provenance(probe, CORPUS)
    assert result.status == ratchet.RED
    assert not result.value.startswith("n/a")
    assert "not a file" in result.value


# --- the four rows a runner cannot measure ---------------------------------------------------


def test_hosted_render_labels_local_only_coverage(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path)
    rows = ratchet.collect(probe, CORPUS)
    rendered = ratchet.render(rows, probe, None, NOW)

    for name in ("mapped bytes", "search p50/p95", "idle CPU", "hotlane backlog CPU", "fallback replay debt"):
        rendered_row = next(line for line in rendered.splitlines() if line.startswith(f"| {name} |"))
        assert "local-only; not enforced by hosted CI" in rendered_row
        assert row(rows, name).value in rendered_row
        assert row(rows, name).notes in rendered_row
    assert (
        "Hosted success gives no verdict on mapped bytes, search p50/p95, idle CPU, hotlane backlog CPU, or fallback replay debt."
    ) in rendered
    assert "2026-09-03" in rendered
    assert CORPUS["latency_baseline_ms"]["captured_at"] in rendered


@pytest.mark.parametrize("name", ["mapped bytes", "search p50/p95", "idle CPU"])
def test_socket_rows_blame_the_served_stack_not_the_operating_system(tmp_path: Path, name: str) -> None:
    """These three are FIXTURE-bound, not runner-bound.

    The old reason led with "runner is Linux/x86_64", which read as though a macOS runner would turn
    them green. It would not: they need the BrainBar daemon, its hybrid helper and the indexed
    corpus, and no GitHub-hosted runner of any OS has those. The reason has to say the true blocker
    first, or the table teaches the reader something false.
    """
    result = row(ratchet.collect(linux_probe(tmp_path), CORPUS), name)
    assert result.status == ratchet.NA
    assert result.value.startswith("n/a — no BrainBar daemon at ")
    assert "hybrid helper" in result.value and "indexed corpus" in result.value
    assert "no GitHub-hosted runner" in result.value
    # ...and it points at what WOULD give them one, rather than stopping at the complaint.
    assert "self-hosted" in result.value and "installed Mac" in result.value


@pytest.mark.parametrize("name", ["mapped bytes", "search p50/p95", "idle CPU"])
def test_socket_rows_do_not_lead_with_the_runner_os(tmp_path: Path, name: str) -> None:
    # Pins the ordering, not just the wording: putting the OS check back first would restore the
    # exact misreading ("move to macOS and these go green") that w13 exists to correct.
    result = row(ratchet.collect(linux_probe(tmp_path), CORPUS), name)
    assert not result.value.startswith("n/a — runner is Linux")


def test_the_machine_target_reason_survives_for_an_off_target_mac(tmp_path: Path) -> None:
    # The OS/arch predicate is demoted, not deleted: a served stack on Darwin/x86_64 is still off
    # the gate's target, and the row must say so rather than printing a number from the wrong machine.
    probe = mac_probe(tmp_path, architecture="x86_64")
    result = ratchet.row_idle_cpu(probe, CORPUS)
    assert result.status == ratchet.NA
    assert "the gate's machine target is Darwin/arm64" in result.value


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mapped bytes", "no runner-side collector for mapped bytes"),
        ("search p50/p95", "no search latency collector result for this run"),
        ("idle CPU", "no runner-side collector for idle CPU"),
    ],
)
def test_socket_rows_fall_through_to_the_missing_collector_on_a_ready_mac(
    tmp_path: Path, name: str, expected: str
) -> None:
    # Everything the row needs is present, so the reason must be the honest one: nobody wrote the
    # collector result. A row that blamed the machine here would be hiding w13's whole point.
    result = row(ratchet.collect(mac_probe(tmp_path), CORPUS), name)
    assert result.status == ratchet.NA
    assert expected in result.value
    # It must not promise w13 as the fix any more — w13 shipped, and it deliberately did NOT build
    # these three, because a synthetic corpus measures a different thing under a different method.
    assert "w13" not in result.value
    assert "different method label" in result.value


# --- signature_valid: measured by the macOS parity job, handed here as a report ----------------


def test_signature_row_is_green_when_the_parity_job_found_nothing_invalid(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, signature=signature_report())
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.GREEN
    assert "442 valid / 0 invalid" in result.value
    assert "brainlayer 1.5.11" in result.value and "macos-15" in result.value
    assert result.method == ratchet.SIGNATURE_METHOD_MEASURED


def test_signature_row_is_red_when_the_parity_job_found_an_invalid_file(tmp_path: Path) -> None:
    probe = linux_probe(
        tmp_path,
        signature=signature_report(
            valid=430,
            invalid=2,
            invalid_files=("cramjam.cpython-313-darwin.so: invalid signature", "PIL/.dylibs/libjpeg.dylib: bad"),
        ),
    )
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "430 valid / 2 invalid" in result.value
    assert "cramjam" in result.value  # the reader can act without opening the run log
    assert not result.value.startswith("n/a")


def test_a_red_signature_row_fails_the_collector(tmp_path: Path, monkeypatch, capsys) -> None:
    # The whole point of measuring it: `invalid > 0` has to fail the job, exactly as a RED
    # provenance row does. A row nobody has to clear is decoration.
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, ratchet.git_head() or HEAD)
    report = write_report(
        tmp_path,
        {"status": "measured", "valid": 1, "invalid": 1, "keg": "brainlayer 1.5.11", "runner": "macos-15"},
    )
    assert ratchet.main(["--wheel", str(wheel), "--signature-report", str(report)]) == 1
    assert "::error title=Ratchet RED: signature_valid::" in capsys.readouterr().err


def test_signature_row_is_red_when_the_parity_job_could_not_measure(tmp_path: Path) -> None:
    # The job RAN and produced no measurement. Per the rule this table is built on, that is a
    # finding to clear, never `n/a` — `n/a` means the machine cannot measure it at all.
    probe = linux_probe(
        tmp_path,
        signature=ratchet.SignatureReport(
            status=ratchet.SIGNATURE_FAILED,
            stage="brew install etanhey/layers/brainlayer",
            detail="the keg did not install",
        ),
    )
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "brew install" in result.value and "the keg did not install" in result.value
    assert not result.value.startswith("n/a")


def test_a_measured_report_that_verified_nothing_is_a_finding(tmp_path: Path) -> None:
    # A keg with zero native extensions cannot prove signatures are valid; reporting GREEN off an
    # empty sweep is the same false green as an empty --wheel used to be.
    probe = linux_probe(tmp_path, signature=signature_report(valid=0, invalid=0))
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "no native extensions" in result.value


def test_signature_row_says_na_with_the_gate_reason_when_the_job_did_not_run(tmp_path: Path) -> None:
    reason = "this PR touches no release or signing path and carries no `ratchet:signatures` label"
    probe = linux_probe(tmp_path, signature_unavailable=reason)
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.NA
    assert result.value == f"n/a — {reason}"
    assert result.method == ratchet.SIGNATURE_METHOD_NA


def test_signature_row_names_a_reason_even_when_nobody_passed_one(tmp_path: Path) -> None:
    result = ratchet.row_signature_valid(linux_probe(tmp_path), CORPUS)
    assert result.status == ratchet.NA
    assert result.value.startswith("n/a — ") and len(result.value) > len("n/a — ") + 10


def test_the_measured_and_unmeasured_methods_are_different_labels() -> None:
    # A keg installed by a hosted runner and a keg installed on Etan's Mac are different
    # measurements, not better and worse ones. Sharing a method label would blur them.
    assert ratchet.SIGNATURE_METHOD_MEASURED != ratchet.SIGNATURE_METHOD_NA
    assert "runner" in ratchet.SIGNATURE_METHOD_MEASURED
    assert "runner" not in ratchet.SIGNATURE_METHOD_NA


# --- fail-closed signature reports: a promised report that never arrived is RED, not n/a -------


def test_no_signature_argument_at_all_is_a_capability_gap() -> None:
    selection = ratchet.select_signature(None, None)
    assert selection.report is None and selection.problem is None
    assert selection.unavailable is not None


def test_a_promised_signature_report_that_is_missing_is_a_finding(tmp_path: Path) -> None:
    selection = ratchet.select_signature(tmp_path / "gone.json", None)
    assert selection.report is None
    assert selection.problem is not None and "is not a file" in selection.problem


def test_an_unparseable_signature_report_is_a_finding(tmp_path: Path) -> None:
    selection = ratchet.select_signature(write_report(tmp_path, "{not json"), None)
    assert selection.problem is not None and "could not be read" in selection.problem


def test_a_signature_report_with_an_unknown_status_is_a_finding(tmp_path: Path) -> None:
    selection = ratchet.select_signature(write_report(tmp_path, {"status": "probably fine"}), None)
    assert selection.problem is not None and "status" in selection.problem


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "measured", "valid": "many", "invalid": 0},
        {"status": "measured", "valid": 1},
        {"status": "measured", "valid": -1, "invalid": 0},
    ],
)
def test_a_measured_report_without_honest_counts_is_a_finding(tmp_path: Path, payload: dict) -> None:
    # The counts ARE the value cell. A report that cannot supply them must not degrade into `n/a`
    # while the job stays green.
    selection = ratchet.select_signature(write_report(tmp_path, payload), None)
    assert selection.report is None
    assert selection.problem is not None and "counts" in selection.problem


def test_a_failed_report_must_still_say_what_failed(tmp_path: Path) -> None:
    selection = ratchet.select_signature(write_report(tmp_path, {"status": "failed"}), None)
    assert selection.problem is not None and "stage" in selection.problem


def test_signature_report_and_unavailable_together_is_a_finding(tmp_path: Path) -> None:
    # Same ambiguity the wheel flags have: a stale report must not hide a job that never ran.
    selection = ratchet.select_signature(
        write_report(tmp_path, {"status": "failed", "stage": "x", "detail": "y"}), "no"
    )
    assert selection.report is None
    assert selection.problem is not None and "mutually exclusive" in selection.problem


def test_main_reads_a_measured_report_end_to_end(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, ratchet.git_head() or HEAD)
    report = write_report(
        tmp_path,
        {"status": "measured", "valid": 442, "invalid": 0, "keg": "brainlayer 1.5.11", "runner": "macos-15 · arm64"},
    )
    assert ratchet.main(["--wheel", str(wheel), "--signature-report", str(report)]) == 0
    assert "442 valid / 0 invalid" in capsys.readouterr().out


def test_main_exits_one_when_a_promised_signature_report_is_missing(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, ratchet.git_head() or HEAD)
    assert ratchet.main(["--wheel", str(wheel), "--signature-report", str(tmp_path / "absent.json")]) == 1
    assert "::error title=Ratchet RED: signature_valid::" in capsys.readouterr().err


def test_search_latency_refuses_an_uncalibrated_host(tmp_path: Path) -> None:
    result = ratchet.row_search_latency(mac_probe(tmp_path, hostname="some-other-mac.local"), CORPUS)
    assert "is not the calibrated baseline host" in result.value


def test_every_row_is_measured_or_says_why_not(tmp_path: Path) -> None:
    for result in ratchet.collect(linux_probe(tmp_path), CORPUS):
        assert result.status in {ratchet.GREEN, ratchet.RED, ratchet.NA}
        assert result.value.strip()
        assert result.method.strip()
        if result.status == ratchet.NA:
            # "n/a" alone is a blank cell wearing a hat.
            assert result.value.startswith("n/a — ") and len(result.value) > len("n/a — ") + 10


def test_quoted_baselines_never_leak_into_a_value_cell(tmp_path: Path) -> None:
    # The rule that matters: never print a number the runner did not measure. Baselines live in
    # Notes, attributed to their own machine and date.
    for result in ratchet.collect(linux_probe(tmp_path), CORPUS):
        if result.status == ratchet.NA:
            assert "26.2" not in result.value
            assert str(CORPUS["latency_baseline_ms"]["p50"]) not in result.value
            assert "442" not in result.value  # the signature baseline lives in Notes, with its machine
    notes = row(ratchet.collect(linux_probe(tmp_path), CORPUS), "mapped bytes").notes
    assert "26.2 GB" in notes and "installed Mac" in notes and "Not measured by this run." in notes
    signature_notes = row(ratchet.collect(linux_probe(tmp_path), CORPUS), "signature_valid").notes
    assert "442 valid / 0 invalid" in signature_notes
    assert "M4 Max" in signature_notes and "2026-09-03" in signature_notes


# --- rendering and exit code -----------------------------------------------------------------


def test_render_starts_with_the_marker_the_workflow_greps_for(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path)
    table = ratchet.render(ratchet.collect(probe, CORPUS), probe, "https://example/run/1", NOW)
    assert table.startswith(ratchet.MARKER)
    assert ratchet.MARKER in WORKFLOW.read_text(encoding="utf-8")


def test_render_emits_one_table_row_per_ratchet_row(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path)
    rows = ratchet.collect(probe, CORPUS)
    table = ratchet.render(rows, probe, None, NOW)
    body = [line for line in table.splitlines() if line.startswith("| ") and not line.startswith("| ---")]
    assert len(body) == len(rows) + 1  # header + one per row
    for result in rows:
        assert f"| {result.name} |" in table
    assert "No RED rows." in table


def test_render_calls_out_red_rows_for_the_author_to_clear(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, wheel=make_wheel(tmp_path / "skew", stamp="b" * 40))
    table = ratchet.render(ratchet.collect(probe, CORPUS), probe, None, NOW)
    assert "1 RED row(s) to clear:" in table
    assert "`provenance`" in table


def test_render_escapes_pipes_so_a_reason_cannot_break_the_table(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path)
    rows = [ratchet.Row("x", ratchet.NA, "n/a — a | b", "m | n", "notes | here")]
    line = [item for item in ratchet.render(rows, probe, None, NOW).splitlines() if item.startswith("| x |")][0]
    assert len(re.findall(r"(?<!\\)\|", line)) == 6  # 5 cells worth of delimiters, none injected
    assert line.count(r"\|") == 3


def test_main_exits_zero_when_rows_are_only_na_or_green(tmp_path: Path, capsys, monkeypatch) -> None:
    out = tmp_path / "table.md"
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, ratchet.git_head() or HEAD)
    assert ratchet.main(["--wheel", str(wheel), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith(ratchet.MARKER)
    assert "n/a — " in capsys.readouterr().out


def test_main_exits_one_and_annotates_when_a_row_is_red(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    wheel = make_wheel(tmp_path, "c" * 40)
    assert ratchet.main(["--wheel", str(wheel)]) == 1
    assert "::error title=Ratchet RED: provenance::" in capsys.readouterr().err


# --- the workflow that carries it -------------------------------------------------------------


def test_workflow_can_write_the_comment_and_cannot_double_post() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "pull-requests: write" in workflow
    assert "concurrency:" in workflow and "ratchet-${{ github.event.pull_request.number }}" in workflow
    # find-then-update, create only if absent
    assert re.search(r"comment_id=", workflow) and "-X PATCH" in workflow and "-X POST" in workflow
    assert "head.repo.fork" in workflow  # fork PRs are handled, not silently broken
    assert "dependabot[bot]" in workflow  # same read-only token as forks


def test_dependabot_prs_do_not_attempt_the_comment() -> None:
    post = workflow_steps()["Post or refresh the one ratchet comment"]["if"]
    skip = workflow_steps()["Skip the comment on fork or Dependabot PRs (read-only token)"]["if"]
    assert "dependabot[bot]" in post and "!=" in post
    assert "dependabot[bot]" in skip


def test_the_workflow_stamps_the_sha_that_provenance_compares_against() -> None:
    """The provenance row is only meaningful if the job stamps the wheel with THIS checkout's HEAD.

    Nothing else pins that: change the stamp step to write a constant and every row-level test still
    passes while the live table reports a GREEN it never earned.
    """
    stamp_step = workflow_steps()["Stamp build sha and build the wheel"]["run"]
    assert 'head="$(git rev-parse HEAD)"' in stamp_step
    assert f"> {ratchet.STAMP_MEMBER.replace('brainlayer/', 'src/brainlayer/')}" in stamp_step
    assert 'printf \'BUILD_SHA = "%s"\\n\' "$head"' in stamp_step
    # ...and the collector must read that wheel through the fail-closed glob, not a shell expansion.
    assert "--wheel-glob 'dist/*.whl'" in workflow_steps()["Collect ratchet rows"]["run"]


def test_every_push_to_the_pr_re_renders_the_table() -> None:
    """The table is only ever true of one commit, so every push has to produce a new one.

    Three things carry that, and none of them was asserted together before:
      * `synchronize` in `types` -- the event GitHub fires on a push to the PR head;
      * NO `paths`/`paths-ignore` filter -- one would silently skip pushes that touch nothing on the
        list, leaving the previous commit's table standing on a branch that has moved;
      * `cancel-in-progress` -- the newest push's run is the one that gets to write.
    """
    trigger = workflow_document()[True]["pull_request"]
    assert "synchronize" in trigger["types"]
    assert "paths" not in trigger and "paths-ignore" not in trigger
    assert workflow_document()["concurrency"]["cancel-in-progress"] is True


def test_the_table_job_fetches_deep_enough_to_prove_its_checkout() -> None:
    """At `fetch-depth: 1` the merge ref is the shallow boundary and git reports no parents at all,
    so `commit provenance` could not tell "this is the right commit" from "git cannot say"."""
    checkout = [
        step for step in workflow_jobs()["table"]["steps"] if str(step.get("uses", "")).startswith("actions/checkout")
    ]
    assert len(checkout) == 1
    assert checkout[0]["with"]["fetch-depth"] == 2


def test_the_workflow_reads_the_live_pr_head_not_only_the_event_payload() -> None:
    """The event payload cannot know the run has been overtaken -- it is fixed when the run starts.

    Comparing it against itself would be green forever, which is exactly how #753's table sat there
    describing superseded `6ea5b395`. The second sha has to come from the API, at collect time.
    """
    step = workflow_steps()["Resolve the commit this table must describe"]
    assert step["env"]["EVENT_HEAD"] == "${{ github.event.pull_request.head.sha }}"
    assert "gh api" in step["run"] and "/pulls/${PR}" in step["run"] and "--jq .head.sha" in step["run"]
    assert "--measured-sha" in step["run"] and "--pr-head-sha" in step["run"]
    # A read that fails must still publish a table, as a RED finding -- never lose the whole table.
    # The `gh api` call sits inside an `if`, so a non-zero exit does not abort the step under
    # `set -e`; the loop falls through to `--pr-head-unresolved`.
    assert 'if gh api "repos/${REPO}/pulls/${PR}"' in step["run"]
    assert "--pr-head-unresolved" in step["run"]


def test_the_collector_is_handed_exactly_one_pr_head_flag() -> None:
    """`--pr-head-sha` and `--pr-head-unresolved` together is a finding, so the branch must be an
    either/or, never two appends."""
    run = workflow_steps()["Resolve the commit this table must describe"]["run"]
    assert run.count("--pr-head-sha") == 1 and run.count("--pr-head-unresolved") == 1
    assert "else" in run and "fi" in run


def test_the_commit_args_reach_the_collector_and_survive_bash_3() -> None:
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert '"${COMMIT_ARGS[@]}"' in collect
    # `mapfile` is bash >= 4 and macOS ships 3.2; the same read loop the signature args use.
    assert "mapfile" not in workflow_code()
    assert "while IFS= read -r commit_arg" in collect


def test_no_input_to_the_commit_row_is_read_from_the_pr_tree() -> None:
    """The row's INPUTS stay outside the PR's tree, so it cannot confirm itself from PR material.

    Named for what it checks. The old name claimed the PR "cannot edit the check that gates it",
    which is FALSE and this test never asserted it: on a `pull_request` event GitHub runs the
    workflow AND `scripts/ci_ratchet_table.py` from the PR's merge ref, so the comparator is the
    PR's own code (reviewer 79c16541 proved it — `ratchet.yml` first landed on main in `0bf01672`,
    yet ten `pull_request` runs exist on `wt/w14-ci-ratchet-table` before that). The comparator is
    diff-reviewable, not tamper-proof, and the wording everywhere now says so.

    What this asserts is the half that holds: the step feeds the row only the event payload and a
    live REST read, and never starts reading a file out of the checkout.
    """
    run = workflow_steps()["Resolve the commit this table must describe"]["run"]
    for reader in ("cat src/", "cat scripts/", "bash scripts/", "python scripts/", "source "):
        assert reader not in run
    assert "github.event.pull_request.head.sha" in str(
        workflow_steps()["Resolve the commit this table must describe"]["env"]
    )
    assert "gh api" in run


def test_no_comment_claims_the_pr_cannot_edit_its_own_gate() -> None:
    """The overclaim itself is the regression to lock out — it is the failure class this PR closes:
    a claim wider than the thing backing it."""
    for text in (
        WORKFLOW.read_text(encoding="utf-8"),
        (ROOT / "scripts" / "ci_ratchet_table.py").read_text(encoding="utf-8"),
    ):
        assert "cannot edit the check that gates it" not in text
        assert "cannot forge the answer to the check that gates it" not in text


def test_the_live_head_read_is_retried_before_it_is_called_unresolved() -> None:
    """Fail-closed stays RED, but one transient REST blip must not paint a fine PR red — a job that
    is sometimes red for no reason teaches reviewers to ignore it (reviewer 79c16541, F5)."""
    run = workflow_steps()["Resolve the commit this table must describe"]["run"]
    assert "for attempt in 1 2 3; do" in run and "sleep" in run
    assert "3 attempts" in run  # ...and the unresolved reason says how hard it tried


@pytest.mark.parametrize("job", ["gate", "signatures", "table"])
def test_no_checkout_leaves_the_job_token_in_git_config(job: str) -> None:
    """`actions/checkout@v4` persists the token into `.git/config` unless told not to.

    This workflow's token carries `pull-requests: write` -- enough to rewrite the ratchet comment
    itself -- and the `table` job EXECUTES code from the PR tree (`python -m build --wheel` runs the
    PR's own build backend), which could read it on a same-repo PR. Nothing needs the persisted
    credential: every git call in all three jobs is local and `gh api` uses $GH_TOKEN. CodeRabbit
    found this on #761; asserting all three stops it coming back one job at a time.
    """
    checkouts = [
        step for step in workflow_jobs()[job]["steps"] if str(step.get("uses", "")).startswith("actions/checkout")
    ]
    assert checkouts, f"{job} has no checkout to assert"
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False


def test_no_job_needs_the_persisted_credential_it_just_gave_up() -> None:
    """The assertion above is only safe while every git call stays local. A `git fetch`/`push`/
    `pull`/`clone`/`ls-remote` added later would need the token and fail confusingly."""
    assert not re.search(r"\bgit (fetch|push|pull|clone|ls-remote)\b", workflow_code())


def test_an_empty_commit_hand_off_fails_instead_of_claiming_this_is_not_a_pr() -> None:
    """With no commit flags the collector renders `n/a — not a pull-request run`. On a PR run that
    is a false green, so an empty hand-off must kill the step, not expand to nothing quietly.

    (CodeRabbit proposed `COMMIT_ARGS=("${COMMIT_ARGS[@]+...}")` for the `set -u` case. That
    suppresses the error and makes the false green MORE likely, so the guard goes the other way.)
    """
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert "${#COMMIT_ARGS[@]} -eq 0" in collect
    assert "exit 1" in collect
    assert "COMMIT_ARGS[@]+" not in collect


def test_collect_runs_even_when_an_earlier_step_failed() -> None:
    """A build failure must not leave the previous commit's GREEN table standing on the PR.

    Without this, GitHub skips collect, which skips the comment steps, which leaves a GREEN
    provenance row this run never measured — the same crime as printing an unmeasured number,
    committed by omission.
    """
    assert workflow_steps()["Collect ratchet rows"]["if"] == "${{ !cancelled() }}"


@pytest.mark.parametrize(
    "step",
    [
        "Resolve the commit this table must describe",
        "Collect ratchet rows",
        "Guarantee this run publishes its own table",
        "Publish the table to the run summary",
        "Post or refresh the one ratchet comment",
        "Fail on a RED row",
    ],
)
def test_no_writer_runs_after_this_job_is_cancelled(step: str) -> None:
    """`always()` is TRUE for cancelled jobs, so a superseded run would still reach the comment step
    and could PATCH its stale table over the newer run's. `!cancelled()` still runs on failure."""
    condition = workflow_steps()[step]["if"]
    assert "!cancelled()" in condition
    assert "always()" not in condition


def test_a_run_that_measured_nothing_still_replaces_the_previous_table() -> None:
    guarantee = workflow_steps()["Guarantee this run publishes its own table"]["run"]
    assert ratchet.MARKER in guarantee
    assert "does not apply to this commit" in guarantee
    # It must not be gated on collect having produced output — that is exactly the skipped case.
    assert "steps.collect.outputs.rc" not in workflow_steps()["Guarantee this run publishes its own table"]["if"]


def test_the_comment_is_posted_on_a_red_run_not_only_a_green_one() -> None:
    condition = workflow_steps()["Post or refresh the one ratchet comment"]["if"]
    assert "success()" not in condition  # would silence RED tables entirely


def test_a_red_row_can_still_fail_the_job() -> None:
    fail_step = workflow_steps()["Fail on a RED row"]
    assert "steps.collect.outputs.rc != '0'" in fail_step["if"]
    assert "exit 1" in fail_step["run"]


def test_collect_records_the_exit_code_instead_of_dying_on_it() -> None:
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert "|| rc=$?" in collect and 'echo "rc=$rc" >> "$GITHUB_OUTPUT"' in collect
    # `set +e` must never come back: it would swallow a crash before rc is ever read.
    assert "set +e" not in workflow_code()


def test_workflow_resolves_the_wheel_fail_closed_not_through_a_shell_glob() -> None:
    # `--wheel "$(ls dist/*.whl)"` made zero-or-many wheels an empty --wheel, which rendered `n/a`
    # and exited 0: the one measurable row vanished and the job went green anyway.
    workflow = workflow_code()
    assert "--wheel-glob 'dist/*.whl'" in workflow
    assert "$(ls dist/" not in workflow


def test_workflow_never_pipes_a_paginated_stream_into_head() -> None:
    # SIGPIPE under `pipefail` would fail the step on the PATCH path -- the refresh this job exists for.
    workflow = workflow_code()
    assert "head -n1" not in workflow
    assert '--paginate > "${RUNNER_TEMP}/comments.json"' in workflow


# --- the macOS signature-parity job -----------------------------------------------------------


def test_the_signature_job_runs_on_a_macos_arm64_runner() -> None:
    """`codesign` needs macOS, and the gate's machine target is arm64.

    macos-15 is GitHub's arm64 image. An x86_64 image would install a different keg — different
    wheels, different relocation — and the row would be measuring something else under this label.
    """
    assert workflow_jobs()["signatures"]["runs-on"] == "macos-15"


def test_the_signature_job_verifies_the_keg_with_the_release_script() -> None:
    # The same script AGENTS.md makes mandatory at release time. A CI-only reimplementation would
    # be a second definition of "valid", free to drift from the one that gates releases.
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert "scripts/release-verify-signatures.sh" in verify
    install = workflow_steps("signatures")["Install the published BrainLayer keg from the tap"]["run"]
    assert "brew install etanhey/layers/brainlayer" in install


def test_the_signature_job_fails_when_loadability_fails_with_valid_signatures() -> None:
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert '[[ "$rc" -ne 0 && "$invalid" -eq 0 ]]' in verify
    assert "verdict=load_failed" in verify
    assert "LOAD_FAILED" in verify


def test_the_signature_job_is_trigger_gated_and_not_charged_to_every_pr() -> None:
    """A GitHub macOS runner bills at ~10x Linux minutes and this job builds a venv from source.

    Running it on every PR would spend that on PRs that cannot possibly change a signature. The
    gate decides; this pins that the decision is actually wired to the job.
    """
    signatures = workflow_jobs()["signatures"]
    assert signatures["needs"] == "gate"
    assert "needs.gate.outputs.signatures == 'true'" in signatures["if"]


def test_the_gate_opts_in_on_release_paths_and_on_the_label() -> None:
    decide = workflow_steps("gate")["Decide whether this PR pays for a macOS runner"]["run"]
    for path in ("pyproject.toml", "scripts/release-", "publish", "ratchet"):
        assert path in decide
    assert "ratchet:signatures" in decide


def test_a_label_added_after_the_pr_opened_actually_re_runs_the_workflow() -> None:
    # Without `labeled`, the opt-in label would sit on the PR doing nothing until the next push --
    # an escape hatch that silently is not one.
    types = workflow_document()[True]["pull_request"]["types"]
    assert "labeled" in types
    # ...and the defaults GitHub would have supplied must be listed back explicitly, or naming
    # `types` at all would stop the workflow running on pushes.
    assert {"opened", "synchronize", "reopened"} <= set(types)


def test_the_signature_job_publishes_its_report_even_when_the_install_failed() -> None:
    """An install that died still has to reach the table, as a finding.

    If the verify step were skipped, the table would print `n/a` for a job that RAN -- the exact
    fail-open this table's second rule forbids.
    """
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]
    assert "!cancelled()" in verify["if"] and "always()" not in verify["if"]
    assert "steps.install.outcome" in verify["env"]["INSTALL_OUTCOME"]
    assert '"failed"' in verify["run"]


def test_the_sweep_runs_on_an_installed_keg_whatever_brew_exited_with() -> None:
    """The bug this workflow's first run found, and it is the interesting one.

    Homebrew `ofail`s a relocation failure -- `MachO::HeaderPadError` on cramjam, homebrew-layers
    #37 -- so `brew install` exits 1 while STILL installing the keg and running the `post_install`
    codesign sweep. Gating the verification on the install step's exit code therefore refused to
    measure a keg that was sitting right there, and reported `could not measure` for the exact
    post-relocation state this row exists to check.

    What decides measurability is whether there is a native-extension root to sweep.
    """
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert 'if [[ -z "$keg" || ! -d "$keg/libexec/venv" ]]; then' in verify
    # The install outcome may only shape the message and the report field -- never skip the sweep.
    guard = verify.split("release-verify-signatures.sh")[0]
    assert '"$INSTALL_OUTCOME" != "success"' in guard
    assert "::warning title=brew install exited non-zero" in guard
    assert "--arg install_outcome" in verify


def test_a_non_zero_brew_install_does_not_fail_the_parity_job_by_itself() -> None:
    """Observed: `brew install` exits 1 on a relocation ofail with the keg installed and swept.

    Without `continue-on-error` the job is red on every run for a condition the formula's
    `post_install` already handles, and a permanently red job is a signal reviewers learn to
    ignore. What may fail this job is the sweep's verdict, not brew's exit code.
    """
    install = workflow_steps("signatures")["Install the published BrainLayer keg from the tap"]
    assert install["continue-on-error"] is True
    # The verdict is still able to fail it -- otherwise this would be a fail-open.
    fail_step = workflow_steps("signatures")["Fail this job on invalid signatures or loadability"]
    assert "steps.verify.outputs.verdict != 'clean'" in fail_step["if"]


def test_a_clean_sweep_after_a_brew_ofail_is_green_but_says_so(tmp_path: Path) -> None:
    # GREEN because the signatures ARE valid, and a clean sweep after an aborted relocation is the
    # #37 post_install fix working. Silent, though, it would read as an unremarkable install.
    probe = linux_probe(tmp_path, signature=signature_report(install_outcome="failure"))
    result = ratchet.row_signature_valid(probe, CORPUS)
    assert result.status == ratchet.GREEN
    assert "442 valid / 0 invalid" in result.value
    assert "exited non-zero" in result.value and "failure" in result.value


def test_a_successful_install_adds_no_noise_to_the_value(tmp_path: Path) -> None:
    result = ratchet.row_signature_valid(
        linux_probe(tmp_path, signature=signature_report(install_outcome="success")), CORPUS
    )
    assert result.value == "442 valid / 0 invalid · brainlayer 1.5.11 · macos-15 · arm64"


def test_no_step_leaves_scratch_in_the_checkout() -> None:
    """An untracked file in the workspace makes the tree dirty, which turns PROVENANCE RED.

    Not hypothetical: this workflow's first run wrote `signature-args.txt` and
    `signature-report.json` into the checkout and the ratchet caught its own author with
    `stamping dirtied the tree`. Scratch belongs in $RUNNER_TEMP. The stamp step is the one
    exception, and only because `src/brainlayer/_build.py` and `dist/` are gitignored.
    """
    scratch = (
        "ratchet.md",
        "signature-report.json",
        "signature-args.txt",
        "commit-args.txt",
        "live-head.txt",
        "live-head.err",
        "comments.json",
        "body.json",
        "changed-files.txt",
        "verify.out",
        "verify.err",
        "invalid-files.txt",
        "attestation-args.txt",
        "attest-runs.json",
        "attest.err",
        "attestation.json",
    )
    code = workflow_code()
    for name in scratch:
        # Trailing boundary, or `verify.out` matches inside `steps.verify.outputs.report`.
        for match in re.finditer(re.escape(name) + r"(?![A-Za-z0-9_])", code):
            # 40 characters back, not 18: the attestation is downloaded into a SUBDIRECTORY of
            # $RUNNER_TEMP (`${RUNNER_TEMP}/attestation/attestation.json`), which is still scratch.
            prefix = code[max(0, match.start() - 40) : match.start()]
            assert "RUNNER_TEMP}/" in prefix, f"`{name}` is used without a $RUNNER_TEMP prefix"


def test_no_redirect_targets_a_relative_path_in_the_checkout() -> None:
    # Belt to the braces above: catches a NEW scratch filename nobody thought to list.
    allowed = {"src/brainlayer/_build.py", "/dev/null"}
    for job in ("gate", "signatures", "table"):
        for name, step in workflow_steps(job).items():
            for raw in re.findall(r">>?\s*(\S+)", step.get("run", "")):
                target = raw.strip('";')
                looks_like_a_path = re.fullmatch(r"[A-Za-z0-9_./-]+", target) and ("/" in target or "." in target)
                if not looks_like_a_path or target.startswith("$") or target in allowed:
                    continue
                assert target.startswith("/"), f"{job} :: {name} writes `{target}` into the checkout"


def test_the_signature_job_fails_on_anything_but_a_clean_measurement() -> None:
    """`invalid > 0` AND `could not measure` both have to fail this job.

    Keying the failure off the count alone let the second case through: an install that worked but
    a verifier that exited without counts published a `failed` report and left this job green,
    which reads as a pass. AGENTS.md blocks release on an invalid `*.so`/`*.dylib`; a sweep that
    never happened proves no less than nothing.
    """
    fail_step = workflow_steps("signatures")["Fail this job on invalid signatures or loadability"]
    assert "steps.verify.outputs.verdict != 'clean'" in fail_step["if"]
    assert "exit 1" in fail_step["run"]
    # ...and the two cases are distinguishable in the log, not collapsed into one message.
    assert "Invalid keg signature" in fail_step["run"] and "Signatures unmeasured" in fail_step["run"]
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert "verdict=unmeasured" in verify  # the default, so a step that falls over cannot pass
    assert "verdict=clean" in verify and "verdict=invalid" in verify


def test_the_table_job_waits_for_the_signature_job_without_depending_on_it_running() -> None:
    """`needs` orders them; the job-level `if` is what lets the table publish anyway.

    A skipped `signatures` job would otherwise skip `table` too, leaving the previous commit's
    table standing on the PR -- the same crime as printing an unmeasured number, by omission.
    """
    table = workflow_jobs()["table"]
    assert set(table["needs"]) == {"gate", "signatures", "quiesce", "retirement", "no-enrichment-render", "heartbeat"}
    assert "!cancelled()" in table["if"] and "always()" not in table["if"]


@pytest.mark.parametrize("job", ["gate", "signatures", "table"])
def test_no_job_inherits_a_cancelled_run(job: str) -> None:
    condition = workflow_jobs()[job].get("if", "")
    assert "always()" not in condition


def test_a_gate_that_never_decided_is_a_finding_not_a_silent_na() -> None:
    """If the gate failed we do not KNOW whether signatures should have been measured.

    Rendering `n/a -- not triggered` there would state something this run never established. The
    table job hands the collector a `failed` report instead, which renders RED.
    """
    step = workflow_steps()["Hand the signature measurement to the collector"]
    hand_off = step["run"]
    assert "needs.gate.result" in step["env"]["GATE_RESULT"]
    assert '"failed"' in hand_off and "trigger gate" in hand_off
    # ...and a signatures job that ran and published nothing is the same kind of finding.
    assert "published no report" in hand_off


def test_the_collector_is_handed_exactly_one_signature_flag() -> None:
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert '"${SIGNATURE_ARGS[@]}"' in collect
    hand_off = workflow_steps()["Hand the signature measurement to the collector"]["run"]
    assert "--signature-report" in hand_off and "--signature-unavailable" in hand_off


def test_the_signature_args_are_read_without_bash_4() -> None:
    # `mapfile` is bash >= 4 and macOS ships bash 3.2, so it would break the signatures job and
    # anyone reproducing a step locally on a Mac. A `read` loop is equivalent and portable.
    assert "mapfile" not in workflow_code()
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert "while IFS= read -r" in collect and 'SIGNATURE_ARGS+=("$signature_arg")' in collect


def test_the_gate_lists_changed_files_without_the_rest_api_file_cap() -> None:
    """`gh api repos/.../pulls/N/files` caps at 3,000 files no matter how you paginate.

    A release path sitting past that cap made the gate answer `false` -- skipping the macOS job on
    exactly the large PR that needed it, and reporting a confident "touches no release path" reason
    for a list it never fully saw. `git diff` has no cap, so the gate diffs locally instead.
    """
    decide = workflow_steps("gate")["Decide whether this PR pays for a macOS runner"]["run"]
    assert 'git diff --name-only "$BASE_SHA" HEAD' in decide
    assert "pulls/" not in decide and "--paginate" not in decide
    # ...which needs the base commit present, so the gate's checkout must not be shallow.
    checkout = [step for step in workflow_jobs()["gate"]["steps"] if "checkout" in str(step.get("uses", ""))]
    assert checkout and checkout[0]["with"]["fetch-depth"] == 0
    # A base commit that is not there fails the step rather than silently diffing against nothing.
    assert 'git cat-file -e "${BASE_SHA}^{commit}"' in decide
    assert "| head" not in decide


def test_the_verifier_runs_from_the_base_commit_not_the_pr_checkout() -> None:
    """`scripts/release-*` is one of the paths that TRIGGERS this job.

    Running the verifier out of the PR checkout therefore let a PR rewrite the script that gates
    it: print `valid: 1` / `invalid: 0` and `signature_valid` goes GREEN with codesign never
    invoked. A gate the gated change can edit is not a gate.
    """
    checkout = [step for step in workflow_jobs()["signatures"]["steps"] if "checkout" in str(step.get("uses", ""))]
    assert checkout, "the signatures job must check out the trusted verifier"
    assert checkout[0]["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
    assert checkout[0]["with"]["path"] == "trusted"
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert "bash trusted/scripts/release-verify-signatures.sh" in verify
    # The PR's own copy must never be the one that produces the number.
    assert "bash scripts/release-verify-signatures.sh" not in verify
    # The limitation is stated on every run rather than left for a reader to infer.
    assert "was **not** exercised here" in verify


def test_an_empty_sweep_is_unmeasured_in_the_job_as_well_as_the_table() -> None:
    """release-verify-signatures.sh PRINTS `valid: 0` / `invalid: 0` and only THEN exits 1.

    So counts existing is not the same as something having been verified. The collector already
    rendered that RED; the job called it `clean`, and two CI statuses contradicted each other about
    the same measurement.
    """
    verify = workflow_steps("signatures")["Codesign-verify every native extension in the keg"]["run"]
    assert 'if [[ "$valid" -eq 0 && "$invalid" -eq 0 ]]; then' in verify
    assert verify.index('if [[ "$valid" -eq 0 && "$invalid" -eq 0 ]]; then') < verify.index("verdict=clean")


# --- reports that would rather crash the table than fail closed -------------------------------


def test_an_oversized_count_is_a_finding_not_a_crash(tmp_path: Path) -> None:
    # A count past sys.get_int_max_str_digits() raises a bare ValueError out of json.loads, which
    # is NOT a JSONDecodeError. Uncaught it took down the whole table, including the provenance row
    # this job did measure.
    huge = "9" * (sys.get_int_max_str_digits() + 10)
    selection = ratchet.select_signature(write_report(tmp_path, f'{{"status": "measured", "valid": {huge}}}'), None)
    assert selection.report is None
    assert selection.problem is not None and "could not be read" in selection.problem


def test_a_report_that_is_not_an_object_is_a_finding(tmp_path: Path) -> None:
    selection = ratchet.select_signature(write_report(tmp_path, [1, 2, 3]), None)
    assert selection.report is None
    assert selection.problem is not None and "not an object" in selection.problem


@pytest.mark.parametrize("files", [1, "cramjam.so", {"a": 1}])
def test_a_non_list_invalid_files_is_a_finding_not_a_crash(tmp_path: Path, files: object) -> None:
    # `invalid_files: 1` used to raise TypeError out of the tuple comprehension.
    payload = {"status": "measured", "valid": 1, "invalid": 1, "invalid_files": files}
    selection = ratchet.select_signature(write_report(tmp_path, payload), None)
    assert selection.report is None
    assert selection.problem is not None and "not a list" in selection.problem


def test_no_malformed_report_can_take_the_whole_table_down(tmp_path: Path) -> None:
    """The table must survive every hand-off shape. A crash loses the rows that DID measure."""
    payloads: list = [
        "{not json",
        "[]",
        '{"status": "measured", "valid": true, "invalid": 0}',
        '{"status": "measured", "valid": 1, "invalid": 1, "invalid_files": 7}',
        '{"status": "failed"}',
        '{"status": "who knows"}',
        '{"status": "measured", "valid": -1, "invalid": 0}',
    ]
    for index, payload in enumerate(payloads):
        report = tmp_path / f"report-{index}.json"
        report.write_text(payload, encoding="utf-8")
        probe = linux_probe(tmp_path, **_signature_fields(report))
        table = ratchet.render(ratchet.collect(probe, CORPUS), probe, None, NOW)
        assert table.startswith(ratchet.MARKER), payload
        assert "| signature_valid | 🔴 RED |" in table, payload


def _signature_fields(report: Path) -> dict:
    selection = ratchet.select_signature(report, None)
    return {
        "signature": selection.report,
        "signature_unavailable": selection.unavailable,
        "signature_problem": selection.problem,
    }


# --- baseline attestation: what the table measures AGAINST, and who says so (ratchet b) ----------

ATTEST_WORKFLOW = ROOT / ".github" / "workflows" / "ratchet-attest.yml"
MAIN_RUN = 987654321


def attest_workflow_document() -> dict:
    return yaml.safe_load(ATTEST_WORKFLOW.read_text(encoding="utf-8"))


def attest_workflow_steps() -> dict[str, dict]:
    return {step["name"]: step for step in attest_workflow_document()["jobs"]["attest"]["steps"] if "name" in step}


def attest_workflow_code() -> str:
    lines = ATTEST_WORKFLOW.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def attestation_dict(corpus: dict = CORPUS, main_sha: str = MERGE_BASE, **overrides) -> dict:
    """What a main run of ratchet-attest.yml publishes, as a dict the tests can bend."""
    view = ratchet.baseline_view(corpus)
    base = {
        "schema": ratchet.ATTESTATION_SCHEMA,
        "run_id": MAIN_RUN,
        "run_attempt": 1,
        "main_sha": main_sha,
        "measured_at": "2026-09-05T12:00:00Z",
        "workflow": ratchet.ATTEST_WORKFLOW,
        "baseline": view,
        "baseline_sha256": ratchet.baseline_digest(view),
        "measured": {},
        "rows": {},
    }
    return {**base, **overrides}


def write_attestation(tmp_path: Path, payload) -> Path:
    path = tmp_path / "attestation.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def _attestation_fields(path: Path | None, bootstrap: str | None = None, unresolved: str | None = None) -> dict:
    selection = ratchet.select_attestation(path, bootstrap, unresolved)
    return {
        "attestation": selection.attestation,
        "attestation_bootstrap": selection.bootstrap,
        "attestation_unavailable": selection.unavailable,
        "attestation_problem": selection.problem,
    }


def attested_probe(tmp_path: Path, payload=None, **overrides) -> ratchet.Probe:
    """A table job on the merge ref, handed the latest main attestation."""
    path = write_attestation(tmp_path, attestation_dict() if payload is None else payload)
    return commit_probe(tmp_path, **{**_attestation_fields(path), **overrides})


def hand_edited(corpus: dict = CORPUS, **fields) -> dict:
    """corpus.json with `latency_baseline_ms.p50` (or whatever `fields` names) moved by hand."""
    edited = json.loads(json.dumps(corpus))
    for dotted, value in (fields or {"latency_baseline_ms.p50": 5000.0}).items():
        *parents, leaf = dotted.split(".")
        target = edited
        for key in parents:
            target = target[key]
        if value is _REMOVED:
            del target[leaf]
        else:
            target[leaf] = value
    return edited


_REMOVED = object()


def attestation_row(tmp_path: Path, corpus: dict = CORPUS, payload=None, **overrides) -> ratchet.Row:
    return ratchet.row_baseline_attestation(attested_probe(tmp_path, payload, **overrides), corpus)


def test_a_hand_edited_baseline_is_red_with_no_ci_attestation(tmp_path: Path) -> None:
    """The bolt itself. On `3ee7c279` the same edit rendered no row at all, so the PR went green
    with the gate comparing against the number the PR had just written."""
    result = attestation_row(tmp_path, hand_edited())
    assert result.status == ratchet.RED
    assert "baseline changed by hand; no CI attestation for these values" in result.value
    assert "`latency_baseline_ms.p50` 911.887 → 5000.0" in result.value
    assert str(MAIN_RUN) in result.value and MERGE_BASE[:12] in result.value
    # ...and a RED row fails the collector, so the job goes red with it.
    assert any(item.status == ratchet.RED for item in ratchet.collect(attested_probe(tmp_path), hand_edited()))


def test_a_baseline_moved_to_what_main_measured_is_green(tmp_path: Path) -> None:
    """The key to the lock: a main run measured a value, and the PR sets the field to exactly it."""
    payload = attestation_dict(measured={"latency_baseline_ms.p50": 5000.0})
    result = attestation_row(tmp_path, hand_edited(), payload)
    assert result.status == ratchet.GREEN
    assert "moved to values measured by main" in result.value
    assert "`latency_baseline_ms.p50` 911.887 → 5000.0" in result.value
    assert str(MAIN_RUN) in result.value


def test_a_value_main_measured_differently_is_still_a_hand_edit(tmp_path: Path) -> None:
    payload = attestation_dict(measured={"latency_baseline_ms.p50": 4999.0})
    result = attestation_row(tmp_path, hand_edited(), payload)
    assert result.status == ratchet.RED
    assert "changed by hand" in result.value


def test_a_second_hand_edit_beside_a_measured_one_is_still_red(tmp_path: Path) -> None:
    payload = attestation_dict(measured={"latency_baseline_ms.p50": 5000.0})
    corpus = hand_edited(**{"latency_baseline_ms.p50": 5000.0, "thresholds.cpu_percent": 90})
    result = attestation_row(tmp_path, corpus, payload)
    assert result.status == ratchet.RED
    assert "`thresholds.cpu_percent` 30 → 90" in result.value
    assert "p50" not in result.value.split("—")[1].split(";")[0] or "cpu_percent" in result.value


def test_an_unchanged_baseline_matches_the_main_attestation(tmp_path: Path) -> None:
    result = attestation_row(tmp_path)
    assert result.status == ratchet.GREEN
    assert "matches the main attestation" in result.value
    assert ratchet.baseline_digest(ratchet.baseline_view(CORPUS))[:12] in result.value
    assert (
        f"run {MAIN_RUN}" in result.value and MERGE_BASE[:12] in result.value and "2026-09-05T12:00:00Z" in result.value
    )
    assert result.method == ratchet.ATTESTATION_METHOD


def test_a_reformatted_baseline_is_not_a_change(tmp_path: Path) -> None:
    """Key order and whitespace are not values. The digest is over canonical JSON."""
    shuffled = {key: CORPUS[key] for key in reversed(list(CORPUS))}
    shuffled["thresholds"] = {key: CORPUS["thresholds"][key] for key in reversed(list(CORPUS["thresholds"]))}
    assert attestation_row(tmp_path, shuffled).status == ratchet.GREEN
    assert ratchet.baseline_digest(ratchet.baseline_view(shuffled)) == ratchet.baseline_digest(
        ratchet.baseline_view(CORPUS)
    )


def test_configuration_fields_are_not_the_baseline(tmp_path: Path) -> None:
    """socket path, process patterns, machine target: ordinary review covers those. Freezing them
    behind a measurement nobody can make would be a lock with no key."""
    corpus = hand_edited(**{"socket_path": "/tmp/elsewhere.sock", "mcp_timeout_seconds": 99})
    assert attestation_row(tmp_path, corpus).status == ratchet.GREEN
    assert set(ratchet.baseline_view(CORPUS)) == set(ratchet.BASELINE_FIELDS)


def test_a_removed_baseline_field_is_a_change(tmp_path: Path) -> None:
    result = attestation_row(tmp_path, hand_edited(**{"thresholds.cpu_percent": _REMOVED}))
    assert result.status == ratchet.RED
    assert "`thresholds.cpu_percent` 30 → null" in result.value


def test_a_changed_query_list_is_a_baseline_change(tmp_path: Path) -> None:
    """The queries define what the latency baseline measured; swapping them moves the goalposts."""
    corpus = hand_edited(queries=["something else"])
    result = attestation_row(tmp_path, corpus)
    assert result.status == ratchet.RED
    assert "`queries`" in result.value


def test_a_dotted_key_cannot_alias_a_nested_path(tmp_path: Path) -> None:
    """Macroscope High on #767: with dotted-string paths, `{"a": {"b": 1}}` and `{"a.b": 1}` flattened
    to the same key, so a PR could replace a nested value with a colliding dotted key and make the
    diff empty. Paths are tuples now; the dotted form is only how a change is printed."""
    nested = {"latency_baseline_ms": {"captured_under": "active_sprint_load"}}
    aliased = {"latency_baseline_ms": {"captured_under": {"x": 1}, "captured_under.x": 1}}
    changes = ratchet.baseline_changes(nested, aliased)
    assert changes, "the alias hid the change"
    paths = {path for path, _, _ in changes}
    assert ("latency_baseline_ms", "captured_under") in paths
    assert ("latency_baseline_ms", "captured_under.x") in paths
    # ...and through the row: the attested baseline is the nested one, the PR's is the aliased one.
    corpus = json.loads(json.dumps(CORPUS))
    corpus["latency_baseline_ms"]["captured_under"] = {"x": 1}
    corpus["latency_baseline_ms"]["captured_under.x"] = 1
    assert attestation_row(tmp_path, corpus).status == ratchet.RED


def test_a_measured_value_never_licenses_a_path_with_a_dot_inside_a_segment(tmp_path: Path) -> None:
    """The `measured` map is keyed by dotted strings (the (c) contract), so a segment containing a
    dot could collide with a genuinely nested measured path. Such a path is treated as unmeasured."""
    payload = attestation_dict(measured={"thresholds.a.b": 1})
    corpus = json.loads(json.dumps(CORPUS))
    corpus["thresholds"]["a.b"] = 1
    assert attestation_row(tmp_path, corpus, payload).status == ratchet.RED
    corpus = json.loads(json.dumps(CORPUS))
    corpus["thresholds"]["a"] = {"b": 1}
    assert attestation_row(tmp_path, corpus, payload).status == ratchet.GREEN


def test_a_boolean_and_a_count_are_different_claims() -> None:
    assert ratchet.baseline_changes({"a": {"b": 0}}, {"a": {"b": False}}) == [(("a", "b"), 0, False)]
    assert ratchet.baseline_changes({"a": {"b": 1}}, {"a": {"b": 1}}) == []


def test_a_measured_boolean_does_not_license_a_count(tmp_path: Path) -> None:
    """`False == 0` in Python; a field moved to `0` beside a measured `False` is still a hand edit
    (Macroscope, #767)."""
    payload = attestation_dict(measured={"thresholds.cpu_percent": False})
    assert attestation_row(tmp_path, hand_edited(**{"thresholds.cpu_percent": 0}), payload).status == ratchet.RED
    assert attestation_row(tmp_path, hand_edited(**{"thresholds.cpu_percent": False}), payload).status == ratchet.GREEN


def test_a_measured_null_is_not_the_same_as_unmeasured(tmp_path: Path) -> None:
    payload = attestation_dict(measured={"thresholds.cpu_percent": None})
    corpus = hand_edited(**{"thresholds.cpu_percent": None})
    assert attestation_row(tmp_path, corpus, payload).status == ratchet.GREEN
    assert attestation_row(tmp_path, corpus, attestation_dict()).status == ratchet.RED


def test_an_attestation_older_than_the_base_is_named_without_a_direction(tmp_path: Path, monkeypatch) -> None:
    """A sha inequality is not an ordering: a stale PR run could otherwise claim main "moved" to an
    OLDER commit (Macroscope, #767). The row names both shas and asserts nothing about which is newer."""
    monkeypatch.setattr(ratchet, "git_baseline_at", lambda sha: (ratchet.baseline_view(CORPUS), None))
    stale = attestation_dict(main_sha="4" * 40)
    green = attestation_row(tmp_path, CORPUS, stale)
    assert green.status == ratchet.GREEN
    assert "attestation is for main `" + "4" * 12 in green.value and "base `" + MERGE_BASE[:12] in green.value
    assert "moved" not in green.value
    assert "moved" not in attestation_row(tmp_path).value


def test_a_pr_cannot_revert_a_field_to_a_stale_attested_value(tmp_path: Path, monkeypatch) -> None:
    """Macroscope, #767: main's baseline advanced past the attestation (its attest run has not
    landed yet), and a PR on that newer base reverts a field to the OLD attested value. Against the
    stale artifact alone that is "no change"; against the base commit it is a hand edit. When the
    attestation predates the base, the base's committed baseline is checked too."""
    advanced = hand_edited(**{"thresholds.cpu_percent": 25})  # what main has at the base tip now
    monkeypatch.setattr(ratchet, "git_baseline_at", lambda sha: (ratchet.baseline_view(advanced), None))
    stale = attestation_dict(main_sha="4" * 40)  # attests cpu_percent 30
    reverted = attestation_row(tmp_path, CORPUS, stale)  # the PR carries cpu_percent 30 again
    assert reverted.status == ratchet.RED
    assert "`thresholds.cpu_percent` 25 → 30" in reverted.value
    assert "base `" + MERGE_BASE[:12] in reverted.value and "predates" in reverted.value
    # A PR that keeps the base's baseline is fine even while the attest run is still in flight.
    assert attestation_row(tmp_path, advanced, stale).status == ratchet.GREEN
    # ...and a value main measured is still the key, base or no base.
    measured = attestation_dict(main_sha="4" * 40, measured={"thresholds.cpu_percent": 30})
    assert attestation_row(tmp_path, CORPUS, measured).status == ratchet.GREEN


def test_a_stale_attestation_with_an_unreadable_base_is_a_finding(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_baseline_at", lambda sha: (None, "git could not show the fixture"))
    result = attestation_row(tmp_path, CORPUS, attestation_dict(main_sha="4" * 40))
    assert result.status == ratchet.RED and "git could not show the fixture" in result.value


def test_no_attestation_argument_at_all_is_a_capability_gap(tmp_path: Path) -> None:
    result = ratchet.row_baseline_attestation(commit_probe(tmp_path), CORPUS)
    assert result.status == ratchet.NA
    assert result.value.startswith("n/a — not a pull-request run")


def test_an_unresolved_attestation_is_a_finding_not_a_capability_gap(tmp_path: Path) -> None:
    probe = commit_probe(tmp_path, **_attestation_fields(None, unresolved="the artifact of run 5 expired"))
    result = ratchet.row_baseline_attestation(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "the artifact of run 5 expired" in result.value


def test_a_promised_attestation_that_is_missing_is_a_finding(tmp_path: Path) -> None:
    probe = commit_probe(tmp_path, **_attestation_fields(tmp_path / "nowhere.json"))
    result = ratchet.row_baseline_attestation(probe, CORPUS)
    assert result.status == ratchet.RED and "not a file" in result.value


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        {"schema": 2},
        {"run_id": True},
        {"run_id": 0},
        {"run_attempt": "1"},
        {"main_sha": "abc"},
        {"baseline": {"latency_baseline_ms": {}, "socket_path": "/x"}},
        {"baseline_sha256": "0" * 64},
        {"measured": []},
        {"baseline": "not an object"},
    ],
    ids=[
        "unparseable",
        "not-an-object",
        "wrong-schema",
        "run-id-bool",
        "run-id-zero",
        "attempt-string",
        "short-sha",
        "config-in-baseline",
        "digest-mismatch",
        "measured-list",
        "baseline-string",
    ],
)
def test_a_malformed_attestation_is_a_finding_not_a_crash(tmp_path: Path, payload) -> None:
    """Every shape that is not an attestation renders RED -- never a crash that costs the table,
    and never a GREEN that a mangled artifact happened to satisfy. (Overrides are applied here,
    not at import, so this file still imports against a collector that has no attestation at all.)"""
    probe = attested_probe(tmp_path, attestation_dict(**payload) if isinstance(payload, dict) else payload)
    result = ratchet.row_baseline_attestation(probe, CORPUS)
    assert result.status == ratchet.RED
    assert result.value.strip()
    assert all(item.value for item in ratchet.collect(probe, CORPUS))


def test_two_attestation_flags_together_is_a_finding(tmp_path: Path) -> None:
    path = write_attestation(tmp_path, attestation_dict())
    assert ratchet.select_attestation(path, "bootstrap", None).problem is not None
    assert ratchet.select_attestation(None, "bootstrap", "unresolved").problem is not None
    assert ratchet.select_attestation(path, None, "unresolved").problem is not None


def test_an_empty_reason_still_reads_as_one(tmp_path: Path) -> None:
    assert ratchet.select_attestation(None, None, "  ").problem
    assert ratchet.select_attestation(None, "  ", None).bootstrap


def test_the_attestation_row_is_second_after_the_commit_row(tmp_path: Path) -> None:
    """Which commit, then what it is measured against, then the numbers."""
    names = [item.name for item in ratchet.collect(linux_probe(tmp_path), CORPUS)]
    assert names[:2] == ["commit provenance", "baseline attestation"]


def test_the_notes_state_the_boundary_and_the_missing_key(tmp_path: Path) -> None:
    notes = attestation_row(tmp_path).notes
    assert "diff-reviewable, not tamper-proof" in notes
    assert "cannot write to another run's artifacts" in notes


# --- bootstrap: before the first attest run on main, the base tip stands in --------------------


def merge_ref_repo(tmp_path: Path, monkeypatch, pr_corpus: dict | None = None) -> tuple[Path, tuple[str, str, str]]:
    """A repo shaped like GitHub's merge ref: base tip with the fixture, PR head that may edit it,
    and a two-parent merge of the two checked out. Returns (repo, (merge, base, pr_head))."""
    repo = tmp_path / "merge-repo"
    fixture = repo / ratchet.CORPUS_RELATIVE
    fixture.parent.mkdir(parents=True)

    def repo_git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e", *args],
            check=True,
            capture_output=True,
            text=True,
            env=_clean_git_env(),
        ).stdout.strip()

    repo_git("init", "-q", "-b", "base")
    fixture.write_text(json.dumps(CORPUS, indent=1), encoding="utf-8")
    repo_git("add", "-A")
    repo_git("commit", "-q", "-m", "base tip")
    base = repo_git("rev-parse", "HEAD")
    repo_git("checkout", "-q", "-b", "pr")
    fixture.write_text(json.dumps(pr_corpus if pr_corpus is not None else CORPUS, indent=2), encoding="utf-8")
    repo_git("add", "-A")
    repo_git("commit", "-q", "--allow-empty", "-m", "pr head")
    pr_head = repo_git("rev-parse", "HEAD")
    repo_git("checkout", "-q", "base")
    repo_git("merge", "-q", "--no-ff", "-m", "Merge pr into base", "pr")
    merge = repo_git("rev-parse", "HEAD")
    monkeypatch.setattr(ratchet, "ROOT", repo)
    return repo, (merge, base, pr_head)


def bootstrap_probe(tmp_path: Path, lineage: tuple[str, ...]) -> ratchet.Probe:
    fields = _attestation_fields(
        None, bootstrap="ratchet-attest.yml is not a registered workflow on main yet (HTTP 404)"
    )
    return commit_probe(
        tmp_path, head_sha=lineage[0], head_lineage=lineage, measured_sha=lineage[-1], pr_head_sha=lineage[-1], **fields
    )


def test_bootstrap_reads_the_base_tips_baseline_out_of_git(tmp_path: Path, monkeypatch) -> None:
    """Real git, real merge ref: the reformatted-but-unchanged fixture on the PR side is GREEN."""
    _, lineage = merge_ref_repo(tmp_path, monkeypatch)
    result = ratchet.row_baseline_attestation(bootstrap_probe(tmp_path, lineage), CORPUS)
    assert result.status == ratchet.GREEN
    assert "bootstrap" in result.value and "HTTP 404" in result.value
    assert f"unchanged from base `{lineage[1][:12]}`" in result.value
    assert result.method == ratchet.ATTESTATION_METHOD_BOOTSTRAP


def test_bootstrap_still_catches_a_hand_edit(tmp_path: Path, monkeypatch) -> None:
    """The very first PR -- the one adding the writer -- must not be the one PR that could edit
    the baseline unseen."""
    edited = hand_edited()
    _, lineage = merge_ref_repo(tmp_path, monkeypatch, edited)
    result = ratchet.row_baseline_attestation(bootstrap_probe(tmp_path, lineage), edited)
    assert result.status == ratchet.RED
    assert "baseline changed by hand; no CI attestation for these values" in result.value
    assert "`latency_baseline_ms.p50` 911.887 → 5000.0" in result.value
    assert f"base `{lineage[1][:12]}` by git" in result.value


def test_bootstrap_refuses_a_checkout_that_is_not_a_merge_ref(tmp_path: Path, monkeypatch) -> None:
    """A direct checkout's first parent is a commit on the PR's own branch, not main's tip.
    Comparing against it would let an edit two commits back pass as "unchanged"."""
    _, (merge, base, pr_head) = merge_ref_repo(tmp_path, monkeypatch)
    probe = bootstrap_probe(tmp_path, (pr_head, base))
    result = ratchet.row_baseline_attestation(probe, CORPUS)
    assert result.status == ratchet.RED
    assert "not a merge ref" in result.value
    assert ratchet.base_tip_of((pr_head, base)) is None
    assert ratchet.base_tip_of((merge, base, pr_head)) == base
    assert ratchet.base_tip_of(None) is None


def test_bootstrap_is_red_when_git_cannot_show_the_base_baseline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "ROOT", tmp_path / "not-a-repo")
    result = ratchet.row_baseline_attestation(bootstrap_probe(tmp_path, (MERGE_REF, MERGE_BASE, MERGE_HEAD)), CORPUS)
    assert result.status == ratchet.RED
    assert "git could not show" in result.value


def test_git_baseline_at_reports_unparseable_and_non_object_fixtures(tmp_path: Path, monkeypatch) -> None:
    for content in ("{not json", "[1, 2]"):
        monkeypatch.setattr(ratchet, "_git", lambda *args, content=content: content)
        view, problem = ratchet.git_baseline_at(MERGE_BASE)
        assert view is None and problem and MERGE_BASE[:12] in problem


def test_a_base_fixture_missing_a_baseline_field_is_not_a_reference(tmp_path: Path, monkeypatch) -> None:
    """Cursor, #767 round 2: the writer refuses to attest a checkout whose baseline lacks a field,
    and the reader refuses such an artifact; the git-read base must hold to the same shape, or a
    base tip missing `queries` plus a PR that also omits it would bootstrap GREEN."""
    partial = {key: value for key, value in CORPUS.items() if key != "queries"}
    monkeypatch.setattr(ratchet, "_git", lambda *args: json.dumps(partial))
    view, problem = ratchet.git_baseline_at(MERGE_BASE)
    assert view is None and problem and "lacks `queries`" in problem
    probe = bootstrap_probe(tmp_path, (MERGE_REF, MERGE_BASE, MERGE_HEAD))
    assert ratchet.row_baseline_attestation(probe, partial).status == ratchet.RED


# --- writing an attestation: main runs only ----------------------------------------------------


def attest_argv(tmp_path: Path, wheel: Path, **overrides) -> list[str]:
    values = {
        "--attest-out": str(tmp_path / "out" / "attestation.json"),
        "--main-sha": HEAD,
        "--run-id": "42",
        "--run-attempt": "1",
        **overrides,
    }
    argv = ["--wheel", str(wheel), "--signature-unavailable", "main runs do not pay for macOS"]
    for flag, value in values.items():
        if value is not None:
            argv += [flag, value]
    return argv


def pin_main_checkout(monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_head", lambda: HEAD)
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    monkeypatch.setattr(ratchet, "git_head_lineage", lambda: (HEAD, "5" * 40))


def test_a_main_run_writes_an_attestation_the_pr_side_reads_back(tmp_path: Path, capsys, monkeypatch) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    rc = ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD)))
    assert rc == 0, capsys.readouterr().err
    written = json.loads((tmp_path / "out" / "attestation.json").read_text(encoding="utf-8"))
    assert written["schema"] == ratchet.ATTESTATION_SCHEMA
    assert written["run_id"] == 42 and written["run_attempt"] == 1 and written["main_sha"] == HEAD
    assert written["workflow"] == ratchet.ATTEST_WORKFLOW
    assert written["baseline"] == ratchet.baseline_view(CORPUS)
    assert written["baseline_sha256"] == ratchet.baseline_digest(ratchet.baseline_view(CORPUS))
    assert written["measured"] == {}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", written["measured_at"])
    assert set(written["rows"]) == {item.name for item in ratchet.collect(linux_probe(tmp_path), CORPUS)}
    assert written["rows"]["provenance"]["status"] == ratchet.GREEN
    assert written["rows"]["signature_valid"]["measurement"] is None
    # ...and it round-trips through the reader the PR side uses.
    attestation, problem = ratchet.read_attestation(tmp_path / "out" / "attestation.json")
    assert problem is None and attestation is not None and attestation.run_id == 42


def test_the_signature_measurement_rides_in_the_attestation(tmp_path: Path, capsys, monkeypatch) -> None:
    """The numeric payload a margin history can be derived from -- the (c) seat reads this."""
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    report = write_report(tmp_path, {"status": "measured", "valid": 442, "invalid": 0, "keg": "brainlayer 1.5.13"})
    argv = attest_argv(tmp_path, make_wheel(tmp_path, HEAD))
    argv = [arg for arg in argv if arg not in ("--signature-unavailable", "main runs do not pay for macOS")]
    rc = ratchet.main(argv + ["--signature-report", str(report)])
    assert rc == 0, capsys.readouterr().err
    written = json.loads((tmp_path / "out" / "attestation.json").read_text(encoding="utf-8"))
    assert written["rows"]["signature_valid"]["measurement"] == {"valid": 442, "invalid": 0}


def test_a_main_run_refuses_to_attest_a_commit_it_does_not_have_checked_out(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    rc = ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD), **{"--main-sha": "6" * 40}))
    assert rc == 1
    assert not (tmp_path / "out" / "attestation.json").exists()
    assert "is not the checkout" in capsys.readouterr().err


def test_a_main_run_with_a_red_row_attests_nothing(tmp_path: Path, capsys, monkeypatch) -> None:
    """A finding comes first. The previous attestation stands until main is clean again, which is
    exactly the state the PR side should be comparing against."""
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    rc = ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, "7" * 40)))
    assert rc == 1
    assert not (tmp_path / "out" / "attestation.json").exists()
    assert "RED row does not attest" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["--attest-out", "--main-sha", "--run-id", "--run-attempt"])
def test_the_attest_flags_go_together(tmp_path: Path, capsys, monkeypatch, missing: str) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    rc = ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD), **{missing: None}))
    assert rc == 1
    assert not (tmp_path / "out" / "attestation.json").exists()
    assert "go together" in capsys.readouterr().err


def test_a_short_main_sha_is_refused(tmp_path: Path, capsys, monkeypatch) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    assert ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD), **{"--main-sha": "abc"})) == 1
    assert "not a 40-hex" in capsys.readouterr().err


def test_a_pr_run_never_attests(tmp_path: Path, capsys, monkeypatch) -> None:
    """No attest flags, no file: the ordinary PR invocation cannot produce an attestation by accident."""
    pin_main_checkout(monkeypatch)
    rc = ratchet.main(["--wheel", str(make_wheel(tmp_path, HEAD))])
    assert rc == 0
    assert not list(tmp_path.glob("**/attestation.json"))


def test_the_gate_no_longer_compares_against_a_number_the_pr_wrote(tmp_path: Path, capsys, monkeypatch) -> None:
    """Definition of done for ratchet (b), end to end through the CLI.

    On `3ee7c279` this test fails at the first `main(...)`: the collector had no way to be handed
    an attestation, so the same hand-edited fixture rendered an all-green table whose Notes column
    quoted the number the PR had just written. Here it is RED, and the job fails with it.
    """
    pin_main_checkout(monkeypatch)
    edited = tmp_path / "corpus.json"
    edited.write_text(json.dumps(hand_edited()), encoding="utf-8")
    monkeypatch.setattr(ratchet, "CORPUS", edited)
    attestation = write_attestation(tmp_path, attestation_dict(main_sha="5" * 40))
    argv = ["--wheel", str(make_wheel(tmp_path, HEAD)), "--measured-sha", HEAD, "--pr-head-sha", HEAD]
    rc = ratchet.main(argv + ["--attestation", str(attestation)])
    out, err = capsys.readouterr()
    assert rc == 1
    assert "baseline changed by hand; no CI attestation for these values" in out
    assert "::error title=Ratchet RED: baseline attestation::" in err
    # ...and the legitimate path, through the same CLI: main measured the value the PR moved to.
    measured = write_attestation(
        tmp_path, attestation_dict(main_sha="5" * 40, measured={"latency_baseline_ms.p50": 5000.0})
    )
    assert (
        ratchet.main(
            argv + ["--attestation", str(measured), "--retirement-report", str(retirement_receipt(tmp_path, HEAD))]
        )
        == 0
    )
    assert "moved to values measured by main" in capsys.readouterr().out


def test_main_reads_an_attestation_end_to_end(tmp_path: Path, capsys, monkeypatch) -> None:
    pin_main_checkout(monkeypatch)
    path = write_attestation(tmp_path, attestation_dict(main_sha="5" * 40))
    argv = ["--wheel", str(make_wheel(tmp_path, HEAD)), "--measured-sha", HEAD, "--pr-head-sha", HEAD]
    assert (
        ratchet.main(
            argv + ["--attestation", str(path), "--retirement-report", str(retirement_receipt(tmp_path, HEAD))]
        )
        == 0
    )
    assert "matches the main attestation" in capsys.readouterr().out
    assert ratchet.main(argv + ["--attestation-unresolved", "artifact expired"]) == 1
    assert "artifact expired" in capsys.readouterr().err


# --- the reader, on its own: slice 1's contract, kept ------------------------------------------


def test_the_reader_round_trips_what_the_writer_publishes(tmp_path: Path) -> None:
    attestation, problem = ratchet.read_attestation(write_attestation(tmp_path, attestation_dict()))
    assert problem is None and attestation is not None
    assert attestation.run_id == MAIN_RUN and attestation.main_sha == MERGE_BASE
    assert attestation.baseline == ratchet.baseline_view(CORPUS)
    assert attestation.digest == ratchet.baseline_digest(ratchet.baseline_view(CORPUS))
    assert attestation.measured == {}


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        {"schema": 2},
        {"run_id": True},
        {"run_id": 0},
        {"run_attempt": "1"},
        {"main_sha": "abc"},
        {"baseline": {"latency_baseline_ms": {}, "socket_path": "/x"}},
        {"baseline_sha256": "0" * 64},
        {"measured": []},
        {"baseline": "not an object"},
    ],
    ids=[
        "unparseable",
        "not-an-object",
        "wrong-schema",
        "run-id-bool",
        "run-id-zero",
        "attempt-string",
        "short-sha",
        "config-in-baseline",
        "digest-mismatch",
        "measured-list",
        "baseline-string",
    ],
)
def test_the_reader_refuses_every_shape_that_is_not_an_attestation(tmp_path: Path, payload) -> None:
    """A reason, never a crash and never a pass: the consumer row (next slice) renders these RED."""
    path = write_attestation(tmp_path, attestation_dict(**payload) if isinstance(payload, dict) else payload)
    attestation, problem = ratchet.read_attestation(path)
    assert attestation is None and problem and problem.strip()


def test_a_promised_attestation_that_is_missing_has_a_reason(tmp_path: Path) -> None:
    attestation, problem = ratchet.read_attestation(tmp_path / "nowhere.json")
    assert attestation is None and "not a file" in problem


def test_a_reformatted_baseline_has_the_same_digest() -> None:
    """Key order and whitespace are not values. The digest is over canonical JSON."""
    shuffled = {key: CORPUS[key] for key in reversed(list(CORPUS))}
    shuffled["thresholds"] = {key: CORPUS["thresholds"][key] for key in reversed(list(CORPUS["thresholds"]))}
    assert ratchet.baseline_digest(ratchet.baseline_view(shuffled)) == ratchet.baseline_digest(
        ratchet.baseline_view(CORPUS)
    )


def test_baseline_changes_name_every_moved_removed_and_added_path() -> None:
    before = ratchet.baseline_view(CORPUS)
    after = json.loads(json.dumps(before))
    after["latency_baseline_ms"]["p50"] = 5000.0
    del after["thresholds"]["cpu_percent"]
    after["thresholds"]["new_knob"] = 1
    after["queries"] = ["something else"]
    changed = ratchet.baseline_changes(before, after)
    assert (("latency_baseline_ms", "p50"), 911.887, 5000.0) in changed
    assert (("thresholds", "cpu_percent"), 30, None) in changed
    assert (("thresholds", "new_knob"), None, 1) in changed
    assert [path for path, _, _ in changed if path == ("queries",)] == [("queries",)]
    assert ratchet.baseline_changes(before, before) == []


# --- ratchet.yml: the fetch step, EXECUTED against a stubbed `gh` ------------------------------
#
# String-presence assertions on the YAML pin what the step says; these pin what it does. The real
# `run:` block is executed under the machine's bash (3.2 on macOS, the version the workflow's own
# comments care about) with a `gh` stub on PATH that serves fixture API pages and artifacts, a
# `sleep` stub so the retry loops cost nothing, and the real `jq` -- Cursor, #767 round 1.

FETCH_STEP = "Fetch the baseline attestation from main"
RUN_SHA = "5" * 40


def api_run(run_id: int, conclusion: str, event: str = "push", sha: str = RUN_SHA) -> dict:
    return {"id": run_id, "event": event, "conclusion": conclusion, "head_sha": sha, "head_branch": "main"}


def gh_stub(bin_dir: Path, stub_dir: Path) -> None:
    """`gh api --paginate …` prints the fixture pages (concatenated objects, the way --paginate
    does); `gh run download … -D <dir>` copies the fixture artifact there. Files in `stub_dir`
    switch the failure modes on."""
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(
        "#!/bin/bash\n"
        'case "$1 $2" in\n'
        '  "api --paginate")\n'
        '    if [ -f "$STUB_DIR/api.404" ]; then echo "gh: Not Found (HTTP 404)" >&2; exit 1; fi\n'
        '    cat "$STUB_DIR/pages.json";;\n'
        '  "run download")\n'
        '    if [ -f "$STUB_DIR/download.fail" ]; then echo "no valid artifacts found to download" >&2; exit 1; fi\n'
        '    dir=""; while [ $# -gt 0 ]; do if [ "$1" = "-D" ]; then dir="$2"; fi; shift; done\n'
        '    mkdir -p "$dir"\n'
        '    if [ -f "$STUB_DIR/artifact.json" ]; then cp "$STUB_DIR/artifact.json" "$dir/attestation.json"; fi;;\n'
        '  *) echo "gh stub: unexpected $*" >&2; exit 99;;\n'
        "esac\n",
        encoding="utf-8",
    )
    (bin_dir / "sleep").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    for name in ("gh", "sleep"):
        (bin_dir / name).chmod(0o755)


def run_fetch_step(
    tmp_path: Path, pages: list[list[dict]] | str | None, artifact: str | None, **modes
) -> tuple[int, list[str], str]:
    """Execute the real step. Returns (rc, hand-off args, combined output). `pages` as a str is
    served verbatim as the listing body -- for the garbage-with-HTTP-200 cases."""
    stub_dir, bin_dir, runner_temp = tmp_path / "stub", tmp_path / "bin", tmp_path / "rt"
    tmp_path.mkdir(parents=True, exist_ok=True)
    stub_dir.mkdir()
    runner_temp.mkdir()
    gh_stub(bin_dir, stub_dir)
    if isinstance(pages, str):
        (stub_dir / "pages.json").write_text(pages, encoding="utf-8")
    elif pages is not None:
        total = sum(len(page) for page in pages)
        (stub_dir / "pages.json").write_text(
            "".join(json.dumps({"total_count": total, "workflow_runs": page}) for page in pages), encoding="utf-8"
        )
    if artifact is not None:
        (stub_dir / "artifact.json").write_text(artifact, encoding="utf-8")
    for mode, on in modes.items():
        if on:
            (stub_dir / mode).write_text("", encoding="utf-8")
    env = {
        **_clean_git_env(),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "REPO": "EtanHey/brainlayer",
        "GH_TOKEN": "stub",
        "STUB_DIR": str(stub_dir),
    }
    # check=False on purpose: the exit code is one of the things under test.
    result = subprocess.run(
        ["bash", "-c", workflow_steps()[FETCH_STEP]["run"]],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    args_path = runner_temp / "attestation-args.txt"
    args = args_path.read_text(encoding="utf-8").splitlines() if args_path.is_file() else []
    return result.returncode, args, result.stdout + result.stderr


def good_artifact(run_id: int = 300, sha: str = RUN_SHA) -> str:
    return json.dumps(attestation_dict(run_id=run_id, main_sha=sha))


NEWEST_SUCCESS_ON_PAGE_TWO = [
    [api_run(302, "failure"), api_run(301, "cancelled"), api_run(299, "success", event="pull_request")],
    [api_run(300, "success"), api_run(200, "success", sha="6" * 40)],
]


def test_the_fetch_step_takes_the_newest_success_across_every_page(tmp_path: Path) -> None:
    rc, args, out = run_fetch_step(tmp_path, NEWEST_SUCCESS_ON_PAGE_TWO, good_artifact())
    assert rc == 0, out
    assert args == ["--attestation", str(tmp_path / "rt" / "attestation" / "attestation.json")]
    assert "::notice title=Baseline attestation::attested — run 300 on main " + RUN_SHA in out
    assert "never read" not in out  # the notice names the run, not a stale initial reason


def test_the_fetch_step_binds_the_artifact_to_the_run_the_api_named(tmp_path: Path) -> None:
    rc, args, out = run_fetch_step(tmp_path, NEWEST_SUCCESS_ON_PAGE_TWO, good_artifact(run_id=999))
    assert rc == 0, out
    assert args[0] == "--attestation-unresolved" and "not that run's attestation" in args[1]
    assert "run 999" in args[1] and "run 300" in args[1]
    rc, args, _ = run_fetch_step(tmp_path / "sha", NEWEST_SUCCESS_ON_PAGE_TWO, good_artifact(sha="7" * 40))
    assert args[0] == "--attestation-unresolved" and "7" * 40 in args[1]


def test_a_corrupt_artifact_is_handed_over_as_unresolved_not_a_dead_step(tmp_path: Path) -> None:
    """The lead's must-answer. `jq` on `{not json` exits non-zero; under `set -e` an unprotected read
    killed the step before the hand-off was written, so the row never rendered its promised
    RED-with-reason and Collect died on a missing args file instead."""
    for corrupt in ("{not json", "", "[]", '{"run_id": "x"}'):
        rc, args, out = run_fetch_step(tmp_path / str(len(corrupt)), NEWEST_SUCCESS_ON_PAGE_TWO, corrupt)
        assert rc == 0, out
        assert args and args[0] == "--attestation-unresolved", (corrupt, args, out)
        assert "run 300" in args[1]
    assert "not that run's attestation" in args[1] or "could not be read" in args[1]


@pytest.mark.parametrize(
    "listing",
    ["{not json", "<html><body>502</body></html>", '{"total_count": 3, "workflow_runs": [{"id": 30', ""],
    ids=["not-json", "html", "truncated-page", "empty"],
)
def test_a_corrupt_run_listing_is_handed_over_as_unresolved_not_a_dead_step(tmp_path: Path, listing: str) -> None:
    """Cursor, #767 round 2: the same class as the artifact read, one layer up. A 200 from `gh api`
    whose body is not JSON made the listing `jq` exit non-zero, and under `set -e` the step died
    before any hand-off was written. Now it is one failed attempt; three of them are `unresolved`."""
    rc, args, out = run_fetch_step(tmp_path, listing, None)
    assert rc == 0, out
    assert args and args[0] == "--attestation-unresolved", (listing, args, out)
    assert "could not be read as JSON" in args[1] and "3 attempt(s)" in args[1]
    assert "bootstrap" not in out  # garbage is never a reason to fall back to the base commit


def test_an_artifact_with_no_attestation_file_is_unresolved(tmp_path: Path) -> None:
    rc, args, _ = run_fetch_step(tmp_path, NEWEST_SUCCESS_ON_PAGE_TWO, None)
    assert rc == 0 and args[0] == "--attestation-unresolved" and "no attestation file" in args[1]


def test_an_expired_artifact_is_unresolved_and_says_how_to_refresh(tmp_path: Path) -> None:
    rc, args, out = run_fetch_step(tmp_path, NEWEST_SUCCESS_ON_PAGE_TWO, good_artifact(), **{"download.fail": True})
    assert rc == 0, out
    assert args[0] == "--attestation-unresolved" and "workflow_dispatch" in args[1] and "3 attempt(s)" in args[1]


def test_no_registered_workflow_is_bootstrap(tmp_path: Path) -> None:
    rc, args, _ = run_fetch_step(tmp_path, None, None, **{"api.404": True})
    assert rc == 0 and args[0] == "--attestation-bootstrap" and "HTTP 404" in args[1]


def test_runs_that_never_succeeded_are_bootstrap_with_the_count(tmp_path: Path) -> None:
    pages = [[api_run(302, "failure"), api_run(301, "cancelled")], [api_run(299, "success", event="pull_request")]]
    rc, args, _ = run_fetch_step(tmp_path, pages, None)
    assert rc == 0 and args[0] == "--attestation-bootstrap" and "3 run(s) on main and no successful" in args[1]


def run_collect_step(tmp_path: Path, attestation_args: str | None) -> tuple[int, str]:
    runner_temp = tmp_path / "rt"
    runner_temp.mkdir(parents=True)
    (runner_temp / "commit-args.txt").write_text(f"--measured-sha\n{HEAD}\n--pr-head-sha\n{HEAD}\n", encoding="utf-8")
    (runner_temp / "signature-args.txt").write_text("--signature-unavailable\nstub\n", encoding="utf-8")
    if attestation_args is not None:
        (runner_temp / "attestation-args.txt").write_text(attestation_args, encoding="utf-8")
    env = {**_clean_git_env(), "RUNNER_TEMP": str(runner_temp), "GITHUB_OUTPUT": str(runner_temp / "out.txt")}
    result = subprocess.run(
        ["bash", "-c", workflow_steps()["Collect ratchet rows"]["run"]],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        cwd=tmp_path,
        check=False,  # the non-zero exit IS the assertion
    )
    return result.returncode, result.stdout + result.stderr


def test_collect_fails_before_rendering_when_the_attestation_hand_off_is_missing_or_empty(tmp_path: Path) -> None:
    """A missing file must fail loudly; an empty one must refuse with the named reason. Neither may
    reach the collector, which with no attestation flags would render `n/a — not a pull-request
    run`: a false green on a PR."""
    rc, out = run_collect_step(tmp_path / "missing", None)
    assert rc != 0 and "attestation-args.txt" in out
    rc, out = run_collect_step(tmp_path / "empty", "")
    assert rc != 0 and "baseline was never checked" in out
    assert not (tmp_path / "empty" / "rt" / "ratchet.md").exists()


# --- ratchet.yml: the read side ---------------------------------------------------------------


def test_the_table_job_may_read_main_runs_and_never_write_them() -> None:
    permissions = workflow_document()["permissions"]
    assert permissions["actions"] == "read"
    assert permissions["contents"] == "read"
    assert "write" not in {permissions["actions"], permissions["contents"]}


def test_the_attestation_is_fetched_from_the_api_and_bound_to_its_run() -> None:
    """The reference has to come from a main run's artifact, and the artifact has to be THAT
    run's: the API names a run id and a main sha, and the file has to say the same two things."""
    step = workflow_steps()["Fetch the baseline attestation from main"]
    run = step["run"]
    assert step["if"] == "${{ !cancelled() }}"
    assert "actions/workflows/ratchet-attest.yml/runs?branch=main" in run
    assert 'select((.event == "push" or .event == "workflow_dispatch") and .conclusion == "success")' in run
    assert "gh run download" in run and "-n ratchet-attestation" in run
    assert '"$got_run" == "$run_id" && "$got_sha" == "$run_sha"' in run
    # No input from the checkout: the only files it reads are under $RUNNER_TEMP.
    for reader in ("cat src/", "cat scripts/", "bash scripts/", "python scripts/", "source ", "tests/fixtures"):
        assert reader not in run


def test_the_collector_is_handed_exactly_one_attestation_flag() -> None:
    run = workflow_steps()["Fetch the baseline attestation from main"]["run"]
    assert run.count("--attestation ") == 1
    assert run.count("--attestation-bootstrap") == 1
    assert run.count("--attestation-unresolved") == 1
    assert 'case "$state" in' in run


def test_bootstrap_is_only_the_state_with_no_successful_main_run() -> None:
    """Once one success exists, an expired artifact is unresolved (RED), never a fall-back."""
    run = workflow_steps()["Fetch the baseline attestation from main"]["run"]
    assert "state=bootstrap" in run
    assert "HTTP 404" in run and "no successful push/dispatch run yet" in run
    # The download loop starts from `unresolved` and only an exact match promotes it.
    download = run.split("gh run download", 1)[1]
    assert "state=bootstrap" not in download
    assert "state=attested" in download
    assert "an expired artifact is refreshed by a workflow_dispatch" in run


def test_the_attestation_read_is_retried_before_it_is_called_unresolved() -> None:
    run = workflow_steps()["Fetch the baseline attestation from main"]["run"]
    assert run.count("for attempt in 1 2 3") == 2
    assert 'if gh api --paginate "repos/${REPO}/actions/workflows/ratchet-attest.yml/runs' in run
    assert 'if gh run download "$run_id"' in run


def test_bootstrap_is_declared_over_every_page_of_runs_not_the_first() -> None:
    """One page of 30 newer failed or cancelled runs would hide an older success and turn an
    established attestation into a false bootstrap -- the fall-back this row must never take
    (Macroscope, #767). The listing is paginated, landed in a file, and slurped whole."""
    run = workflow_steps()["Fetch the baseline attestation from main"]["run"]
    listing = run.split("gh run download", 1)[0]
    assert "gh api --paginate" in listing and "per_page=100" in listing
    assert "jq -rs '[.[].workflow_runs[] | select(" in listing
    assert "jq -rs '[.[].workflow_runs[]] | length'" in listing
    assert ".total_count" not in listing  # a per-page field, wrong once pages are slurped


def test_the_attestation_args_reach_the_collector_and_survive_bash_3() -> None:
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert '"${ATTESTATION_ARGS[@]}"' in collect
    assert "while IFS= read -r attestation_arg" in collect
    assert "mapfile" not in workflow_code()


def test_an_empty_attestation_hand_off_fails_instead_of_claiming_the_baseline_was_never_checked() -> None:
    collect = workflow_steps()["Collect ratchet rows"]["run"]
    assert "${#ATTESTATION_ARGS[@]} -eq 0" in collect
    assert "baseline was never checked" in collect
    assert "${ATTESTATION_ARGS[@]+" not in collect


# --- ratchet-attest.yml: the only writer ------------------------------------------------------


def test_the_writer_runs_on_main_pushes_and_a_no_input_dispatch_only() -> None:
    trigger = attest_workflow_document()[True]
    assert trigger["push"] == {"branches": ["main"]}
    assert "workflow_dispatch" in trigger and not trigger["workflow_dispatch"]
    assert "pull_request" not in trigger
    assert attest_workflow_document()["jobs"]["attest"]["if"] == "${{ github.ref == 'refs/heads/main' }}"


def test_the_writer_holds_only_read_on_contents() -> None:
    assert attest_workflow_document()["permissions"] == {"contents": "read"}


def test_the_writer_is_never_cancelled_in_progress() -> None:
    """A cancelled attest run is a main sha with no attestation."""
    concurrency = attest_workflow_document()["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    assert "${{ github.sha }}" in concurrency["group"]


def test_the_writer_stamps_and_collects_exactly_like_a_pr_run() -> None:
    """`provenance` on main has to be the same measurement it is on a PR."""
    assert (
        attest_workflow_steps()["Stamp build sha and build the wheel"]["run"]
        == (workflow_steps()["Stamp build sha and build the wheel"]["run"])
    )
    step = attest_workflow_steps()["Collect ratchet rows and write the attestation"]
    assert step["env"]["MAIN_SHA"] == "${{ github.sha }}"
    assert step["env"]["RUN_ID"] == "${{ github.run_id }}"
    assert step["env"]["RUN_ATTEMPT"] == "${{ github.run_attempt }}"
    run = step["run"]
    assert "--wheel-glob 'dist/*.whl'" in run
    assert '--attest-out "${RUNNER_TEMP}/attestation.json"' in run
    assert '--main-sha "$MAIN_SHA"' in run and '--run-id "$RUN_ID"' in run and '--run-attempt "$RUN_ATTEMPT"' in run
    assert "--signature-unavailable" in run
    # No `|| rc=$?` here: on main a failing collector must fail the job, so the sha is loudly unattested.
    assert "|| rc=" not in run and "set -euo pipefail" in run


def test_the_writer_publishes_the_artifact_the_reader_downloads() -> None:
    upload = attest_workflow_steps()["Publish the attestation"]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["name"] == ratchet.ATTESTATION_ARTIFACT
    assert upload["with"]["path"] == "${{ runner.temp }}/attestation.json"
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["retention-days"] == 90
    assert "if" not in upload  # publish on success only: a failed collector attests nothing
    assert "always()" not in attest_workflow_code()


def test_the_writer_never_persists_its_token_nor_writes_scratch_into_the_checkout() -> None:
    checkout = [
        step
        for step in attest_workflow_document()["jobs"]["attest"]["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout")
    ]
    assert len(checkout) == 1 and checkout[0]["with"]["persist-credentials"] is False
    allowed = {"src/brainlayer/_build.py", "/dev/null"}
    for name, step in attest_workflow_steps().items():
        for raw in re.findall(r">>?\s*(\S+)", step.get("run", "")):
            target = raw.strip('";')
            looks_like_a_path = re.fullmatch(r"[A-Za-z0-9_./-]+", target) and ("/" in target or "." in target)
            if not looks_like_a_path or target.startswith("$") or target in allowed:
                continue
            assert target.startswith("/"), f"attest :: {name} writes `{target}` into the checkout"


def test_the_workflow_path_the_reader_queries_is_the_writer() -> None:
    """One constant, three places: the collector's notes, the reader's API path, the file on disk."""
    assert ATTEST_WORKFLOW.name == Path(ratchet.ATTEST_WORKFLOW).name
    assert Path(ratchet.ATTEST_WORKFLOW).name in workflow_steps()["Fetch the baseline attestation from main"]["run"]


def test_a_removed_null_leaf_is_still_a_change() -> None:
    """`.get()` cannot tell a null value from an absent path; membership can (Macroscope, #766)."""
    assert ratchet.baseline_changes({"thresholds": {"cpu_percent": None}}, {"thresholds": {}}) == [
        (("thresholds", "cpu_percent"), None, None)
    ]
    assert ratchet.baseline_changes({"thresholds": {}}, {"thresholds": {"cpu_percent": None}}) == [
        (("thresholds", "cpu_percent"), None, None)
    ]
    assert ratchet.baseline_changes({"thresholds": {"cpu_percent": None}}, {"thresholds": {"cpu_percent": None}}) == []


def test_the_reader_refuses_an_attestation_that_does_not_cover_every_baseline_field(tmp_path: Path) -> None:
    partial = {"queries": CORPUS["queries"], "thresholds": CORPUS["thresholds"]}
    payload = attestation_dict(baseline=partial, baseline_sha256=ratchet.baseline_digest(partial))
    attestation, problem = ratchet.read_attestation(write_attestation(tmp_path, payload))
    assert attestation is None and "exactly the baseline fields" in problem


@pytest.mark.parametrize("flag, value", [("--run-id", "0"), ("--run-id", "-4"), ("--run-attempt", "0")])
def test_the_writer_refuses_run_numbers_the_reader_would_reject(
    tmp_path: Path, capsys, monkeypatch, flag, value
) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    assert ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD), **{flag: value})) == 1
    assert not (tmp_path / "out" / "attestation.json").exists()
    assert "not positive integers" in capsys.readouterr().err


def test_the_writer_refuses_a_checkout_whose_baseline_lacks_a_field(tmp_path: Path, capsys, monkeypatch) -> None:
    pin_main_checkout(monkeypatch)
    (tmp_path / "out").mkdir()
    partial = {key: value for key, value in CORPUS.items() if key != "queries"}
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(partial), encoding="utf-8")
    monkeypatch.setattr(ratchet, "CORPUS", corpus)
    assert ratchet.main(attest_argv(tmp_path, make_wheel(tmp_path, HEAD))) == 1
    assert not (tmp_path / "out" / "attestation.json").exists()
    assert "lacks `queries`" in capsys.readouterr().err


def test_a_dotted_key_cannot_alias_a_nested_path_in_the_flattener() -> None:
    """Macroscope High on #767: with dotted-string paths `{"a": {"b": 1}}` and `{"a.b": 1}` flattened
    to the same key, so a colliding dotted key could make a real change vanish from the diff. Paths
    are tuples; the dotted form is only how a change is printed."""
    nested = {"latency_baseline_ms": {"captured_under": "active_sprint_load"}}
    aliased = {"latency_baseline_ms": {"captured_under": {"x": 1}, "captured_under.x": 1}}
    paths = {path for path, _, _ in ratchet.baseline_changes(nested, aliased)}
    assert ("latency_baseline_ms", "captured_under") in paths
    assert ("latency_baseline_ms", "captured_under.x") in paths
    assert ratchet.flatten_baseline({"a": {"b": 1}}) != ratchet.flatten_baseline({"a.b": 1})
    assert ratchet.dotted(("a", "b.c")) == "a.b.c"  # printing is lossy on purpose; comparing is not


# --- ratchet (c): the Notes show the margin a row applies, measured or `unmeasured` -------------


GREEN_MAIN_P50_MS = [185.0, 210.0, 214.6, 98.382, 291.416, 293.901, 281.4]
GREEN_MAIN_P95_MS = [1920.0, 1924.0, 1895.1, 1808.074, 2242.013, 1946.418, 2084.9]


def attestation(index: int, **measured) -> dict:
    return {
        "schema": 1,
        "run_id": 1000 + index,
        "run_attempt": 1,
        "main_sha": f"{index:040x}",
        "measured_at": f"2026-09-0{1 + index % 5}T12:00:00Z",
        "workflow": ".github/workflows/ratchet-attest.yml",
        "measured": measured,
    }


def real_history() -> tuple[dict, ...]:
    return tuple(
        attestation(
            index,
            **{"latency_baseline_ms.p50": p50, "latency_baseline_ms.p95": p95, "idle_cpu_pct.daemon": 4.0 + index / 10},
        )
        for index, (p50, p95) in enumerate(zip(GREEN_MAIN_P50_MS, GREEN_MAIN_P95_MS, strict=True))
    )


def search_latency_measurement(tmp_path: Path, **overrides) -> ratchet.SearchLatencyMeasurement:
    base = {
        "p50_ms": 300.0,
        "p95_ms": 2000.0,
        "socket_path": str(tmp_path / "brainbar.sock"),
        "binary_path": str(ratchet.BRAINBAR_DAEMON_BINARY),
        "app_version": "1.5.9",
        "git_commit": "c" * 40,
        "hostname": CORPUS["latency_baseline_ms"]["hostname"],
        "os_name": CORPUS["machine_target"]["os"],
        "architecture": CORPUS["machine_target"]["architecture"],
        "measured_at": NOW.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample_count": len(CORPUS["queries"]),
    }
    return ratchet.SearchLatencyMeasurement(**{**base, **overrides})


def detect_latency(probe: ratchet.Probe, corpus: dict = CORPUS) -> ratchet.SearchLatencySelection:
    return ratchet.detect_search_latency(
        corpus, probe.os_name, probe.architecture, probe.hostname, probe.socket_path, probe.db_path
    )


def mock_search(monkeypatch, text: str, hybrid: bool = True) -> list[dict]:
    monkeypatch.setattr(ratchet, "brainbar_bundle_identity", lambda _path: ("1.5.9", "c" * 40))
    mode = "hybrid" if hybrid else "fallback"
    response = {"content": [{"type": "text", "text": text}], "structuredContent": {"search_mode": mode}}
    calls = []
    c = SimpleNamespace(initialize=lambda: None, call=lambda _, a: calls.append(a) or response, close=lambda: None)
    monkeypatch.setattr(sprint_gate, "MCPClient", lambda *_args: c)
    return calls


def test_a_slow_controlled_search_measurement_renders_red(tmp_path: Path) -> None:
    measurement = search_latency_measurement(tmp_path, p50_ms=5000.0, p95_ms=5000.0)
    probe = mac_probe(tmp_path, attestations=real_history(), search_latency=measurement)
    result = ratchet.row_search_latency(probe, CORPUS)
    assert result.status == ratchet.RED and "exceeds" in result.value


def test_a_fast_search_measurement_renders_green_against_the_attested_band(tmp_path: Path) -> None:
    probe = mac_probe(tmp_path, attestations=real_history(), search_latency=search_latency_measurement(tmp_path))
    result = ratchet.row_search_latency(probe, CORPUS)
    assert result.status == ratchet.GREEN and result.value == "p50 300.000 ms / p95 2000.000 ms"


def test_search_latency_rejects_mismatched_served_provenance(tmp_path: Path) -> None:
    measurement = search_latency_measurement(tmp_path, binary_path="/tmp/not-the-served-brainbar")
    probe = mac_probe(tmp_path, attestations=real_history(), search_latency=measurement)
    result = ratchet.row_search_latency(probe, CORPUS)
    assert result.status == ratchet.RED and "provenance mismatch: served binary" in result.value
    payload = ratchet.attestation_payload([result], probe, CORPUS, HEAD, 42, 1, NOW)
    assert payload["measured"] == {} and payload["rows"]["search p50/p95"]["measurement"] is None


def test_an_unmeasured_band_keeps_the_real_sample_for_future_attestations(tmp_path: Path) -> None:
    probe = mac_probe(tmp_path, attestations=real_history()[:4], search_latency=search_latency_measurement(tmp_path))
    rows = ratchet.collect(probe, CORPUS)
    assert row(rows, "search p50/p95").status == ratchet.NA
    payload = ratchet.attestation_payload(rows, probe, CORPUS, HEAD, 42, 1, NOW)
    assert payload["measured"] == {
        "latency_baseline_ms.p50": 300.0,
        "latency_baseline_ms.p95": 2000.0,
    }
    search_row = payload["rows"]["search p50/p95"]
    assert search_row["measurement"]["sample_count"] == len(CORPUS["queries"])
    assert search_row["measurement"]["provenance"]["socket_path"] == str(tmp_path / "brainbar.sock")


def test_collector_is_not_attempted_before_the_machine_capabilities_pass(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "collect_search_latency", lambda *_args: pytest.fail("collector ran"))
    probe = linux_probe(tmp_path)
    assert detect_latency(probe) == ratchet.SearchLatencySelection()


def test_a_stale_socket_with_no_owner_is_an_honest_capability_gap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(ratchet.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 1, "", ""))
    probe = mac_probe(tmp_path)
    selection = detect_latency(probe)
    result = ratchet.row_search_latency(replace(probe, search_latency_unavailable=selection.unavailable), CORPUS)
    assert result.status == ratchet.NA and "no process owns the socket" in result.value


def test_post_sweep_owner_loss_becomes_a_collector_problem(tmp_path: Path, monkeypatch) -> None:
    owners = Mock(side_effect=[(1, ratchet.BRAINBAR_DAEMON_BINARY), ProcessLookupError("owner disappeared")])
    monkeypatch.setattr(ratchet, "socket_owner_binary", owners)
    calls = mock_search(monkeypatch, '## Search results for "q" - 1 of 1 shown\n### 1. hit')
    probe = mac_probe(tmp_path)
    selection = detect_latency(probe, {**CORPUS, "queries": ["q", "q"]})
    assert [call["query"].strip() for call in calls] == ["q", "q"] and calls[0]["query"] != calls[1]["query"]
    probe.socket_path.unlink()
    result = ratchet.row_search_latency(replace(probe, search_latency_problem=selection.problem), CORPUS)
    assert result.status == ratchet.RED and "ProcessLookupError: owner disappeared" in result.value


def test_lsof_failure_is_a_collector_error_not_an_absent_owner(monkeypatch) -> None:
    monkeypatch.setattr(ratchet.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        ratchet.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 2, "", "denied")
    )
    with pytest.raises(RuntimeError, match="lsof failed"):
        ratchet.socket_owner_binary(Path("/tmp/brainbar.sock"))


def test_a_compact_hybrid_answer_is_measured_not_reported_empty(tmp_path: Path, monkeypatch) -> None:
    # #1069: BrainBar renders hybrid answers in compact form; the old header regex saw no rows.
    monkeypatch.setattr(ratchet, "socket_owner_binary", lambda _path: (1, ratchet.BRAINBAR_DAEMON_BINARY))
    legend = "ID|score|project(blank=your filter)|date|source; S=summary P=preview"
    mock_search(monkeypatch, f'## "q" 1/12\n{legend}\n- ID: rt-1|0.8700||2026-11-04|a.jsonl\nP: hit')
    selection = detect_latency(mac_probe(tmp_path), {**CORPUS, "queries": ["q"]})
    assert selection.problem is None and selection.measurement.sample_count == 1


def test_fallback_and_empty_search_responses_become_collector_problems(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "socket_owner_binary", lambda _path: (1, ratchet.BRAINBAR_DAEMON_BINARY))
    mock_search(monkeypatch, '## Search results for "q" - 1 of 1 shown\n### 1. local hit', hybrid=False)
    fallback = detect_latency(mac_probe(tmp_path), {**CORPUS, "queries": ["q"]})
    assert fallback.problem and "hybrid helper" in fallback.problem
    mock_search(monkeypatch, '## Search results for "q" - 0 of 0 shown')
    empty = detect_latency(mac_probe(tmp_path), {**CORPUS, "queries": ["q"]})
    assert empty.problem and "brain_search returned no results" in empty.problem


def write_attestations(root: Path, documents: tuple[dict, ...]) -> Path:
    for document in documents:
        run_dir = root / str(document["run_id"])
        run_dir.mkdir(parents=True)
        (run_dir / "attestation.json").write_text(json.dumps(document), encoding="utf-8")
    return root


def test_search_latency_notes_say_the_margin_is_unmeasured_when_no_store_was_handed_over(tmp_path: Path) -> None:
    result = row(ratchet.collect(linux_probe(tmp_path), CORPUS), "search p50/p95")
    assert result.status == ratchet.NA
    assert "Margin p50: margin unmeasured — 0 of the 5 attested green main runs" in result.notes
    assert "Margin p95: margin unmeasured — 0 of the 5 attested green main runs" in result.notes
    # The flat 10% is gone from the table as well as the gate: no limit is printed that nobody measured.
    assert "limit" not in result.notes and "10%" not in result.notes
    assert str(CORPUS["latency_baseline_ms"]["p50"]) not in result.notes


def test_search_latency_notes_show_the_measured_band_and_every_input_to_it(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, attestations=real_history())
    notes = row(ratchet.collect(probe, CORPUS), "search p50/p95").notes
    assert "Margin p50: limit 463.7 ms = mean 225.0 ms + k 3.36 × σ 71.1 ms (n=7 attested green main runs" in notes
    assert "Margin p95: limit 2457.5 ms" in notes
    assert "one-sided 99% prediction limit" in notes
    assert "Not measured by this run." in notes  # the band is a limit, not a value this runner produced


def test_idle_cpu_notes_keep_the_ceiling_and_add_the_band_per_process(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, attestations=real_history())
    notes = row(ratchet.collect(probe, CORPUS), "idle CPU").notes
    assert notes.startswith("Ceiling: average CPU < 30% over a 60 s window")
    assert "Margin daemon: limit" in notes and "n=7 attested green main runs" in notes
    assert "Margin helper: margin unmeasured — 0 of the 5" in notes
    assert "Margin watcher: margin unmeasured — 0 of the 5" in notes


def test_an_unreadable_store_turns_the_margin_rows_red_not_na(tmp_path: Path) -> None:
    probe = linux_probe(tmp_path, attestations_problem="attestations root `/x` is neither a file nor a directory")
    rows = ratchet.collect(probe, CORPUS)
    for name in ("search p50/p95", "idle CPU"):
        result = row(rows, name)
        assert result.status == ratchet.RED
        assert result.value.startswith("attestations root `/x`")
    # Rows that apply no margin are untouched by it.
    assert row(rows, "mapped bytes").status == ratchet.NA


def test_main_reads_attested_runs_from_the_directory_it_is_handed(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    root = write_attestations(tmp_path / "attestations", real_history())
    assert ratchet.main(["--attestations", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Margin p50: limit 463.7 ms" in out


def test_main_exits_one_when_the_attestation_path_cannot_be_read(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    assert ratchet.main(["--attestations", str(tmp_path / "absent")]) == 1
    err = capsys.readouterr().err
    assert "::error title=Ratchet RED: search p50/p95::" in err
    assert "::error title=Ratchet RED: idle CPU::" in err


def test_main_without_attestations_renders_unmeasured_and_stays_green(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    assert ratchet.main([]) == 0
    assert "margin unmeasured — 0 of the 5 attested green main runs" in capsys.readouterr().out


def test_a_malformed_measured_value_in_the_store_turns_the_margin_rows_red_not_a_crash(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    # Reviewer finding (Macroscope, #765): a bad `measured` value used to surface inside margin_notes
    # and abort the whole table. Validation at load makes it an attestation problem, rendered RED.
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    documents = list(real_history())
    documents[3]["measured"]["latency_baseline_ms.p50"] = "fast"
    root = write_attestations(tmp_path / "attestations", tuple(documents))
    assert ratchet.main(["--attestations", str(root)]) == 1
    captured = capsys.readouterr()
    # A load failure is an attestation problem for BOTH margin rows, not just the one whose key broke.
    assert "::error title=Ratchet RED: search p50/p95::" in captured.err
    assert "::error title=Ratchet RED: idle CPU::" in captured.err
    assert "measured.latency_baseline_ms.p50` is 'fast'" in captured.out


def test_a_band_that_cannot_be_formed_turns_its_row_red_not_the_collector_dead(tmp_path: Path) -> None:
    # Five individually valid values whose spread overflows the limit: the module refuses the band, and
    # the row says so instead of the collector raising out of margin_notes (Macroscope round 2, #763).
    documents = list(real_history())[:5]
    for document, value in zip(documents, [1e308, 1e308, 1e308, 1e308, 1e307], strict=True):
        document["measured"]["latency_baseline_ms.p50"] = value
    probe = linux_probe(tmp_path, attestations=tuple(documents))
    rows = ratchet.collect(probe, CORPUS)
    result = row(rows, "search p50/p95")
    assert result.status == ratchet.RED
    assert result.value.startswith("margin p50:") and "non-finite" in result.value
    assert row(rows, "idle CPU").status == ratchet.NA  # its own keys are fine; only the broken row is RED


def test_main_accepts_a_single_attestation_file_as_the_store(tmp_path: Path, capsys, monkeypatch) -> None:
    # Lead review r2 (#765, low): file-or-directory is advertised; only the directory shape was pinned.
    monkeypatch.setattr(ratchet, "git_tree_dirty", lambda: False)
    root = write_attestations(tmp_path / "attestations", real_history()[:1])
    single = root / "1000" / "attestation.json"
    assert ratchet.main(["--attestations", str(single)]) == 0
    assert "margin unmeasured — 1 of the 5 attested green main runs" in capsys.readouterr().out


def test_a_describe_failure_is_a_row_problem_not_a_collector_abort(tmp_path: Path, monkeypatch) -> None:
    # Lead review r2 (#765, low): describe() sat outside the try; unreachable today, but the
    # signature-report path's never-abort rule applies to this row too.
    def broken_describe(margin, *, unit):
        raise ValueError("simulated incomplete margin")

    monkeypatch.setattr(ratchet.margins, "describe", broken_describe)
    rows = ratchet.collect(linux_probe(tmp_path, attestations=real_history()), CORPUS)
    result = row(rows, "search p50/p95")
    assert result.status == ratchet.RED and "simulated incomplete margin" in result.value


# --------------------------------------------------------------------------------------------
# fallback replay debt (c)
# --------------------------------------------------------------------------------------------


def _fallback_root(tmp_path: Path, *, pending: int = 0, replayed: int = 0) -> Path:
    """A `~/Gits`-shaped tree whose `docs.local/decisions` files carry brain_store intent."""
    root = tmp_path / "gits"
    repo = root / "cmuxlayer"
    decisions = repo / "docs.local" / "decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    subprocess.run(("git", "init", "-q"), cwd=repo, env=_clean_git_env(), check=True)
    for index in range(pending):
        (decisions / f"pending-{index}.md").write_text(
            "---\nintended_brain_store: true\nimportance: 8\nchunk_id:\n---\nnot replayed yet\n",
            encoding="utf-8",
        )
    for index in range(replayed):
        (decisions / f"done-{index}.md").write_text(
            f"---\nintended_brain_store: true\nimportance: 8\nchunk_id: chunk-{index}\n---\nalready stored\n",
            encoding="utf-8",
        )
    return root


def test_fallback_debt_row_is_red_while_memories_are_pending(tmp_path):
    root = _fallback_root(tmp_path, pending=122, replayed=223)
    probe = mac_probe(tmp_path, fallback_gits_root=root)

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.name == "fallback replay debt"
    assert row.status == ratchet.RED
    assert "122" in row.value


def test_fallback_debt_row_is_red_when_only_held_notes_remain(tmp_path):
    root = _fallback_root(tmp_path, pending=1)
    subprocess.run(("git", "add", "-f", "docs.local"), cwd=root / "cmuxlayer", env=_clean_git_env(), check=True)
    row = ratchet.row_fallback_debt(mac_probe(tmp_path, fallback_gits_root=root), CORPUS)
    assert row.status == ratchet.RED
    assert "0 pending" in row.value and "1 held" in row.value


def test_fallback_debt_row_is_green_at_zero(tmp_path):
    root = _fallback_root(tmp_path, pending=0, replayed=5)
    probe = mac_probe(tmp_path, fallback_gits_root=root)

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.GREEN
    assert "0 pending" in row.value


def test_fallback_debt_row_counts_unparseable_files_as_debt(tmp_path):
    root = _fallback_root(tmp_path, pending=0, replayed=1)
    (root / "cmuxlayer" / "docs.local" / "brain-store-fallback").mkdir(parents=True)
    (root / "cmuxlayer" / "docs.local" / "brain-store-fallback" / "legacy.md").write_text(
        "no frontmatter at all\n", encoding="utf-8"
    )

    row = ratchet.row_fallback_debt(mac_probe(tmp_path, fallback_gits_root=root), CORPUS)

    assert row.status == ratchet.RED
    assert "legacy" in row.value


def test_fallback_debt_row_is_na_when_the_machine_has_no_fallback_root(tmp_path):
    probe = linux_probe(tmp_path, fallback_gits_root=tmp_path / "no-such-gits")

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.NA
    assert "docs.local" in row.value
    assert "gitignored" in row.value


def test_fallback_debt_row_is_red_when_the_inventory_cannot_be_read(tmp_path, monkeypatch):
    root = _fallback_root(tmp_path, pending=1)

    def boom(*_args, **_kwargs):
        raise RuntimeError("scopes.yaml is malformed")

    monkeypatch.setattr(ratchet, "fallback_inventory", boom)
    row = ratchet.row_fallback_debt(mac_probe(tmp_path, fallback_gits_root=root), CORPUS)

    assert row.status == ratchet.RED
    assert "scopes.yaml is malformed" in row.value


def test_fallback_debt_row_is_in_the_table(tmp_path):
    root = _fallback_root(tmp_path, pending=3)
    probe = mac_probe(tmp_path, fallback_gits_root=root)

    rendered = ratchet.render(ratchet.collect(probe, CORPUS), probe, None, NOW)

    assert "fallback replay debt" in rendered
    assert "3 pending" in rendered
    assert "🔴 RED" in rendered


def test_fallback_debt_red_makes_the_collector_exit_nonzero(tmp_path, monkeypatch, capsys):
    root = _fallback_root(tmp_path, pending=2)
    monkeypatch.setenv(ratchet.FALLBACK_GITS_ROOT_ENV, str(root))
    monkeypatch.setattr(ratchet, "canonical_db_path", lambda: tmp_path / "absent.db")

    exit_code = ratchet.main(["--wheel", str(make_wheel(tmp_path / "wheel", HEAD))])

    assert exit_code == 1
    out = capsys.readouterr()
    assert "fallback replay debt" in out.out
    assert "Ratchet RED: fallback replay debt" in out.err


def test_fallback_gits_root_env_overrides_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv(ratchet.FALLBACK_GITS_ROOT_ENV, str(tmp_path / "elsewhere"))
    assert ratchet.default_fallback_gits_root() == tmp_path / "elsewhere"

    monkeypatch.delenv(ratchet.FALLBACK_GITS_ROOT_ENV, raising=False)
    assert ratchet.default_fallback_gits_root() == Path.home() / "Gits"


def test_the_suite_default_root_is_never_the_real_gits_tree(tmp_path):
    """Round-1 review, #779 @1404 (HIGH) — partly refuted, hardened anyway.

    The claim was that every `collect()`/`main()` walks the real `~/Gits`. It does not under pytest:
    `tests/conftest.py:127` re-points `HOME` per test, so `default_fallback_gits_root()` resolves
    inside tmp and the row is `n/a`. But that guarantee lives in an unrelated autouse fixture and is
    skipped entirely for `integration`/`live`-marked tests (`conftest.py:117` returns early), so the
    probe helpers now pin the field explicitly rather than inheriting it.
    """
    real = Path.home() / "Gits"
    for name in ("linux", "mac"):
        (tmp_path / name).mkdir()

    for probe in (linux_probe(tmp_path / "linux"), mac_probe(tmp_path / "mac")):
        root = probe.fallback_gits_root
        assert root is not None, "probe helpers must pin the root, not inherit the machine's"
        assert not root.exists()
        assert root != real
        assert ratchet.row_fallback_debt(probe, CORPUS).status == ratchet.NA


def test_cli_fallback_gits_root_expands_a_tilde(tmp_path, monkeypatch):
    """Round-1 review, #779 @1660 (MEDIUM).

    `type=Path` left `~/Gits` a literal `~` directory, `root.exists()` was false, and the row
    answered `n/a` — a capability gap that is really a mistyped flag. That is precisely the
    fail-open this row's own rule forbids.
    """
    root = _fallback_root(tmp_path, pending=2)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert root.exists()

    # Assert the ROW, not the exit code: other rows can be RED for their own reasons, so an exit
    # code says nothing about whether the tilde resolved.
    probe = mac_probe(tmp_path, fallback_gits_root=Path("~/gits"))
    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.RED
    assert "2 pending" in row.value


def test_cli_fallback_gits_root_flag_is_wired_to_the_row(tmp_path, monkeypatch, capsys):
    """Round-1 review, #779 @2797 (LOW): the flag itself had no coverage."""
    _fallback_root(tmp_path, pending=4)
    monkeypatch.setattr(ratchet, "canonical_db_path", lambda: tmp_path / "absent.db")

    exit_code = ratchet.main(
        [
            "--wheel",
            str(make_wheel(tmp_path / "wheel", HEAD)),
            "--fallback-gits-root",
            str(tmp_path / "gits"),
        ]
    )

    # One readouterr() call: a second returns empty and would make either assertion vacuous.
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "4 pending" in captured.out
    assert "Ratchet RED: fallback replay debt" in captured.err


def test_fallback_debt_row_does_not_claim_the_samples_are_the_oldest(tmp_path):
    """Round-1 review, #779 @1423 (LOW).

    `inventory_fallbacks` walks repos sorted by name and files sorted by name, so the samples are
    path-ordered, not age-ordered. Labelling them `oldest:` claimed a measurement nobody made —
    which is the one thing this file forbids.
    """
    root = _fallback_root(tmp_path, pending=3)

    row = ratchet.row_fallback_debt(mac_probe(tmp_path, fallback_gits_root=root), CORPUS)

    assert "oldest" not in row.value.lower()
    assert "first 3 by path" in row.value


def test_an_explicitly_configured_missing_root_is_red_not_na(tmp_path):
    """Round-2 review, #779 @1408 (HIGH).

    `Probe.detect` always materialized a concrete path, so the row could no longer tell "nobody has
    this queue" from "the operator asked us to measure HERE and the path is missing". The second is a
    broken hand-off, and this file already treats a handed path that cannot be read as RED for
    `signature_valid` and `baseline attestation`. Letting it wear `n/a` clothes exits the collector 0
    on a mistyped flag — the same fail-open as the tilde bug, one level up.
    """
    probe = mac_probe(
        tmp_path,
        fallback_gits_root=tmp_path / "operator-said-here",
        fallback_root_source=ratchet.FALLBACK_ROOT_FLAG,
    )

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.RED
    assert "configured root does not exist" in row.value
    assert "operator-said-here" in row.value
    assert "gitignored" not in row.value, "the capability reason is only for the unset default"


def test_an_explicitly_configured_missing_root_from_the_env_is_also_red(tmp_path):
    probe = mac_probe(
        tmp_path,
        fallback_gits_root=tmp_path / "env-said-here",
        fallback_root_source=ratchet.FALLBACK_ROOT_ENV,
    )

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.RED
    assert "configured root does not exist" in row.value


def test_the_unset_default_missing_is_still_a_real_capability_gap(tmp_path):
    """ubuntu CI has no ~/Gits and nobody claimed otherwise: that is a genuine n/a, not a finding."""
    probe = linux_probe(
        tmp_path, fallback_gits_root=tmp_path / "nope", fallback_root_source=ratchet.FALLBACK_ROOT_DEFAULT
    )

    row = ratchet.row_fallback_debt(probe, CORPUS)

    assert row.status == ratchet.NA
    assert "gitignored" in row.value


def test_a_configured_missing_root_fails_the_collector(tmp_path, monkeypatch, capsys):
    """RED must cost exit 1, or the hand-off can break silently in CI."""
    monkeypatch.setenv(ratchet.FALLBACK_GITS_ROOT_ENV, str(tmp_path / "typo-Gits"))
    monkeypatch.setattr(ratchet, "canonical_db_path", lambda: tmp_path / "absent.db")

    exit_code = ratchet.main(["--wheel", str(make_wheel(tmp_path / "wheel", HEAD))])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "configured root does not exist" in captured.out
    assert "Ratchet RED: fallback replay debt" in captured.err


def test_probe_detect_records_where_the_root_came_from(tmp_path, monkeypatch):
    """flag beats env beats default — and the row needs to know which, not just the path."""
    monkeypatch.delenv(ratchet.FALLBACK_GITS_ROOT_ENV, raising=False)

    unset = ratchet.Probe.detect(CORPUS, None, None)
    assert unset.fallback_root_source == ratchet.FALLBACK_ROOT_DEFAULT

    monkeypatch.setenv(ratchet.FALLBACK_GITS_ROOT_ENV, str(tmp_path / "from-env"))
    from_env = ratchet.Probe.detect(CORPUS, None, None)
    assert from_env.fallback_root_source == ratchet.FALLBACK_ROOT_ENV
    assert from_env.fallback_gits_root == tmp_path / "from-env"

    from_flag = ratchet.Probe.detect(CORPUS, None, None, fallback_gits_root=tmp_path / "from-flag")
    assert from_flag.fallback_root_source == ratchet.FALLBACK_ROOT_FLAG
    assert from_flag.fallback_gits_root == tmp_path / "from-flag"


def test_the_ratchet_suite_scrubs_the_fallback_root_env():
    """Round-2 review, #779 @1379 (MEDIUM).

    `main()`/`Probe.detect` resolve through the environment, and an ABSOLUTE
    `BRAINLAYER_FALLBACK_GITS_ROOT` bypasses conftest's HOME remapping — so exit-0 `main()`
    assertions could become host-dependent, or walk production docs.local during the suite.
    """
    assert "BRAINLAYER_FALLBACK_GITS_ROOT" not in os.environ


def test_pre_push_delete_ratchet_runs_real_hook(tmp_path: Path) -> None:
    result = ratchet.row_pre_push_delete(linux_probe(tmp_path), {})
    assert result.status == ratchet.GREEN, result.value
    assert "0 suite starts" in result.value
    assert ratchet.PRE_PUSH_DELETE_BUG_SHA in result.notes
    assert f"measured at `{HEAD}`" in result.notes
    assert "Fix: #1084" in result.notes
    assert "Fix SHA" not in result.notes


@pytest.mark.parametrize(
    "refs,starts",
    [
        (ratchet.DELETE_REF, 0),
        (ratchet.DELETE_REF * 2, 0),
        (ratchet.DELETE_REF + f"refs/heads/fixture {'b' * 40} refs/heads/fixture {'a' * 40}\n", 1),
        (f"refs/tags/v0.0.0 {'b' * 40} refs/tags/v0.0.0 {'0' * 40}\n", 1),
        ("", 1),
        (ratchet.DELETE_REF + f"refs/tags/v0.0.0 {'b' * 40} refs/tags/v0.0.0 {'0' * 40}\n", 1),
        ("refs/heads/fixture\n", 1),
        (ratchet.DELETE_REF + "refs/heads/fixture\n", 1),
        (ratchet.DELETE_REF + f"refs/heads/new {'b' * 40} refs/heads/new {'0' * 40}\n", 1),
        (ratchet.DELETE_REF + f"refs/heads/fixture {'b' * 40} refs/heads/fixture {'a' * 40}", 1),
    ],
)
def test_pre_push_delete_only_boundary(refs: str, starts: int) -> None:
    result, measured = ratchet.replay_pre_push(ROOT / ".githooks/pre-push", refs)
    assert result.returncode == 0, result.stdout + result.stderr
    assert measured == starts


def test_pre_push_delete_ratchet_missing_hook_is_red(tmp_path: Path, monkeypatch) -> None:
    probe = linux_probe(tmp_path)
    runner = tmp_path / "scripts/ci/run_with_deadline.py"
    runner.parent.mkdir(parents=True)
    runner.write_text((ROOT / "scripts/ci/run_with_deadline.py").read_text())
    monkeypatch.setattr(ratchet, "ROOT", tmp_path)
    result = ratchet.row_pre_push_delete(probe, {})
    assert result.status == ratchet.RED
    assert "exit 127" in result.value


def test_pre_push_delete_row_labels_the_measured_sha(tmp_path: Path) -> None:
    result = ratchet.row_pre_push_delete(linux_probe(tmp_path, measured_sha="b" * 40), {})
    assert f"measured at `{'b' * 40}`" in result.notes
    assert f"measured at `{HEAD}`" not in result.notes
    assert "Fix: #1084" in result.notes


def test_pre_push_delete_missing_bash_is_red(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ratchet.shutil, "which", lambda _name: None)
    result = ratchet.row_pre_push_delete(linux_probe(tmp_path), {})
    assert result.status == ratchet.RED
    assert "bash" in result.value


def test_ui_retirement_and_table_use_the_same_explicit_pr_head():
    jobs = workflow_jobs()
    for name in ("no-enrichment-render", "retirement", "table"):
        checkouts = [s for s in jobs[name]["steps"] if s.get("uses", "").startswith("actions/checkout")]
        assert checkouts[0]["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    run = workflow_steps()["Collect ratchet rows"]["run"]
    assert "--retirement-report" in run and "--brainbar-render-report" in run


# Captured at import, before `isolate_native_view_row` swaps it for a GREEN stub in every test.
REAL_ROW_BRAINBAR_NO_ENRICHMENT = ratchet.row_brainbar_no_enrichment


@pytest.mark.parametrize("ran", [False, True], ids=["gated-skipped", "ran"])
def test_gated_macos_rows_are_na_when_skipped_and_measured_when_they_ran(tmp_path, monkeypatch, capsys, ran) -> None:
    """Both gated macOS jobs, through the real CLI: a skipped job is `n/a — gated`, a ran job is measured.

    The row NAME is identical either way, so a reader of the PR comment sees the same row change
    state rather than a row silently disappearing when the gate says no.
    """
    import copy

    from scripts import brainbar_no_enrichment_ratchet as native
    from tests.test_brainbar_no_enrichment_ratchet import IDENTITY, fixture_report

    monkeypatch.setattr(ratchet, "row_brainbar_no_enrichment", REAL_ROW_BRAINBAR_NO_ENRICHMENT)
    monkeypatch.setattr(native, "source_identity", lambda *_: copy.deepcopy(IDENTITY))
    monkeypatch.setattr(ratchet.Probe, "detect", lambda *_: SimpleNamespace(head_sha=HEAD))
    monkeypatch.setattr(ratchet, "collect", lambda *_: [])
    rendered: list[ratchet.Row] = []
    monkeypatch.setattr(ratchet, "render", lambda rows, *_: rendered.extend(rows) or "table")
    if ran:
        render_report = tmp_path / "brainbar-render-report.json"
        render_report.write_text(json.dumps(fixture_report()))
        argv = [
            "--retirement-report",
            str(retirement_receipt(tmp_path, HEAD)),
            "--brainbar-render-report",
            str(render_report),
        ]
    else:
        argv = [
            "--retirement-unavailable",
            "gated: no retirement path",
            "--brainbar-render-unavailable",
            "gated: no render path",
        ]
    argv += ["--measured-sha", HEAD, "--watcher-heartbeat-unavailable", "gated: no heartbeat path"]
    assert ratchet.main(argv) == 0, capsys.readouterr().err
    by_name = {row.name: row for row in rendered}
    retirement = by_name["no cloud model call reachable anywhere"]
    render = by_name[native.ROW]
    if ran:
        assert (retirement.status, render.status) == (ratchet.GREEN, ratchet.GREEN)
        assert "n/a" not in retirement.value and "n/a" not in render.value
    else:
        assert (retirement.status, render.status) == (ratchet.NA, ratchet.NA)
        assert retirement.value == "n/a — gated: no retirement path"
        assert render.value == "n/a — gated: no render path"


def test_gated_macos_report_and_unavailable_flags_are_mutually_exclusive() -> None:
    for report, unavailable in (
        ("--retirement-report", "--retirement-unavailable"),
        ("--brainbar-render-report", "--brainbar-render-unavailable"),
    ):
        with pytest.raises(SystemExit):
            ratchet.main([report, "x.json", unavailable, "gated: both"])
