"""Every writer that supersedes or merges a chunk sets its status in the same write.

BrainBar's searchable share sees a superseded chunk by its status (SignalCoverageCounter.swift). A writer that sets
only ``superseded_by`` or ``aggregated_into`` can go unseen for a day. This reads SQL as text, so it does not see a SET
list that is built from parts elsewhere (``UPDATE chunks SET {assignments}``).
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPDATE = re.compile(r'UPDATE\s+(?:\w+\.)?chunks\s+SET\s(.*?)(?=\bWHERE\b|"""|(?<!\{)"\s*[,)])', re.S | re.I)

EXCEPTIONS = {
    (
        "src/brainlayer/dedupe_merge.py",
        "aggregated_into = ?",
    ): "points chunks that are already merged at their new survivor",
    ("src/brainlayer/drain.py", "superseded_by = ?"): "the branch for a store without a status column",
    ("scripts/cleanup-profanity-chunks.py", "aggregated_into = ?, archived_at = ?"): "a one-off clean-up, already done",
    ("scripts/build_observability_fixture.py", "superseded_by = 'synthetic-00'"): "invented rows for a frozen fixture",
}


def without_status(text: str) -> list[str]:
    found = (" ".join(match.group(1).split()) for match in UPDATE.finditer(text))
    return [
        columns
        for columns in found
        if re.search(r"\b(superseded_by|aggregated_into)\s*=", columns) and not re.search(r"\bstatus\s*=", columns)
    ]


def test_every_supersede_and_merge_sets_the_status():
    found = [
        (str(path.relative_to(ROOT)), columns)
        for folder, pattern in (
            ("src", "*.py"),
            ("scripts", "*.py"),
            ("hooks", "*.py"),
            ("brain-bar/Sources", "*.swift"),
        )
        for path in sorted((ROOT / folder).rglob(pattern))
        if not path.is_symlink()
        for columns in without_status(path.read_text(encoding="utf-8", errors="replace"))
    ]
    assert sorted(found) == sorted(EXCEPTIONS), (
        "set status = 'superseded' in the same UPDATE, or name the exception and why"
    )


def test_the_guard_sees_a_missing_status_and_accepts_one_that_is_there():
    update = 'execute("""\n UPDATE chunks\n SET archived_at = ?,\n superseded_by = ?{}\n WHERE id = ?\n""", (1,))'
    assert without_status(update.format("")) == ["archived_at = ?, superseded_by = ?"]
    assert without_status(update.format(", status = 'superseded'")) == []
    assert without_status('execute("UPDATE chunks SET aggregated_into = ?", (1,))') == ["aggregated_into = ?"]
