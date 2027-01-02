#!/opt/homebrew/opt/brainlayer/libexec/venv/bin/python
"""
BrainLayer SessionStart Hook — auto-injects project context at session start.

Shows recent notes deliberately saved for the current repository.

Output: plain text to stdout (injected as Claude context).
Target: <200 tokens, <500ms total.
"""

import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

from brainlayer.archive_lifecycle import lifecycle_active_clauses_present
from brainlayer.scoping import canonical_workspace_path

try:
    from brainlayer.source_visibility import hidden_source_class_sql
except ImportError:  # A keg older than this hook: these files are copies, deployed on their own.

    def hidden_source_class_sql(column, *, include_hidden_source_classes=False):
        # Pinned to source_visibility.DEFAULT_HIDDEN_SOURCE_CLASSES by tests/test_source_visibility.py.
        return f"({column} IS NULL OR {column} NOT IN ('desktop', 'agent-thinking', 'brain-worker'))"


# Budget: abort if we're taking too long
DEADLINE_MS = 450
DEGRADED_PREFIX = "⚠️ DEGRADED: BrainLayer"


def degraded_notice(reason):
    return f"{DEGRADED_PREFIX} memory unavailable this session ({reason}) - operating without long-term memory."


def emit_degraded(reason):
    print(degraded_notice(reason))


def should_activate(hook_input):
    """Conditional activation gate — skip hook when not needed.

    Checks (in order, cheapest first):
    1. BRAINLAYER_HOOKS_DISABLED=1 env var → skip all BrainLayer hooks
    2. Non-interactive mode (--print) → skip context injection
    3. BRAINLAYER_HOOKS_LIGHT=1 → reduce to 2 results (overnight workers)

    Returns (activate: bool, light_mode: bool).
    """
    if os.environ.get("BRAINLAYER_HOOKS_DISABLED") == "1":
        return False, False

    if os.environ.get("CLAUDE_NON_INTERACTIVE") == "1":
        return False, False

    session_id = hook_input.get("session_id", "")
    if not session_id:
        # Sessions without IDs are rare/manual — give full context
        return True, False

    light = os.environ.get("BRAINLAYER_HOOKS_LIGHT") == "1"

    return True, light


# Map cwd basenames to BrainLayer project names where they differ
PROJECT_ALIASES = {
    "etanheyman.com": "etanheyman-com",
    "golems-dashboard": "golems-dashboard",
}

# FTS5 doesn't index the 'project' column — we search by a short name
# that appears in content/summary/tags. For monorepo packages, the
# full project name (golems-packages-coach) rarely appears in content,
# but the short name (coach) does.
SEARCH_TERM_OVERRIDES = {
    "etanheyman.com": "etanheyman",
    "etanheyman-com": "etanheyman",
    "golems-dashboard": "dashboard",
    "6pm-mini": "6pm",
    "Mehayom-app": "mehayom",
}

# Map config profile names to their actual directory basenames
# (profile name in config may differ from filesystem dir name)
_PROFILE_TO_DIR = {
    "mehayom": "Mehayom-app",
    "golems": "golems",
    "orchestrator": "orchestrator",
    "brainlayer": "brainlayer",
    "voicelayer": "voicelayer",
}

# Hardcoded fallback if config parsing fails
_SCOPED_PROJECTS_FALLBACK = {
    "Mehayom-app": "mehayom",
}

_scoped_projects_cache = None


def load_scoped_projects():
    """Load scoped projects from ~/.golems/config.yaml.

    Returns dict mapping dir basename → BrainLayer project name,
    for profiles with brainlayer.scope = project.
    Falls back to hardcoded dict if config is missing or parse fails.
    """
    global _scoped_projects_cache
    if _scoped_projects_cache is not None:
        return _scoped_projects_cache

    config_path = os.path.expanduser("~/.golems/config.yaml")
    if not os.path.exists(config_path):
        _scoped_projects_cache = _SCOPED_PROJECTS_FALLBACK
        return _scoped_projects_cache

    try:
        with open(config_path) as f:
            lines = f.readlines()

        result = {}
        in_context_profiles = False
        current_profile = None
        in_brainlayer = False

        for line in lines:
            stripped = line.rstrip()
            if not stripped or stripped.lstrip().startswith("#"):
                continue

            indent = len(line) - len(line.lstrip())
            content = stripped.strip()

            if indent == 0 and content == "contextProfiles:":
                in_context_profiles = True
                current_profile = None
                in_brainlayer = False
            elif indent == 0 and in_context_profiles:
                in_context_profiles = False
            elif not in_context_profiles:
                pass
            elif indent == 2 and content.endswith(":") and not content.startswith("-"):
                current_profile = content[:-1]
                in_brainlayer = False
            elif indent == 4 and content == "brainlayer:" and current_profile:
                in_brainlayer = True
            elif indent == 4 and in_brainlayer:
                in_brainlayer = False
            elif indent == 6 and in_brainlayer and current_profile:
                if content.startswith("scope:"):
                    val = content.split(":", 1)[1].strip().split("#")[0].strip()
                    if val == "project":
                        dir_name = _PROFILE_TO_DIR.get(current_profile, current_profile)
                        result[dir_name] = current_profile

        _scoped_projects_cache = result if result else _SCOPED_PROJECTS_FALLBACK
        return _scoped_projects_cache
    except Exception:
        _scoped_projects_cache = _SCOPED_PROJECTS_FALLBACK
        return _scoped_projects_cache


DB_PATHS = [
    os.path.expanduser("~/.local/share/zikaron/zikaron.db"),
    os.path.expanduser("~/.local/share/brainlayer/brainlayer.db"),
]


def get_db_path():
    env = os.environ.get("BRAINLAYER_DB")
    if env and os.path.exists(env):
        return env
    for p in DB_PATHS:
        if os.path.exists(p):
            return p
    return None


def get_project_info(cwd):
    """Returns (project_name, fts_search_term) from cwd.

    project_name: for display (e.g. golems-packages-coach)
    fts_search_term: for FTS5 queries (e.g. coach)
    """
    basename = os.path.basename(cwd)

    # Check if inside golems monorepo package
    parts = cwd.split("/")
    project_name = basename
    search_term = basename
    try:
        gi = parts.index("golems")
        if gi + 2 < len(parts) and parts[gi + 1] == "packages":
            pkg = parts[gi + 2]
            project_name = f"golems-packages-{pkg}"
            search_term = pkg
    except ValueError:
        pass

    if basename in PROJECT_ALIASES:
        project_name = PROJECT_ALIASES[basename]

    if project_name in SEARCH_TERM_OVERRIDES:
        search_term = SEARCH_TERM_OVERRIDES[project_name]
    elif basename in SEARCH_TERM_OVERRIDES:
        search_term = SEARCH_TERM_OVERRIDES[basename]

    return project_name, search_term


RECENT_DAYS = 14
SOURCE_LIMIT = 1200
STALE_RUN = 16
SAVED_SOURCES = ("mcp", "manual", "pending", "fallback-replay")
PRIORITY_TYPES = {"decision", "correction", "ruling"}


def recent_notes(conn, columns, active_sql, projects, limit):
    tags = "c.tags" if "tags" in columns else "NULL"
    if "metadata" in columns:
        active_sql += (
            " AND (CASE WHEN json_valid(c.metadata) THEN json_type(c.metadata, '$.benchmark_label') END) IS NULL"
        )
    indexes = {row[1] for row in conn.execute("PRAGMA index_list(chunks)").fetchall()}
    hint = "INDEXED BY idx_chunks_source" if "idx_chunks_source" in indexes else ""
    # Keep project and lifecycle OUT of WHERE. Every inspected save, even a
    # rejected one, must consume a slot in this reverse source-index walk.
    sql = f"""
        SELECT julianday(c.created_at), date(c.created_at), julianday('now') - julianday(c.created_at),
               CASE WHEN c.project IN (?, ?) AND {active_sql} THEN substr(c.content, 1, 800) END,
               c.id, c.content_type, {tags}
        FROM chunks c {hint}
        WHERE c.source = ?
        ORDER BY c.rowid DESC LIMIT ?
    """
    candidates = []
    try:
        for source in SAVED_SOURCES:
            stale = 0
            for stamp, day, age, content, chunk_id, kind, raw_tags in conn.execute(
                sql, (*projects, source, SOURCE_LIMIT)
            ):
                # Replays can be backdated. Tolerate isolated late arrivals.
                if age is not None and age > RECENT_DAYS:
                    stale += 1
                    if stale >= STALE_RUN:
                        break
                    continue
                stale = 0
                if age is None or age < 0 or not content:
                    continue
                try:
                    tags = json.loads(raw_tags or "[]")
                except ValueError:
                    tags = []
                priority = (kind or "").lower() in PRIORITY_TYPES or (
                    isinstance(tags, list) and any(str(tag).lower() in PRIORITY_TYPES for tag in tags)
                )
                # The SQL prefix can end inside a word. Discard that fragment.
                if len(content) == 800:
                    content = re.sub(r"\S+$", "", content)
                text = " ".join(content.split())
                candidates.append((day, priority, stamp, chunk_id, text, int(age)))
    except sqlite3.OperationalError as exc:
        # Out of time in mid-walk: the newest saves come first, so show what was read.
        if "interrupted" not in str(exc):
            raise

    # Select by UTC day and priority, then display newest first. Reserve
    # 19 tokens for the header and 15 per dated bullet within a 199-token card.
    remaining = 180
    selected = []
    seen = set()
    per_note = 135 if len(candidates) == 1 else 75 if min(limit, len(candidates)) == 2 else 45
    for day, _, stamp, chunk_id, text, age in sorted(candidates, reverse=True):
        budget = min(remaining - 15, per_note)
        if budget < 5:
            break
        brief, cost = truncate(text, budget)
        if not brief or text.casefold() in seen or brief.casefold() in seen:
            continue
        seen.update((text.casefold(), brief.casefold()))
        selected.append((stamp, day, chunk_id, brief, age))
        remaining -= 15 + cost
        if len(selected) == limit:
            break
    return sorted(selected, reverse=True)


def truncate(text, budget):
    """Estimate word pieces without loading a tokenizer in the startup hook."""
    words = []
    used = 0
    for word in text.split():
        if len(word) > 64:  # A long path or hash: keep both ends.
            word = f"{word[:24]}...{word[-32:]}"
        # Split long words and numbers, count punctuation and Hebrew letters separately.
        cost = len(re.findall(r"[A-Za-z]{1,6}|[0-9]{1,3}|.", word))
        if used + cost >= budget:
            if not words:  # Every character costs one at most.
                return word[: budget - 1] + "...", budget
            return " ".join(words) + "...", used + 1
        words.append(word)
        used += cost
    return " ".join(words), used


def elapsed_ms(start):
    return (time.monotonic() - start) * 1000


def main():
    start = time.monotonic()

    try:
        hook_input = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, EOFError):
        hook_input = {}

    activate, light_mode = should_activate(hook_input)
    if not activate:
        sys.exit(0)

    original = hook_input.get("cwd", os.getcwd())
    cwd = canonical_workspace_path(original, timeout=0.2)
    project, search_term = get_project_info(cwd)
    # The project is always the repository, also from one of its subfolders.
    root = next((path for path in (Path(cwd), *Path(cwd).parents) if (path / ".git").exists()), Path(cwd))
    basename = root.name
    repo = load_scoped_projects().get(basename) or PROJECT_ALIASES.get(basename, basename)

    db_path = get_db_path()
    if not db_path:
        emit_degraded("DB not found")
        sys.exit(0)

    try:
        conn = sqlite3.connect(
            f"{Path(db_path).absolute().as_uri()}?mode=ro",
            uri=True,
            timeout=max(0, DEADLINE_MS - elapsed_ms(start)) / 1000,
        )
        # AIDEV-NOTE: WAL already set by Python writer. Don't set on readonly — needs write lock.
        conn.set_progress_handler(lambda: elapsed_ms(start) >= DEADLINE_MS, 1000)
        conn.execute("PRAGMA query_only=true")
    except sqlite3.Error:
        emit_degraded("DB error")
        sys.exit(0)

    lines = []
    injected_chunk_ids = []
    injected_briefs = []

    result_limit = 2 if light_mode else 5

    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()}
        active_sql = " AND ".join(lifecycle_active_clauses_present(columns, "c")) or "1=1"
        if "source_class" in columns:
            # Injection is default search: hidden classes (agents' thinking, desktop, brain-workers) stay out.
            active_sql = f"{active_sql} AND {hidden_source_class_sql('c.source_class')}"
        if repo and elapsed_ms(start) < DEADLINE_MS:
            rows = recent_notes(conn, columns, active_sql, (repo, basename), result_limit)
            if rows:
                lines.append(f"[BrainLayer] Recent context for {repo}:")
                for _, day, chunk_id, brief, age in rows:
                    ago = "today" if age == 0 else f"{age} day{'s' if age != 1 else ''} ago"
                    lines.append(f"- [{day}, {ago}] {brief}")
                    injected_chunk_ids.append(chunk_id)
                    injected_briefs.append(brief)

    except sqlite3.Error as exc:
        if "interrupted" not in str(exc):
            lines.append(degraded_notice("DB error"))
    finally:
        conn.close()
    if not lines and elapsed_ms(start) >= DEADLINE_MS:
        lines.append("[BrainLayer] Recent notes skipped, the store was slow. brain_search works.")

    # Hebrew voice calibration for projects with Hebrew content
    # Source: Phase 2+3 session mining — persistent Hebrew style violations
    HEBREW_PROJECTS = {"coach", "mehayom", "Mehayom-app", "golems-packages-coach"}
    if project in HEBREW_PROJECTS or search_term in {"coach", "mehayom"}:
        lines.append(
            "[Hebrew Style] When writing Hebrew text: no em dashes (use hyphen-minus), "
            "verify contact gender before using gendered forms, "
            "use text-right alignment, keep sentences short and direct."
        )

    if lines:
        print("\n".join(lines))

    # Write coordination file for dedup with UserPromptSubmit hook
    session_id = hook_input.get("session_id", "")
    if session_id and injected_chunk_ids:
        try:
            from dedup_coordination import register_chunks

            token_estimate = sum(len(c) // 4 for c in injected_briefs)
            register_chunks(
                session_id=session_id,
                chunk_ids=injected_chunk_ids,
                source_hook="SessionStart",
                briefs=injected_briefs,
                token_estimate=token_estimate,
            )
        except Exception:
            pass  # Coordination is best-effort — never block session start

    sys.exit(0)


if __name__ == "__main__":
    main()
