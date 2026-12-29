"""Obsidian Export Pipeline — Generate Obsidian vault from BrainLayer data.

Phase 9: Export enriched knowledge graph as Obsidian-compatible
markdown notes with YAML frontmatter and wikilinks.

Usage:
    from brainlayer.pipeline.obsidian_export import export_obsidian
    export_obsidian(vector_store, vault_path="~/.brainlayer-brain")
"""

import hashlib
import json
import logging
import os
import re
import stat
import unicodedata
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_VAULT = Path.home() / ".brainlayer-brain" / "BrainLayer"
_HEADER_LIMIT = 64 * 1024
_WIKI_LINK_REPLACEMENTS = str.maketrans("#[]^", "----")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_LINE_BREAK = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")
_YAML_ESCAPES = {code: f"\\u{code:04x}" for code in (*range(0x7F, 0xA0), 0x2028, 0x2029, 0xFFFE, 0xFFFF)}


def _path_text(path: str) -> str:
    """Replace unpaired surrogates only in the exported representation."""
    if not _SURROGATE.search(path):
        return path
    return path.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _yaml_value(value: str | list[str]) -> str:
    # YAML rejects raw DEL and folds a raw NEXT LINE into a space, even inside quotes.
    return json.dumps(value, ensure_ascii=False).translate(_YAML_ESCAPES)


def _yaml_date(date: str) -> str:
    # Leave ISO dates unquoted so Dataview still sees dates.
    return date if re.fullmatch(r"\d{4}-\d{2}-\d{2}|unknown", date) else _yaml_value(date)


def _note_id(value: str) -> str:
    return hashlib.sha256(value.encode(errors="surrogatepass")).hexdigest()[:12]


def _note_name(value: str) -> str:
    """Keep ordinary stems intact and reserve room for .md and a distinguishing hash."""
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", _path_text(value)).translate(_WIKI_LINK_REPLACEMENTS)
    safe = _LINE_BREAK.sub("-", safe).strip(". ") or "unnamed"
    if safe == value and len(safe.encode()) <= 252:
        return safe
    return _hashed_stem(safe, value)


def _hashed_stem(stem: str, identity: str, serial: int = 0) -> str:
    suffix = "-" + _note_id(identity) + (f"-{serial}" if serial else "")
    return stem.encode()[: 252 - len(suffix)].decode(errors="ignore") + suffix


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFC", name.casefold())


def _header_text(value: str) -> str:
    """The exporter writes JSON strings; an editor may leave the same text as other quoted YAML."""
    if value[:1] not in ('"', "'"):
        return value
    try:
        return json.loads(value)
    except ValueError:
        import yaml

        try:
            return str(yaml.safe_load(value))
        except yaml.YAMLError as exc:
            raise ValueError("unreadable note header") from exc


def _note_owner(path: Path, field: str) -> tuple[bool, str | None]:
    """Distinguish a missing note from an existing note with its header edited out."""
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return False, None
    if not stat.S_ISREG(mode):
        raise OSError("not a regular note")
    # Bound the search even when the first line or the header never ends.
    with path.open("rb") as stream:
        remaining = _HEADER_LIMIT
        while remaining:
            raw = stream.readline(remaining + 1)
            if not raw or len(raw) > remaining:
                break
            line = raw.decode("utf-8").rstrip()
            if remaining == _HEADER_LIMIT:
                if line != "---":
                    break
            elif line == "---":
                break
            elif line.startswith(field + ":"):
                return True, _header_text(line.partition(":")[2].strip())
            remaining -= len(raw)
    return True, None


def _reserve_name(name: str, identity: str, used: set[str], directory: Path, field: str) -> str:
    # Legacy session headers have just eight characters. The suffix uses the full ID.
    owner = _path_text(identity[:8] if field == "session_id" else identity)
    hashed = _hashed_stem(name, identity)
    if _name_key(hashed) not in used:
        exists, previous = _note_owner(directory / f"{hashed}.md", field)
        if exists and (previous == owner or (field == "session_id" and previous is None)):
            used.add(_name_key(hashed))
            return hashed

    candidate = name
    serial = 0
    while True:
        if _name_key(candidate) not in used:
            exists, previous = _note_owner(directory / f"{candidate}.md", field)
            # A note without an owner is taken over only under its own plain name.
            if not exists or previous == owner or (previous is None and serial == 0):
                break
        candidate = _hashed_stem(name, identity, serial)
        serial += 1
    used.add(_name_key(candidate))
    return candidate


def _sanitize_filename(name: str) -> str:
    """Make a string safe for use as a filename."""
    # Strip common extensions to avoid double .md.md
    for ext in (
        ".md",
        ".ts",
        ".tsx",
        ".js",
        ".py",
        ".json",
        ".css",
        ".svg",
        ".txt",
        ".yaml",
        ".toml",
    ):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    bad = '<>:"/\\|?*'
    for c in bad:
        name = name.replace(c, "-")
    name = _LINE_BREAK.sub("-", name).replace("\x00", "-").strip(". ")
    # Clean up ugly directory names
    if name == "__tests__":
        name = "tests"
    return name or "unnamed"


def _file_note_names(paths: List[str], directory: Path) -> dict[str, str | None]:
    """Reserve original names first, then disambiguate all members of each collision."""

    names = {
        path: _sanitize_filename(_path_text(path.split("/")[-1])).translate(_WIKI_LINK_REPLACEMENTS) for path in paths
    }
    counts = Counter(_name_key(name) for name in names.values())
    reserved = set(counts)
    destinations: dict[str, str | None] = dict(names)
    for path in sorted(names):
        base = names[path]
        owner = _path_text(path)
        suffix = _note_id(path)
        stem = base.encode()[:230].decode(errors="ignore")
        candidate = f"{stem}-{suffix}"
        serial = 1
        try:
            # A previous export can own either name, even outside this project's top 100.
            while True:
                if _name_key(candidate) not in reserved:
                    exists, previous = _note_owner(directory / f"{candidate}.md", "file")
                    if previous in (None, owner):
                        break
                candidate = f"{stem}-{suffix}-{serial}"
                serial += 1
            # Keep a former collision's suffix when the top 100 changes.
            if not exists and len(base.encode()) <= 252 and counts[_name_key(base)] == 1:
                if _note_owner(directory / f"{base}.md", "file")[1] in (None, owner):
                    continue
        except (OSError, ValueError):
            destinations[path] = None
            continue
        destinations[path] = candidate
        reserved.add(_name_key(candidate))
    return destinations


def _format_date(ts: Optional[str]) -> str:
    """Extract YYYY-MM-DD from ISO timestamp."""
    if not ts:
        return "unknown"
    return ts[:10]


def _session_title(ctx: Dict[str, Any]) -> str:
    """Generate a human-readable session title."""
    date = _format_date(ctx.get("started_at"))
    plan = ctx.get("plan_name") or ""
    phase = ctx.get("plan_phase") or ""
    sid = (ctx.get("session_id") or "")[:8]

    # Use plan+phase if available, otherwise branch
    if plan and phase:
        label = f"{plan}-{phase}"
    elif plan:
        label = plan
    else:
        branch = ctx.get("branch") or ""
        label = branch.replace("feature/", "").replace("llm-", "").replace("componentize-", "")

    if label:
        return _note_name(f"{date} {_sanitize_filename(label)} ({sid})")
    return _note_name(f"{date} session ({sid})")


def generate_session_note(
    ctx: Dict[str, Any],
    operations: List[Dict[str, Any]],
    files: List[str],
    file_notes: Optional[dict[str, str | None]] = None,
    plan_notes: Optional[dict[str, str | None]] = None,
) -> str:
    """Generate a session note with YAML frontmatter."""
    date = _format_date(ctx.get("started_at"))
    sid = ctx.get("session_id", "")[:8]
    branch = ctx.get("branch") or ""
    pr = ctx.get("pr_number")
    plan = ctx.get("plan_name") or ""
    phase = ctx.get("plan_phase") or ""

    # Build tags from operations
    op_types = list({o.get("operation_type", "unknown") for o in operations})

    # YAML frontmatter
    lines = [
        "---",
        f"date: {_yaml_date(date)}",
        f"session_id: {_yaml_value(sid)}",
    ]
    if branch:
        lines.append(f"branch: {_yaml_value(branch)}")
    if pr:
        lines.append(f"pr: {_yaml_value(pr) if isinstance(pr, str) else pr}")
    if plan:
        lines.append(f"plan: {_yaml_value(plan)}")
    if phase:
        lines.append(f"phase: {_yaml_value(phase)}")
    linked_files = files[:30]
    if linked_files:
        paths = [_path_text(f) for f in linked_files]
        file_list = [f.split("/")[-1] for f in paths]
        lines.append(f"files: {_yaml_value(file_list)}")
        if file_notes:
            lines.append(f"file_paths: {_yaml_value(paths)}")
    if op_types:
        lines.append(f"tags: {_yaml_value(op_types)}")
    lines.append(f"operations: {len(operations)}")
    lines.append("---")
    lines.append("")

    # Title
    title_parts = []
    if plan:
        title_parts.append(plan)
    if phase:
        title_parts.append(phase)
    if branch:
        title_parts.append(branch.replace("feature/", ""))
    title = " / ".join(title_parts) if title_parts else f"Session {sid}"
    lines.append(f"# {title}")
    lines.append("")

    # Operations (limit to 50 most significant)
    if operations:
        # Prioritize non-research ops, then by chunk count
        sorted_ops = sorted(
            operations,
            key=lambda o: (
                o.get("operation_type") == "research",
                -len(o.get("chunk_ids") or []),
            ),
        )
        display_ops = sorted_ops[:50]
        lines.append(f"## Operations ({len(operations)} total, showing {len(display_ops)})")
        lines.append("")
        for i, op in enumerate(display_ops, 1):
            otype = op.get("operation_type", "?")
            summary = op.get("summary", "")
            outcome = op.get("outcome", "")
            icon = {
                "research": "🔍",
                "edit-cycle": "✏️",
                "feature-cycle": "🚀",
                "debug": "🐛",
                "review": "👀",
            }.get(otype, "📋")
            line = f"{i}. {icon} **{otype}**"
            if summary:
                line += f" — {summary}"
            if outcome:
                line += f" [{outcome}]"
            lines.append(line)
        lines.append("")

    # Related files
    if files:
        lines.append("## Files Touched")
        lines.append("")
        for f in linked_files:
            if file_notes and f in file_notes and file_notes[f] is None:
                lines.append(f"- {_path_text(f)}")
                continue
            fname = f"Files/{file_notes[f]}" if file_notes and f in file_notes else f.split("/")[-1]
            lines.append(f"- [[{_path_text(fname)}]]")
        lines.append("")

    # Related links
    lines.append("## Related")
    lines.append("")
    if pr:
        lines.append(f"- [[PR-{pr}]]")
    if plan:
        target = plan_notes[plan] if plan_notes and plan in plan_notes else _note_name(plan)
        lines.append(f"- [[{target}]]" if target is not None else f"- {_note_name(plan)}")
    lines.append("")

    return "\n".join(lines)


def generate_file_note(
    file_path: str,
    interactions: List[Dict[str, Any]],
    *,
    disambiguated: bool = False,
) -> str:
    """Generate a file note with interaction timeline."""
    file_path = _path_text(file_path)
    fname = file_path.split("/")[-1]
    last_ts = ""
    if interactions:
        last_ts = _format_date(interactions[-1].get("timestamp"))

    lines = [
        "---",
        f"file: {_yaml_value(file_path)}",
        f"interactions: {len(interactions)}",
        f"last_modified: {_yaml_date(last_ts) if last_ts else ''}",
        "---",
        "",
        f"# {fname}",
        "",
        f"Full path: `{file_path}`",
        "",
        "## Interaction Timeline",
        "",
        "| Date | Action | Branch | Session |",
        "|------|--------|--------|---------|",
    ]

    seen: set = set()
    for i in interactions[:50]:
        ts = _format_date(i.get("timestamp"))
        action = i.get("action", "?")
        branch = i.get("branch") or ""
        sid = (i.get("session_id") or "")[:8]
        key = (ts, action, sid)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| {ts} | {action} | {branch} | {sid} |")

    lines.append("")

    # Dataview query for sessions that touched this file
    lines.append("## Sessions (Dataview)")
    lines.append("")
    lines.append("```dataview")
    lines.append("TABLE date, tags, plan, phase")
    lines.append('FROM "Sessions"')
    if disambiguated:
        lines.append(f"WHERE contains(file_paths, {json.dumps(file_path, ensure_ascii=False)})")
    else:
        lines.append(f'WHERE contains(files, "{fname}")')
    lines.append("SORT date DESC")
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


def generate_plan_note(
    plan_name: str,
    sessions: List[Dict[str, Any]],
    session_notes: Optional[dict[str, str | None]] = None,
) -> str:
    """Generate a plan note."""
    lines = [
        "---",
        f"plan: {_yaml_value(plan_name)}",
        f"sessions: {len(sessions)}",
        "---",
        "",
        f"# {plan_name}",
        "",
        "## Sessions",
        "",
        "| Date | Phase | Branch | Session |",
        "|------|-------|--------|---------|",
    ]

    for s in sessions:
        date = _format_date(s.get("started_at"))
        phase = s.get("plan_phase") or ""
        branch = s.get("branch") or ""
        sid = s.get("session_id")
        title = session_notes[sid] if session_notes and sid in session_notes else _session_title(s)
        reference = f"[[{title}]]" if title is not None else _session_title(s)
        lines.append(f"| {date} | {phase} | {branch} | {reference} |")

    lines.append("")

    # Dataview query
    lines.append("## All Sessions (Dataview)")
    lines.append("")
    lines.append("```dataview")
    lines.append("TABLE date, phase, branch, tags")
    lines.append('FROM "Sessions"')
    lines.append(f"WHERE plan = {_yaml_value(plan_name)}")
    lines.append("SORT date ASC")
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


def generate_dashboard(dashboard_type: str) -> str:
    """Generate a Dataview dashboard note."""
    if dashboard_type == "recent":
        return "\n".join(
            [
                "---",
                "dashboard: recent-sessions",
                "---",
                "",
                "# Recent Sessions",
                "",
                "```dataview",
                "TABLE date, tags, plan, phase, operations",
                'FROM "Sessions"',
                "WHERE date >= date(today) - dur(7 days)",
                "SORT date DESC",
                "```",
                "",
            ]
        )
    elif dashboard_type == "files":
        return "\n".join(
            [
                "---",
                "dashboard: most-modified",
                "---",
                "",
                "# Most Modified Files",
                "",
                "```dataview",
                "TABLE interactions, last_modified",
                'FROM "Files"',
                "SORT interactions DESC",
                "LIMIT 20",
                "```",
                "",
            ]
        )
    elif dashboard_type == "plans":
        return "\n".join(
            [
                "---",
                "dashboard: plans",
                "---",
                "",
                "# Plans Overview",
                "",
                "```dataview",
                "TABLE sessions, plan",
                'FROM "Plans"',
                "SORT sessions DESC",
                "```",
                "",
            ]
        )
    return ""


def _publish_note(path: Path, data: bytes) -> None:
    """Replace the resolved note only after the sibling has been written and closed."""
    try:
        target = path.resolve()
    except RuntimeError as exc:
        # Before Python 3.13, resolve() raises RuntimeError on a symlink loop.
        raise OSError("cannot resolve note destination") from exc
    try:
        mode = target.stat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and (not stat.S_ISREG(mode) or not os.access(target, os.W_OK)):
        raise PermissionError

    sibling = target.with_name(f".brainlayer-{uuid.uuid4().hex}.tmp")
    try:
        stream = sibling.open("xb")
    except PermissionError:
        # A writable note in a directory denying new siblings can only be updated in place.
        if mode is None:
            raise
        if target.write_bytes(data) != len(data):
            raise OSError("short note write")
        return

    try:
        with stream:
            if mode is not None:
                os.fchmod(stream.fileno(), mode & 0o777)
            if stream.write(data) != len(data):
                raise OSError("short note write")
        os.replace(sibling, target)
    except BaseException:
        sibling.unlink(missing_ok=True)
        raise


def export_obsidian(
    vector_store: Any,
    vault_path: Optional[str] = None,
    project: Optional[str] = None,
    force: bool = False,
) -> Dict[str, int | list[str]]:
    """Export BrainLayer data to Obsidian vault.

    Args:
        vector_store: VectorStore instance
        vault_path: Path to Obsidian vault root
        project: Filter to specific project
        force: Overwrite existing notes

    Returns:
        Generated counts, plus optional repair and failure counts and IDs.
        Failed destinations are identified only by kind and hash.
    """
    vault = Path(vault_path) if vault_path else DEFAULT_VAULT
    repaired_ids: list[str] = []
    failed_ids: list[str] = []

    def should_write(path: Path, kind: str, key: str) -> bool:
        try:
            if not path.exists():
                return True
            if path.is_file():
                return force
        except OSError:
            pass
        failed_ids.append(f"{kind}:{_note_id(key)}")
        return False

    def write_note(path: Path, content: str, kind: str, key: str) -> None:
        repair = _SURROGATE.search(content) or _SURROGATE.search(key)
        try:
            _publish_note(path, (_path_text(content) if repair else content).encode("utf-8"))
        except OSError:
            failed_ids.append(f"{kind}:{_note_id(key)}")
            return
        counts[kind + "s"] += 1
        if repair:
            identifier = key if kind == "session" and not _SURROGATE.search(key) else _note_id(key)
            repaired_ids.append(f"{kind}:{identifier}")

    counts = {
        "sessions": 0,
        "files": 0,
        "plans": 0,
        "dashboards": 0,
    }

    # Create directory structure
    dirs = ["Sessions", "Files", "Plans", "Dashboards"]
    for d in dirs:
        try:
            (vault / d).mkdir(parents=True, exist_ok=True)
        except OSError:
            # Account for each affected destination below, then continue with other folders.
            continue

    # Plan the top 100 destinations once so session links and writes agree.
    cursor = vector_store.conn.cursor()
    file_query = "SELECT file_path, COUNT(*) as cnt FROM file_interactions"
    file_params: list = []
    if project:
        file_query += " WHERE project = ?"
        file_params.append(project)
    file_query += " GROUP BY file_path ORDER BY cnt DESC, file_path LIMIT 100"
    file_notes = _file_note_names([row[0] for row in cursor.execute(file_query, file_params)], vault / "Files")
    plans = vector_store.get_plan_linking_stats().get("plans", {})
    used_plans: set[str] = set()
    # An explicit None means reservation failed. Never guess a link for that identity.
    plan_notes: dict[str, str | None] = {}
    for plan in sorted(plans):
        try:
            plan_notes[plan] = _reserve_name(_note_name(plan), plan, used_plans, vault / "Plans", "plan")
        except (OSError, ValueError):
            plan_notes[plan] = None
            failed_ids.append(f"plan:{_note_id(plan)}")
    # Count titles across projects, but only load the full context for selected sessions.
    fields = ("session_id", "started_at", "branch", "plan_name", "plan_phase")
    titles: dict[str, str] = {}
    query = "SELECT session_id FROM session_context"
    params: list = []
    if project:
        others = (
            "SELECT session_id, started_at, branch, plan_name, plan_phase FROM session_context WHERE project IS NOT ?"
        )
        for row in cursor.execute(others, (project,)):
            titles[row[0]] = _session_title(dict(zip(fields, row, strict=True)))
        query += " WHERE project = ?"
        params.append(project)
    query += " ORDER BY started_at ASC, session_id"

    session_ids = [r[0] for r in cursor.execute(query, params)]
    logger.info("Exporting %d sessions", len(session_ids))

    contexts = {}
    for sid in session_ids:
        ctx = vector_store.get_session_context(sid)
        if ctx:
            titles[sid] = _session_title(ctx)
            contexts[sid] = {field: ctx.get(field) for field in (*fields, "pr_number")}

    shared = Counter(_name_key(title) for title in titles.values())
    used = set(shared)
    session_notes: dict[str, str | None] = {}
    for sid, title in sorted(titles.items()):
        if sid not in contexts:
            continue
        if shared[_name_key(title)] > 1:
            title = _hashed_stem(title, sid)
        else:
            used.remove(_name_key(title))
        try:
            session_notes[sid] = _reserve_name(title, sid, used, vault / "Sessions", "session_id")
        except (OSError, ValueError):
            session_notes[sid] = None
            failed_ids.append(f"session:{_note_id(sid)}")

    # 1. Export session notes
    for sid, ctx in contexts.items():
        if session_notes[sid] is None:
            continue
        note_path = vault / "Sessions" / f"{session_notes[sid]}.md"
        if not should_write(note_path, "session", sid):
            continue

        # Get operations for this session
        ops = vector_store.get_session_operations(sid)

        # Get files touched
        file_interactions = list(
            cursor.execute(
                "SELECT DISTINCT file_path FROM file_interactions WHERE session_id = ?",
                (sid,),
            )
        )
        files = [r[0] for r in file_interactions]

        content = generate_session_note(ctx, ops, files, file_notes, plan_notes)
        write_note(note_path, content, "session", sid)

    # 2. Export file notes (top 100 most-interacted files)
    logger.info("Exporting %d file notes", len(file_notes))
    for fp, fname in file_notes.items():
        if fname is None:
            failed_ids.append(f"file:{_note_id(fp)}")
            continue
        note_path = vault / "Files" / f"{fname}.md"
        if not should_write(note_path, "file", fp):
            continue

        timeline = vector_store.get_file_timeline(fp, project=project, limit=50, exact=True)
        disambiguated = fname != _sanitize_filename(fp.split("/")[-1]) or bool(_LINE_BREAK.search(fp))
        content = generate_file_note(fp, timeline, disambiguated=disambiguated)
        write_note(note_path, content, "file", fp)

    # 3. Export plan notes
    for plan_name, stem in plan_notes.items():
        if stem is None:
            continue
        note_path = vault / "Plans" / f"{stem}.md"
        if not should_write(note_path, "plan", plan_name):
            continue

        sessions = vector_store.get_sessions_by_plan(plan_name=plan_name, project=project)
        if project and not sessions:
            continue
        content = generate_plan_note(plan_name, sessions, session_notes)
        write_note(note_path, content, "plan", plan_name)

    # 4. Generate dashboards
    dashboards = {
        "Recent Sessions": "recent",
        "Most Modified Files": "files",
        "Plans Overview": "plans",
    }
    for name, dtype in dashboards.items():
        note_path = vault / "Dashboards" / f"{name}.md"
        if not should_write(note_path, "dashboard", name):
            continue
        content = generate_dashboard(dtype)
        if content:
            write_note(note_path, content, "dashboard", name)

    result: Dict[str, int | list[str]] = dict(counts)
    if repaired_ids:
        result.update(repaired=len(repaired_ids), repaired_ids=repaired_ids)
    if failed_ids:
        result.update(failed=len(failed_ids), failed_ids=failed_ids)
    return result
