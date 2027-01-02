"""Source checks for four kinds of fault that came back in this repository.

Each rule reads the source tree only, one function at a time, and was red on the real code from before a
repair; the faults are named beside it. PLACES lists what stays for now: file, function, the exact expression
and how often it occurs there. One more is red. So is one less: then lower the number or delete the line.
"""

import ast
import re
from collections import Counter, namedtuple
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
Hit = namedtuple("Hit", "path function text line")


def call_name(node: ast.AST) -> str:
    func = node.func if isinstance(node, ast.Call) else None
    return getattr(func, "attr", getattr(func, "id", ""))


def parts(node: ast.AST) -> list:
    """What an f-string or a chain of + is made of: str for fixed text, a node for each value put in."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return parts(node.left) + parts(node.right)
    if isinstance(node, ast.JoinedStr):
        return [part for value in node.values for part in parts(value)]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return [node.value if isinstance(node, ast.FormattedValue) else node]


def is_text(node: ast.AST) -> bool:
    return isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Constant)) and any(isinstance(p, str) for p in parts(node))


class Scope:
    """An outermost function or method, or what stands outside all of them, and what flows into its names."""

    def __init__(self, name: str, tree: ast.AST, outer: "Scope | None" = None):
        self.name, self.tree, self.nodes = name, tree, []
        self.feeds: dict[str, list[ast.expr]] = {}
        todo = [tree]
        while todo:  # a node always comes before the nodes inside it
            self.nodes.append(todo.pop())
            todo += [n for n in ast.iter_child_nodes(self.nodes[-1]) if outer or not isinstance(n, FUNCTIONS)]
        for node in self.nodes:
            targets, values = [], [getattr(node, "value", None) or getattr(node, "iter", None)]
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif hasattr(node, "target"):  # the other assignments, loops and comprehensions
                targets = [node.target]
            elif call_name(node) in ("append", "extend", "insert", "update") and isinstance(node.func, ast.Attribute):
                targets, values = [node.func.value], [*node.args, *(k.value for k in node.keywords)]
            for target in targets:
                target = target.value if isinstance(target, ast.Subscript) else target
                for name_node in getattr(target, "elts", [target]):
                    if isinstance(name_node, ast.Name):
                        self.feeds.setdefault(name_node.id, []).extend(value for value in values if value)
        if outer:
            own = self.feeds.keys() | {node.arg for node in self.nodes if isinstance(node, ast.arg)}
            self.feeds |= {key: value for key, value in outer.feeds.items() if key not in own}

    def reach(self, *start: ast.AST) -> Iterator[ast.AST]:
        """The nodes of an expression and of all that flows into it."""
        todo, seen = list(start), set()
        while todo:
            for node in ast.walk(todo.pop()):
                yield node
                if isinstance(node, ast.Name) and node.id not in seen:
                    seen.add(node.id)
                    todo += self.feeds.get(node.id, [])

    def spell(self, node: ast.AST, seen: set[str] | None = None) -> str:
        """An expression as text; what flows into a name stands where the name comes first."""
        seen = set() if seen is None else seen
        if isinstance(node, ast.Name):
            feeds = [] if node.id in seen else self.feeds.get(node.id, [])
            seen.add(node.id)
            return " ".join([self.spell(feed, seen) for feed in feeds])
        if is_text(node):
            return "".join([part if isinstance(part, str) else self.spell(part, seen) for part in parts(node)])
        name = f"{call_name(node)}(" if isinstance(node, ast.Call) else ""
        return " ".join([name, *[self.spell(child, seen) for child in ast.iter_child_nodes(node)]])

    def made_by(self, node: ast.expr, rule: str, seen: frozenset = frozenset()) -> bool:
        """Whether a matching call made the value, whichever way it came; the name alone says nothing."""
        if isinstance(node, ast.IfExp):
            return all(self.made_by(arm, rule, seen) for arm in (node.body, node.orelse))
        if re.search(rule, ast.unparse(node)):
            return True
        if not isinstance(node, ast.Name) or node.id in seen:
            return False
        ways = [(feed, self.made_by(feed, rule, seen | {node.id})) for feed in self.feeds.get(node.id, [])]
        again = any(made and any(getattr(n, "id", "") == node.id for n in ast.walk(feed)) for feed, made in ways)
        return again or (bool(ways) and all(made for _, made in ways))


@cache
def scopes(path: Path) -> list[Scope]:
    module = Scope("<module>", ast.parse(path.read_text(encoding="utf-8")))
    inside = (child for node in module.nodes for child in ast.iter_child_nodes(node))
    return [module, *(Scope(child.name, child, module) for child in inside if isinstance(child, FUNCTIONS))]


def python(root: Path, word: str, *folders: str) -> Iterator[tuple[str, Scope]]:
    """Every scope of the Python files that hold the word."""
    for path in sorted(path for folder in folders for path in (root / folder).rglob("*.py")):
        if word in path.read_text(encoding="utf-8"):
            yield from ((path.relative_to(root).as_posix(), scope) for scope in scopes(path))


def line_hits(root: Path, path: Path, source: str, starts: list[int], functions: str) -> Iterator[Hit]:
    """Places in Swift or shell: the whole line, under the last function that began above it."""
    for start in starts:
        above = re.findall(functions, source[:start], re.M)
        text = " ".join(source[source.rfind("\n", 0, start) + 1 :].split("\n", 1)[0].split())
        yield Hit(path.relative_to(root).as_posix(), above[-1] if above else "", text, source.count("\n", 0, start) + 1)


def swift_hits(root: Path, rule: str) -> Iterator[Hit]:
    for path in sorted((root / "brain-bar/Sources").rglob("*.swift")):
        if not path.is_symlink():  # the daemon target shares files with the app
            source = path.read_text(encoding="utf-8")
            yield from line_hits(root, path, source, [m.start() for m in re.finditer(rule, source)], r"\bfunc (\w+)")


# 1. A path put into an SQLite address by hand.
# Repaired one place at a time in 1.6.45, 1.6.46 and 1.6.47. Use sqlite_uri.readonly_uri or Path.as_uri().
# Read: what reaches a connection that takes addresses, and text with ?mode= behind the path, child programs too.
def unescaped_sqlite_address(root: Path) -> Iterator[Hit]:
    nested = re.compile(r"""file:(?:\{[^}]*\}|%s|["']\s*\+)[^\n]*\?(?:mode|immutable|cache|nolock|vfs)=""")
    for path, scope in python(root, "file:", "src", "scripts", "hooks"):
        opened, seen = set(), set()
        for node in scope.nodes:
            if isinstance(node, ast.Call) and re.search(r"\buri=(?!False)|OPEN_URI", ast.unparse(node)):
                names = [k.value for k in node.keywords if k.arg in ("database", "filename")]
                opened.update(id(n) for n in scope.reach(*node.args[:1], *names))
        for node in scope.nodes:
            pieces = parts(node) if is_text(node) else []
            for before, value, after in zip(["", *pieces], pieces, [*pieces[1:], ""]):
                if isinstance(value, str) or before not in ("file:", "file://") or id(value) in seen:
                    continue
                seen.add(id(value))
                read = id(node) in opened or (isinstance(after, str) and re.match(r"\?\w+=", after))
                if read and not scope.made_by(value, r"\bquote\("):
                    yield Hit(path, scope.name, ast.unparse(node), node.lineno)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and (found := nested.search(node.value)):
                yield Hit(path, scope.name, found[0], node.lineno)
    yield from swift_hits(root, r"file:\\\([^)]*\)[^\n]*\?(?:mode|immutable)=")


# 2. A pipe into a reader that stops early, in a script with pipefail.
# The writer then dies of SIGPIPE and the whole pipe counts as failed: "found" reads as "not found", and with
# set -e the script ends. Repaired in 1.6.50 (updater) and twice in 1.6.51 (installer, running backup).
# Read from a here-string, or test the captured text. Fine: fixed text from printf or echo, awk's END.
def early_reader_in_pipefail(root: Path) -> Iterator[Hit]:
    pipe = r"(?<![|])\|\s*(?:\\\n\s*)?(?:command\s+|/usr/bin/|/bin/)?"
    option = r"(?:\s+-e\s+(?:'[^']*'|\"[^\"]*\"|\S+)|\s+-[\w-]+(?:\s+\d+)?)*?"
    readers = [
        rf"{pipe}[ef]?grep\b{option}\s+(?:-[a-zA-Z]*[qm]|--quiet|--silent)",
        rf"{pipe}(?:head\b|sed\b[^|\n]*?(?:\d|/|\$|;|'|\{{)\s*q\b)",
    ]
    awk, no_end = rf"{pipe}awk\b(?:[^'|\n]|\\\n|'[^']*')*", r"(?s)END\s*\{.*?\}"
    fixed = re.compile(r"""\b(?:printf|echo)(?:[ \t]+(?:'[^']*'|"[^"$`]*"|[\w%./:=,+-]+))*[ \t]*\Z""")
    paths = [*(root / "scripts").rglob("*.sh"), *(root / "brain-bar").glob("*.sh"), *(root / ".githooks").glob("*")]
    for path in sorted(paths):
        source = re.sub(r"(?m)^[ \t]*#.*$", "", path.read_text(encoding="utf-8"))  # no comments, same line count
        if not re.search(r"(?m)^\s*set\s.*pipefail", source):
            continue
        starts = [match.start() for rule in readers for match in re.finditer(rule, source)]
        starts += [m.start() for m in re.finditer(awk, source) if re.search(r"\bexit\b", re.sub(no_end, "", m[0]))]
        starts = [start for start in starts if not fixed.search(source[source.rfind("\n", 0, start) + 1 : start])]
        yield from line_hits(root, path, source, starts, r"^\s*(?:function\s+)?(\w+)\s*\(\)\s*\{")


# 3. A value searched with LIKE whose own _ and % count as wildcards.
# Repaired in 1.6.46 (entity names) and 1.6.47 (file history, topic chains). Escape the value and write ESCAPE.
# Read: calls that hand over SQL with LIKE ? and, beside it, values built with % in the same function.
def unescaped_like(root: Path) -> Iterator[Hit]:
    bound = re.compile(r"\bLIKE\s+(?:\w+\()*(?:\?\d*|:\w+)", re.I)
    bare = re.compile(bound.pattern + r"\)*(?![\w)]|\s+ESCAPE\b)", re.I)
    escaped = r"escape_like\w*\(|\.replace\('%'.*\.replace\('_'|\.replace\('_'.*\.replace\('%'"
    for path, scope in python(root, "LIKE", "src", "scripts", "hooks"):
        seen: set[int] = set()
        texts = (n.value for n in scope.reach(scope.tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
        for call in scope.nodes if any("LIKE" in text for text in texts) else ():
            values = [*call.args, *(k.value for k in call.keywords)] if isinstance(call, ast.Call) else []
            if len(values) < 2 or not bound.search(sql := scope.spell(values[0])):
                continue
            bindings = []
            params = values[1]
            feeds = scope.feeds.get(params.id, []) if isinstance(params, ast.Name) else []
            for item in feeds or [params]:
                if isinstance(item, (ast.Tuple, ast.List)):
                    for match in bound.finditer(sql):
                        index = sql.count("?", 0, match.start())
                        if index < len(item.elts):
                            bindings.append((item.elts[index], bare.match(sql, match.start())))
                elif isinstance(item, (ast.Dict, ast.DictComp)):
                    pairs = zip(item.keys, item.values) if isinstance(item, ast.Dict) else [(item.key, item.value)]
                    for key, value in pairs:
                        prefix = parts(key)[0] if key else None
                        for match in bound.finditer(sql):
                            name = match[0].partition(":")[2]
                            if name == prefix or (isinstance(key, ast.JoinedStr) and name.startswith(prefix)):
                                bindings.append((value, bare.match(sql, match.start())))
                else:
                    # Paired SQL and parameter appends, as in search_repo.
                    texts = (n for n in scope.reach(values[0]) if isinstance(n, ast.Constant))
                    clauses = [
                        n for n in texts if isinstance(n.value, str) and "?" in n.value and n.lineno <= item.lineno
                    ]
                    clause = max(clauses, key=lambda n: n.lineno).value if clauses else sql
                    if bound.search(clause):
                        bindings.append((item, bare.search(clause)))
            for node, no_escape in ((n, flag) for v, flag in bindings for n in scope.reach(v)):
                pieces = parts(node) if is_text(node) and id(node) not in seen else []
                if any(isinstance(piece, str) and "%" in piece for piece in pieces):
                    seen.update(id(inner) for inner in ast.walk(node))
                    put_in = [piece for piece in pieces if not isinstance(piece, str)]
                    if put_in and (no_escape or not all(scope.made_by(value, escaped) for value in put_in)):
                        yield Hit(path, scope.name, ast.unparse(node), node.lineno)
    yield from swift_hits(root, r"\bLIKE\s+\?\d*(?!\d|\s+ESCAPE)")


# 4. Archived, replaced or merged notes shown as current ones.
# Each query that hands note text to an agent needs the whole lifecycle condition: the three columns, or what
# brainlayer.archive_lifecycle makes, straight or through a function of the file.
# Repaired in #1670 (session start), 1.6.39 (entity cards) and 1.6.47 (facts).
SERVING = ("src/brainlayer/mcp/", "src/brainlayer/kg_repo.py", "src/brainlayer/search_repo.py", "hooks/")


def retired_notes_served(root: Path) -> Iterator[Hit]:
    query = re.compile(r"\bSELECT\b((?:(?!\bFROM\b).)*)\bFROM\b(?:(?!\bSELECT\b).)*", re.S | re.I)
    columns = [rf"(?i)\b{name}\s+IS\s+NULL" for name in ("superseded_by", "aggregated_into", "archived_at")]
    for path, scope in python(root, "chunks", "src", "hooks"):
        if not path.startswith(SERVING):
            continue
        users = [s.name for s in scopes(root / path) if any("lifecycle_active_" in call_name(n) for n in s.nodes)]
        shared = r"\b(?:" + "|".join([r"lifecycle_active_\w+", *users]) + r")\("
        seen: set[int] = set()
        for node in scope.nodes:
            if id(node) in seen or not is_text(node):
                continue
            seen.update(id(inner) for inner in ast.walk(node))
            raw = "".join(part if isinstance(part, str) else f"{{{ast.unparse(part)}}}" for part in parts(node))
            if not re.search(r"(?i)\bSELECT\b", raw):
                continue
            sql = scope.spell(node)
            if any(
                re.search(r"(?i)\b(?:FROM|JOIN)\s+chunks\b", found[0])
                and re.search(r"\b(?:content|summary)\b|\*", re.sub(r"(?i)\b(count|length)\s*\([^()]*\)", "", found[1]))
                and not re.search(shared, arm)
                and not all(re.search(column, arm) for column in columns)
                for arm in re.split(r"(?i)\bUNION(?:\s+ALL)?\b", sql)
                for found in query.finditer(arm)
            ):
                yield Hit(path, scope.name, " ".join(raw.split()), node.lineno)


RULES = (unescaped_sqlite_address, early_reader_in_pipefail, unescaped_like, retired_notes_served)
# rule number ;; file ;; function ;; expression ;; why it stays. An open fault waits for its repair in product code.
PLACES = r"""
early_reader_in_pipefail 1 ;; scripts/brainlayer-update-brainbar.sh ;; verify ;; canonical_version="$("$canonical_cli" --version 2>/dev/null | awk 'NF {print $NF; exit}' || true)" ;; one short version line, and `|| true` takes the status
early_reader_in_pipefail 1 ;; scripts/brainlayer-version-check.sh ;; latest_git_tag ;; git_package_root tag --list 'v[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname 2>/dev/null | head -n 1 ;; a list of release tags, far below the 16 KiB a pipe holds
unescaped_like 1 ;; hooks/brainlayer-prompt-search.py ;; get_session_context ;; f'%{session_id}%' ;; Claude Code's own session id, a UUID
unescaped_like 1 ;; src/brainlayer/mcp/tags_handler.py ;; _suggest_tags ;; '%' + kw + '%' ;; letters, digits and - only, by the expression that cuts it
unescaped_like 1 ;; scripts/quarantine_noise.py ;; _fetch_candidates ;; f'brainbar-{prefix}%' ;; fixed hexadecimal prefixes in the same file
retired_notes_served 1 ;; hooks/brainlayer-prompt-search.py ;; get_session_context ;; SELECT content FROM chunks WHERE source_file LIKE ? AND content_type = 'user_message' ORDER BY created_at DESC LIMIT ? ;; the session's own last questions, for keywords
retired_notes_served 1 ;; hooks/brainlayer-session-start.py ;; recent_notes ;; SELECT julianday(c.created_at), date(c.created_at), julianday('now') - julianday(c.created_at), CASE WHEN c.project IN (?, ?) AND {active_sql} THEN substr(c.content, 1, 800) END, c.id, c.content_type, {tags} FROM chunks c {hint} WHERE c.source = ? ORDER BY c.rowid DESC LIMIT ? ;; main hands over the shared condition, and the text of a retired note is left out
retired_notes_served 1 ;; src/brainlayer/search_repo.py ;; get_all_chunks ;; SELECT id, content, metadata, source_file, project, content_type FROM chunks LIMIT ? ;; word statistics of the dashboard, not an answer
retired_notes_served 1 ;; src/brainlayer/search_repo.py ;; get_context ;; SELECT conversation_id, position, content, metadata, content_type, tags, chunk_origin, project, source_file, {source_class_select} FROM chunks WHERE id = ? ;; a note asked for by its id
retired_notes_served 1 ;; src/brainlayer/search_repo.py ;; get_context ;; SELECT id, content, position, content_type, tags, chunk_origin, project, source_file, {source_class_select} FROM chunks WHERE conversation_id = ? AND position BETWEEN ? AND ? ORDER BY position ;; the conversation around that note
"""
KNOWN: dict[Callable, dict[tuple[str, ...], tuple[int, str]]] = {rule: {} for rule in RULES}
for entry in PLACES.strip().splitlines():
    head, *place, reason = entry.split(" ;; ")
    KNOWN[globals()[head.split()[0]]][tuple(place)] = (int(head.split()[1]), reason)


def judge(rule: Callable, root: Path) -> tuple[list[str], list[str]]:
    """What the tree has more than PLACES allows, and what PLACES allows more than the tree has."""
    hits = list(rule(root))
    count = Counter(hit[:3] for hit in hits)
    allowed = Counter({place: number for place, (number, _) in KNOWN[rule].items()})
    lines = {place: [hit.line for hit in hits if hit[:3] == place] for place in count}
    scopes.cache_clear()
    return [f"{p[0]}:{lines[p]} {p[1:]}" for p in count - allowed], [str(p) for p in allowed - count]


@pytest.mark.parametrize("rule", RULES, ids=lambda rule: rule.__name__)
def test_past_fault_stays_out(rule):
    new, gone = judge(rule, ROOT)
    assert not new, f"{rule.__name__}: see the comment above the rule in {Path(__file__).name}:\n" + "\n".join(new)
    assert not gone, "repaired or gone, lower or delete these lines of PLACES:\n" + "\n".join(gone)
    moved = [place for place in ("scripts", "brain-bar/Sources", *SERVING) if not (ROOT / place).exists()]
    assert not moved, "a rule reads nothing there any more"
    excused = [reason for known in KNOWN.values() for _, reason in known.values() if reason[:10] != "open fault"]
    assert len(excused) <= 10 and all(excused)


PY, SH, SWIFT = "src/brainlayer/mcp/planted.py", "scripts/planted.sh", "brain-bar/Sources/BrainBar/Planted.swift"
SET = "set -euo pipefail\n"
LIKE = 'def f(c, p, n):\n c.execute("SELECT 1 FROM t WHERE p LIKE ?", '
ESCAPE = LIKE.replace("?", "? ESCAPE '!'")
NOTES = "SELECT content FROM chunks WHERE "
ACTIVE = "superseded_by IS NULL AND aggregated_into IS NULL AND archived_at IS NULL"
# The first block is how the real faults were written, and near relatives; the second is how right code is written.
RED = [
    (unescaped_like, PY, ESCAPE + '(f"%{escape_like(p) if safe else p}%",))'),
    (retired_notes_served, PY, f'c.execute("{NOTES}{ACTIVE} UNION ALL SELECT content FROM chunks")'),
    (unescaped_sqlite_address, PY, 'sqlite3.connect(f"file:{path}?mode=ro", uri=True)'),
    (unescaped_sqlite_address, PY, 'sqlite3.connect(f"file://{path}?mode=ro", uri=True)'),
    (unescaped_sqlite_address, PY, 'uri = "file:" + str(db)\napsw.Connection(uri, flags=apsw.SQLITE_OPEN_URI)'),
    (unescaped_sqlite_address, PY, """script = "sqlite3.connect('file:'+path+'?mode=ro', uri=True)\""""),
    (unescaped_sqlite_address, SWIFT, r'let uri = "file:\(path)?mode=ro"'),
    (early_reader_in_pipefail, SH, SET + 'if ! printf \'%s\' "$out" | grep -Fxq "$want"; then exit 1; fi'),
    (early_reader_in_pipefail, SH, SET + "pgrep -fl job | grep -vE 'a|b' | grep -E -e job -q"),
    (early_reader_in_pipefail, SH, SET + "launchctl print x \\\n  | awk -F'= ' '/pid/ { print $2; exit }'"),
    (early_reader_in_pipefail, SH, SET + "{ log show; printf 'end\\n'; } | head -n 1"),
    (unescaped_like, PY, LIKE.replace("p,", "like_term,") + '("%" + like_term + "%",))'),
    (unescaped_like, PY, ESCAPE + '(f"%{p}%",))'),
    (unescaped_like, PY, LIKE + '(f"%{escape_like(p)}%",))'),
    (unescaped_like, PY, 'W = ["lower(p) LIKE lower(?)"]\ndef f(c, p):\n v = []\n v.append(f"{p} %")\n c.run(W, v)'),
    (unescaped_like, SWIFT, 'let sql = "WHERE name LIKE ?1 LIMIT 1"'),
    (retired_notes_served, PY, 'def f(c):\n c.execute("SELECT c.content FROM e JOIN chunks c ON c.id = e.id")'),
    (retired_notes_served, PY, f'async def f(c, active_sql):\n c.execute(f"{NOTES}{{active_sql}}")'),
    (retired_notes_served, PY, f'def f(c):\n c.execute("{NOTES}archived_at IS NULL")'),
    (retired_notes_served, PY, f'def f(c):\n c.execute("{NOTES}{ACTIVE}")\n c.execute("SELECT content FROM chunks")'),
]
GREEN = [
    (unescaped_like, PY, LIKE.replace("LIKE ?", "LIKE ? AND note=?") + '("a%", f"{n}% done"))'),
    (unescaped_like, PY, ESCAPE + '(f"%{escape_like(p) if safe else escape_like(n)}%",))'),
    (unescaped_sqlite_address, PY, 'name = quote(str(path))\nsqlite3.connect(f"file:{name}?mode=ro", uri=True)'),
    (unescaped_sqlite_address, PY, 'log.info(f"file:{path}")\nsqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)'),
    (early_reader_in_pipefail, SH, "pgrep -fl x | grep -q ."),
    (early_reader_in_pipefail, SH, SET + "# never x | grep -q y\nps | awk '{ n++ } END { exit !n }'"),
    (early_reader_in_pipefail, SH, SET + "grep -q x <<<\"$out\"; first=$(printf 'one line\\n' | head -n 1)"),
    (unescaped_like, PY, ESCAPE + '(f"%{escape_like(p)}%",))'),
    (unescaped_like, PY, LIKE + '("a%",))\n print(f"{n}%")\n c.execute("UPDATE job SET note = ?", (f"{n}% done",))'),
    (unescaped_like, SWIFT, r'let sql = "WHERE name LIKE ?1 ESCAPE \'\\\\\' LIMIT 1"'),
    (retired_notes_served, PY, f'def f(c):\n c.execute("{NOTES}{ACTIVE}")'),
    (retired_notes_served, PY, f'def f(c):\n w = lifecycle_active_clauses()\n c.execute(f"{NOTES}{{and_(w)}}")'),
    (retired_notes_served, PY, 'def f(c):\n c.execute("SELECT count(content), COUNT(*) FROM chunks")'),
]


@pytest.mark.parametrize(("rule", "path", "source", "red"), [(*c, True) for c in RED] + [(*c, False) for c in GREEN])
def test_planted_source(tmp_path, rule, path, source, red):
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(source, encoding="utf-8")
    assert bool(list(rule(tmp_path))) is red


@pytest.mark.parametrize("extra", ["def third(db_path):\n    {}\n\n\n{}", "{1}    {0}\n"], ids=["new", "same function"])
def test_one_more_of_a_known_fault_is_red(tmp_path, extra):
    hook, known = "hooks/brainlayer-prompt-search.py", "def run_fts_search(db_path, keywords, limit):\n"
    source = (ROOT / hook).read_text(encoding="utf-8")
    planted = extra.format('sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)', known)
    (tmp_path / "hooks").mkdir()
    (tmp_path / hook).write_text(source.replace(known, planted), encoding="utf-8")
    assert len(judge(unescaped_sqlite_address, tmp_path)[0]) == 1


def test_retired_projection_is_pinned(tmp_path):
    hook = Path("hooks/brainlayer-session-start.py")
    (tmp_path / hook).parent.mkdir()
    source = (ROOT / hook).read_text()
    (tmp_path / hook).write_text(source.replace("AND {active_sql}", "", 1))
    assert judge(retired_notes_served, tmp_path)[0]
