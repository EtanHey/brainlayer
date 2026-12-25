"""Static CI guard for the JSONL backup retention invariant introduced in PR #815.

Behavior tests prove today's examples. This guard also pins the production call graph so a
future refactor cannot keep the fixtures green while bypassing the surviving-copy evidence.
It deliberately proves call-graph shape and the specific md5 producer/consumer seam from #815;
it is not general data-flow analysis. Behavioral tests own proof that runtime values are populated.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

REFACTOR_GUIDANCE = (
    "PR #815 shipped an integrity check that could never execute while its tests passed. "
    "If you refactored deliberately, UPDATE this guard; do not delete it."
)


def _with_refactor_guidance(errors: list[str]) -> list[str]:
    return [*errors, REFACTOR_GUIDANCE] if errors else errors


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | None:
    definitions = [
        node for node in getattr(tree, "body", []) if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return definitions[0] if len(definitions) == 1 else None


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _calls(function: ast.FunctionDef, name: str) -> list[ast.Call]:
    return [node for node in ast.walk(function) if isinstance(node, ast.Call) and _call_name(node) == name]


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _inside_statically_dead_branch(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    child = node
    while parent := parents.get(child):
        if isinstance(parent, ast.If) and isinstance(parent.test, ast.Constant):
            if parent.test.value is False and child in parent.body:
                return True
            if parent.test.value is True and child in parent.orelse:
                return True
        child = parent
    return False


def _has_reachable_compare(
    function: ast.FunctionDef,
    *,
    operator: type[ast.cmpop],
    terms: tuple[str, ...],
    parents: dict[ast.AST, ast.AST],
) -> bool:
    for node in ast.walk(function):
        if not isinstance(node, ast.Compare) or not any(isinstance(op, operator) for op in node.ops):
            continue
        if _inside_statically_dead_branch(node, parents):
            continue
        rendered = ast.unparse(node)
        if all(term in rendered for term in terms):
            return True
    return False


def _has_exact_false_rejection(
    function: ast.FunctionDef,
    *,
    condition: str,
    parents: dict[ast.AST, ast.AST],
) -> bool:
    expected = ast.parse(condition, mode="eval").body
    for node in ast.walk(function):
        if not isinstance(node, ast.If) or _inside_statically_dead_branch(node, parents):
            continue
        if ast.dump(node.test, include_attributes=False) != ast.dump(expected, include_attributes=False):
            continue
        if len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
            continue
        if isinstance(node.body[0].value, ast.Constant) and node.body[0].value.value is False:
            return True
    return False


def _hashes_the_live_source(function: ast.FunctionDef | None) -> bool:
    """Every return is a digest of the bytes on disk now: the file, or a store with its log."""
    returned = (
        [ast.unparse(node.value) for node in ast.walk(function) if isinstance(node, ast.Return)] if function else []
    )
    return sorted(returned) == ["_sha256_file(candidate.path)", "session_stores.live_digest(candidate.path)"]


def _passes_live_inventory(call: ast.Call) -> bool:
    if any(
        keyword.arg == "surviving_archives"
        and isinstance(keyword.value, ast.Name)
        and keyword.value.id == "surviving_archives"
        for keyword in call.keywords
    ):
        return True
    return len(call.args) >= 3 and isinstance(call.args[2], ast.Name) and call.args[2].id == "surviving_archives"


def _is_exact_verified_upload_gate(node: ast.If) -> bool:
    expected = ast.parse('result["verified"] and upload', mode="eval").body
    return ast.dump(node.test, include_attributes=False) == ast.dump(expected, include_attributes=False)


def _is_verification_update(statement: ast.stmt) -> bool:
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return False
    call = statement.value
    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "result"
        and call.func.attr == "update"
        and len(call.args) == 1
    ):
        return False
    return isinstance(call.args[0], ast.Call) and _call_name(call.args[0]) == "verify_jsonl_bundle"


def _calls_in_statements(statements: list[ast.stmt]) -> list[ast.Call]:
    return [child for statement in statements for child in ast.walk(statement) if isinstance(child, ast.Call)]


def _direct_expression_call(statement: ast.stmt, name: str) -> ast.Call | None:
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return None
    return statement.value if _call_name(statement.value) == name else None


def _allowed_coverage_return(node: ast.Return, parents: dict[ast.AST, ast.AST]) -> bool:
    if isinstance(node.value, ast.Constant) and node.value.value is False:
        return True
    if isinstance(node.value, ast.Compare):
        rendered = ast.unparse(node.value)
        return (
            any(isinstance(operator, ast.Eq) for operator in node.value.ops)
            and "recorded_hash" in rendered
            and "_source_sha256(candidate)" in rendered
        )
    if not (isinstance(node.value, ast.Constant) and node.value.value is True):
        return False
    parent = parents.get(node)
    if not isinstance(parent, ast.If) or node not in parent.body:
        return False
    expected = ast.parse("surviving_archives is None", mode="eval").body
    return ast.dump(parent.test, include_attributes=False) == ast.dump(expected, include_attributes=False)


def _has_exact_single_assignment(
    function: ast.FunctionDef,
    *,
    target: str,
    expression: str,
    parents: dict[ast.AST, ast.AST],
) -> bool:
    stores = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == target
    ]
    if len(stores) != 1:
        return False
    assignment = parents.get(stores[0])
    if not isinstance(assignment, ast.Assign) or assignment.targets != [stores[0]]:
        return False
    expected = ast.parse(expression, mode="eval").body
    return ast.dump(assignment.value, include_attributes=False) == ast.dump(expected, include_attributes=False)


def _keyword_matches(call: ast.Call, *, name: str, expression: str) -> bool:
    expected = ast.parse(expression, mode="eval").body
    return any(
        keyword.arg == name
        and ast.dump(keyword.value, include_attributes=False) == ast.dump(expected, include_attributes=False)
        for keyword in call.keywords
    )


def _upload_requests_md5(function: ast.FunctionDef) -> bool:
    for call in _calls(function, "post"):
        if not call.args or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
            continue
        fields = parse_qs(urlsplit(call.args[0].value).query).get("fields", [])
        if any("md5Checksum" in value.split(",") for value in fields):
            return True
    return False


def _has_trash_update(function: ast.FunctionDef) -> bool:
    for call in _calls(function, "update"):
        for keyword in call.keywords:
            if keyword.arg != "body" or not isinstance(keyword.value, ast.Dict):
                continue
            for key, value in zip(keyword.value.keys, keyword.value.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "trashed"
                    and isinstance(value, ast.Constant)
                    and value.value is True
                ):
                    return True
    return False


def _is_drive_files_resource(expression: ast.AST) -> bool:
    if isinstance(expression, ast.NamedExpr):
        return _is_drive_files_resource(expression.value)
    if not isinstance(expression, ast.Call):
        return False
    return isinstance(expression.func, ast.Attribute) and expression.func.attr == "files"


def _is_getattr_delete(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "delete"
    )


def _mentions_drive_files_endpoint(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Constant)
        and isinstance(child.value, str)
        and "googleapis.com/drive/v3/files" in child.value
        for child in ast.walk(node)
    )


def _keyword_value(call: ast.Call, name: str) -> ast.AST | None:
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _http_delete_targets_drive(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and call.func.attr == "delete":
        url = call.args[0] if call.args else _keyword_value(call, "url")
        return url is not None and _mentions_drive_files_endpoint(url)
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "request"):
        return False
    method = call.args[0] if call.args else _keyword_value(call, "method")
    url = call.args[1] if len(call.args) >= 2 else _keyword_value(call, "url")
    return (
        isinstance(method, ast.Constant)
        and isinstance(method.value, str)
        and method.value.upper() == "DELETE"
        and url is not None
        and _mentions_drive_files_endpoint(url)
    )


def drive_hard_delete_lines(tree: ast.AST, *, strict_backup_module: bool) -> list[int]:
    """Locate remote hard-delete references with fail-closed backup-module rules."""
    parents = _parent_map(tree)
    matches: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "delete":
            parent = parents.get(node)
            if (
                strict_backup_module
                or _is_drive_files_resource(node.value)
                or (isinstance(parent, ast.Call) and parent.func is node and _http_delete_targets_drive(parent))
            ):
                matches.add(node.lineno)
        elif _is_getattr_delete(node):
            assert isinstance(node, ast.Call)
            if strict_backup_module or _is_drive_files_resource(node.args[0]):
                matches.add(node.lineno)
        elif isinstance(node, ast.Call) and _http_delete_targets_drive(node):
            matches.add(node.lineno)
    return sorted(matches)


def _module_assigns_false(tree: ast.Module, name: str) -> bool:
    assignments = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    ]
    return (
        len(assignments) == 1 and isinstance(assignments[0].value, ast.Constant) and assignments[0].value.value is False
    )


def _drive_resource_reference(node: ast.AST, aliases: set[str]) -> bool:
    return (
        _is_drive_files_resource(node)
        or isinstance(node, ast.Name)
        and node.id in aliases
        or isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in aliases
    )


def inspect_backup_daily_retention_invariant(source: str, *, policy_module: bool = False) -> list[str]:
    """Orc 2026-11-22: database retention has no Drive mutation authority."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"backup_daily.py is not valid Python: {exc}"]

    errors: list[str] = []
    pruner = _function(tree, "prune_drive_backups")
    if pruner is None and not policy_module:
        return ["required retention function is missing: prune_drive_backups"]
    if drive_hard_delete_lines(tree, strict_backup_module=True):
        errors.append("backup_daily retention must not hard-delete Drive objects")
    # Track resource aliases as well as direct references, including method aliases
    # and getattr. This is a deliberately conservative shape guard, not arbitrary
    # Python data-flow analysis; the write-refusing service fixtures cover execution.
    resources = {
        node.arg
        for node in ast.walk(tree)
        if isinstance(node, ast.arg) and node.arg in {"files", "resource", "drive_files"}
    }
    for _ in range(len(list(ast.walk(tree)))):
        before = resources.copy()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                value = node.value
                if (
                    _drive_resource_reference(value, resources)
                    or isinstance(value, ast.Attribute)
                    and value.attr == "files"
                ):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    resources.update(target.id for target in targets if isinstance(target, ast.Name))
        if resources == before:
            break
    for node in ast.walk(tree):
        # Cross-lane retention helpers are outside this module's authority. Reject
        # imports/references too, so renaming the imported function cannot hide it.
        if (
            isinstance(node, ast.ImportFrom)
            and "jsonl_backup" in (node.module or "")
            or isinstance(node, ast.alias)
            and "jsonl_backup" in node.name
            or isinstance(node, ast.Attribute)
            and node.attr == "_prune_drive_backups_to_trash"
            or isinstance(node, ast.Name)
            and node.id == "_prune_drive_backups_to_trash"
        ):
            errors.append(f"database retention must not reference JSONL Drive helpers (line {node.lineno})")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"update", "patch", "delete", "emptyTrash"} and any(
                keyword.arg in {"fileId", "supportsAllDrives", "addParents", "removeParents", "body"}
                for keyword in node.keywords
            ):
                errors.append(
                    f"database retention must not write through a Drive resource parameter (line {node.lineno})"
                )
        if isinstance(node, ast.Attribute) and node.attr in {"update", "delete", "patch", "emptyTrash"}:
            if _drive_resource_reference(node.value, resources):
                errors.append(f"backup_daily must not mutate Drive objects (line {node.lineno})")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
        ):
            target, operation = node.args[:2]
            if (
                _drive_resource_reference(target, resources)
                and isinstance(operation, ast.Constant)
                and operation.value in {"update", "delete", "patch", "emptyTrash"}
            ):
                errors.append(f"backup_daily must not reference Drive writes (line {node.lineno})")
        if isinstance(node, ast.Call) and _mentions_drive_files_endpoint(node):
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"patch", "delete"}:
                errors.append(f"backup_daily must not send Drive mutation HTTP methods (line {node.lineno})")
            method = node.args[0] if _call_name(node) == "request" and node.args else _keyword_value(node, "method")
            if isinstance(method, ast.Constant) and str(method.value).upper() in {"DELETE", "PATCH", "PUT"}:
                errors.append(f"backup_daily must not send Drive mutation HTTP methods (line {node.lineno})")
    if policy_module:
        return errors
    if not _module_assigns_false(tree, "DRIVE_RETENTION_ENABLED"):
        errors.append("backup_daily Drive retention must stay disabled")
    enabled = _function(tree, "_drive_retention_enabled")
    if (
        enabled is None
        or len(enabled.body) != 1
        or not isinstance(enabled.body[0], ast.Return)
        or not isinstance(enabled.body[0].value, ast.Constant)
        or enabled.body[0].value.value is not False
    ):
        errors.append("environment flags must not enable backup_daily Drive retention")
    return errors


def inspect_jsonl_retention_invariant(source: str, *, backup_daily_source: str) -> list[str]:
    """Return deterministic violations of the PR #815 surviving-copy contract."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"jsonl_backup.py is not valid Python: {exc}"]

    try:
        backup_daily_tree = ast.parse(backup_daily_source)
    except SyntaxError as exc:
        return [f"backup_daily.py is not valid Python: {exc}"]

    errors: list[str] = inspect_backup_daily_retention_invariant(backup_daily_source)
    if drive_hard_delete_lines(tree, strict_backup_module=True):
        errors.append("JSONL retention must not hard-delete Drive objects")
    state_matches = _function(tree, "_state_matches")
    select_candidates = _function(tree, "_select_backup_candidates")
    update_state = _function(tree, "_update_state_for_uploaded")
    run_backup = _function(tree, "run_backup")
    trash_pruner = _function(tree, "_prune_drive_backups_to_trash")
    upload_file = _function(backup_daily_tree, "upload_file_to_drive_raw")
    required = {
        "_state_matches": state_matches,
        "_select_backup_candidates": select_candidates,
        "_update_state_for_uploaded": update_state,
        "run_backup": run_backup,
        "_prune_drive_backups_to_trash": trash_pruner,
        "upload_file_to_drive_raw": upload_file,
    }
    for name, function in required.items():
        if function is None:
            errors.append(f"required retention function is missing: {name}")
    if errors:
        return _with_refactor_guidance(errors)

    assert state_matches is not None
    assert select_candidates is not None
    assert update_state is not None
    assert run_backup is not None
    assert trash_pruner is not None
    assert upload_file is not None
    parents = _parent_map(tree)

    if not _has_exact_single_assignment(
        state_matches,
        target="recorded_md5",
        expression='entry.get("archive_md5")',
        parents=parents,
    ):
        errors.append("coverage must read the recorded archive md5 from persisted state")

    if not _has_exact_false_rejection(
        state_matches,
        condition="not isinstance(archive_id, str) or archive_id not in surviving_archives",
        parents=parents,
    ):
        errors.append("coverage must reject archive IDs absent from the live Drive inventory")
    if not _has_exact_false_rejection(
        state_matches,
        condition="not isinstance(live_md5, str) or live_md5 != recorded_md5",
        parents=parents,
    ):
        errors.append("coverage must reject a surviving Drive object whose archived bytes changed")
    if not _has_reachable_compare(
        state_matches,
        operator=ast.Eq,
        terms=("recorded_hash", "_source_sha256(candidate)"),
        parents=parents,
    ) or not _hashes_the_live_source(_function(tree, "_source_sha256")):
        errors.append("coverage must compare the live source bytes with the archived source digest")
    if any(
        not _allowed_coverage_return(node, parents)
        for node in ast.walk(state_matches)
        if isinstance(node, ast.Return) and not _inside_statically_dead_branch(node, parents)
    ):
        errors.append("every successful coverage path must require surviving-copy evidence")

    select_calls = _calls(select_candidates, "_state_matches")
    if not select_calls or not any(_passes_live_inventory(call) for call in select_calls):
        errors.append("candidate selection must pass the live Drive inventory into the coverage predicate")

    list_calls = _calls(run_backup, "_list_surviving_archives")
    selection_calls = _calls(run_backup, "_select_backup_candidates")
    if (
        not list_calls
        or not selection_calls
        or min(call.lineno for call in list_calls) >= min(call.lineno for call in selection_calls)
    ):
        errors.append("run_backup must list surviving Drive objects before selecting covered files")
    elif not any(_passes_live_inventory(call) for call in selection_calls):
        errors.append("run_backup must hand its live Drive inventory to candidate selection")

    verified_gates = [
        node for node in ast.walk(run_backup) if isinstance(node, ast.If) and _is_exact_verified_upload_gate(node)
    ]
    verified_gate = verified_gates[0] if len(verified_gates) == 1 and verified_gates[0] in run_backup.body else None
    verification_indexes = [
        index for index, statement in enumerate(run_backup.body) if _is_verification_update(statement)
    ]
    gate_index = run_backup.body.index(verified_gate) if verified_gate is not None else None
    if len(verification_indexes) != 1 or gate_index != verification_indexes[0] + 1:
        errors.append("verified-upload deletion gate must consume the bundle verification result without override")
    safe_calls = _calls_in_statements(verified_gate.body) if verified_gate is not None else []

    persistence: list[tuple[int, ast.Call, ast.Call]] = []
    if verified_gate is not None:
        for index, statement in enumerate(verified_gate.body):
            atomic_write = _direct_expression_call(statement, "_atomic_write_json")
            if atomic_write is None:
                continue
            updates = [
                child
                for child in ast.walk(atomic_write)
                if isinstance(child, ast.Call) and _call_name(child) == "_update_state_for_uploaded"
            ]
            if len(updates) == 1:
                persistence.append((index, atomic_write, updates[0]))

    required_state_keywords = {"archive_id", "archive_md5", "digests"}
    if not persistence or not any(
        required_state_keywords <= {keyword.arg for keyword in call.keywords if keyword.arg}
        for _, _, call in persistence
    ):
        errors.append("uploaded state must persist archive identity, archive bytes, and source-byte digests")
    if not any(
        _keyword_matches(call, name="archive_md5", expression='uploaded.get("md5Checksum")')
        for _, _, call in persistence
    ):
        errors.append("uploaded state must persist md5Checksum from the upload response")

    if not _upload_requests_md5(upload_file):
        errors.append("Drive upload must request md5Checksum from the API")

    legacy_prune_calls = _calls(run_backup, "prune_drive_backups")
    legacy_prune_refs = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == "prune_drive_backups")
        or (isinstance(node, ast.Name) and node.id == "prune_drive_backups")
    ]
    if legacy_prune_calls or _calls(trash_pruner, "prune_drive_backups"):
        errors.append("JSONL retention must not call backup_daily.prune_drive_backups")
    if legacy_prune_refs:
        errors.append("JSONL retention must not reference backup_daily.prune_drive_backups")
    if not _has_trash_update(trash_pruner):
        errors.append("JSONL retention must trash Drive objects with update(body={'trashed': True})")

    prune_calls = _calls(run_backup, "_prune_drive_backups_to_trash")
    archive_unlinks = [
        call
        for call in _calls(run_backup, "unlink")
        if isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "archive_path"
    ]
    delete_calls = [*prune_calls, *archive_unlinks]
    if not prune_calls:
        errors.append("the Drive retention deletion call disappeared instead of retaining its safety contract")
    if not _calls(run_backup, "prune_local_archives"):
        errors.append("local receipt-backed retention sweep is missing")
    sweep = _function(tree, "prune_local_archives")
    loops = [n for n in ast.walk(sweep) if isinstance(n, ast.For)] if sweep else []
    loop = next((n for n in loops if ast.unparse(n.target) == "path"), None)
    required_guards = {
        "path == newest",
        "age < days * 86400",
        'receipt.get("verified") is not True',
        'now - receipt["verified_at"] < days * 86400',
        'surviving_archives.get(receipt.get("archive_id")) != receipt["archive_md5"]',
        '_md5_file(path) != receipt["archive_md5"]',
        'receipt.get("sha256") != _sha256_file(path)',
        'receipt.get("name") != path.name',
        'receipt.get("size") != path.stat().st_size',
    }
    guards = set()
    if loop:
        for statement in loop.body:
            if isinstance(statement, ast.Expr) and _calls(statement, "unlink"):
                break
            if (
                isinstance(statement, ast.If)
                and isinstance(statement.body[-1], ast.Continue)
                and (
                    len(statement.body) == 1
                    or (
                        len(statement.body) == 2
                        and isinstance(statement.body[0], ast.Expr)
                        and isinstance(statement.body[0].value, ast.Call)
                        and isinstance(statement.body[0].value.func, ast.Name)
                        and statement.body[0].value.func.id == "keep"
                        and not _calls(statement.body[0], "unlink")
                    )
                )
            ):
                guards.update(ast.dump(n) for n in ast.walk(statement.test))
    if (
        not {ast.dump(ast.parse(expr, mode="eval").body) for expr in required_guards} <= guards
        or not sweep
        or not _calls(sweep, "_load_state")
        or not _calls(sweep, "unlink")
    ):
        errors.append(
            "local unlink must follow durable receipt, identity, both ages, md5, live Drive and newest rejection gates"
        )
    if verified_gate is None or any(call not in safe_calls for call in delete_calls):
        errors.append("backup deletion calls must remain inside verified-upload control flow")
    deletion_statement_indexes = (
        [
            index
            for index, statement in enumerate(verified_gate.body)
            if any(call in delete_calls for call in ast.walk(statement) if isinstance(call, ast.Call))
        ]
        if verified_gate is not None
        else []
    )
    if (
        not persistence
        or not deletion_statement_indexes
        or min(index for index, _, _ in persistence) >= min(deletion_statement_indexes)
    ):
        errors.append("surviving-copy provenance must be durably persisted before any backup deletion call")

    return _with_refactor_guidance(errors)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else Path("src/brainlayer/jsonl_backup.py")
    backup_daily_path = path.with_name("backup_daily.py")
    if not backup_daily_path.exists():
        print(f"FAIL: required sibling source is missing: {backup_daily_path}")
        print(f"FAIL: {REFACTOR_GUIDANCE}")
        return 1
    errors = inspect_jsonl_retention_invariant(
        path.read_text(encoding="utf-8"),
        backup_daily_source=backup_daily_path.read_text(encoding="utf-8"),
    )
    for name in ("backup_retention.py", "backup_retention_observation.py"):
        policy_path = path.with_name(name)
        if not policy_path.exists():
            errors.append(f"required retention policy source is missing: {policy_path}")
        else:
            errors.extend(
                inspect_backup_daily_retention_invariant(policy_path.read_text(encoding="utf-8"), policy_module=True)
            )
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print(f"PASS: PR #815 JSONL retention invariant is structurally intact in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
