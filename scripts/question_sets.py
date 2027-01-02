"""Blind grading and repeatable scoring of private search results."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path
from statistics import median

KINDS = ("decision", "newest", "file", "person", "date", "exact", "hebrew", "no-answer")


class Invalid(ValueError):
    pass


def check(ok, message="invalid input"):
    if not ok:
        raise Invalid(message)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, rows):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as file:
        temp = Path(file.name)
        try:
            for row in rows:
                file.write(encode(row) + "\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def in_checkout(path):
    return any(os.path.lexists(p / ".git") for p in (path, *path.parents))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def indexed(records):
    result = {}
    for row in records:
        key = row["id"]
        check(identifier(key) and key not in result, "invalid or duplicate id")
        result[key] = row
    return result


def answers(home, way, questions):
    check(re.fullmatch(r"[\w.-]+", way), "invalid way")
    result = indexed(rows(home / "answers" / f"{way}.jsonl"))
    for key, row in result.items():
        check(key in questions and isinstance(row["notes"], list) and all(map(identifier, row["notes"])))
        check(isinstance(row["not_sure"], bool) and "error" in row)
        ms = row["ms"]
        check((row["error"] and ms is None) or (type(ms) in (int, float) and math.isfinite(ms) and ms >= 0))
    return result


def pile(args, data, questions):
    check(not data.get("map") and not data.get("grades"), "pile already used")
    check(questions, "empty questions")
    for q in questions.values():
        check(q["kind"] in KINDS and identifier(q["text"]) and isinstance(q.get("args", {}), dict))
        check(q["source"] in ("recorded", "graded-before", "other-mac", "made"))
    ways = {k: {} for k in questions}
    files = sorted((args.home / "answers").glob("*.jsonl"))
    check(files, "no ways")
    for path in files:
        for k, answer in answers(args.home, path.stem, questions).items():
            for note in sorted(set(answer["notes"])):
                ways[k].setdefault(note, []).append(path.stem)
    data.update(questions=questions, ways=ways, pile={k: [[n] for n in sorted(notes)] for k, notes in ways.items()})
    return {"questions": len(questions), "ways": len(files)}


def texts(path, ids):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        result = {}
        for note in sorted(ids):
            row = db.execute("SELECT content, date(created_at) FROM chunks WHERE id = ?", (note,)).fetchone()
            check(row and isinstance(row[0], str), "missing note")
            check(row[1], "missing note date")
            result[note] = row
        return result


def sheet(args, data, questions):
    check(args.size > 0 and args.second >= 0 and "ways" in data and "grades" not in data)
    check(data["questions"] == questions, "questions changed")
    check(args.db.resolve() != args.home / "sheet.jsonl", "database overlaps output")
    content = texts(args.db, {n for notes in data["ways"].values() for n in notes})
    rng = random.Random(args.seed)
    keys = sorted(questions)
    rng.shuffle(keys)
    mapping = {}
    packets = []
    for i, k in enumerate(keys):
        copies = {}
        for n in sorted(data["ways"][k]):
            copies.setdefault(content[n], []).append(n)
        groups = list(copies.values())
        data["pile"][k] = groups
        order = list(range(len(groups)))
        rng.shuffle(order)
        judges = "AB" if args.second and (i + 1) % args.second == 0 else "A"
        for judge in judges:
            if judge == "B" and len(order) > 1:
                order = order[1:] + order[:1]
            packet = judge + str((i if judge == "A" else i // args.second) // args.size + 1)
            items = []
            for index in order:
                name = f"I{len(mapping) + 1:08d}"
                mapping[name] = [packet, k, index]
                text, created = content[groups[index][0]]
                items.append(dict(item=name, text=text, created_at=created))
            instructions = (
                "For grades 2 and 3 give holds: today, replaced (by item), or unclear. "
                "For a question about the past use today for the answer to that question as asked. "
                "Give equivalent today items the same group in same."
            )
            day = data.setdefault("day", date.today().isoformat())
            packets.append(
                dict(packet=packet, question=questions[k]["text"], items=items, day=day, instructions=instructions)
            )
    packets.sort(key=lambda row: row["packet"])
    fingerprint = digest([packets, mapping])
    check(data.get("sheet", fingerprint) == fingerprint, "sheet already issued")
    save(args.home / "sheet.jsonl", packets)
    data.update(map=mapping, sheet=fingerprint)
    return {"packets": len({p["packet"] for p in packets}), "items": len(mapping)}


def valid_grade(row):
    return type(row.get("grade")) is int and 0 <= row["grade"] <= 3 and identifier(row.get("reason"))


def judgment(row, label="?", *, addition=False):
    fields = {key: row[key] for key in ("holds", "by", "same") if key in row}
    holds = fields.get("holds")
    valid = not fields if row["grade"] < 2 else holds in ("today", "replaced", "unclear")
    valid &= identifier(fields.get("by")) if holds == "replaced" else "by" not in fields
    if "same" in fields:
        valid &= identifier(fields["same"]) and (holds == "today" or (addition and holds == "replaced"))
    check(valid, f"invalid judgment {label}")
    return fields


def problem(kind, group):
    relevant = [v for v in group.values() if v["grade"] >= 2]
    if kind == "no-answer":
        return "unexpected answer" if relevant else None
    if any(v["holds"] == "unclear" for v in relevant):
        return "unclear"
    current = [v.get("same") for v in relevant if v["holds"] == "today"]
    if not current:
        return "no current answer"
    if len(current) > 1 and (None in current or len(set(current)) > 1):
        return "different answers"


def validate_links(group):
    for item, row in group.items():
        if row.get("holds") == "replaced":
            check(group.get(row["by"], {}).get("holds") == "today", f"invalid replacement {item}")


def ballot(path, mapping):
    result = {}
    for row in rows(path):
        item = row.get("item")
        label = item if isinstance(item, str) and re.fullmatch(r"I[0-9]+", item) else "?"
        check(item in mapping and row.get("packet") == mapping[item][0], f"unknown item {label}")
        check(item not in result, f"duplicate item {label}")
        check(valid_grade(row), f"invalid grade {label}")
        judgment(row, label)
        result[item] = row
    for item in mapping:
        check(item in result, f"missing item {item}")
    return result


def grades(args, data, questions):
    check(args.right_from >= 2, "--right-from must be at least 2 with judgments")
    check(data["questions"] == questions and "grades" not in data, "sheet changed or already graded")
    mapping = data["map"]
    check(digest([rows(args.home / "sheet.jsonl"), mapping]) == data["sheet"], "sheet changed")
    votes = ballot(args.file, mapping)
    if args.third:
        check(votes == data.get("votes"), "use the saved first-round votes with --third")
    groups = {k: {"A": {}} for k in questions}
    for name, (packet, k, i) in mapping.items():
        groups[k].setdefault(packet[0], {})[i] = name
    review = {}
    pending = {}
    count = equal = same_right = compared = same_holds = 0
    for k, judges in groups.items():
        if k in data.get("dropped", {}):
            continue
        for items in judges.values():
            group = {n: votes[n] for n in items.values()}
            validate_links(group)
            why = problem(questions[k]["kind"], group)
            if why:
                pending[k] = why
        for i, other in judges.get("B", {}).items():
            name = judges["A"][i]
            left, right = votes[name], votes[other]
            a, b = left["grade"], right["grade"]
            count += 1
            equal += a == b
            same_right += (a >= args.right_from) == (b >= args.right_from)
            if max(a, b) >= 2:
                compared += 1
                same_holds += left.get("holds") == right.get("holds")
            if left.get("holds") != right.get("holds") or (
                "by" in left and mapping[left["by"]][2] != mapping[right["by"]][2]
            ):
                pending[k] = "judges disagree"
            if a != b:
                review[name] = mapping[name]
        if k in pending:
            review.update({n: mapping[n] for n in judges["A"].values()})
    summary = {
        "paired": count,
        "equal": equal / count if count else None,
        "same_right": same_right / count if count else None,
        "same_holds": same_holds / compared if compared else None,
        "open": pending,
        "review": sorted(review),
    }
    decisions = ballot(args.third, review) if args.third else {}
    if args.third:
        pending.clear()
    else:
        for _, k, _ in review.values():
            pending.setdefault(k, "grades disagree")
    final, holds = {}, {}
    for k, judges in groups.items():
        group = {n: decisions.get(n, votes[n]) for n in judges["A"].values()}
        validate_links(group)
        if why := problem(questions[k]["kind"], group):
            pending[k] = why
        final[k], holds[k] = {}, {}
        for name, row in group.items():
            fields = judgment(row)
            if "by" in fields:
                fields["by"] = data["pile"][k][mapping[row["by"]][2]][0]
            for note in data["pile"][k][mapping[name][2]]:
                final[k][note] = row["grade"]
                holds[k][note] = fields
    for k in data.get("dropped", {}):
        pending.pop(k, None)
    data.update(holds=holds, votes=votes, decisions=decisions, open=pending)
    data.pop("provisional", None)
    data["provisional" if pending else "grades"] = final
    return summary


def partition(questions, seed):
    count, remainder = divmod(len(questions), 30)
    check(count and not remainder, "need whole sets of 30")
    rng = random.Random(seed)
    groups = [[] for _ in range(count)]
    keys = sorted(questions)
    rng.shuffle(keys)
    keys.sort(key=lambda k: (questions[k]["source"] != "made", questions[k]["kind"]))
    check(sum(questions[k]["source"] == "made" for k in keys) <= 15 * count, "too many made")
    for i, key in enumerate(keys):
        groups[i % count].append(key)
    # Each source stratum is balanced. Swap within a stratum to balance their sum.

    def kind(key):
        return questions[key]["kind"]

    changed = True
    while changed:
        changed = False
        for left in groups:
            for right in groups:
                delta = Counter(map(kind, left))
                delta.subtract(map(kind, right))
                high = max(delta, key=delta.get)
                if delta[high] < 2:
                    continue
                low = min(delta, key=delta.get)

                # Both strata have a surplus of high. Pick one with a deficit of low.
                def made_low(group):
                    return sum(kind(k) == low and questions[k]["source"] == "made" for k in group)

                made = made_low(left) < made_low(right)
                i = next(
                    i for i, k in enumerate(left) if kind(k) == high and (questions[k]["source"] == "made") == made
                )
                j = next(
                    j for j, k in enumerate(right) if kind(k) == low and (questions[k]["source"] == "made") == made
                )
                left[i], right[j] = right[j], left[i]
                changed = True
    return {f"S{i + 1}": {"group": ("learn", "choose", "closed")[i % 3], "ids": g} for i, g in enumerate(groups)}


def drop(args, data, questions):
    check(args.id in data["open"] and identifier(args.reason), "need open question and reason")
    data.setdefault("dropped", {})[args.id] = args.reason
    del data["open"][args.id]
    if not data["open"]:
        data["grades"] = data.pop("provisional")
    return {"open": data["open"]}


def lock(args, data, questions):
    check(not data.get("open"), "open questions")
    check("grades" in data and data["questions"] == questions, "grades required")
    kept = {k: q for k, q in questions.items() if k not in data.get("dropped", {})}
    data.update(sets=partition(kept, args.seed), log=[], seed=args.seed)
    return {"sets": {s: g["group"] for s, g in data["sets"].items()}}


def add_grades(args, data, questions):
    additions = rows(args.file)
    check(additions, "empty additions")
    without_same = 0
    backfill = "holds" not in data and any("holds" in row for row in additions)
    if backfill:
        data["holds"] = {k: {n: {} for n, g in grades.items() if g < 2} for k, grades in data["grades"].items()}
    for row in additions:
        k, note = row["id"], row["note"]
        check(k in data["grades"] and identifier(note) and valid_grade(row))
        check(k not in data.get("dropped", {}))
        if note in data["grades"][k]:
            check(
                backfill and note not in data["holds"][k] and row["grade"] == data["grades"][k][note], "already graded"
            )
        if "holds" in data:
            fields = judgment(row, addition=True)
            group = data["holds"][k]
            check(fields.get("holds") != "unclear" and (not fields or questions[k]["kind"] != "no-answer"))
            if fields.get("holds") == "replaced":
                if "same" in fields:
                    # Extend the original replay group so later matches can also name this note.
                    for entry in data["log"]:
                        if entry.get("id") == k and fields["same"] in entry.get("replaced", ()):
                            entry["replaced"].append(note)
                            break
                    else:
                        raise Invalid("invalid same")
                else:
                    without_same += 1
            if not backfill and fields.get("holds") == "today":
                current = {n: v for n, v in group.items() if v.get("holds") == "today"}
                check(any(v.get("same", n) == fields.get("same") for n, v in current.items()), "need matching same")
            group[note] = fields
        else:
            judgment(row)
        data["grades"][k][note] = row["grade"]
    if "holds" in data:
        for k in data["grades"] if backfill else {row["id"] for row in additions}:
            group = data["holds"][k]
            validate_links(group)
            if backfill:
                check(group.keys() == data["grades"][k].keys(), "incomplete holds")
                combined = {n: dict(v, grade=data["grades"][k][n]) for n, v in group.items()}
                check(not problem(questions[k]["kind"], combined), "open question")
    data["log"].append({"added": additions})
    return {"added": len(additions), "replaced_without_same": without_same}


def replace(args, data, questions):
    k = args.id
    day = date.fromisoformat(args.day).isoformat()
    check(identifier(args.reason) and identifier(args.by) and k not in data.get("dropped", {}))
    check(data["holds"][k][args.note].get("holds") == "today" and args.by not in data["grades"][k])
    check(all(entry["day"] < day for entry in data["log"] if entry.get("id") == k), "out of order")
    old = [n for n, v in data["holds"][k].items() if v.get("holds") == "today"]
    data["log"].append(dict(id=k, replaced=old, by=args.by, grade=args.grade, day=day, reason=args.reason))
    for fields in data["holds"][k].values():
        if fields:
            fields.update(holds="replaced", by=args.by)
            fields.pop("same", None)
    data["holds"][k][args.by] = {"holds": "today"}
    data["grades"][k][args.by] = args.grade
    return {"replaced": len(old)}


def interval(differences, seed):
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(keys, questions, grades_by_id, results, threshold, holds=None):
    wins = set()
    found = stale = 0
    unknown = {}
    times = []
    for k in keys:
        answer = results.get(k)
        if not answer:
            continue
        if answer["ms"] is not None:
            times.append(answer["ms"])
        notes = answer["notes"][:5]
        grades_for_q = grades_by_id[k]
        missing = [n for n in notes if n not in grades_for_q]
        if missing:
            unknown[k] = missing
        if answer["error"]:
            continue
        if questions[k]["kind"] == "no-answer":
            won = answer["not_sure"]
            found += won
        else:
            hits = [n for n in notes if grades_for_q.get(n, -1) >= threshold]
            found += bool(hits)
            won = bool(hits)
            if holds is not None:
                verdicts = {holds[k][n].get("holds") for n in hits}
                won = "today" in verdicts
                stale += not won and "replaced" in verdicts
        if won:
            wins.add(k)
    times.sort()
    return wins, {
        "won": len(wins),
        "found_any": found if holds is not None else None,
        "stale": stale if holds is not None else None,
        "of": len(keys),
        "ungraded": sum(map(len, unknown.values())),
        "notes": unknown,
        "median_ms": median(times) if times else None,
        "p90_ms": times[math.ceil(len(times) * 0.9) - 1] if times else None,
    }


def score(args, data, questions):
    sets = data["sets"]
    if args.set is not None:
        check(args.set in sets and sets[args.set]["group"] != "closed", "closed or unknown set")
    ways = [args.way] + ([args.against] if args.against is not None else [])
    allowed = questions.keys() | data.get("legacy", {}).get("dropped", {}).keys()
    results = [answers(args.home, way, allowed) for way in ways]
    threshold = args.right_from if args.right_from is not None else data.get("right_from", 2)
    day = date.fromisoformat(args.as_of).isoformat() if args.as_of else date.today().isoformat()
    holds = data.get("holds")
    if holds is not None:
        check(threshold >= 2, "--right-from must be at least 2 with judgments")
        holds = {k: group.copy() for k, group in holds.items()}
        for entry in reversed(data["log"]):
            if "replaced" in entry and entry["day"] > day:
                group = holds[entry["id"]]
                for n, fields in group.items():
                    if fields.get("holds") == "today":
                        group[n] = {"holds": "future"}
                for n in entry["replaced"]:
                    group[n] = {"holds": "today"}

    def block(keys):
        pairs = [summarize(keys, questions, data["grades"], r, threshold, holds) for r in results]
        wins, summary = pairs[0]
        if len(pairs) == 2:
            baseline, summary["against"] = pairs[1]
            delta = [int(k in wins) - int(k in baseline) for k in keys]
            summary.update(
                gained=sorted(wins - baseline), lost=sorted(baseline - wins), range95=interval(delta, args.seed)
            )
        return summary

    report = {}
    groups = {}
    kinds = {}
    for name, group in sets.items():
        label = group["group"]
        if label == "closed":
            report[name] = {"group": label}
            continue
        keys = group["ids"]
        groups.setdefault(label, []).extend(keys)
        for k in keys:
            kinds.setdefault(questions[k]["kind"], []).append(k)
        report[name] = {"group": label, **block(keys)}
    return {
        "sets": report,
        "groups": {g: block(keys) for g, keys in groups.items()},
        "kinds": {t: block(keys) for t, keys in kinds.items()},
        "right_from": threshold,
        "as_of": day if holds is not None else None,
        **({"warning": "No holds judgments. Only legacy wins are available."} if holds is None else {}),
    }


def open_set(args, data, questions):
    group = data["sets"].get(args.set)
    check(group and group["group"] == "closed" and identifier(args.reason), "need closed set and reason")
    group["group"] = "learn"
    report = score(args, data, questions)
    data["log"].append(
        dict(opened=args.set, reason=args.reason, way=args.way, against=args.against, as_of=report["as_of"])
    )
    return report


def import_key(args, data, questions):
    check(not data, "home already used")
    key = json.loads(args.file.read_text(encoding="utf8"))
    threshold = key["right_from"]
    check(type(threshold) is int and 0 <= threshold <= 3 and type(key["seed"]) is int)
    dropped = key["dropped"]
    check(isinstance(dropped, dict) and isinstance(key["freeze"], str))
    grades_by_id = {}
    for k, q in key["questions"].items():
        if k in dropped:
            continue
        check(identifier(k) and identifier(q["kind"]) and isinstance(q["notes"], list))
        if q["kind"] == "none":  # the older key's word for a question without an answer
            q["kind"] = "no-answer"
        if questions:
            check(k in questions and questions[k]["kind"] == q["kind"])
        scores = grades_by_id[k] = {}
        for note in q["notes"]:
            check(valid_grade(note) and isinstance(note["ids"], list) and note["ids"])
            for n in note["ids"]:
                check(identifier(n) and n not in scores, "invalid or duplicate note")
                scores[n] = note["grade"]
    check(grades_by_id, "empty key")
    data.update(
        legacy=key,
        questions=questions,
        grades=grades_by_id,
        right_from=threshold,
        sets={"graded-before": {"group": "graded-before", "ids": sorted(grades_by_id)}},
        log=[],
    )
    return {"dropped": len(dropped), "questions": len(grades_by_id)}


COMMANDS = {
    "pile": pile,
    "sheet": sheet,
    "grades": grades,
    "drop": drop,
    "replace": replace,
    "lock": lock,
    "add-grades": add_grades,
    "score": score,
    "open": open_set,
    "import-key": import_key,
}


def parse(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.error = lambda message: check(False, "invalid arguments")
    parser.add_argument("--home", type=Path, required=True)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in COMMANDS:
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.error = parser.error
        if name == "sheet":
            sub.add_argument("--db", type=Path, required=True)
            sub.add_argument("--size", type=int, default=10)
            sub.add_argument("--second", type=int, default=0)
            sub.add_argument("--seed", type=int, default=0)
        if name == "grades":
            sub.add_argument("file", type=Path)
            sub.add_argument("--third", type=Path)
            sub.add_argument("--right-from", type=int, choices=range(4), default=2)
        if name == "lock":
            sub.add_argument("--seed", type=int, default=0)
        if name in ("drop", "replace"):
            sub.add_argument("--id", required=True)
            sub.add_argument("--reason", required=True)
        if name == "replace":
            sub.add_argument("--note", required=True)
            sub.add_argument("--by", required=True)
            sub.add_argument("--day", required=True)
            sub.add_argument("--grade", type=int, choices=(2, 3), required=True)
        if name in ("add-grades", "import-key"):
            sub.add_argument("file", type=Path)
        if name in ("score", "open"):
            sub.add_argument("--as-of")
            sub.add_argument("--way", required=True)
            sub.add_argument("--against")
            sub.add_argument("--set", required=name == "open")
            if name == "open":
                sub.add_argument("--reason", required=True)
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--right-from", type=int, choices=range(4))
    return parser.parse_args(argv)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def execute(args):
    path = args.home / "state.json"
    data = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    source = args.home / "questions.jsonl"
    questions = indexed(rows(source)) if source.exists() else {}
    if "sets" in data or "checksum" in data:
        checksum = data.pop("checksum", None)
        check(checksum == digest(data) and questions == data["questions"], "checksum mismatch")
        check(args.command in ("add-grades", "score", "open", "replace"), "already locked")
    else:
        check(args.command not in ("add-grades", "score", "open", "replace"), "not locked")
    if "legacy" in data:
        questions = data["legacy"]["questions"]
    result = COMMANDS[args.command](args, data, questions)
    if "sets" in data:
        data["checksum"] = digest(data)
    output = encode(result)
    if args.command != "score":
        save(path, [data])
    print(output)


def main(argv=None):
    try:
        args = parse(argv)
        args.home = args.home.resolve()
        check(not in_checkout(args.home), "home inside checkout")
        args.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(args.home, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.fchmod(fd, 0o700)
            execute(args)
        finally:
            os.close(fd)
        return 0
    except Invalid as exc:
        print(exc, file=sys.stderr)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        print("invalid input or file error", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
