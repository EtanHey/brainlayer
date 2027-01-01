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
            row = db.execute("SELECT content FROM chunks WHERE id = ?", (note,)).fetchone()
            check(row and isinstance(row[0], str), "missing note")
            result[note] = row[0]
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
                items.append({"item": name, "text": content[groups[index][0]]})
            packets.append({"packet": packet, "question": questions[k]["text"], "items": items})
    packets.sort(key=lambda row: row["packet"])
    fingerprint = digest([packets, mapping])
    check(data.get("sheet", fingerprint) == fingerprint, "sheet already issued")
    save(args.home / "sheet.jsonl", packets)
    data.update(map=mapping, sheet=fingerprint)
    return {"packets": len({p["packet"] for p in packets}), "items": len(mapping)}


def valid_grade(row):
    return type(row.get("grade")) is int and 0 <= row["grade"] <= 3 and identifier(row.get("reason"))


def ballot(path, mapping):
    result = {}
    for row in rows(path):
        item = row.get("item")
        label = item if isinstance(item, str) and re.fullmatch(r"I[0-9]+", item) else "?"
        check(item in mapping and row.get("packet") == mapping[item][0], f"unknown item {label}")
        check(item not in result, f"duplicate item {label}")
        check(valid_grade(row), f"invalid grade {label}")
        result[item] = row
    for item in mapping:
        check(item in result, f"missing item {item}")
    return result


def grades(args, data, questions):
    check(data["questions"] == questions and "grades" not in data, "sheet changed or already graded")
    mapping = data["map"]
    check(digest([rows(args.home / "sheet.jsonl"), mapping]) == data["sheet"], "sheet changed")
    votes = ballot(args.file, mapping)
    pairs = {}
    for name, (_, k, i) in mapping.items():
        pairs.setdefault((k, i), []).append(name)
    review = {}
    count = equal = same_right = 0
    for names in pairs.values():
        if len(names) == 2:
            a, b = (votes[n]["grade"] for n in names)
            count += 1
            equal += a == b
            same_right += (a >= args.right_from) == (b >= args.right_from)
            if a != b:
                review[names[0]] = mapping[names[0]]
    summary = {
        "paired": count,
        "equal": equal / count if count else None,
        "same_right": same_right / count if count else None,
        "review": sorted(review),
    }
    if review and not args.third:
        return summary
    decisions = ballot(args.third, review) if args.third else {}
    final = {k: {} for k in questions}
    for (k, i), names in pairs.items():
        row = decisions.get(names[0], votes[names[0]])
        for note in data["pile"][k][i]:
            final[k][note] = row["grade"]
    data.update(grades=final, votes=votes, decisions=decisions)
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


def lock(args, data, questions):
    check("grades" in data and data["questions"] == questions, "grades required")
    data.update(sets=partition(questions, args.seed), log=[], seed=args.seed)
    return {"sets": {s: g["group"] for s, g in data["sets"].items()}}


def add_grades(args, data, questions):
    additions = rows(args.file)
    check(additions, "empty additions")
    for row in additions:
        k, note = row["id"], row["note"]
        check(k in data["grades"] and identifier(note) and valid_grade(row))
        check(note not in data["grades"][k], "already graded")
        data["grades"][k][note] = row["grade"]
    data["log"].append({"added": additions})
    return {"added": len(additions)}


def interval(differences, seed):
    rng = random.Random(seed)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(2000))
    return [samples[49], samples[1949]]


def summarize(keys, questions, grades_by_id, results, threshold):
    wins = set()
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
        else:
            won = any(grades_for_q.get(n, -1) >= threshold for n in notes)
        if won:
            wins.add(k)
    times.sort()
    return wins, {
        "won": len(wins),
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

    def block(keys):
        pairs = [summarize(keys, questions, data["grades"], r, threshold) for r in results]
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
    }


def open_set(args, data, questions):
    group = data["sets"].get(args.set)
    check(group and group["group"] == "closed" and identifier(args.reason), "need closed set and reason")
    group["group"] = "learn"
    data["log"].append({"opened": args.set, "reason": args.reason, "way": args.way, "against": args.against})
    return score(args, data, questions)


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
        if name in ("add-grades", "import-key"):
            sub.add_argument("file", type=Path)
        if name in ("score", "open"):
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
        check(args.command in ("add-grades", "score", "open"), "already locked")
    else:
        check(args.command not in ("add-grades", "score", "open"), "not locked")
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
