"""Invented data only. Pytest scratch itself lives under the repository."""

import json
import sqlite3

import pytest

from scripts import question_sets as qs

MARK = "PRIVATE_MARKER"


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    def invoke(*args, fails=False):
        result = qs.main(["--home", str(tmp_path), *map(str, args)])
        out, err = capsys.readouterr()
        assert MARK not in out + err
        assert result == (1 if fails else 0), out + err
        return err if fails else json.loads(out)

    # Exercise the genuine checkout refusal before simulating an external private folder.
    assert "checkout" in invoke("pile", fails=True)
    monkeypatch.setattr(qs, "in_checkout", lambda path: False)
    answers = tmp_path / "answers"
    answers.mkdir()
    questions = [
        dict(id=str(i), text=MARK, source="made" if i % 2 else "recorded", kind=qs.KINDS[i % 8]) for i in range(90)
    ]
    write(tmp_path / "questions.jsonl", questions)
    with sqlite3.connect(tmp_path / "notes.db") as db:
        db.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT, created_at TEXT)")
        db.executemany(
            "INSERT INTO chunks VALUES (?, ?, '2025-01-02T03:04:05Z')",
            [(n, MARK + n[0]) for n in ("a", "acopy", "b", "c")],
        )
    db.close()
    for way, notes in {"A": ["a", "b"], "B": ["acopy"], "C": ["b", "c"], "D": ["c"]}.items():
        write(
            answers / f"{way}.jsonl",
            [dict(id=q["id"], notes=notes, not_sure=way == "B", ms=i, error=None) for i, q in enumerate(questions)],
        )
    return invoke


def state(home):
    return json.loads((home / "state.json").read_text())


def test_pile(run, tmp_path):
    run("pile")
    assert state(tmp_path)["pile"]["0"] == [["a"], ["acopy"], ["b"], ["c"]]
    assert state(tmp_path)["ways"]["0"]["b"] == ["A", "C"]
    assert (tmp_path / "state.json").stat().st_mode & 0o777 == 0o600
    assert tmp_path.stat().st_mode & 0o777 == 0o700
    path = tmp_path / "answers/A.jsonl"
    write(path, read(path) * 2)
    run("pile", fails=True)


def test_interrupted_replace(run, tmp_path, monkeypatch):
    run("pile")
    path = tmp_path / "state.json"
    old = path.read_bytes()

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(qs.os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        qs.save(path, [{"changed": True}])
    assert path.read_bytes() == old


def sheet(run, home):
    run("pile")
    opts = ("sheet", "--db", home / "notes.db", "--size", 7, "--second", 5, "--seed", 12)
    run(*opts)
    return opts


def ballots(home):
    data = state(home)
    votes = []
    for row in read(home / "sheet.jsonl"):
        items = {i["text"][-1]: i["item"] for i in row["items"]}
        for name, item in items.items():
            k = data["map"][item][1]
            vote = dict(packet=row["packet"], item=item, grade=0, reason=MARK)
            if data["questions"][k]["kind"] != "no-answer":
                if name == "a":
                    vote.update(grade=3, holds="today")
                if name == "b":
                    vote.update(grade=2, holds="replaced", by=items["a"])
            votes.append(vote)
    return votes


def test_sheet(run, tmp_path):
    db = tmp_path / "notes.db"
    before = db.read_bytes()
    opts = sheet(run, tmp_path)
    path = tmp_path / "sheet.jsonl"
    first = path.read_bytes()
    run(*opts)
    assert path.read_bytes() == first and db.read_bytes() == before
    run(*opts, "--seed", 13, fails=True)
    assert path.stat().st_mode & 0o777 == 0o600
    packets = read(path)
    assert len(packets) == 108
    assert all(
        set(row) == {"packet", "question", "items", "day", "instructions"} and len(row["items"]) == 3 for row in packets
    )
    assert all("past" in row["instructions"] and row["day"] for row in packets)
    assert all(
        set(item) == {"text", "item", "created_at"} and item["created_at"] == "2025-01-02"
        for row in packets
        for item in row["items"]
    )
    data = state(tmp_path)
    assert ["a", "acopy"] in data["pile"]["0"]
    assert len(data["map"]) == 324
    for k in data["pile"]:
        orders = {j: [i for p, q, i in data["map"].values() if q == k and p.startswith(j)] for j in "AB"}
        if orders["B"]:
            assert orders["A"] != orders["B"]
    run("sheet", "--db", tmp_path / "absent", fails=True)
    assert not (tmp_path / "absent").exists()
    with sqlite3.connect(db) as store:
        store.execute("DELETE FROM chunks WHERE id='b'")
    store.close()
    assert "missing note" in run(*opts, fails=True)


def graded(run, home):
    sheet(run, home)
    path = home / "votes"
    write(path, ballots(home))
    assert run("grades", path)["equal"] == 1


def test_ballot_faults_and_decision(run, tmp_path):
    sheet(run, tmp_path)
    votes = ballots(tmp_path)
    path = tmp_path / "votes"
    first = votes[0]
    for bad, item in [
        (votes[1:], first["item"]),
        (votes + [first], first["item"]),
        (votes + [dict(first, item="I9999")], "I9999"),
        *[([dict(first, grade=g), *votes[1:]], first["item"]) for g in (-1, 4, True, 2.5)],
    ]:
        write(path, bad)
        assert item in run("grades", path, fails=True)
    second = next(row for row in votes if row["packet"].startswith("B") and row["grade"] == 3)
    second["grade"] = 2
    write(path, votes)
    assert "at least 2" in run("grades", path, "--right-from", 1, fails=True)
    summary = run("grades", path)
    assert summary["equal"] == 53 / 54 and summary["same_right"] == 1
    assert "grades" not in state(tmp_path)
    item = summary["review"][0]
    third = tmp_path / "third"
    write(third, [])
    assert item in run("grades", path, "--third", third, fails=True)
    write(third, [dict(next(row for row in votes if row["item"] == item), grade=2)])
    saved = (tmp_path / "state.json").read_bytes()
    write(path, [dict(first, reason="changed"), *votes[1:]])
    assert "first-round votes" in run("grades", path, "--third", third, fails=True)
    assert (tmp_path / "state.json").read_bytes() == saved
    write(path, votes)
    run("grades", path, "--third", third)
    data = state(tmp_path)
    assert data["grades"][data["map"][item][1]]["acopy"] == 2


def locked(run, home):
    graded(run, home)
    run("lock", "--seed", 43)


def test_truth_validation(run, tmp_path):
    sheet(run, tmp_path)
    votes = ballots(tmp_path)
    path = tmp_path / "votes"
    old = next(v for v in votes if v["grade"] == 2)
    other = next(v for v in votes if v["grade"] == 3 and v["packet"] != old["packet"])
    for change in ({"holds": None}, {"grade": 1}, {"by": other["item"]}, {"by": old["item"]}, {"by": ""}):
        write(path, [dict(v, **change) if v is old else v for v in votes])
        assert old["item"] in run("grades", path, fails=True)


def test_truth_open(run, tmp_path):
    sheet(run, tmp_path)
    votes = ballots(tmp_path)
    data = state(tmp_path)
    old = next(v for v in votes if v["grade"] == 2 and v["packet"].startswith("B"))
    old.pop("by")
    old["holds"] = "unclear"
    k = data["map"][old["item"]][1]
    path = tmp_path / "votes"
    write(path, votes)
    result = run("grades", path)
    assert result["same_holds"] < 1 and k in result["open"]
    run("lock", fails=True)
    third = tmp_path / "third"
    review = [v for v in votes if v["item"] in result["review"]]
    assert all(data["map"][v["item"]][1] == k for v in review)
    write(third, review)
    assert not run("grades", path, "--third", third)["open"]
    run("lock")
    run("drop", "--id", k, "--reason", MARK, fails=True)


def test_truth_conflicts(run, tmp_path):
    sheet(run, tmp_path)
    votes = ballots(tmp_path)
    data = state(tmp_path)
    for v in votes:
        if v["grade"] == 2:
            v.pop("by")
            v["holds"] = "today"
    path = tmp_path / "votes"
    write(path, votes)
    result = run("grades", path)
    assert "0" in result["open"] and "7" not in result["open"]
    run("lock", fails=True)
    third = tmp_path / "third"
    write(third, [dict(v, same="x") if v["grade"] else v for v in votes if v["item"] in result["review"]])
    assert not run("grades", path, "--third", third)["open"]
    assert data["questions"]["0"]["kind"] == "decision"
    run("lock")


def test_truth_score(run, tmp_path):
    locked(run, tmp_path)
    block = run("score", "--way", "C", "--against", "A")["kinds"]["decision"]
    assert block["won"] == 0 and block["stale"] == block["found_any"] == len(block["lost"]) == block["of"]
    assert block["against"]["won"] == block["of"] and block["against"]["stale"] == 0
    assert run("score", "--way", "C", "--right-from", 3)["kinds"]["decision"]["stale"] == 0


def test_truth_history(run, tmp_path):
    locked(run, tmp_path)
    opts = ("score", "--way", "B")
    before = run(*opts)
    k = state(tmp_path)["sets"]["S1"]["ids"]
    key = next(i for i in k if int(i) % 8 == 0)
    cmd = ("replace", "--id", key, "--note", "a", "--by", "new", "--grade", 3, "--reason", MARK)
    run(*cmd, "--day", "2026-02-30", fails=True)
    run(*cmd, "--day", "2026-02-01")
    assert state(tmp_path)["log"][-1]["reason"] == MARK
    after = run(*opts, "--as-of", "2026-02-01")
    assert after["as_of"] == "2026-02-01"
    assert after["sets"]["S1"]["stale"] == 1
    assert run(*opts, "--as-of", "2026-01-31")["sets"] == before["sets"]
    extra = tmp_path / "extra"
    write(extra, [dict(id=key, note="z", grade=2, reason=MARK)])
    run("add-grades", extra, fails=True)
    write(extra, [dict(id=key, note="z", grade=2, reason=MARK, holds="today", same="new")])
    run("add-grades", extra)
    run(*cmd, "--note", "new", "--by", "newer", "--day", "2026-03-01")
    assert run(*opts, "--as-of", "2026-01-31")["sets"] == before["sets"]
    assert run(*opts, "--as-of", "2026-02-01") == after
    write(tmp_path / "answers/Z.jsonl", [dict(id=key, notes=["z"], ms=1, not_sure=False, error=None)])
    for day, won in [("2026-01-31", 0), ("2026-02-01", 1), ("2026-03-01", 0)]:
        assert run("score", "--way", "Z", "--as-of", day)["sets"]["S1"]["won"] == won


@pytest.fixture
def changed(run, tmp_path):
    locked(run, tmp_path)
    key = next(i for i in state(tmp_path)["sets"]["S1"]["ids"] if int(i) % 8 == 0)

    def change(old, new, day, fails=False, question=key):
        cmd = ("replace", "--id", question, "--note", old, "--by", new, "--grade", 3, "--reason", MARK)
        return run(*cmd, "--day", day, fails=fails)

    return key, change


def late(key, note, same, by="new"):
    return dict(id=key, note=note, grade=3, reason=MARK, holds="replaced", by=by, same=same)


def outcome(run, home, key, note, day=None):
    write(home / "answers/Z.jsonl", [dict(id=key, notes=[note], ms=1, not_sure=False, error=None)])
    opts = ["--as-of", day] if day else []
    block = run("score", "--way", "Z", *opts)["sets"]["S1"]
    return block["won"], block["stale"]


@pytest.mark.parametrize("day,as_of", [("2099-01-01", None), ("2026-02-01", "2026-01-31")])
def test_late_match(run, tmp_path, changed, day, as_of):
    key, change = changed
    change("a", "new", day)
    extra = tmp_path / "extra"
    write(extra, [late(key, "a2", "a")])
    run("add-grades", extra)
    assert outcome(run, tmp_path, key, "a2", as_of) == outcome(run, tmp_path, key, "a", as_of) == (1, 0)
    assert outcome(run, tmp_path, key, "a2", day) == (0, 1)


def test_late_chain(run, tmp_path, changed):
    key, change = changed
    change("a", "new", "2026-02-01")
    extra = tmp_path / "extra"
    write(extra, [late(key, "a2", "acopy")])
    run("add-grades", extra)
    change("new", "last", "2026-03-01")
    write(extra, [late(key, "a3", "a2", "last"), late(key, "n2", "new", "last")])
    run("add-grades", extra)
    for day in ("2026-01-31", "2026-02-15", "2026-03-01"):
        for note, original in (("a3", "a"), ("n2", "new")):
            assert outcome(run, tmp_path, key, note, day) == outcome(run, tmp_path, key, original, day)


def test_late_refusals(run, tmp_path, changed):
    key, change = changed
    change("a", "new", "2026-02-01")
    other = next(i for i in ("0", "8") if i != key)
    change("a", "foreign", "2026-02-01", question=other)
    change("foreign", "last", "2026-03-01", question=other)
    saved = (tmp_path / "state.json").read_bytes()
    extra = tmp_path / "extra"
    for same in ("unknown", "foreign", "b", "new"):
        write(extra, [late(key, "valid", "a"), late(key, "bad", same)])
        assert "invalid same" in run("add-grades", extra, fails=True)
        assert (tmp_path / "state.json").read_bytes() == saved
    write(extra, [late(key, "bad", "a", "b")])
    assert "invalid replacement" in run("add-grades", extra, fails=True)
    assert (tmp_path / "state.json").read_bytes() == saved


def test_change_guards(run, tmp_path, changed):
    key, change = changed
    change("a", "new", "2026-02-01")
    saved = (tmp_path / "state.json").read_bytes()
    assert "out of order" in change("new", "last", "2026-01-31", fails=True)
    change("a", "last", "2026-03-01", fails=True)
    change("new", "b", "2026-03-01", fails=True)
    extra = tmp_path / "extra"
    write(extra, [dict(id=key, note="z", grade=3, reason=MARK, holds="today", same="a")])
    assert "need matching same" in run("add-grades", extra, fails=True)
    assert (tmp_path / "state.json").read_bytes() == saved


def test_judgment_threshold(run, tmp_path):
    locked(run, tmp_path)
    for threshold in (0, 1):
        assert "at least 2" in run("score", "--way", "A", "--right-from", threshold, fails=True)


def test_truth_drop(run, tmp_path):
    questions = tmp_path / "questions.jsonl"
    write(questions, [*read(questions), dict(id="extra", kind="exact", text=MARK, source="recorded")])
    sheet(run, tmp_path)
    path = tmp_path / "votes"
    write(path, ballots(tmp_path))
    assert run("grades", path)["open"] == {"extra": "no current answer"}
    run("lock", fails=True)
    run("drop", "--id", "extra", "--reason", " ", fails=True)
    run("drop", "--id", "0", "--reason", MARK, fails=True)
    run("drop", "--id", "extra", "--reason", MARK)
    run("lock")
    assert state(tmp_path)["dropped"] == {"extra": MARK}
    write(path, [dict(id="extra", note="z", grade=1, reason=MARK)])
    run("add-grades", path, fails=True)
    assert run("score", "--way", "A")["sets"]["S1"]["of"] == 30


def test_truth_backfill(run, tmp_path):
    key = tmp_path / "key"
    notes = [dict(grade=2, ids=[n], reason=MARK) for n in ("a", "b")]
    write(
        key, [dict(freeze="f", seed=3, right_from=2, dropped={}, questions={"0": dict(kind="decision", notes=notes)})]
    )
    run("import-key", key)
    extra = tmp_path / "extra"
    vote = dict(id="0", note="a", grade=2, holds="today", reason=MARK)
    write(extra, [vote])
    run("add-grades", extra, fails=True)
    write(extra, [vote, dict(vote, note="b", holds="replaced", by="a")])
    run("add-grades", extra)
    write(tmp_path / "answers/Z.jsonl", [dict(id="0", notes=["b"], ms=1, not_sure=False, error=None)])
    assert run("score", "--way", "Z")["sets"]["graded-before"]["stale"] == 1


def test_lock(run, tmp_path):
    locked(run, tmp_path)
    data = state(tmp_path)
    groups = list(data["sets"].values())
    questions = data["questions"]
    assert {s["group"] for s in groups} == {"learn", "choose", "closed"}
    for group in groups:
        assert len(group["ids"]) == 30
        assert sum(questions[k]["source"] == "made" for k in group["ids"]) == 15
    for kind in qs.KINDS:
        counts = [sum(questions[k]["kind"] == kind for k in s["ids"]) for s in groups]
        assert max(counts) - min(counts) <= 1
    extra = tmp_path / "extra"
    write(extra, [dict(id="0", note="z", grade=2, reason=MARK, holds="replaced", by="a")])
    assert run("add-grades", extra)["replaced_without_same"] == 1
    assert state(tmp_path)["checksum"] != data["checksum"]
    run("add-grades", extra, fails=True)
    path = tmp_path / "state.json"
    data["grades"]["0"]["a"] = 0
    write(path, [data])
    assert "checksum" in run("pile", fails=True)
    data["grades"]["0"]["a"] = 3
    data["sets"]["S3"]["group"] = "learn"
    write(path, [data])
    assert "checksum" in run("lock", fails=True)
    data["sets"]["S3"]["group"] = "closed"
    write(path, [data])
    questions["0"]["text"] += "!"
    write(tmp_path / "questions.jsonl", questions.values())
    assert "checksum" in run("add-grades", extra, fails=True)


def test_impossible_sets(run, tmp_path):
    questions = qs.indexed(read(tmp_path / "questions.jsonl"))
    questions["0"]["source"] = "made"
    with pytest.raises(qs.Invalid, match="made"):
        qs.partition(questions, 4)
    questions.pop("0")
    with pytest.raises(qs.Invalid, match="30"):
        qs.partition(questions, 4)


def test_score(run, tmp_path):
    locked(run, tmp_path)
    opts = ("score", "--way", "A")
    result = run(*opts, "--against", "B")
    assert result["sets"]["S3"] == {"group": "closed"}
    assert result["kinds"]["no-answer"]["won"] == 0
    assert result["kinds"]["no-answer"]["against"]["won"] == result["kinds"]["no-answer"]["of"]
    assert result["kinds"]["decision"]["against"]["won"] == result["kinds"]["decision"]["of"]
    for extra in ([], ["--against", "C"]):
        assert "closed" in run(*opts, "--set", "S3", *extra, fails=True)
    data = state(tmp_path)
    keys = [k for k in data["sets"]["S1"]["ids"] if data["questions"][k]["kind"] != "no-answer"]
    file = tmp_path / "answers/A.jsonl"
    answers = qs.indexed(read(file))
    answers.pop(keys[0])
    answers[keys[1]]["error"] = MARK
    answers[keys[2]]["notes"] = ["u", "v", "w", "x", "y", "a"]
    write(file, answers.values())
    block = run(*opts, "--against", "B")["sets"]["S1"]
    assert block["of"] == 30 and block["won"] == len(keys) - 3
    assert block["ungraded"] == 5 and block["notes"][keys[2]] == list("uvwxy")
    assert set(keys[:3]) <= set(block["lost"])
    assert qs.interval([1, 0], 1) == [0, 1]  # means 0, 1/2, 1 with probabilities 1/4, 1/2, 1/4


def test_open_once(run, tmp_path):
    locked(run, tmp_path)
    opts = ("open", "--set", "S3", "--reason", MARK)
    run(*opts, "--way", "absent", fails=True)
    assert not state(tmp_path)["log"]
    run(*opts, "--way", "A", "--reason", " ", fails=True)
    result = run(*opts, "--way", "A", "--against", "B")
    assert result["sets"]["S3"]["of"] == 30
    assert run("score", "--way", "A")["groups"]["learn"]["of"] == 60
    assert state(tmp_path)["log"][0]["reason"] == MARK
    run(*opts, "--way", "A", fails=True)


def test_import_key(run, tmp_path):
    questions = read(tmp_path / "questions.jsonl")
    note = dict(item="n", grade=2, reason=MARK, found="A", ids=["a", "acopy"])
    key = dict(
        freeze="f",
        seed=3,
        right_from=3,
        dropped={q["id"]: MARK for q in questions[75:]},
        questions={q["id"]: dict(kind=q["kind"], set="old", notes=[note]) for q in questions},
    )
    path = tmp_path / "key"
    path.write_text(json.dumps(key))
    (tmp_path / "questions.jsonl").unlink()
    assert run("import-key", path) == {"questions": 75, "dropped": 15}
    assert run("score", "--way", "A")["sets"]["graded-before"]["won"] == 0
    result = run("score", "--way", "B", "--right-from", 2)
    assert result["groups"]["graded-before"]["won"] == result["groups"]["graded-before"]["of"] == 75
    assert result["groups"]["graded-before"]["found_any"] is result["groups"]["graded-before"]["stale"] is None
    assert "holds" in result["warning"]
    run("import-key", path, fails=True)


def test_import_key_scores_none_as_no_answer(run, tmp_path):
    (tmp_path / "questions.jsonl").unlink()
    note = dict(item="n", grade=0, reason=MARK, ids=["a"])
    write(
        tmp_path / "key",
        [dict(freeze="f", seed=3, right_from=2, dropped={}, questions={"0": dict(kind="none", notes=[note])})],
    )
    run("import-key", tmp_path / "key")
    for sure in (True, False):
        write(tmp_path / "answers/A.jsonl", [dict(id="0", notes=["a"], not_sure=sure, ms=1, error=None)])
        assert run("score", "--way", "A")["kinds"]["no-answer"]["won"] == int(sure)


def test_locked_commands_refuse_tampering(run, tmp_path):
    locked(run, tmp_path)
    data = state(tmp_path)
    data["grades"]["0"]["a"] = 1
    write(tmp_path / "state.json", [data])
    for command in [
        ("pile",),
        ("sheet", "--db", "missing"),
        ("grades", "missing"),
        ("lock",),
        ("score", "--way", "A"),
        ("open", "--way", "A", "--reason", MARK, "--set", "S3"),
        ("add-grades", "missing"),
        ("import-key", "missing"),
    ]:
        assert "checksum" in run(*command, fails=True)


def test_balanced_mixed_sources():
    questions = {str(i): {"kind": qs.KINDS[i % 8], "source": "made" if i % 7 < 3 else "recorded"} for i in range(900)}
    sets = qs.partition(questions, 7)
    assert sets == qs.partition(questions, 7)
    assert sorted(k for group in sets.values() for k in group["ids"]) == sorted(questions)
    for kind in qs.KINDS:
        counts = [sum(questions[k]["kind"] == kind for k in group["ids"]) for group in sets.values()]
        assert max(counts) - min(counts) <= 1


def test_times_and_threshold():
    keys = ["a", "b", "c", "d"]
    questions = {k: {"kind": "exact"} for k in keys}
    grades = {k: {"n": 2} for k in keys}
    results = {k: dict(ms=i, notes=["n"], error=None) for i, k in enumerate(keys)}
    wins, report = qs.summarize(keys, questions, grades, results, 3)
    assert not wins and report["median_ms"] == 1.5 and report["p90_ms"] == 3
