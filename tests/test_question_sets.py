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
        db.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT)")
        db.executemany("INSERT INTO chunks VALUES (?, ?)", [(n, MARK + n[0]) for n in ("a", "acopy", "b", "c")])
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
    return [
        dict(packet=row["packet"], item=item["item"], grade=3 if item["text"] == MARK + "a" else 0, reason=MARK)
        for row in read(home / "sheet.jsonl")
        for item in row["items"]
    ]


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
    assert all(set(row) == {"packet", "question", "items"} and len(row["items"]) == 3 for row in packets)
    assert all(set(item) == {"text", "item"} for row in packets for item in row["items"])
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
    second["grade"] = 0
    write(path, votes)
    summary = run("grades", path)
    assert summary["equal"] == summary["same_right"] == 53 / 54
    assert "grades" not in state(tmp_path)
    item = summary["review"][0]
    third = tmp_path / "third"
    write(third, [])
    assert item in run("grades", path, "--third", third, fails=True)
    write(third, [dict(next(row for row in votes if row["item"] == item), grade=1)])
    run("grades", path, "--third", third)
    data = state(tmp_path)
    assert data["grades"][data["map"][item][1]]["acopy"] == 1


def locked(run, home):
    graded(run, home)
    run("lock", "--seed", 43)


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
    write(extra, [dict(id="0", note="z", grade=2, reason=MARK)])
    run("add-grades", extra)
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
