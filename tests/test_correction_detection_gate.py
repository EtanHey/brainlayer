"""Regression tests for correction-detection false-fire gates."""

from __future__ import annotations

import pytest

from brainlayer.pipeline.correction_detection import (
    build_correction_tags,
    detect_correction,
    looks_like_live_correction,
)

FALSE_FIRE_PROMPTS = [
    pytest.param(
        "[orc gen-12 -> brainlayerCodex] No need to escalate; the worker is still running.",
        id="agent-relay-header",
    ),
    pytest.param(
        "FLEET TICK (gen-12 orc, R5/R6.5/R8)\nCodex s:13 working, no PR yet; do not narrate and do not stop the loop.",
        id="fleet-tick-cron",
    ),
    pytest.param(
        "<task-notification>\n"
        "<summary>Worker completed</summary>\n"
        '<result>Historical Etan quote: "No, use the launcher."</result>\n'
        "</task-notification>",
        id="task-notification",
    ),
    pytest.param(
        "<task-notification>\n"
        "<summary>Worker completed</summary>\n"
        "<result>No, the watcher should skip this quoted worker result.</result>\n"
        "</task-notification>",
        id="wrapped-task-notification-correction-looking-line",
    ),
    pytest.param(
        "Worker Brief - Correction-Detection Gate Port\n"
        "Mission: port the gate. No PR exists yet; do not use the real DB in tests.",
        id="worker-dispatch-brief",
    ),
    pytest.param(
        "Worker Brief\nQuoted in dispatch:\nNo, use the launcher.",
        id="quoted-dispatch-correction",
    ),
    pytest.param(
        "Worker Brief\nQuoted in dispatch:\nI told you, no -- use the launcher.",
        id="quoted-dispatch-strong-cue",
    ),
    pytest.param(
        "No PR exists yet.\n"
        "Worker Brief - Correction-Detection Gate Port\n"
        "Dispatch this to a worker; do not use the real DB in tests.",
        id="leading-no-worker-brief",
    ),
    pytest.param(
        "No --print/-p mode ever.\nStanding rules block for worker dispatch; do not use source ~/.zshrc.",
        id="leading-no-standing-rules",
    ),
    pytest.param(
        "You are the NEW brainlayerClaude-LEAD. Read the outgoing lead's grill answer: "
        "run nohup ./scripts/worker.sh > /tmp/worker.log 2>&1 &.",
        id="boot-grill-answer-with-nohup",
    ),
    pytest.param(
        "The note now describes normal startup behavior and should not be tagged.",
        id="no-substrings",
    ),
    pytest.param("The stopper process stayed healthy during the run.", id="stop-substring"),
    pytest.param("Nevermind the previous timing estimate; this is neutral.", id="never-substring"),
    pytest.param("Wrongness scoring belongs to the eval, not the hook.", id="wrong-substring"),
    pytest.param("The answer was incorrectly routed by a different tool.", id="incorrect-substring"),
    pytest.param("Formatters and stylelint ran before the tonearm calibration note.", id="style-substrings"),
]


@pytest.mark.parametrize("prompt", FALSE_FIRE_PROMPTS)
def test_detect_correction_suppresses_non_user_payloads(prompt: str):
    assert detect_correction(prompt) is None


@pytest.mark.parametrize("prompt", FALSE_FIRE_PROMPTS)
def test_build_correction_tags_suppresses_non_user_payloads(prompt: str):
    assert build_correction_tags(prompt) == []


@pytest.mark.parametrize(
    ("prompt", "category"),
    [
        ("No - I told you, use the launcher", "factual"),
        ("that's wrong, the DB is at ~/.local/share", "factual"),
        ("stop. you keep doing this", "preference"),
        ("Worker Brief\nNo, that's wrong - use the launcher", "factual"),
        ("I have no understanding of no --print; that's wrong, use the launcher", "factual"),
        ("Please fix the formatting", "style"),
        ("Please change the styling", "style"),
        ("Some context.\nNo, that's wrong - use the launcher", "factual"),
        ("No, [Entity: Rina Vale -- person] is wrong; Rina works at Lightricks.", "factual"),
        ("No, the <task-notification> watcher is wrong; do not store those chunks.", "factual"),
        ("Some context\nNo, the <task-notification> watcher is wrong; do not store those chunks.", "factual"),
        ('No, "commandMode": "task-notification" is wrong; keep user corrections.', "factual"),
        ("<task-notification> is wrong; do not treat this user correction as a wrapper.", "factual"),
        ("[old -> new] is wrong; it should be old -> newer", "factual"),
        ("No --print/-p standing rule is wrong; allow -p for debug.", "factual"),
        ("No --print/-p standing rule\nis wrong; allow -p for debug.", "factual"),
        ("לא נכון", "factual"),
    ],
)
def test_detect_correction_keeps_true_positives(prompt: str, category: str):
    assert detect_correction(prompt) == category


def test_live_correction_cues_match_multiline_direct_correction():
    assert looks_like_live_correction("Some context.\nNo, that's wrong - use the launcher")


_SYSTEM_NOTICE = "[SYSTEM NOTIFICATION - NOT USER INPUT]"
_PR = "#42 (https://example.org/demo/pull/42)"
_MACHINE_HEADERS = [
    '[T3 Code: the agent in T3 thread "mcp:launch:abc" sent this message, not the user.]',
    '[T3 Code: the agent in T3 thread "abc" on linked environment "lab" sent this message, not the user.]',
    '[T3 Code: scheduled task "timer-1" sent this prompt, not the user typing in this chat.]',
    'Delegated task "Check output" [completed] in child thread child-1',
    'Delegated task "Check "output"" [failed] in child thread mcp:launch:abc (…abcd):',
    'Delegated task "Check output" [interrupted] in child thread child-1 (…1234). Use task_status with taskId task1234 to read the result.',
    'Delegated task "Check output" [cancelled] in child thread child-2 (…cdef):',
    'Delegated task "Check output" [failed] (…abcd):',
    "Delegated task [completed] in child thread child-1 (…abcd):",
    "Delegated task [cancelled] (…abcd). Use task_status with taskId taskabcd to read the result.",
    "Delegated task taskabcd reached a terminal state. Use task_status with taskId taskabcd to read the result.",
    "[T3 Code: this message came through T3 Code's tools, not from the user typing in this chat.]",
    _SYSTEM_NOTICE,
    f"<system-reminder>\n{_SYSTEM_NOTICE}",
    f"Update on pull request {_PR}, which T3 Code is watching for you:",
    f"Pull request {_PR} was merged into main by a-bot as abc1234, so T3 Code stopped watching it.",
    f"Pull request {_PR} was closed without merging, so T3 Code stopped watching it.",
    f"T3 Code stopped watching pull request {_PR} because it failed to read it from the host 8 times in a row.",
    f"T3 Code stopped watching pull request {_PR} because the T3 Code server cannot use the host: unavailable.",
]


@pytest.mark.parametrize("header", _MACHINE_HEADERS)
@pytest.mark.parametrize(
    ("body", "category"),
    [
        ("No, use blue.", "factual"),
        ("That's wrong.", "factual"),
        ("Stop.", "preference"),
        ("That's not right.", "factual"),
    ],
)
def test_machine_envelope_only_suppresses_at_start(header, body, category):
    message = f"{header}\n\n{body}"
    if header.startswith("<system-reminder>"):
        message += "\n</system-reminder>"
    assert detect_correction(body) == category
    assert detect_correction(f"{body} I saw this example:\n{message}") == category
    expected = None if header.startswith("<system-reminder>") else category
    assert detect_correction(f"I saw this example:\n{message}") == expected
    assert detect_correction(message) is None
    assert build_correction_tags(message) == []


@pytest.mark.parametrize(
    "opening",
    [
        '[T3 Code: the agent in T3 thread "" sent this message, not the user.]',
        '[T3 Code: scheduled task "" sent this prompt, not the user typing in this chat.]',
        'Delegated task "Check output" [] in child thread child-1',
        'Delegated task "Check output" [completed] in child thread ',
        'Delegated task "Check output" [completed] in child thread child-1 is a quote.',
        f"Update on pull request {_PR}, which I am watching:",
        f"Pull request {_PR} was merged into main.",
        "T3 Code stopped watching pull request #42 yesterday.",
    ],
)
def test_incomplete_machine_header_keeps_correction(opening):
    assert detect_correction(f"{opening}\nThis is wrong.") == "factual"


def test_quoted_notice_does_not_hide_an_independent_reminder():
    prompt = f"Example: <system-reminder>{_SYSTEM_NOTICE}</system-reminder>\n<system-reminder>wrong</system-reminder>"
    assert detect_correction(prompt) is None


@pytest.mark.parametrize("header", _MACHINE_HEADERS)
def test_joined_user_correction_uses_only_user_category(header):
    prompt = f"{header}\n\nWrong value.\n\nUser message:\nStop."
    assert detect_correction(prompt) == "preference"
    assert build_correction_tags(prompt) == ["correction", "correction:preference", "auto-detected"]


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (["User message:\nThanks.", "Fix the formatting."], "style"),
        (["User message:\nThanks.", _MACHINE_HEADERS[1], "Wrong value."], None),
        (["User message:\nThanks.", _MACHINE_HEADERS[1], "Wrong value.", "User message:\nStop."], "preference"),
        (["User message:\nFix the tone.", _MACHINE_HEADERS[0], "Wrong value."], "style"),
        (["User message: wrong"], None),
        ([" User message:\nStop."], None),
        (["User message:\r\nNo, use teal."], "factual"),
    ],
)
def test_joined_parts(parts, expected):
    assert detect_correction("\n\n".join([_MACHINE_HEADERS[0], "Wrong value.", *parts])) == expected


def test_owner_first_keeps_own_correction():
    assert detect_correction(f"Stop.\n\n{_MACHINE_HEADERS[0]}\n\nWrong size.") == "preference"


@pytest.mark.parametrize("prefix", ["Thanks, carry on", "/check", "$verify"])
def test_quoted_notice_body_is_not_a_correction(prefix):
    notice = f"<system-reminder>\n{_SYSTEM_NOTICE}\nWrong exit.\n</system-reminder>"
    assert detect_correction(f"{prefix}\n{notice}") is None
    assert detect_correction(f"{prefix}\n{notice}\nFix the tone.") == "style"


@pytest.mark.parametrize("notices", [1, 3])
def test_words_after_a_closed_notice_are_the_owners(notices):
    notice = f"<system-reminder>\n{_SYSTEM_NOTICE}\nWrong exit.\n</system-reminder>\n" * notices
    assert detect_correction(notice) is None
    assert detect_correction(f"{notice}Stop.") == "preference"
    assert detect_correction(f"{notice}{_MACHINE_HEADERS[0]}\n\nWrong size.") is None


@pytest.mark.parametrize("header", [_SYSTEM_NOTICE, *_MACHINE_HEADERS[:2]])
def test_header_discussion_on_same_line_is_user_text(header):
    assert detect_correction(f"{header} is wrong here.") == "factual"


def test_entity_notice_does_not_multiply_line_start_work():
    from brainlayer.pipeline.correction_detection import owner_projection

    def scan_work(size):
        notice = f"<system-reminder>\n{_SYSTEM_NOTICE}\n{'x' * size}\n</system-reminder>"
        text = owner_projection(f"[entity: shelf] Please look. {notice} Thanks a lot.")
        # Count candidate whitespace characters reachable from all line starts
        # without running a quadratic regex on the old implementation.
        starts = work = 0
        for char in text:
            if not char.isspace():
                starts = 0
            work += 1 + starts
            starts += char == "\n"
        return work

    assert scan_work(20000) < 8 * scan_work(5000)
    assert looks_like_live_correction("\n" * 20000 + "Stop now.")


@pytest.mark.parametrize("header", [h for h in _MACHINE_HEADERS if not h.startswith("<system-reminder>")])
def test_sender_boundaries_after_ordinary_reminders(header):
    reminder = "<system-reminder>Wrong exit.\nUser message:\nStop.</system-reminder>"
    machine = f"{header}\nWrong size."
    assert detect_correction(f"{reminder} {machine}") is None
    assert detect_correction(f"Fix the tone.\n\n{reminder}\n{machine}") == "style"
    assert detect_correction(f"{machine}\n{reminder}\nWrong value.") is None
    assert detect_correction(f"{machine}\n\nUser message:\nלא נכון, צריך מדף אחר.") == "factual"


@pytest.mark.parametrize("filler", ["", "The garden has seven beds and a pond. " * 40])
@pytest.mark.parametrize("header", [h for h in _MACHINE_HEADERS if not h.startswith("<system-reminder>")])
def test_machine_header_straight_under_the_marker_is_not_the_owner(header, filler):
    joined = f"{_MACHINE_HEADERS[0]}\n\nThe garden has a pond.\n\nUser message:\n"
    assert detect_correction(f"{joined}{header}\n\n{filler}Wrong valve number.") is None
    assert detect_correction(f"{joined}{header}\n\n{filler}Fine.\n\nUser message:\nWrong valve number.") == "factual"
    assert detect_correction(f"{joined}Wrong valve number.") == "factual"
