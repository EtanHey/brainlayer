# Blind search evaluation

Run `python scripts/question_sets.py --home PRIVATE COMMAND` with a dedicated folder outside Git.
The tool sets the folder to 0700 and replaces its outputs atomically at 0600. Keep inputs private too.
Use one JSON object per line except for the legacy key and private `state.json`.

1. Supply `questions.jsonl` with string `id`, `text`, `kind` (decision, newest, file, person, date,
   exact, hebrew, no-answer), `source` (recorded, graded-before, other-mac, made) and optional `args` object.
   Each `answers/WAY.jsonl` has `id`, ordered string `notes`, boolean `not_sure`, numeric `ms` and
   `error` (null on success). Run `pile` to pool IDs and record their ways privately.
2. `sheet --db STORE --size 10 --second 5 --seed 1` reads chunks read-only and merges identical texts
   from the same UTC day. Each question stays together with all its notes, even in a size-one packet.
   Send each judge only their rows of `sheet.jsonl` grouped by `packet` (A or B prefix).
   Each row has the sheet day, instructions, a question and items with neutral names, text and
   `created_at`. B gets every fifth question with separate item names.
3. `grades VOTES` takes combined rows with `packet`, `item`, integer `grade` (0–3) and `reason`.
   For grades 2 and 3, include `holds`. For grades 0 and 1 omit all judgment fields.
   - Use `today` for the answer that holds on the sheet day. When asked about the past, use
     `today` for the answer to the historical question as asked. If several items say the same
     thing, give them all one matching nonempty string in `same`.
   - Use `replaced` with `by` naming a `today` item for this question on this judge's sheet.
   - Use `unclear` when the evidence cannot settle the answer.

   The report gives exact and right/wrong agreement. `same_holds` counts agreement among pairs
   where either grade is at least 2. A missing judgment on a lower grade counts as disagreement.
   `open` maps question IDs to reasons. A question needs one current answer, with no uncertainty
   or conflicting answers. A no-answer question needs all grades below 2.
   Rerun `grades VOTES --third FILE` with the original first-round votes unchanged and exactly
   the A items listed in `review` in the third file, in vote format.
   Judgment disputes and open answers bring back the whole question. The third vote decides.
   To exclude a remaining open question before lock, run `drop --id Q --reason "insufficient evidence"`.
   Keep its input rows. Lock refuses any open question.
4. `lock --seed 1` seals the questions, private item map, pile of alias lists, grades by question and
   note, sets and log with SHA-256. Sets of 30 rotate through learn, choose and closed.
   `add-grades FILE` logs and reseals new `id, note, grade, reason` rows with the same judgment
   rules. Use note IDs for `by`. An additional current note must share the current `same` group
   (use the existing note ID for an ungrouped answer). Additions must leave the question settled.
   For a late note that matches a past answer, use `holds: "replaced"`, set `by` to a current
   note ID and set `same` to a note ID replaced by a logged change for this question.
   You can also name a late match already added to that change. Both notes then count on the
   same days. Omit `same` for answers superseded before the first judgments. These never win
   during replay and the command counts them in `replaced_without_same`.
5. `score --way X --against Y --seed 1` reports all visible sets, groups and kinds, median and p90 ms,
   gains, losses and a paired 95% bootstrap interval in win-rate units. Omit the comparison for one way.
   Missing or failed answers lose. `won` requires a top-five note graded at least `--right-from`
   (default 2) that holds on the scoring day. With judgments, use 2 or 3 for `--right-from`
   when grading, scoring or opening a set. `found_any` counts the grade alone. `stale` counts
   losses with a qualifying replaced note. Both ways use `won` for comparison. For no-answer,
   `not_sure` wins under both rules. Ungraded hits count as wrong. `--set S1` checks eligibility without
   filtering. `open --set S3 --reason "final comparison" --way X` logs and moves S3 permanently to learn
   before releasing scores. It accepts the same comparison options.
6. When a fact changes, run
   `replace --id Q --note OLD --by NEW --grade 3 --day 2027-01-01 --reason "decision changed"`.
   Name a current note and a new note ID with grade 2 or 3. The log records the change for the
   whole answer, including aliases, effective that day. Record changes in increasing day order
   per question. Score defaults to the local day and reports `as_of`. Use `--as-of 2026-12-31`
   with the saved run to count by the previous truth. This replays logged changes only. The
   grade-only comparison still uses all known grades.

Alternatively, `import-key FILE` in a fresh home seals the legacy key as one graded-before block,
excludes dropped IDs and defaults to the key’s threshold. It needs no question file.
Without judgments, `won` keeps the old rule and `found_any`, `stale` and `as_of` are null with a warning.
To switch, supply `add-grades` with judgments for every grade 2 or 3, including aliases, in one
file. Keep the original grades. Incomplete or unsettled updates leave the home unchanged.
In homes made before judgments, adding a grade of 2 or 3 now requires this full backfill,
which fails if any answerable question still lacks a grade of 2 or 3.
