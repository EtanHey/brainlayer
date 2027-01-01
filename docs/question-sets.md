# Blind search evaluation

Run `python scripts/question_sets.py --home PRIVATE COMMAND` with a dedicated folder outside Git.
The tool sets the folder to 0700 and replaces its outputs atomically at 0600. Keep inputs private too.
Use one JSON object per line except for the legacy key and private `state.json`.

1. Supply `questions.jsonl` with string `id`, `text`, `kind` (decision, newest, file, person, date,
   exact, hebrew, no-answer), `source` (recorded, graded-before, other-mac, made) and optional `args` object.
   Each `answers/WAY.jsonl` has `id`, ordered string `notes`, boolean `not_sure`, numeric `ms` and
   `error` (null on success). Run `pile` to pool IDs and record their ways privately.
2. `sheet --db STORE --size 10 --second 5 --seed 1` reads chunks read-only and merges identical texts.
   Send each judge only their rows of `sheet.jsonl` grouped by `packet` (A or B prefix).
   Each row has a question and items with neutral names and text. B gets every fifth question.
3. `grades VOTES` takes combined rows with `packet`, `item`, integer `grade` (0–3) and `reason`.
   It reports exact and right/wrong agreement. For disagreements rerun with `--third FILE`
   containing just the listed items in the same format. Those grades decide.
4. `lock --seed 1` seals the questions, private item map, pile of alias lists, grades by question and
   note, sets and log with SHA-256. Sets of 30 rotate through learn, choose and closed.
   `add-grades FILE` logs and reseals new `id, note, grade, reason` rows only.
5. `score --way X --against Y --seed 1` reports all visible sets, groups and kinds, median and p90 ms,
   gains, losses and a paired 95% bootstrap interval in win-rate units. Omit the comparison for one way.
   Missing or failed answers lose. A top-five grade at least `--right-from` (default 2) wins,
   or `not_sure` for no-answer. Ungraded hits count as wrong. `--set S1` checks eligibility without
   filtering. `open --set S3 --reason "final comparison" --way X` logs and moves S3 permanently to learn
   before releasing scores. It accepts the same comparison options.

Alternatively, `import-key FILE` in a fresh home seals the legacy key as one graded-before block,
excludes dropped IDs and defaults to the key’s threshold. It needs no question file.
