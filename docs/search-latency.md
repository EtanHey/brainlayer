# Measuring BrainBar search latency

Run on the Mac whose installed BrainBar you intend to measure. Use a free
heavy-run slot with no concurrent benchmark. Choose a new private output file.
Progress and a table go to stderr.

```sh
umask 077
heavy-run --lane search-latency -- python3 scripts/search_latency_bench.py > run.json
```

One initialized stdio bridge serves 50 sequential questions per pass. Use
`--passes 2` to repeat in that session, `--timeout 30` for each RPC and
`--limit 1800` for the session, in seconds. A timeout stops the session with
a nonzero exit and partial JSON, preserving completed rows. Machine probes
and cleanup have separate short timeouts.

Check `headline.status` before using `summary.helper.e2e` as the headline. It measures the request through
reply decoding, excluding initialization and the first query of the run
(reported as `first`). Each route and available stage has nearest-rank p50,
p95, max and sample count. Empty answers, errors, degraded searches and each
local reason stay out of the headline. Only known uncached answers qualify.
`summary.helper_cached` reports cache hits separately. On repeated passes or
back-to-back runs the cache may serve most questions. The table shows both
counts and suppresses the helper row below 20 uncached answers, when
nearest-rank p95 necessarily equals the maximum. JSON keeps the descriptive
statistics and marks the headline "too few uncached answers". Missing stages
contribute no sample. Servers such as 1.6.29 still give end-to-end measurements
under `helper_unknown_cache`. Missing build identity stays
unknown or null. Initialization does not expose the chunk count or current
embedder device. A stats call can open a writable store, so the bench skips it.

## M4 bridge ratchet

For a regression check, verify that the installed app's GitCommit and keg's
BUILD_SHA match the intended revision. Set `EXPECTED_SHA` to that full
40-character revision. Run this **instead of** the descriptive command above.
A preceding run can warm the cache.

```sh
umask 077
heavy-run --lane search-latency -- python3 scripts/search_latency_bench.py \
  --ratchet "${EXPECTED_SHA:?supply the expected installed revision}" > ratchet.json
```

The ratchet always calls the installed stdio bridge. It accepts one sequential
pass over the pinned workload in file order. It checks the revision returned by
initialize, the Apple M4 Max chip, at least 600 seconds of HID idle time at
both endpoints, and per-request device, away state and retry observations.
Do not change user presence or device policy to obtain a reading. The server
revision check cannot establish the keg revision on its own. Hosted tests
use a synthetic stdio peer and never need a user corpus.

Read both verdicts in `ratchet`. The command exits zero only when both are green.

- **Comparison** uses the same 40 uncached helper questions as main. Nearest-rank
  p50 must be at most 3,268.876 ms and p95 at most 3,522.567 ms. The first
  request, three historical local answers and six absent-tag controls stay
  outside this cohort. Recovering a local answer changes the descriptive
  headline but cannot hide a regression in the matched cohort.
- **Health** requires 44 nonempty uncached helper answers, including the first,
  and six verified misses. A nonempty local answer after a helper miss on one
  of the three historical fallbacks still permits a latency comparison, but
  health reports `DEGRADED` and the command exits nonzero. A new failure,
  unexpected empty, incomplete run or missing required evidence makes the
  comparison `INCOMPARABLE`. A green latency check says nothing about relevance.

The six controls use synthetic absent tags. On this router a completed helper
miss leads to a local lookup. A verified miss requires the local
`empty_results` reason, the complete empty text response, no conflicting
structured results, and both helper and local times. A busy helper, expired
budget, interrupted text search, cache hit, error, blank response or invented
hit fails the control. The check requires all timed stages to sum to the router
total and rejects overlap. For the text-only file route the bench counts
bullets in the related knowledge section. That count depends on the text
format and cannot verify relevance. Unrecognized evidence cannot pass.

`all` reports the available timings across every completed reply. `routes`
includes the first call and any failed attempt. `attempted`, `unattempted`
and `failed_attempt` account for a stopped session. `empty` counts observed
empty replies even when a control fails. `expected_empty` counts verified
controls, `invalid_controls` counts attempted controls without proof, and
`unexpected_empty` counts empties on other questions. `local_answers` counts
nonempty recoveries after helper misses. Inspect row outcomes and
`missing_stages` and `missing_observations` for gaps. The descriptive command
can exit zero after receiving degraded replies. Only the ratchet enforces
the comparison and health checks.

## Verifying the flat binary scan

Use the timed bridge replies to check which scan actually ran. Each benchmark
row records `flat`. The `flat_counts` totals cover every attempted request,
including the first call and local confirmations of helper misses.

| Value | Evidence |
| --- | --- |
| `load` | The helper built the matrix from a pinned SQLite view, or refreshed the changed rows, and used it. |
| `reuse` | The helper verified an existing matrix and used it again. |
| `fallback` | At least one pass fell back to native sqlite-vec MATCH. The reason stays in the helper log. |
| `unknown` | No valid observation arrived. This includes a failed request without a reply. |

Look for a `load` followed by `reuse` on different uncached questions with
no intervening database changes. A short vector time alone proves neither.
The scan observation describes the last successful scan unless any pass
fell back. Multiple passes count once per request. A native fallback can
still return valid hits, but makes the ratchet comparison `INCOMPARABLE`
even on a control. The same 40 questions still determine the reported
latencies.

Read `ratchet.flat_comparison` for a claim about the scan across the whole
pass. It mirrors `comparison` only when every request reports `load` or
`reuse`. Otherwise it is `INCOMPARABLE`. Older bridges, result cache hits
and routes outside the fast helper, such as file recall, can lack this
observation. The original latency verdict and exit status remain usable
when evidence is missing. A green latency verdict alone cannot establish
which scan served those requests.

### Memory and reloads

The fast helper mirrors the default sqlite-vec 0.1.6 or 0.1.9 binary layout
in one process-wide matrix. Each active row needs 128 vector bytes and an
8-byte rowid. At 2 million rows that is about 259 MiB. The limits are
7,340,032 active rows (952 MiB) and 14,680,064 physical slots, including
holes. These figures cover the matrix only, not the model or the rest of
the helper. The distance array and its partition copy each need up to
14 MiB. XOR uses blocks of 16,384 rows
(2 MiB each), with additional block-sized arithmetic temporaries on NumPy
1.x. Cutoff ties are read in blocks and at most 4,096 winners reach SQL.

The helper pins a read view through candidate selection, metadata lookup
and any retry. It checks file identity and compares each SQLite data version
on the connection that issued it. A version change triggers an incremental refresh.
A new file identity or thread, a lost reader, a schema change, unreliable row IDs, insufficient space or more than 65,536 deleted rows still in place require a full reload. The old
matrix is released before rebuilding. The vector timer includes that work,
SQL and the second scan on a retry. A busy scan slot, an unsupported layout,
an exceeded limit or an unsafe current view uses native MATCH. The helper
creates no persistent index.

## Installed 1.6.31 measurement

On 23 December 2026, each Mac completed one 50-question run through the
installed 1.6.31 stdio bridge. SHA-256 checks verified that both ran the
same unchanged benchmark script and workload from main. On each Mac, the
app's `GitCommit`, the keg's `BUILD_SHA` and the bridge's server revision
matched `572a4297cb5b2c63e97f55e930f5288e2a21c08b`.

The machines used different stores and had different idle times. Neither run
identified the encoder device. The endpoint readings alone cannot establish
which device served a request.

| Accounting | M4 Max | M1 Pro |
| --- | ---: | ---: |
| Completed / attempted | 50 / 50 | 50 / 50 |
| First helper call, separate (ms) | 3,592.386 | 903.688 |
| Eligible uncached helper answers after first | 40 | 41 |
| Local lookups after helper misses | 9 | 8 |
| Of those, nonempty local answers | 3 | 1 |
| Final empties | 6 | 7 |
| Of those, absent-tag controls | 6 | 6 |
| Other empties | 0 | 1 |
| Reported cache hits / errors | 0 / 0 | 0 / 0 |
| HID idle at start / end (seconds, rounded) | 11,816 / 11,963 | 185 / 211 |

Each stage shows nearest-rank p50 / p95 in milliseconds, calculated independently.
Sample counts follow the column headings unless shown in parentheses. Eligible
columns exclude the first call and all local routes. Only the M4 cohort sets
the ratchet.

| Stage | M4 all (50) | M4 eligible (40) | M1 all (50) | M1 eligible (41) |
| --- | ---: | ---: | ---: | ---: |
| End to end | 3,268.876 / 5,127.343 | 3,268.876 / 3,522.567 | 426.894 / 903.688 | 405.281 / 659.809 |
| Router total (t) | 3,265.5 / 5,126.1 | 3,265.5 / 3,502.6 | 426.5 / 902.3 | 404.8 / 659 |
| Helper wait (w) | 0.4 / 2.3 | 0.4 / 1.4 | 0.4 / 14.2 | 0.4 / 14.2 |
| Embedding (e) | 112.8 / 176.1 (49) | 120.7 / 212.3 (39) | 31.8 / 197.4 (49) | 31.9 / 190.7 (40) |
| Vector search (k) | 2,477.7 / 3,015.8 | 2,865.4 / 2,964.1 | 163.6 / 508.6 | 161.5 / 508.6 |
| Float rerank (v) | 75.1 / 161.4 | 82.8 / 161.4 | 40 / 137.8 | 50.2 / 123.9 |
| Full-text merge (f) | 50.8 / 113.6 | 55.4 / 113.6 | 11.2 / 50.3 | 13.6 / 50.3 |
| Ranking (r) | 21.1 / 88.1 | 23.1 / 88.1 | 8.6 / 59.6 | 9.8 / 59.6 |
| Other helper work (h) | 79.6 / 142.9 | 75.9 / 128.1 | 63.9 / 73.4 | 63.7 / 71.4 |
| Knowledge graph (g) | 3.3 / 23.7 | 3.5 / 14.9 | 0.2 / 0.7 | 0.3 / 0.7 |
| Formatting (p) | 0.3 / 0.4 | 0.3 / 0.4 | 0.4 / 0.4 | 0.4 / 0.4 |
| Local lookup (l) | 19.4 / 7,267.2 (9) | — (0) | 8.1 / 1,323 (8) | — (0) |
| Unattributed (u) | 0 / 0.1 | 0 / 0.1 | 0 / 0.1 | 0 / 0.1 |

All 40 eligible M4 calls reported both k and v, consistent with binary KNN
followed by float reranking. Eleven code and Hebrew questions spent under
one second in k. Their median k was 686.7 ms, compared with 2,886.9 ms for
the other 29. Median v was 51.0 and 87.2 ms respectively. A filtered binary
search can retry with a larger candidate pool inside k. The installed version
did not report retries, candidate counts or per-request device and presence.
Run order and question type remain confounded. The timing data alone cannot
identify which requests retried or explain the difference.

Each run lacks one eligible embedding time on the file route.
The receipts also lack per-request result counts and interruption flags.
The six control empties on each machine are observations only. Neither run
can certify the misses under the new evidence rules or pass the health check.

### Retrieval quality

The separate installed M4 agada run on 23 December used 67 original questions.
All 67 prepared inputs matched July 2026, including wording, filters, labels
and low-power designations. The recovered July rankings show that **recall@5
fell from 46% to 14% on the same 25 questions with positive labels**.
December returned 11 empty replies across all 67 questions. Five of those
questions had known positives, accounting for 12 relevant question–chunk pairs.

The standard set excludes 12 low-power questions, leaving 55. A relevant pair
links a question to a chunk with a label of at least 2.

| Standard metric (55 questions) | Installed M4 | July |
| --- | ---: | ---: |
| Recall@5 | 0.0636 | 0.2091 |
| Recall@50 | 0.0939 | 0.3448 |
| MRR | 0.0795 | 0.1742 |
| P@5 | 0.0182 | 0.0873 |

The M4 contained all 52 relevant question–chunk pairs in the standard set
(22 distinct chunks). Excluding questions with missing relevant IDs leaves
all 55 questions and the same scores. The scorer averages recall per question
and assigns zero to the 30 without positive labels, so the standard ceiling
is 25/55. The positive-only view uses the same 52 pairs.

| M4 cohort | Questions | Recall@1 | Recall@5 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard, all retained | 55 | 5.45% | 6.36% | 6.36% | 9.39% |
| At least one relevant label | 25 | 12.00% | 14.00% | 14.00% | 20.67% |

Of the 40 relevant pairs in July's top 50 on the standard set, December
retained eight and gained none. Increasing the December limit to 100 with
the same arguments recovered **none of the 32 missing pairs**.

| December reply | Standard questions | July pairs at 50 | December pairs at 50 | Missing at 50 | Recovered at 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | 10 | 12 | 0 | 12 | 0 |
| Nonempty entity card | 27 | 17 | 2 | 15 | 0 |
| Nonempty hybrid | 18 | 11 | 6 | 5 | 0 |

These groups describe the December replies. July's build, executed arguments,
routing, corpus state and provenance rules remain unverified. The rankings
cannot explain the losses or establish comparable placebo rates.

Across all 67 questions, the M4 held all 73 labelled chunks, including all
23 relevant chunks in the vector index. The M1 held none of the 73, giving
it zero comparable pairs out of the standard 52. **ID-based recall on the M1
is unmeasurable.** Presence in the M4 index does not establish eligibility
under each filter. The quality gate remains red. These results cannot isolate
a cause or establish a speed improvement.

### Exploratory recent-note check

A separate sample covered 40 notes per Mac stored since 9 December 2026.
Searching by the opening 12 words produced 11/40 mentions on M4 and 27/40
on M1. One M4 mention had no rank. Requiring the stored ID in ranked results
leaves **10/40 on M4 and 27/40 on M1**. The all-words control reported 40/40
on each machine by the original counting method. The samples were local to
each Mac and did not measure immediate read-after-write behaviour.

## Reading result._meta.ms

BrainBar measures every search. The bench requests timings on every
`tools/call` by setting `params._meta["brainlayer/timing"]` to JSON `true`.
For example, send these params:

```json
{"name":"brain_search","arguments":{"query":"fixture"},"_meta":{"brainlayer/timing":true}}
```

Only boolean true opts in. Otherwise the reply costs zero extra bytes and
keeps exactly `{"s":"h"}` or `{"s":"l","why":"…"}` in `result._meta`.
A local fallback that did not finish adds `"cut":"time_limit"` or `"cut":"database_error"`,
and its text says the list is incomplete or that nothing was found yet. It stops at about 8 s.
SQLite checks the time between small steps, so a step that takes long can run over; a search
that ends late this way is reported as cut too.
A search that asks for timings is left out of the record of agents' questions.
The flag is outside tool arguments. Servers ignoring it yield `stages: unavailable`.

The existing s and why fields retain their meanings. Times are milliseconds
rounded to tenths. Add the following fields to get t (router elapsed before
MCP serialization). Omitted stages were unavailable or skipped.

| Key | Work |
| --- | --- |
| w | Helper admission, transport and waiting outside measured helper work. Includes all waiting if no helper timing returned. |
| s | Finding the project from the working folder, which starts git. Only for a caller without a project whose role needs one |
| q | Exact id lookup and adding known names for the question's words |
| e | Embedding wait, including timeout |
| k | Binary KNN or direct float vector search |
| v | Float rerank after binary KNN |
| f | FTS merge |
| r | Fusion and ranking through MMR |
| x | Local reranking of up to 30 notes (20 for questions under five words), including first load and failed attempts |
| n | Reading the summaries of the found notes' sessions |
| h | Other helper work, including cache lookup, retries and event loop teardown |
| g | Entity detection, SQL facts and local KG section |
| p | Helper and router formatting |
| l | Local database search on fallback |
| u | Unattributed router time |

Stage `v` reads the exact vector of each candidate. sqlite-vec reaches one by walking about
470 pages. In its idle moments the search helper notes the page numbers of every block
(`vector_pages.py`, about 9 MB of memory, kept until the helper ends), and then reads two
pages. It also lists the pages in the write-ahead log. That list grows with the log (about
62 MiB for a million pages) and starts again when the log does. After a start `v` is
therefore slow until the helper has had some idle minutes, and it stays slow for a vector
whose page is still in the write-ahead log.

With timing enabled, five optional fields sit beside `ms` in `result._meta`.
They never contribute to duration sums.

| Field | Observation |
| --- | --- |
| d | Resolved device of the model that encoded the query, `cpu` or `mps` |
| i | Presence decision from the automatic policy's idle reading, `present` or `away` |
| b | Any completed binary pass retried with a larger candidate pool (1), or all completed without retry (0) |
| x | A time-limited full-text lookup was interrupted (1), even if semantic results survived |
| f | Binary scan mode, `load`, `reuse` or `fallback`. The separate `ms.f` still measures full-text time. |

An unavailable device, presence decision or binary retry observation stays
unknown. In 1.6.32, recognizing a known entity adds
card details to the ranked search. It no longer starts a separate search
for notes about that entity. Durations add across passes. A later pass
cannot clear an earlier retry.
Without a completed binary pass, `b` is absent. Device and presence labels
require consistent observations across encodes. A policy that never reads
idle time cannot supply a presence decision.

When `x` is 1, text matches ranked before the clock stopped are still used.
That reply is not cached.

How the helper ranks depends on how many notes each word matches. Totals below
add up the words, so a note with two of them counts twice.

| Query | Order of work |
|---|---|
| Reader cannot report transaction state | One statement |
| Any index size, for a plain OR query | First rank the rarest words that fit together in 20,000 matches, skipping words present in at least half the notes. Then finish counting. Up to 80,000 matches, rank the whole query if needed. Above that, try to settle the list in parts before ranking all words. |
| No scoring word fits the first part and scoring words total over 500,000 matches | Before ranking in parts, rank matches shared by the rarest word and any other scoring word if there are at least two and the rarest has at most 180,000 matches. Otherwise start with the newest 20,000 matches. |

A query that cannot be split by word (all words required, a phrase, an expanded
query) counts as one word.

A stopped search can still have no text matches: when it runs as one statement,
when the clock stops during counting or the first step, or when a filter
excludes every note ranked so far. Counting and the first step cost time, so a
search that one statement would finish just inside the clock can stop.

A finished list has the same notes in the same order as one statement, except
among notes whose scores are equal to within float noise (1 part in 10^12).
Which of those comes first, or takes the last place, may differ.

The optional c=1 flag marks a hybrid result cache hit and is excluded from
the sum. The o=1 flag is also excluded. It warns that helper stages exceeded
the helper total before clamping, at microsecond precision. The bench keeps
these flags as `cached` and `overlap` on individual rows. Embedding may already have run. Timings belong to the current call.
Aggregate timers are excluded to avoid counting nested work twice. Child
intervals are capped at the parent after rounding. Background work continuing
after a timeout contributes only the foreground wait. Detailed JSON logging
still requires BRAINLAYER_SEARCH_PROFILE=1.

Encoding the full example reply with MCPFraming adds 102 UTF-8 bytes
including the comma (measured against the same reply without ms). Actual size
varies with stage presence and digits. The raw JSON compaction ladder is
for tools/list. Clients may expose result metadata to the model.

```text
,"ms":{"t":123.4,"w":2.1,"e":23.4,"k":33.1,"v":4.2,"f":12.3,"r":18.2,"h":27.3,"g":0.1,"p":2.2,"u":0.5}
```

## Side effects

The bench submits ordinary searches without unread delivery. The helper
uses the read-only pool, which skips retrieval strengthening even on cache
hits. Local reads do not mark messages delivered. This path does not write
chunk access counts or injection events. It warms caches, updates transport
counters and records the latest search in operation-receipts.json (time,
duration, count and failure state). Existing logging and configured KG
degradation telemetry still apply. The report keeps question IDs and
measurements, discarding result content and bridge stderr.
