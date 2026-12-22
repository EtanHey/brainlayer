# Measuring BrainBar search latency

Run `python3 scripts/search_latency_bench.py > run.json` on a machine whose
installed BrainBar you intend to measure. Progress and a table go to stderr.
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

## Reading result._meta.ms

BrainBar measures every search. The bench requests timings on every
`tools/call` by setting `params._meta["brainlayer/timing"]` to JSON `true`.
For example, send these params:

```json
{"name":"brain_search","arguments":{"query":"fixture"},"_meta":{"brainlayer/timing":true}}
```

Only boolean true opts in. Otherwise the reply costs zero extra bytes and
keeps exactly `{"s":"h"}` or `{"s":"l","why":"…"}` in `result._meta`.
The flag is outside tool arguments. Servers ignoring it yield `stages: unavailable`.

The existing s and why fields retain their meanings. Times are milliseconds
rounded to tenths. Add the following fields to get t (router elapsed before
MCP serialization). Omitted stages were unavailable or skipped.

| Key | Work |
| --- | --- |
| w | Helper admission, transport and waiting outside measured helper work. Includes all waiting if no helper timing returned. |
| e | Embedding wait, including timeout |
| k | Binary KNN or direct float vector search |
| v | Float rerank after binary KNN |
| f | FTS merge |
| r | Fusion and ranking through MMR and result assembly |
| h | Other helper work, including cache lookup, retries and event loop teardown |
| g | Entity detection, SQL facts and local KG section |
| p | Helper and router formatting |
| l | Local database search on fallback |
| u | Unattributed router time |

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
