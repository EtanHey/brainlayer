#!/usr/bin/env bash
# Smoke test: prove the BrainLayer MCP transport exposes brain_search on the
# first tools/list and can serve a query quickly over the BrainBar daemon socket.
#
# Usage:
#   scripts/smoke/firstturn-brainlayer-smoke.sh [socket_path]
#
# Environment:
#   DEADLINE_SECS=8    Response deadline for tools/list + query
#   QUERY=agent-html   Query passed to brain_search
#   NUM_RESULTS=1      brain_search result limit
#   RAW_OUTPUT_PATH=   Optional file receiving the raw JSON-RPC response

set -euo pipefail

SOCK="${1:-/tmp/brainbar.sock}"
DEADLINE_SECS="${DEADLINE_SECS:-8}"
QUERY="${QUERY:-agent-html}"
NUM_RESULTS="${NUM_RESULTS:-1}"
RAW_OUTPUT_PATH="${RAW_OUTPUT_PATH:-}"

if [[ ! "$NUM_RESULTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "FAIL: NUM_RESULTS must be a positive integer"
  exit 2
fi

adapter="$(dirname "$0")/../../brain-bar/Scripts/brainbar_stdio_adapter.py"
for cmd in date python3 timeout; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "FAIL: required command not found: $cmd"
    exit 2
  fi
done

if [[ ! -S "$SOCK" ]]; then
  echo "FAIL: socket not found: $SOCK"
  exit 2
fi

# MCP stdio framing = newline-delimited JSON-RPC.
init='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"firstturn-smoke","version":"1.0"}}}'
inited='{"jsonrpc":"2.0","method":"notifications/initialized"}'
listtools='{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
json_query="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$QUERY")"
callsearch='{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"brain_search","arguments":{"query":'"$json_query"',"num_results":'"$NUM_RESULTS"'},"_meta":{"brainlayer/unrecorded":true}}}'

echo "== first-turn BrainLayer smoke =="
echo "socket: $SOCK   deadline: ${DEADLINE_SECS}s   query: $QUERY"

start=$(date +%s)
set +e
out="$(printf '%s\n%s\n%s\n%s\n' "$init" "$inited" "$listtools" "$callsearch" \
  | timeout "$DEADLINE_SECS" python3 "$adapter" --socket "$SOCK")"
rc=$?
set -e
end=$(date +%s)
elapsed=$((end - start))

if [[ -z "$out" ]]; then
  echo "FAIL: no output from MCP socket (rc=$rc, ${elapsed}s)"
  exit 2
fi

if [[ -n "$RAW_OUTPUT_PATH" ]]; then
  if [[ -e "$RAW_OUTPUT_PATH" ]]; then
    chmod 600 "$RAW_OUTPUT_PATH"
  fi
  (
    umask 077
    : > "$RAW_OUTPUT_PATH"
    chmod 600 "$RAW_OUTPUT_PATH"
    printf '%s\n' "$out" > "$RAW_OUTPUT_PATH"
  )
fi

if [[ "$rc" -eq 124 ]]; then
  echo "FAIL: MCP socket command timed out after ${DEADLINE_SECS}s"
  echo "--- raw (first 600 chars) ---"
  echo "${out:0:600}"
  exit 2
fi

# Replies can arrive out of order. Neither a tool description nor retrieved
# text is evidence of success or failure for a different request.
check="$(python3 -c '
import json, sys

replies = {}
for line in sys.stdin:
    try:
        reply = json.loads(line)
    except ValueError:
        sys.exit("FAIL: invalid JSON from MCP socket")
    if not isinstance(reply, dict) or reply.get("jsonrpc") != "2.0":
        sys.exit("FAIL: invalid JSON-RPC message")
    key = reply.get("id")
    if type(key) is not int or key not in (1, 2, 3):
        continue
    if key in replies:
        sys.exit(f"FAIL: duplicate reply for id {key}")
    result = reply.get("result")
    replies[key] = (
        result if isinstance(result, dict) and "error" not in reply and result.get("isError", False) is False else None
    )

tools = (replies.get(2) or {}).get("tools")
if replies.get(1) is None:
    sys.exit("FAIL: initialize did not return a successful result")
if not isinstance(tools, list) or not any(isinstance(t, dict) and t.get("name") == "brain_search" for t in tools):
    print("list_failed")
elif replies.get(3) is None:
    print("search_failed")
else:
    print("ok")
' <<<"$out")"

if [[ "$check" != list_failed ]]; then
  echo "PASS check1: brain_search exposed on first-turn tools/list (${elapsed}s)"
else
  echo "FAIL check1: brain_search NOT in first tools/list (rc=$rc, ${elapsed}s)"
  echo "--- raw (first 400 chars) ---"
  echo "${out:0:400}"
  exit 1
fi

if [[ "$check" == ok && "$rc" -eq 0 ]]; then
  echo "PASS check2: brain_search('$QUERY') returned without timeout (${elapsed}s total)"
else
  echo "FAIL check2: brain_search call timed out or errored"
  echo "--- raw (first 600 chars) ---"
  echo "${out:0:600}"
  exit 1
fi

echo "RESULT: PASS - first-turn BrainLayer parity OK on $SOCK"
