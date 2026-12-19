#!/bin/bash
# One AgentX C1 result run of the two-node TP8 server (tp8_two_node.sh): the default build (no measurement stamps)
# with the three host switches (table reuse, the state preparation launch, hold output), 20 minutes of traffic
# (AIPERF_EXPERIMENTAL_FAST=1; FAST=0: one hour), then a SIGTERM stop.
#   tmux new -d -s mi455x_test "FAST=0 ./tp8_run.sh"     # the one-hour run
#   tmux new -d -s mi455x_test ./tp8_run.sh              # 20 minutes
#   EXTRA_ENV="" ./tp8_run.sh                      # the switches off
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$HERE/runs/tp8/run_$(date -u +%m%d_%H%M)}
PEER=${PEER:-ctheliosr-1b112-b09-1}
SW=${EXTRA_ENV-VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
"$HERE/tp8_two_node.sh" sync >/dev/null
"$HERE/tp8_two_node.sh" check
echo "=== $(date -u '+%F %T') TP8 result run (EXTRA_ENV=$SW, ASYNC_DEPTH=${ASYNC_DEPTH:-default})"
OUT="$OUT" EXTRA_ENV="$SW" "$HERE/tp8_two_node.sh" start || exit 1
TP=8 MONO=1 OUT="$OUT" SERVER_LOG="$OUT/node0/server.log" AIPERF_EXPERIMENTAL_FAST=${FAST:-1} "$HERE/wait_and_bench.sh" > "$OUT/bench.out" 2>&1 \
  || echo "the benchmark failed; see $OUT/bench.out"
"$HERE/tp8_two_node.sh" stop
rsync -a -e "ssh -q -o BatchMode=yes" "$PEER:$OUT/node1" "$OUT/" 2>/dev/null
echo "=== $(date -u '+%F %T') done"
python3 - "$OUT" <<'PY'
import glob, json, re, statistics, sys
out = sys.argv[1]
s = open(f"{out}/node0/server.log", errors="replace").read()
st = [(float(x), float(y)) for x, y in re.findall(r"Worker_TP0.*steps: period ([0-9.]+) ms, target launch ([0-9.]+) ms", s)]
print(f"step period {statistics.median(x for x, _ in st):.3f} ms, target launch {statistics.median(y for _, y in st):.3f} ms ({len(st)} lines);",
      len(re.findall(r"Traceback|StepTimeout|gfx1250 step: off", s)), "error lines")
for f in glob.glob(f"{out}/results_*/aiperf_artifacts/profile_export_aiperf.json"):
    j = json.load(open(f))
    itl, t, u = j["inter_token_latency"], j["time_to_first_token"], j["output_token_throughput_per_user"]
    print(f"requests {j['request_count']['avg']:.0f}, errors {j.get('error_request_count', {}).get('avg', 0):.0f}; ITL p50 {itl['p50']:.3f} p90 {itl['p90']:.3f} mean {itl['avg']:.3f} ms; "
          f"interactivity p50 {u['p50']:.0f}, P90 (p10 of the requests) {u['p10']:.0f} tok/s; TTFT p50 {t['p50']:.0f} ms")
PY
