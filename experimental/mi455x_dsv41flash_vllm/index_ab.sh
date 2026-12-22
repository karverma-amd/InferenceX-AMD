#!/bin/bash
# The indexer K cache's key format on one 4-GPU host (TP4, C1, --monokernel): AgentX result runs, one server start an
# arm, with the three host switches of the TP8 runs and the default (no measurement) build.
#   fp8      vLLM's FP8 index keys (INDEX_DTYPE=fp8)
#   mxfp4    MXFP4 index keys (INDEX_DTYPE=mxfp4)
#   nofence  mxfp4 + VLLM_DSV41_MONO_NOFENCE_EVENT=1 (the target launch's event without HIP's system-scope fence)
#   hwq1     mxfp4 + GPU_MAX_HW_QUEUES=1 (HIP's streams on one hardware queue; SGLang's gfx1250 step runs so)
#   front    mxfp4 + the two orderings of patches_tp8_front (VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2);
#            that folder's patches are applied for this arm only
# The patches are patches_tp8/ and patches_tp8_next/ unless PATCHES_DIR names one folder with a whole set.
# Each arm is 20 minutes of traffic (FAST=0: one hour) and about 6 minutes of loading. An arm starts only on idle
# GPUs, and the queue stops, with a SIGTERM to its own server, when a GPU process that is not its container appears
# (two checks in a row) or its container is stopped by someone else.
#
#   tmux new -d -s mi455x_test ./index_ab.sh                 # the mxfp4 arm (the default)
#   tmux new -d -s mi455x_test "ARMS='mxfp4 fp8' ./index_ab.sh"
#   GSM8K=/path/gsm8k_test.jsonl ./index_ab.sh               # the GSM8K run (real verification) instead of AgentX
#   RECALL=1 GSM8K=/path/gsm8k_test.jsonl ./index_ab.sh      # recall.py's four long-context checks before it
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARMS=${ARMS:-mxfp4}
NAME=${NAME:-mi455x_test}
SW=${EXTRA_ENV-VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1 VLLM_DSV41_MONO_HOLD_OUTPUT=1}
AB=${AB:-$HERE/runs/index_ab_$(date -u +%m%d_%H%M)}
GSM8K=${GSM8K:-}
mkdir -p "$AB"
exec > >(tee -a "$AB/queue.log") 2>&1
PATCHES_DIR=${PATCHES_DIR:-}
if [ -z "$PATCHES_DIR" ]; then
  PATCHES_DIR="$AB/patches"; mkdir -p "$PATCHES_DIR"
  cp "$HERE"/patches_tp8/*.patch "$HERE"/patches_tp8_next/*.patch "$PATCHES_DIR"/
fi

idle() { [ "$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | sed -E "s/.*: //" | tr -d "\n")" = 0000 ] && [ "$(rocm-smi --showpids 2>/dev/null | grep -c -E "^[0-9]")" = 0 ]; }
others() {   # GPU processes that are not this queue's container
  local o; o=$(docker top "$NAME" -eo pid 2>/dev/null | tail -n +2)
  for x in $(rocm-smi --showpids 2>/dev/null | awk '/^[0-9]/{print $1}'); do
    echo "$o" | grep -qw "$x" || ps -o pid=,user=,comm= -p "$x" 2>/dev/null
  done | sed 's/^ *//' | grep -v '^$'
}
stop_server() {   # SIGTERM, then the container's exit: a killed engine leaves VRAM held on these hosts
  date +%s > "$AB/stop_begin"
  docker exec "$NAME" pkill -TERM -f "vllm serve" >/dev/null 2>&1
  for _ in $(seq 1 60); do docker ps --format '{{.Names}}' | grep -qx "$NAME" || break; sleep 2; done
  docker ps --format '{{.Names}}' | grep -qx "$NAME" && { echo "the server did not stop in 120 s: docker stop"; docker stop -t 60 "$NAME" >/dev/null 2>&1; }
  docker rm "$NAME" >/dev/null 2>&1
}
monitor() {
  local hits=0
  while [ -f "$AB/arm_running" ]; do
    sleep 15
    local o; o=$(others)
    if [ -n "$o" ]; then hits=$((hits + 1)); else hits=0; fi
    if [ $hits -ge 2 ]; then
      echo "$(date -u +%T) ANOTHER JOB ON THE GPUS: $o"; echo "$o" > "$AB/abort"
      pkill -TERM -f "infx.bench agentic"; pkill -TERM -f aiperf; pkill -TERM -f gsm8k.py
      stop_server; return
    fi
  done
}

for arm in $ARMS; do
  pdir="$PATCHES_DIR"
  case $arm in
    front|wqkv|ifront1|ifront2)
             index=mxfp4
             case $arm in
               front)   sw="$SW VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2" ;;
               wqkv)    sw="$SW VLLM_DSV41_MONO_WQKV_EARLY=1" ;;
               ifront1) sw="$SW VLLM_DSV41_MONO_INDEX_FRONT=1" ;;
               ifront2) sw="$SW VLLM_DSV41_MONO_INDEX_FRONT=2" ;;
             esac
             pdir="$AB/patches_front"; mkdir -p "$pdir"; cp "$HERE"/patches_tp8/*.patch "$HERE"/patches_tp8_next/*.patch "$HERE"/patches_tp8_front/*.patch "$pdir"/ ;;
    front_x8row|front_rfast|front_all|front_prime|front_shug|front_x8row_shug)  # front + the fp8 levers (patches_tp8_fp8levers): bit-identical reorders, recall must stay 20/20
             index=mxfp4
             case $arm in
               front_x8row) lev="VLLM_DSV41_MONO_X8_ROW=1" ;;
               front_rfast) lev="VLLM_DSV41_MONO_ROUTER_FAST=1" ;;
               front_all)   lev="VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_ROUTER_FAST=1" ;;
               front_prime) lev="VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_ROUTER_FAST=1 VLLM_DSV41_MONO_ROUND=2" ;;  # ROUND=2 primes the first round (overrides SW's ROUND=1)
               front_shug)  lev="VLLM_DSV41_MONO_SHUG_SPLIT=1" ;;
               front_x8row_shug) lev="VLLM_DSV41_MONO_X8_ROW=1 VLLM_DSV41_MONO_SHUG_SPLIT=1" ;;  # the winning x8_row + the new shug_split
             esac
             sw="$SW VLLM_DSV41_MONO_WQKV_EARLY=1 VLLM_DSV41_MONO_INDEX_FRONT=2 $lev"
             pdir="$AB/patches_$arm"; mkdir -p "$pdir"; cp "$HERE"/patches_tp8/*.patch "$HERE"/patches_tp8_next/*.patch "$HERE"/patches_tp8_front/*.patch "$HERE"/patches_tp8_fp8levers/*.patch "$pdir"/ ;;
    fp8)     index=fp8;   sw="$SW" ;;
    mxfp4)   index=mxfp4; sw="$SW" ;;
    nofence) index=mxfp4; sw="$SW VLLM_DSV41_MONO_NOFENCE_EVENT=1" ;;
    hwq1)    index=mxfp4; sw="$SW GPU_MAX_HW_QUEUES=1" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  out="$AB/$arm"; mkdir -p "$out"; rm -f "$AB/abort"
  n=0
  until idle; do
    n=$((n + 1)); [ $n -gt 20 ] && { echo "$(date -u +%T) the GPUs are in use: not running ($(others | tr '\n' ';'))"; exit 1; }
    echo "$(date -u +%T) GPUs in use: waiting"; sleep 30
  done
  echo "=== $(date -u '+%F %T') arm $arm ($(ls "$pdir"/*.patch | wc -l) patches; index keys $index; $sw):" \
       "no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit)" \
       "numa_balancing=$(cat /proc/sys/kernel/numa_balancing) governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
  s0=$(date +%s); : > "$AB/arm_running"
  NAME="$NAME" MONO=1 INDEX_DTYPE="$index" SYNTHETIC=$([ -n "$GSM8K" ] && echo 0 || echo 1) EXTRA_ENV="$sw" \
    PATCHES_DIR="$pdir" OUT="$out" "$HERE/serve.sh" | tail -1
  monitor & mon=$!
  if [ -n "$GSM8K" ]; then
    until curl -sf -m 5 http://localhost:8000/health >/dev/null; do
      docker ps --format '{{.Names}}' | grep -qx "$NAME" || break; sleep 10
    done
    if curl -sf -m 5 http://localhost:8000/health >/dev/null; then
      if [ "${RECALL:-0}" = 1 ]; then   # about 2 minutes: keys prefill wrote and keys decode wrote, the kernel's path and vLLM's
        for args in "--records 3000 --seed 3000" "--mode generated --records 150" "--records 3000 --seed 3000 --logprobs" "--mode generated --records 150 --logprobs"; do
          # shellcheck disable=SC2086
          python3 "$HERE/recall.py" $args --asks 20 | grep -E "^RECALL|WRONG|did not"
        done
      fi
      python3 "$HERE/gsm8k.py" --data "$GSM8K" --n 1319 --out "$out/gsm8k.json" > "$out/gsm8k.log" 2>&1
      tail -1 "$out/gsm8k.log"
    else
      echo "the server did not come up"; grep -nE "Traceback|Error" "$out/server.log" | head -5 | cut -c1-200
    fi
  else
    TP=4 MONO=1 OUT="$out" SERVER_LOG="$out/server.log" AIPERF_EXPERIMENTAL_FAST=${FAST:-1} "$HERE/wait_and_bench.sh" > "$out/bench.out" 2>&1 \
      || echo "the benchmark failed; see $out/bench.out"
  fi
  rm -f "$AB/arm_running"; wait $mon 2>/dev/null
  why=""
  [ -f "$AB/abort" ] && why="another job on the GPUs: $(tr '\n' ';' < "$AB/abort")"
  k=$(timeout 20 docker events --since "$s0" --until "$(date +%s)" --filter container="$NAME" --filter event=kill --format '{{.Time}} signal {{.Actor.Attributes.signal}}' 2>/dev/null)
  [ -z "$why" ] && [ -n "$k" ] && why="the container was killed from outside: $k"
  [ -z "$why" ] && stop_server
  python3 - "$out" "$arm" <<'PY'
import glob, json, re, statistics, sys
out, arm = sys.argv[1:3]
s = open(f"{out}/server.log", errors="replace").read()
st = [(float(x), float(y)) for x, y in re.findall(r"Worker_TP0.*steps: period ([0-9.]+) ms, target launch ([0-9.]+) ms", s)]
keys = re.search(r"index keys (\w+)", s)
bad = len(re.findall(r"Traceback|StepTimeout|gfx1250 step: off", s))
if st:
    print(f"{arm}: index keys {keys.group(1) if keys else '?'}; step period {statistics.median(x for x, _ in st):.3f} ms, "
          f"target launch {statistics.median(y for _, y in st):.3f} ms ({len(st)} lines); {bad} error lines")
else:
    print(f"{arm}: no step lines; {bad} error lines")
for f in glob.glob(f"{out}/results_*/aiperf_artifacts/profile_export_aiperf.json"):
    j = json.load(open(f))
    itl, t, u = j["inter_token_latency"], j["time_to_first_token"], j["output_token_throughput_per_user"]
    print(f"{arm}: requests {j['request_count']['avg']:.0f}, errors {j.get('error_request_count', {}).get('avg', 0):.0f}; "
          f"ITL p50 {itl['p50']:.3f} p90 {itl['p90']:.3f} mean {itl['avg']:.3f} ms; interactivity p50 {u['p50']:.0f}, "
          f"P90 (p10 of the requests) {u['p10']:.0f} tok/s; TTFT p50 {t['p50']:.0f} p90 {t['p90']:.0f} ms")
PY
  if [ -n "$why" ]; then echo "=== $(date -u '+%F %T') arm $arm: STOPPING THE QUEUE: $why"; exit 1; fi
  echo "=== $(date -u '+%F %T') arm $arm done"
  sleep 15
done
echo "=== $(date -u '+%F %T') queue done"
