#!/bin/bash
# Short AgentX C1 slices with the measurement build on (VLLM_DSV41_MONO_GAP=1): the step log then splits the time between
# two target launches into before the draft launch, the draft launch and after it, on every rank, with the host's side.
# One server start a slice (~6 minutes of loading, then SLICE_S seconds of traffic). Not result runs.
#   fix     patches/ as they are
#   reuse   + VLLM_DSV41_MONO_TABLE_REUSE=1
#   round   + VLLM_DSV41_MONO_ROUND=1
#   both    + both switches
#   next    patches/ + patches_untested/ (not yet run on a GPU), both switches
#
#   tmux new -d -s mi455x_test "ARMS='fix both' ./slices.sh"
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARMS=${ARMS:-fix both}
SLICE_S=${SLICE_S:-150}
AB=${AB:-$HERE/runs/slices_$(date +%m%d_%H%M)}
NAME=${NAME:-mi455x_test}   # the container's name
mkdir -p "$AB"
exec > >(tee -a "$AB/slices.log") 2>&1

NEXT="$AB/patches_next"
mkdir -p "$NEXT" && cp "$HERE"/patches/*.patch "$HERE"/patches_untested/*.patch "$NEXT"/ 2>/dev/null

gpus_idle() {
  rocm-smi --showuse --showmemuse --json 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
sys.exit(1 if any(d[k]["GPU use (%)"] != "0" or d[k]["GPU Memory Allocated (VRAM%)"] != "0" for k in ("card0", "card1", "card2", "card3")) else 0)'
}

for arm in $ARMS; do
  patches=$HERE/patches
  case $arm in
    fix)   sw="" ;;
    reuse) sw="VLLM_DSV41_MONO_TABLE_REUSE=1" ;;
    round) sw="VLLM_DSV41_MONO_ROUND=1" ;;
    both)  sw="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1" ;;
    next)  sw="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1"; patches=$NEXT ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  out="$AB/$arm"
  echo "=== $(date -u '+%F %T') slice $arm ($(ls "$patches"/*.patch | wc -l) patches${sw:+, $sw}), ${SLICE_S}s:" \
       "no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit)" \
       "numa_balancing=$(cat /proc/sys/kernel/numa_balancing) governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
  until gpus_idle; do echo "$(date -u +%T) waiting for idle GPUs"; sleep 30; done
  NAME="$NAME" PATCHES_DIR="$patches" EXTRA_ENV="VLLM_DSV41_MONO_GAP=1 $sw" ROTATION=vote MONO=1 OUT="$out" "$HERE/serve.sh"
  ok=1
  until curl -sf -m 5 http://localhost:8000/health >/dev/null; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$NAME" || grep -qE "Traceback|EngineCore failed" "$out/server.log" 2>/dev/null; then ok=0; break; fi
    sleep 5
  done
  if [ $ok = 1 ]; then
    curl -sf -m 300 http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Say hi."}],"max_tokens":32}' | head -c 160; echo
    echo "$(date -u +%T) healthy; client for ${SLICE_S}s"
    MONO=1 OUT="$out" AIPERF_EXPERIMENTAL_FAST=1 "$HERE/bench.sh" > "$out/bench.out" 2>&1 &
    sleep "$SLICE_S"
    pkill -TERM -f "infx.bench agentic"; sleep 3; pkill -TERM -f aiperf; sleep 3; pkill -KILL -f aiperf
    grep -E "done=|intvty" "$out/bench.out" | tail -2 | cut -c1-150
  else
    echo "slice $arm: the server did not come up"; grep -nE "Traceback|Error|gfx1250 step: off" "$out/server.log" | head -8; tail -12 "$out/server.log"
  fi
  grep -E "gfx1250 step: (off|the state preparation|the output slot|no state|the block tables|the preparation launch fills)|regular path serves|StepTimeout|Traceback" "$out/server.log" \
    | sed 's/^.*gfx1250 step/gfx1250 step/' | cut -c1-200 | sort | uniq -c | head -12
  docker rm -f "$NAME" >/dev/null 2>&1
  sleep 20
done
echo "=== $(date -u +%T) done"
python3 - "$AB" $ARMS <<'EOF'
import re, statistics, sys
ab, arms = sys.argv[1], sys.argv[2:]
pat = re.compile(r"period ([0-9.]+) ms, target launch ([0-9.]+) ms.*?between targets: ([0-9.]+) ms before the draft launch, draft launch ([0-9.]+) ms, ([0-9.]+) ms after it.*?\(rank 0\)")
print(f"{'arm':6} {'lines':>5} {'period':>7} {'target':>7} {'before':>7} {'draft':>7} {'after':>7}   errors")
for a in arms:
    try:
        s = open(f"{ab}/{a}/server.log", errors="replace").read()
    except OSError:
        print(f"{a:6} no log"); continue
    r = [tuple(map(float, m)) for m in pat.findall(s)]
    bad = len(re.findall(r"Traceback|StepTimeout|gfx1250 step: off|differs from", s))
    if not r:
        print(f"{a:6} no step lines; errors {bad}"); continue
    m = lambda i: statistics.median(x[i] for x in r)
    print(f"{a:6} {len(r):5d} {m(0):7.3f} {m(1):7.3f} {m(2):7.3f} {m(3):7.3f} {m(4):7.3f}   {bad}")
EOF
