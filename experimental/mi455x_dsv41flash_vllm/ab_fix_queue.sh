#!/bin/bash
# A/B of the host-round patches (0008-0014) against patch 0007: 20-minute AgentX C1 runs back to back, mono decode,
# forced acceptance 3.51, rotation vote.
#   p7     patches 0001-0007
#   fix    patches/ as they are (0001-0014; the switches of 0012 off)
#   both   fix + VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1
#   trims  patches/ + patches_untested/ (0015: not yet run on a GPU), the switches off
#   next   both + patches_untested/
# Before each arm: waits for GPUs 0-3 at 0% use / 0% VRAM and sets the host settings (amdgpu no_system_mem_limit=Y,
# numa_balancing=0, performance governor). Ends with a table of the arms.
#
#   tmux new -d -s mi455x_test ./ab_fix_queue.sh                       # p7, then fix (~55 minutes)
#   ARMS="p7 fix fix p7" ./ab_fix_queue.sh                       # both twice: the target launch varies ~0.03 ms a server start
#   ARMS="fix both" ./ab_fix_queue.sh
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARMS=${ARMS:-p7 fix}
AB=${AB:-$HERE/runs/ab_fix_$(date +%m%d_%H%M)}
NAME=${NAME:-mi455x_test}   # the container's name
mkdir -p "$AB"
exec > >(tee -a "$AB/queue.log") 2>&1

P7="$AB/patches_0007"
mkdir -p "$P7" && cp "$HERE"/patches/000[1-7]-*.patch "$P7"/
NEXT="$AB/patches_next"
mkdir -p "$NEXT" && cp "$HERE"/patches/*.patch "$HERE"/patches_untested/*.patch "$NEXT"/ 2>/dev/null

gpus_idle() {
  rocm-smi --showuse --showmemuse --json 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
busy = [k for k in ("card0", "card1", "card2", "card3")
        if d[k]["GPU use (%)"] != "0" or d[k]["GPU Memory Allocated (VRAM%)"] != "0"]
print(" ".join(busy)); sys.exit(1 if busy else 0)'
}

n=0
for arm in $ARMS; do
  n=$((n + 1))
  sw=""
  case $arm in
    p7)   patches=$P7 ;;
    fix)  patches=$HERE/patches ;;
    both) patches=$HERE/patches; sw="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1" ;;
    trims) patches=$NEXT ;;
    next) patches=$NEXT; sw="VLLM_DSV41_MONO_TABLE_REUSE=1 VLLM_DSV41_MONO_ROUND=1" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  out="$AB/${n}_$arm"
  echo "=== $(date -u '+%F %T') arm $n $arm ($(ls "$patches"/*.patch | wc -l) patches${sw:+, $sw})"
  until busy=$(gpus_idle); do echo "$(date -u +%T) waiting for idle GPUs: $busy"; sleep 60; done
  echo Y | sudo tee /sys/module/amdgpu/parameters/no_system_mem_limit >/dev/null
  sudo sysctl -qw kernel.numa_balancing=0
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g" >/dev/null; done
  echo "host: no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit)" \
       "numa_balancing=$(cat /proc/sys/kernel/numa_balancing) governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
  NAME="$NAME" PATCHES_DIR="$patches" EXTRA_ENV="$sw" ROTATION=vote MONO=1 OUT="$out" "$HERE/serve.sh"
  SERVER_LOG="$out/server.log" MONO=1 OUT="$out" AIPERF_EXPERIMENTAL_FAST=1 "$HERE/wait_and_bench.sh" > "$out/bench.out" 2>&1 \
    || echo "arm $arm: benchmark failed"
  grep -E "gfx1250 step: (off|built|the |no state)|StepTimeout" "$out/server.log" | sed 's/^.*gfx1250 step/gfx1250 step/' | sort | uniq -c | head -10 | cut -c1-200
  docker rm -f "$NAME" >/dev/null 2>&1
  sleep 30
done

echo "=== $(date -u '+%F %T') done"
python3 - "$AB" <<'EOF'
import glob, json, os, re, statistics, sys
ab = sys.argv[1]
print(f"{'arm':10} {'reqs':>5} {'ITL p50':>8} {'ITL p90':>8} {'ITL mean':>8} {'tok/s p50':>10} {'TTFT p50':>9} {'period':>7} {'target':>7}")
for d in sorted(glob.glob(f"{ab}/[0-9]*_*")):
    a = os.path.basename(d)
    s = open(f"{d}/server.log", errors="replace").read() if os.path.exists(f"{d}/server.log") else ""
    st = [(float(x), float(y)) for x, y in re.findall(r"Worker_TP0.*steps: period ([0-9.]+) ms, target launch ([0-9.]+) ms", s)]
    k = (statistics.median(x for x, _ in st), statistics.median(y for _, y in st)) if st else (float("nan"),) * 2
    f = glob.glob(f"{d}/results_*/aiperf_artifacts/profile_export_aiperf.json")
    if not f:
        print(f"{a:10} no result {'':45} {k[0]:7.3f} {k[1]:7.3f}"); continue
    j = json.load(open(f[0]))
    itl, t, u = j["inter_token_latency"], j["time_to_first_token"], j["output_token_throughput_per_user"]
    print(f"{a:10} {j['request_count']['avg']:5.0f} {itl['p50']:8.3f} {itl['p90']:8.3f} {itl['avg']:8.3f} {u['p50']:10.0f} {t['p50']:9.0f} {k[0]:7.3f} {k[1]:7.3f}")
EOF
