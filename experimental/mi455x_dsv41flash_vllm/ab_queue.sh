#!/bin/bash
# The ATOM #4542 A/B arms (patch 0007), one after another, each an AgentX C1 run with mono decode:
#   control   patches 0001-0006 (the measured build)
#   p7        + 0007 with ROTATION=off: the held draft launch and the STOP check after the host preparation
#   p7_rot    + ROTATION=vote
#   p7_env    + ATOM_ENV=1
#   p7_both   + ROTATION=vote ATOM_ENV=1
# Before each arm: waits until GPUs 0-3 show 0% use and 0% VRAM, then sets the host settings (amdgpu
# no_system_mem_limit=Y, numa_balancing=0, performance governor). Ends with a table of the arms.
#
#   tmux new -s ab './ab_queue.sh'                 # 20-minute runs (AIPERF_EXPERIMENTAL_FAST)
#   FULL=1 ARMS="control p7_both" ./ab_queue.sh    # one-hour runs of chosen arms
#   NOT_BEFORE=13:45 ./ab_queue.sh                 # queued: starts at that time or later
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARMS=${ARMS:-control p7 p7_rot p7_env p7_both}
FULL=${FULL:-0}
AB=${AB:-$HERE/runs/ab_$(date +%m%d_%H%M)}
mkdir -p "$AB"
exec > >(tee -a "$AB/queue.log") 2>&1

NOT_BEFORE=${NOT_BEFORE:-}   # a `date -d` time: the first arm starts no earlier
if [ -n "$NOT_BEFORE" ]; then
  t=$(date -d "$NOT_BEFORE" +%s)
  echo "$(date '+%F %T') queued: arms '$ARMS' start at $(date -d "@$t" '+%F %T') or later, on idle GPUs"
  while [ "$(date +%s)" -lt "$t" ]; do sleep 30; done
fi

# (patches/ holds later patches too: this A/B is of 0007 alone)
NOP7="$AB/patches_no0007"
mkdir -p "$NOP7" && cp "$HERE"/patches/000[1-6]-*.patch "$NOP7"/
P7="$AB/patches_0007"
mkdir -p "$P7" && cp "$HERE"/patches/000[1-7]-*.patch "$P7"/

gpus_idle() {
  rocm-smi --showuse --showmemuse --json 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
busy = [k for k in ("card0", "card1", "card2", "card3")
        if d[k]["GPU use (%)"] != "0" or d[k]["GPU Memory Allocated (VRAM%)"] != "0"]
print(" ".join(busy)); sys.exit(1 if busy else 0)'
}

host_settings() {
  echo Y | sudo tee /sys/module/amdgpu/parameters/no_system_mem_limit >/dev/null
  sudo sysctl -qw kernel.numa_balancing=0
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g" >/dev/null; done
  echo "host: no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit)" \
       "numa_balancing=$(cat /proc/sys/kernel/numa_balancing)" \
       "governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
}

for arm in $ARMS; do
  case $arm in
    control) env=(PATCHES_DIR="$NOP7") ;;
    p7)      env=(PATCHES_DIR="$P7" ROTATION=off) ;;
    p7_rot)  env=(PATCHES_DIR="$P7" ROTATION=vote) ;;
    p7_env)  env=(PATCHES_DIR="$P7" ROTATION=off ATOM_ENV=1) ;;
    p7_both) env=(PATCHES_DIR="$P7" ROTATION=vote ATOM_ENV=1) ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  out="$AB/$arm"
  echo "=== $(date '+%F %T') arm $arm (${env[*]:-default}), FULL=$FULL"
  until busy=$(gpus_idle); do echo "$(date '+%T') waiting for idle GPUs: $busy"; sleep 60; done
  host_settings
  env "${env[@]}" MONO=1 OUT="$out" "$HERE/serve.sh"
  if [ "$FULL" = 1 ]; then fast=0; else fast=1; fi
  SERVER_LOG="$out/server.log" MONO=1 OUT="$out" AIPERF_EXPERIMENTAL_FAST=$fast "$HERE/wait_and_bench.sh" \
    || echo "arm $arm: benchmark failed"
  grep -E "gfx1250 step: (off|built|captured|cluster)|StepTimeout" "$out/server.log" | sort | uniq -c | head -20
  docker rm -f dsv41f_mi455x_vllm_agentx_tp4_c1 >/dev/null 2>&1
  sleep 30
done

echo "=== $(date '+%F %T') done"
python3 - "$AB" $ARMS <<'EOF'
import glob, json, sys
ab, arms = sys.argv[1], sys.argv[2:]
print(f"{'arm':10} {'reqs':>5} {'ITL p50':>8} {'ITL p90':>8} {'ITL min':>8} {'tok/s p50':>10} {'TTFT p50':>9}")
for a in arms:
    f = glob.glob(f"{ab}/{a}/results_*/aiperf_artifacts/profile_export_aiperf.json")
    if not f:
        print(f"{a:10} no result"); continue
    d = json.load(open(f[0]))
    itl, t, u = d["inter_token_latency"], d["time_to_first_token"], d["output_token_throughput_per_user"]
    print(f"{a:10} {d['request_count']['avg']:5.0f} {itl['p50']:8.3f} {itl['p90']:8.3f} {itl['min']:8.3f} "
          f"{u['p50']:10.0f} {t['p50']:9.0f}")
EOF
