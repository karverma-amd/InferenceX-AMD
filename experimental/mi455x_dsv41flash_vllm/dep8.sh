#!/bin/bash
# DeepSeek-V4.1-Flash DEP8 over two 4-GPU MI455X hosts of one UALink pod: DP ranks 0-3 here (the API), 4-7 on PEER.
# Both hosts need this folder at the same path, the image, and the model at the same path.
#
#   ./dep8.sh sync      # this folder's scripts and patches to PEER (not runs/, results/)
#   ./dep8.sh check     # both hosts: idle GPUs, host settings, the pod, the image
#   ./dep8.sh start     # the head here, then PEER; logs under OUT/node{0,1}
#   ./dep8.sh status    # containers and the last server log lines of both hosts
#   ./dep8.sh stop      # SIGTERM to both servers (never docker rm -f on a live engine), then VRAM and the kernel log
#
# HEAD_MODEL_SRC: this host's copy of the model when it is not at /data/DeepSeek-V4.1-Flash.
# The dep8_serve.sh knobs pass through (MOE_BACKEND, MAX_SEQS, HOLD_*, KV_DTYPE, SYNTHETIC, EXTRA_ENV, EXTRA_ARGS, ...).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PEER=${PEER:-ctheliosr-rck-g02-g13-08}
NAME=${NAME:-mi455x_test}
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
SSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR $PEER"
PEER_IP=$(getent hosts "$PEER" | awk '{print $1; exit}')
NET_IF=${NET_IF:-$(ip -o route get "$PEER_IP" | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
HEAD_ADDR=${HEAD_ADDR:-$(ip -o -4 addr show dev "$NET_IF" | awk '{split($4, x, "/"); print x[1]; exit}')}
OUT=${OUT:-$HERE/runs/dep8/run_$(date -u +%m%d_%H%M)}
PATCH_SETS=${PATCH_SETS:-"patches_tp8 patches_tp8_next patches_tp8_front patches_dep8"}
PASS="IMAGE MODEL PORT MOE_BACKEND ALL2ALL KV_DTYPE BLOCK_SIZE ATTN_CONFIG ENGRAM MAX_SEQS MAX_BATCHED CAPTURE LONG_PREFILL HOLD HOLD_WEIGHT HOLD_WAIT SYNTHETIC SYNTH_AL MORI_HEAP MORI_EP_V2 EXTRA_ENV EXTRA_ARGS DP_RPC_PORT ROUTER ROUTER_PORT ROUTER_VERSION"

host_state() {
  cat <<'EOF'
echo "$(hostname): VRAM% $(rocm-smi --showmemuse 2>/dev/null | grep 'VRAM%' | sed -E 's/.*: //' | tr '\n' ' ')| use% $(rocm-smi --showuse 2>/dev/null | grep 'GPU use' | sed -E 's/.*: //' | tr '\n' ' ')"
echo "  no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit) numa_balancing=$(cat /proc/sys/kernel/numa_balancing) governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
echo "  amdgpu gpu_recovery=$(cat /sys/module/amdgpu/parameters/gpu_recovery) halt_if_hws_hang=$(cat /sys/module/amdgpu/parameters/halt_if_hws_hang) mtype_local=$(cat /sys/module/amdgpu/parameters/mtype_local) noretry=$(cat /sys/module/amdgpu/parameters/noretry)"
u=$(ls -d /sys/class/drm/card*/device/ualink | head -1)
echo "  ualink: $(cat $u/link_type) vpod_id=$(cat $u/vpod_id) vpod_size=$(cat $u/vpod_size) local_accels=[$(cat $u/local_accels)] vpod_active_accels=[$(cat $u/vpod_active_accels)]"
echo "  KFD processes: $(rocm-smi --showpids 2>/dev/null | grep -c -E '^[0-9]') | containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
EOF
}

case ${1:-} in
  sync)
    $SSH "mkdir -p $HERE"
    rsync -a --delete --exclude 'runs/' --exclude 'results/' -e "ssh -q -o BatchMode=yes -o LogLevel=ERROR" "$HERE/" "$PEER:$HERE/"
    echo "here: $(cat "$HERE"/patches_tp8*/*.patch | md5sum)"; echo "peer: $($SSH "cat $HERE/patches_tp8*/*.patch | md5sum")"
    ;;
  check)
    host_state | bash; echo "  image: $(docker images -q "$IMAGE")"
    host_state | $SSH bash; echo "  image: $($SSH "docker images -q $IMAGE")"
    echo "head address $HEAD_ADDR ($NET_IF), peer $PEER_IP"
    ;;
  start)
    P=$HERE/runs/dep8/patches_run
    mk="rm -rf $P && mkdir -p $P && cd $HERE && cp $(for s in $PATCH_SETS; do printf '%s/*.patch ' "$s"; done) $P/"
    bash -c "$mk" && $SSH "$mk" || exit 1
    common=()
    for v in $PASS; do [ -n "${!v+x}" ] && common+=("$v=${!v}"); done
    common+=("NAME=$NAME" "PATCHES_DIR=$P" "DP_SIZE=8" "DP_LOCAL=4" "DP_ADDR=$HEAD_ADDR")
    mkdir -p "$OUT/node0"
    env "${common[@]}" DP_START=0 NET_IF="$NET_IF" MODEL_SRC="${HEAD_MODEL_SRC:-}" OUT="$OUT/node0" "$HERE/dep8_serve.sh" || exit 1
    $SSH "mkdir -p $OUT/node1 && env $(printf '%q ' "${common[@]}") DP_START=4 OUT=$OUT/node1 $HERE/dep8_serve.sh" || exit 1
    echo "$OUT" > "$HERE/runs/dep8/last_run"
    ;;
  status)
    OUT=$(cat "$HERE/runs/dep8/last_run")
    echo "== node 0 ($(docker ps --format '{{.Names}} {{.Status}}' | grep "^$NAME " || echo "no container"))"
    grep -v -E "aiter\] |torchcodec|Loading safetensors" "$OUT/node0/server.log" | tail -"${LINES_SHOWN:-8}" | cut -c1-240
    echo "== node 1 ($($SSH "docker ps --format '{{.Names}} {{.Status}}' | grep '^$NAME ' || echo 'no container'"))"
    $SSH "grep -v -E 'aiter\] |torchcodec|Loading safetensors' $OUT/node1/server.log | tail -${LINES_SHOWN:-8} | cut -c1-240"
    ;;
  stop)
    since=$(date '+%F %T')
    stop_one='docker exec '"$NAME"' pkill -TERM -f "vllm serve" 2>/dev/null; for _ in $(seq 90); do [ -z "$(docker ps -q -f name=^'"$NAME"'$)" ] && break; sleep 1; done; docker rm -f '"$NAME"' >/dev/null 2>&1; true'
    bash -c "$stop_one"
    $SSH "$stop_one"
    sleep 5
    host_state | bash; host_state | $SSH bash
    echo "kernel log since the stop: $(sudo -n dmesg --since "$since" 2>/dev/null | grep -c -E 'page fault|Fence fallback') fault lines here," \
         "$($SSH "sudo -n dmesg --since '$since' 2>/dev/null | grep -c -E 'page fault|Fence fallback'") on $PEER"
    ;;
  *) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
