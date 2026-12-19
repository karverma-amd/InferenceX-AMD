#!/bin/bash
# DeepSeek-V4.1-Flash TP8 over two 4-GPU MI455X hosts of one UALink pod (vLLM's multi-node mp executor): node rank 0
# here (it serves the API), node rank 1 on PEER over ssh. Both hosts need this folder at the same path, the image, and
# the model at the same path.
#
#   ./tp8_two_node.sh sync      # this folder's scripts and patch sets to PEER (not runs/, results/)
#   ./tp8_two_node.sh check     # both hosts: idle GPUs, host settings, the pod, the image, the mesh port
#   ./tp8_two_node.sh fabric    # ~20 s, one GPU a host: cross-host fabric peer memory (fabric_smoke.py)
#   ./tp8_two_node.sh start     # node 0 here, then node 1 on PEER; logs under OUT/node{0,1}
#   ./tp8_two_node.sh status    # containers, the last server log lines of both nodes
#   ./tp8_two_node.sh stop      # SIGTERM to both servers, the leader first; containers removed; VRAM and kernel log checked
#
# The serve.sh knobs pass through (MONO, EXTRA_ENV, ASYNC_DEPTH, KV_DTYPE, INDEX_DTYPE, SYNTHETIC, ...). PATCHES_DIR
# defaults to patches_tp8/ (the TP8 series: the only step kernels here that build at TP8); NEXT=1 adds
# patches_tp8_next/ (the MXFP4 indexer K cache, INDEX_DTYPE=mxfp4), or the folders NEXT_DIR names instead.
#
# stop is not `docker rm -f`: on 2026-12-18 that, during the leader's start-up with the follower already gone, left
# no-retry page faults in the kernel log and two dead workers holding ~100 GB of VRAM each on the leader.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PEER=${PEER:-ctheliosr-1b112-b09-1}
NAME=${NAME:-mi455x_test}
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
SSH="ssh -q -o BatchMode=yes -o ConnectTimeout=10 $PEER"
NET_IF=${NET_IF:-$(ip -o route get "$(getent hosts "$PEER" | awk '{print $1; exit}')" | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
MASTER_ADDR=${MASTER_ADDR:-$(ip -o -4 addr show dev "$NET_IF" | awk '{split($4, x, "/"); print x[1]; exit}')}
OUT=${OUT:-$HERE/runs/tp8/run_$(date -u +%m%d_%H%M)}

host_state() {  # one line a fact; runs on either host
  cat <<'EOF'
echo "$(hostname): VRAM% $(rocm-smi --showmemuse 2>/dev/null | grep 'VRAM%' | sed -E 's/.*: //' | tr '\n' ' ')| use% $(rocm-smi --showuse 2>/dev/null | grep 'GPU use' | sed -E 's/.*: //' | tr '\n' ' ')"
echo "  no_system_mem_limit=$(cat /sys/module/amdgpu/parameters/no_system_mem_limit) numa_balancing=$(cat /proc/sys/kernel/numa_balancing) governor=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | tr '\n' ' ')"
echo "  amdgpu gpu_recovery=$(cat /sys/module/amdgpu/parameters/gpu_recovery) halt_if_hws_hang=$(cat /sys/module/amdgpu/parameters/halt_if_hws_hang) mtype_local=$(cat /sys/module/amdgpu/parameters/mtype_local) noretry=$(cat /sys/module/amdgpu/parameters/noretry)"
u=/sys/class/drm/card1/device/ualink
echo "  ualink: $(cat $u/link_type) vpod_size=$(cat $u/vpod_size) local_accels=[$(cat $u/local_accels)] vpod_active_accels=[$(cat $u/vpod_active_accels)]"
echo "  KFD processes: $(rocm-smi --showpids 2>/dev/null | grep -c -E '^[0-9]') | containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
EOF
}

case ${1:-} in
  sync)
    rsync -a --delete --exclude 'runs/' --exclude 'results/' -e "ssh -q -o BatchMode=yes" "$HERE/" "$PEER:$HERE/"
    $SSH "ls $HERE/patches_tp8/*.patch | wc -l; cat $HERE/patches_tp8/*.patch | md5sum"
    ls "$HERE"/patches_tp8/*.patch | wc -l; cat "$HERE"/patches_tp8/*.patch | md5sum
    ;;
  check)
    host_state | bash
    echo "  image: $(docker images -q "$IMAGE")"
    host_state | $SSH bash
    echo "  image: $($SSH "docker images -q $IMAGE")"
    $SSH "timeout 6 nc -l -p 29501 >/dev/null 2>&1 &"; sleep 1
    peer_ip=$(getent hosts "$PEER" | awk '{print $1; exit}')
    timeout 4 bash -c "echo > /dev/tcp/$peer_ip/29501" && echo "mesh: $MASTER_ADDR ($NET_IF) -> $peer_ip:29501 open" || echo "mesh: $peer_ip:29501 NOT reachable"
    ;;
  fabric)
    S=/tmp/fabric_smoke
    run="docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --network=host --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 -v $S:/s --entrypoint bash $IMAGE -lc"
    for h in local peer; do
      # hip_fabric.py is the file the fabric patch adds: taken out of the patch, next to the script
      prep="rm -rf $S && mkdir -p $S/out $S/tree && cd $S/tree && git apply --include='*/common/hip_fabric.py' $HERE/patches_tp8/*fabric*.patch && cp \$(find . -name hip_fabric.py) $HERE/fabric_smoke.py $S/"
      if [ $h = local ]; then bash -c "$prep" >/dev/null; else $SSH "$prep" >/dev/null; fi
    done
    [ -f $S/hip_fabric.py ] || { echo "hip_fabric.py not found in patches_tp8 (the fabric patch)"; exit 1; }
    $SSH "nohup $run 'python3 /s/fabric_smoke.py export /s/out/handle.txt' > $S/out/export.log 2>&1 &"
    for _ in $(seq 60); do h=$($SSH "cat $S/out/handle.txt 2>/dev/null") && [ -n "$h" ] && break; sleep 0.5; done
    [ -n "${h:-}" ] || { echo "the exporter on $PEER published no handle:"; $SSH "tail -5 $S/out/export.log"; exit 1; }
    # shellcheck disable=SC2086
    $run "python3 /s/fabric_smoke.py import $h" 2>&1 | grep -E "IMPORT|mapped|Error|error"
    $SSH "touch $S/out/go; sleep 3; grep -E 'EXPORT|allocated|Error|error' $S/out/export.log"
    ;;
  start)
    P=${PATCHES_DIR:-$HERE/patches_tp8}
    if [ "${NEXT:-0}" = 1 ]; then   # patches_tp8/ plus patches_tp8_next/ (work past the TP8 runs: see README_TP8.md)
      P=$HERE/runs/tp8/patches_run
      N=${NEXT_DIR:-$HERE/patches_tp8_next}   # one folder, or several (applied in the patches' number order)
      for h in local peer; do
        mk="rm -rf $P && mkdir -p $P && cp $HERE/patches_tp8/*.patch $(printf '%s/*.patch ' $N) $P/"
        if [ $h = local ]; then bash -c "$mk"; else $SSH "$mk"; fi
      done
    fi
    common="NAME=$NAME TP=8 NNODES=2 MASTER_ADDR=$MASTER_ADDR PATCHES_DIR=$P MONO=${MONO:-1} SYNTHETIC=${SYNTHETIC:-1} ROTATION=${ROTATION:-vote} ASYNC_DEPTH=${ASYNC_DEPTH:-} KV_DTYPE=${KV_DTYPE:-fp8} INDEX_DTYPE=${INDEX_DTYPE:-fp8} IMAGE=$IMAGE"
    mkdir -p "$OUT/node0"
    env $common NODE_RANK=0 NET_IF="$NET_IF" EXTRA_ENV="${EXTRA_ENV:-}" OUT="$OUT/node0" "$HERE/serve.sh" || exit 1
    $SSH "mkdir -p $OUT/node1 && env $common NODE_RANK=1 EXTRA_ENV='${EXTRA_ENV:-}' OUT=$OUT/node1 $HERE/serve.sh" || exit 1
    echo "$OUT" > "$HERE/runs/tp8/last_run"
    ;;
  status)
    OUT=$(cat "$HERE/runs/tp8/last_run")
    echo "== node 0 ($(docker ps --format '{{.Names}} {{.Status}}' | grep "^$NAME " || echo "no container"))"
    grep -v -E "aiter\] |torchcodec|Loading safetensors" "$OUT/node0/server.log" | tail -"${LINES_SHOWN:-6}" | cut -c1-220
    echo "== node 1 ($($SSH "docker ps --format '{{.Names}} {{.Status}}' | grep '^$NAME ' || echo 'no container'"))"
    $SSH "grep -v -E 'aiter\] |torchcodec|Loading safetensors' $OUT/node1/server.log | tail -${LINES_SHOWN:-6} | cut -c1-220"
    ;;
  stop)
    since=$(date '+%F %T')
    date +%s > "$HERE/runs/tp8/last_stop_begin"   # (tp8_next_queue.sh: a docker kill of the container before this is not ours)
    stop_one='docker exec '"$NAME"' pkill -TERM -f "vllm serve" 2>/dev/null; for _ in $(seq 60); do [ -z "$(docker ps -q -f name=^'"$NAME"'$)" ] && break; sleep 1; done; docker rm -f '"$NAME"' >/dev/null 2>&1; true'
    bash -c "$stop_one"
    $SSH "$stop_one"
    sleep 5
    host_state | bash; host_state | $SSH bash
    echo "kernel log since the stop: $(sudo dmesg --since "$since" 2>/dev/null | grep -c -E 'page fault|Fence fallback') fault lines here," \
         "$($SSH "sudo dmesg --since '$since' 2>/dev/null | grep -c -E 'page fault|Fence fallback'") on $PEER"
    ;;
  *) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
