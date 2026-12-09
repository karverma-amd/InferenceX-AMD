#!/usr/bin/env bash
set -uo pipefail

MC=/app/release_1116/mooncake
RDMA_LIB=/opt/rdma/libibverbs.so.1
STORE_CAP=137438953472
SDK_SHA=b1bf6c913a5640bee11f9313afd744315056608fd09591382050a4f880fc0b17
HP_NEED=65552
HP_SYS=/sys/kernel/mm/hugepages/hugepages-2048kB
log() { echo "$(date -u '+%F %T UTC') [mooncake-prestart] $*" >&2; }
fail() { log "FAILED: $*"; exit 4; }

[ -n "${MC_LOCAL_IP:-}" ] || fail "MC_LOCAL_IP not set"
[ -n "${MC_RDMA_DEVICE:-}" ] || fail "MC_RDMA_DEVICE not set"
[ -x "$MC/bin/mooncake_master" ] || fail "$MC/bin/mooncake_master missing (image has no mooncake kit)"
v=$(cat "$HP_SYS/free_hugepages" 2>/dev/null || echo 0)
[ "$v" -ge "$HP_NEED" ] || fail "free 2 MiB HugeTLB pages = $v < $HP_NEED (reserve on host)"

if [ -z "${MC_RAM_NODES:-}" ]; then
  MC_RAM_NODES=$(for n in /sys/devices/system/node/node*; do
    [ "$(cat "$n/hugepages/hugepages-2048kB/nr_hugepages" 2>/dev/null || echo 0)" -gt 0 ] && echo "${n##*node}"; done | sort -n | paste -sd,)
fi
[ -n "${MC_RAM_NODES:-}" ] || fail "no NUMA node holds HugeTLB pages (set MC_RAM_NODES)"
log "RAM nodes=$MC_RAM_NODES device=$MC_RDMA_DEVICE ip=$MC_LOCAL_IP free_pages=$v"

LDP="/opt/rdma:$MC/runtime-libs:$MC/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
OFFLOAD_JSON=$(python3 -c 'import json,sys; ip,dev=sys.argv[1:3]; print(json.dumps({"mooncake_store.protocol":"rdma","mooncake_store.local_hostname":ip,"mooncake_store.rdma_devices":dev,"mooncake_store.owner_rdma_devices":dev,"mooncake_store.pools":{dev:{"master":"127.0.0.1:19861","metadata":"http://127.0.0.1:19862/metadata"}}},separators=(",",":")))' "$MC_LOCAL_IP" "$MC_RDMA_DEVICE")
SD=/tmp/mooncake_store; mkdir -p "$SD"

for c in 7e2f723ae a37eb3d4c; do
  git -C /app/ATOM merge-base --is-ancestor "$c" HEAD 2>/dev/null || fail "ATOM HEAD does not contain $c (ROCm/ATOM#3097 / #3324)"
done
log "ROCm/ATOM#3097 and #3324 are in the image ATOM tree"

( cd "$SD" && exec env -u MC_STORE_USE_HUGEPAGE -u MC_STORE_HUGEPAGE_SIZE LD_PRELOAD="$RDMA_LIB" LD_LIBRARY_PATH="$LDP" \
    "$MC/bin/mooncake_master" --port=19861 --rpc_address=127.0.0.1 --enable_http_metadata_server=true \
    --http_metadata_server_port=19862 --http_metadata_server_host=127.0.0.1 --metrics_port=19863 \
    --metrics_host=127.0.0.1 --client_ttl=600 --default_kv_lease_ttl=120000 --logtostderr=1 > "$SD/master.log" 2>&1 ) &
for i in $(seq 1 60); do (exec 3<>/dev/tcp/127.0.0.1/19862) 2>/dev/null && break; sleep 2; done
(exec 3<>/dev/tcp/127.0.0.1/19862) 2>/dev/null || fail "mooncake_master did not open 19862: $(tail -5 "$SD/master.log" | tr '\n' ' ')"
log "mooncake_master up"

( cd "$SD" && exec env LD_PRELOAD="$RDMA_LIB" LD_LIBRARY_PATH="$LDP" PYTHONPATH="$MC/python" TASK_CYCLE_DIR="$SD" \
    TASK_LOCAL_HOSTNAME="$MC_LOCAL_IP" RDMA_DEVICE="$MC_RDMA_DEVICE" TASK_STORE_CAPACITY_BYTES=$STORE_CAP \
    TASK_EXPECTED_SDK_SHA=$SDK_SHA \
    MC_STORE_USE_HUGEPAGE=1 MC_STORE_HUGEPAGE_SIZE=2MB MC_STORE_SEGMENT_THP=0 MC_DISABLE_MMAP_ARENA=1 \
    MC_MAX_MR_SIZE=1073741824 MC_NUM_QP_PER_EP=1 \
    numactl --interleave="$MC_RAM_NODES" python3 -u "$MC/scripts/hugetlb_owner.py" > "$SD/owner.log" 2>&1 ) &
for i in $(seq 1 120); do grep -q OWNER_READY "$SD/owner.log" 2>/dev/null && break; sleep 2; done
grep -q OWNER_READY "$SD/owner.log" || fail "HugeTLB owner not ready in 240 s: $(tail -5 "$SD/owner.log" | tr '\n' ' ')"
log "HugeTLB owner ready, free_pages=$(cat "$HP_SYS/free_hugepages")"

OP=$(awk '/^OWNER_READY/{print $2; exit}' "$SD/owner.log")
gate_ok=0
for i in 1 2 3; do
  cat "/proc/$OP/smaps" > "$SD/owner_smaps_host.txt" 2>/dev/null \
    && LD_LIBRARY_PATH="$MC/tools" "$MC/tools/rdma" -j res show mr > "$SD/mr_all.json" 2>"$SD/mr_err.txt" \
    && curl -s -m 10 127.0.0.1:19863/metrics > "$SD/master_ready.metrics" \
    && python3 "$MC/scripts/store_gate.py" "$OP" "$SD" "$STORE_CAP" >> "$SD/gate.log" 2>&1 && { gate_ok=1; break; }
  log "store gate attempt $i not passed: $(python3 "$MC/scripts/store_gate.py" --brief "$SD" 2>&1 | tail -1)"; sleep 20
done
[ $gate_ok = 1 ] || fail "store gate failed (see $SD/gate.json)"
log "store gate passed: $(python3 "$MC/scripts/store_gate.py" --brief "$SD" 2>&1)"

export ATOM_KV_OFFLOAD=mooncake_store
export ATOM_KV_OFFLOAD_EXTRA_CONFIG="$OFFLOAD_JSON"
export MC_MAX_MR_SIZE=1073741824 MC_NUM_QP_PER_EP=1 MC_STORE_SEGMENT_THP=0
export LD_PRELOAD="$RDMA_LIB"
export LD_LIBRARY_PATH="$LDP"
export PYTHONPATH="$MC/python${PYTHONPATH:+:$PYTHONPATH}"
log "Store ready; exec server with ATOM_KV_OFFLOAD=mooncake_store"
exec "$@"
