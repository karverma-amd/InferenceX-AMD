#!/bin/bash
# One host's container of the DeepSeek-V4.1-Flash DEP server on MI455X (gfx1250): TP1, data-parallel attention with
# expert-parallel MoE over MoRI, one DP rank a GPU. dep8.sh starts it on both hosts of a DEP8 (two 4-GPU hosts of one
# UALink pod); DP_SIZE=4 DP_LOCAL=4 alone is DEP4 on one host.
#
# The scheduler settings are the MI355X c256 point's (inferencex-e2e .../dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml,
# override_dep8_c256). What differs is what gfx1250 has: no aiter_mega_moe and no amd_kernels in vLLM (gfx950 only),
# dense MXFP4 index keys with 64-token blocks (patches_tp8_next 0022), no monokernel under data parallelism.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
MODEL=${MODEL:-/data/DeepSeek-V4.1-Flash}
MODEL_SRC=${MODEL_SRC:-}            # this host's copy of the model, when it is not at MODEL (mounted there)
NAME=${NAME:-mi455x_test}
PORT=${PORT:-8000}
GPUS=${GPUS:-0,1,2,3}
PATCHES_DIR=${PATCHES_DIR:?a folder with the patch files (dep8.sh makes one)}
OUT=${OUT:?the run folder}
DP_SIZE=${DP_SIZE:-8}
DP_LOCAL=${DP_LOCAL:-4}
DP_START=${DP_START:-0}             # this host's first DP rank; above 0 the host runs --headless
DP_ADDR=${DP_ADDR:-}                # the head host's address (DP_LOCAL < DP_SIZE)
DP_RPC_PORT=${DP_RPC_PORT:-13345}
MOE_BACKEND=${MOE_BACKEND:-aiter_flydsl_mxfp4_bf16}
ALL2ALL=${ALL2ALL:-mori}
KV_DTYPE=${KV_DTYPE:-fp8}
BLOCK_SIZE=${BLOCK_SIZE:-64}
ATTN_CONFIG=${ATTN_CONFIG-'{"indexer_kv_dtype":"mxfp4"}'}
# embedding_across_dp shares the tables through torch symmetric memory, which passes file descriptors: one host only
# ("Failed to send fd" over two). Off: each rank holds the tables (47 GiB of 432 a GPU).
ENGRAM=${ENGRAM-'{"cpu_offload":false,"embedding_across_dp":false}'}
MAX_SEQS=${MAX_SEQS:-128}           # per DP rank
MAX_BATCHED=${MAX_BATCHED:-32768}
CAPTURE=${CAPTURE:-1024}
LONG_PREFILL=${LONG_PREFILL:-8192}
HOLD=${HOLD:-1}                     # the cross-DP prefill hold
HOLD_WEIGHT=${HOLD_WEIGHT:-0.15}
HOLD_WAIT=${HOLD_WAIT:-1.5}
SYNTHETIC=${SYNTHETIC:-1}
SYNTH_AL=${SYNTH_AL:-3.51}
MORI_HEAP=${MORI_HEAP:-64G}
# 1: EPv2 forced. The image's amd_mori reports no version, which vLLM reads as older than 1.2.4 and answers with
# EPv1, whose dispatch and combine kernels are gfx942 / gfx950 ones.
MORI_EP_V2=${MORI_EP_V2:-1}
EXTRA_ENV=${EXTRA_ENV:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
# 1: vllm-router in the head's container on ROUTER_PORT, each conversation (the client's x-correlation-id) on one DP
# rank, as the MI355X point runs. Without it the ranks' prefix caches hit about 30% of the tokens instead of 95%.
ROUTER=${ROUTER:-1}
ROUTER_PORT=${ROUTER_PORT:-8001}
ROUTER_VERSION=${ROUTER_VERSION:-0.1.18.1}

if [ "$SYNTHETIC" = 1 ]; then
  SPEC="{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SYNTH_AL,\"enable_adaptive_verification\":false}"
else
  SPEC="{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false}"
fi
ENVS=""
for kv in $EXTRA_ENV; do ENVS+=" -e $kv"; done
EXTRA="$EXTRA_ARGS"
if [ "$DP_LOCAL" -lt "$DP_SIZE" ]; then
  [ -n "$DP_ADDR" ] || { echo "DP_LOCAL=$DP_LOCAL of DP_SIZE=$DP_SIZE needs DP_ADDR (the head host's address)" >&2; exit 2; }
  EXTRA+=" --data-parallel-size-local $DP_LOCAL --data-parallel-address $DP_ADDR --data-parallel-rpc-port $DP_RPC_PORT"
  [ "$DP_START" -gt 0 ] && EXTRA+=" --headless --data-parallel-start-rank $DP_START"
  # Gloo and RCCL otherwise advertise the address the host name resolves to (127.0.1.1 on these hosts).
  NET_IF=${NET_IF:-$(ip -o route get "$DP_ADDR" | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
  [ "$NET_IF" = lo ] && NET_IF=$(ip -o -4 addr show | awk -v a="$DP_ADDR" '{split($4, x, "/"); if (x[1] == a) print $2}')
  ENVS+=" -e GLOO_SOCKET_IFNAME=$NET_IF -e NCCL_SOCKET_IFNAME=$NET_IF"
  # MoRI's dispatch slot word outside the cco window is opened on the peers by HIP IPC handle, which does not cross
  # hosts (hipIpcOpenMemHandle: hipError 17); 0 keeps the word in the cco window.
  ENVS+=" -e MORI_EP_TOKOFF_EXT=${MORI_EP_TOKOFF_EXT:-0}"
fi
[ -n "$ATTN_CONFIG" ] && EXTRA+=" --attention-config '$ATTN_CONFIG'"
[ -n "$ENGRAM" ] && EXTRA+=" --engram-config '$ENGRAM'"
[ -n "$KV_DTYPE" ] && EXTRA+=" --kv-cache-dtype $KV_DTYPE"
MOUNTS=""
[ -n "$MODEL_SRC" ] && MOUNTS="-v $MODEL_SRC:$MODEL:ro"
[ "$HOLD" = 1 ] && EXTRA+=" --enable-prefill-hold --prefill-hold-ttft-weight $HOLD_WEIGHT --prefill-hold-max-wait $HOLD_WAIT"

mkdir -p "$OUT"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --network=host --security-opt seccomp=unconfined --cap-add SYS_PTRACE --cap-add SYS_NICE \
  --ulimit memlock=-1:-1 --shm-size 64g -v /data:/data -v "$OUT":/out -v "$PATCHES_DIR":/patches:ro $MOUNTS \
  -e HIP_VISIBLE_DEVICES="$GPUS" -e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_USE_AITER_LINEAR=0 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE -e AITER_TRITON_LOG_LEVEL=ERROR \
  -e VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  -e MORI_GPU_ARCHS=gfx1250 -e FLYDSL_GPU_ARCH=gfx1250 -e VLLM_MORI_EP_V2="$MORI_EP_V2" -e MORI_SHMEM_HEAP_SIZE="$MORI_HEAP" -e VLLM_RPC_TIMEOUT=600000 -e VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 \
  $ENVS --entrypoint bash "$IMAGE" -lc "
    set -eo pipefail
    SITE=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
    for p in \$(ls /patches/*.patch 2>/dev/null | sort); do
      echo \"applying \$p\"; (cd \"\$SITE\" && git apply --include='vllm/*' -p1 \"\$p\")
    done 2>&1 | tee /out/patches.log
    vllm serve $MODEL --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
      --host 0.0.0.0 --port $PORT --tensor-parallel-size 1 --data-parallel-size $DP_SIZE \
      --enable-expert-parallel --all2all-backend $ALL2ALL \
      --language-model-only --tokenizer-mode deepseek_v41 \
      --tool-call-parser deepseek_v41 --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
      --moe-backend $MOE_BACKEND --gpu-memory-utilization 0.9 --block-size $BLOCK_SIZE \
      --speculative-config '$SPEC' --max-model-len 1048576 \
      --kernel-config '{\"amd_kernels\":{\"enabled\":false}}' \
      --max-cudagraph-capture-size $CAPTURE --max-num-batched-tokens $MAX_BATCHED --max-num-seqs $MAX_SEQS \
      --long-prefill-token-threshold $LONG_PREFILL \
      --disable-uvicorn-access-log $EXTRA \
      2>&1 | tee /out/server.log
  "
if [ "$ROUTER" = 1 ] && [ "$DP_START" = 0 ]; then
  docker exec -d "$NAME" bash -lc "pip install -q vllm-router==$ROUTER_VERSION > /out/router.log 2>&1 && \
    exec vllm-router --worker-urls http://127.0.0.1:$PORT --host 0.0.0.0 --port $ROUTER_PORT \
      --intra-node-data-parallel-size $DP_SIZE --worker-startup-timeout-secs 3600 --policy consistent_hash \
      --prometheus-host 127.0.0.1 --prometheus-port 18000 --request-timeout-secs 14400 --disable-retries \
      >> /out/router.log 2>&1"
  echo "router: port $ROUTER_PORT -> $PORT, consistent_hash over $DP_SIZE DP ranks; log: $OUT/router.log"
fi
echo "started $NAME on $(hostname) (DP ranks $DP_START..$((DP_START + DP_LOCAL - 1)) of $DP_SIZE); log: $OUT/server.log"
