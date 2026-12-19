#!/bin/bash
# DeepSeek-V4.1-Flash AgentX concurrency-1 server on MI455X (gfx1250), vLLM, in Docker.
#
# Serves inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi455x-fp4-mtp/agentic.yaml
# (point override_tp4_c1) with the golden synthetic acceptance InferenceX substitutes for
# throughput runs (infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml,
# thinking_on, 5 drafts: 3.51). Set SYNTHETIC=0 for real block rejection (accuracy runs).
#
# Every patches/*.patch (paths relative to the vLLM repo root, as `git format-patch` writes them)
# is applied in name order to the image's installed vLLM before serving (its vllm/ files only;
# the tests in a patch stay out of site-packages). MONO=1 adds --monokernel,
# which needs the gfx1250 mono decode patches.
#
#   ./serve.sh                        # TP4 C1 stock-path baseline
#   MONO=1 ./serve.sh                 # TP4 C1 with mono decode (FP8 KV cache, fp8_ds_mla)
#   MONO=1 CHECK=1 SYNTHETIC=0 ./serve.sh   # regular forward before each served step, distance logged
#   MONO=1 TIMELINE=/out/step ./serve.sh    # each served step's target-launch GPU time, a file a rank
#   MONO=1 ROTATION=off ATOM_ENV=1 ./serve.sh    # no cluster rotation; ATOM's runtime environment (A/B)
#   MONO=1 INDEX_DTYPE=mxfp4 ./serve.sh          # the indexer K cache in MXFP4 (needs the patches_tp8_next set)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
MODEL=${MODEL:-/data/DeepSeek-V4.1-Flash}
TP=${TP:-4}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8000}
MONO=${MONO:-0}
SYNTHETIC=${SYNTHETIC:-1}
NAME=${NAME:-mi455x_test}
OUT=${OUT:-$HERE/runs/tp${TP}_c1_mono${MONO}}
# The step kernel reads the FlyDSL MXFP4 experts in place; the stock path keeps the image's backend.
if [ "$MONO" = 1 ]; then
  MOE_BACKEND=${MOE_BACKEND:-aiter_flydsl_mxfp4_bf16}
  KV_DTYPE=${KV_DTYPE:-fp8}
else
  MOE_BACKEND=${MOE_BACKEND:-aiter_triton_mxfp4_mxfp4}
  KV_DTYPE=${KV_DTYPE:-}
fi
CHECK=${CHECK:-0}
TIMELINE=${TIMELINE:-}
PATCHES_DIR=${PATCHES_DIR:-$HERE/patches}   # the patch set applied (A/B: a copy without one patch)
EXTRA_ENV=${EXTRA_ENV:-}         # more container environment, "K=V K2=V2" (experiments)
# ROTATION: the step kernel's cluster rotation (ROCm/ATOM #4542): vote (default: ~1% ITL in the 12-17 A/B), off, or a
# fixed 0..3 (A/B arms)
ROTATION=${ROTATION:-vote}
# ATOM_ENV=1: the runtime environment of ATOM's MI455X C1 job on top of this one (A/B experiments): SDMA copies (not
# blit kernels queued behind the step), async scratch reclaim, SVM / XNACK, 4 OpenMP threads, Python GC threshold
ATOM_ENV=${ATOM_ENV:-0}
GC_THRESHOLD=${GC_THRESHOLD:-}   # "gen0,gen1,gen2" for every Python process in the container (a .pth: the image's
                                 # /usr/lib/python3.14/sitecustomize.py shadows one in site-packages)
if [ "$ATOM_ENV" = 1 ]; then
  EXTRA_ENV="HSA_ENABLE_SDMA=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=1 HSA_USE_SVM=1 HSA_XNACK=1 OMP_NUM_THREADS=4 $EXTRA_ENV"
  GC_THRESHOLD=${GC_THRESHOLD:-20000,50,50}
fi
ENVS=""
for kv in $EXTRA_ENV; do ENVS+=" -e $kv"; done
# The MI355X lane's '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' with block size 128 is
# refused on gfx1250; the fp8 indexer needs 64-token blocks.
BLOCK_SIZE=${BLOCK_SIZE:-64}
ATTN_CONFIG=${ATTN_CONFIG:-}
# INDEX_DTYPE: the indexer K cache's keys. fp8 (default): vLLM's FP8 tiles. mxfp4: MXFP4 keys in aiter's natural
# order, which the step kernel scores natively (its index scorer is compute-bound: half the key bytes) and vLLM's
# regular path reads through a conversion; needs the MXFP4 indexer patches (patches_tp8_next), dense logits only.
INDEX_DTYPE=${INDEX_DTYPE:-fp8}
case "$INDEX_DTYPE" in
  fp8) ;;
  mxfp4) ATTN_CONFIG=${ATTN_CONFIG:-'{"indexer_kv_dtype":"mxfp4"}'} ;;
  *) echo "INDEX_DTYPE=$INDEX_DTYPE: fp8 or mxfp4" >&2; exit 2 ;;
esac

# DRAFT_TSCALE: vLLM's draft_temperature_scale (the drafts' temperature over the request's). ATOM's MI455X recipe
# sets 0.85 at concurrency 1 for real verification of sampled requests; the verify keeps the output distribution.
SYNTH_AL=${SYNTH_AL:-3.51}   # the forced acceptance length of SYNTHETIC=1 (InferenceX's golden value)
TSCALE=${DRAFT_TSCALE:+,\"draft_temperature_scale\":$DRAFT_TSCALE}
if [ "$SYNTHETIC" = 1 ]; then
  SPEC="{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$SYNTH_AL,\"enable_adaptive_verification\":false$TSCALE}"
else
  SPEC="{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false$TSCALE}"
fi
EXTRA=""
# ASYNC_DEPTH: vLLM's --async-scheduling-depth (steps in flight; default 2). vLLM #64145 measured TP8 at one request
# going from 885 to 1,359 tok/s between depth 2 and 6 on its own specialized decode; untested here.
ASYNC_DEPTH=${ASYNC_DEPTH:-}
[ -n "$ASYNC_DEPTH" ] && EXTRA+=" --async-scheduling-depth $ASYNC_DEPTH"
# NNODES / NODE_RANK / MASTER_ADDR: vLLM's TP over several hosts (--distributed-executor-backend mp --nnodes ...), one
# serve.sh a host with the same TP and its own NODE_RANK; rank 0 serves the API, the others run --headless (without it
# a follower starts an engine of its own and fails in its first collective_rpc). The step kernel then needs the hosts
# in one UALink pod (fabric peer memory: patches_tp8). tp8_two_node.sh starts and stops both hosts.
# NET_IF: the interface the ranks reach each other on. Gloo and RCCL otherwise advertise the address the host name
# resolves to, 127.0.1.1 on these hosts, and the group's full mesh fails with "connection refused".
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-}
if [ "$NNODES" -gt 1 ]; then
  [ -n "$MASTER_ADDR" ] || { echo "NNODES=$NNODES needs MASTER_ADDR (node rank 0's address)" >&2; exit 2; }
  EXTRA+=" --distributed-executor-backend mp --nnodes $NNODES --node-rank $NODE_RANK --master-addr $MASTER_ADDR"
  [ "$NODE_RANK" -gt 0 ] && EXTRA+=" --headless"
  NET_IF=${NET_IF:-$(ip -o -4 addr show | awk -v a="$MASTER_ADDR" '{split($4, x, "/"); if (x[1] == a) print $2}')}
  NET_IF=${NET_IF:-$(ip -o route get "$MASTER_ADDR" | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
  [ -n "$NET_IF" ] || { echo "no interface reaches MASTER_ADDR $MASTER_ADDR (set NET_IF)" >&2; exit 2; }
  ENVS+=" -e GLOO_SOCKET_IFNAME=$NET_IF -e NCCL_SOCKET_IFNAME=$NET_IF"
  # (The regular path's collectives are RCCL's on gfx1250, on one host too: vLLM enables its custom all-reduce
  # backends for gfx94x / gfx95x only, so AITER's cross-host transport has nothing to switch here.)
fi
[ -n "$ATTN_CONFIG" ] && EXTRA+=" --attention-config '$ATTN_CONFIG'"
[ -n "$KV_DTYPE" ] && EXTRA+=" --kv-cache-dtype $KV_DTYPE"
[ "$MONO" = 1 ] && EXTRA+=" --monokernel"

mkdir -p "$OUT"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --network=host --security-opt seccomp=unconfined --cap-add SYS_PTRACE --cap-add SYS_NICE \
  --shm-size 64g -v /data:/data -v "$OUT":/out -v "$PATCHES_DIR":/patches:ro \
  -e HIP_VISIBLE_DEVICES="$GPUS" -e HF_HUB_OFFLINE=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_USE_AITER_LINEAR=0 \
  -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE -e AITER_TRITON_LOG_LEVEL=ERROR \
  -e VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e VLLM_PORT=20000 \
  -e VLLM_DSV41_MONO_CHECK="$CHECK" -e VLLM_DSV41_MONO_CHECK_MAP=/out/step -e VLLM_DSV41_MONO_TIMELINE="$TIMELINE" \
  -e VLLM_DSV41_MONO_ROTATION="$ROTATION" \
  $ENVS --entrypoint bash "$IMAGE" -lc "
    set -eo pipefail
    SITE=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
    for p in \$(ls /patches/*.patch 2>/dev/null | sort); do
      echo \"applying \$p\"; (cd \"\$SITE\" && git apply --include='vllm/*' -p1 \"\$p\")
    done 2>&1 | tee /out/patches.log
    if [ -n '$GC_THRESHOLD' ]; then
      echo 'import gc; gc.set_threshold($GC_THRESHOLD)' > \"\$SITE/zz_gc_threshold.pth\"
      echo 'gc threshold $GC_THRESHOLD' | tee -a /out/patches.log
    fi
    vllm serve $MODEL --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
      --host 0.0.0.0 --port $PORT --tensor-parallel-size $TP \
      --language-model-only --tokenizer-mode deepseek_v41 \
      --tool-call-parser deepseek_v41 --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
      --moe-backend $MOE_BACKEND --gpu-memory-utilization 0.9 --block-size $BLOCK_SIZE \
      --speculative-config '$SPEC' --max-model-len 1048576 \
      --kernel-config '{\"amd_kernels\":{\"enabled\":false}}' \
      --engram-config '{\"cpu_offload\":false}' \
      --max-cudagraph-capture-size 8 --max-num-batched-tokens 32768 --max-num-seqs 1 \
      --disable-uvicorn-access-log $EXTRA \
      2>&1 | tee /out/server.log
  "
echo "started $NAME; log: $OUT/server.log"
