#!/bin/bash
# The gfx1250 MXFP4 indexer scorers against vLLM's regular path on one GPU (gpu_check.py): the image's vLLM with the
# port's tree laid over it (branch port-indexer = dep8 + the indexer commit). No server, no model weights. A few
# minutes; the first call of each kernel compiles it.
#   ./gpu_check.sh                       # GPU 0, rows 1,32,256 x contexts 4096,65536,524288 tokens, and prefill
#   GPU=2 ./gpu_check.sh "ROWS=32 CTX=65536 REPS=10"
#   ./gpu_check.sh "AITER_TOPK=1"        # also times aiter's top_k_per_row_decode (builds an aiter module first)
#   ./gpu_check.sh "DRY=1"               # no GPU: Triton's interpreter on tiny shapes, checks the script only
# Pass: every line starts with PASS and the last line is "ALL PASS"; the TIME lines are the measurement.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
TREE=${TREE:-$HERE/vllm}            # a vLLM tree with the port (its vllm/ python is copied over the image's)
GPU=${GPU:-0}
NAME=${NAME:-rb_port_indexer_gpu}
envs=""; for kv in ${1:-}; do envs+=" -e $kv"; done
mkdir -p "$HERE/out"
DEVICES="--device=/dev/kfd --device=/dev/dri --group-add video"
LOG=gpu_check_last.log               # a dry run writes gpu_check_dry.log and leaves the GPU run's log alone
case " ${1:-} " in *" DRY=1 "*) DEVICES=""; LOG=gpu_check_dry.log;; esac
docker run --rm --name "$NAME" $DEVICES --ipc=host --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e VLLM_ROCM_USE_AITER=1 -e AITER_TRITON_LOG_LEVEL=ERROR -e PYTHONUNBUFFERED=1 \
  -e FLYDSL_GPU_ARCH=gfx1250 $envs \
  -v "$TREE":/wt:ro -v "$HERE/gpu_check.py":/check.py:ro --entrypoint bash "$IMAGE" -lc '
    set -eo pipefail
    SITE=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2>/dev/null | tail -1)
    cp -r /wt/vllm/. "$SITE"/
    cd /tmp && timeout ${TIMEOUT:-3600} python3 /check.py 2>&1 | grep -v -E "aiter\]|torchcodec|vllm._C"' \
  | tee "$HERE/out/$LOG"
