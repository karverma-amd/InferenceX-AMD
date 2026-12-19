#!/bin/bash
# The MXFP4 indexer K cache's vLLM side on one GPU (index_cache_check.py, about half a minute): the image's vLLM with
# patches_tp8/ and patches_tp8_next/ applied, as serve.sh applies them. No server, no model weights.
#   ./index_cache_check.sh          # GPU 0
#   GPU=2 ./index_cache_check.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
GPU=${GPU:-0}
NAME=${NAME:-mi455x_test_unit}
P=$(mktemp -d)
trap 'rm -rf "$P"' EXIT
cp "$HERE"/patches_tp8/*.patch "$HERE"/patches_tp8_next/*.patch "$P"/
docker run --rm --name "$NAME" --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$GPU" -e VLLM_ROCM_USE_AITER=1 \
  -e AITER_TRITON_LOG_LEVEL=ERROR -e PYTHONUNBUFFERED=1 \
  -v "$P":/patches:ro -v "$HERE/index_cache_check.py":/check.py:ro --entrypoint bash "$IMAGE" -lc '
    set -eo pipefail
    SITE=$(python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))" 2>/dev/null | tail -1)
    for p in $(ls /patches/*.patch | sort); do (cd "$SITE" && git apply --include="vllm/*" -p1 "$p"); done
    cd /tmp && python3 /check.py 2>&1 | grep -v -E "aiter\]|torchcodec|vllm._C"'
