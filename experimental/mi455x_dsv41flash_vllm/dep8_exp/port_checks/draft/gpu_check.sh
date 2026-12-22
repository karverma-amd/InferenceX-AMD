#!/bin/bash
# GPU check of the gfx1250 draft-step port: runs gpu_check.py in the image on one MI455X GPU (GPUS, default 0), with
# the patched vLLM (gpu_check_tree.diff = the dep8 tree + the port-draft commits, applied the way dep8_serve.sh applies
# its patches). No server needed; do not run it while a benchmark uses the GPU you pass.
#   ./gpu_check.sh                 # both parts
#   ./gpu_check.sh "PARTS=A"       # only the SWA decode metadata   ("PARTS=B": only the draft MoE tile)
#   ./gpu_check.sh "TOKENS=150,640 BLOCK_SIZE=64"
# Pass: a line `RESULT A PASS ...`, a line `RESULT B PASS ...`, and `ALL PASS` last. The log is out/gpu_check.log.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_port_draft_gpu --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=${GPUS:-0} \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e AITER_LOG_LEVEL=WARNING $envs -v "$HERE":/s \
  --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc '
    SITE=$(python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))" 2>/dev/null)
    (cd "$SITE" && git apply --include="vllm/*" -p1 /s/gpu_check_tree.diff) 2>/dev/null || { echo "patch did not apply"; exit 2; }
    cd /tmp && timeout ${TIMEOUT:-1200} python3 /s/gpu_check.py > /s/out/gpu_check.log 2>&1
    grep -E "^device|^RESULT|^  [AB] |^ALL PASS|^SOME FAILED|Error" /s/out/gpu_check.log | head -60'
