#!/bin/bash
# GPU check of the port-mla switches. Needs ONE idle MI455X; no server.
#   /tmp/rb_port/mla/gpu_check.sh                         # GPU 0
#   GPU=2 /tmp/rb_port/mla/gpu_check.sh "ROWS=1,32,256 PREFILL=8192 REPS=10"
# It runs the worktree's vLLM (the image's vLLM with patches 0001-0028 and this port's commits)
# by copying its python files over the image's inside the container, then gpu_check.py.
# Prints the CHECK / TIME / RESULT lines; the whole log is /tmp/rb_port/mla/out/gpu_check.log.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
TREE=${TREE:-$HERE/vllm}
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_port_mla_gpu --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -e HIP_VISIBLE_DEVICES=${GPU:-0} -e FLYDSL_GPU_ARCH=gfx1250 -e VLLM_ROCM_USE_AITER=1 \
  -e AITER_TRITON_LOG_LEVEL=ERROR -e PYTHONUNBUFFERED=1 $envs \
  -v "$TREE":/v:ro -v "$HERE":/s --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc '
    S=/opt/venv/lib/python3.14/site-packages/vllm
    cp -r /v/vllm/. $S/ && cd /tmp && timeout ${TIMEOUT:-1800} python3 /s/gpu_check.py > /s/out/gpu_check.log 2>&1
    echo "exit $?" >> /s/out/gpu_check.log
    grep -E "^device|^CHECK|^TIME|^RESULT|of .* checks passed|^exit|Error|error:" /s/out/gpu_check.log | head -150'
