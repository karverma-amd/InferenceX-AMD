#!/bin/bash
# usage: gpu_check.sh ["ENV=.. ENV2=.."]   -> runs gpu_check.py on GPU 0 of GPUs 0-3 in the image; needs a free GPU.
#   gpu_check.sh                              # every shape, M = 1,32,192,4096  (about 2-4 minutes, mostly FlyDSL/Triton JIT)
#   gpu_check.sh "SHAPES=wq_b,wo_b M=32,192"  # a subset
# The log is out/gpu_check.log; the last line is "RESULT: PASS (n/n)" or "RESULT: FAIL (...)".
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
S=/opt/venv/lib/python3.14/site-packages/vllm
F=model_executor/kernels/linear/mxfp8/rocm_native.py
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_port_linear_gpu --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --security-opt seccomp=unconfined -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3} \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_LINEAR=0 -e AITER_TRITON_LOG_LEVEL=ERROR -e PYTHONUNBUFFERED=1 $envs \
  -v "$HERE/vllm/vllm/$F":"$S/$F":ro -v "$HERE":/s \
  --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc \
  'cd /tmp && timeout ${TIMEOUT:-1800} python3 /s/gpu_check.py > /s/out/gpu_check.log 2>&1; grep -E "^aiter |^switch |routed_to_aiter| \| (PASS|FAIL)$|^RESULT|Traceback|Error" /s/out/gpu_check.log | head -80'
