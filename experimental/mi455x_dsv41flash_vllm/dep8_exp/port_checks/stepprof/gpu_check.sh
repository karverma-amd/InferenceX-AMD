#!/bin/bash
# The step profile's device-dependent parts on ONE MI455X GPU (gpu_check.py), in the image with the patched
# tree laid over its vLLM. About a minute with the container start. PASS: the last line reads "RESULT: PASS".
#   ./gpu_check.sh            # GPU 0
#   GPU=2 ./gpu_check.sh
#   ./gpu_check.sh --dry      # no GPU: checks the script only
# TREE: the patched vLLM checkout (default /tmp/rb_port/stepprof/vllm). Do not run it on a GPU a server is using.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
TREE=${TREE:-/tmp/rb_port/stepprof/vllm}
GPU=${GPU:-0}
DEVICES="--device=/dev/kfd --device=/dev/dri --group-add video"
case " $* " in *" --dry "*) DEVICES="";; esac
docker run --rm --name rb_port_stepprof_check $DEVICES --ipc=host --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" -e FLYDSL_GPU_ARCH=gfx1250 -e ARGS="$*" \
  -v "$TREE":/wt:ro -v "$HERE":/s:ro --entrypoint bash "$IMAGE" -lc '
    SITE=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2>/dev/null | tail -1)
    cp -r /wt/vllm/. "$SITE"/ && cd /tmp && python3 /s/gpu_check.py $ARGS 2>&1 | grep -E "^(PASS|FAIL|RESULT|   |Traceback|[A-Za-z]*Error)"'
