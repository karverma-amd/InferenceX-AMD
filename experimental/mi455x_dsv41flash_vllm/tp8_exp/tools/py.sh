#!/bin/bash
# py.sh <TP or ""> <script in this folder> : python in the image with the vllm455 tree's gfx1250 + common mounted
W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V=${VTREE:?set VTREE to the patched vLLM checkout (tp8_exp/README.md: the tree)}; S=/opt/venv/lib/python3.14/site-packages/vllm
docker run --rm --name mi455x_test_cpu --cpus 6 -v "$V/vllm/models/deepseek_v41/amd/mono/gfx1250:$S/models/deepseek_v41/amd/mono/gfx1250:ro" \
  -v "$V/vllm/models/deepseek_v41/amd/mono/common:$S/models/deepseek_v41/amd/mono/common:ro" -v "$W":/w:ro \
  -e FLYDSL_GPU_ARCH=gfx1250 -e TPW="$1" -e LST="${LST:-}" --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc \
  "cd /tmp; if [ -n \"\$TPW\" ]; then mkdir -p p; printf 'import vllm.distributed.parallel_state as PS\nPS.get_tensor_model_parallel_world_size = lambda: %s\n' \"\$TPW\" > p/tpw.py; export PYTHONPATH=/tmp/p; PRE='import tpw;'; fi; python3 -c \"\$PRE exec(open('/w/$2').read())\" 2>&1 | grep -v -E 'aiter\]|torchcodec'"
