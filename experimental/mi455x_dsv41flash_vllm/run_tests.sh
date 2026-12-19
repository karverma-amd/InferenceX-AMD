#!/bin/bash
# GPU-free tests of the gfx1250 step patches: mounts a patched vLLM checkout's gfx1250 package and
# tests into the image (no GPU device is passed to the container) and runs pytest.
#   VLLM_TREE=~/vllm455 ./run_tests.sh [pytest args]
#   TP=8 VLLM_TREE=~/vllm455 ./run_tests.sh      # the kernels sized for TP8 (a tree with patches_tp8 only)
set -euo pipefail
V=${VLLM_TREE:-$HOME/vllm455}
IMAGE=${IMAGE:-rocm/vllm-dev:nightly_455_wip__torch__1216_b499}
S=/opt/venv/lib/python3.14/site-packages/vllm
# the NVFP4-KV patch's record codec, where the tree has it (patches/0006; not in patches_tp8 or the fork)
REC=""
R=$V/vllm/models/deepseek_v41/amd/ops/v41_records.py
[ -f "$R" ] && REC="-v $R:$S/models/deepseek_v41/amd/ops/v41_records.py:ro"
docker run --rm --name "${NAME:-mi455x_test_cpu}" \
  -v "$V/vllm/models/deepseek_v41/amd/mono/gfx1250:$S/models/deepseek_v41/amd/mono/gfx1250:ro" \
  -v "$V/vllm/models/deepseek_v41/amd/mono/common:$S/models/deepseek_v41/amd/mono/common:ro" \
  -v "$V/tests:/t:ro" $REC -v /data/DeepSeek-V4.1-Flash/config.json:/data/DeepSeek-V4.1-Flash/config.json:ro \
  -e FLYDSL_GPU_ARCH=gfx1250 -e TP="${TP:-}" --cpus "${CPUS:-8}" --entrypoint bash "$IMAGE" -lc \
  "cd /tmp && if [ -n \"\$TP\" ]; then mkdir -p /tmp/plug && printf 'import vllm.distributed.parallel_state as PS\nPS.get_tensor_model_parallel_world_size = lambda: %s\n' \"\$TP\" > /tmp/plug/tpplug.py; export PYTHONPATH=/tmp/plug PYTEST_ADDOPTS='-p tpplug'; fi; python3 -m pytest -q -p no:cacheprovider --show-capture=no ${*:-/t/models/deepseek_v41/amd} 2>&1 | tail -${TAIL:-8}"
