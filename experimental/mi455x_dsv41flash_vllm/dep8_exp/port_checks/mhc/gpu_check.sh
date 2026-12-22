#!/bin/bash
# GPU check of the gfx1250 fused mHC seam: fused (AITER Mega-MHC) against the existing unfused chain, with timing.
# Needs ONE free MI455X GPU (GPU=0 by default) and nothing else; does not need the patches or a server.
# usage: gpu_check.sh ["ENV=.. ENV2=.."] [gpu_check.py args]
#   gpu_check.sh                              # asm kernels where AITER selects them (its default), then the HIP kernels
#   gpu_check.sh "" --tokens 1,32,256,4096    # other token counts
#   GPU=2 ONLY=asm gpu_check.sh               # one pass only (asm | hip)
# The first pass builds AITER's module_mega_mhc_stream_h5120 (about 2-3 minutes) into $HERE/jit, reused afterwards.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out" "$HERE/jit"
envs=""; for kv in $1; do envs+=" -e $kv"; done; shift
rc=0
for pass in ${ONLY:-asm hip}; do
  asm=1; [ "$pass" = hip ] && asm=0
  echo "=== pass $pass (AITER_MEGA_MHC_ASM=$asm) ==="
  docker run --rm --name rb_port_mhc_gpu --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=${GPU:-0} \
    -e VLLM_ROCM_USE_AITER=1 -e AITER_MEGA_MHC_ASM=$asm -e AITER_JIT_DIR=/s/jit $envs -v "$HERE":/s \
    --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 \
    -lc "cd /tmp && timeout ${TIMEOUT:-1800} python3 /s/gpu_check.py $* > /s/out/gpu_check_$pass.log 2>&1; rc=\$?; grep -E '^mhc |^T=|^time |^graph |^done|Error|error:' /s/out/gpu_check_$pass.log | head -80; exit \$rc" || rc=1
done
echo "exit $rc (0 = every line PASS); full logs in $HERE/out/gpu_check_{asm,hip}.log"
exit $rc
