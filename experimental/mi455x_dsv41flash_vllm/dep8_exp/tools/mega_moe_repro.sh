#!/bin/bash
# usage: mega_moe_repro.sh "ENV=.. ENV2=.."  -> runs mega_moe_repro.py on GPUs 0-3 in the image, prints the result lines
#   mega_moe_repro.sh "STAGE1=1 STAGE2=1 WIRE=fp4 N=1,64,1024"      # compact dispatch, fused combine (ATOM's recipe)
#   mega_moe_repro.sh "STAGE1=0 STAGE2=0 WIRE=bf16 N=64"            # MoRI dispatch and combine around the grouped GEMM
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_mega_repro --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --network=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e MORI_GPU_ARCHS=gfx1250 -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=0,1,2,3 $envs -v $HERE:/s --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc 'cd /tmp && timeout ${TIMEOUT:-900} torchrun --standalone --nproc_per_node=${NPROC:-4} /s/mega_moe_repro.py > /s/out/mega_last.log 2>&1; grep -E "^mega |^n=|^rank |^done|Error|error:" /s/out/mega_last.log | grep -v ChildFailed | sort | uniq -c | head -20'
