#!/bin/bash
# usage: run.sh "ENV=.. ENV2=.."  -> runs mori_epv2_repro.py on GPUs 0-3 in the image, prints rank 0's lines
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_mori_repro --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --network=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e MORI_GPU_ARCHS=gfx1250 -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=0,1,2,3 $envs -v $HERE:/s --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc 'cd /tmp && timeout 300 torchrun --standalone --nproc_per_node=4 /s/mori_epv2_repro.py > /s/out/last.log 2>&1; grep -E "^op |^n=|^done|Error|error:" /s/out/last.log | grep -v ChildFailed | sort | uniq -c | head -12'
