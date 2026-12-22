#!/bin/bash
# GPU check of the round-2 MegaMoE switches: gpu_check.py on GPUs 0-3 in the image (one rank a GPU), result lines only.
# The full log: /tmp/rb_port/mega2/out/gpu_check_last.log
#   gpu_check.sh "AITER_MEGA_S1F=0"                    # as the DEP8 server runs today (S1F off): every check, N=16,150,1024
#   gpu_check.sh                                        # the same with aiter's stage-1 kernel (S1F) on, 4 ranks
#   gpu_check.sh "AITER_MEGA_S1F=0 CWIRE=fp4"          # plus the fp4 combine wire
#   gpu_check.sh "AITER_MEGA_S1F=0 EXPERTS=128 TOPK=3" # the draft MoE's shape
#   gpu_check.sh "N=512,2048 SMALL=1024"                # S1F on: N=512 runs the 64-row stage-1 kernel at one rank a GPU
#   gpu_check.sh "NPROC=4 MAXTOK=61440 N=16"            # S1F on: an arena too large for the S1F plan: refused at the build
#   gpu_check.sh "NPROC=4 MAXTOK=61440 N=16 VLLM_MEGA_MOE_PLAN_LDS_LIMIT=999999"   # ... and what HIP says without the check
# Do NOT run more ranks than GPUs (NPROC=8 on 4 GPUs) with S1F on: the stage-1 kernel needs every rank's 512
# workgroups resident, two ranks on a GPU deadlock and trap (see report.md, item 2).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
S=/opt/venv/lib/python3.14/site-packages/vllm
F=vllm/models/deepseek_v4/amd/mega_moe_gfx1250.py
envs=""; for kv in $1; do envs+=" -e $kv"; done
docker run --rm --name rb_port_mega2_gpu --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --network=host \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e MORI_GPU_ARCHS=gfx1250 -e FLYDSL_GPU_ARCH=gfx1250 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e AITER_LOG_LEVEL=WARNING $envs \
  -v "$HERE":/s -v "$HERE/vllm/$F":"$S/models/deepseek_v4/amd/mega_moe_gfx1250.py":ro \
  --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc \
  'cd /tmp && timeout ${TIMEOUT:-1500} torchrun --standalone --nproc_per_node=${NPROC:-4} /s/gpu_check.py > /s/out/gpu_check_last.log 2>&1; grep -E "^gpu_check |^built |^n=|^check |^time |^rank |^done|Error|error:|exception" /s/out/gpu_check_last.log | grep -v ChildFailed | cut -c1-400 | head -80'
