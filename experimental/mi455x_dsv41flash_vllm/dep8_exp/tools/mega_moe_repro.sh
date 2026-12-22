#!/bin/bash
# usage: mega_moe_repro.sh "ENV=.. ENV2=.."  -> runs mega_moe_repro.py on GPUs 0-3 in the image, prints the result lines
#   mega_moe_repro.sh "STAGE1=1 STAGE2=1 WIRE=fp4 N=1,64,1024"      # compact dispatch, fused combine (ATOM's recipe)
#   mega_moe_repro.sh "STAGE1=0 STAGE2=0 WIRE=bf16 N=64"            # MoRI dispatch and combine around the grouped GEMM
# This copy's additions (dep8_exp/tools/mega_moe_repro.sh is the original):
#   mega_moe_repro.sh "TIME=1"                                      # timing table: mega() per token count and recv bound, 4 ranks
#   mega_moe_repro.sh "TIME=1 NPROC=8 N=6,48,150,192 ITERS=50"      # 8 ranks, two a GPU (the DEP8 expert split: 48 experts a rank)
#   mega_moe_repro.sh "TIME=1 BOUNDS=none,exact"                    # a subset of the bounds (none, exact, exact-fresh, coarse)
#   mega_moe_repro.sh "SELFTEST=1"                                  # no GPU: the table code on fake timings
# GPUS=0,1,2,3 (host variable) picks the GPUs; the whole log is out/mega_last.log.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$HERE/out"
envs=""; for kv in $1; do envs+=" -e $kv"; done
DEVICES="--device=/dev/kfd --device=/dev/dri --group-add video"
case " $1 " in *" SELFTEST=1 "*) DEVICES="";; esac
docker run --rm --name ${NAME:-rb_port_stepprof_mb_mega} $DEVICES --ipc=host --network=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e MORI_GPU_ARCHS=gfx1250 -e FLYDSL_GPU_ARCH=gfx1250 -e HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3} $envs -v $HERE:/s --entrypoint bash rocm/vllm-dev:nightly_455_wip__torch__1216_b499 -lc '
  cd /tmp
  if [ "$SELFTEST" = 1 ]; then R=python3; else R="torchrun --standalone --nproc_per_node=${NPROC:-4}"; fi
  timeout ${TIMEOUT:-900} $R /s/mega_moe_repro.py > /s/out/mega_last.log 2>&1
  grep -E "^mega |^n=|^rank |^done|^selftest|Error|error:" /s/out/mega_last.log | grep -v -E "ChildFailed|^mega time:" | sort | uniq -c | head -20
  grep -E "^mega time:" /s/out/mega_last.log'
