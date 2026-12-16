#!/bin/bash
# After the running AgentX baseline finishes: serve the same point on the FlyDSL MXFP4 MoE
# backend (the expert layout the gfx1250 step kernel reads in place) and run the 1200 s AgentX
# profile against it. Stock path, no mono decode.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
while pgrep -f "infx.bench agentic" >/dev/null || pgrep -f "agentx profile" >/dev/null; do sleep 30; done
echo "baseline client finished: $(date -u)"
docker rm -f dsv41f_mi455x_vllm_agentx_tp4_c1 >/dev/null 2>&1
export OUT=$HERE/runs/tp4_c1_mono0_flydsl_moe MOE_BACKEND=aiter_flydsl_mxfp4_bf16
export TAG=dsv41flash_fp4_mi455x_vllm_tp4_conc1_mono0_flydsl_moe AIPERF_EXPERIMENTAL_FAST=1
./serve.sh
SERVER_LOG=$OUT/server.log ./wait_and_bench.sh 2>&1 | tee "$OUT/wait_and_bench.log"
