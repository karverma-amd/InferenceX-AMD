#!/bin/bash
# InferenceX AgentX client (python -m infx.bench agentic, agentx-harness from
# infx/bench/agentic/requirements.txt) at one concurrency against the server from serve.sh,
# scored by infx.results.agentic. Env mirrors benchmarks/runtime_settings.sh and a single-node
# matrix point; power capture is off (no srt-slurm measurement window on a local host).
#
#   ./bench.sh                              # one-hour AgentX run, CONC=1
#   AIPERF_EXPERIMENTAL_FAST=1 ./bench.sh   # 1200 s run with one warmup request per lane
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IX=$(cd "$HERE/../../inferencex-e2e" && pwd)
TP=${TP:-4}
MONO=${MONO:-0}
CONC=${CONC:-1}
OUT=${OUT:-$HERE/runs/tp${TP}_c1_mono${MONO}}
TAG=${TAG:-dsv41flash_fp4_mi455x_vllm_tp${TP}_conc${CONC}_mono${MONO}}

export RESULT_DIR="$OUT/results_$TAG" RESULT_FILENAME="$TAG" AGENTIC_OUTPUT_DIR="$OUT/results_$TAG"
export EVAL_ONLY=false IS_MULTINODE=false PRECISION=fp4
export MODEL=deepseek-ai/DeepSeek-V4.1-Flash SERVED_MODEL_NAME=deepseek-ai/DeepSeek-V4.1-Flash
export TOKENIZER=${TOKENIZER:-/data/DeepSeek-V4.1-Flash}
export MODEL_PREFIX=dsv41flash FRAMEWORK=${FRAMEWORK:-vllm} CONC DURATION=${DURATION:-3600}
export PORT=${PORT:-8000}
export AIPERF_SERVER_METRICS_URLS=${AIPERF_SERVER_METRICS_URLS:-"http://localhost:$PORT/metrics"}
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX=${METRIC_PREFIX:-vllm:}   # (an ATOM reference server: atom:)
export AIPERF_EXPERIMENTAL_FAST=${AIPERF_EXPERIMENTAL_FAST:-0}
export AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=1 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=false
export AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS=3600
export AIPERF_RUNTIME_DIR=${AIPERF_RUNTIME_DIR:-$HERE/runs/agentx_runtime}
export OPENAI_API_KEY=EMPTY
export GPU_COUNT=${GPU_COUNT:-$TP}
export IS_AGENTIC=1 KV_OFFLOADING=none ENABLE_AGENTX_POWER=0 REQUIRE_POWER=0

mkdir -p "$RESULT_DIR"
cd "$IX"
bash benchmarks/srt_agentic.sh 2>&1 | tee "$RESULT_DIR/client.log"
