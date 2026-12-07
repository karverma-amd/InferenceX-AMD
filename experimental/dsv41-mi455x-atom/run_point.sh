#!/usr/bin/env bash
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E_ROOT="$(cd "${HERE}/../../inferencex-e2e" && pwd)"
source "${E2E_ROOT}/benchmarks/check_env.sh"

check_env_vars CONC SA_RESULTS_ROOT SA_IMAGE SA_IMAGE_ID SA_DURATION SA_ACCEPTANCE_LENGTH SA_MODEL_DIR \
    SA_MC_LOCAL_IP SA_KEEP_SERVER

MODEL=deepseek-ai/DeepSeek-V4.1-Flash
MODEL_PREFIX=dsv41flash
FRAMEWORK=atom
PORT=8000

case "${CONC}" in
    8|16) EP_SIZE=1; DP_ATTENTION=false ;;
    32|64|128|256) EP_SIZE=4; DP_ATTENTION=true ;;
    *) echo "unsupported CONC=${CONC}" >&2; exit 1 ;;
esac
if [[ "${CONC}" == 256 ]]; then
    KV_OFFLOADING=dram
    KV_OFFLOAD_BACKEND=mooncake
else
    KV_OFFLOADING=none
    KV_OFFLOAD_BACKEND=
fi

POINT_DIR="${SA_RESULTS_ROOT}/c${CONC}"
mkdir -p "${POINT_DIR}"
export SA_RESULTS_DIR="${POINT_DIR}"
export SA_SERVING_ROOT="${HERE}/serving"

if ! docker image inspect "${SA_IMAGE}" >/dev/null 2>&1; then
    docker tag "${SA_IMAGE_ID}" "${SA_IMAGE}"
fi
export SA_MC_LOCAL_IP

stop_server() {
    (cd "${HERE}/serving" && REAP_ORPHANS=0 bash utility/stop_server.sh) || true
}
if [[ "${SA_KEEP_SERVER}" != 1 ]]; then
    trap stop_server EXIT
fi

echo "==> [$(date -u +%FT%TZ)] starting ATOM server for C${CONC}"
(
    cd "${HERE}/serving"
    export REAP_ORPHANS=0
    export FRAMEWORK CONCURRENCY="${CONC}" RECIPE_VARIANT=sa
    export image="${SA_IMAGE}" MODEL_NAME="${MODEL}"
    export SYNTHETIC_AL=1 ACCEPTANCE_LENGTH="${SA_ACCEPTANCE_LENGTH}"
    bash utility/start_server.sh dsv4.1-flash mi455x
) 2>&1 | tee "${POINT_DIR}/start_server.log"

echo "==> [$(date -u +%FT%TZ)] server ready; starting AgentX replay at C${CONC}"
export HF_HOME="${SA_RESULTS_ROOT}/hf"
export AIPERF_RUNTIME_DIR="${SA_RESULTS_ROOT}/agentx-runtime"
export UV_PROJECT_ENVIRONMENT="${SA_RESULTS_ROOT}/infx-venv"
export UV_CACHE_DIR="${SA_RESULTS_ROOT}/uv-cache"
export AIPERF_DATASET_MMAP_CACHE_DIR="${SA_RESULTS_ROOT}/aiperf-mmap"

export RESULT_DIR="${POINT_DIR}/results"
export AGENTIC_OUTPUT_DIR="${POINT_DIR}"
export RESULT_FILENAME="dsv41flash_fp4_atom_mi455x_tp4-ep${EP_SIZE}-dpa${DP_ATTENTION}_conc${CONC}"
export EVAL_ONLY=false IS_MULTINODE=false IS_AGENTIC=1 SCENARIO_TYPE=agentic-coding
export MODEL MODEL_PREFIX FRAMEWORK PORT CONC
export SERVED_MODEL_NAME="${MODEL}" TOKENIZER="${SA_MODEL_DIR}"
export DURATION="${SA_DURATION}"
export IMAGE="${SA_IMAGE}" RUNNER_TYPE=mi455x PRECISION=fp4
export SPEC_DECODING=draft_model SPEC_ALGORITHM=dspark SPEC_DRAFT_MODEL="${MODEL}"
export GPU_COUNT=4 TP=4 PP_SIZE=1 DCP_SIZE=1 PCP_SIZE=1 EP_SIZE DP_ATTENTION
export DISAGG=false
export KV_OFFLOADING KV_OFFLOAD_BACKEND
if [[ -n "${KV_OFFLOAD_BACKEND}" ]]; then
    export KV_OFFLOAD_BACKEND_METADATA="{\"name\": \"${KV_OFFLOAD_BACKEND}\"}"
fi
export ENABLE_AGENTX_POWER=0 REQUIRE_POWER=0
export AIPERF_EXPERIMENTAL_FAST=0
export AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=1
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=false
export AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS=3600
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT=300
export AIPERF_SERVER_METRICS_URLS="http://localhost:${PORT}/metrics"
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX='atom:'
if [[ "${DP_ATTENTION}" == true ]]; then
    export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true
fi

rc=0
(
    cd "${E2E_ROOT}"
    PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${E2E_ROOT}" \
        uv run --project "${E2E_ROOT}" --locked python -m infx.bench agentic
) 2>&1 | tee "${POINT_DIR}/agentic.log" || rc=$?

echo "==> [$(date -u +%FT%TZ)] C${CONC} finished rc=${rc}"
exit "${rc}"
