#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?model key required (e.g. llama3-8b)}"
HARDWARE="${2:?hardware key required (e.g. mi355x, b200)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${FRAMEWORK:-}" ]]; then
  echo "==> Resolving concurrency=${CONCURRENCY:-1} for model=${MODEL} hardware=${HARDWARE} framework=${FRAMEWORK}"
  recipe_suffix=""
  if [[ -n "${RECIPE_VARIANT:-}" && "${RECIPE_VARIANT}" != "default" ]]; then
    recipe_suffix="_${RECIPE_VARIANT}"
  fi
  SERVER_ENV="configs/${MODEL}/${HARDWARE}/${FRAMEWORK}/server_C${CONCURRENCY:-1}${recipe_suffix}.env"
else
  SERVER_ENV="configs/${MODEL}/${HARDWARE}/server.env"
  [[ -n "${CONCURRENCY:-}" ]] && echo "==> CONCURRENCY=${CONCURRENCY} ignored: ${MODEL} has no per-concurrency server.env split; using ${SERVER_ENV}."
fi

if [[ ! -f "${SERVER_ENV}" ]]; then
  echo "error: no serving definition at ${SERVER_ENV}" >&2
  [[ -n "${FRAMEWORK:-}" ]] && echo "       (no tuned recipe for CONCURRENCY=${CONCURRENCY:-1} yet)" >&2
  exit 1
fi

echo "==> Sourcing ${SERVER_ENV}"
set -a
source "${SERVER_ENV}"
set +a

if [[ -n "${MODEL_NAME_OVERRIDE:-}" ]]; then
  echo "==> MODEL_NAME_OVERRIDE set: serving as '${MODEL_NAME_OVERRIDE}' (was '${MODEL_NAME:-}')"
  MODEL_NAME="${MODEL_NAME_OVERRIDE}"
  export MODEL_NAME
fi

SERVER_ENV_ENGINE="${ENGINE:-}"
if [[ -n "${FRAMEWORK:-}" ]]; then
  case "${FRAMEWORK}" in
    vllm)   ENGINE=vllm-rocm ;;
    sglang) ENGINE=sglang-rocm ;;
    atom)   ENGINE=atom ;;
    trtllm) ENGINE=trtllm ;;
    *)
      echo "error: unknown FRAMEWORK '${FRAMEWORK}' (expected vllm, sglang, atom, trtllm)" >&2
      exit 1
      ;;
  esac
  [[ "${SERVER_ENV_ENGINE}" == "${FRAMEWORK}-"* ]] && ENGINE="${SERVER_ENV_ENGINE}"
  export ENGINE
  echo "==> backend: ${FRAMEWORK} (ENGINE=${ENGINE})"
  if [[ -n "${SERVER_ENV_ENGINE}" && "${ENGINE}" != "${SERVER_ENV_ENGINE}" ]]; then
    echo "==> backend differs from ${SERVER_ENV}'s ENGINE=${SERVER_ENV_ENGINE}; dropping that file's EXTRA_ARGS"
    EXTRA_ARGS=""
    VLLM_CONTAINER_ENV=""
    SGLANG_CONTAINER_ENV=""
    ATOM_CONTAINER_ENV=""
    export EXTRA_ARGS VLLM_CONTAINER_ENV SGLANG_CONTAINER_ENV ATOM_CONTAINER_ENV
  fi
fi

if [[ -n "${image:-}" ]]; then
  case "${ENGINE:-}" in
    vllm-rocm)   VLLM_IMAGE="${image}"; export VLLM_IMAGE ;;
    sglang-rocm) SGLANG_IMAGE="${image}"; export SGLANG_IMAGE ;;
    atom)        ATOM_IMAGE="${image}"; export ATOM_IMAGE ;;
    trtllm)      TRTLLM_IMAGE="${image}"; export TRTLLM_IMAGE ;;
  esac
  echo "==> docker image: ${image}"
fi

if [[ -n "${SERVER_TENSOR_PARALLEL:-}" && "${tp:-}" != "${SERVER_TENSOR_PARALLEL}" ]]; then
  echo "==> ${SERVER_ENV} pins tensor parallel ${SERVER_TENSOR_PARALLEL} (tp ${tp:-<unset>} not used)"
  tp="${SERVER_TENSOR_PARALLEL}"
fi

if [[ -n "${tp:-}" ]]; then
  TENSOR_PARALLEL="${tp}"
  TP_SIZE="${tp}"
  export TENSOR_PARALLEL TP_SIZE
  echo "==> tensor parallel: ${tp}"

  if [[ -n "${ROCR_VISIBLE_DEVICES:-}" && "${ENGINE:-}" == "vllm-rocm" ]]; then
    want=$(( tp * ${DATA_PARALLEL:-1} * ${VLLM_REPLICAS:-1} ))
    have=$(( $(tr -cd ',' <<<"${ROCR_VISIBLE_DEVICES}" | wc -c) + 1 ))
    if (( want != have )); then
      devs="$(seq -s, 0 $(( want - 1 )))"
      echo "==> recipe exposes ${have} GPU(s) (${ROCR_VISIBLE_DEVICES}); tp ${tp} x dp ${DATA_PARALLEL:-1} x ${VLLM_REPLICAS:-1} replica(s) needs ${want} -> ${devs}"
      VLLM_CONTAINER_ENV="${VLLM_CONTAINER_ENV//ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES}/ROCR_VISIBLE_DEVICES=${devs}}"
      VLLM_CONTAINER_ENV="${VLLM_CONTAINER_ENV//HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES}}/HIP_VISIBLE_DEVICES=${devs}}"
      ROCR_VISIBLE_DEVICES="${devs}"; HIP_VISIBLE_DEVICES="${devs}"
      export ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES VLLM_CONTAINER_ENV
    fi
  fi
fi

if [[ "${SYNTHETIC_AL:-0}" == "1" ]]; then
  : "${ACCEPTANCE_LENGTH:?ACCEPTANCE_LENGTH required when SYNTHETIC_AL=1}"
  export ACCEPTANCE_LENGTH
  echo "==> synthetic AL on: acceptance length ${ACCEPTANCE_LENGTH} (online accuracy skipped)"
  if [[ "${ENGINE:-}" == "sglang-rocm" && "${EXTRA_ARGS:-}" == *--speculative-algorithm* ]]; then
    SGLANG_CONTAINER_ENV="${SGLANG_CONTAINER_ENV:-} SGLANG_SIMULATE_ACC_LEN=${ACCEPTANCE_LENGTH}"
    export SGLANG_CONTAINER_ENV
    echo "==> SGLANG_SIMULATE_ACC_LEN=${ACCEPTANCE_LENGTH}"
  elif [[ "${ENGINE:-}" == "atom" ]]; then
    ATOM_SPEC_DECODE_ACCEPTANCE_LENGTH="${ACCEPTANCE_LENGTH}"
    export ATOM_SPEC_DECODE_ACCEPTANCE_LENGTH
    echo "==> ATOM --spec-decode-acceptance-length ${ACCEPTANCE_LENGTH}"
  elif [[ "${ENGINE:-}" == vllm-cuda && "${EXTRA_ARGS:-}" == *'"rejection_sample_method":"block"'* ]]; then
    if [[ "${TEST_MODE:-}" == acc ]]; then
      echo "==> acc run: vLLM drafts verified; keeping block rejection"
    else
      _block='"rejection_sample_method":"block"'
      _synthetic="\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":${ACCEPTANCE_LENGTH}"
      EXTRA_ARGS="${EXTRA_ARGS/"${_block}"/"${_synthetic}"}"
      export EXTRA_ARGS
      echo "==> DSpark synthetic_acceptance_length=${ACCEPTANCE_LENGTH}"
    fi
  elif [[ "${ENGINE:-}" == "vllm-rocm" ]]; then
    echo "==> vLLM speculative config uses synthetic acceptance length ${ACCEPTANCE_LENGTH}"
  else
    echo "==> no speculation in ${SERVER_ENV}; acceptance length not forced"
  fi
fi

if [[ "${TEST_MODE:-}" == "acc" && "${ENGINE:-}" == "vllm-rocm" && "${VLLM_SPECULATIVE_CONFIG:-}" == *synthetic* ]]; then
  VLLM_SPECULATIVE_CONFIG="$(python3 -c '
import json, sys
cfg = json.loads(sys.argv[1])
if cfg.get("rejection_sample_method") == "synthetic":
    cfg["rejection_sample_method"] = "block"
cfg.pop("synthetic_acceptance_length", None)
print(json.dumps(cfg, separators=(",", ":")))
' "${VLLM_SPECULATIVE_CONFIG}")"
  export VLLM_SPECULATIVE_CONFIG
  echo "==> acc run: vLLM drafts verified, --speculative-config ${VLLM_SPECULATIVE_CONFIG}"
fi

_launch_and_wait() {
  local default_port="$1" default_log="$2"
  source "${REPO_ROOT}/utils/common.sh"
  source "${REPO_ROOT}/utils/framework_functions.sh"
  launch_server
  local cid
  cid="$(cat .server.cid)"
  local ready_args=()
  if [[ -n "${READY_MAX_TRIES:-}" ]]; then
    ready_args=(--max-tries "${READY_MAX_TRIES}")
  fi
  wait_for_server_ready \
    --port "${PORT:-${default_port}}" \
    --server-log "${SERVER_LOG:-${default_log}}" \
    --server-pid "${cid}" \
    "${ready_args[@]}"
}

_repo_cuda_servers() {
  {
    printf '%s\n' "$1" mlperf-endpoints-sglang mlperf-endpoints-vllm
    sed -n 's/^CONTAINER_NAME=//p' "${REPO_ROOT}"/configs/*/"${HARDWARE}"/*/server*.env 2>/dev/null
  } | tr -d "\"'\r" | sort -u
}

_evict_then_preflight_cuda() {
  local name="$1" port="$2" n
  for n in $(_repo_cuda_servers "${name}"); do
    if docker inspect --type container "${n}" >/dev/null 2>&1; then
      echo "==> removing leftover container ${n} before preflight"
      docker rm -f "${n}" >/dev/null 2>&1 || true
    fi
  done
  (
    source "${REPO_ROOT}/utils/framework_functions.sh"
    _evict_stale_container "${name}" "${port}"
  )
  bash "${SCRIPT_DIR}/servers/preflight_cuda.sh"
}

case "${ENGINE:-}" in
  vllm-rocm)
    bash "${SCRIPT_DIR}/servers/preflight_rocm.sh"
    MODEL_NAME="${MODEL_NAME_OVERRIDE:-${hf_model_name:-${MODEL_NAME:?MODEL_NAME required}}}"
    export MODEL_NAME
    exec bash "${SCRIPT_DIR}/servers/vllm_rocm.sh"
    ;;
  trtllm)    exec bash "${SCRIPT_DIR}/servers/trtllm.sh" ;;
  sglang-rocm|sglang-cuda)
    if [[ "${ENGINE}" == sglang-rocm ]]; then
      bash "${SCRIPT_DIR}/servers/preflight_rocm.sh"
    else
      _evict_then_preflight_cuda "${CONTAINER_NAME:-mlperf-endpoints-sglang}" "${PORT:-30000}"
    fi
    MODEL_NAME="${MODEL_NAME_OVERRIDE:-${hf_model_name:?hf_model_name required (from master_config_parser.sh)}}"
    HF_REVISION="${hf_revision:-}"
    TP_SIZE="${tp:?tp required (from master_config_parser.sh)}"
    export MODEL_NAME HF_REVISION TP_SIZE
    FRAMEWORK=sglang _launch_and_wait 30000 /tmp/sglang.log
    ;;
  vllm-cuda)
    _evict_then_preflight_cuda "${CONTAINER_NAME:-mlperf-endpoints-vllm}" "${PORT:-8000}"
    MODEL_NAME="${MODEL_NAME_OVERRIDE:-${hf_model_name:?hf_model_name required (from master_config_parser.sh)}}"
    TENSOR_PARALLEL="${tp:?tp required (from master_config_parser.sh)}"
    export MODEL_NAME TENSOR_PARALLEL
    FRAMEWORK=vllm READY_MAX_TRIES="${READY_MAX_TRIES:-$(( (${VLLM_ENGINE_READY_TIMEOUT_S:-1800} + 4) / 5 ))}" _launch_and_wait 8000 /tmp/vllm.log
    ;;
  atom)
    bash "${SCRIPT_DIR}/servers/preflight_rocm.sh"
    MODEL_NAME="${MODEL_NAME_OVERRIDE:-${hf_model_name:-${MODEL_NAME:?MODEL_NAME required}}}"
    TENSOR_PARALLEL="${tp:-${TENSOR_PARALLEL:-1}}"
    export MODEL_NAME TENSOR_PARALLEL
    FRAMEWORK=atom _launch_and_wait 8000 /tmp/atom.log
    ;;
  *)
    echo "error: unknown or missing ENGINE '${ENGINE:-}' in ${SERVER_ENV}" >&2
    echo "       expected one of: vllm-rocm, sglang-rocm, atom, trtllm" >&2
    exit 1
    ;;
esac
