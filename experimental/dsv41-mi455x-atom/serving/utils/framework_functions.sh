#!/usr/bin/env bash

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

_evict_stale_container() {
  local name="$1" port="$2"
  docker rm -f "${name}" >/dev/null 2>&1 || true
  local stale
  stale=$(docker ps -aq --filter "publish=${port}" 2>/dev/null || true)
  if [[ -n "${stale}" ]]; then
    echo "==> Evicting stale container(s) on :${port}: ${stale//$'\n'/ }"
    docker rm -f ${stale} >/dev/null 2>&1 || true
  fi
}

_container_env_args() {
  local kvs="${1:-}"
  local kv
  for kv in ${kvs}; do
    printf -- '-e\n%s\n' "${kv}"
  done
}

_report_dead_container() {
  local cid="$1" server_log="$2" why="$3"
  local rc
  rc="$(docker inspect -f '{{.State.ExitCode}}' "${cid}" 2>/dev/null || echo '?')"
  echo "" >&2
  echo "========================= SERVER START FAILED ==============================" >&2
  echo "  ${why} (container ${cid:0:12}, exit code ${rc})" >&2
  echo "----------------------------- server log tail ------------------------------" >&2
  { docker logs --tail 60 "${cid}" 2>&1 || tail -n 60 "${server_log}" 2>/dev/null; } | sed 's/^/  /' >&2
  local faults
  faults="$(
    {
      docker logs "${cid}" 2>&1 || true
      cat "${server_log}" 2>/dev/null || true
      sudo dmesg 2>/dev/null | tail -n 200 || dmesg 2>/dev/null | tail -n 200 || true
    } | grep -iE 'RAS Intr|lost from bus|uncorrectable|amdgpu.*(fault|error|reset|hang)|AMDSMI_STATUS_FILE_ERROR|ring .* timeout|GPU reset|HW Exception' | sort -u || true
  )"
  if [[ -n "${faults}" ]]; then
    echo "------------------------------- GPU FAULT -----------------------------------" >&2
    echo "${faults}" | sed 's/^/  /' >&2
  fi
  echo "==============================================================================" >&2
}

launch_vllm_server() {
  local MODEL_NAME="${MODEL_NAME:?MODEL_NAME required}"
  local SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${MODEL_NAME}}"
  local MODEL_DIR="${MODEL_DIR:-}"
  local PORT="${PORT:-8000}"
  local TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
  local DATA_PARALLEL="${DATA_PARALLEL:-1}"
  local HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  local VLLM_IMAGE="${VLLM_IMAGE:?VLLM_IMAGE required}"
  local EXTRA_ARGS="${EXTRA_ARGS:-}"
  local SERVER_LOG="${SERVER_LOG:-/tmp/vllm.log}"
  local CONTAINER_NAME="${CONTAINER_NAME:-mlperf-endpoints-vllm}"
  local VLLM_CONTAINER_ENV="${VLLM_CONTAINER_ENV:-}"

  _evict_stale_container "${CONTAINER_NAME}" "${PORT}"

  READY_TRIES=$(( 120 + (DATA_PARALLEL - 1) * 60 ))
  READY_SECONDS=$(( READY_TRIES * 5 ))
  local VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-${READY_SECONDS}}"

  local gpu_args=(--device /dev/kfd --device /dev/dri --group-add video --group-add render)
  local net_args=(-p "${PORT}:8000") serve_net_args=() cuda_args=() entry_args=() f
  if [[ "${ENGINE:-}" == vllm-cuda ]]; then
    gpu_args=(--gpus all --runtime nvidia --ulimit memlock=-1 --ulimit stack=67108864)
    net_args=(--network=host)
    serve_net_args=(--host 0.0.0.0 --port "${PORT}")
    for f in ${VLLM_EXTRA_MOUNTS:-}; do cuda_args+=(-v "${f}:${f}:ro"); done
    if [[ "${KV_OFFLOAD_BACKEND:-}" == mooncake ]]; then
      local entry
      entry="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/utility/servers/vllm_mooncake.sh"
      cuda_args+=(--device=/dev/infiniband --cap-add=IPC_LOCK --entrypoint bash
        -v "${entry}:/opt/vllm_mooncake.sh:ro" -e "PORT=${PORT}" -e "TENSOR_PARALLEL=${TENSOR_PARALLEL}")
      [[ -n "${MOONCAKE_DRAM_UTILIZATION:-}" ]] &&
        cuda_args+=(-e "MOONCAKE_DRAM_UTILIZATION=${MOONCAKE_DRAM_UTILIZATION}")
      entry_args=(/opt/vllm_mooncake.sh)
    fi
  fi

  local client_mount_args=()
  mapfile -t client_mount_args < <(common_client_mount_args)

  local docker_args=(
    -d --rm --name "${CONTAINER_NAME}"
    "${client_mount_args[@]}"
    "${gpu_args[@]}"
    --security-opt seccomp=unconfined --cap-add=SYS_PTRACE
    --ipc=host --shm-size 64G
    --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}"
    -e "VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S}"
    "${net_args[@]}"
    "${cuda_args[@]}"
  )

  local common_env_args=()
  [[ "${ENGINE:-}" == vllm-cuda ]] || mapfile -t common_env_args < <(common_rocm_docker_env_args)
  docker_args+=("${common_env_args[@]}")

  if [[ -n "${VLLM_CONTAINER_ENV}" ]]; then
    local model_env_args=()
    mapfile -t model_env_args < <(_container_env_args "${VLLM_CONTAINER_ENV}")
    docker_args+=("${model_env_args[@]}")
  fi

  local serve_args
  if [[ -n "${MODEL_DIR}" ]]; then
    echo "==> [vllm] Starting ${VLLM_IMAGE} serving ${MODEL_DIR} as ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL} DP=${DATA_PARALLEL})"
    docker_args+=(-v /data:/data)
    serve_args=(--model "${MODEL_DIR}" --served-model-name "${SERVED_MODEL_NAME}")
  else
    echo "==> [vllm] Starting ${VLLM_IMAGE} serving ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL} DP=${DATA_PARALLEL})"
    docker_args+=(-v "${HF_HOME}:/root/.cache/huggingface")
    serve_args=(--model "${MODEL_NAME}" --served-model-name "${SERVED_MODEL_NAME}")
  fi

  echo "==> [vllm] launch args: ${entry_args[*]} ${serve_args[*]} ${serve_net_args[*]} ${EXTRA_ARGS}"
  CID=$(docker run "${docker_args[@]}" \
    "${VLLM_IMAGE}" \
    "${entry_args[@]}" \
    "${serve_args[@]}" \
    --tensor-parallel-size "${TENSOR_PARALLEL}" \
    --data-parallel-size "${DATA_PARALLEL}" \
    "${serve_net_args[@]}" \
    ${EXTRA_ARGS})

  echo "${CID}" >.server.cid
  echo "==> Container ${CID} started; waiting for readiness (up to ${READY_SECONDS}s)..."
  _mirror_server_log "${CID}" "${SERVER_LOG}"
}

launch_sglang_server() {
  local MODEL_NAME="${MODEL_NAME:?MODEL_NAME required}"
  local SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${MODEL_NAME}}"
  local MODEL_DIR="${MODEL_DIR:?MODEL_DIR required: SGLang serves from a local checkpoint mount, not the HF cache}"
  local PORT="${PORT:-30000}"
  local TP_SIZE="${TP_SIZE:-${TENSOR_PARALLEL:-8}}"
  local SGLANG_IMAGE="${SGLANG_IMAGE:?SGLANG_IMAGE required}"
  local EXTRA_ARGS="${EXTRA_ARGS:-}"
  local SERVER_LOG="${SERVER_LOG:-/tmp/sglang.log}"
  local CONTAINER_NAME="${CONTAINER_NAME:-mlperf-endpoints-sglang}"
  local SGLANG_CONTAINER_ENV="${SGLANG_CONTAINER_ENV:-}"
  local ATTN_BACKEND="${ATTN_BACKEND:-}"
  local MEM_FRACTION="${MEM_FRACTION:-}"
  local MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-}"
  local MAMBA_RATIO="${MAMBA_RATIO:-}"
  local MAMBA_RADIX_CACHE_STRATEGY="${MAMBA_RADIX_CACHE_STRATEGY:-}"
  local REASONING_PARSER="${REASONING_PARSER:-}"
  local TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
  local CUDA_GRAPH="${CUDA_GRAPH:-on}"
  local CUDA_GRAPH_DECODE="${CUDA_GRAPH_DECODE:-}"
  local CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-}"
  local TUNED_GEMM_CSV="${TUNED_GEMM_CSV:-}"
  local SGLANG_AITER_BACKEND_PATCH="${SGLANG_AITER_BACKEND_PATCH:-}"
  local SGLANG_PROFILER_DIR="${SGLANG_PROFILER_DIR:-}"

  _evict_stale_container "${CONTAINER_NAME}" "${PORT}"

  local MODEL_MOUNT="/models/${MODEL_NAME##*/}"
  local model_mount_args=(-v "${MODEL_DIR}:${MODEL_MOUNT}:ro")
  if [[ "${MODEL_DIR}" == /data/* ]]; then
    MODEL_MOUNT="${MODEL_DIR}"
    model_mount_args=()
  fi

  local client_mount_args=()
  mapfile -t client_mount_args < <(common_client_mount_args)
  local gpu_args=(--device=/dev/kfd --device=/dev/dri --group-add video --group-add render)
  if [[ "${ENGINE:-}" == sglang-cuda ]]; then
    local repo_dir="${MODEL_DIR%/snapshots/*}" f
    MODEL_MOUNT="${HOME}/.cache/sglang-flat/${repo_dir##*/}-${MODEL_DIR##*/}"
    mkdir -p "${MODEL_MOUNT}" "${HOME}/.cache/sglang-jit"
    for f in "${MODEL_DIR}"/*; do
      if [[ "${f}" == *.safetensors ]]; then
        ln -sfn "$(readlink -f "${f}")" "${MODEL_MOUNT}/${f##*/}"
      elif [[ -f "${f}" ]]; then
        cp -fL "${f}" "${MODEL_MOUNT}/"
      fi
    done
    model_mount_args=(-v "${repo_dir}:${repo_dir}:ro" -v "${MODEL_MOUNT}:${MODEL_MOUNT}:ro"
      -v "${HOME}/.cache/sglang-jit:/root/.cache/sglang")
    for f in ${SGLANG_EXTRA_MOUNTS:-}; do model_mount_args+=(-v "${f}:${f}:ro"); done
    gpu_args=(--gpus all --runtime nvidia --ulimit memlock=-1 --ulimit stack=67108864)
  fi

  local client_mount_args=()
  mapfile -t client_mount_args < <(common_client_mount_args)

  local docker_args=(
    -d --rm --name "${CONTAINER_NAME}"
    "${client_mount_args[@]}"
    "${gpu_args[@]}"
    --network=host --ipc=host
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
    --shm-size 128g
    "${model_mount_args[@]}"
    -v /data:/data
    --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}"
  )

  local common_env_args=()
  [[ "${ENGINE:-}" == sglang-cuda ]] || mapfile -t common_env_args < <(common_rocm_docker_env_args)
  docker_args+=("${common_env_args[@]}")

  if [[ -n "${SGLANG_CONTAINER_ENV}" ]]; then
    local model_env_args=()
    mapfile -t model_env_args < <(_container_env_args "${SGLANG_CONTAINER_ENV}")
    docker_args+=("${model_env_args[@]}")
  fi

  if [[ -n "${TUNED_GEMM_CSV}" ]]; then
    if [[ -f "${TUNED_GEMM_CSV}" ]]; then
      local tuned_gemm_csv_abs
      tuned_gemm_csv_abs="$(cd "$(dirname "${TUNED_GEMM_CSV}")" && pwd)/$(basename "${TUNED_GEMM_CSV}")"
      docker_args+=(-v "${tuned_gemm_csv_abs}:/sgl-workspace/aiter/aiter/configs/bf16_tuned_gemm.csv:ro")
    else
      echo "==> [sglang] warn: TUNED_GEMM_CSV='${TUNED_GEMM_CSV}' not found; serving with AITER's stock config." >&2
    fi
  fi

  if [[ -n "${SGLANG_AITER_BACKEND_PATCH}" ]]; then
    if [[ -f "${SGLANG_AITER_BACKEND_PATCH}" ]]; then
      local aiter_patch_abs
      aiter_patch_abs="$(cd "$(dirname "${SGLANG_AITER_BACKEND_PATCH}")" && pwd)/$(basename "${SGLANG_AITER_BACKEND_PATCH}")"
      docker_args+=(-v "${aiter_patch_abs}:/sgl-workspace/sglang/python/sglang/srt/layers/attention/aiter_backend.py:ro")
    else
      echo "Error: SGLANG_AITER_BACKEND_PATCH='${SGLANG_AITER_BACKEND_PATCH}' not found." >&2
      return 1
    fi
  fi

  if [[ -n "${SGLANG_PROFILER_DIR}" ]]; then
    mkdir -p "${SGLANG_PROFILER_DIR}"
    local profiler_dir_abs
    profiler_dir_abs="$(cd "${SGLANG_PROFILER_DIR}" && pwd)"
    docker_args+=(
      -v "${profiler_dir_abs}:${profiler_dir_abs}"
      -e "SGLANG_TORCH_PROFILER_DIR=${profiler_dir_abs}"
    )
    echo "==> [sglang] profiler traces -> ${profiler_dir_abs}"
  fi

  local sglang_args=(
    --trust-remote-code
    --model-path "${MODEL_MOUNT}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --tp-size "${TP_SIZE}"
    --host 0.0.0.0
    --port "${PORT}"
  )
  [[ -n "${ATTN_BACKEND}" ]] && sglang_args+=(--attention-backend "${ATTN_BACKEND}")
  [[ -n "${MEM_FRACTION}" ]] && sglang_args+=(--mem-fraction-static "${MEM_FRACTION}")
  [[ -n "${MAMBA_RATIO}" ]] && sglang_args+=(--mamba-full-memory-ratio "${MAMBA_RATIO}")
  [[ -n "${MAMBA_RADIX_CACHE_STRATEGY}" ]] && sglang_args+=(--mamba-radix-cache-strategy "${MAMBA_RADIX_CACHE_STRATEGY}")
  [[ -n "${REASONING_PARSER}" ]] && sglang_args+=(--reasoning-parser "${REASONING_PARSER}")
  [[ -n "${TOOL_CALL_PARSER}" ]] && sglang_args+=(--tool-call-parser "${TOOL_CALL_PARSER}")
  if [[ -n "${MAMBA_SSM_DTYPE}" && "${MAMBA_SSM_DTYPE}" != "default" ]]; then
    sglang_args+=(--mamba-ssm-dtype "${MAMBA_SSM_DTYPE}")
  fi
  if [[ "${CUDA_GRAPH}" != "off" ]]; then
    [[ -n "${CUDA_GRAPH_MAX_BS}" ]] && sglang_args+=(--cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS}")
    [[ -n "${CUDA_GRAPH_DECODE}" ]] && sglang_args+=(--cuda-graph-backend-decode "${CUDA_GRAPH_DECODE}")
  fi

  echo "==> [sglang] Starting ${SGLANG_IMAGE} serving ${MODEL_DIR} as '${SERVED_MODEL_NAME}' on :${PORT} (TP=${TP_SIZE})"
  echo "==> [sglang] launch args: sglang.launch_server ${sglang_args[*]} ${EXTRA_ARGS}"

  CID=$(docker run "${docker_args[@]}" \
    "${SGLANG_IMAGE}" \
    python3 -m sglang.launch_server "${sglang_args[@]}" ${EXTRA_ARGS})

  echo "${CID}" >.server.cid
  echo "==> Container ${CID} started; waiting for readiness..."
  _mirror_server_log "${CID}" "${SERVER_LOG}"
}

vllm_recipe_flag_lines() {
  if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then
    printf '%s\n' --max-model-len "${VLLM_MAX_MODEL_LEN}"
  fi
  if [[ -n "${VLLM_GPU_MEMORY_UTILIZATION:-}" ]]; then
    printf '%s\n' --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}"
  fi
  if [[ -n "${VLLM_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    printf '%s\n' --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}"
  fi
  if [[ -n "${VLLM_BLOCK_SIZE:-}" ]]; then
    printf '%s\n' --block-size "${VLLM_BLOCK_SIZE}"
  fi
  if [[ -n "${VLLM_ATTENTION_CONFIG:-}" ]]; then
    printf '%s\n' --attention-config "${VLLM_ATTENTION_CONFIG}"
  fi
  if [[ -n "${VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE:-}" ]]; then
    printf '%s\n' --max-cudagraph-capture-size "${VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE}"
  fi
  if [[ -n "${VLLM_MAX_NUM_SEQS:-}" ]]; then
    printf '%s\n' --max-num-seqs "${VLLM_MAX_NUM_SEQS}"
  fi
  if [[ -n "${VLLM_MOE_BACKEND:-}" ]]; then
    printf '%s\n' --moe-backend "${VLLM_MOE_BACKEND}"
  fi
  if [[ -n "${VLLM_TOKENIZER_MODE:-}" ]]; then
    printf '%s\n' --tokenizer-mode "${VLLM_TOKENIZER_MODE}"
  fi
  if [[ -n "${VLLM_TOOL_CALL_PARSER:-}" ]]; then
    printf '%s\n' --tool-call-parser "${VLLM_TOOL_CALL_PARSER}"
  fi
  if [[ -n "${VLLM_REASONING_PARSER:-}" ]]; then
    printf '%s\n' --reasoning-parser "${VLLM_REASONING_PARSER}"
  fi
  if [[ -n "${VLLM_SPECULATIVE_CONFIG:-}" ]]; then
    printf '%s\n' --speculative-config "${VLLM_SPECULATIVE_CONFIG}"
  fi
  if [[ -n "${VLLM_ENGRAM_CONFIG:-}" ]]; then
    printf '%s\n' --engram-config "${VLLM_ENGRAM_CONFIG}"
  fi
  if [[ -n "${VLLM_COMPILATION_CONFIG:-}" ]]; then
    printf '%s\n' --compilation-config "${VLLM_COMPILATION_CONFIG}"
  fi
  if [[ "${VLLM_LANGUAGE_MODEL_ONLY:-}" == "1" ]]; then
    printf '%s\n' --language-model-only
  fi
  if [[ "${VLLM_ENABLE_AUTO_TOOL_CHOICE:-}" == "1" ]]; then
    printf '%s\n' --enable-auto-tool-choice
  fi
  if [[ "${VLLM_NO_SWA_BOUNDED_REPLAY:-}" == "1" ]]; then
    printf '%s\n' --no-swa-bounded-replay
  fi
  if [[ "${VLLM_DISABLE_UVICORN_ACCESS_LOG:-}" == "1" ]]; then
    printf '%s\n' --disable-uvicorn-access-log
  fi
}

atom_recipe_flag_lines() {
  if [[ "${ATOM_TRUST_REMOTE_CODE:-}" == "1" ]]; then
    printf '%s\n' --trust-remote-code
  fi
  if [[ -n "${ATOM_KV_CACHE_DTYPE:-}" ]]; then
    printf '%s\n' --kv_cache_dtype "${ATOM_KV_CACHE_DTYPE}"
  fi
  if [[ -n "${ATOM_INDEX_CACHE_DTYPE:-}" ]]; then
    printf '%s\n' --index-cache-dtype "${ATOM_INDEX_CACHE_DTYPE}"
  fi
  if [[ -n "${ATOM_GPU_MEMORY_UTILIZATION:-}" ]]; then
    printf '%s\n' --gpu-memory-utilization "${ATOM_GPU_MEMORY_UTILIZATION}"
  fi
  if [[ -n "${ATOM_MAX_NUM_SEQS:-}" ]]; then
    printf '%s\n' --max-num-seqs "${ATOM_MAX_NUM_SEQS}"
  fi
  if [[ -n "${ATOM_MAX_NUM_BATCHED_TOKENS:-}" ]]; then
    printf '%s\n' --max-num-batched-tokens "${ATOM_MAX_NUM_BATCHED_TOKENS}"
  fi
  if [[ -n "${ATOM_ATTN_PREFILL_CHUNK_SIZE:-}" ]]; then
    printf '%s\n' --attn-prefill-chunk-size "${ATOM_ATTN_PREFILL_CHUNK_SIZE}"
  fi
  if [[ "${ATOM_ENABLE_PREFIX_CACHING:-}" == "1" ]]; then
    printf '%s\n' --enable_prefix_caching
  fi
  if [[ -n "${ATOM_BLOCK_SIZE:-}" ]]; then
    printf '%s\n' --block-size "${ATOM_BLOCK_SIZE}"
  fi
  if [[ -n "${ATOM_STATE_CHECKPOINT_INTERVAL_TOKENS:-}" ]]; then
    printf '%s\n' --state-checkpoint-interval-tokens "${ATOM_STATE_CHECKPOINT_INTERVAL_TOKENS}"
  fi
  if [[ -n "${ATOM_LEVEL:-}" ]]; then
    printf '%s\n' --level "${ATOM_LEVEL}"
  fi
  if [[ -n "${ATOM_CUDAGRAPH_MODE:-}" ]]; then
    printf '%s\n' --cudagraph-mode "${ATOM_CUDAGRAPH_MODE}"
  fi
  if [[ -n "${ATOM_CUDAGRAPH_CAPTURE_SIZES:-}" ]]; then
    printf '%s\n' --cudagraph-capture-sizes "${ATOM_CUDAGRAPH_CAPTURE_SIZES}"
  fi
  if [[ -n "${ATOM_SPEC_METHOD:-}" ]]; then
    printf '%s\n' --method "${ATOM_SPEC_METHOD}"
  fi
  if [[ -n "${ATOM_NUM_SPECULATIVE_TOKENS:-}" ]]; then
    printf '%s\n' --num-speculative-tokens "${ATOM_NUM_SPECULATIVE_TOKENS}"
  fi
  if [[ -n "${ATOM_SPEC_DECODE_ACCEPTANCE_LENGTH:-}" ]]; then
    printf '%s\n' --spec-decode-acceptance-length "${ATOM_SPEC_DECODE_ACCEPTANCE_LENGTH}"
  fi
  if [[ -n "${ATOM_TOOL_CALL_PARSER:-}" ]]; then
    printf '%s\n' --tool-call-parser "${ATOM_TOOL_CALL_PARSER}"
  fi
}

launch_atom_server() {
  local MODEL_NAME="${MODEL_NAME:?MODEL_NAME required}"
  local MODEL_DIR="${MODEL_DIR:-}"
  local PORT="${PORT:-8000}"
  local TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
  local HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  local ATOM_IMAGE="${ATOM_IMAGE:?ATOM_IMAGE required}"
  local ATOM_EXTRA_ARGS="${ATOM_EXTRA_ARGS:-}"
  local SERVER_LOG="${SERVER_LOG:-/tmp/atom.log}"
  local CONTAINER_NAME="${CONTAINER_NAME:-mlperf-endpoints-atom}"
  local ATOM_CONTAINER_ENV="${ATOM_CONTAINER_ENV:-}"
  local PROFILER_DIR="${PROFILER_DIR:-/tmp/atom-profiler}"

  _evict_stale_container "${CONTAINER_NAME}" "${PORT}"
  mkdir -p "${PROFILER_DIR}"

  local client_mount_args=()
  mapfile -t client_mount_args < <(common_client_mount_args)
  local group_args=()
  mapfile -t group_args < <(rocm_docker_group_args)

  local docker_args=(
    -d --rm --name "${CONTAINER_NAME}"
    "${client_mount_args[@]}"
    --device /dev/kfd --device /dev/dri
    "${group_args[@]}"
    --workdir /app/ATOM
    --security-opt seccomp=unconfined --cap-add=SYS_PTRACE
    --ipc=host --shm-size 64G
    --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}"
    -v "${PROFILER_DIR}:${PROFILER_DIR}"
    -p "${PORT}:8000"
  )
  if [[ "${SWEBENCH_VIA_CLIENT:-0}" == "1" && "${PORT}" != "8000" ]]; then
    docker_args+=(-p "127.0.0.1:8000:8000")
  fi

  local common_env_args=()
  mapfile -t common_env_args < <(common_rocm_docker_env_args)
  docker_args+=("${common_env_args[@]}")

  if [[ -n "${ATOM_DOCKER_ARGS:-}" ]]; then
    local extra_docker_args=()
    read -r -a extra_docker_args <<<"${ATOM_DOCKER_ARGS}"
    docker_args+=("${extra_docker_args[@]}")
  fi

  if [[ -n "${ATOM_CONTAINER_ENV}" ]]; then
    local model_env_args=()
    mapfile -t model_env_args < <(_container_env_args "${ATOM_CONTAINER_ENV}")
    docker_args+=("${model_env_args[@]}")
  fi

  local model_arg
  if [[ -n "${MODEL_DIR}" ]]; then
    echo "==> [atom] Starting ${ATOM_IMAGE} serving ${MODEL_DIR} as ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL})"
    docker_args+=(-v /data:/data)
    if [[ "${MODEL_DIR}" != /data && "${MODEL_DIR}" != /data/* ]]; then
      docker_args+=(-v "${MODEL_DIR}:${MODEL_DIR}:ro")
    fi
    model_arg="${MODEL_DIR}"
  else
    echo "==> [atom] Starting ${ATOM_IMAGE} serving ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL})"
    docker_args+=(-v "${HF_HOME}:/root/.cache/huggingface")
    model_arg="${MODEL_NAME}"
  fi

  local recipe_flags=()
  mapfile -t recipe_flags < <(atom_recipe_flag_lines)

  local repo_root
  repo_root="$(cd "${SCRIPT_DIR}/.." && pwd)"
  local entry_prefix=()
  if [[ -n "${ATOM_PATCHES:-}" ]]; then
    local patch_dir="${ATOM_PATCHES}"
    [[ "${patch_dir}" != /* ]] && patch_dir="${repo_root}/${patch_dir}"
    if [[ ! -d "${patch_dir}" ]]; then
      echo "error: ATOM_PATCHES directory not found: ${patch_dir}" >&2
      return 1
    fi
    docker_args+=(--entrypoint bash
      -v "${patch_dir}:/opt/atom_patches:ro"
      -v "${repo_root}/utility/servers/atom_patch_entry.sh:/opt/atom_patch_entry.sh:ro")
    entry_prefix=(/opt/atom_patch_entry.sh)
    echo "==> [atom] runtime patches from ${patch_dir}"
  fi

  if [[ -n "${ATOM_PRESTART_HOOK:-}" ]]; then
    local hooks=() hook hook_prefix=() i=0
    read -r -a hooks <<<"${ATOM_PRESTART_HOOK}"
    for hook in "${hooks[@]}"; do
      [[ "${hook}" != /* ]] && hook="${repo_root}/${hook}"
      if [[ ! -f "${hook}" ]]; then
        echo "error: ATOM_PRESTART_HOOK not found: ${hook}" >&2
        return 1
      fi
      docker_args+=(-v "${hook}:/opt/atom_prestart_hook_${i}.sh:ro")
      hook_prefix+=(/opt/atom_prestart_hook_${i}.sh)
      echo "==> [atom] prestart hook ${hook}"
      i=$((i + 1))
    done
    docker_args+=(--entrypoint bash)
    entry_prefix=("${hook_prefix[@]}" "${entry_prefix[@]}")
  fi

  echo "ATOM_EXTRA_ARGS: ${ATOM_EXTRA_ARGS:-none}"
  CID=$(docker run "${docker_args[@]}" \
    "${ATOM_IMAGE}" \
    "${entry_prefix[@]}" \
    python3 -m atom.entrypoints.openai_server \
    --model "${model_arg}" \
    --served-model-name "${MODEL_NAME}" \
    --server-port 8000 \
    -tp "${TENSOR_PARALLEL}" \
    --torch-profiler-dir "${PROFILER_DIR}" \
    "${recipe_flags[@]}" \
    ${ATOM_EXTRA_ARGS})

  echo "${CID}" >.server.cid
  echo "==> Container ${CID} started; waiting for readiness..."
  _mirror_server_log "${CID}" "${SERVER_LOG}"
}

launch_trtllm_server() {
  local MODEL_NAME="${MODEL_NAME:?MODEL_NAME required}"
  local MODEL_DIR="${MODEL_DIR:-}"
  local PORT="${PORT:-8000}"
  local TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
  local HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  local TRTLLM_IMAGE="${TRTLLM_IMAGE:?TRTLLM_IMAGE required}"
  local EXTRA_ARGS="${EXTRA_ARGS:-}"
  local SERVER_LOG="${SERVER_LOG:-/tmp/trtllm.log}"
  local CONTAINER_NAME="${CONTAINER_NAME:-mlperf-endpoints-trtllm}"

  _evict_stale_container "${CONTAINER_NAME}" "${PORT}"

  local client_mount_args=()
  mapfile -t client_mount_args < <(common_client_mount_args)

  local docker_args=(
    -d --rm --name "${CONTAINER_NAME}"
    "${client_mount_args[@]}"
    --gpus all --runtime nvidia
    --ipc=host --shm-size 16G
    --env "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}"
    -p "${PORT}:8000"
  )

  local serve_model serve_args=()
  if [[ -n "${MODEL_DIR}" ]]; then
    echo "==> [trtllm] Starting ${TRTLLM_IMAGE} serving ${MODEL_DIR} as ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL})"
    docker_args+=(-v /data:/data)
    serve_model="${MODEL_DIR}"
    serve_args=(--served_model_name "${MODEL_NAME}")
  else
    echo "==> [trtllm] Starting ${TRTLLM_IMAGE} serving ${MODEL_NAME} on :${PORT} (TP=${TENSOR_PARALLEL})"
    docker_args+=(-v "${HF_HOME}:/root/.cache/huggingface")
    serve_model="${MODEL_NAME}"
  fi

  CID=$(docker run "${docker_args[@]}" \
    "${TRTLLM_IMAGE}" \
    trtllm-serve "${serve_model}" \
    --host 0.0.0.0 \
    --port 8000 \
    --tp_size "${TENSOR_PARALLEL}" \
    "${serve_args[@]}" \
    ${EXTRA_ARGS})

  echo "${CID}" >.server.cid
  echo "==> Container ${CID} started; waiting for readiness..."
  _mirror_server_log "${CID}" "${SERVER_LOG}"
}

_mirror_server_log() {
  local cid="$1" server_log="$2"
  if ! : >"${server_log}" 2>/dev/null; then
    sudo rm -f "${server_log}" 2>/dev/null || true
    : >"${server_log}" 2>/dev/null || true
  fi
  if [[ -w "${server_log}" ]]; then
    docker logs -f "${cid}" >"${server_log}" 2>&1 &
    echo "==> Mirroring server log to ${server_log}"
  else
    echo "==> warn: ${server_log} is not writable; skipping server-log mirror" >&2
  fi
}

launch_server() {
  local framework="${FRAMEWORK:-${actual_framework:-}}"
  case "${framework}" in
    vllm|vllm-rocm)
      VLLM_IMAGE="${VLLM_IMAGE:-${image:?image required (from master_config_parser.sh)}}" \
        launch_vllm_server
      ;;
    sglang|sglang-rocm)
      SGLANG_IMAGE="${SGLANG_IMAGE:-${image:?image required (from master_config_parser.sh)}}" \
        launch_sglang_server
      ;;
    atom)
      ATOM_IMAGE="${ATOM_IMAGE:-${image:?image required (from master_config_parser.sh)}}" \
        launch_atom_server
      ;;
    trtllm)
      TRTLLM_IMAGE="${TRTLLM_IMAGE:-${image:?image required (from master_config_parser.sh)}}" \
        launch_trtllm_server
      ;;
    *)
      echo "Error: launch_server: unknown or missing FRAMEWORK '${framework}' (expected vllm|sglang|atom|trtllm)" >&2
      return 1
      ;;
  esac
}

wait_for_server_ready() {
  set +x
  local port=""
  local server_log=""
  local server_pid=""
  local sleep_interval=5
  local max_tries=360

  while [[ $# -gt 0 ]]; do
    case $1 in
      --port) port="$2"; shift 2 ;;
      --server-log) server_log="$2"; shift 2 ;;
      --server-pid) server_pid="$2"; shift 2 ;;
      --sleep-interval) sleep_interval="$2"; shift 2 ;;
      --max-tries) max_tries="$2"; shift 2 ;;
      *) echo "Unknown parameter: $1"; return 1 ;;
    esac
  done

  if [[ -z "${port}" ]]; then echo "Error: --port is required"; return 1; fi
  if [[ -z "${server_log}" ]]; then echo "Error: --server-log is required"; return 1; fi
  if [[ -z "${server_pid}" ]]; then echo "Error: --server-pid is required"; return 1; fi

  _is_alive() {
    if docker inspect -f '{{.State.Running}}' "${server_pid}" 2>/dev/null | grep -q true; then
      return 0
    fi
    kill -0 "${server_pid}" 2>/dev/null
  }

  tail -f "${server_log}" &
  local TAIL_PID=$!
  local tries=0
  until curl --output /dev/null --silent --fail "http://0.0.0.0:${port}/health"; do
    if ! _is_alive; then
      kill "${TAIL_PID}" 2>/dev/null
      _report_dead_container "${server_pid}" "${server_log}" "Container exited before becoming ready"
      exit 1
    fi
    tries=$((tries + 1))
    if (( tries >= max_tries )); then
      kill "${TAIL_PID}" 2>/dev/null
      _report_dead_container "${server_pid}" "${server_log}" "Server did not become ready within $((max_tries * sleep_interval))s"
      exit 1
    fi
    sleep "${sleep_interval}"
  done
  kill "${TAIL_PID}" 2>/dev/null
}

run_benchmark_serving() {
  set +x
  local model="" port="" backend="" input_len="" output_len=""
  local random_range_ratio="" num_prompts="" max_concurrency=""
  local result_filename="" result_dir="" do_profile=""

  while [[ $# -gt 0 ]]; do
    case $1 in
      --model) model="$2"; shift 2 ;;
      --port) port="$2"; shift 2 ;;
      --backend) backend="$2"; shift 2 ;;
      --input-len) input_len="$2"; shift 2 ;;
      --output-len) output_len="$2"; shift 2 ;;
      --random-range-ratio) random_range_ratio="$2"; shift 2 ;;
      --num-prompts) num_prompts="$2"; shift 2 ;;
      --max-concurrency) max_concurrency="$2"; shift 2 ;;
      --result-filename) result_filename="$2"; shift 2 ;;
      --result-dir) result_dir="$2"; shift 2 ;;
      --profile) do_profile="--profile"; shift 1 ;;
      *) echo "Unknown parameter: $1"; return 1 ;;
    esac
  done

  for pair in "model:${model}" "port:${port}" "backend:${backend}" \
    "input_len:${input_len}" "output_len:${output_len}" \
    "random_range_ratio:${random_range_ratio}" "num_prompts:${num_prompts}" \
    "max_concurrency:${max_concurrency}" "result_filename:${result_filename}" \
    "result_dir:${result_dir}"; do
    local name="${pair%%:*}" val="${pair#*:}"
    if [[ -z "${val}" ]]; then
      echo "Error: --${name//_/-} is required"
      return 1
    fi
  done

  set -x
  if [[ "${FRAMEWORK:-${backend}}" == "atom" ]]; then
    python -m atom.benchmarks.benchmark_serving \
      --model "${model}" --backend vllm --base-url "http://localhost:${port}" \
      --dataset-name random --random-input-len "${input_len}" \
      --random-output-len "${output_len}" --random-range-ratio "${random_range_ratio}" \
      --num-prompts "${num_prompts}" --max-concurrency "${max_concurrency}" \
      --request-rate inf --ignore-eos --save-result \
      --percentile-metrics 'ttft,tpot,itl,e2el' \
      --result-dir "${result_dir}" --result-filename "${result_filename}.json" \
      ${do_profile}
  elif [[ "${backend}" == "vllm" ]]; then
    vllm bench serve --port "${port}" --model "${model}" --dataset-name random \
      --random-input-len "${input_len}" --random-output-len "${output_len}" \
      --max-concurrency "${max_concurrency}" --num-prompts "${num_prompts}" \
      --percentile-metrics ttft,tpot --ignore-eos \
      --result-filename "${result_filename}.json" --result-dir "${result_dir}" \
      --save-result ${do_profile}
  else
    python3 "$(dirname "${BASH_SOURCE[0]}")/../utility/bench_serving/benchmark_serving.py" \
      --model "${model}" --backend "${backend}" --base-url "http://0.0.0.0:${port}" \
      --dataset-name random --random-input-len "${input_len}" \
      --random-output-len "${output_len}" --random-range-ratio "${random_range_ratio}" \
      --num-prompts "${num_prompts}" --max-concurrency "${max_concurrency}" \
      --request-rate inf --ignore-eos --save-result \
      --percentile-metrics 'ttft,tpot,itl,e2el' \
      --result-dir "${result_dir}" --result-filename "${result_filename}.json" \
      ${do_profile}
  fi
  set +x
}
