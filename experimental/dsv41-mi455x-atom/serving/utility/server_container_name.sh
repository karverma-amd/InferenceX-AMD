#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?model key required}"
HARDWARE="${2:?hardware key required}"
FRAMEWORK="${3:-}"
CONCURRENCY="${4:-1}"

SERVER_ENV=""
if [[ -n "${FRAMEWORK}" && -f "configs/${MODEL}/${HARDWARE}/${FRAMEWORK}/server_C${CONCURRENCY}.env" ]]; then
  SERVER_ENV="configs/${MODEL}/${HARDWARE}/${FRAMEWORK}/server_C${CONCURRENCY}.env"
elif [[ -n "${FRAMEWORK}" && -f "configs/${MODEL}/${HARDWARE}/${FRAMEWORK}/server.env" ]]; then
  SERVER_ENV="configs/${MODEL}/${HARDWARE}/${FRAMEWORK}/server.env"
elif [[ -f "configs/${MODEL}/${HARDWARE}/server.env" ]]; then
  SERVER_ENV="configs/${MODEL}/${HARDWARE}/server.env"
else
  exit 0
fi

(
  set -a
  source "${SERVER_ENV}" >&2
  set +a
  if [[ -z "${CONTAINER_NAME:-}" ]]; then
    case "${ENGINE:-}" in
      vllm-rocm)   CONTAINER_NAME="mlperf-endpoints-vllm" ;;
      sglang-rocm) CONTAINER_NAME="mlperf-endpoints-sglang" ;;
      atom)        CONTAINER_NAME="mlperf-endpoints-atom" ;;
      trtllm)      CONTAINER_NAME="mlperf-endpoints-trtllm" ;;
    esac
  fi
  printf '%s' "${CONTAINER_NAME:-}"
)
