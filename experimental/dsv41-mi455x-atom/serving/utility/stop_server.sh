#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
DOCKER_TIMEOUT="${DOCKER_TIMEOUT:-60}"
d() { timeout "${DOCKER_TIMEOUT}" docker "$@"; }

if [[ -f .server.cid ]]; then
  CID=$(cat .server.cid)
  echo "==> Stopping container ${CID}"
  d stop -t 10 "${CID}" >/dev/null 2>&1 || d kill "${CID}" >/dev/null 2>&1 || true
  rm -f .server.cid
fi

for name in mlperf-endpoints-vllm mlperf-endpoints-trtllm; do
  d rm -f "${name}" >/dev/null 2>&1 || true
done

stale=$(d ps -aq --filter "publish=${PORT}" 2>/dev/null || true)
if [[ -n "${stale}" ]]; then
  echo "==> Evicting container(s) still on :${PORT}: ${stale//$'\n'/ }"
  d rm -f ${stale} >/dev/null 2>&1 || true
fi

if [[ "${REAP_ORPHANS:-1}" == "1" ]]; then
  orphans="$(pgrep -f 'VLLM::|EngineCore|vllm\.entrypoints|vllm\.engine' 2>/dev/null || true)"
  if [[ -n "${orphans}" ]]; then
    echo "==> Reaping leftover vLLM GPU process(es): ${orphans//$'\n'/ }"
    kill -TERM ${orphans} 2>/dev/null || true
    sleep 3
    kill -KILL ${orphans} 2>/dev/null || true
  fi
fi

echo "==> Server teardown complete."
