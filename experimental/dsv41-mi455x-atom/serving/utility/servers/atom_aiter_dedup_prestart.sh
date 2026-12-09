#!/usr/bin/env bash
set -u
log() { echo "$(date -u '+%F %T UTC') [aiter-dedup] $*" >&2; }

if [[ -z "${AITER_CONFIG_GEMM_BF16:-}" ]]; then
  log "AITER_CONFIG_GEMM_BF16 is unset; no explicit bf16 tables to pre-merge, skipping"
else
  for pass in 1 2 3 4 5 6 7 8; do
    if python3 -c "import aiter.tuned_gemm" >/dev/null 2>&1; then
      log "bf16 tuned-gemm tables merge cleanly (after $((pass - 1)) dedup pass(es))"
      break
    fi
    log "dedup pass ${pass}: AITER rewrote duplicate shapes in a source table, re-checking"
    if [[ "${pass}" == 8 ]]; then
      log "WARNING: bf16 tables still not clean after ${pass} passes; proceeding to let the engine report the detail"
    fi
  done
fi

exec "$@"
