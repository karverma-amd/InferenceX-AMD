#!/usr/bin/env bash
set -uo pipefail

REAP_ORPHANS="${REAP_ORPHANS:-1}"
ALLOW_GPU_RESET="${ALLOW_GPU_RESET:-0}"
RESIDUAL_VRAM_MB="${RESIDUAL_VRAM_MB:-1024}"
PREFLIGHT_STRICT="${PREFLIGHT_STRICT:-0}"

SMI=""
for c in rocm-smi amd-smi; do
  if command -v "$c" >/dev/null 2>&1; then SMI="$c"; break; fi
done

if [[ -z "${SMI}" ]]; then
  echo "==> [preflight] warn: neither rocm-smi nor amd-smi found on PATH; skipping GPU pre-flight" >&2
  exit 0
fi

echo "==> [preflight] GPU pre-flight using ${SMI}"

if [[ "${REAP_ORPHANS}" == "1" ]]; then
  pids=""
  if command -v fuser >/dev/null 2>&1; then
    pids="$(fuser /dev/kfd 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' || true)"
  fi
  vllm_pids="$(pgrep -f 'VLLM::|EngineCore|vllm\.entrypoints|vllm\.engine' 2>/dev/null || true)"
  pids="$(printf '%s\n%s\n' "${pids}" "${vllm_pids}" | grep -E '^[0-9]+$' | sort -u || true)"
  pids="$(echo "${pids}" | grep -vx "$$" || true)"

  if [[ -n "${pids}" ]]; then
    echo "==> [preflight] reaping orphaned GPU process(es): ${pids//$'\n'/ }"
    kill -TERM ${pids} 2>/dev/null || true
    sleep 5
    still="$(echo "${pids}" | while read -r p; do [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null && echo "$p"; done)"
    if [[ -n "${still}" ]]; then
      echo "==> [preflight] force-killing stubborn process(es): ${still//$'\n'/ }"
      kill -KILL ${still} 2>/dev/null || true
      sleep 3
    fi
  else
    echo "==> [preflight] no orphaned GPU processes found"
  fi
fi

if [[ "${SMI}" == "rocm-smi" ]]; then
  smi_out="$(rocm-smi --showproductname 2>&1)"; smi_rc=$?
else
  smi_out="$(amd-smi list 2>&1)"; smi_rc=$?
fi
if [[ ${smi_rc} -ne 0 ]]; then
  echo "==> [preflight] ERROR: ${SMI} could not enumerate the GPUs (rc=${smi_rc}):" >&2
  echo "${smi_out}" | sed 's/^/    /' >&2
  echo "==> [preflight] The GPU/driver state is wedged. A host reset is required:" >&2
  echo "    sudo systemctl restart amdgpu  (or reboot the node), then re-run." >&2
  exit 1
fi

leaked=0
if [[ "${SMI}" == "rocm-smi" ]]; then
  while IFS= read -r line; do
    dev="$(echo "${line}" | grep -oE 'GPU\[[0-9]+\]' | grep -oE '[0-9]+' | head -1)"
    used_b="$(echo "${line}" | grep -oE '[0-9]+$')"
    [[ -z "${dev}" || -z "${used_b}" ]] && continue
    used_mb=$(( used_b / 1024 / 1024 ))
    if (( used_mb > RESIDUAL_VRAM_MB )); then
      echo "==> [preflight] warn: GPU ${dev} still has ${used_mb} MB VRAM in use after reaping" >&2
      leaked=1
      if [[ "${ALLOW_GPU_RESET}" == "1" ]]; then
        echo "==> [preflight] resetting GPU ${dev} (ALLOW_GPU_RESET=1)"
        rocm-smi --gpureset -d "${dev}" 2>&1 | sed 's/^/    /' || true
      fi
    fi
  done < <(rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'Used Memory \(B\)')
fi

if [[ "${leaked}" == "1" ]]; then
  echo "==> [preflight] warn: leaked VRAM detected with no owning process." >&2
  echo "    Re-run with ALLOW_GPU_RESET=1 to reset, or reboot the node if it persists." >&2
  if [[ "${PREFLIGHT_STRICT}" == "1" ]]; then
    echo "==> [preflight] ERROR: PREFLIGHT_STRICT=1 and VRAM is still leaked; aborting." >&2
    exit 1
  fi
else
  echo "==> [preflight] GPUs are clean and reachable."
fi

exit 0
