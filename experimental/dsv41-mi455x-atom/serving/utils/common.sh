#!/usr/bin/env bash

export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-2}"

export HSA_NO_SCRATCH_RECLAIM="${HSA_NO_SCRATCH_RECLAIM:-1}"

export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"

common_rocm_env_kv() {
  cat <<EOF
GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES}
HSA_NO_SCRATCH_RECLAIM=${HSA_NO_SCRATCH_RECLAIM}
HIP_FORCE_DEV_KERNARG=${HIP_FORCE_DEV_KERNARG}
EOF
}

common_rocm_docker_env_args() {
  local kv
  while IFS= read -r kv; do
    [[ -z "${kv}" ]] && continue
    printf -- '-e\n%s\n' "${kv}"
  done < <(common_rocm_env_kv)
}

rocm_docker_group_args() {
  local g ent gid
  for g in video render; do
    ent="$(getent group "${g}" 2>/dev/null || true)"
    if [[ -n "${ent}" ]]; then
      gid="${ent#*:}"; gid="${gid#*:}"; gid="${gid%%:*}"
      printf -- '--group-add\n%s\n' "${gid}"
    else
      echo "==> warn: host group '${g}' missing; skipping --group-add ${g}" >&2
    fi
  done
}

common_client_mount_args() {
  local p
  for p in ${CLIENT_MOUNT_PATHS:-}; do
    [[ -d "${p}" ]] || continue
    printf -- '-v\n%s:%s\n' "${p}" "${p}"
  done
}
