#!/usr/bin/env bash
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E_ROOT="$(cd "${HERE}/../../inferencex-e2e" && pwd)"
source "${E2E_ROOT}/benchmarks/check_env.sh"

check_env_vars SA_CONC_LIST SA_RESULTS_ROOT SA_PERSIST_DIR SA_MIN_ROOT_FREE_GB SA_MIN_RESULTS_FREE_GB SA_MAX_RETRIES

HUGEPAGES_PER_NODE=32800

free_gb() {
    df -BG --output=avail "$1" | tail -1 | tr -dc '0-9'
}

preflight_space() {
    local conc="$1"
    local results_free root_free
    results_free="$(free_gb "${SA_RESULTS_ROOT}")"
    root_free="$(free_gb "${SA_PERSIST_DIR}")"
    echo "==> C${conc} preflight: results_free=${results_free}G persist_free=${root_free}G" |
        tee -a "${SWEEP_LOG}"
    if [[ "${results_free}" -lt "${SA_MIN_RESULTS_FREE_GB}" ]]; then
        echo "ABORT: results fs below ${SA_MIN_RESULTS_FREE_GB}G free" | tee -a "${SWEEP_LOG}"
        exit 1
    fi
    if [[ "${root_free}" -lt "${SA_MIN_ROOT_FREE_GB}" ]]; then
        echo "ABORT: persist fs below ${SA_MIN_ROOT_FREE_GB}G free" | tee -a "${SWEEP_LOG}"
        exit 1
    fi
}

persist_point() {
    local conc="$1"
    local src="${SA_RESULTS_ROOT}/c${conc}"
    local dst="${SA_PERSIST_DIR}/c${conc}"
    mkdir -p "${dst}/aiperf_artifacts"
    cp -f "${src}"/*.log "${src}"/*.json "${dst}/" 2>/dev/null || true
    cp -f "${src}"/results/benchmark.log "${src}"/results/benchmark_command.txt "${dst}/" 2>/dev/null || true
    local art="${src}/results/aiperf_artifacts"
    cp -f "${art}/profile_export_aiperf.json" "${art}/profile_export_aiperf.csv" \
        "${art}/profile_export_console.txt" "${art}/server_metrics_export.csv" \
        "${dst}/aiperf_artifacts/" 2>/dev/null || true
    for big in server_metrics_export.json profile_export.jsonl \
        profile_export_aiperf_timeslices.json profile_export_aiperf_timeslices.csv; do
        [[ -f "${art}/${big}" ]] && gzip -c "${art}/${big}" > "${dst}/aiperf_artifacts/${big}.gz"
    done
    echo "==> C${conc} logs persisted to ${dst}" | tee -a "${SWEEP_LOG}"
}

reserve_hugepages() {
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    for node in 0 1; do
        echo "${HUGEPAGES_PER_NODE}" |
            sudo tee "/sys/devices/system/node/node${node}/hugepages/hugepages-2048kB/nr_hugepages" >/dev/null
    done
    grep HugePages_Free /proc/meminfo
}

release_hugepages() {
    for node in 0 1; do
        echo 0 | sudo tee "/sys/devices/system/node/node${node}/hugepages/hugepages-2048kB/nr_hugepages" >/dev/null
    done
}

mkdir -p "${SA_RESULTS_ROOT}" "${SA_PERSIST_DIR}"
SWEEP_LOG="${SA_PERSIST_DIR}/sweep.log"
echo "==> sweep start $(date -u) conc='${SA_CONC_LIST}'" | tee -a "${SWEEP_LOG}"
point_done() {
    ls "${SA_PERSIST_DIR}/c${1}"/*_conc${1}.json >/dev/null 2>&1
}

for conc in ${SA_CONC_LIST}; do
    if point_done "${conc}"; then
        echo "==> C${conc} already complete, skipping $(date -u)" | tee -a "${SWEEP_LOG}"
        continue
    fi
    attempt=1
    rc=1
    while [[ "${attempt}" -le "${SA_MAX_RETRIES}" ]]; do
        preflight_space "${conc}"
        echo "==> C${conc} attempt ${attempt}/${SA_MAX_RETRIES} $(date -u)" | tee -a "${SWEEP_LOG}"
        if [[ "${conc}" == 256 ]]; then
            reserve_hugepages
        fi
        rc=0
        CONC="${conc}" bash "${HERE}/run_point.sh" 2>&1 | tee -a "${SWEEP_LOG}"
        rc="${PIPESTATUS[0]}"
        if [[ "${conc}" == 256 ]]; then
            release_hugepages
        fi
        persist_point "${conc}"
        if [[ "${rc}" -eq 0 ]] && point_done "${conc}"; then
            break
        fi
        echo "==> C${conc} attempt ${attempt} failed rc=${rc}, retrying $(date -u)" | tee -a "${SWEEP_LOG}"
        attempt=$((attempt + 1))
        sleep 15
    done
    echo "==> C${conc} exit ${rc} $(date -u)" | tee -a "${SWEEP_LOG}" |
        tee -a "${SA_PERSIST_DIR}/sweep_status.txt"
done
echo "==> sweep done $(date -u)" | tee -a "${SWEEP_LOG}"
