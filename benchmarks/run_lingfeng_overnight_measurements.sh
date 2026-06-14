#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build-release}"
CORE="${CORE:-1}"
STEP="${STEP:-64}"
START="${START:-64}"
JOBS="${JOBS:-4}"
USE_SUDO="${USE_SUDO:-1}"
APPEND="${APPEND:-0}"
ELEVATED="${ELEVATED:-0}"
ORIGINAL_UID="${ORIGINAL_UID:-$(id -u)}"
ORIGINAL_GID="${ORIGINAL_GID:-$(id -g)}"

SPBP_OUT="${SPBP_OUT:-plots/bp_sp_lingfeng_measurements.txt}"
TC_OUT="${TC_OUT:-plots/tc_lingfeng_measurements.txt}"

SPBP_FIRST_END="${SPBP_FIRST_END:-2176}"
TC_FIRST_END="${TC_FIRST_END:-4096}"
SPBP_SECOND_END="${SPBP_SECOND_END:-4096}"
TC_SECOND_END="${TC_SECOND_END:-8192}"

SPBP_FIRST_START="${SPBP_FIRST_START:-${START}}"
TC_FIRST_START="${TC_FIRST_START:-${START}}"
SPBP_SECOND_START="${SPBP_SECOND_START:-$((SPBP_FIRST_END + STEP))}"
TC_SECOND_START="${TC_SECOND_START:-$((TC_FIRST_END + STEP))}"

SPBP_FILTER="${SPBP_FILTER:-^fw_(sp|bp)_}"
TC_FILTER="${TC_FILTER:-^fw_tc_}"

if (( STEP <= 0 )); then
    echo "STEP must be positive" >&2
    exit 1
fi

if [[ "${ELEVATED}" != "1" ]]; then
    mkdir -p "$(dirname "${SPBP_OUT}")" "$(dirname "${TC_OUT}")"

    if [[ "${APPEND}" == "0" ]]; then
        : > "${SPBP_OUT}"
        : > "${TC_OUT}"
    else
        touch "${SPBP_OUT}" "${TC_OUT}"
    fi

    cmake --build "${BUILD_DIR}" --target fw -j "${JOBS}"
fi

if [[ "${USE_SUDO}" != "0" && "$(id -u)" != "0" ]]; then
    sudo -v
    exec sudo env \
        BUILD_DIR="${BUILD_DIR}" \
        CORE="${CORE}" \
        STEP="${STEP}" \
        START="${START}" \
        JOBS="${JOBS}" \
        USE_SUDO="${USE_SUDO}" \
        APPEND="${APPEND}" \
        ELEVATED=1 \
        ORIGINAL_UID="${ORIGINAL_UID}" \
        ORIGINAL_GID="${ORIGINAL_GID}" \
        SPBP_OUT="${SPBP_OUT}" \
        TC_OUT="${TC_OUT}" \
        SPBP_FIRST_START="${SPBP_FIRST_START}" \
        TC_FIRST_START="${TC_FIRST_START}" \
        SPBP_SECOND_START="${SPBP_SECOND_START}" \
        TC_SECOND_START="${TC_SECOND_START}" \
        SPBP_FIRST_END="${SPBP_FIRST_END}" \
        TC_FIRST_END="${TC_FIRST_END}" \
        SPBP_SECOND_END="${SPBP_SECOND_END}" \
        TC_SECOND_END="${TC_SECOND_END}" \
        SPBP_FILTER="${SPBP_FILTER}" \
        TC_FILTER="${TC_FILTER}" \
        "$0" "$@"
fi

cleanup() {
    if [[ "${USE_SUDO}" != "0" && "$(id -u)" == "0" ]]; then
        chown "${ORIGINAL_UID}:${ORIGINAL_GID}" "${SPBP_OUT}" "${TC_OUT}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

run_range() {
    local label="$1"
    local filter="$2"
    local first="$3"
    local last="$4"
    local output="$5"

    if (( first > last )); then
        echo "[$(date '+%F %T')] skip ${label}: empty range ${first}..${last}" >&2
        return
    fi

    echo "[$(date '+%F %T')] start ${label}: ${first}..${last}, step ${STEP}" >&2
    for ((n = first; n <= last; n += STEP)); do
        echo "[$(date '+%F %T')] ${label} n=${n}" >&2
        taskset -c "${CORE}" "./${BUILD_DIR}/fw" -n "${n}" -f "${filter}" >> "${output}"
    done
    echo "[$(date '+%F %T')] done ${label}" >&2
}

run_range "SP/BP phase 1" "${SPBP_FILTER}" "${SPBP_FIRST_START}" "${SPBP_FIRST_END}" "${SPBP_OUT}"
run_range "TC phase 1" "${TC_FILTER}" "${TC_FIRST_START}" "${TC_FIRST_END}" "${TC_OUT}"
run_range "SP/BP phase 2" "${SPBP_FILTER}" "${SPBP_SECOND_START}" "${SPBP_SECOND_END}" "${SPBP_OUT}"
run_range "TC phase 2" "${TC_FILTER}" "${TC_SECOND_START}" "${TC_SECOND_END}" "${TC_OUT}"
