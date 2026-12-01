#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0.

NCCL_DEFAULT_LIB="${NCCL_DEFAULT_LIB:-nccl/nccl-2.32.3-cta-with-pause/build/lib/libnccl.so.2}"
# shellcheck source=../offload_study_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../offload_study_common.sh" "$@"

NCCL_LIB="${NCCL_LIB:-${REPO_ROOT}/${NCCL_DEFAULT_LIB}}"
NCCL_BUILD=static-pause
NCCL_CHECKED=""
NCCL_PRELOAD_SUFFIX=""
STUDY_CONTEXT_PARALLEL=1

# Replace any NCCL selected by nccl_use and preserve other preloaded libraries.
IFS=': ' read -r -a inherited_preloads <<< "${LD_PRELOAD:-}"
for lib in ${inherited_preloads[@]+"${inherited_preloads[@]}"}; do
    case "${lib##*/}" in
        ''|libnccl.so|libnccl.so.*) ;;
        *) NCCL_PRELOAD_SUFFIX+=":${lib}" ;;
    esac
done

prepare_case() {
    local check_key="${NCCL_BUILD}:${nccl_lib}"
    if [[ "${NCCL_CHECKED}" != "${check_key}" ]]; then
        local version pause_knob
        case "${NCCL_BUILD}" in
            stock) version='2\.32\.3'; pause_knob="";;
            adaptive-pause) version='2\.32\.3-adaptive-pause'; pause_knob=SYM_AG_STMC_RS_PAUSE_CYCLES;;
            static-pause) version='2\.32\.3-(cta-)?pause'; pause_knob=SYM_AG_STMC_PAUSE_CYCLES;;
        esac
        [[ -f "${nccl_lib}" && -r "${nccl_lib}" ]] || fail "NCCL library is missing or unreadable: ${nccl_lib}"
        grep -aEq "NCCL version ${version}\\+cuda" "${nccl_lib}" ||
            fail "Expected NCCL 2.32.3 (${NCCL_BUILD}) at ${nccl_lib}"
        if [[ -n "${pause_knob}" ]] && ! grep -aFq "${pause_knob}" "${nccl_lib}"; then
            fail "The NCCL build does not expose ${pause_knob}"
        fi

        # A bundled NCCL in the PyTorch wheel can be loaded alongside LD_PRELOAD.
        (
            cd "${REPO_ROOT}"
            LD_PRELOAD="${nccl_preload}" uv run --no-sync python - "${nccl_lib}" <<'PY'
import os
import sys

import torch  # Loads the NCCL dependencies of libtorch_cuda.

expected = os.path.realpath(sys.argv[1])
with open("/proc/self/maps") as maps:
    libraries = {line.split(None, 5)[-1].strip() for line in maps}
loaded = sorted({os.path.realpath(path) for path in libraries if os.path.basename(path).startswith("libnccl.so")})
if loaded != [expected]:
    sys.exit(f"Expected only {expected} for torch {torch.__version__}, but found {loaded}")
PY
        )
        NCCL_CHECKED="${check_key}"
    fi
    LAUNCHER=(env "LD_PRELOAD=${nccl_preload}" "${LAUNCHER[@]}")
}

# Run with the caller's launcher_env and the selected NCCL build.
run_case_on_nccl() {
    local nccl_lib="${NCCL_LIB}"
    [[ "${nccl_lib}" == /* ]] || nccl_lib="${PWD}/${nccl_lib}"
    local nccl_preload="${nccl_lib}${NCCL_PRELOAD_SUFFIX}"
    printf 'NCCL case %s:' "$2" >&2
    printf ' %q' "${launcher_env[@]}" "LD_PRELOAD=${nccl_preload}" >&2
    printf '\n' >&2
    local LAUNCHER=("${launcher_env[@]}" "${BENCHMARK_DIR}/run_pretrain_fsdp3.sh")
    run_case "$@"
}

# run_nccl_case NAME PRIORITY PAUSE [launcher flags...]
run_nccl_case() {
    local name="$1" priority="$2" pause="$3"
    shift 3
    local groups='[]'
    if [[ "${priority}" == high ]]; then groups='[dp_cp,ep_dp]'; fi
    local launcher_env=(env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_SYM_KERNEL
        NCCL_NVLS_ENABLE=1 NCCL_COMM_SPLIT_SHARE_RESOURCES=0
        "NCCL_SYM_AG_STMC_PAUSE_CYCLES=${pause}" NCCL_SYM_AG_ST_PAUSE_CYCLES=0)
    if [[ " $* " == *" --symmetric "* ]]; then
        launcher_env+=(
            NCCL_SYM_TMA_ENABLE=0 NCCL_SYM_CE_THRESHOLD=9223372036854775807
        )
    fi
    if [[ "${NCCL_BUILD}" != static-pause ]]; then
        launcher_env+=(NCCL_WIN_ENABLE=1)
    fi
    if (( STUDY_NNODES > 1 )); then
        launcher_env+=(NCCL_MNNVL_ENABLE=1)
    fi
    if [[ "${NCCL_BUILD}" == adaptive-pause ]]; then
        launcher_env+=(NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=-1 NCCL_SYM_AG_STMC_PAUSE_POLL_CHUNKS=4)
    fi
    run_case_on_nccl 27b "${name}" 3 on 1 "${STUDY_CONTEXT_PARALLEL}" 1 \
        --override "dist.high_priority_stream_groups=${groups}" "$@"
}

# CP=1 and PP=1 give each FSDP group one rank from every TP group.
run_qos_cases() {
    local tp="$1"
    shift
    local dp=$((STUDY_GPUS / tp))
    (( dp >= 3 )) || fail "Symmetric multimem requires at least three FSDP ranks (TP=${tp}, FSDP group size=${dp})"
    STUDY_NNODES=$((STUDY_GPUS / STUDY_GPUS_PER_NODE))
    STUDY_GBS=$((4 * dp))
    local NCCL_BUILD=stock
    local args=(--grad-comm-dtype bf16 --override comm_overlap.tp_comm_overlap=false "$@")
    local nccl_env=(env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_SYM_KERNEL -u NCCL_CTA_POLICY
        NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_TMA_ENABLE=0 NCCL_SYM_CE_THRESHOLD=9223372036854775807
        NCCL_COMM_SPLIT_SHARE_RESOURCES=0)
    local port="${MASTER_PORT:-29501}" port_stride=$((STUDY_NNODES > 1))
    if (( STUDY_NNODES > 1 )); then
        local master_addr="${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}"
        STUDY_NODE_RANK="${NODE_RANK:-${RANK:-}}"
        if [[ "${DRY_RUN}" == true || "${PRINT_CASE_DIRS}" == true ]]; then
            master_addr="${master_addr:-127.0.0.1}"
            STUDY_NODE_RANK="${STUDY_NODE_RANK:-0}"
        fi
        [[ "${STUDY_NODE_RANK}" =~ ^(0|[1-9][0-9]?)$ ]] && (( STUDY_NODE_RANK < STUDY_NNODES )) ||
            fail "Set NODE_RANK or RANK to a node index from 0 to $((STUDY_NNODES - 1))"
        [[ -n "${master_addr}" ]] || fail "Set MASTER_ADDR or DLC_MASTER_ADDR for a multi-node QoS run"
        args+=(--master-addr "${master_addr}")
        nccl_env+=(NCCL_MNNVL_ENABLE=1)
    fi
    [[ "${port}" =~ ^[1-9][0-9]{0,4}$ ]] && (( port + 2 * port_stride <= 65535 )) ||
        fail "MASTER_PORT must be between 1 and $((65535 - 2 * port_stride))"

    local variant launcher_env case_args
    for variant in ring symmetric-ldst symmetric-multimem-ldst; do
        launcher_env=("${nccl_env[@]}")
        case_args=("${args[@]}" --master-port "${port}")
        case "${variant}" in
            ring) launcher_env+=('NCCL_ALGO=AllGather:Ring;ReduceScatter:Ring');;
            symmetric-ldst) case_args+=(--symmetric --symmetric-ldst);;
            symmetric-multimem-ldst) case_args+=(--symmetric --multimem);;
        esac
        run_case_on_nccl "${MODELS[0]}" "${variant}" 3 off "${tp}" 1 1 "${case_args[@]}"
        if (( STUDY_NNODES > 1 && FAILED != 0 )); then return 1; fi
        port=$((port + port_stride))
    done
    (( FAILED == 0 ))
}
