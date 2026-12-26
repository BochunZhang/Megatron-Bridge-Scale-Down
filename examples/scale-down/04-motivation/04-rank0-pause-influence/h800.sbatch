#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a fresh job directory with bridge/ and mcore/ worktrees, sources.txt
# and the checksums of the independently built V5 SDK. See README.md.
set -eo pipefail
umask 077
phase=${2:?Expected build, profile or profile-margin1}
variants=(gemm gemm_more_wave gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
options=(--gpu 8)
sync_only=false
for ((i=3; i<=$#; i++)); do
    [[ $phase != build ]] || exit 2
    case ${!i} in
        --sync-only) sync_only=true; options+=(--sync-only) ;;
        --base-pause|--pause-rank)
            (( i < $# )) || exit 2
            options+=("${@:i:2}")
            ((i+=1)) ;;
        *) exit 2 ;;
    esac
done
if [[ $phase == profile-margin1 ]]; then
    # B9 O dX has just one configuration when both GEMMs reserve one SM.
    variants=(gemm_with_margin gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
    options+=(--cta 1 --all-rank-metrics)
    if ! $sync_only; then options+=(--pause 0,4096,8192,16384); fi
fi
if [[ ${1:-} == --dry-run ]]; then
    [[ $phase == profile || $phase == profile-margin1 ]]
    for variant in "${variants[@]}"; do
        bash "$(dirname "$0")/run_h800_rank0_pause_influence_on_$variant.sh" "${options[@]}" --dry-run
    done
    exit 0
fi
suite=examples/scale-down/04-motivation/04-rank0-pause-influence
entry_prefix=run_h800_rank0_pause_influence_on_
sdk_version=2.32.3-persistent-multimem-ag-rs-v5-after-stg
export RANK0_EXTENSIONS_DIR="$(pwd -P)/torch-extensions"
build_ce_ready=true
source "bridge/$suite/../h800_job.sh"
