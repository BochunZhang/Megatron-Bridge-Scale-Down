#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from the job directory with a fresh bridge/ and mcore/ pair.
set -eo pipefail
umask 077
phase=${2:?Expected sdk, build, profile or profile-margin1}
if [[ $phase == sdk ]]; then
    unset LD_PRELOAD NCCL_PREFIX NCCL_PLAN_TAIL_DIAGNOSTIC CUDA_LAUNCH_BLOCKING
    source "${1:?Expected Hopper environment script}"
    set -u
    job=$(pwd -P)
    [[ $SLURM_JOB_PARTITION == cpu && ! -e sdk.sha256 && ! -e nccl/build-sm_90 ]]
    for repo in "$job/bridge" "$job/nccl"; do
        read -r path ref sha < <(awk -v p="$repo" '$1==p' sdk-sources.txt)
        echo "$path $ref $sha"
        [[ $path == "$repo" && $(git -C "$repo" rev-parse HEAD) == "$sha" ]]
        status=$(git -C "$repo" status --porcelain)
        [[ -z $status ]]
        if [[ $repo == "$job/bridge" ]]; then
            git -C "$repo" merge-base --is-ancestor "$sha" "origin/$ref"
        else
            [[ $(git -C "$repo" rev-parse "refs/tags/$ref^{commit}") == "$sha" ]]
        fi
    done
    bash bridge/install/install-nccl-2.32.3-persistent-fake-comm.sh \
        --arch sm_90 --dest "$job/nccl" --jobs "$SLURM_CPUS_PER_TASK" --host-test
    sha256sum "$job/nccl/build-sm_90"/{include/nccl.h,lib/libnccl.so.2} > sdk.sha256
    exit 0
fi
variants=(gemm_with_margin gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
options=(--gpu 8 --cta 1)
if (( $# > 2 )); then
    [[ $# == 4 && $3 == --fake-rank ]] || { echo "Expected [--fake-rank all|N]" >&2; exit 2; }
    options+=(--fake-rank "$4")
fi
if [[ $phase == profile-margin1 ]]; then
    # Match the short 04 sweep, but apply the pause to every rank.
    options+=(--pause 0,4096,8192,16384)
fi
entry_prefix=run_h800_fake_comm_influence_on_
if [[ ${1:-} == --dry-run ]]; then
    [[ $phase == profile || $phase == profile-margin1 ]]
    for variant in "${variants[@]}"; do
        bash "$(dirname "$0")/$entry_prefix$variant.sh" "${options[@]}" --dry-run
    done
    exit 0
fi
suite=examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels
sdk_version=2.32.3-persistent-fake-comm
export NCCL_PREFIX="$(pwd -P)/nccl/build-sm_90"
export FAKE_COMM_EXTENSIONS_DIR="$(pwd -P)/torch-extensions"
source "bridge/$suite/../h800_job.sh"
