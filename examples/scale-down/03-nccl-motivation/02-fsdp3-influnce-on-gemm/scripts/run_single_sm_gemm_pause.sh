#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

platform="$1"
shift
study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${study_dir}/../../../.." && pwd)"
benchmark_dir="${repo_root}/examples/gb200/nvls-collective-gemm-background"
case "${platform}" in
    gb200) entry_number=01; default_gpus=4; nccl_build=build; sample_khz=20;;
    hopper) entry_number=02; default_gpus=8; nccl_build=build-sm_90; sample_khz=2;;
esac
gpus="${default_gpus}"
nccl_lib="${NCCL_LIB:-${repo_root}/nccl/nccl-2.32.3-multimem-ag-rs/${nccl_build}/lib/libnccl.so.2}"
pauses=0,256,1024,2048,4096
shapes=()
dry_run=false

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --gpus)
            [[ "${2:-}" == 4 || "${2:-}" == 8 ]] || die "--gpus must be 4 or 8"
            gpus="$2"
            shift 2;;
        --nccl-lib)
            [[ -n "${2:-}" && "$2" != -* ]] || die "--nccl-lib needs a path"
            nccl_lib="$2"
            shift 2;;
        --pauses)
            [[ "${2:-}" =~ ^(0|[1-9][0-9]{0,9})(,(0|[1-9][0-9]{0,9}))*$ ]] ||
                die "--pauses needs a comma-separated list of nonnegative cycle counts"
            pauses="$2"
            shift 2;;
        --gemm)
            case "${2:-}" in
                attn-out|mlp-fc1|mlp-fc2) shapes+=("$2");;
                *) die "--gemm must be attn-out, mlp-fc1 or mlp-fc2";;
            esac
            shift 2;;
        --dry-run) dry_run=true; shift;;
        -h|--help)
            printf 'Usage: %s_%s_comm_influence_on_gemm.sh [options]\n' "${entry_number}" "${platform}"
            printf '  --gpus N        GPUs on one node (default: %s)\n' "${default_gpus}"
            cat <<'USAGE'
  --gemm NAME     attn-out, mlp-fc1 or mlp-fc2 (repeatable, default: all three)
  --pauses LIST   AG-only and RS-only pause counts, always including 0 (default: 0,256,1024,2048,4096)
  --nccl-lib PATH Pause-enabled NCCL 2.32.3-multimem-ag-rs (or set NCCL_LIB)
  --dry-run       Print the existing GEMM benchmark commands
USAGE
            exit 0;;
        *) die "Unknown option: $1";;
    esac
done
(( gpus <= default_gpus )) || die "GB200 supports up to 4 GPUs on a single node"
if (( ${#shapes[@]} == 0 )); then shapes=(attn-out mlp-fc1 mlp-fc2); fi
[[ ",${pauses}," == *,0,* ]] || pauses="0,${pauses}"
IFS=, read -r -a pause_counts <<< "${pauses}"
for cycles in "${pause_counts[@]}"; do
    (( cycles <= 4294967295 )) || die "--pauses values must fit in uint32"
done

results_root="${RESULTS_ROOT:-${repo_root}/results}"
results_root="${results_root%/}"
study_path="03-nccl-motivation/${study_dir##*/}"
case "/${results_root}/" in
    *"/${study_path}/"*) ;;
    */03-nccl-motivation/) results_root+="/${study_dir##*/}";;
    *) results_root+="/${study_path}";;
esac
output_dir="${results_root}/02-gemm-pause/${platform}-${gpus}gpu/$(date +%y%m%d-%H%M%S)-$$"
# Use the same measured Green Context allocation in the compute-only and overlap runs.
common=(
    --gpus "${gpus}" --nnodes 1 --node-rank 0 --skip-clock-reset --gemm --gemm-count 4 --gemm-layout nt
    --green-ag-ctas 1 --green-rs-ctas 1 --nccl-lib "${nccl_lib}"
    --metrics-set "file:${benchmark_dir}/${platform}-hbm-nvlink.config" --sample-khz "${sample_khz}"
)
if [[ "${dry_run}" == true ]]; then
    common+=(--dry-run)
else
    [[ -r "${nccl_lib}" ]] || die "Cannot read NCCL library ${nccl_lib}"
    grep -aFq 'NCCL version 2.32.3-multimem-ag-rs+cuda' "${nccl_lib}" ||
        die "The GEMM pause sweep requires NCCL 2.32.3-multimem-ag-rs at ${nccl_lib}"
    # run_benchmark.sh prepends the requested NCCL to the remaining preloads.
    IFS=': ' read -r -a preloads <<< "${LD_PRELOAD:-}"
    remaining_preloads=""
    for lib in ${preloads[@]+"${preloads[@]}"}; do
        case "${lib##*/}" in
            ''|libnccl.so|libnccl.so.*) ;;
            *) remaining_preloads+="${remaining_preloads:+:}${lib}" ;;
        esac
    done
    export LD_PRELOAD="${remaining_preloads}"
fi
export NCCL_SYM_AG_STMC_CHANNELS=1 NCCL_SYM_RS_LDMC_CHANNELS=1
export NCCL_SYM_RS_LDMC_PAUSE_CYCLES=0

for name in "${shapes[@]}"; do
    case "${name}" in
        attn-out) shape=4096,5120,3072;;
        mlp-fc1) shape=4096,34816,5120;;
        mlp-fc2) shape=4096,5120,17408;;
    esac
    args=("${common[@]}" --gemm-shape "${shape}" --log-dir "${output_dir}/${name}")
    bash "${benchmark_dir}/run_benchmark.sh" "${args[@]}" --no-ag --no-rs
    for cycles in "${pause_counts[@]}"; do
        bash "${benchmark_dir}/run_benchmark.sh" "${args[@]}" --no-rs --size-mib 612 --ag-pause-cycles "${cycles}"
        bash "${benchmark_dir}/run_benchmark.sh" "${args[@]}" --no-ag --size-mib 1224 --rs-dtype fp32 --rs-pause-cycles "${cycles}"
    done
done
