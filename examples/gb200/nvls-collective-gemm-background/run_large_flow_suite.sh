#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_name="$1"
platform="$2"
gpus="$3"
metrics_set="$4"
shift 4

usage() {
    printf 'Run the 12 GEMM and NVLS cases in order on %s %s GPUs on one host.\n' "$gpus" "$platform"
    cat <<'USAGE'
The default collective payload is 1024 MiB per rank.
Case directories and report names start with 01 through 12.
The default output directory is named after the launcher under the benchmark results root.

  --log-dir DIR       Parent directory for all case outputs
  --size-mib N        Full AG output and full RS input per rank
  --gemm-shape M,N,K  BF16 GEMM shape
  --gemm-count N      GEMMs per measured round
  --rounds N          Measured rounds per case
  --sample-khz N      GPU metric sampling rate in kHz
  --profile-ranks LIST|all
                      Global ranks to profile
  --metrics-set SET   Nsight metric set alias or file:PATH
  --nsys PATH         Nsight Systems executable
  --nccl-lib PATH     NCCL library to preload in collective runs
  --tma-ag            Use TMA AllGather in cases with AG (Blackwell or newer)
  --tma-rs            Use the NCCL RS TMA store build in cases with RS
  --dry-run           Show the commands for all 12 cases
  -h, --help
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
suite_results="$repo_root/results/gb200/nvls-collective-gemm-background/${script_name%.sh}"
common_args=(--gpus "$gpus" --nnodes 1 --node-rank 0 --size-mib 1024 --log-dir "$suite_results" --metrics-set "$metrics_set")
nccl_lib="${NCCL_LIB:-}"
tma_ag=false
tma_rs=false
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) common_args+=("$1"); shift ;;
        --tma-ag) tma_ag=true; shift ;;
        --tma-rs) tma_rs=true; shift ;;
        --nccl-lib)
            [[ -n "${2:-}" && "$2" != --* ]] || die "--nccl-lib needs a value"
            nccl_lib="$2"
            shift 2
            ;;
        --log-dir|--size-mib|--gemm-shape|--gemm-count|--rounds|--sample-khz|--profile-ranks|--metrics-set|--nsys)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            common_args+=("$1" "$2")
            shift 2
            ;;
        *) die "unknown suite argument: $1 (see --help)" ;;
    esac
done
! $tma_ag || [[ "$platform" != Hopper ]] || die "--tma-ag requires Blackwell or newer"
if [[ -n "$nccl_lib" ]]; then
    common_args+=(--nccl-lib "$nccl_lib")
fi

export RUN_TIME="${RUN_TIME:-$(date +%Y%m%d-%H%M%S)}"

run_case() {
    local id="$1" label="$2"
    shift 2
    local -a tma_args=()
    if $tma_ag && [[ " $* " != *' --no-ag '* ]]; then
        tma_args+=(--tma-ag)
    fi
    if $tma_rs && [[ " $* " != *' --no-rs '* ]]; then
        tma_args+=(--tma-rs)
        if [[ "$platform" == Hopper && -z "$nccl_lib" ]]; then
            tma_args+=(--nccl-lib "$repo_root/nccl/nccl-2.32.3-rs-tma-store/build-sm_90/lib/libnccl.so.2")
        fi
    fi
    printf '\n%s %s\n' "$id" "$label"
    "$script_dir/run_benchmark.sh" "${common_args[@]}" --case-id "$id" "$@" "${tma_args[@]+"${tma_args[@]}"}"
}

run_case 01 'AG + RS' --no-gemm
run_case 02 'GEMM' --gemm --no-ag --no-rs
run_case 03 'GEMM + AG + RS' --gemm
run_case 04 'GEMM + AG + RS (CUDA Graph)' --gemm --cuda-graph
run_case 05 'GEMM + AG' --gemm --no-rs
run_case 06 'GEMM + AG delayed by 10 us' --gemm --no-rs --delay-ag 10
run_case 07 'GEMM delayed by 10 us + AG' --gemm --no-rs --delay-gemm 10
run_case 08 'GEMM + RS' --gemm --no-ag
run_case 09 'GEMM + RS delayed by 10 us' --gemm --no-ag --delay-rs 10
run_case 10 'GEMM delayed by 10 us + RS' --gemm --no-ag --delay-gemm 10
run_case 11 'Green GEMM + AG + RS' --gemm --green-ag --green-rs
run_case 12 'Green GEMM with idle AG and RS partitions' --gemm --no-ag --no-rs --green-ag --green-rs
