#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_name="$1"
platform="$2"
default_gpus="$3"
metrics_set="$4"
shift 4
suite=gemm
case "${1:-}" in
    comm-gemm|tma-ag|tma-rs-store|ce) suite="$1"; shift ;;
esac

first_case=1
last_case=5
case "$suite" in
    gemm) last_case=13 ;;
    tma-ag)
        first_case=6
        last_case=9
        ;;
esac

usage() {
    if [[ "$suite" == comm-gemm ]]; then
        printf 'Run matched Green Context GEMM cases on %s, defaulting to %s GPUs on one host.\n' \
            "$platform" "$default_gpus"
    else
        printf 'Run the %s %s large-flow cases on %s %s GPUs on one host by default.\n' \
            "$((last_case - first_case + 1))" "$suite" "$default_gpus" "$platform"
    fi
    cat <<USAGE
The default collective payload is $default_size_mib MiB per rank.
USAGE
    if [[ "$suite" == comm-gemm ]]; then
        printf 'This sweep defaults to 10 GEMMs per round and allows up to %s MiB per collective per rank.\n' \
            "$max_comm_size_mib"
    fi
    cat <<USAGE
Case directories and report names start with the two-digit case number.
The default output directory uses the launcher name with the configured GPU count.

USAGE
    if [[ "$platform" == GB200 ]]; then
        cat <<USAGE
  --gpu, --gpus N     Total GPU count (default: $default_gpus)
  --nnodes N         Host count (default: 1)
  --node-rank N      Host index (default: NODE_RANK or RANK for multi-host runs)
  --master-addr ADDR  Rendezvous host (default: MASTER_ADDR or DLC_MASTER_ADDR)
  --master-port PORT  Base rendezvous port (default: MASTER_PORT or 29500)
USAGE
    fi
    cat <<'USAGE'
  --case-id NN        Run only the case with this two-digit ID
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
  --nccl-lib PATH     NCCL library (defaults to stock 2.32.3 for the TMA and CE suites)
  --dry-run           Show the commands without running the benchmark
  -h, --help
USAGE
    case "$suite" in
        gemm)
            cat <<'USAGE'
  --tma-ag            Use TMA AllGather in cases with AG (Blackwell or newer)
  --tma-rs            Use the NCCL RS TMA store build in cases with RS
USAGE
            ;;
        tma-ag) printf 'TMA AllGather case IDs are %02d through %02d.\n' "$first_case" "$last_case" ;;
        tma-rs-store) printf '  --tma-rs-nccl-lib PATH  Override libnccl.so.2 for the TMA ReduceScatter cases\n' ;;
    esac
}

die() { echo "ERROR: $*" >&2; exit 1; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
gpus="$default_gpus"
nnodes=1
default_size_mib=1024
max_comm_size_mib=8192
common_args=(--metrics-set "$metrics_set")
build_dir=build
if [[ "$suite" == comm-gemm ]]; then
    default_size_mib=4096
    common_args+=(--gemm-count 10)
fi
if [[ "$platform" == Hopper ]]; then
    build_dir=build-sm_90
    common_args+=(--skip-clock-reset)
    if [[ "$suite" == comm-gemm ]]; then
        default_size_mib="$max_comm_size_mib"
        common_args+=(--rounds 3 --sample-khz 2)
    fi
fi
size_mib="$default_size_mib"
nccl_lib="${NCCL_LIB:-}"
nccl_rs_tma_lib="$repo_root/nccl/nccl-2.32.3-rs-tma-store/$build_dir/lib/libnccl.so.2"
selected_case_id=
dry_run=false
tma_ag=false
tma_rs=false
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; common_args+=("$1"); shift ;;
        --case-id)
            [[ "${2:-}" =~ ^[0-9]{2}$ ]] || die "--case-id needs two digits"
            selected_case_id="$2"
            shift 2
            ;;
        --tma-ag|--tma-rs)
            [[ "$suite" == gemm ]] || die "$1 is selected per case by the $suite suite"
            if [[ "$1" == --tma-ag ]]; then tma_ag=true; else tma_rs=true; fi
            shift
            ;;
        --nccl-lib)
            [[ -n "${2:-}" && "$2" != --* ]] || die "--nccl-lib needs a value"
            nccl_lib="$2"
            shift 2
            ;;
        --tma-rs-nccl-lib)
            [[ "$suite" == tma-rs-store ]] || die "$1 requires the TMA RS store suite"
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            nccl_rs_tma_lib="$2"
            shift 2
            ;;
        --gpu|--gpus|--nnodes|--node-rank|--master-addr|--master-port)
            [[ "$platform" == GB200 ]] || die "unknown suite argument: $1 (see --help)"
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --gpu|--gpus) gpus="$2" ;;
                --nnodes) nnodes="$2" ;;
                *) common_args+=("$1" "$2") ;;
            esac
            shift 2
            ;;
        --size-mib)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            size_mib="$2"
            shift 2
            ;;
        --log-dir|--gemm-shape|--gemm-count|--rounds|--sample-khz|--profile-ranks|--metrics-set|--nsys)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            common_args+=("$1" "$2")
            shift 2
            ;;
        *) die "unknown suite argument: $1 (see --help)" ;;
    esac
done
if [[ "$suite" == comm-gemm ]]; then
    [[ "$size_mib" =~ ^[1-9][0-9]{0,3}$ ]] && (( size_mib <= max_comm_size_mib )) \
        || die "--size-mib must be in 1..$max_comm_size_mib for the communication impact sweep"
    # Use the suite CTA caps documented in README.md.
    case "$platform:$gpus" in
        GB200:4)  ag_ctas=4; rs_ctas=6 ;;
        GB200:8)  ag_ctas=2; rs_ctas=4 ;;
        GB200:16) ag_ctas=1; rs_ctas=2 ;;
        GB200:32|GB200:64) ag_ctas=1; rs_ctas=1 ;;
        Hopper:8) ag_ctas=2; rs_ctas=2 ;;
        *) die "the GB200 GEMM interference sweep supports 4, 8, 16, 32, or 64 GPUs" ;;
    esac
    last_case=$((1 + 2 * (ag_ctas + rs_ctas + 1)))
fi
common_args+=(--size-mib "$size_mib")
if [[ -n "$selected_case_id" ]]; then
    (( 10#$selected_case_id >= first_case && 10#$selected_case_id <= last_case )) \
        || die "--case-id must be between $(printf '%02d and %02d' "$first_case" "$last_case") for $platform $suite"
fi
if [[ "$platform" == Hopper ]] && { $tma_ag || [[ "$suite" == tma-ag ]]; }; then
    die "--tma-ag requires Blackwell or newer"
fi
if [[ "$nnodes" == 1 ]]; then
    # Single-host suites default to rank zero even inside a distributed allocation.
    common_args=(--node-rank 0 "${common_args[@]}")
fi
suite_name="${script_name%.sh}"
if [[ "$platform" == GB200 ]]; then
    suite_name="run_gb200_${gpus}gpu_${suite_name#run_gb200_}"
fi
suite_results="$repo_root/results/gb200/nvls-collective-gemm-background/$suite_name"
common_args=(--log-dir "$suite_results" "${common_args[@]}")

check_nccl_library() {
    local library="$1" version="${2:-}"
    [[ -r "$library" ]] || die "cannot read NCCL${version:+ $version} library: $library"
    if [[ -n "$version" ]]; then
        grep -aqF "NCCL version ${version}+cuda" "$library" || die "expected NCCL $version in $library"
    fi
}

stock_nccl_version=
if [[ "$suite" == tma-ag || "$suite" == tma-rs-store ]]; then
    stock_nccl_version=2.32.3
fi
if [[ "$suite" != gemm && "$suite" != comm-gemm ]]; then
    nccl_lib="${nccl_lib:-$repo_root/nccl/nccl-2.32.3/$build_dir/lib/libnccl.so.2}"
    if ! $dry_run && [[ -z "$selected_case_id" ]]; then
        check_nccl_library "$nccl_lib" "$stock_nccl_version"
        if [[ "$suite" == tma-rs-store ]]; then
            check_nccl_library "$nccl_rs_tma_lib" 2.32.3-rs-tma-store
        fi
    fi
fi

export RUN_TIME="${RUN_TIME:-$(date +%Y%m%d-%H%M%S)}"

run_case() {
    local id="$1" label="$2" case_lib="$nccl_lib" case_version="$stock_nccl_version"
    [[ -z "$selected_case_id" || "$id" == "$selected_case_id" ]] || return 0
    shift 2
    local -a case_args=("$@")
    if $tma_ag && [[ " $* " != *' --no-ag '* ]]; then
        case_args+=(--tma-ag)
    fi
    if $tma_rs && [[ " $* " != *' --no-rs '* ]]; then
        case_args+=(--tma-rs)
        case_lib="${case_lib:-$nccl_rs_tma_lib}"
    fi
    if [[ "$suite" == tma-rs-store && " $* " == *' --tma-rs '* ]]; then
        case_lib="$nccl_rs_tma_lib"
        case_version=2.32.3-rs-tma-store
    fi
    if ! $dry_run && [[ -n "$selected_case_id" && "$suite" != gemm && "$suite" != comm-gemm ]] \
        && [[ " $* " != *' --no-ag '* || " $* " != *' --no-rs '* ]]; then
        check_nccl_library "$case_lib" "$case_version"
    fi
    if [[ -n "$case_lib" ]]; then
        case_args+=(--nccl-lib "$case_lib")
    fi
    printf '\n%s %s\n' "$id" "$label"
    "$script_dir/run_benchmark.sh" --gpus "$gpus" --nnodes "$nnodes" \
        "${common_args[@]}" --case-id "$id" "${case_args[@]}"
}

run_comm_gemm_pair() {
    local label="$1" collective="$2"
    shift 2
    local -a disabled=()
    case "$collective" in
        ag) disabled=(--no-rs) ;;
        rs) disabled=(--no-ag) ;;
    esac
    run_case "$(printf '%02d' "$case_number")" "$label baseline" --gemm --no-ag --no-rs "$@"
    run_case "$(printf '%02d' "$((case_number + 1))")" "$label influence" --gemm "${disabled[@]+"${disabled[@]}"}" "$@"
    (( case_number += 2 ))
}

case "$suite" in
    comm-gemm)
        run_case 01 'GEMM baseline' --gemm --no-ag --no-rs
        case_number=2
        for (( cta = 1; cta <= ag_ctas; ++cta )); do
            run_comm_gemm_pair "AG ($cta CTA)" ag --green-ag-ctas "$cta"
        done
        for (( cta = 1; cta <= rs_ctas; ++cta )); do
            run_comm_gemm_pair "RS ($cta CTA)" rs --green-rs-ctas "$cta"
        done
        run_comm_gemm_pair "AG ($ag_ctas CTA) + RS ($rs_ctas CTA)" both \
            --green-ag-ctas "$ag_ctas" --green-rs-ctas "$rs_ctas"
        ;;
    gemm)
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
        run_case 13 'GEMM delayed by 10 us + AG + RS' --gemm --delay-gemm 10
        ;;
    tma-ag)
        run_case 06 'STMC AllGather' --no-rs --no-gemm
        run_case 07 'TmaSTMC AllGather' --no-rs --no-gemm --tma-ag
        run_case 08 'STMC AllGather + GEMM' --no-rs --gemm
        run_case 09 'TmaSTMC AllGather + GEMM' --no-rs --gemm --tma-ag
        ;;
    tma-rs-store)
        run_case 01 'GEMM' --gemm --no-ag --no-rs
        run_case 02 'Stock LDMC ReduceScatter' --no-ag --no-gemm
        run_case 03 'TMA-store LDMC ReduceScatter' --no-ag --no-gemm --tma-rs
        run_case 04 'Stock LDMC ReduceScatter + GEMM' --no-ag --gemm
        run_case 05 'TMA-store LDMC ReduceScatter + GEMM' --no-ag --gemm --tma-rs
        ;;
    ce)
        run_case 01 'GEMM' --gemm --no-ag --no-rs
        run_case 02 'STMC AllGather' --no-rs --no-gemm
        run_case 03 'Multicast copy-engine AllGather' --no-rs --no-gemm --copy-engine
        run_case 04 'STMC AllGather + GEMM' --no-rs --gemm
        run_case 05 'Multicast copy-engine AllGather + GEMM' --no-rs --gemm --copy-engine
        ;;
esac
