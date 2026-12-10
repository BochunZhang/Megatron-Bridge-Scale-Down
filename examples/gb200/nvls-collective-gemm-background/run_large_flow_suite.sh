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
compute_name=gemm
compute_label=GEMM
comm_compute_count=10
benchmark_args=()
fixed_gemm_shape=
hopper_gemm_comm=false
case "${1:-}" in
    hopper-gemm-comm) hopper_gemm_comm=true; shift ;;
    comm-gemm|comm-pause-gemm|tma-ag|tma-rs-store|ce) suite="$1"; shift ;;
    comm-gemm-tp4|comm-pause-gemm-tp4)
        suite="${1%-tp4}"
        fixed_gemm_shape=4096,2048,7168
        shift
        ;;
    rmsnorm|comm-rmsnorm|comm-pause-rmsnorm)
        case "$1" in
            comm-rmsnorm) suite=comm-gemm ;;
            comm-pause-rmsnorm) suite=comm-pause-gemm ;;
        esac
        compute_name=rmsnorm
        compute_label=RMSNorm
        comm_compute_count=512
        benchmark_args=(--rmsnorm-workload)
        shift
        ;;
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
    if [[ "$suite" == comm-pause-gemm ]]; then
        printf 'Sweep the AllGather pause with AG + RS + %s and AG + %s on GB200 (default: %s GPUs).\n' \
            "$compute_label" "$compute_label" "$default_gpus"
    elif [[ "$suite" == comm-gemm ]]; then
        printf 'Run matched Green Context %s cases on %s, defaulting to %s GPUs on one host.\n' \
            "$compute_label" "$platform" "$default_gpus"
    else
        local suite_label="$suite"
        if [[ "$suite" == gemm ]]; then suite_label="$compute_label"; fi
        printf 'Run the %s %s large-flow cases on %s %s GPUs on one host by default.\n' \
            "$((last_case - first_case + 1))" "$suite_label" "$default_gpus" "$platform"
    fi
    cat <<USAGE
The default collective payload is $default_size_mib MiB per rank.
USAGE
    if [[ "$suite" == comm-gemm || "$suite" == comm-pause-gemm ]]; then
        printf 'This sweep defaults to %s %s calls per round and allows up to %s MiB per collective per rank.\n' \
            "$comm_compute_count" "$compute_label" "$max_comm_size_mib"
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
    elif $hopper_gemm_comm; then
        printf '  --gpu, --gpus N     GPUs on one host, 4 or 8 (default: %s)\n' "$default_gpus"
    fi
    cat <<USAGE
  --case-id NN        Run only the case with this two-digit ID
  --log-dir DIR       Parent directory for all case outputs
  --size-mib N        Full AG output and full RS input per rank
  --$compute_name-count N     $compute_label calls per measured round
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
    if [[ -n "$fixed_gemm_shape" ]]; then
        printf 'This launcher fixes the GEMM shape at %s (M,N,K).\n' "$fixed_gemm_shape"
    elif [[ "$compute_name" == gemm ]]; then
        printf '  --gemm-shape M,N,K  BF16 GEMM shape\n'
    fi
    case "$suite" in
        gemm)
            if [[ -n "$comm_ctas" ]]; then
                printf '  --comm-ctas N       Fix CTAs per collective (default: %s)\n' "$default_comm_ctas"
            fi
            cat <<'USAGE'
  --tma-ag            Use TMA AllGather in cases with AG (Blackwell or newer)
  --tma-rs            Use the NCCL RS TMA store build in cases with RS
USAGE
            ;;
        comm-pause-gemm) printf '  --no-cuda-graph     Run eager launches instead of CUDA Graph replay\n' ;;
        tma-ag) printf 'TMA AllGather case IDs are %02d through %02d.\n' "$first_case" "$last_case" ;;
        tma-rs-store) printf '  --tma-rs-nccl-lib PATH  Override libnccl.so.2 for the TMA ReduceScatter cases\n' ;;
    esac
}

die() { echo "ERROR: $*" >&2; exit 1; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
gpus="$default_gpus"
nnodes=1
default_comm_ctas=
default_size_mib=1024
max_comm_size_mib=8192
common_args=(--metrics-set "$metrics_set")
if [[ -n "$fixed_gemm_shape" ]]; then
    for arg in "$@"; do
        case "$arg" in
            --gemm-shape|--gemm-shape=*) die "The TP4 GEMM shape is fixed at $fixed_gemm_shape (M,N,K)." ;;
        esac
    done
    common_args+=(--gemm-shape "$fixed_gemm_shape")
fi
build_dir=build
if [[ "$suite" == comm-gemm || "$suite" == comm-pause-gemm ]]; then
    default_size_mib=4096
    common_args+=("--$compute_name-count" "$comm_compute_count")
fi
if [[ "$platform" == Hopper ]]; then
    build_dir=build-sm_90
    common_args+=(--skip-clock-reset)
    if [[ "$suite" == comm-gemm ]]; then
        default_size_mib="$max_comm_size_mib"
        common_args+=(--rounds 3 --sample-khz 2)
    fi
fi
if $hopper_gemm_comm; then
    default_comm_ctas=2
    last_case=17
    common_args+=(--sample-khz 2)
fi
comm_ctas="$default_comm_ctas"
size_mib="$default_size_mib"
nccl_lib="${NCCL_LIB:-}"
nccl_rs_tma_lib="$repo_root/nccl/nccl-2.32.3-rs-tma-store/$build_dir/lib/libnccl.so.2"
selected_case_id=
dry_run=false
tma_ag=false
tma_rs=false
pause_cuda_graph=true
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; common_args+=("$1"); shift ;;
        --no-cuda-graph)
            [[ "$suite" == comm-pause-gemm ]] || die "$1 requires the communication pause sweep"
            pause_cuda_graph=false
            shift
            ;;
        --case-id)
            [[ "${2:-}" =~ ^[0-9]{2}$ ]] || die "--case-id needs two digits"
            selected_case_id="$2"
            shift 2
            ;;
        --comm-ctas)
            [[ -n "$default_comm_ctas" ]] || die "unknown suite argument: $1 (see --help)"
            [[ "${2:-}" =~ ^[12]$ ]] || die "--comm-ctas must be 1 or 2 for this Hopper suite"
            comm_ctas="$2"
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
        --gpu|--gpus)
            [[ "$platform" == GB200 ]] || $hopper_gemm_comm || die "unknown suite argument: $1 (see --help)"
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            gpus="$2"
            shift 2
            ;;
        --nnodes|--node-rank|--master-addr|--master-port)
            [[ "$platform" == GB200 ]] || die "unknown suite argument: $1 (see --help)"
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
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
        --log-dir|--gemm-shape|"--$compute_name-count"|--rounds|--sample-khz|--profile-ranks|--metrics-set|--nsys)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            [[ "$1" != --gemm-shape || "$compute_name" == gemm ]] || die "$1 requires the GEMM workload"
            common_args+=("$1" "$2")
            shift 2
            ;;
        *) die "unknown suite argument: $1 (see --help)" ;;
    esac
done
if $hopper_gemm_comm && [[ "$gpus" != 4 && "$gpus" != 8 ]]; then
    die "Hopper GEMM influence on communication requires --gpus 4 or 8"
fi
if [[ "$suite" == comm-gemm || "$suite" == comm-pause-gemm ]]; then
    [[ "$size_mib" =~ ^[1-9][0-9]{0,3}$ ]] && (( size_mib <= max_comm_size_mib )) \
        || die "--size-mib must be in 1..$max_comm_size_mib for the communication impact sweep"
    # Use the suite CTA caps documented in README.md.
    case "$platform:$gpus" in
        GB200:4)  ag_ctas=4; rs_ctas=6 ;;
        GB200:8)  ag_ctas=2; rs_ctas=4 ;;
        GB200:16) ag_ctas=1; rs_ctas=2 ;;
        GB200:32|GB200:64) ag_ctas=1; rs_ctas=1 ;;
        Hopper:8) ag_ctas=2; rs_ctas=2 ;;
        *) die "the GB200 $compute_label interference sweep supports 4, 8, 16, 32, or 64 GPUs" ;;
    esac
    last_case=$((1 + 2 * (ag_ctas + rs_ctas + 1)))
fi
if [[ "$suite" == comm-pause-gemm ]]; then
    [[ "$platform" == GB200 ]] || die "the communication pause sweep requires GB200"
    # Plateau, balance and half-bandwidth points from the GB200 static pause sweep in docs.
    case "$gpus" in
        4|8|16) pauses=(0 1024 2560 3072 4096 5120) ;;
        32)     pauses=(0 4096 6144 7168 8192 10240) ;;
        64)     pauses=(0 8192 14336 16384 18432 22528) ;;
    esac
    # Refine the AG/RS crossover and the onset of AG throttling separately.
    case "$gpus" in
        4)  joint_fine_pauses=(1536 2048 2816 2944); ag_fine_pauses=(1536 1792 2048) ;;
        8|16) joint_fine_pauses=(2048); ag_fine_pauses=(2048) ;;
        32) joint_fine_pauses=(5120 6400 6656); ag_fine_pauses=(5120) ;;
        64) joint_fine_pauses=(11264 12288); ag_fine_pauses=(11264 12288) ;;
    esac
    last_case=$((1 + ${#pauses[@]}))
    if [[ "$gpus" == 4 || "$gpus" == 8 ]]; then
        # Seed the lower-throughput 1-CTA sweep without assuming stock-count balance points transfer.
        one_cta_pauses=(0 256 1024 1536 2048 4096)
        last_case=$((last_case + 1 + ${#one_cta_pauses[@]}))
    fi
    last_case=$((2 * last_case + ${#joint_fine_pauses[@]} + ${#ag_fine_pauses[@]}))
    if [[ "$gpus" == 4 ]]; then
        one_cta_fine_pauses=(1280)
        last_case=$((last_case + 2 * ${#one_cta_fine_pauses[@]}))
    fi
    common_args+=(--node-dir)
    if $pause_cuda_graph; then common_args+=(--cuda-graph); fi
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
elif $hopper_gemm_comm; then
    suite_name="run_hopper_${gpus}gpu_${suite_name#run_hopper_${default_gpus}gpu_}"
fi
suite_results="$repo_root/results/gb200/nvls-collective-$compute_name-background/$suite_name"
common_args=(--log-dir "$suite_results" "${common_args[@]}")

check_nccl_library() {
    local library="$1" version="${2:-}"
    [[ -r "$library" ]] || die "cannot read NCCL${version:+ $version} library: $library"
    if [[ -n "$version" ]]; then
        grep -aqF "NCCL version ${version}+cuda" "$library" || die "expected NCCL $version in $library"
    fi
}

required_nccl_version=
if [[ "$suite" == tma-ag || "$suite" == tma-rs-store ]]; then
    required_nccl_version=2.32.3
elif [[ "$suite" == comm-pause-gemm ]]; then
    required_nccl_version=2.32.3-cta-pause
    nccl_lib="${nccl_lib:-$repo_root/nccl/nccl-2.32.3-cta-with-pause/$build_dir/lib/libnccl.so.2}"
fi
if [[ "$suite" != gemm && "$suite" != comm-gemm ]]; then
    nccl_lib="${nccl_lib:-$repo_root/nccl/nccl-2.32.3/$build_dir/lib/libnccl.so.2}"
    if ! $dry_run && [[ -z "$selected_case_id" ]]; then
        check_nccl_library "$nccl_lib" "$required_nccl_version"
        if [[ "$suite" == tma-rs-store ]]; then
            check_nccl_library "$nccl_rs_tma_lib" 2.32.3-rs-tma-store
        fi
    fi
fi

export RUN_TIME="${RUN_TIME:-$(date +%Y%m%d-%H%M%S)}"

run_case() {
    local id="$1" label="$2" case_lib="$nccl_lib" case_version="$required_nccl_version"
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
    if [[ -n "$comm_ctas" && ( " $* " != *' --no-ag '* || " $* " != *' --no-rs '* ) ]]; then
        case_args+=(--comm-ctas "$comm_ctas")
    fi
    if [[ -n "$case_lib" ]]; then
        case_args+=(--nccl-lib "$case_lib")
    fi
    printf '\n%s %s\n' "$id" "$label"
    "$script_dir/run_benchmark.sh" "${benchmark_args[@]+"${benchmark_args[@]}"}" --gpus "$gpus" --nnodes "$nnodes" \
        "${common_args[@]}" --case-id "$id" "${case_args[@]}"
}

run_comm_pair() {
    local label="$1" collective="$2"
    shift 2
    local -a disabled=()
    case "$collective" in
        ag) disabled=(--no-rs) ;;
        rs) disabled=(--no-ag) ;;
    esac
    run_case "$(printf '%02d' "$case_number")" "$label baseline" "--$compute_name" --no-ag --no-rs "$@"
    run_case "$(printf '%02d' "$((case_number + 1))")" "$label influence" "--$compute_name" \
        "${disabled[@]+"${disabled[@]}"}" "$@"
    (( case_number += 2 ))
}

run_comm_pause_group() {
    local ag="$1" rs="$2" include_baseline="$3" cycles
    shift 3
    local collective_label="AG ($ag CTA)" reserved_label="$ag AG CTA"
    local -a partitions=(--green-ag-ctas "$ag") disabled=()
    if (( rs > 0 )); then
        partitions+=(--green-rs-ctas "$rs")
        collective_label+=" + RS ($rs CTA)"
        reserved_label+=", $rs RS CTA"
    else
        disabled=(--no-rs)
    fi
    if "$include_baseline"; then
        run_case "$(printf '%02d' "$case_number")" "$compute_label baseline ($reserved_label reserved)" \
            "--$compute_name" --no-ag --no-rs "${partitions[@]}"
        (( case_number += 1 ))
    fi
    for cycles; do
        run_case "$(printf '%02d' "$case_number")" "$collective_label + $compute_label, AG pause $cycles cycles" \
            "--$compute_name" "${disabled[@]+"${disabled[@]}"}" "${partitions[@]}" --ag-pause-cycles "$cycles"
        (( case_number += 1 ))
    done
}

case "$suite" in
    comm-pause-gemm)
        case_number=1
        run_comm_pause_group "$ag_ctas" "$rs_ctas" true "${pauses[@]}"
        if [[ "$gpus" == 4 || "$gpus" == 8 ]]; then
            run_comm_pause_group 1 1 true "${one_cta_pauses[@]}"
        fi
        run_comm_pause_group "$ag_ctas" 0 true "${pauses[@]}"
        if [[ "$gpus" == 4 || "$gpus" == 8 ]]; then
            run_comm_pause_group 1 0 true "${one_cta_pauses[@]}"
        fi
        # Append new points so previously collected case IDs can still be reproduced.
        run_comm_pause_group "$ag_ctas" "$rs_ctas" false "${joint_fine_pauses[@]}"
        if [[ "$gpus" == 4 ]]; then
            run_comm_pause_group 1 1 false "${one_cta_fine_pauses[@]}"
        fi
        run_comm_pause_group "$ag_ctas" 0 false "${ag_fine_pauses[@]}"
        if [[ "$gpus" == 4 ]]; then
            run_comm_pause_group 1 0 false "${one_cta_fine_pauses[@]}"
        fi
        ;;
    comm-gemm)
        run_case 01 "$compute_label baseline" "--$compute_name" --no-ag --no-rs
        case_number=2
        for (( cta = 1; cta <= ag_ctas; ++cta )); do
            run_comm_pair "AG ($cta CTA)" ag --green-ag-ctas "$cta"
        done
        for (( cta = 1; cta <= rs_ctas; ++cta )); do
            run_comm_pair "RS ($cta CTA)" rs --green-rs-ctas "$cta"
        done
        run_comm_pair "AG ($ag_ctas CTA) + RS ($rs_ctas CTA)" both \
            --green-ag-ctas "$ag_ctas" --green-rs-ctas "$rs_ctas"
        ;;
    gemm)
        green_partitions=(--green-ag --green-rs)
        if [[ -n "$comm_ctas" ]]; then
            green_partitions=(--green-ag-ctas "$comm_ctas" --green-rs-ctas "$comm_ctas")
        fi
        run_case 01 'AG + RS' "--no-$compute_name"
        run_case 02 "$compute_label" "--$compute_name" --no-ag --no-rs
        run_case 03 "$compute_label + AG + RS" "--$compute_name"
        run_case 04 "$compute_label + AG + RS (CUDA Graph)" "--$compute_name" --cuda-graph
        run_case 05 "$compute_label + AG" "--$compute_name" --no-rs
        run_case 06 "$compute_label + AG delayed by 10 us" "--$compute_name" --no-rs --delay-ag 10
        run_case 07 "$compute_label delayed by 10 us + AG" "--$compute_name" --no-rs "--delay-$compute_name" 10
        run_case 08 "$compute_label + RS" "--$compute_name" --no-ag
        run_case 09 "$compute_label + RS delayed by 10 us" "--$compute_name" --no-ag --delay-rs 10
        run_case 10 "$compute_label delayed by 10 us + RS" "--$compute_name" --no-ag "--delay-$compute_name" 10
        run_case 11 "Green $compute_label + AG + RS" "--$compute_name" "${green_partitions[@]}"
        run_case 12 "Green $compute_label with idle AG and RS partitions" \
            "--$compute_name" --no-ag --no-rs "${green_partitions[@]}"
        run_case 13 "$compute_label delayed by 10 us + AG + RS" "--$compute_name" "--delay-$compute_name" 10
        if [[ -n "$comm_ctas" ]]; then
            run_case 14 'AG only' --no-gemm --no-rs
            run_case 15 'RS only' --no-gemm --no-ag
            run_case 16 'AG + RS (CUDA Graph)' --no-gemm --cuda-graph
            run_case 17 'Green AG + RS' --no-gemm "${green_partitions[@]}"
        fi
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
