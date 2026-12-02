#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
reference_dir="$repo_root/examples/gb200/nvls-collective-gemm-background"
workload=both
profile=nsys
size_mib=1024
p2p_size_mib=64
rounds=10
green_ag=false
green_rs=false
dry_run=false
output_dir=
nccl_lib="${NCCL_LIB:-}"
nsys="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"

usage() {
    cat <<'USAGE'
Usage: run_gb200_p2p.sh [--workload push|pull|both] [--profile nsys|none]
                       [--size-mib N] [--p2p-size-mib N] [--rounds N]
                       [--green-ag] [--green-rs] [--nccl-lib PATH]
                       [--output-dir DIR] [--dry-run]

Run AG, RS, AG+RS and P2P controls on four local GPUs with NCCL 2.32.3.
Both directions use the same BF16 payload to each other GPU.
The defaults are 1024 MiB per full AG output and RS input, 64 MiB per
directed peer transfer and 10 measured rounds per case.
Green Context sizes follow the actual unpartitioned NCCL launch CTA counts.
USAGE
}

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --workload|--profile|--size-mib|--p2p-size-mib|--rounds|--nccl-lib|--output-dir)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --workload) workload="$2";;
                --profile) profile="$2";;
                --size-mib) size_mib="$2";;
                --p2p-size-mib) p2p_size_mib="$2";;
                --rounds) rounds="$2";;
                --nccl-lib) nccl_lib="$2";;
                --output-dir) output_dir="$2";;
            esac
            shift 2;;
        --green-ag) green_ag=true; shift;;
        --green-rs) green_rs=true; shift;;
        --dry-run) dry_run=true; shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown argument: $1";;
    esac
done
case "$workload" in
    both) workloads=(push pull);;
    push|pull) workloads=("$workload");;
    *) die "--workload must be push, pull, or both";;
esac
[[ "$profile" == nsys || "$profile" == none ]] || die "--profile must be nsys or none"
for value in "$size_mib" "$p2p_size_mib" "$rounds"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "Sizes and rounds must be positive integers"
done
green_tag=
if $green_ag; then green_tag+="-green-ag"; fi
if $green_rs; then green_tag+="-green-rs"; fi
output_dir="${output_dir:-$repo_root/results/gb200/nvls-collective-qos/p2p/$profile-${size_mib}MiB-${p2p_size_mib}MiB-per-peer$green_tag-$(date +%y%m%d-%H%M%S)}"
[[ "$output_dir" == /* ]] || output_dir="$PWD/$output_dir"
if [[ -n "$nccl_lib" && "$nccl_lib" != /* ]]; then nccl_lib="$PWD/$nccl_lib"; fi

visible_devices="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
[[ -n "$visible_devices" ]] || die "Four CUDA-visible GPUs are required"
IFS=, read -r -a devices <<< "$visible_devices"
(( ${#devices[@]} >= 4 )) || die "Four CUDA-visible GPUs are required"
visible="$(IFS=,; printf '%s' "${devices[*]:0:4}")"

if ! $dry_run; then
    if [[ "$profile" == nsys ]]; then
        command -v "$nsys" >/dev/null || die "Set NSYS_BIN to the Nsight Systems executable"
    fi
    [[ -z "$nccl_lib" || -r "$nccl_lib" ]] || die "NCCL library not readable: $nccl_lib"
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir"
fi
if [[ -n "$green_tag" ]]; then
    cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    green_lib="$output_dir/green_context.so"
    green_build=(
        "${CXX:-c++}" -std=c++17 -O2 -shared -fPIC "-I$cuda_home/include" "$reference_dir/green_context.cc"
        "-L$cuda_home/lib64/stubs" -lcuda -o "$green_lib"
    )
    if $dry_run; then
        printf '%q ' "${green_build[@]}"
        printf '\n'
    else
        "${green_build[@]}"
    fi
fi

for mode in "${workloads[@]}"; do
    case_dir="$output_dir/$mode"
    report_prefix="$case_dir/p2p-${mode}-ag-rs-${size_mib}MiB-${p2p_size_mib}MiB-per-peer-${rounds}rounds${green_tag}"
    read_enable=0
    if [[ "$mode" == pull ]]; then read_enable=1; fi
    worker=(
        env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_CTA_POLICY -u NCCL_SYM_CTAS
        -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_MIN_NCHANNELS -u NCCL_MAX_NCHANNELS -u NCCL_NCHANNELS
        CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0 TORCH_NCCL_USE_COMM_NONBLOCKING=0
        NCCL_COMM_SPLIT_SHARE_RESOURCES=0 NCCL_LAUNCH_ORDER_IMPLICIT=1
        NCCL_P2P_DISABLE=0 NCCL_P2P_USE_CUDA_MEMCPY=0 NCCL_P2P_LL_THRESHOLD=0 "NCCL_P2P_READ_ENABLE=$read_enable"
        NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 NCCL_SYM_TMA_ENABLE=0
        NCCL_SYM_CE_THRESHOLD=9223372036854775807 'NCCL_SYM_KERNEL=allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
        NCCL_SYM_AG_STMC_PAUSE_CYCLES=0 NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING,P2P "NCCL_DEBUG_FILE=$case_dir/nccl-%h-%p.log"
    )
    benchmark=(
        "$script_dir/benchmark_p2p.py" --workload "$mode" --output-dir "$case_dir"
        --size-mib "$size_mib" --p2p-size-mib "$p2p_size_mib" --rounds "$rounds"
    )
    if [[ -n "$nccl_lib" ]]; then
        worker+=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}")
        benchmark+=(--nccl-lib "$nccl_lib")
    fi
    if [[ -n "$green_tag" ]]; then benchmark+=(--green-lib "$green_lib"); fi
    if $green_ag; then benchmark+=(--green-ag); fi
    if $green_rs; then benchmark+=(--green-rs); fi
    command=(
        "${worker[@]}" uv run --active --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4
        "${benchmark[@]}"
    )
    if [[ "$profile" == nsys ]]; then
        command=(
            "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=none --stats=false
            --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$reference_dir/gb200-hbm-nvlink.config"
            --gpu-metrics-frequency=20000 --capture-range=cudaProfilerApi --capture-range-end=stop
            --output="$report_prefix" "${command[@]}" --profile
        )
    fi
    command=(env CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$visible" "${command[@]}")

    if $dry_run; then
        printf '%q ' "${command[@]}"
        printf '\n'
        continue
    fi
    mkdir -- "$case_dir"
    { printf '%q ' "${command[@]}"; printf '\n'; } >"$case_dir/command.txt"
    "${command[@]}" 2>&1 | tee "$case_dir/benchmark.log"
    [[ -s "$case_dir/summary.json" ]] || die "Missing timing summary for $mode"
    [[ "$profile" != nsys || -s "${report_prefix}.nsys-rep" ]] || die "Missing Nsight Systems report at ${report_prefix}.nsys-rep"
done
