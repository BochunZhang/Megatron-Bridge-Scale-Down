#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

nccl_ep_version="$1"
shift
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
reference_dir="$repo_root/examples/gb200/nvls-collective-gemm-background"
size_mib=1024
rounds=10
profile=nsys
green_ag=0
green_rs=0
output_dir=
nccl_lib="${NCCL_LIB:-}"
nccl_ep_home=
nsys="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"
dry_run=false

usage() {
    printf 'Usage: %s [--size-mib N] [--rounds N] [--profile nsys|none]\n' "${0##*/}"
    cat <<'USAGE'
       [--green-ag [SMS]] [--green-rs [SMS]] [--nccl-ep-home DIR]
       [--nccl-lib PATH] [--output-dir DIR] [--dry-run]

Compare a BF16 MoE forward alone and with AG, RS, or AG+RS at dispatch or
combine. Four local GPUs, 4096 tokens and 16 experts per GPU, fixed routing.
The default is 1024 MiB each for full AG output and RS input per GPU and
10 measured rounds per case. A bare --green-ag or --green-rs uses NCCL's
CTA model. An explicit SM count selects a fixed partition.
Use the active CUDA environment with Transformer Engine 2.21 NCCL-EP support.
Set NSYS_BIN to select Nsight Systems or use --profile none for timing.
USAGE
    printf 'This launcher requires NCCL-EP %s.\n' "$nccl_ep_version"
}

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --green-ag|--green-rs)
            green_option="$1"
            green_value=auto
            if [[ -n "${2:-}" && "$2" != --* && "$2" != -h ]]; then
                [[ "$2" =~ ^(0|[1-9][0-9]*)$ ]] || die "$green_option needs a nonnegative SM count"
                green_value="$2"
                shift
            fi
            if [[ "$green_option" == --green-ag ]]; then green_ag="$green_value"; else green_rs="$green_value"; fi
            shift;;
        --size-mib|--rounds|--profile|--nccl-lib|--nccl-ep-home|--output-dir)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --size-mib) size_mib="$2";;
                --rounds) rounds="$2";;
                --profile) profile="$2";;
                --nccl-lib) nccl_lib="$2";;
                --nccl-ep-home) nccl_ep_home="$2";;
                --output-dir) output_dir="$2";;
            esac
            shift 2;;
        --dry-run) dry_run=true; shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown argument: $1";;
    esac
done
[[ "$size_mib" =~ ^[1-9][0-9]*$ && "$rounds" =~ ^[1-9][0-9]*$ ]] || die "--size-mib and --rounds must be positive integers"
[[ "$profile" == nsys || "$profile" == none ]] || die "--profile must be nsys or none"
green_tag=
if [[ "$green_ag" != 0 ]]; then green_tag+="-green-ag$green_ag"; fi
if [[ "$green_rs" != 0 ]]; then green_tag+="-green-rs$green_rs"; fi
output_dir="${output_dir:-$repo_root/results/gb200/nvls-collective-qos/nccl-ep-$nccl_ep_version/$profile-${size_mib}MiB$green_tag-$(date +%y%m%d-%H%M%S)}"
[[ "$output_dir" == /* ]] || output_dir="$PWD/$output_dir"
report_prefix="$output_dir/ag-rs-nccl-ep-${nccl_ep_version}-all-cases-${size_mib}MiB-${rounds}rounds${green_tag}"

visible_devices="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
[[ -n "$visible_devices" ]] || die "Four CUDA-visible GPUs are required"
IFS=, read -r -a devices <<< "$visible_devices"
(( ${#devices[@]} >= 4 )) || die "Four CUDA-visible GPUs are required"
visible="$(IFS=,; printf '%s' "${devices[*]:0:4}")"
worker=(
    env -u NCCL_PROTO -u NCCL_CTA_POLICY -u NCCL_SYM_CTAS
    -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_MIN_NCHANNELS -u NCCL_MAX_NCHANNELS -u NCCL_NCHANNELS
    CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0
    TORCH_NCCL_USE_COMM_NONBLOCKING=0 NCCL_COMM_SPLIT_SHARE_RESOURCES=0 NCCL_LAUNCH_ORDER_IMPLICIT=1
    NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 NCCL_SYM_TMA_ENABLE=0
    # Match Bridge's fallback for collectives with unregistered buffers during NCCL-EP bootstrap.
    'NCCL_ALGO=AllGather:Ring;ReduceScatter:Ring'
    NCCL_SYM_CE_THRESHOLD=9223372036854775807 'NCCL_SYM_KERNEL=allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
    NCCL_SYM_AG_STMC_PAUSE_CYCLES=0 NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING "NCCL_DEBUG_FILE=$output_dir/nccl-%h-%p.log"
)
benchmark=(
    "$script_dir/benchmark_ag_nccl_ep.py" --nccl-ep-version "$nccl_ep_version"
    --output-dir "$output_dir" --size-mib "$size_mib" --rounds "$rounds"
)
if [[ -n "$nccl_ep_home" ]]; then
    [[ "$nccl_ep_home" == /* ]] || nccl_ep_home="$PWD/$nccl_ep_home"
    benchmark+=(--nccl-ep-home "$nccl_ep_home")
fi
if [[ -n "$nccl_lib" ]]; then
    [[ "$nccl_lib" == /* ]] || nccl_lib="$PWD/$nccl_lib"
    worker+=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}")
    benchmark+=(--nccl-lib "$nccl_lib")
fi
if [[ -n "$green_tag" ]]; then
    cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    green_lib="$output_dir/green_context.so"
    green_build=(
        "${CXX:-c++}" -std=c++17 -O2 -shared -fPIC "-I$cuda_home/include" "$reference_dir/green_context.cc"
        "-L$cuda_home/lib64/stubs" -lcuda -o "$green_lib"
    )
    benchmark+=(--green-lib "$green_lib")
    if [[ "$green_ag" != 0 ]]; then
        benchmark+=(--green-ag)
        if [[ "$green_ag" != auto ]]; then benchmark+=("$green_ag"); fi
    fi
    if [[ "$green_rs" != 0 ]]; then
        benchmark+=(--green-rs)
        if [[ "$green_rs" != auto ]]; then benchmark+=("$green_rs"); fi
    fi
fi
command=("${worker[@]}" uv run --active --no-sync python -m torch.distributed.run --standalone --nproc-per-node=4 "${benchmark[@]}")
if [[ "$profile" == nsys ]]; then
    command=(
        "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=none --stats=false
        --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$reference_dir/gb200-hbm-nvlink.config"
        --gpu-metrics-frequency=20000 --capture-range=cudaProfilerApi --capture-range-end=stop
        --output="$report_prefix" "${command[@]}" --profile
    )
fi
command=(env CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$visible" "${command[@]}")

show_commands() {
    if [[ -n "$green_tag" ]]; then
        printf '%q ' "${green_build[@]}"
        printf '\n'
    fi
    printf '%q ' "${command[@]}"
    printf '\n'
}

if $dry_run; then
    show_commands
    exit 0
fi
if [[ "$profile" == nsys ]]; then
    command -v "$nsys" >/dev/null || die "Set NSYS_BIN to the Nsight Systems executable"
fi
[[ -z "$nccl_lib" || -r "$nccl_lib" ]] || die "NCCL library not readable: $nccl_lib"
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir"
show_commands >"$output_dir/command.txt"
if [[ -n "$green_tag" ]]; then
    "${green_build[@]}"
fi
"${command[@]}" 2>&1 | tee "$output_dir/benchmark.log"
[[ -s "$output_dir/summary.json" ]] || die "Missing timing summary"
[[ "$profile" != nsys || -s "${report_prefix}.nsys-rep" ]] || die "Missing Nsight Systems report at ${report_prefix}.nsys-rep"
