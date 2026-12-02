#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

nccl_ep_version="$1"
shift
launcher_args=("$nccl_ep_version" "$@")
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
reference_dir="$repo_root/examples/gb200/nvls-collective-gemm-background"
total_gpus=4
nnodes="${NNODES:-}"
node_rank="${NODE_RANK:-${RANK:-}}"
master_addr="${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}"
master_port="${MASTER_PORT:-29500}"
size_mib=1024
rounds=10
profile=nsys
copy_engine=false
tma_ag=false
ep_mode=default
green_ag=0
green_rs=0
case_names=(moe-only ag-dispatch ag-combine rs-dispatch rs-combine ag-rs-dispatch ag-rs-combine)
case_id=
log_dir=
suite=true
output_dir=
nccl_lib="${NCCL_LIB:-}"
nccl_ep_home=
nsys="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"
dry_run=false

usage() {
    printf 'Usage: %s [--size-mib N] [--rounds N] [--profile nsys|none]\n' "${0##*/}"
    cat <<'USAGE'
       [--gpus N] [--nnodes N] [--node-rank N] [--master-addr ADDR] [--master-port PORT]
       [--copy-engine | --tma-ag] [--green-ag [SMS]] [--green-rs [SMS]] [--nccl-ep-home DIR]
       [--suite | --all-cases] [--case-id NN] [--fused | --wait] [--log-dir DIR]
       [--nccl-lib PATH] [--output-dir DIR] [--dry-run]

Compare a BF16 MoE forward alone and with AG, RS, or AG+RS at dispatch or
combine. Default: four GPUs on one host, 4096 tokens and 16 experts per GPU.
--gpus counts GPUs across all hosts. Above four GPUs, use four per host
unless --nnodes or NNODES specifies a different equal split. For multi-host
runs, launch once per host within the same NVLink multicast domain.
The default is 1024 MiB each for full AG output and RS input per GPU and
10 measured rounds per case. A bare --green-ag or --green-rs uses NCCL's
CTA model. An explicit SM count selects a fixed partition.
AG uses AllGather_STMC by default. --copy-engine selects multicast Copy Engine
AG and supports --green-rs. --tma-ag selects AllGather_TmaSTMC.
The default (--suite) runs all numbered cases as separate jobs.
--case-id selects one numbered case. --all-cases puts all cases in one job.
--fused selects TE fused prepare and dispatch in one NVLink domain.
--wait splits EP prepare and dispatch and orders the target EP phase after AG launch.
--wait requires a kernel-based AllGather for cases with AG.
--log-dir sets the common parent of the case output directories.
Use the active CUDA environment with Transformer Engine 2.21 NCCL-EP support.
Set NSYS_BIN to select Nsight Systems or use --profile none for timing.
USAGE
    local index
    for index in "${!case_names[@]}"; do
        printf '  %02d  %s\n' "$((index + 1))" "${case_names[$index]}"
    done
    printf 'This launcher requires NCCL-EP %s.\n' "$nccl_ep_version"
}

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --suite) suite=true; shift;;
        --all-cases) suite=false; shift;;
        --copy-engine) copy_engine=true; shift;;
        --tma-ag) tma_ag=true; shift;;
        --fused|--wait)
            selected_mode="${1#--}"
            [[ "$ep_mode" == default || "$ep_mode" == "$selected_mode" ]] || die "--fused and --wait are mutually exclusive"
            ep_mode="$selected_mode"
            shift;;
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
        --gpus|--nnodes|--node-rank|--master-addr|--master-port|--size-mib|--rounds|--profile|--nccl-lib|--nccl-ep-home|--output-dir)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --gpus) total_gpus="$2";;
                --nnodes) nnodes="$2";;
                --node-rank) node_rank="$2";;
                --master-addr) master_addr="$2";;
                --master-port) master_port="$2";;
                --size-mib) size_mib="$2";;
                --rounds) rounds="$2";;
                --profile) profile="$2";;
                --nccl-lib) nccl_lib="$2";;
                --nccl-ep-home) nccl_ep_home="$2";;
                --output-dir) output_dir="$2";;
            esac
            shift 2;;
        --case-id|--log-dir)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            if [[ "$1" == --case-id ]]; then case_id="$2"; else log_dir="$2"; fi
            shift 2;;
        --dry-run) dry_run=true; shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown argument: $1";;
    esac
done
if [[ "$ep_mode" == default && "${NVTE_EP_FUSED_PREPARE_DISPATCH:-}" == 1* ]]; then
    ep_mode=fused
fi
case_name=
case_stem=
if [[ -n "$case_id" ]]; then
    [[ "$case_id" =~ ^[0-9]{2}$ ]] || die "--case-id needs two digits"
    (( 10#$case_id >= 1 && 10#$case_id <= ${#case_names[@]} )) || die "--case-id must be between 01 and 07"
    case_name="${case_names[$((10#$case_id - 1))]}"
    case_stem="$case_id-$case_name-nccl-ep-$nccl_ep_version"
elif $suite && [[ -n "$output_dir" ]]; then
    die "Use --log-dir for the suite output root, or --all-cases for a single --output-dir"
fi
[[ "$size_mib" =~ ^[1-9][0-9]{0,8}$ && "$rounds" =~ ^[1-9][0-9]*$ ]] || die "--size-mib and --rounds must be positive integers"
[[ "$profile" == nsys || "$profile" == none ]] || die "--profile must be nsys or none"
! $copy_engine || ! $tma_ag || die "--copy-engine and --tma-ag are mutually exclusive"
! $copy_engine || [[ "$green_ag" == 0 ]] || die "--green-ag needs the AllGather CUDA kernel path"
if [[ "$ep_mode" == wait && "$copy_engine" == true && ( -z "$case_id" || "$case_name" == ag-* ) ]]; then
    die "--wait requires a kernel-based AllGather when the case includes AG"
fi
[[ "$total_gpus" =~ ^[1-9][0-9]{0,5}$ ]] && (( total_gpus >= 3 )) || die "NCCL multicast collectives require at least three GPUs"
if [[ -z "$nnodes" ]]; then
    nnodes=1
    if (( total_gpus > 4 )); then
        (( total_gpus % 4 == 0 )) || die "--gpus must be a multiple of four above four GPUs, or set --nnodes for an equal split"
        nnodes=$((total_gpus / 4))
    fi
fi
[[ "$nnodes" =~ ^[1-9][0-9]{0,5}$ ]] && (( total_gpus % nnodes == 0 )) \
    || die "--gpus ($total_gpus) must divide evenly across the requested hosts ($nnodes)"
gpus_per_host=$((total_gpus / nnodes))
(( (size_mib * 1048576) % (2 * total_gpus) == 0 )) || die "--size-mib must split evenly into $total_gpus BF16 shards"
rendezvous=(--standalone)
if (( nnodes > 1 )); then
    [[ -n "$node_rank" ]] || die "multi-host runs need --node-rank, NODE_RANK or RANK"
    [[ -n "$master_addr" && "$master_addr" != localhost && "$master_addr" != 127.* && "$master_addr" != ::1 ]] \
        || die "multi-host runs need a reachable --master-addr, MASTER_ADDR or DLC_MASTER_ADDR"
    [[ "$master_port" =~ ^[1-9][0-9]{0,4}$ ]] && (( master_port <= 65535 )) || die "--master-port must be in 1..65535"
    if $suite && [[ -z "$case_id" ]]; then
        (( master_port + ${#case_names[@]} - 1 <= 65535 )) || die "--master-port leaves too few ports for the suite"
    fi
    rendezvous=(--nnodes="$nnodes" --node-rank="$node_rank" --master-addr="$master_addr" --master-port="$master_port")
fi
node_rank="${node_rank:-0}"
[[ "$node_rank" =~ ^(0|[1-9][0-9]{0,5})$ ]] && (( node_rank < nnodes )) \
    || die "node rank must be in 0..$((nnodes - 1))"

if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    [[ -n "$CUDA_VISIBLE_DEVICES" ]] || die "Need $gpus_per_host CUDA-visible GPUs per host"
    IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
    (( ${#devices[@]} >= gpus_per_host )) || die "Need $gpus_per_host CUDA-visible GPUs per host"
else
    devices=()
    for (( gpu = 0; gpu < gpus_per_host; ++gpu )); do
        devices+=("$gpu")
    done
fi
visible="$(IFS=,; printf '%s' "${devices[*]:0:gpus_per_host}")"

gloo_ifname="${GLOO_SOCKET_IFNAME:-${GLOO_IFNAME:-}}"
if $dry_run; then
    preferred=eth0
    if (( nnodes > 1 )); then preferred=bond1; fi
    gloo_ifname="${gloo_ifname:-$preferred}"
else
    # shellcheck source=../../../scripts/scale-down/common/gloo_socket_ifname.sh
    source "$repo_root/scripts/scale-down/common/gloo_socket_ifname.sh"
    export GLOO_SOCKET_IFNAME="$gloo_ifname"
    resolve_gloo_socket_ifname "$nnodes" >&2
    gloo_ifname="$GLOO_SOCKET_IFNAME"
fi
(( nnodes == 1 )) || [[ "$gloo_ifname" != lo ]] || die "multi-host Gloo needs a non-loopback interface"

transport_tag=
sym_kernel='allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
sym_tma_enable=0
ce_threshold=9223372036854775807
if $copy_engine; then
    transport_tag=-copy-engine
    sym_kernel='reducescatter:ReduceScatter_LDMC'
    ce_threshold=0
elif $tma_ag; then
    transport_tag=-tma-ag
    sym_kernel='allgather:AllGather_TmaSTMC;reducescatter:ReduceScatter_LDMC'
    sym_tma_enable=1
fi
green_tag=
if [[ "$green_ag" != 0 ]]; then green_tag+="-green-ag$green_ag"; fi
if [[ "$green_rs" != 0 ]]; then green_tag+="-green-rs$green_rs"; fi
mode_tag=
if [[ "$ep_mode" != default ]]; then mode_tag="-$ep_mode"; fi
gpu_tag=
if (( total_gpus != 4 )); then gpu_tag="-gpu$total_gpus"; fi
if [[ -z "$output_dir" ]]; then
    run_time="${RUN_TIME:-}"
    if [[ -z "$run_time" ]] && (( nnodes > 1 )) && ! $dry_run; then
        (( master_port > 1 )) || die "default multi-host output uses master-port - 1 to agree on the run ID"
        run_time="$(
            # shellcheck source=../../../scripts/scale-down/common/run_timestamp_and_logs.sh
            source "$repo_root/scripts/scale-down/common/run_timestamp_and_logs.sh"
            export NNODES="$nnodes" NODE_RANK="$node_rank" MASTER_ADDR="$master_addr" MASTER_PORT="$((master_port - 1))"
            # Use the same active Python environment as the benchmark.
            if [[ -n "${VIRTUAL_ENV:-}" ]]; then export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"; fi
            resolve_run_time >&2
            printf '%s\n' "$RUN_TIME"
        )"
    fi
    run_time="${run_time:-$(date +%y%m%d-%H%M%S)}"
    if $suite && [[ -z "$case_id" ]]; then
        # Share the suite timestamp across children and use a fresh rendezvous port for each case.
        export RUN_TIME="$run_time"
        port="$master_port"
        for index in "${!case_names[@]}"; do
            printf -v child_id '%02d' "$((index + 1))"
            "$BASH" "$script_dir/run_nccl_ep_common.sh" "${launcher_args[@]}" \
                --case-id "$child_id" --master-port "$port"
            if (( nnodes > 1 )); then port=$((port + 1)); fi
        done
        exit 0
    fi
    if [[ -n "$case_id" ]]; then
        # Use -tma for the suite root and retain -tma-ag in case and report names.
        log_dir="${log_dir:-$repo_root/results/gb200/nvls-collective-qos/nccl-ep-suite-${total_gpus}gpu${transport_tag%-ag}}"
    else
        log_dir="${log_dir:-$repo_root/results/gb200/nvls-collective-qos/nccl-ep-$nccl_ep_version}"
    fi
    output_dir="$log_dir/${case_stem:+$case_stem-}$profile-${size_mib}MiB$transport_tag$green_tag$gpu_tag-$run_time"
fi
if [[ -n "$mode_tag" ]]; then
    output_dir="${output_dir%/}"
    if [[ "$output_dir" != *"$mode_tag" ]]; then output_dir+="$mode_tag"; fi
fi
[[ "$output_dir" == /* ]] || output_dir="$PWD/$output_dir"
node_tag=
if (( nnodes > 1 )); then
    output_dir="$output_dir/node$node_rank"
    if [[ -n "$case_id" ]]; then node_tag="-node$node_rank"; fi
fi
report_stem="${case_stem:-ag-rs-nccl-ep-${nccl_ep_version}-all-cases}"
report_prefix="$output_dir/$report_stem-${size_mib}MiB-${rounds}rounds$transport_tag$green_tag${case_stem:+$gpu_tag}$node_tag$mode_tag"

worker=(
    env -u NCCL_PROTO -u NCCL_CTA_POLICY -u NCCL_SYM_CTAS
    -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_MIN_NCHANNELS -u NCCL_MAX_NCHANNELS -u NCCL_NCHANNELS
    CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0
    "GLOO_SOCKET_IFNAME=$gloo_ifname" "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-$gloo_ifname}"
    TORCH_NCCL_USE_COMM_NONBLOCKING=0 NCCL_COMM_SPLIT_SHARE_RESOURCES=0 NCCL_LAUNCH_ORDER_IMPLICIT=1
    NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 "NCCL_SYM_TMA_ENABLE=$sym_tma_enable"
    # Match Bridge's fallback for collectives with unregistered buffers during NCCL-EP bootstrap.
    'NCCL_ALGO=AllGather:Ring;ReduceScatter:Ring'
    "NCCL_SYM_CE_THRESHOLD=$ce_threshold" "NCCL_SYM_KERNEL=$sym_kernel"
    NCCL_SYM_AG_STMC_PAUSE_CYCLES=0 NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING "NCCL_DEBUG_FILE=$output_dir/nccl-%h-%p.log"
)
if (( nnodes > 1 )); then
    worker+=(NCCL_MNNVL_ENABLE=1 NCCL_CUMEM_ENABLE=1)
fi
benchmark=(
    "$script_dir/benchmark_ag_nccl_ep.py" --nccl-ep-version "$nccl_ep_version"
    --output-dir "$output_dir" --gpus "$total_gpus" --size-mib "$size_mib" --rounds "$rounds"
)
if [[ -n "$case_id" ]]; then
    benchmark+=(--case-id "$case_id" --case "$case_name")
fi
if [[ "$ep_mode" != default ]]; then
    benchmark+=("--$ep_mode")
fi
if $copy_engine; then
    worker+=("NCCL_CE_COLL_AG_MULTICAST_THRESHOLD=$((size_mib * 1048576 / total_gpus))" NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1)
    benchmark+=(--copy-engine)
elif $tma_ag; then
    benchmark+=(--tma-ag)
fi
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
command=(
    "${worker[@]}" uv run --active --no-sync python -m torch.distributed.run
    "${rendezvous[@]}" --nproc-per-node="$gpus_per_host" "${benchmark[@]}"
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

show_commands() {
    if [[ -n "$green_tag" ]]; then
        printf '%q ' "${green_build[@]}"
        printf '\n'
    fi
    printf '%q ' "${command[@]}"
    printf '\n'
}

if [[ -n "$case_id" ]]; then printf '%s -> %s\n' "$case_stem" "$output_dir" >&2; fi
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
if (( node_rank == 0 )); then
    [[ -s "$output_dir/summary.json" ]] || die "Missing timing summary"
fi
[[ "$profile" != nsys || -s "${report_prefix}.nsys-rep" ]] || die "Missing Nsight Systems report at ${report_prefix}.nsys-rep"
