#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<'USAGE'
Profile concurrent symmetric AllGather and ReduceScatter, with and without BF16 GEMM.
The selected GPUs must belong to the same NVLink multicast domain on one host.
The launcher resets their GPU clock locks with nvidia-smi before profiling.

  --gpus LIST         nvidia-smi GPU indices (default: CUDA_VISIBLE_DEVICES or 0,1,2,3)
  --gemm              Run only with background GEMM
  --no-gemm           Run only without background GEMM
  --gemm-shape M,N,K  BF16 GEMM shape (default: 4096,8192,7168)
  --size-mib N        Full AG output and full RS input per rank (default: 1024)
  --sample-khz N      GPU metric sampling rate in kHz, 1-200 (default: 20)
  --metrics-set SET   Nsight metric set alias or file:PATH
  --nsys PATH         Override NSYS_BIN or NsightSystems-2026.6.1/bin/nsys
  --nccl-lib PATH     Preload this libnccl.so.2 (or set NCCL_LIB)
  --dry-run           Show commands without touching GPUs or creating files
  -h, --help
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
gpus="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
nsys="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"
nccl_lib="${NCCL_LIB:-}"
metrics_set="file:$script_dir/../hbm-conflict/gb200-ce-hbm-metrics.config"
shape=4096,8192,7168
size_mib=1024
sample_khz=20
mode=
dry_run=false

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift ;;
        --gemm|--no-gemm)
            [[ -z "$mode" || "$mode" == "${1#--}" ]] || die "--gemm and --no-gemm are mutually exclusive"
            mode="${1#--}"
            shift
            ;;
        --gpus|--gemm-shape|--size-mib|--sample-khz|--metrics-set|--nsys|--nccl-lib)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --gpus) gpus="$2" ;;
                --gemm-shape) shape="$2" ;;
                --size-mib) size_mib="$2" ;;
                --sample-khz) sample_khz="$2" ;;
                --metrics-set) metrics_set="$2" ;;
                --nsys) nsys="$2" ;;
                --nccl-lib) nccl_lib="$2" ;;
            esac
            shift 2
            ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

[[ "$gpus" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))+$ ]] || die "--gpus needs at least two numeric GPU indices"
IFS=, read -r -a gpu_list <<<"$gpus"
ranks="${#gpu_list[@]}"
[[ "$(printf '%s\n' "${gpu_list[@]}" | sort -u | wc -l)" -eq "$ranks" ]] || die "--gpus must list distinct GPUs"
[[ "$shape" =~ ^[1-9][0-9]*,[1-9][0-9]*,[1-9][0-9]*$ ]] || die "--gemm-shape must be M,N,K"
[[ "$size_mib" =~ ^[1-9][0-9]{0,8}$ ]] || die "--size-mib must be a positive integer"
(( (size_mib * 1048576) % (2 * ranks) == 0 )) || die "--size-mib must split evenly into $ranks BF16 shards"
[[ "$sample_khz" =~ ^[1-9][0-9]{0,2}$ ]] && (( sample_khz <= 200 )) || die "--sample-khz must be in 1..200"
frequency_hz=$((sample_khz * 1000))
[[ -z "$nccl_lib" || "$nccl_lib" == /* ]] || nccl_lib="$PWD/$nccl_lib"
[[ "$nsys" != */* || "$nsys" == /* ]] || nsys="$PWD/$nsys"
[[ "$metrics_set" != file:* || "${metrics_set#file:}" == /* ]] || metrics_set="file:$PWD/${metrics_set#file:}"

cuda_visible="$gpus"
if ! $dry_run; then
    command -v "$nsys" >/dev/null || die "Nsight Systems not found at $nsys (use --nsys PATH)"
    command -v nvidia-smi >/dev/null || die "nvidia-smi is required"
    command -v uv >/dev/null || die "uv is required"
    [[ -z "$nccl_lib" || -r "$nccl_lib" ]] || die "cannot read NCCL library: $nccl_lib"
    [[ "$metrics_set" != file:* || -r "${metrics_set#file:}" ]] || die "cannot read metric set: $metrics_set"
    nsys_version="$("$nsys" --version)"
    # Match CUDA workers to the physical GPUs selected for clock reset and profiling.
    uuids=()
    for gpu in "${gpu_list[@]}"; do
        uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" || die "cannot identify GPU $gpu"
        [[ "$uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || die "invalid UUID for GPU $gpu: $uuid"
        uuids+=("$uuid")
    done
    cuda_visible="$(IFS=,; echo "${uuids[*]}")"
fi

run() {
    if $dry_run; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

timestamp="$(date +%y%m%d-%H%M%S)"
results_root="$repo_root/results/gb200/nvls-collective-gemm-background"
modes=(no-gemm gemm)
[[ -z "$mode" ]] || modes=("$mode")

for mode in "${modes[@]}"; do
    case_dir="$results_root/ag-rs-${size_mib}MiB-${mode}-mnk${shape//,/x}-${sample_khz}kHz-gpu${ranks}-${timestamp}"
    reset_clocks=(nvidia-smi -i "$gpus" --reset-gpu-clocks)
    worker=(
        env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_SYM_CTAS -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_CTA_POLICY
        -u NCCL_MIN_NCHANNELS -u NCCL_MAX_NCHANNELS -u NCCL_NCHANNELS
        "CUDA_DEVICE_ORDER=PCI_BUS_ID" "CUDA_VISIBLE_DEVICES=$cuda_visible" CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0
        "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}" TORCH_NCCL_USE_COMM_NONBLOCKING=0
        NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 NCCL_SYM_TMA_ENABLE=0
        NCCL_SYM_CE_THRESHOLD=9223372036854775807 NCCL_LAUNCH_ORDER_IMPLICIT=1
        NCCL_SYM_AG_STMC_PAUSE_CYCLES=0 NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0
        'NCCL_SYM_KERNEL=allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
        NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING
        "NCCL_DEBUG_FILE=$case_dir/nccl-%h-%p.log"
    )
    nccl_args=()
    if [[ -n "$nccl_lib" ]]; then
        worker+=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}")
        nccl_args=(--nccl-lib "$nccl_lib")
    fi
    profile=(
        "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=none
        --gpu-metrics-devices="$gpus" --gpu-metrics-set="$metrics_set" --gpu-metrics-frequency="$frequency_hz"
        --capture-range=cudaProfilerApi --capture-range-end=stop --output="$case_dir/trace"
        "${worker[@]}" uv run --active --no-sync python -m torch.distributed.run --standalone --nproc_per_node="$ranks"
        "$script_dir/benchmark.py" --size-mib "$size_mib" --gemm-shape "$shape" "--$mode" --output-dir "$case_dir"
        --frequency-hz "$frequency_hz" "${nccl_args[@]+"${nccl_args[@]}"}"
    )
    export_sqlite=("$nsys" export --type=sqlite --output="$case_dir/trace.sqlite" "$case_dir/trace.nsys-rep")
    analyse=(
        uv run --active --no-sync python "$script_dir/analyse_nsys.py" --sqlite "$case_dir/trace.sqlite"
        --size-mib "$size_mib" --ranks "$ranks" --mode "$mode" --frequency-hz "$frequency_hz" --output-dir "$case_dir"
    )
    if $dry_run; then
        run "${reset_clocks[@]}"
        run "${profile[@]}"
        run "${export_sqlite[@]}"
        run "${analyse[@]}"
        continue
    fi
    mkdir -p -- "$results_root"
    mkdir -- "$case_dir" || die "cannot create $case_dir"
    printf '%s\n' "$nsys_version" >"$case_dir/nsys-version.txt"
    printf '%q ' "${profile[@]}" >"$case_dir/command.txt"
    printf '\n' >>"$case_dir/command.txt"
    "${reset_clocks[@]}" 2>&1 | tee "$case_dir/clock-reset.log" || die "clock reset failed on GPUs $gpus"
    echo "=== $case_dir"
    "${profile[@]}" 2>&1 | tee "$case_dir/run.log"
    [[ -s "$case_dir/trace.nsys-rep" ]] || die "Nsight wrote no report in $case_dir"
    "${export_sqlite[@]}"
    "${analyse[@]}" 2>&1 | tee "$case_dir/analysis.log"
done
