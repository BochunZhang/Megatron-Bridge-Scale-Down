#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    if [[ "$mode" == ce ]]; then
        cat <<'USAGE'
Trace GPU 2 GEMMs alongside HBM-source copy-engine multicast AllGather.

Usage: bash run_ce_gemm_sweep.sh [options]
  --gpus IDS          GPU indices in PCI order, including GPU 2 (default: 0,1,2,3)
  --size-mib N        Full AllGather output per GPU (default: 4096 MiB)
  --lead-us N         Delay before GEMM to allow CE synchronization (default: 100 us)
  --nccl-lib PATH     libnccl.so.2 to preload (default: PyTorch's NCCL)
USAGE
    else
        cat <<'USAGE'
Profile standalone FP32-output GEMMs on one GB200 GPU.

Usage: bash run_gemm_sweep.sh {ncu|nsys} [options]
  --gpu N             Physical GPU ID in PCI order (default: 2)
  --ncu PATH          Nsight Compute 2026.4 executable (also NCU_BIN)
USAGE
    fi
    cat <<'USAGE'
  --nsys PATH         Nsight Systems 2026.6.1 executable (also NSYS_BIN)
  --sizes LIST        Comma-separated powers of two from 1 to 16384 (default: all)
  --dtypes DTYPE...   Input formats to run (default: bf16 mxfp8 nvfp4)
  --warmup N          Warmup GEMMs per shape (default: 5)
  --gemm-rounds N     Measured GEMMs per shape (default: 1 for ncu, 8 for nsys)
  --output-dir DIR    New results directory
  --dry-run           Show capture commands without starting jobs
  -h, --help          Show this help

The profiler traces torchrun and its workers. Each case saves a raw report,
workload metadata and logs for local analysis.
USAGE
}

die() { printf 'error: %s\n' "$*" >&2; exit 2; }
show_command() { printf '%q ' "$@"; printf '\n'; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
mode="${1:-}"
case "$mode" in
    ncu|nsys|ce) shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die 'select ncu or nsys' ;;
esac

gpu=2 gpus=0,1,2,3 size_mib=4096 lead_us=100 nccl_lib=""
warmup=5 gemm_rounds="" output_dir="" dry_run=false
sizes=1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384
dtypes=(bf16 mxfp8 nvfp4)
ncu_bin="${NCU_BIN:-$repo_root/NVIDIA-Nsight-Compute-2026.4/ncu}"
nsys_bin="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift ;;
        --dtypes)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 needs at least one dtype"
            shift
            dtypes=()
            while (( $# )) && [[ "$1" != -* ]]; do
                case "$1" in
                    bf16|mxfp8|nvfp4) dtypes+=("$1") ;;
                    *) die "unknown dtype $1" ;;
                esac
                shift
            done
            ;;
        --gpu|--gpus|--size-mib|--lead-us|--nccl-lib|--ncu|--nsys|--sizes|--warmup|--gemm-rounds|--output-dir)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --gpu) [[ "$mode" != ce ]] || die 'use --gpus for the CE sweep'; gpu="$2" ;;
                --gpus) gpus="$2" ;;
                --size-mib) size_mib="$2" ;;
                --lead-us) lead_us="$2" ;;
                --nccl-lib) nccl_lib="$2" ;;
                --ncu) ncu_bin="$2" ;;
                --nsys) nsys_bin="$2" ;;
                --sizes) sizes="$2" ;;
                --warmup) warmup="$2" ;;
                --gemm-rounds) gemm_rounds="$2" ;;
                --output-dir) output_dir="$2" ;;
            esac
            case "$1" in
                --gpus|--size-mib|--lead-us|--nccl-lib)
                    [[ "$mode" == ce ]] || die "$1 requires run_ce_gemm_sweep.sh" ;;
            esac
            shift 2 ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done

profiler=nsys profiler_bin="$nsys_bin" group=roofline default_rounds=8
if [[ "$mode" == ncu ]]; then
    profiler=ncu profiler_bin="$ncu_bin" default_rounds=1
fi
gemm_rounds="${gemm_rounds:-$default_rounds}"
[[ "$warmup" =~ ^[1-9][0-9]*$ && "$gemm_rounds" =~ ^[1-9][0-9]*$ ]] \
    || die '--warmup and --gemm-rounds must be positive integers'
[[ "$sizes" =~ ^[1-9][0-9]{0,4}(,[1-9][0-9]{0,4})*$ ]] \
    || die '--sizes needs distinct powers of two from 1 to 16384'
IFS=, read -r -a sweep_values <<< "$sizes"
seen=,
for value in "${sweep_values[@]}"; do
    (( value <= 16384 && (value & (value - 1)) == 0 )) && [[ "$seen" != *",$value,"* ]] \
        || die '--sizes needs distinct powers of two from 1 to 16384'
    seen+="$value,"
done

ranks=1
devices="$gpu"
multicast_threshold=4611686018427387904
if [[ "$mode" == ce ]]; then
    group=hbm-conflict/ce-gemm-sweep
    [[ "$gpus" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || die '--gpus needs numeric GPU IDs'
    IFS=, read -r -a gpu_ids <<< "$gpus"
    ranks="${#gpu_ids[@]}"
    (( ranks >= 3 && ranks <= 255 )) && [[ ",$gpus," == *",$gpu,"* ]] \
        || die "--gpus needs 3 to 255 distinct IDs including GPU $gpu"
    seen=,
    for device in "${gpu_ids[@]}"; do
        [[ "$seen" != *",$device,"* ]] || die "duplicate GPU ID $device"
        seen+="$device,"
    done
    devices="$gpus"
    [[ "$size_mib" =~ ^[1-9][0-9]{0,12}$ ]] && (( size_mib <= (9223372036854775807 >> 20) )) \
        || die '--size-mib needs a positive size in MiB'
    size_bytes=$((size_mib << 20))
    (( size_bytes % ranks == 0 )) || die 'AllGather output bytes must be divisible by the GPU count'
    shard_bytes=$((size_bytes / ranks))
    [[ "$lead_us" =~ ^(0|[1-9][0-9]*)$ ]] || die '--lead-us must be nonnegative'
    if [[ -n "$nccl_lib" ]]; then
        [[ "$nccl_lib" = /* ]] || nccl_lib="$PWD/$nccl_lib"
        $dry_run || [[ -f "$nccl_lib" ]] || die "NCCL library not found at $nccl_lib"
    fi
else
    [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || die '--gpu must be a nonnegative GPU index'
fi

output_dir="${output_dir:-$repo_root/results/gb200/$group/$(date -u +%Y%m%d-%H%M%SZ)-$profiler}"
[[ "$output_dir" = /* ]] || output_dir="$PWD/$output_dir"
[[ "$profiler_bin" != */* || "$profiler_bin" = /* ]] || profiler_bin="$PWD/$profiler_bin"
cd -- "$repo_root"

if ! $dry_run; then
    command -v uv >/dev/null || die 'uv is required'
    command -v "$profiler_bin" >/dev/null || die "$profiler not found at $profiler_bin; pass --$profiler PATH"
    mkdir -p -- "$(dirname -- "$output_dir")"
    mkdir -- "$output_dir" || die 'use a new results directory'
    "$profiler_bin" --version >"$output_dir/$profiler-version.txt" 2>&1
fi
printf 'Results directory %s\n' "$output_dir"

gpu_env=("CUDA_VISIBLE_DEVICES=$devices" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0)
torchrun=(uv run --active --no-sync python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$ranks")
worker="$script_dir/gemm_benchmark.py"
if [[ "$mode" == ce ]]; then
    worker="$script_dir/../hbm-conflict/ce_gemm_benchmark.py"
fi

if [[ "$profiler" == ncu ]]; then
    ncu_metrics=(gpu__time_duration.sum dram__throughput.avg.pct_of_peak_sustained_elapsed
        dram__bytes_read.sum dram__bytes_write.sum dram__bytes_read.sum.per_second dram__bytes_write.sum.per_second
        sm__throughput.avg.pct_of_peak_sustained_elapsed)
    profiler_args=(--replay-mode application --cache-control none --clock-control none --target-processes all --nvtx
        --metrics "$(IFS=,; printf '%s' "${ncu_metrics[*]}")")
    for (( round = 0; round < gemm_rounds; round++ )); do
        printf -v range 'gemm%02d/' "$round"
        profiler_args+=(--nvtx-include "$range")
    done
else
    profiler_args=(profile --trace=cuda,nvtx --cuda-trace-scope=process-tree --cuda-trace-all-apis=true
        --sample=none --cpuctxsw=none --export=none --stats=false)
fi

write_case() {
    local dtype="$1" family="$2" value="$3" m="$4" n="$5" k="$6" executed_k="$6"
    # MXFP8 uses K blocks of 32 elements. Packed NVFP4 needs a 16-byte K stride.
    if [[ "$dtype" != bf16 ]] && (( k < 32 )); then executed_k=32; fi
    cat <<EOF
{
  "dtype": "$dtype",
  "output_dtype": "fp32",
  "family": "$family",
  "sweep_value": $value,
  "logical_mnk": [$m, $n, $k],
  "executed_mnk": [$m, $n, $executed_k],
  "logical_flops": $((2 * m * n * k)),
  "executed_flops": $((2 * m * n * executed_k)),
  "gpus": [$devices],
  "gemm_gpu": $gpu,
  "warmup": $warmup,
EOF
    printf '  "gemm_rounds": %s' "$gemm_rounds"
    if [[ "$mode" == ce ]]; then
        printf ',\n  "ag_output_bytes": %s,\n  "ag_shard_bytes": %s,\n  "lead_us": %s' "$size_bytes" "$shard_bytes" "$lead_us"
    fi
    printf '\n}\n'
}

validate_ce_path() {
    local case_dir="$1"
    local expected="NCCL INFO AllGather [Copy Engine]: $shard_bytes Bytes -> cudaMemcpy; CE synchronization with NVLS"
    local threshold="NCCL_CE_COLL_AG_MULTICAST_THRESHOLD set by environment to $multicast_threshold."
    local -a logs=("$case_dir"/nccl-*.log)
    if [[ ! -f "${logs[0]}" ]] || ! awk -v expected="$expected" -v threshold="$threshold" '
        index($0, threshold) { configured=1 }
        /NCCL INFO AllGather( \[[^]]+\])?: [0-9]+ Bytes -> / {
            if (substr($0, index($0, "NCCL INFO AllGather")) == expected) found=1
            else { print "Unexpected NCCL AllGather path: " $0; fallback=1 }
        }
        END { exit !(configured && found && !fallback) }' "${logs[@]}" >&2; then
        printf 'error: NCCL logs did not confirm multicast CE AllGather in %s\n' "$case_dir" >&2
        return 1
    fi
}

run_case() {
    local dtype="$1" family="$2" value="$3" m="$4" n="$5" k="$6"
    local case_dir="$output_dir/$dtype/$family-sweep-m$m-n$n-k$k"
    local report="$case_dir/trace"
    local -a run_env=(env "${gpu_env[@]}")
    local -a command=("$profiler_bin" "${profiler_args[@]}")
    if [[ "$mode" == ce ]]; then
        local interface="${GLOO_SOCKET_IFNAME:-lo}"
        run_env=(env -u NCCL_ALGO -u NCCL_PROTO "${gpu_env[@]}"
            "GLOO_SOCKET_IFNAME=$interface" "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-=$interface}"
            NCCL_COMM_BLOCKING=1 NCCL_CUMEM_ENABLE=1 NCCL_CTA_POLICY=ZERO NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1
            "NCCL_CE_COLL_AG_MULTICAST_THRESHOLD=$multicast_threshold" NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1
            NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING "NCCL_DEBUG_FILE=${case_dir//%/%%}/nccl-%h-%p.log")
        if [[ -n "$nccl_lib" ]]; then
            run_env+=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}" "CE_HBM_EXPECTED_NCCL_LIB=$nccl_lib")
        fi
    fi
    if [[ "$profiler" == ncu ]]; then
        command+=(--export "$report" --)
    else
        command+=(--output="$report")
    fi
    command=("${run_env[@]}" "${command[@]}" "${torchrun[@]}" "$worker" "$case_dir/case.json")

    if $dry_run; then
        show_command "${command[@]}"
        return
    fi
    printf 'Capturing %s on GPUs %s\n' "$case_dir" "$devices"
    mkdir -p -- "$case_dir" || return
    write_case "$dtype" "$family" "$value" "$m" "$n" "$k" >"$case_dir/case.json" || return
    show_command "${command[@]}" >"$case_dir/command.txt" || return
    "${command[@]}" >"$case_dir/capture.log" 2>&1 || {
        printf 'error: profiler exited with status %d. See %s/capture.log\n' "$?" "$case_dir" >&2
        return 1
    }
    if [[ "$profiler" == ncu ]]; then
        if [[ ! -s "$report.ncu-rep" && ! -s "$report.ncu-repz" ]]; then
            printf 'error: missing NCU report in %s\n' "$case_dir" >&2
            return 1
        fi
    elif [[ ! -s "$report.nsys-rep" ]]; then
        printf 'error: missing Nsight Systems report in %s\n' "$case_dir" >&2
        return 1
    fi
    if [[ ! -s "$case_dir/gemm.json" ]]; then
        printf 'error: missing GEMM validation record. See %s/capture.log\n' "$case_dir" >&2
        return 1
    fi
    if [[ "$mode" == ce ]]; then validate_ce_path "$case_dir"; fi
}

failed=0
seen=,
for dtype in "${dtypes[@]}"; do
    [[ "$seen" != *",$dtype,"* ]] || continue
    seen+="$dtype,"
    for value in "${sweep_values[@]}"; do
        run_case "$dtype" k "$value" 5120 6144 "$value" || failed=1
    done
    for value in "${sweep_values[@]}"; do
        run_case "$dtype" m "$value" "$value" 7168 8192 || failed=1
    done
done
exit "$failed"
