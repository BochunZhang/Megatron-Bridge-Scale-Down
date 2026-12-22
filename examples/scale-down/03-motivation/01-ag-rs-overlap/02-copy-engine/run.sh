#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
common="$repo/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem"
case "${1:-}" in
    whole) case_dir=01-copy-engine; chunks=(0);;
    sweep) case_dir=02-copy_engine_fine_grained_chunk; chunks=(1 4 16 64);;
    *) exit 2;;
esac
shift
gpu= cta= dry=false
while (( $# )); do
    case $1 in
        --gpu) gpu=${2:?}; shift 2;;
        --cta|--ctas) cta=${2:?}; shift 2;;
        --chunk-mib)
            if [[ $case_dir == 01-copy-engine || ! ${2:-} =~ ^(1|2|4|16|64)$ ]]; then
                echo 'Only script 02 accepts --chunk-mib 1|2|4|16|64' >&2
                exit 2
            fi
            chunks=("$2")
            shift 2;;
        --dry-run) dry=true; shift;;
        -h|--help) echo 'Usage: --gpu 4|8 [--cta 1|2|4|6|8] [--dry-run] (02 only: --chunk-mib 1|2|4|16|64)'; exit 0;;
        *) echo "Unexpected option $1" >&2; exit 2;;
    esac
done
[[ $gpu == 4 || $gpu == 8 ]] || { echo 'Expected --gpu 4 or 8' >&2; exit 2; }
cta=${cta:-$((16 / gpu))}
[[ $cta =~ ^(1|2|4|6|8)$ ]] || { echo "Invalid RS CTA count" >&2; exit 2; }
base="${RESULTS_ROOT:-$repo/results}/scale-down/03-motivation/01-ag-rs-overlap/02-copy-engine/h800/$case_dir"
run="$base/gpu$gpu-cta$cta-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
build=${CE_BUILD_DIR:-$run/build}
if ! $dry; then
    mkdir -p "$base"
    mkdir "$run"
    if [[ -z ${CE_BUILD_DIR:-} ]]; then bash "$here/build.sh" "$build"; fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_CE_MC_SELF_IMPORT=1 NCCL_DEBUG=INFO
    unset NCCL_ALGO NCCL_PROTO NCCL_CTA_POLICY NCCL_SYM_KERNEL CUDA_LAUNCH_BLOCKING
    export LD_LIBRARY_PATH="$build:${NCCL_PREFIX:?}/lib:${CUDA_HOME:?}/lib64:${LD_LIBRARY_PATH:-}"
    export LD_PRELOAD="$NCCL_PREFIX/lib/libnccl.so.2"
    export PYTHONDONTWRITEBYTECODE=1
    nsys=$(command -v "${NSYS_BIN:-nsys}")
    dump=${DUMP_TIMELINE:-$(dirname "$nsys")/../host-linux-x64/DumpTimeline}
    test -x "$dump"
    "$nsys" --version > "$run/nsys-version.txt"
    git -C "$repo" rev-parse HEAD > "$run/commit.txt"
    sha256sum -c "$build/checksums" > "$run/checksums.log"
fi
for chunk in "${chunks[@]}"; do
    label="${chunk}MiB"
    if (( chunk == 0 )); then label=whole; fi
    dir="$run/$label"
    echo "gpu=$gpu rs_ctas=$cta chunk=$label ag_output=1GiB rs_input=1GiB rounds=10 metrics_hz=20000 dir=$dir"
    if $dry; then continue; fi
    mkdir "$dir"
    export NCCL_DEBUG_FILE="$dir/nccl-%p.log"
    "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-flush-interval=500 \
        --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=20000 \
        --gpu-metrics-set="file:$common/nvlink.config" --export=none --stats=false \
        --output="$dir/trace" python3 "$here/ranks.py" "$build" "$gpu" "$cta" "$chunk" \
        2>&1 | tee "$dir/run.log"
    sha256sum "$dir/trace.nsys-rep" >> "$run/reports.sha256"
    "$nsys" export --type=sqlite --output="$dir/trace.sqlite" "$dir/trace.nsys-rep"
    "$dump" --input "$dir/trace.nsys-rep" --full --format=n,d --show-all --correlation=0 > "$dir/timeline.json"
    python3 "$here/audit.py" "$dir" "$gpu" "$cta" "$chunk"
    echo PASS > "$dir/status"
done
if ! $dry; then sha256sum -c "$build/checksums" >> "$run/checksums.log"; fi
