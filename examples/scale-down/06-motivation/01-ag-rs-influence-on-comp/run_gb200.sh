#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$dir/../../../.." && pwd)
cd "$root"
common="$root/scripts/scale-down/common"
source "$common/gloo_socket_ifname.sh"
source "$common/run_timestamp_and_logs.sh"
source "$common/launch_barrier.sh"

gpu= nodes=${NNODES:-1} variant=all dry=false freq=100000
results="$root/results/scale-down/06-motivation/01-ag-rs-influence-on-comp"
options=()
while (( $# )); do
    case "$1" in
        -h|--help)
            echo "Usage: $0 --gpu 4|8|16|32|64 [--nnode N] [--results-root DIR] [--dry-run]"
            echo "Default --variant all. Other options:"
            uv run --no-sync python "$dir/sweep.py" -h
            exit ;;
        --dry-run) dry=true; shift ;;
        --gpu) gpu=$2; shift 2 ;;
        --nnode) nodes=$2; shift 2 ;;
        --variant) variant=$2; shift 2 ;;
        --results-root) results=$2; shift 2 ;;
        --metric) freq=$2; shift 2 ;;
        --no-model|--one-by-one) options+=("$1"); shift ;;
        --cta|--ag-cta|--rs-cta|--warps|--size-mib|--groups|--warmup|--kernels|--gemm-margin|--op|--replay-timeout)
            options+=("$1" "$2"); shift 2 ;;
        *) die "Unknown option $1" ;;
    esac
done
[[ $gpu =~ ^(4|8|16|32|64)$ ]] || die "Expected --gpu 4|8|16|32|64"
[[ $nodes =~ ^[1-9][0-9]?$ ]] && (( gpu % nodes == 0 )) || die "--nnode must divide --gpu"
per_node=$((gpu / nodes))
export NNODES=$nodes NODE_RANK=${NODE_RANK:-${RANK:-0}}
[[ $NODE_RANK =~ ^(0|[1-9][0-9]?)$ ]] && (( NODE_RANK < nodes )) || die "Invalid NODE_RANK"
if (( nodes > 1 )) && ! $dry; then
    : "${MASTER_ADDR:?Set MASTER_ADDR on each node}" "${MASTER_PORT:?Set MASTER_PORT on each node}"
fi
export MASTER_ADDR=${MASTER_ADDR:-localhost} MASTER_PORT=${MASTER_PORT:-29500}
variants=("$variant")
if [[ $variant == all ]]; then
    names=$(uv run --no-sync python "$dir/sweep.py" --list-variants)
    read -r -a variants <<< "$names"
    (( ${#variants[@]} )) || die "No sweep variants found"
fi
args=(--gpu "$gpu" --metric "$freq" ${options[@]+"${options[@]}"})
for v in "${variants[@]}"; do
    uv run --no-sync python "$dir/sweep.py" --variant "$v" "${args[@]}" 2>&1
done

export NCCL_SWEEP_LIB=${NCCL_SWEEP_LIB:-"$root/nccl/nccl-2.32.3-sym-cta-warp/build/lib/libnccl.so.2"}
nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
if [[ -z ${NSYS_BIN:-} && ! -x $nsys ]]; then nsys=nsys; fi
metrics="$root/examples/gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config"
devices=all
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then devices=cuda-visible; fi
unset NCCL_SYM_CTAS NCCL_SYM_KERNEL NCCL_ALGO NCCL_PROTO NCCL_CTA_POLICY NCCL_CGA_CLUSTER_SIZE
unset NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_DEBUG_FILE FSDP3_PERSISTENT_NCCL_LIB NVTE_EXT_MARGIN_SM
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_CUMEM_ENABLE=1 CUDA_DEVICE_MAX_CONNECTIONS=32
export NCCL_LAUNCH_ORDER_IMPLICIT=0 NCCL_ENQUEUE_REARCH_ENABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING
export NCCL_SYM_CE_THRESHOLD=9223372036854775807 NCCL_SYM_TMA_ENABLE=0
echo "GB200 1800 MHz  NCCL=$NCCL_SWEEP_LIB  DP=$gpu  nodes=$nodes  GPU/node=$per_node"
if ! $dry; then
    LC_ALL=C grep -aqF 'NCCL version 2.32.3-sym-cta-warp+cuda' "$NCCL_SWEEP_LIB" &&
        LC_ALL=C grep -aqF ncclSymkSweepCapture "$NCCL_SWEEP_LIB" ||
        die "Run bash install/install-nccl-2.32.3-sym-cta-warp.sh first"
    IFS=" :" read -ra preloads <<<"${LD_PRELOAD:-}"
    export LD_PRELOAD="$NCCL_SWEEP_LIB"
    for file in ${preloads[@]+"${preloads[@]}"}; do
        if [[ -n $file && ${file##*/} != libnccl.so* ]]; then LD_PRELOAD+=":$file"; fi
    done
    SWEEP_NCCL_SHA256=$(sha256sum "$NCCL_SWEEP_LIB" | cut -d' ' -f1)
    export SWEEP_NCCL_SHA256
    resolve_gloo_socket_ifname "$nodes"
    if (( NODE_RANK == 0 )); then "$nsys" --version; fi
fi
resolve_run_time "$dry" >/dev/null
batch="$results/dp$gpu-$RUN_TIME"
timeout=${FSDP3_SYNC_TIMEOUT_SECONDS:-1800}
[[ $timeout =~ ^[1-9][0-9]*$ ]] || die "Invalid FSDP3_SYNC_TIMEOUT_SECONDS"
if ! $dry; then
    ids=$(uv run --no-sync python -c '
import sys, torch
ids = [str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(torch.cuda.device_count())]
if len(ids) != int(sys.argv[1]) or len(set(ids)) != len(ids):
    raise RuntimeError("Expected exactly one visible GPU per local worker")
sys.stdout.write(",".join("GPU-" + u for u in ids))
' "$per_node")
    trap 'nvidia-smi -i "$ids" --reset-gpu-clocks' EXIT
    nvidia-smi -i "$ids" --lock-gpu-clocks=1800,1800
fi
for v in "${variants[@]}"; do
    out="$batch/$v/node$NODE_RANK"
    command=()
    if (( NODE_RANK == 0 )); then
        command=("$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-event-trace=false
            --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node
            --gpu-metrics-devices="$devices" --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$freq"
            --export=none --stats=false --output="$out/$v-dp$gpu")
    fi
    command+=(uv run --no-sync python -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$per_node"
        --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT"
        "$dir/benchmark.py" --variant "$v" "${args[@]}" --out "$out")
    if $dry; then printf '%q ' "${command[@]}"; echo; continue; fi
    mkdir -p "$batch/$v"
    mkdir "$out"
    export NCCL_DEBUG_FILE="$out/nccl-%h-%p.log"
    {
        printf '%q ' "${command[@]}"; echo
        git rev-parse HEAD
        sha256sum "$NCCL_SWEEP_LIB" "$metrics" "$dir"/*.py "$dir/run_gb200.sh" "$root/install/patches/nccl-2.32.3-sym-cta-warp.patch"
    } > "$out/command.txt"
    plan="$MASTER_ADDR $MASTER_PORT $nodes $variant $v ${args[*]} $SWEEP_NCCL_SHA256"
    if (( nodes > 1 )); then
        scale_down_barrier "$batch/.sync/$v/before" "$NODE_RANK" "$nodes" 0 "$timeout" "$plan"
    fi
    rc=0
    "${command[@]}" 2>&1 | tee "$out/benchmark.log" || rc=$?
    if (( NODE_RANK == 0 )) && [[ ! -s $out/$v-dp$gpu.nsys-rep ]]; then rc=1; fi
    if (( nodes > 1 )); then
        scale_down_barrier "$batch/.sync/$v/after" "$NODE_RANK" "$nodes" "$rc" "$timeout" "$plan" || exit 1
    fi
    (( rc == 0 )) || exit "$rc"
done
echo "Batch $batch"
