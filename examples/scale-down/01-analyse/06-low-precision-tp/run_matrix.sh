#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
RUNNER="${SCRIPT_DIR}/../04-fsdp3-comm/run_pretrain_fsdp3.sh"
RESULTS_ROOT="${RESULTS_ROOT:-${REPO_ROOT}/results/01-analyse/06-low-precision-tp}"
RUN_DATE="${RUN_DATE:-$(date +%y%m%d-%H%M%S)}"
MASTER_PORT="${MASTER_PORT:-29501}"
GPUS=4
GPUS_PER_NODE=4
MODEL=27b
HEAD_DIM=256
PROFILE=none
PRECISIONS=(bf16 mxfp8 nvfp4 mxfp8-linear-fp8-dpa nvfp4-linear-fp8-dpa)
RUN_OPTIONS=()

usage() {
    cat <<'USAGE'
Usage: run_matrix.sh [options]

Benchmark one gated full-attention decoder layer at sequence length 4096
with TP=4, sequence parallelism and TE TP communication overlap.

  --gpus 4|16                    4 GPUs run DDP (DP=1), 16 run Megatron FSDP-3 (DP=4)
  --nproc-per-node 4|8|16         GPUs per node (default: 4)
  --model qwen35-27b|qwen38-27b   Text-only mock-data recipe (default: qwen35-27b)
  --head-dim 128|256              Attention head dimension for all cases (default: 256)
  --precision PRECISION[,PRECISION...]
                                 bf16, mxfp8, nvfp4, mxfp8-linear-fp8-dpa,
                                 nvfp4-linear-fp8-dpa (default: all five)
  --profile none|nsys            Steady-state timing or a node-0 trace (default: none)
  --results-root DIR             Store this run under DIR/$RUN_DATE
  --unlock                       Use automatic GPU clocks instead of locking to TDP
  --dry-run                      Print resolved commands without starting workers
  -h, --help                     Show this help

For multi-node runs, set the same MASTER_ADDR, MASTER_PORT and RUN_DATE on
all nodes and set NODE_RANK on each node. The five cases use consecutive ports
starting at MASTER_PORT (default: 29501).
USAGE
}

die() { echo "$*" >&2; exit 2; }

while (( $# > 0 )); do
    case "$1" in
        --gpus|--nproc-per-node|--model|--head-dim|--precision|--profile|--results-root)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
            case "$1" in
                --gpus) GPUS="$2";;
                --nproc-per-node) GPUS_PER_NODE="$2";;
                --model)
                    case "$2" in
                        qwen35-27b) MODEL=27b;;
                        qwen38-27b) MODEL=qwen38-27b;;
                        *) die "--model accepts qwen35-27b or qwen38-27b";;
                    esac
                    ;;
                --head-dim) HEAD_DIM="$2";;
                --precision)
                    [[ "$2" =~ ^[a-z0-9-]+(,[a-z0-9-]+)*$ ]] || die "--precision requires comma-separated names"
                    IFS=, read -r -a PRECISIONS <<<"$2"
                    ;;
                --profile) PROFILE="$2";;
                --results-root) RESULTS_ROOT="$2";;
            esac
            shift 2
            ;;
        --unlock|--dry-run) RUN_OPTIONS+=("$1"); shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown option '$1'";;
    esac
done

case "${GPUS}" in
    4) FSDP=ddp;;
    16) FSDP=3;;
    *) die "--gpus accepts 4 or 16";;
esac
[[ "${GPUS_PER_NODE}" =~ ^(4|8|16)$ ]] || die "--nproc-per-node accepts 4, 8 or 16"
(( GPUS % GPUS_PER_NODE == 0 )) || die "--nproc-per-node must divide --gpus"
[[ "${HEAD_DIM}" == 128 || "${HEAD_DIM}" == 256 ]] || die "--head-dim accepts 128 or 256"
[[ "${PROFILE}" == none || "${PROFILE}" == nsys ]] || die "--profile accepts none or nsys"
[[ "${MASTER_PORT}" =~ ^[1-9][0-9]{0,4}$ ]] && (( MASTER_PORT <= 65531 )) ||
    die "MASTER_PORT must be between 1 and 65531"

ports=()
for precision in "${PRECISIONS[@]}"; do
    case "${precision}" in
        bf16) offset=0;;
        mxfp8) offset=1;;
        nvfp4) offset=2;;
        mxfp8-linear-fp8-dpa) offset=3;;
        nvfp4-linear-fp8-dpa) offset=4;;
        *) die "Unknown precision '${precision}'";;
    esac
    port=$((MASTER_PORT + offset))
    [[ " ${ports[*]:-} " != *" ${port} "* ]] || die "Duplicate precision '${precision}'"
    ports+=("${port}")
done

if [[ -z "${MEGATRON_LM_DIR:-}" && -d "${REPO_ROOT}/../megatron-lm/megatron/core" ]]; then
    export MEGATRON_LM_DIR="${REPO_ROOT}/../megatron-lm"
fi

common=(
    --model "${MODEL}" --gpus "${GPUS}" --nproc-per-node "${GPUS_PER_NODE}" --nnodes "$((GPUS / GPUS_PER_NODE))"
    --fsdp "${FSDP}" --tp 4 --cp 1 --ep 1 --tp-comm-overlap
    --seq 4096 --num-layers 1 --full --mtp-num-layers 0 --cuda-graph off
    --mbs 1 --gbs "$((GPUS / 4))" --train-iters 20 --label-dtype-and-dp
    --profile "${PROFILE}" --profile-start 7 --profile-end 8
    --results-root "${RESULTS_ROOT}/${RUN_DATE}" --run-date "${RUN_DATE}" --stable-result-dir
    --run-name "head_dim_${HEAD_DIM}" --override "model.kv_channels=${HEAD_DIM}"
    --override logger.log_throughput=true
)

failed=()
for i in "${!PRECISIONS[@]}"; do
    precision="${PRECISIONS[i]}"
    printf '[%d/%d] %s, %s GPUs, %s, head_dim=%s\n' \
        "$((i + 1))" "${#PRECISIONS[@]}" "${MODEL}" "${GPUS}" "${precision}" "${HEAD_DIM}"
    if ! bash "${RUNNER}" "${common[@]}" --precision "${precision}" --master-port "${ports[i]}" \
        ${RUN_OPTIONS[@]+"${RUN_OPTIONS[@]}"}; then
        failed+=("${precision}")
    fi
done

if (( ${#failed[@]} > 0 )); then
    printf 'Failed cases\n' >&2
    printf '  %s\n' "${failed[@]}" >&2
    exit 1
fi
