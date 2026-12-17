#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
out="${RESULTS_ROOT:-$root/results/01-analyse/04-fsdp3-comm}/09-gemma/01-baseline/$(date +%y%m%d-%H%M%S)"
models=(gemma3-27b gemma4-e4b gemma4-31b)
precisions=(bf16 fp8)
gpu=""
layers=8
opts=()
while (( $# )); do
    case "$1" in
        --gpu) gpu=$2; shift 2;;
        --layer) layers=$2; shift 2;;
        --model) models=("$2"); shift 2;;
        --precision) precisions=("$2"); shift 2;;
        --output-dir) out=$2; shift 2;;
        --dry-run|--postprocess) opts+=("$1"); shift;;
        -h|--help) echo "Usage: 01_baseline.sh [--gpu 4|8] [--model gemma3-27b|gemma4-e4b|gemma4-31b] [--layer 8|4 (4 only for gemma4-31b)] [--precision bf16|fp8] [--output-dir DIR] [--dry-run] [--postprocess]"; exit 0;;
        *) echo "Unknown option: $1" >&2; exit 2;;
    esac
done
[[ $layers == 8 || ( $layers == 4 && ${models[*]} == gemma4-31b ) ]] || {
    echo "Use --layer 8 or --model gemma4-31b --layer 4" >&2; exit 2
}
inventory=$(bash "$root/scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r device visible <<< "$inventory"
gpu=${gpu:-$visible}
[[ $gpu =~ ^(4|8)$ && $gpu -le $visible ]] || { echo "Expected 4 or 8 available GPUs" >&2; exit 2; }
if (( gpu < visible )); then
    ids=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((visible-1)))}
    export CUDA_VISIBLE_DEVICES="$(cut -d, -f1-"$gpu" <<< "$ids")"
fi
case "$device" in
    *H800*|*H100*)
        export NCCL_SYM_CTAS=$((16/gpu))
        source "$here/../07-fsdp3-multimem/persistent_margin.sh"
        set_hopper_persistent_margin "$gpu" false;;
    *GB200*|*B200*) export NCCL_SYM_CTAS=$((gpu == 4 ? 6 : 4));;
    *) echo "Unsupported GPU: $device" >&2; exit 2;;
esac
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
for model in "${models[@]}"; do
    case "$model" in gemma3-27b|gemma4-e4b|gemma4-31b) ;; *) exit 2;; esac
    for precision in "${precisions[@]}"; do
        case "$precision" in bf16) dtype=bf16;; fp8) dtype=fp8-linear;; *) exit 2;; esac
        env -u NCCL_ALGO -u NCCL_PROTO NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
            bash "$here/../run_pretrain_fsdp3.sh" --model "$model" --layer "$layers" --seq-length 4096 \
            --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$gpu" --nproc-per-node "$gpu" --nnodes 1 --node-rank 0 \
            --mbs 1 --gbs "$((4*gpu))" --cuda-graph on --keep-gpu-clocks --precision "$dtype" \
            --grad-comm-dtype bf16 --persistent --symmetric --multimem --override ddp.fsdp3_ag_rs_overlap=false \
            --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' --override ddp.gradient_reduce_div_fusion=false \
            --fsdp3-ag-pause-cycles 0 --fsdp3-rs-pause-cycles 0 --profile nsys --nvlink-only \
            --train-iters 10 --profile-start 7 --profile-end 8 --stable-result-dir --run-name serial \
            --results-root "$out/dp$gpu/$model/$precision" "${opts[@]+"${opts[@]}"}"
    done
done
