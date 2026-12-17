#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../../../.." && pwd)"
layers=8
resolutions=(512 768 1024)
gpu=""
output_dir="${RESULTS_ROOT:-$repo_root/results/01-analyse/04-fsdp3-comm}/${script_dir##*/}/01-baseline/$(date +%y%m%d-%H%M%S)"
options=()
die() { echo "$*" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --layer|--gpu|--resolution|--output-dir|--model)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
            case "$1" in
                --layer) layers=$2;;
                --gpu) gpu=$2;;
                --resolution) resolutions=("$2");;
                --output-dir) output_dir=$2;;
                --model) [[ $2 == qwen-image-2.1 ]] || die "Expected qwen-image-2.1";;
            esac
            shift 2;;
        --dry-run|--postprocess) options+=("$1"); shift;;
        -h|--help) echo "Usage: 01_baseline.sh [--layer N] [--gpu 4|8] [--resolution 512|768|1024] [--output-dir DIR] [--postprocess] [--dry-run]"; exit 0;;
        *) die "Unknown option: $1";;
    esac
done
[[ "$layers" =~ ^[1-9][0-9]*$ ]] || die "--layer must be a positive integer"
inventory=$(bash "$repo_root/scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r model visible <<< "$inventory"
gpu=${gpu:-$visible}
[[ $gpu == 4 || $gpu == 8 ]] && (( gpu <= visible )) || die "Need 4 or 8 allocated GPUs"
if (( gpu < visible )); then
    devices=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((visible-1)))}
    export CUDA_VISIBLE_DEVICES="$(cut -d, -f1-"$gpu" <<< "$devices")"
fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
source "$script_dir/../07-fsdp3-multimem/persistent_margin.sh"
set_hopper_persistent_margin "$gpu" false
for size in "${resolutions[@]}"; do
    [[ "$size" =~ ^(512|768|1024)$ ]] || die "Unsupported --resolution: $size"
    echo "Qwen-Image-2.1 $model DP=$gpu layers=$layers ${size}x$size serial persistent AG/RS" >&2
    env -u NCCL_ALGO -u NCCL_PROTO NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
        bash "$script_dir/../run_pretrain_fsdp3.sh" --model qwen-image-2.1 --layer "$layers" \
        --resolution "$size" --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$gpu" --nproc-per-node "$gpu" \
        --nnodes 1 --node-rank 0 --mbs 1 --gbs "$((4*gpu))" --cuda-graph off --keep-gpu-clocks \
        --precision bf16 --grad-comm-dtype bf16 --persistent --symmetric --multimem \
        --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' --override ddp.gradient_reduce_div_fusion=false \
        --override ddp.fsdp3_ag_rs_overlap=false --profile nsys --nvlink-only --train-iters 10 \
        --profile-start 7 --profile-end 8 --results-root "$output_dir/dp$gpu/${size}x$size" \
        --stable-result-dir --run-name "dit${layers}-bf16-serial" "${options[@]+"${options[@]}"}"
done
