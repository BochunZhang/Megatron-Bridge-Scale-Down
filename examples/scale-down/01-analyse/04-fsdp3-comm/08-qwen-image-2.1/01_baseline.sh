#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../../../.." && pwd)"
layers=8
resolutions=(512 768 1024)
gpu=""
graph=on
output_dir="${RESULTS_ROOT:-$repo_root/results/01-analyse/04-fsdp3-comm}/${script_dir##*/}/01-baseline/$(date +%y%m%d-%H%M%S)"
options=()
die() { echo "$*" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --layer|--gpu|--resolution|--output-dir|--model|--cuda-graph)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
            case "$1" in
                --layer) layers=$2;;
                --gpu) gpu=$2;;
                --cuda-graph) [[ $2 == on || $2 == off ]] || die "Expected --cuda-graph on|off"; graph=$2;;
                --resolution) resolutions=("$2");;
                --output-dir) output_dir=$2;;
                --model) [[ $2 == qwen-image-2.1 ]] || die "Expected qwen-image-2.1";;
            esac
            shift 2;;
        --dry-run|--postprocess) options+=("$1"); shift;;
        -h|--help) echo "Usage: 01_baseline.sh [--layer N] [--gpu N] [--cuda-graph on|off] [--resolution 512|768|1024] [--output-dir DIR] [--postprocess] [--dry-run]"; exit 0;;
        *) die "Unknown option: $1";;
    esac
done
[[ "$layers" =~ ^[1-9][0-9]*$ ]] || die "--layer must be a positive integer"
inventory=$(bash "$repo_root/scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r model visible <<< "$inventory"
gpu=${gpu:-$visible}
[[ $gpu =~ ^[1-9][0-9]*$ ]] && (( gpu <= visible )) || die "Expected a positive --gpu no greater than $visible"
# NCCL 2.32.3 src/sym_kernels.cc only creates the shared LSA multimem window above DP2.
(( gpu >= 3 )) || die "Persistent FSDP3 requires at least 3 visible GPUs in one NVLink domain"
if (( gpu < visible )); then
    devices=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((visible-1)))}
    export CUDA_VISIBLE_DEVICES="$(cut -d, -f1-"$gpu" <<< "$devices")"
fi
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
# NCCL 2.32.3 src/tuning/sym_model/lsa.cc. Use the large-message AG/RS
# envelope for one serial cluster. See README for the modeled sizes and rounding.
case "$model" in
    *GB200*|*B200*) budget=32;;
    *H100*|*H800*|*H20*) budget=16;;
    *) die "Unsupported persistent multimem GPU: $model";;
esac
limit=$(((budget + gpu - 1) / gpu))
# At 16 MiB/rank both SM100 directions select one CTA starting at DP24.
if (( budget == 32 && gpu >= 24 )); then limit=1; fi
ctas=1
for candidate in 2 4 8; do
    if (( candidate <= limit )); then ctas=$candidate; fi
done
# GB200 DP4, 16 MiB per rank: STMC selects 4 CTAs and LDMC selects 6.
# The serial persistent grid must accommodate both directions.
if (( budget == 32 && gpu == 4 )); then ctas=6; fi
export NCCL_SYM_CTAS="${NCCL_SYM_CTAS:-$ctas}"
case "$NCCL_SYM_CTAS" in 1|2|4|6|8) ;; *) die "Expected NCCL_SYM_CTAS=1, 2, 4, 6 or 8";; esac
if (( budget == 16 )); then
    source "$script_dir/../07-fsdp3-multimem/persistent_margin.sh"
    set_hopper_persistent_margin "$gpu" false
fi
for size in "${resolutions[@]}"; do
    [[ "$size" =~ ^(512|768|1024)$ ]] || die "Unsupported --resolution: $size"
    echo "Qwen-Image-2.1 $model DP=$gpu layers=$layers ${size}x$size serial persistent AG/RS CTAs=$NCCL_SYM_CTAS graph=$graph" >&2
    env -u NCCL_ALGO -u NCCL_PROTO NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
        bash "$script_dir/../run_pretrain_fsdp3.sh" --model qwen-image-2.1 --layer "$layers" \
        --resolution "$size" --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$gpu" --nproc-per-node "$gpu" \
        --nnodes 1 --node-rank 0 --mbs 1 --gbs "$((4*gpu))" --cuda-graph "$graph" --keep-gpu-clocks \
        --precision bf16 --grad-comm-dtype bf16 --persistent --symmetric --multimem \
        --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' --override ddp.gradient_reduce_div_fusion=false \
        --override ddp.fsdp3_ag_rs_overlap=false --profile nsys --nvlink-only --train-iters 10 \
        --profile-start 7 --profile-end 8 --results-root "$output_dir/dp$gpu/${size}x$size" \
        --stable-result-dir --run-name "dit${layers}-bf16-serial" "${options[@]+"${options[@]}"}"
done
