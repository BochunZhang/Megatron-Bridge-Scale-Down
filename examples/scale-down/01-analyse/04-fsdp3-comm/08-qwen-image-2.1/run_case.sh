#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../../../.." && pwd)"
mode=$1
shift
pauses=(0)
case "$mode" in
    serial) experiment=01-baseline; dual=false;;
    overlap) experiment=02-overlap-ag-rs; dual=true;;
    pause)
        experiment=03-overlap-ag-rs-pause
        dual=true
        read -r -a pauses <<< "${QI21_AG_PAUSES:-0 1024 2048 3072 4096 5120 6144 7168 8192}"
        (( ${#pauses[@]} )) || { echo "Empty AG pause list" >&2; exit 2; }
        for pause in "${pauses[@]}"; do
            [[ $pause =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid AG pause: $pause" >&2; exit 2; }
        done
        ;;
    *) echo "Unknown experiment: $mode" >&2; exit 2;;
esac
precision=${QI21_PRECISION:-bf16}
layers=8
resolutions=(512 768 1024)
gpu=""
graph=on
fusion=""
output_dir="${RESULTS_ROOT:-$repo_root/results/01-analyse/04-fsdp3-comm}/${script_dir##*/}/$experiment/$(date +%y%m%d-%H%M%S)"
options=()
die() { echo "$*" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --layer|--gpu|--resolution|--output-dir|--model|--cuda-graph|--gradient-accumulation-fusion)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
            case "$1" in
                --layer) layers=$2;;
                --gpu) gpu=$2;;
                --cuda-graph) [[ $2 == on || $2 == off ]] || die "Expected --cuda-graph on|off"; graph=$2;;
                --gradient-accumulation-fusion) [[ $2 == on || $2 == off ]] || die "Expected $1 on|off"; fusion=$2;;
                --resolution) resolutions=("$2");;
                --output-dir) output_dir=$2;;
                --model) [[ $2 == qwen-image-2.1 ]] || die "Expected qwen-image-2.1";;
            esac
            shift 2;;
        --dry-run|--postprocess) options+=("$1"); shift;;
        -h|--help) echo "Usage: $experiment [--layer N] [--gpu N] [--cuda-graph on|off] [--gradient-accumulation-fusion on|off] [--resolution 512|768|1024] [--output-dir DIR] [--postprocess] [--dry-run]"; exit 0;;
        *) die "Unknown option: $1";;
    esac
done
fuse_wgrad=false
if [[ ${fusion:-$graph} == on ]]; then fuse_wgrad=true; fi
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
# 16 MiB per rank, AG STMC and RS LDMC. Other group sizes use the rounded ceiling.
ag=$ctas
rs=$ctas
if (( budget == 32 )); then
    case "$gpu" in
        4) ag=4; rs=6;;
        8) ag=2; rs=4;;
        16) ag=1; rs=2;;
    esac
fi
if [[ $dual == true ]]; then
    # NCCL takes one width per direction and doubles it only for mixed batches.
    [[ -n ${NCCL_SYM_CTAS:-} || $ag == "$rs" ]] ||
        die "AG=$ag RS=$rs require asymmetric widths. Set NCCL_SYM_CTAS to explicitly choose equal widths."
    export NCCL_SYM_CTAS="${NCCL_SYM_CTAS:-$ag}"
    case "$NCCL_SYM_CTAS" in 1|2|4) ;; *) die "Expected 1, 2 or 4 CTAs per direction";; esac
    total=$((2 * NCCL_SYM_CTAS))
    options+=(--fsdp3-ag-rs-overlap)
else
    export NCCL_SYM_CTAS="${NCCL_SYM_CTAS:-$((ag > rs ? ag : rs))}"
    case "$NCCL_SYM_CTAS" in 1|2|4|6|8) ;; *) die "Expected NCCL_SYM_CTAS=1, 2, 4, 6 or 8";; esac
    total=$NCCL_SYM_CTAS
    options+=(--override ddp.fsdp3_ag_rs_overlap=false)
fi
if (( budget == 16 )); then
    source "$script_dir/../07-fsdp3-multimem/persistent_margin.sh"
    set_hopper_persistent_margin "$gpu" "$dual"
fi
run_size() {
    local size=$1 pause=$2 root="$output_dir/dp$gpu"
    if [[ $mode == pause ]]; then root+="/ag-$pause"; fi
    [[ "$size" =~ ^(512|768|1024)$ ]] || die "Unsupported --resolution: $size"
    export FSDP3_PLAN_LOG="$root/${size}x$size/plan.jsonl"
    echo "Qwen-Image-2.1 $model DP=$gpu layers=$layers ${size}x$size $mode persistent AG/RS mixed_CTAs=$total ag_pause=$pause graph=$graph" >&2
    env -u NCCL_ALGO -u NCCL_PROTO NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
        bash "$script_dir/../run_pretrain_fsdp3.sh" --model qwen-image-2.1 --layer "$layers" \
        --resolution "$size" --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$gpu" --nproc-per-node "$gpu" \
        --nnodes 1 --node-rank 0 --mbs 1 --gbs "$((4*gpu))" --cuda-graph "$graph" --keep-gpu-clocks \
        --precision "$precision" --grad-comm-dtype bf16 --persistent --symmetric --multimem \
        --override "model.gradient_accumulation_fusion=$fuse_wgrad" \
        --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' --override ddp.gradient_reduce_div_fusion=false \
        --fsdp3-ag-pause-cycles "$pause" --fsdp3-rs-pause-cycles 0 --profile nsys --nvlink-only --train-iters 10 \
        --profile-start 7 --profile-end 8 --results-root "$root/${size}x$size" \
        --stable-result-dir --run-name "dit${layers}-$precision-$mode" "${options[@]+"${options[@]}"}"
}
for pause in "${pauses[@]}"; do
    for size in "${resolutions[@]}"; do
        run_size "$size" "$pause"
    done
done
