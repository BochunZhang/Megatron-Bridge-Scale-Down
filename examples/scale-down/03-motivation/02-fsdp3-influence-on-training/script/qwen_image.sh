#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
usage() {
    echo "run_h{20,800}.sh --gpu 4|8 --cta N [--resolution 512|768|1024] [--precision bf16|fp8-linear|fp8-linear-fp8-dpa] [--no-overlap|--include-no-overlap|--pause-sweep|--ag-pause-cycles N] [--dry-run]"
}
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../01-analyse/04-fsdp3-comm" && pwd)
sizes=(512 768 1024)
gpu= cta= sweep=false precision=bf16 baseline=off custom=
extra=()
while (( $# )); do
    case "$1" in
        --gpu) gpu=${2:?}; shift 2;;
        --cta) cta=${2:?}; shift 2;;
        --resolution) sizes=("${2:?}"); shift 2;;
        --precision) precision=${2:?}; shift 2;;
        --no-overlap) baseline=only; shift;;
        --include-no-overlap) baseline=include; shift;;
        --ag-pause-cycles) custom=${2:?}; shift 2;;
        --pause-sweep) sweep=true; shift;;
        --dry-run) extra+=(--dry-run); shift;;
        --help|-h) usage; exit 0;;
        *) usage >&2; exit 2;;
    esac
done
case $precision in bf16|fp8-linear|fp8-linear-fp8-dpa) ;; *) usage >&2; exit 2;; esac
if [[ -n $custom ]]; then
    [[ $custom =~ ^[1-9][0-9]{0,9}$ && $custom -le 4294967295 && $sweep == false && $baseline == off ]] || exit 2
fi
[[ $sweep == false || $baseline == off ]] || exit 2
# Historical AG minima in fb-comparison.csv, ordered by image side.
case "$gpu/$cta" in
    4/1) selected=(3328 3072 3072);;
    4/2) selected=(7168 7168 6144);;
    4/4) selected=(15616 4096 8192);;
    8/1) selected=(6144 6144 6144);;
    8/2) selected=(14336 7168 6144);;
    *) usage >&2; exit 2;;
esac
if [[ ${QI21_DEVICE:-H800} == H20 && $gpu == 4 ]]; then
    IFS=, read -ra ids <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    if (( ${#ids[@]} >= 4 )); then export CUDA_VISIBLE_DEVICES="${ids[0]},${ids[1]},${ids[2]},${ids[3]}"; fi
fi
unset NVTE_FWD_LAYERNORM_SM_MARGIN NCCL_ALGO NCCL_PROTO
export NCCL_SYM_CTAS=$cta NCCL_COMM_SPLIT_SHARE_RESOURCES=0 GLOO_SOCKET_IFNAME=lo
root="${RESULTS_ROOT:-$PWD/results}/qi21-$precision-dp$gpu-cta$cta-$(date +%Y%m%d-%H%M%S)"
run_case() {
    local mode=$1 pause=$2 margin=$cta
    local flags=(--override ddp.fsdp3_ag_rs_overlap=false)
    if [[ $mode == no-overlap ]]; then
        flags+=(--override ddp.fsdp3_no_overlap=true)
        margin=0
    elif [[ $mode == parallel ]]; then
        flags=(--fsdp3-ag-rs-overlap)
        margin=$((2 * cta))
    fi
    if (( margin )); then
        flags+=(--launch-comm-first)
        if [[ ${QI21_DEVICE:-H800} == H800 ]]; then
            flags+=(--override ddp.fsdp3_add_after_compute=true)
        fi
        export NVTE_BWD_LAYERNORM_SM_MARGIN=$margin
    else
        unset NVTE_BWD_LAYERNORM_SM_MARGIN
    fi
    echo "size=$size mode=$mode pause=$pause margin=$margin"
    bash "$base/run_pretrain_fsdp3.sh" --model qwen-image-2.1 --layer 8 --resolution "$size" \
        --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$gpu" --nproc-per-node "$gpu" --nnodes 1 --node-rank 0 \
        --mbs 1 --gbs "$((4 * gpu))" --cuda-graph on --fsdp3-strong-sync --keep-gpu-clocks \
        --precision "$precision" --grad-comm-dtype bf16 --persistent --symmetric --multimem \
        --override model.gradient_accumulation_fusion=true --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' \
        --override ddp.gradient_reduce_div_fusion=false --fsdp3-ag-pause-cycles "$pause" --fsdp3-rs-pause-cycles 0 \
        --profile nsys --nvlink-only --no-postprocess --train-iters 10 --profile-start 7 --profile-end 8 \
        --results-root "$root/${size}x$size/$mode-$pause" --stable-result-dir --run-name "dit8-$precision-$mode" \
        "${flags[@]}" "${extra[@]+"${extra[@]}"}"
}
for size in "${sizes[@]}"; do
    case "$size" in
        512) center=${selected[0]};;
        768) center=${selected[1]};;
        1024) center=${selected[2]};;
        *) usage >&2; exit 2;;
    esac
    if [[ $baseline != off ]]; then run_case no-overlap 0; fi
    if [[ $baseline == only ]]; then continue; fi
    if [[ -n $custom ]]; then
        run_case parallel "$custom"
    elif [[ $sweep == true ]]; then
        for factor in 2 3 4 5 6; do run_case parallel "$((center * factor / 4))"; done
    else
        run_case serial 0
        run_case parallel 0
        run_case parallel "$center"
    fi
done
