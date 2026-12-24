#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
platform=$1 experiment=$2
shift 2
fail() { echo "$*" >&2; exit 2; }
[[ $platform == h800 ]] || fail "H800 only"
gpu= pause= phase= warp= legacy=false strong_sync=true launch_comm_first=true
publish_each_case=true
unset MCORE_FSDP_FWD_CTAS MCORE_FSDP_FWD_AG_PAUSE_CYCLES Q27_TRITON_GEMM
extra=(--override model.kv_channels=128)
while (( $# )); do
    case $1 in
        --help|-h)
            echo "H800 $experiment --gpu 4|8 [--pause 0,1024,...] [--results-root DIR] [--dry-run]"
            echo "05: --phase fwd|bwd   06: --ag-warps 4|6|8"
            exit ;;
        --dry-run) extra+=(--dry-run); shift; continue ;;
    esac
    [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) NNODES=$2 ;;
        --pause) pause=$2 ;;
        --phase) phase=$2 ;;
        --ag-warps) warp=$2 ;;
        --results-root) RESULTS_ROOT=$2 ;;
        --nsys) [[ $2 == all ]] || fail "Expected --nsys all"; nsys_scope=all ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done
[[ $gpu == 4 || $gpu == 8 ]] || fail "Expected --gpu 4 or 8"
[[ -z $phase || ( $experiment == 05 && $phase =~ ^(fwd|bwd)$ ) ]] || fail "Invalid --phase"
[[ -z $warp || ( $experiment == 06 && $warp =~ ^(4|6|8)$ ) ]] || fail "Invalid --ag-warps"
if [[ -n $pause ]]; then
    [[ $pause =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || fail "Invalid --pause"
    [[ $experiment != 06 || -n $warp ]] || fail "Select --ag-warps with --pause"
    [[ $experiment != 05 || -n $phase ]] || fail "Select --phase with --pause"
fi

# Keep one zero control per layout. Custom lists replace the selected scan.
schedule=()
scan() {
    local axis=$1 cycles seen=,
    shift
    if [[ -n $pause ]]; then
        local -a custom
        IFS=, read -ra custom <<< "$pause"
        set -- "${custom[@]}"
    fi
    for cycles in "$@"; do
        [[ ${#cycles} -le 10 && $cycles -le 4294967295 && $seen != *",$cycles,"* ]] || fail "Invalid or duplicate pause"
        seen+="$cycles,"
        schedule+=("$axis:$cycles")
    done
}
width=1
case $experiment/$gpu in
    01/4) width=4; scan overlap 0 4096 7808 11776 15616 ;;
    01/8) width=2; scan overlap 0 6144 8960 11776 14336 ;;
    03/4) scan rs-only 0 3072 4096 6144 8192 ;;
    03/8) scan rs-only 0 4608 6144 9216 12288 ;;
    05/*)
        if [[ -z $phase && -z $pause ]]; then scan fwd 0; fi
        if [[ $phase != bwd ]]; then
            if [[ $gpu == 4 ]]; then scan fwd 512 1024 1536
            else scan fwd 3584 4096 4352 4608; fi
        fi
        if [[ $phase != fwd ]]; then
            if [[ $gpu == 4 ]]; then scan bwd 1024 2048 3072 4096 4608
            else scan bwd 3072 4096 5120 6144 7168 8192; fi
        fi ;;
    06/4)
        # At 4/12 AG already finishes last without pacing.
        if [[ $warp == 4 && -z $pause ]]; then fail "No default 4/12 sweep on DP4"; fi
        if [[ $warp == 4 ]]; then scan 4 0; fi
        if [[ -z $warp || $warp == 6 ]]; then scan 6 0 128 256 512; fi
        if [[ -z $warp || $warp == 8 ]]; then scan 8 0 1024 1536 2048; fi ;;
    06/8)
        if [[ -z $warp || $warp == 4 ]]; then scan 4 0 512 896 1280; fi
        if [[ -z $warp || $warp == 6 ]]; then scan 6 0 1024 1664 2304; fi
        if [[ -z $warp || $warp == 8 ]]; then scan 8 0 2048 2816 3584; fi ;;
    *) fail "Expected 01, 03, 05 or 06" ;;
esac

configure_qwen_case() {
    local axis=${1%:*} value=${1#*:} fwd=$ctas bwd=$ctas
    level=3 cycles=0 rs=0
    unset MCORE_FSDP_BWD_AG_PAUSE_CYCLES
    flags=(--grad-comm-dtype bf16 --symmetric --multimem --persistent --launch-comm-first --fsdp3-strong-sync)
    case $axis in
        overlap)
            flags+=(--fsdp3-ag-rs-overlap)
            bwd=$((2 * ctas)) cycles=$value label=overlap-ag$value ;;
        rs-only)
            level=2 fwd=0 rs=$value label=rs-only-rs$value ;;
        fwd|bwd)
            flags+=(--override ddp.fsdp_all_gather_only=true)
            export MCORE_FSDP_BWD_AG_PAUSE_CYCLES=0
            if [[ $axis == fwd ]]; then cycles=$value
            else export MCORE_FSDP_BWD_AG_PAUSE_CYCLES=$value; fi
            label=ag-only-fwd$cycles-bwd$MCORE_FSDP_BWD_AG_PAUSE_CYCLES ;;
        4|6|8)
            flags+=(--fsdp3-warp-specialization "$axis" "$((16 - axis))")
            cycles=$value label=warp-$axis-$((16 - axis))-ag$value ;;
    esac
    flags+=(--fsdp "$level" --fsdp3-ag-pause-cycles "$cycles" --fsdp3-rs-pause-cycles "$rs")
    export NVTE_FWD_LAYERNORM_SM_MARGIN=$fwd NVTE_BWD_LAYERNORM_SM_MARGIN=$bwd
    # TE has one GEMM target for both directions. BWD is the peak for every layout here.
    export NVTE_EXT_MARGIN_SM=$bwd
    echo "TE GEMM NVTE_EXT_MARGIN_SM=$NVTE_EXT_MARGIN_SM"
    report="qwen35-27b-8L-full-bf16-fsdp$level-persistent-H800-gpu$dp-cta$ctas-$experiment-$label-seq4096-mbs1-gbs$((4*dp))-node$rank$stamp"
    echo "DP=$dp CTA=$ctas $label margin=$fwd/$bwd"
}
dir=$(cd "$(dirname "$0")" && pwd)
source "$dir/../script/profile_fsdp3.sh"
entries=("$dir"/run_h800_"${experiment}"_*.sh)
[[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || fail "Expected one launcher"
name=${entries[0]##*/run_h800_}
qwen_result_path="h800/${name%.sh}"
default_results_dir="results/scale-down/03-motivation/02-fsdp3-influence-on-training/04-qwen-27b-pause-sweep"
sweep_suffix="-$experiment"
profile_fsdp3 H800 "$gpu" "$width" --model 27b --num-layers 8 --full \
    --seq 4096 --mbs 1 --gbs "$((4 * gpu))" --precision bf16 "${extra[@]}"
