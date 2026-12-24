#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
platform=$1 experiment=$2
shift 2
fail() { echo "$*" >&2; exit 2; }
[[ $platform == gb200 && $experiment =~ ^0[1356]$ ]] || fail "Expected GB200 experiment 01, 03, 05 or 06"
device=GB200
gpu= pause= cta= ag_warps= phase=both legacy=false strong_sync=true launch_comm_first=true
dry_run=false
extra=()
while (( $# )); do
    case $1 in
        --help|-h)
            echo "GB200 $experiment --gpu N [--nnode N] [--pause 0,1024,2048] [--dry-run] [--results-root DIR] [--nsys all]"
            echo "01: --cta 1|2|4|6   05: --phase fwd|bwd|both   06: --ag-warps 4|6|8"
            exit ;;
        --dry-run) dry_run=true; extra+=(--dry-run); shift; continue ;;
    esac
    [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) NNODES=$2 ;;
        --cta) [[ $experiment == 01 && $2 =~ ^(1|2|4|6)$ ]] || fail "Invalid --cta for $experiment"; cta=$2 ;;
        --ag-warps) [[ $experiment == 06 && $2 =~ ^(4|6|8)$ ]] || fail "Invalid --ag-warps for $experiment"; ag_warps=$2 ;;
        --phase) [[ $experiment == 05 && $2 =~ ^(both|fwd|bwd)$ ]] || fail "Invalid --phase for $experiment"; phase=$2 ;;
        --pause) pause=$2 ;;
        --results-root) RESULTS_ROOT=$2 ;;
        --nsys) [[ $2 == all ]] || fail "Expected --nsys all"; nsys_scope=all ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done

# A custom list replaces the preset, including its zero control.
if [[ -n $pause ]]; then
    [[ $pause =~ ^(0|[1-9][0-9]{0,9})(,(0|[1-9][0-9]{0,9}))*$ ]] || fail "Invalid --pause list"
    IFS=, read -ra custom <<< "$pause"
    seen=,
    for value in "${custom[@]}"; do
        (( value <= 4294967295 )) || fail "Pause exceeds uint32: $value"
        [[ $seen != *",$value,"* ]] || fail "Duplicate pause: $value"
        seen+="$value,"
    done
fi

# Include the phase in the multi-node schedule comparison, even with a custom list.
schedule=()
add_sweep() {
    local warps=$1 value
    shift
    if [[ -n $ag_warps && $warps != "$ag_warps" ]]; then return; fi
    if [[ -n $pause ]]; then set -- "${custom[@]}"; fi
    for value in "$@"; do schedule+=("$warps:$value:$phase"); done
}

width=1
case $experiment/$gpu/$phase in
    01/4/*)  width=6; add_sweep 0 0 1024 2048 3072 4096 5120 6144 8192 ;;
    01/8/*)  width=4; add_sweep 0 0 4096 6144 8192 10240 ;;
    01/16/*) width=2; add_sweep 0 0 2048 4096 5120 6144 7168 ;;
    01/32/*) add_sweep 0 0 3072 4096 5120 6144 7168 ;;
    01/64/*) add_sweep 0 0 6144 8192 10240 12288 14336 ;;

    03/8/*)  add_sweep 0 0 1024 2048 2560 3072 ;;
    03/16/*) add_sweep 0 0 1280 1536 3072 4096 5120 ;;
    03/32/*) add_sweep 0 0 2048 3072 3584 4096 4608 ;;
    03/64/*) add_sweep 0 0 6144 7168 7680 8192 8704 ;;

    05/8/bwd)  add_sweep 0 0 1024 2048 3072 3584 ;;
    05/16/bwd) add_sweep 0 0 4096 5120 6144 7168 8192 ;;
    05/32/bwd) add_sweep 0 0 8192 10240 12288 14336 16384 ;;
    05/64/bwd) add_sweep 0 0 8192 12288 16384 20480 24576 26624 ;;
    05/8/*)  add_sweep 0 0 512 1024 1536 ;;
    05/16/*) add_sweep 0 0 2048 2304 2560 2816 3072 3584 ;;
    05/32/*) add_sweep 0 0 4096 5120 6144 6656 7168 7680 ;;
    05/64/*) add_sweep 0 0 2048 4096 6144 7168 8192 9216 10240 11264 12288 13312 ;;

    06/16/*)
        add_sweep 8 0 1024 2048 2560 3072
        add_sweep 6 0 768 1024 1536 2048
        add_sweep 4 0 512 768 1024 1280 ;;
    06/32/*)
        add_sweep 8 0 2048 3072 4096 5120 6144
        add_sweep 6 0 1024 1536 2048 2560 3072
        add_sweep 4 0 512 1024 1536 2048 ;;
    06/64/*)
        add_sweep 8 0 4096 6144 8192 10240 12288
        add_sweep 6 0 2048 3072 4096 5120
        add_sweep 4 0 1024 1536 2048 2560 3072 ;;
    *) fail "No GB200 pause sweep for experiment $experiment with --gpu ${gpu:-missing}" ;;
esac
width=${cta:-$width}

configure_qwen_case() {
    local warps value axis ag=0 rs=0 fwd=$ctas bwd=$ctas
    IFS=: read -r warps value axis <<< "$1"
    unset MCORE_FSDP_BWD_AG_PAUSE_CYCLES
    level=3
    flags=(--grad-comm-dtype bf16 --symmetric --multimem --persistent --launch-comm-first --fsdp3-strong-sync)
    case $experiment in
        01)
            mode=02-overlap
            if (( value )); then mode=03-overlap-ag-pause; fi
            ag=$value
            flags+=(--fsdp3-ag-rs-overlap)
            bwd=$((2 * ctas)) ;;
        03) mode=rs-only; level=2; rs=$value; fwd=0 ;;
        05)
            mode=ag-only
            flags+=(--override ddp.fsdp_all_gather_only=true)
            case $axis in
                both) ag=$value ;;
                fwd) ag=$value; export MCORE_FSDP_BWD_AG_PAUSE_CYCLES=0 ;;
                bwd) export MCORE_FSDP_BWD_AG_PAUSE_CYCLES=$value ;;
            esac ;;
        06)
            mode="warp-$warps-$((16 - warps))"
            ag=$value
            flags+=(--fsdp3-warp-specialization "$warps" "$((16 - warps))") ;;
    esac
    flags+=(--fsdp "$level" --fsdp3-ag-pause-cycles "$ag" --fsdp3-rs-pause-cycles "$rs")
    export NVTE_FWD_LAYERNORM_SM_MARGIN=$fwd NVTE_BWD_LAYERNORM_SM_MARGIN=$bwd
    label="$mode-ag$ag-rs$rs"
    if [[ $axis != both ]]; then label="ag-only-fwd$ag-bwd$MCORE_FSDP_BWD_AG_PAUSE_CYCLES"; fi
    report="qwen35-27b-8L-full-bf16-fsdp$level-persistent-$device-gpu$dp-cta$ctas-$experiment-$label-seq4096-mbs1-gbs$((4*dp))-node$rank$stamp"
    echo "DP=$dp CTA=$ctas $label margin=$fwd/$bwd"
}

dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../../../../.." && pwd)
if [[ $phase != both && $dry_run == false ]]; then
    mcore=${MEGATRON_LM_DIR:-$root/../megatron-lm}
    comm="$mcore/megatron/core/distributed/fsdp/src/megatron_fsdp/fsdp3_communication.py"
    grep -q 'MCORE_FSDP_BWD_AG_PAUSE_CYCLES' "$comm" ||
        fail "Set MEGATRON_LM_DIR to a checkout supporting MCORE_FSDP_BWD_AG_PAUSE_CYCLES for --phase $phase"
fi
sdk="$root/nccl/nccl-2.32.3-persistent-multimem-ag-rs"
lib="${sdk}-qwen03/build/lib/libnccl.so.2"
if [[ ! -f $lib ]]; then lib="$sdk/build/lib/libnccl.so.2"; fi
export FSDP3_PERSISTENT_NCCL_LIB="${FSDP3_PERSISTENT_NCCL_LIB:-$lib}"
if [[ $dry_run == false && ( $experiment == 06 || ( $experiment == 01 && $width == 6 ) ) ]]; then
    lib=$FSDP3_PERSISTENT_NCCL_LIB
    hint="Run install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --qwen03 or set FSDP3_PERSISTENT_NCCL_LIB"
    [[ -r $lib ]] || fail "Cannot read $lib. $hint"
    symbols=$(nm -D --defined-only "$lib") || fail "Cannot inspect $lib. $hint"
    required=(ncclMultimemStartEx ncclMultimemPlanRecordFirst)
    if [[ $experiment == 06 ]]; then
        required+=(ncclMultimemStartWarp ncclMultimemPlanRecordWarp)
    else
        required+=(ncclMultimemMaxSplitCtas)
    fi
    for symbol in "${required[@]}"; do
        grep -qw "$symbol" <<< "$symbols" || fail "Incompatible NCCL: $lib lacks $symbol. $hint"
    done
fi

source "$dir/../script/profile_fsdp3.sh"
default_results_dir="results/scale-down/03-motivation/02-fsdp3-influence-on-training/04-qwen-27b-pause-sweep"
entries=("$dir"/run_"${platform}_${experiment}"_*.sh)
[[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || fail "Expected one launcher for $platform $experiment"
name=${entries[0]##*/}
name=${name#run_${platform}_}
qwen_result_path="$platform/${name%.sh}"
sweep_suffix="-$experiment"
profile_fsdp3 "$device" "$gpu" "$width" --model 27b --num-layers 8 --full \
    --seq 4096 --mbs 1 --gbs "$((4 * gpu))" --precision bf16 ${extra[@]+"${extra[@]}"}
