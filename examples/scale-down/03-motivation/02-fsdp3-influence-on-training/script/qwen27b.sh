#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
device=${1:?Expected H20, H800 or GB200}
shift
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
device_tag=$(echo "$device" | tr '[:upper:]' '[:lower:]')
default_results_dir="results/scale-down/03-motivation/02-fsdp3-influence-on-training/$device_tag"
usage() {
    cat <<HELP
Usage: bash run_${device_tag}.sh --gpu N [--nnode N] [options]
  --gpu, --gpus N            Total GPUs (4, 8; GB200 also 16, 32, 64)
  --nnode, --nnodes N        Nodes (default NNODES or 1). GPUs per node = total GPUs / nodes
  --cta N                    CTAs per direction (default 1; DP4: 1/2/4, DP8: 1/2, DP16/32/64: 1)
  --case all|1|2|3|4|5       Fixed cases (default all)
  --ag-pause-cycles LIST     AG-only SM cycles, e.g. 1024,2048,3072 or none
  --both-pause-cycles LIST   Explicit AG:RS pairs, e.g. 2048:512,2048:1024 or none
  --results-root DIR         Parent of dpN-ctaC-YYMMDD-HHMMSS (default: $default_results_dir)
  --dry-run                  Print commands and log paths without training
1 serial, 2 overlap, 3 overlap + AG pause, 4 serial + AG/RS pause,
5 overlap + AG/RS pause. Fixed pause cycles depend on total GPUs and CTAs per direction.
Custom lists run baselines and the specified overlap sweep.
Multi-node: run once per node with NODE_RANK (or RANK) and MASTER_ADDR (or DLC_MASTER_ADDR).
HELP
}
fail() { echo "$*" >&2; exit 2; }
gpu= cta=1 ag_list= pairs= legacy=false selected=all
extra=()
# Existing Slurm jobs pass two positional arguments and expect a single AG value.
if [[ ${1:-} =~ ^[0-9]+$ && ${2:-} =~ ^[0-9]+$ ]]; then
    gpu=$1 cta=$2 legacy=true
    shift 2
fi
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --dry-run) extra+=(--dry-run); shift; continue ;;
        --gpu|--gpus|--nnode|--nnodes|--cta|--case|--ag-pause-cycles|--both-pause-cycles|--results-root)
            [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1" ;;
        *) fail "Unknown option $1 (see --help)" ;;
    esac
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) NNODES=$2 ;;
        --case) selected=$2 ;;
        --cta) cta=$2 ;;
        --ag-pause-cycles) ag_list=$2 ;;
        --both-pause-cycles) pairs=$2 ;;
        --results-root) RESULTS_ROOT=$2 ;;
    esac
    shift 2
done
# SM cycles per direction, keyed by FSDP group size and CTAs per direction.
# RS starts at half the AG period pending calibration.
if [[ $device != GB200 && ( $gpu == 16 || $gpu == 32 || $gpu == 64 ) ]]; then
    fail "16/32/64 GPUs require GB200"
fi
case "$gpu/$cta" in
    4/1)  ag=3328;  rs=1664 ;;
    4/2)  ag=7168;  rs=3584 ;;
    4/4)  ag=15616; rs=7808 ;;
    8/1)  ag=6144;  rs=3072 ;;
    8/2)  ag=14336; rs=7168 ;;
    16/1) ag=3072;  rs=1536 ;;
    32/1) ag=7168;  rs=3584 ;;
    64/1) ag=16384; rs=8192 ;;
    *) fail "Expected --gpu/--cta 4/1, 4/2, 4/4, 8/1, 8/2 or GB200 16/1, 32/1, 64/1" ;;
esac

# Reuse the AG period across cases 3-5 and both periods across cases 4-5.
if [[ -z $ag_list && -z $pairs && $legacy == false ]]; then
    schedule=(serial 0:0 "$ag:0" "serial:$ag:$rs" "$ag:$rs")
    case $selected in
        all) ;;
        [1-5]) schedule=("${schedule[selected-1]}") ;;
        *) fail "--case must be all or 1 through 5" ;;
    esac
else
    [[ $selected == all ]] || fail "Use --case separately from custom sweeps or positional arguments"
    schedule=(serial 0:0)
    if [[ -z $ag_list && -z $pairs ]]; then
        ag_list=${AG_PAUSE_CYCLES:-$ag}
        if [[ ${RS_PAUSE_CYCLES:-0} != 0 ]]; then
            pairs="0:$RS_PAUSE_CYCLES,$ag_list:$RS_PAUSE_CYCLES"
        fi
    fi
    for list in "${ag_list:-none}" "${pairs:-none}"; do
        [[ $list != ,* && $list != *, && $list != *,,* ]] || fail "Empty pause entry in $list"
    done
    if [[ ${ag_list:-none} != none ]]; then
        IFS=, read -ra values <<< "$ag_list"
        for value in "${values[@]}"; do schedule+=("$value:0"); done
    fi
    if [[ ${pairs:-none} != none ]]; then
        IFS=, read -ra values <<< "$pairs"
        schedule+=("${values[@]}")
    fi
    seen=" "
    for pair in "${schedule[@]:1}"; do
        [[ $pair =~ ^(0|[1-9][0-9]{0,9}):(0|[1-9][0-9]{0,9})$ ]] &&
            (( ${pair%:*} <= 4294967295 && ${pair#*:} <= 4294967295 )) || fail "Invalid AG:RS cycles $pair"
        [[ $seen != *" $pair "* ]] || fail "Duplicate AG:RS cycles $pair"
        seen+="$pair "
    done
fi
if [[ ${FSDP3_SERIAL_ONLY:-0} == 1 ]]; then schedule=(serial); fi
source "$dir/profile_fsdp3.sh"
hardware=()
if [[ $device != GB200 ]]; then
    hardware+=(--override model.kv_channels=128)
fi
profile_fsdp3 "$device" "$gpu" "$cta" --model 27b --num-layers 8 --full \
    --seq 4096 --mbs 1 --gbs "$((4 * gpu))" --precision bf16 --grad-comm-dtype bf16 \
    ${hardware[@]+"${hardware[@]}"} ${extra[@]+"${extra[@]}"}
