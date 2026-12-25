#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
device=${1:?Expected H20, H800 or GB200}
case "$device" in H20|H800|GB200) ;; *) echo "Unsupported device: $device" >&2; exit 2 ;; esac
shift
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
device_tag=$(echo "$device" | tr '[:upper:]' '[:lower:]')
sweep_suffix=
if [[ ${1:-} == --matched ]]; then
    sweep_suffix=-matched
    shift
elif [[ ${1:-} == --pause-sweep ]]; then
    sweep_suffix=-pause
    shift
elif [[ ${1:-} == --ddp ]]; then
    sweep_suffix=-ddp
    shift
elif [[ ${1:-} == --no-overlap ]]; then
    sweep_suffix=-no-overlap
    shift
fi
default_results_dir="results/scale-down/03-motivation/02-fsdp3-influence-on-training/$device_tag"
usage() {
    if [[ $device == H800 && -z $sweep_suffix ]]; then
        echo "  run_h800.sh --matched --gpu 8 [--results-root DIR] [--dry-run]   Serial and split CTA sweep"
    fi
    echo "  --nsys all                 Profile every node (default: node0 only). simplify always contains node0 only"
    if [[ $sweep_suffix == -ddp ]]; then
        echo "Usage: bash run_${device_tag}_ddp.sh --gpu N [--nnode N] [--results-root DIR] [--dry-run]"
        echo "One CUDA Graph DDP run, gradient reduction after backward and parameter AG in optimizer.step."
        return
    fi
    echo "  --fsdp3-strong-sync        Default: GPU events and an all-reduce before each forward/backward layer"
    echo "  --no-fsdp3-strong-sync     Disable per-layer GPU synchronization"
    echo "  --launch-comm-first        Default: wait for graph grid launch (00 waits for completion)"
    echo "  --no-launch-comm-first     Keep full-iteration CUDA graphs without launch waits"
    if [[ $sweep_suffix == -no-overlap ]]; then
        echo "Usage: bash run_${device_tag}_no_overlap.sh --gpu N [--nnode N] [--cta N] [--compare] [--results-root DIR] [--dry-run]"
        echo "Run 00 alone, or 00/01/02 with --compare. All use zero pause."
        return
    fi
    cat <<HELP
Usage: bash run_${device_tag}${sweep_suffix/-/_}.sh --gpu N [--nnode N] [options]
  --gpu, --gpus N            Total GPUs (4, 8; GB200 also 16, 32, 64)
  --nnode, --nnodes N        Nodes (default NNODES or 1). GPUs per node = total GPUs / nodes
  --cta N                    CTAs per direction (default 1; DP4: 1/2/4, DP8: 1/2, DP16/32/64: 1)
  --case all|0|1|2|3|4|5     Default all runs 1-5. Select 0 for the no-overlap baseline.
  --ag-pause-cycles LIST     AG-only SM cycles, e.g. 1024,2048,3072 or none
  --both-pause-cycles LIST   Explicit AG:RS pairs, e.g. 2048:512,2048:1024 or none
  --results-root DIR         Parent of dpN-ctaC${sweep_suffix}-YYMMDD-HHMMSS (default: $default_results_dir)
  --dry-run                  Print commands and log paths without training
1 serial, 2 overlap, 3 overlap + AG pause, 4 serial + AG/RS pause,
5 overlap + AG/RS pause. Fixed pause cycles depend on total GPUs and CTAs per direction.
The pause entry runs cases 3/4/5 at five AG periods, or custom lists without baselines.
The regular entry includes both baselines with custom lists.
Multi-node: run once per node with NODE_RANK (or RANK) and MASTER_ADDR (or DLC_MASTER_ADDR).
HELP
}
fail() { echo "$*" >&2; exit 2; }
gpu= cta=1 ag_list= pairs= legacy=false selected=all
nsys_scope=node0
launch_comm_first=true
strong_sync=true
extra=()
# Existing Slurm jobs pass two positional arguments and expect a single AG value.
if [[ $sweep_suffix != -ddp && ${1:-} =~ ^[0-9]+$ && ${2:-} =~ ^[0-9]+$ ]]; then
    gpu=$1 cta=$2
    if [[ -z $sweep_suffix ]]; then legacy=true; fi
    shift 2
fi
while (( $# )); do
    if [[ $sweep_suffix == -matched ]]; then
        case $1 in
            --gpu|--gpus|--nnode|--nnodes|--results-root|--dry-run) ;;
            *) fail "Matched sweep accepts only --gpu 8, --nnode 1, --results-root and --dry-run" ;;
        esac
    fi
    if [[ $sweep_suffix == -no-overlap ]]; then
        case $1 in
            --compare) selected=compare; shift; continue ;;
            --case|--ag-pause-cycles|--both-pause-cycles) fail "No-overlap does not use $1" ;;
        esac
    fi
    if [[ $sweep_suffix == -ddp ]]; then
        case $1 in --fsdp3-strong-sync|--no-fsdp3-strong-sync|--launch-comm-first|--no-launch-comm-first|--cta|--case|--ag-pause-cycles|--both-pause-cycles) fail "DDP does not use $1" ;; esac
    fi
    case $1 in
        -h|--help) usage; exit 0 ;;
        --no-fsdp3-strong-sync) strong_sync=false; shift; continue ;;
        --fsdp3-strong-sync) strong_sync=true; shift; continue ;;
        --launch-comm-first) launch_comm_first=true; shift; continue ;;
        --no-launch-comm-first) launch_comm_first=false; shift; continue ;;
        --dry-run) extra+=(--dry-run); shift; continue ;;
        --nsys|--gpu|--gpus|--nnode|--nnodes|--cta|--case|--ag-pause-cycles|--both-pause-cycles|--results-root)
            [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1" ;;
        *) fail "Unknown option $1 (see --help)" ;;
    esac
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) NNODES=$2 ;;
        --nsys) [[ $2 == all ]] || fail "Expected --nsys all"; nsys_scope=all ;;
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
if [[ $sweep_suffix == -matched ]]; then
    [[ $device == H800 && $gpu == 8 && ${NNODES:-1} == 1 ]] || fail "Matched sweep requires one 8-GPU H800 node"
    source "$dir/../02-qwen-27b/matched_h800.sh"
elif [[ $sweep_suffix == -ddp ]]; then
    schedule=(ddp)
elif [[ $sweep_suffix == -no-overlap ]]; then
    schedule=(no-overlap)
    if [[ $selected == compare ]]; then schedule+=(serial 0:0); fi
elif [[ -n $sweep_suffix && -z $ag_list && -z $pairs ]]; then
    # H20 and H800 bracket their training presets. GB200 also covers historical NVLS balance points.
    case "$device:$gpu/$cta" in
        H20:*|H800:*) periods=("$((ag / 2))" "$((ag * 3 / 4))" "$ag" "$((ag * 5 / 4))" "$((ag * 3 / 2))") ;;
        GB200:4/1) periods=(2048 2560 3072 3328 4096) ;;
        GB200:4/2) periods=(2560 3072 4096 6144 7168) ;;
        GB200:4/4) periods=(3072 6144 10240 14336 15616) ;;
        GB200:8/1) periods=(2048 3072 4096 5120 6144) ;;
        GB200:8/2) periods=(3072 6144 8192 12288 14336) ;;
        GB200:16/1) periods=(1024 2560 3072 4096 5120) ;;
        GB200:32/1) periods=(4096 6144 7168 8192 10240) ;;
        GB200:64/1) periods=(8192 14336 16384 18432 22528) ;;
    esac
    [[ $selected == all || $selected =~ ^[345]$ ]] || fail "Pause sweep requires --case all, 3, 4 or 5"
    schedule=()
    for ag in "${periods[@]}"; do
        rs=$((ag / 2))
        if [[ $selected == all || $selected == 3 ]]; then schedule+=("$ag:0"); fi
        if [[ $selected == all || $selected == 4 ]]; then schedule+=("serial:$ag:$rs"); fi
        if [[ $selected == all || $selected == 5 ]]; then schedule+=("$ag:$rs"); fi
    done
elif [[ -z $ag_list && -z $pairs && $legacy == false ]]; then
    schedule=(serial 0:0 "$ag:0" "serial:$ag:$rs" "$ag:$rs")
    case $selected in
        all) ;;
        0|00)
            sweep_suffix=-no-overlap
            schedule=(no-overlap) ;;
        [1-5]) schedule=("${schedule[selected-1]}") ;;
        *) fail "--case must be all or 0 through 5" ;;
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
    if [[ -n $sweep_suffix ]]; then
        (( ${#schedule[@]} > 2 )) || fail "Specify at least one nonzero pause"
        schedule=("${schedule[@]:2}")
    fi
fi
if [[ -z $sweep_suffix && ${FSDP3_SERIAL_ONLY:-0} == 1 ]]; then schedule=(serial); fi
source "$dir/profile_fsdp3.sh"
hardware=()
if [[ $device != GB200 ]]; then
    hardware+=(--override model.kv_channels=128)
fi
profile_fsdp3 "$device" "$gpu" "$cta" --model 27b --num-layers 8 --full \
    --seq 4096 --mbs 1 --gbs "$((4 * gpu))" --precision bf16 \
    ${hardware[@]+"${hardware[@]}"} ${extra[@]+"${extra[@]}"}
