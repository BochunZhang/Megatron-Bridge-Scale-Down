#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
end_to_end=false layers=8 strong_sync=true result_suite=03-qwen-27b
if [[ $1 == end-to-end ]]; then
    end_to_end=true strong_sync=false result_suite=05-qwen-27b-end-to-end
    shift
fi
platform=$1 experiment=$2
shift 2
# Always compare paired and independent warps under identical layer boundaries.
if [[ $experiment == 09 ]]; then
    strong_sync=true
    unset MCORE_FSDP_FWD_CTAS MCORE_FSDP_FWD_AG_PAUSE_CYCLES MCORE_FSDP_BWD_AG_PAUSE_CYCLES
fi
unset NCCL_MULTIMEM_MBARRIER
fail() { echo "$*" >&2; exit 2; }
case $platform in
    gb200) device=GB200 ;;
    h800) device=H800 ;;
    *) fail "Expected gb200 or h800" ;;
esac
gpu= pauses= pause= cta= sms= legacy=false launch_comm_first=true
kv_channels=256 dry_run=false gemm_margin= gemm_backend=te
reverse_09=false no_sm_margin=false
compare_clusters=false lock_gpu_1800=false fsdp3_locked_ids=
extra=()
while (( $# )); do
    case $1 in
        --help|-h)
            if [[ $experiment == 09 ]]; then
                echo "09: serial, split, warp and mbarrier 8+8, 6+6, 4+4 (strong sync, zero pause) --gpu N [--cta 1|2|4|6] [--lock (1800 MHz)] [--reverse] [--no-sm-margin (H800)] [--nnode N] [--dry-run] [--results-root DIR] [--nsys all]"
                exit 0
            fi
            if [[ $end_to_end == true ]]; then
                if [[ $device == H800 ]]; then
                    echo "H800 (DP4: 6 layers, DP8: 10 layers): --gpu 4|8 [--sync] [--dry-run] [--results-root DIR] [--nsys all]"
                else
                    echo "GB200 (DP8: 48 layers, DP16/32/64: 64 layers): --gpu 8|16|32|64 [--sync] [--nnode N] [--dry-run] [--results-root DIR] [--nsys all]"
                fi
                echo "00: baseline only by default, --sync adds the placeholder control [--placeholder-sms N]   00/01/02/04/07/08: --cta N"
                echo "01/06: --pause N   03/05: --pause N,...   08: --pauses F_AG,B_AG,B_RS"
                exit 0
            fi
            echo "Experiment $experiment on $device --gpu N [--nnode N] [--dry-run] [--results-root DIR] [--nsys all]"
            echo "00: --placeholder-sms N   00/01/02/04: --cta N   03/05: --pause 0,1024,2048   01/06: --pause N"
            echo "H800 07: --cta N (backward per direction) [--kv-channels 128|256]"
            echo "GB200 07/08: --cta N (backward per direction); 08: --pauses F_AG,B_AG,B_RS"
            exit ;;
        --sync)
            [[ $end_to_end == true ]] || fail "--sync requires the end-to-end suite"
            strong_sync=true; shift; continue ;;
        --compare-clusters) compare_clusters=true; shift; continue ;;
        --no-sm-margin)
            [[ $device == H800 && $experiment == 09 ]] || fail "--no-sm-margin requires H800 09"
            no_sm_margin=true
            shift
            continue ;;
        --reverse) [[ $experiment == 09 ]] || fail "--reverse requires 09"; reverse_09=true; shift; continue ;;
        --lock) [[ $experiment == 09 ]] || fail "--lock requires 09"; lock_gpu_1800=true; shift; continue ;;
        --dry-run) dry_run=true; extra+=(--dry-run); shift; continue ;;
    esac
    [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) NNODES=$2 ;;
        --cta) cta=$2 ;;
        --kv-channels)
            [[ $end_to_end == false && $platform == h800 && $experiment == 07 && $2 =~ ^(128|256)$ ]] || fail "Expected H800 03 suite 07 kv_channels 128 or 256"
            kv_channels=$2 ;;
        --pause) pause=$2 ;;
        --pauses) [[ $experiment == 08 ]] || fail "--pauses requires 08"; pauses=$2 ;;
        --gemm-backend)
            [[ $device == H800 && $experiment == 00 && $2 == triton ]] || fail "Expected H800 00 triton"
            gemm_backend=$2 ;;
        --gemm-margin)
            [[ $device == H800 && $experiment == 00 && $2 =~ ^[12]$ ]] || fail "Expected H800 00 margin 1 or 2"
            gemm_margin=$2 ;;
        --placeholder-sms) [[ $experiment == 00 ]] || fail "Placeholder requires 00"; sms=$2 ;;
        --results-root) RESULTS_ROOT=$2 ;;
        --nsys) [[ $2 == all ]] || fail "Expected --nsys all"; nsys_scope=all ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done
if [[ -n $sms && $strong_sync == false ]]; then
    fail "--placeholder-sms requires --sync for layer synchronization"
fi
sms=${sms:-1}
[[ $sms =~ ^[1-9][0-9]*$ ]] || fail "Expected positive --placeholder-sms"
if [[ $end_to_end == true ]]; then
    case $device/$gpu in
        H800/4) layers=6 kv_channels=128 ;;
        H800/8) layers=10 kv_channels=128 ;;
        GB200/8) layers=48 ;;
        GB200/16|GB200/32|GB200/64) layers=64 ;;
        *) fail "Expected H800 --gpu 4/8 or GB200 --gpu 8/16/32/64" ;;
    esac
    [[ $gemm_backend == te && -z $gemm_margin && $compare_clusters == false ]] || fail "GEMM controls require the 03 suite"
    if [[ $strong_sync == true ]]; then result_suite+=-sync; fi
fi
case $device/$gpu in
    GB200/4) widths=(6 4 2 1); period=23552 ;;
    GB200/8) widths=(4 2 1); period=28672 ;;
    GB200/16) widths=(2 1); period=6144 ;;
    GB200/32) widths=(1); period=7168 ;;
    GB200/64) widths=(1); period=16384 ;;
    H800/4) widths=(4 2 1); period=15616 ;;
    H800/8) widths=(2 1); period=14336 ;;
    *) fail "Expected --gpu 4/8 on H800 or 4/8/16/32/64 on GB200" ;;
esac
if [[ -n $cta ]]; then
    [[ $experiment =~ ^0[0124789]$ && $cta =~ ^(1|2|4|6)$ ]] || fail "Invalid --cta for $experiment"
    widths=("$cta")
fi
if [[ -n $pause ]]; then
    [[ $experiment =~ ^0[1356]$ && $pause =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || fail "Invalid --pause"
    if [[ $experiment =~ ^0[16]$ ]]; then
        [[ $pause != *,* && $pause != 0 ]] || fail "Expected one positive AG pause"
        period=$pause
    fi
fi
if [[ $experiment =~ ^0[356]$ ]]; then
    case $gpu in
        4) periods=(0 2048 2560 3072 3328 4096); period=3328 ;;
        8) periods=(0 3072 4096 5120 6144 7168); period=6144 ;;
        16) periods=(0 1024 2560 3072 4096 5120); period=3072 ;;
        32) periods=(0 4096 6144 7168 8192 10240) ;;
        64) periods=(0 8192 14336 16384 18432 22528) ;;
    esac
    if [[ -n $pause ]]; then
        IFS=, read -ra periods <<< "$pause"
        period=${periods[0]}
    elif [[ $experiment == 03 && $result_suite == 03-qwen-27b && $device/$gpu == GB200/32 ]]; then
        periods=(0 5120 6144 8192 10240 12288)
    elif [[ $experiment == 03 ]]; then
        for i in "${!periods[@]}"; do periods[i]=$((periods[i] / 2)); done
    fi
    widths=(1)
elif [[ $experiment == 00 ]]; then
    widths=("${cta:-1}")
elif [[ $experiment == 01 || $experiment == 09 ]]; then
    widths=("${widths[0]}")
    if [[ $experiment == 09 && -z $cta ]]; then
        if [[ $device/$gpu == GB200/16 ]]; then
            widths+=(4)
        elif [[ ${widths[0]} != 2 ]]; then
            widths+=(2)
        fi
    fi
fi

if [[ $platform == h800 && ( $experiment == 07 || ( $end_to_end == true && $experiment == 08 ) ) ]]; then
    # Keep forward AG at or above the H800 AG-only sweep floor.
    fmin=$((8 / gpu))
    (( widths[0] <= 2 * fmin )) || fail "Unsupported H800 $experiment CTA count for DP=$gpu"
    if [[ $experiment == 08 ]]; then
        # Start from the fastest zero-pause split in the 03 H800 run.
        widths=("${cta:-$fmin}")
        if [[ $gpu == 4 ]]; then preset=512,1024,512; else preset=3584,3072,1024; fi
    fi
    unset MCORE_FSDP_BWD_AG_PAUSE_CYCLES
elif [[ $experiment == 07 || $experiment == 08 ]]; then
    [[ $platform == gb200 ]] || fail "08 requires GB200"
    # FWD AG floor, BWD per-direction floor, then exploratory SM cycles.
    case $gpu in
        4)  fmin=4 bmin=2 preset=1024,1024,512 ;;
        8)  fmin=2 bmin=1 preset=1024,1536,1024 ;;
        16) fmin=1 bmin=1 preset=2560,3072,1536 ;;
        32) fmin=1 bmin=1 preset=6144,7168,3584 ;;
        64) fmin=1 bmin=1 preset=8192,8192,4096 ;;
    esac
    if [[ -n $cta ]]; then
        (( cta >= bmin )) || fail "Below measured RS floor for DP=$gpu"
    elif [[ $experiment == 08 ]]; then
        widths=("$bmin")
    elif [[ $gpu == 4 ]]; then
        widths=(6 4 2)
    fi
    unset MCORE_FSDP_BWD_AG_PAUSE_CYCLES
fi

# Each entry contains mode, AG cycles, RS cycles, AG warps, and idle SMs.
schedule=()
case $experiment in
    00)
        schedule=(00-no-overlap:0:0:0:0)
        if [[ $strong_sync == true ]]; then
            schedule+=("01-placeholder:0:0:0:$sms")
        else
            echo "Running baseline only. Use --sync for the matched baseline and SM placeholder control."
        fi ;;
    01) schedule=(01-serial:0:0:0:0 02-overlap:0:0:0:0 "03-overlap-ag-pause:$period:0:0:0") ;;
    09)
        schedule=(01-serial:0:0:0:0 02-overlap:0:0:0:0)
        for w in 8 6 4; do
            schedule+=("warp:0:0:$w:0" "mbarrier:0:0:$w:0")
        done
        if [[ $reverse_09 == true ]]; then
            # Reverse the entire run, including the outer CTA sweep.
            reversed=()
            for ((i=${#widths[@]}-1; i>=0; i--)); do reversed+=("${widths[i]}"); done
            widths=("${reversed[@]}")
            reversed=()
            for ((i=${#schedule[@]}-1; i>=0; i--)); do reversed+=("${schedule[i]}"); done
            schedule=("${reversed[@]}")
        fi ;;
    02) schedule=(rs-only:0:0:0:0) ;;
    04) schedule=(ag-only:0:0:0:0) ;;
    03|05)
        for cycles in "${periods[@]}"; do
            if [[ $experiment == 03 ]]; then schedule+=("rs-only:0:$cycles:0:0")
            else schedule+=("ag-only:$cycles:0:0:0"); fi
        done ;;
    06)
        for w in 8 6 4; do
            schedule+=("warp:0:0:$w:0" "warp:$period:0:$w:0")
        done ;;
    07|08)
        schedule=(split:0:0:0:0)
        if [[ $experiment == 08 ]]; then
            pauses=${pauses:-$preset}
            [[ $pauses =~ ^[0-9]+,[0-9]+,[0-9]+$ ]] || fail "Expected F_AG,B_AG,B_RS"
            IFS=, read -r fa ba br <<< "$pauses"
            for value in "$fa" "$ba" "$br"; do
                [[ $value =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( value <= 4294967295 )) || fail "Invalid pause cycles"
            done
            # Keep the zero control and avoid duplicate single-axis cases.
            if (( fa && (ba || br) )); then schedule+=("split:0:0:0:0:$fa"); fi
            if (( ba && br )); then schedule+=("split:$ba:0:0:0:$fa"); fi
            if (( fa || ba || br )); then schedule+=("split:$ba:$br:0:0:$fa"); fi
        fi ;;
    *) fail "Unknown experiment" ;;
esac
unset Q27_TRITON_GEMM
if [[ $gemm_backend == triton ]]; then
    [[ -z $gemm_margin && $sms == 1 ]] || fail "Triton requires default 0/1 pair without TE margin"
    unset NVTE_EXT_MARGIN_SM
    export Q27_TRITON_GEMM=1
fi
if [[ -n $gemm_margin ]]; then
    schedule=("01-placeholder:0:0:0:$gemm_margin")
fi
unset FSDP3_PLACEHOLDER_CLUSTER_SIZE
if [[ $compare_clusters == true ]]; then
    [[ $gemm_margin == 2 && $gemm_backend == te ]] || fail "Cluster comparison requires --gemm-margin 2"
    export NCCL_CGA_CLUSTER_SIZE=2
    schedule=(00-no-overlap:0:0:0:0 01-placeholder:0:0:0:2 independent:0:0:0:2)
fi
configure_qwen_case() {
    local warps rs_warps idle forward_pause fwd=$ctas bwd=$ctas
    IFS=: read -r mode cycles rs warps idle forward_pause <<< "$1"
    level=3
    if [[ $experiment == 09 ]]; then
        export NCCL_MULTIMEM_MBARRIER=0
        if [[ $mode == mbarrier ]]; then export NCCL_MULTIMEM_MBARRIER=1; fi
    fi
    flags=(--grad-comm-dtype bf16 --symmetric --multimem --persistent --launch-comm-first
        --fsdp3-ag-pause-cycles "$cycles" --fsdp3-rs-pause-cycles "$rs")
    if [[ $strong_sync == true ]]; then
        flags+=(--fsdp3-strong-sync)
    else
        flags+=(--override ddp.fsdp3_strong_sync=false)
    fi
    case $mode in
        00-no-overlap|01-placeholder|independent)
            flags+=(--override ddp.fsdp3_no_overlap=true --override "ddp.fsdp3_placeholder_sms=$idle")
            if (( idle == 2 )); then
                export NCCL_CGA_CLUSTER_SIZE=2
                echo "Two-SM placeholder: NCCL_CGA_CLUSTER_SIZE=$NCCL_CGA_CLUSTER_SIZE"
            fi
            fwd=$idle bwd=$idle
            if [[ $compare_clusters == true ]]; then
                fwd=2 bwd=2
                unset FSDP3_PLACEHOLDER_CLUSTER_SIZE
                if [[ $mode == independent ]]; then
                    export FSDP3_PLACEHOLDER_CLUSTER_SIZE=1
                fi
            fi
            if [[ $mode == 01-placeholder && $idle == 2 ]]; then mode="clustered"; fi
            if (( idle )); then mode+="-$idle"; fi ;;
        02-overlap|03-overlap-ag-pause)
            flags+=(--fsdp3-ag-rs-overlap); bwd=$((2 * ctas)) ;;
        split)
            flags+=(--fsdp3-ag-rs-overlap)
            if (( fwd < fmin )); then fwd=$fmin; fi
            bwd=$((2 * ctas))
            export MCORE_FSDP_FWD_CTAS=$fwd MCORE_FSDP_FWD_AG_PAUSE_CYCLES=${forward_pause:-0}
            mode="split-f${fwd}ag${forward_pause:-0}-b${ctas}x2" ;;
        rs-only) level=2; fwd=0 ;;
        ag-only) flags+=(--override ddp.fsdp_all_gather_only=true) ;;
        warp|mbarrier)
            rs_warps=$((16 - warps))
            if [[ $experiment == 09 ]]; then rs_warps=$warps; fi
            flags+=(--fsdp3-warp-specialization "$warps" "$rs_warps")
            mode+="-$warps-$rs_warps" ;;
    esac
    flags+=(--fsdp "$level")
    if [[ $no_sm_margin == true ]]; then fwd=0 bwd=0; fi
    export NVTE_FWD_LAYERNORM_SM_MARGIN=$fwd NVTE_BWD_LAYERNORM_SM_MARGIN=$bwd
    # TE uses one GEMM target per process. Backward has the peak concurrent CTA count.
    if [[ $device == H800 && $gemm_backend == te ]]; then
        export NVTE_EXT_MARGIN_SM=$bwd
        echo "TE GEMM NVTE_EXT_MARGIN_SM=$NVTE_EXT_MARGIN_SM"
    fi
    if [[ -n $gemm_margin ]]; then mode="te-margin-$gemm_margin-$mode"; fi
    if [[ $gemm_backend == triton ]]; then mode="triton-$mode"; fi
    label="$mode-ag$cycles-rs$rs"
    report="qwen35-27b-${layers}L-full-bf16-fsdp$level-persistent-$device-gpu$dp-cta$ctas-$experiment-$label-seq4096-mbs1-gbs$((4*dp))-node$rank$stamp"
    echo "DP=$dp CTA=$ctas $label margin=$fwd/$bwd"
}
# v4-wait builds share a version string but differ in split CTA support.
root=$(cd "$(dirname "$0")/../../../../.." && pwd)
if [[ $dry_run == false && $experiment =~ ^0[789]$ ]]; then
    # Match the worker's import path, including editable installs and explicit overrides.
    comm=$(
        if [[ -n "${MEGATRON_LM_DIR:-}" ]]; then
            export PYTHONPATH="${MEGATRON_LM_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
        fi
        uv run --no-sync python - <<'PYTHON'
import sys
from importlib.util import find_spec
from pathlib import Path

if find_spec("megatron") is None or (core := find_spec("megatron.core")) is None or not core.origin:
    sys.exit(f"Cannot locate megatron.core in {sys.executable}")
sys.stdout.write(str(Path(core.origin).parent / "distributed/fsdp/src/megatron_fsdp/fsdp3_communication.py"))
PYTHON
    ) || fail "Cannot resolve Megatron-LM in the training environment"
    [[ -r "$comm" ]] || fail "Cannot read MCore FSDP3 source: $comm"
    echo "MCore FSDP3: $comm"
    keys=(MCORE_FSDP_FWD_CTAS MCORE_FSDP_FWD_AG_PAUSE_CYCLES)
    if [[ $experiment == 09 ]]; then keys=(MCORE_FSDP_PERSISTENT_CTAS launch_standard); fi
    for key in "${keys[@]}"; do
        grep -q "$key" "$comm" || fail "MCore source $comm lacks $key"
    done
fi
build=build
[[ $device != H800 ]] || build=build-sm_90
sdk="$root/nccl/nccl-2.32.3-persistent-multimem-ag-rs"
lib="${sdk}-qwen03/$build/lib/libnccl.so.2"
if [[ ! -f $lib ]]; then lib="$sdk/$build/lib/libnccl.so.2"; fi
if [[ $experiment == 09 ]]; then lib="${sdk}-mbarrier/$build/lib/libnccl.so.2"; fi
export FSDP3_PERSISTENT_NCCL_LIB="${FSDP3_PERSISTENT_NCCL_LIB:-$lib}"
if [[ $dry_run == false && ( $experiment == 00 || $experiment == 06 || $experiment == 09 ||
      ( $experiment =~ ^0[178]$ && ${widths[0]} == 6 ) ) ]]; then
    lib=$FSDP3_PERSISTENT_NCCL_LIB
    variant=--qwen03
    if [[ $experiment == 09 ]]; then variant=--mbarrier; fi
    hint="Run bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh $variant from the repo root and check FSDP3_PERSISTENT_NCCL_LIB"
    [[ -r $lib ]] || fail "Cannot read $lib. $hint"
    symbols=$(nm -D --defined-only "$lib") || fail "Cannot inspect $lib with nm. $hint"
    # The original v4-wait library already supports 16-warp mixed batches.
    required=(ncclMultimemStartEx ncclMultimemPlanRecordFirst)
    if [[ $experiment == 09 ]]; then
        required+=(ncclMultimemStartWarp ncclMultimemPlanRecordWarp ncclMultimemWarpMbarrier ncclMultimemSupportsWarpPair ncclMultimemMaxSplitCtas)
    elif [[ $experiment == 06 ]]; then
        required+=(ncclMultimemStartWarp ncclMultimemPlanRecordWarp)
    elif [[ ${widths[0]} == 6 ]]; then
        required=(ncclMultimemMaxSplitCtas "${required[@]}")
    fi
    for symbol in "${required[@]}"; do
        grep -qw "$symbol" <<< "$symbols" || fail "Incompatible NCCL: $lib lacks $symbol. $hint"
    done
    echo "Qwen 03 NCCL: $lib"
fi
source "$(dirname "$0")/../script/profile_fsdp3.sh"
default_results_dir="results/scale-down/03-motivation/02-fsdp3-influence-on-training/$result_suite"
if [[ $end_to_end == true && -n ${RESULTS_ROOT:-} ]]; then
    RESULTS_ROOT="${RESULTS_ROOT%/}/$result_suite"
fi
entries=("$(dirname "$0")"/run_"${platform}_${experiment}"_*.sh)
[[ ${#entries[@]} == 1 && -f ${entries[0]} ]] || fail "Expected one launcher for $platform $experiment"
name=${entries[0]##*/}
name=${name#run_${platform}_}
qwen_result_path="$platform/${name%.sh}"
sweep_suffix="-$experiment"
if [[ $device == H800 ]]; then extra+=(--override "model.kv_channels=$kv_channels"); fi
for width in "${widths[@]}"; do
    profile_fsdp3 "$device" "$gpu" "$width" --model 27b --num-layers "$layers" --full \
        --seq 4096 --mbs 1 --gbs "$((4 * gpu))" --precision bf16 ${extra[@]+"${extra[@]}"}
done
