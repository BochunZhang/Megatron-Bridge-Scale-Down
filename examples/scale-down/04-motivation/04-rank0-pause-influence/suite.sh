#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
platform=gb200
if [[ ${1:-} == h800 ]]; then platform=h800; shift; fi
variant=${1:?Expected a compute variant}
shift
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../../../.." && pwd)
common="$root/scripts/scale-down/common"
source "$dir/../benchmark_sync.sh"
source "$common/run_timestamp_and_logs.sh"
fail() { echo "$*" >&2; exit 2; }

gpu= nodes=${NNODES:-1} op=both ag= rs= pause= ag_cta= rs_cta= cta=1 groups=5 kernels=10 warmup=2 size=8192 freq=100000
model_name=GB200
clock_policy="1800 MHz"
gpu_help="4|8|16|32|64"
if [[ $platform == h800 ]]; then
    gpu=8
    gpu_help="4|8 (single node)"
    model_name=H800
    clock_policy="monitor clocks only"
    export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID
fi
dry=false
base_pause=0
pause_rank=0
sync_only=false
all_rank_metrics=false
# benchmark_sync.sh includes this field in the cross-node launch plan.
report_only=true
results=${RESULTS_ROOT:-"$root/results/scale-down/04-motivation/04-rank0-pause-influence"}
unset NVTE_EXT_MARGIN_SM
case $variant in
    gemm) shape="FC2 dX 4096x17408x5120" ;;
    gemm_with_margin) shape="FC2 dX 4096x17408x5120"; export NVTE_EXT_MARGIN_SM=1 ;;
    gemm_more_wave) shape="O dX 4096x6144x5120" ;;
    gemm_more_wave_with_margin) shape="O dX 4096x6144x5120"; export NVTE_EXT_MARGIN_SM=1 ;;
    rmsnorm) shape="Q RMSNorm 98304x256" ;;
    rmsnorm_hidden) shape="Hidden RMSNorm 4096x5120" ;;
    *) fail "Unknown compute variant $variant" ;;
esac
while (( $# )); do
    case $1 in
        --help|-h)
            echo "$model_name AG / RS + $variant --gpu $gpu_help [--nnode N] [--op both|ag|rs]"
            echo "  [--pause LIST | --ag-pause LIST --rs-pause LIST] [--ag-cta N] [--rs-cta N]"
            echo "  [--pause-rank 0] Global rank to sweep. All other ranks use --base-pause (default 0)."
            echo "  [--sync-only] Selected rank joins SM barriers without issuing payload. No pause sweep or CE."
            echo "  [--base-pause 0] Minimum SM cycles on the selected rank. Separate 1 MiB CE AG control."
            echo "  [--cta 1] [--groups 5] [--kernels 10] [--size-mib 8192] [--warmup 2] [--metric 100000]"
            echo "  [--results-root DIR] [--dry-run] [--all-rank-metrics (H800 only)]"
            echo "  Capture only. Download the node0 report and run.json for local analysis."
            exit ;;
        --dry-run) dry=true; shift; continue ;;
        --sync-only) sync_only=true; shift; continue ;;
        --all-rank-metrics) all_rank_metrics=true; shift; continue ;;
        --report-only) shift; continue ;;  # Compatibility with earlier launch commands.
    esac
    [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --nnode|--nnodes) nodes=$2 ;;
        --op) op=$2 ;;
        --pause) pause=$2 ;;
        --pause-rank) pause_rank=$2 ;;
        --base-pause) base_pause=$2 ;;
        --ag-pause) ag=$2 ;;
        --rs-pause) rs=$2 ;;
        --cta) cta=$2 ;;
        --ag-cta) ag_cta=$2 ;;
        --rs-cta) rs_cta=$2 ;;
        --groups) groups=$2 ;;
        --kernels) kernels=$2 ;;
        --size-mib) size=$2 ;;
        --warmup) warmup=$2 ;;
        --metric) freq=$2 ;;
        --results-root) results=$2 ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done
if $all_rank_metrics && [[ $platform != h800 ]]; then fail "--all-rank-metrics requires H800"; fi
if [[ $platform == h800 && ( $nodes != 1 || ! $gpu =~ ^(4|8)$ ) ]]; then
    fail "H800 requires 4 or 8 GPUs on a single node"
fi
case $gpu in
    4)  ag_default=0,512,1024,2048,4096; rs_default=0,256,512,1024,2048 ;;
    8)  ag_default=0,512,1024,1536,3072; rs_default=0,1024,2048,2560,3072 ;;
    16) ag_default=0,2048,2560,3072,3584; rs_default=0,1280,1536,3072,4096,5120 ;;
    32)
        ag_default=0,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,7680
        rs_default=0,256,512,768,1024,1280,1536,1792,2048,3072,3584,4096,4608
        ;;
    64) ag_default=0,4096,6144,8192,10240,12288,13312; rs_default=0,6144,7168,7680,8192,8704 ;;
    *) fail "Expected --gpu 4|8|16|32|64" ;;
esac
normalize_pauses() {
    local values=$1 seen=, value
    local -a cycles
    [[ $values =~ ^(0|[1-9][0-9]{0,9})(,(0|[1-9][0-9]{0,9}))*$ ]] || fail "Invalid pause list"
    IFS=, read -ra cycles <<< "$values"
    for value in "${cycles[@]}"; do
        (( value <= 4294967295 )) && [[ $seen != *",$value,"* ]] || fail "Invalid or duplicate pause $value"
        seen+="$value,"
    done
    [[ $seen == *,0,* ]] || values=0,$values
    echo "$values"
}
[[ $op == ag || $op == rs || $op == both ]] || fail "Expected --op ag|rs|both"
[[ $pause_rank =~ ^(0|[1-9][0-9]?)$ ]] && (( pause_rank < gpu )) ||
    fail "Expected --pause-rank to be a global rank in [0, $((gpu - 1))]"
[[ $base_pause =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( base_pause <= 4294967295 )) ||
    fail "Expected --base-pause in [0, 4294967295]"
[[ -z $pause || -z $ag$rs ]] || fail "Choose --pause or per-direction lists"
[[ $op != ag || -z $rs$rs_cta ]] || fail "RS options require RS"
[[ $op != rs || -z $ag$ag_cta ]] || fail "AG options require AG"
if $sync_only; then
    [[ $base_pause == 0 && ${pause:-0} == 0 && ${ag:-0} == 0 && ${rs:-0} == 0 ]] ||
        fail "--sync-only requires zero pause on all ranks"
    ag_default=0
    rs_default=0
fi
ag_cta=${ag_cta:-$cta}
rs_cta=${rs_cta:-$cta}
for width in "$cta" "$ag_cta" "$rs_cta"; do
    [[ $width =~ ^(1|2|4|6|8)$ ]] || fail "Invalid CTA count"
done
if [[ $op != rs ]]; then ag=$(normalize_pauses "${pause:-${ag:-$ag_default}}"); fi
if [[ $op != ag ]]; then rs=$(normalize_pauses "${pause:-${rs:-$rs_default}}"); fi
for value in "$nodes" "$groups" "$kernels" "$warmup" "$size" "$freq"; do
    [[ $value =~ ^[1-9][0-9]{0,8}$ ]] || fail "Expected a positive integer, got $value"
done
(( gpu % nodes == 0 && size < 65536 && freq >= 10000 && freq <= 200000 )) || fail "Invalid nodes, size or frequency"
if ! $sync_only; then (( size >= gpu )) || fail "CE AG requires at least 1 MiB per rank"; fi
if $all_rank_metrics && (( kernels < 2 )); then fail "--all-rank-metrics needs at least two kernels"; fi
per_node=$((gpu / nodes))
export NNODES=$nodes MASTER_PORT=${MASTER_PORT:-29501}
if (( nodes == 1 )); then
    export NODE_RANK=0 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo
else
    export NODE_RANK=${NODE_RANK:-${RANK:-}} MASTER_ADDR=${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}
    if $dry; then export NODE_RANK=${NODE_RANK:-0} MASTER_ADDR=${MASTER_ADDR:-localhost}; fi
    [[ $NODE_RANK =~ ^(0|[1-9][0-9]?)$ && $NODE_RANK -lt $nodes && -n $MASTER_ADDR ]] ||
        fail "Set NODE_RANK and MASTER_ADDR on each node"
    if ! $dry; then
        source "$common/gloo_socket_ifname.sh"
        resolve_gloo_socket_ifname "$nodes"
    fi
fi

sdk="$root/nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg"
prefix="$sdk/build"
metrics="$root/examples/gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config"
if [[ $platform == h800 ]]; then
    export NCCL_PREFIX=${NCCL_PREFIX:-"$sdk/build-sm_90"}
    prefix=$NCCL_PREFIX
    metrics="$root/examples/gb200/nvls-collective-gemm-background/hopper-hbm-nvlink.config"
    if $all_rank_metrics; then metrics="$dir/h800-user-data.config"; fi
fi
export FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
rs_pause_position=after-stg
resolve_run_time "$dry" >/dev/null
scope=node0
case $op in
    ag) directions=ag; cta_tag=ag$ag_cta; margin=$ag_cta ;;
    rs) directions=rs; cta_tag=rs$rs_cta; margin=$rs_cta ;;
    both) directions=ag-rs; cta_tag=ag$ag_cta-rs$rs_cta; margin=$((ag_cta > rs_cta ? ag_cta : rs_cta)) ;;
esac
export NVTE_FWD_LAYERNORM_SM_MARGIN=$margin NVTE_BWD_LAYERNORM_SM_MARGIN=$margin NVTE_NORM_FWD_USE_CUDNN=0
variant_dir="$results/$platform/rank0_pause_influence_on_$variant"
rank_tag=
if (( pause_rank != 0 )); then rank_tag="-pause-rank-$pause_rank"; fi
if $sync_only; then rank_tag+="-sync-only"; fi
out="$variant_dir/dp$gpu-$cta_tag-base-pause-$base_pause$rank_tag-$RUN_TIME/node$NODE_RANK"
report="$out/$platform-rank0-pause-$directions-$variant-base-pause-$base_pause$rank_tag"
nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
if [[ -z ${NSYS_BIN:-} && ! -x $nsys ]]; then nsys=nsys; fi
command=()
if (( NODE_RANK == 0 )); then
    devices=all
    [[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || devices=cuda-visible
    if [[ $platform == h800 ]]; then
        rank0_device=${CUDA_VISIBLE_DEVICES:-0}
        rank0_device=${rank0_device%%,*}
        [[ $rank0_device =~ ^[0-9]+$ ]] || fail "Use numeric H800 CUDA_VISIBLE_DEVICES in PCI order"
        if ! $all_rank_metrics; then devices=$rank0_device; fi
    fi
    command=("$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-event-trace=false
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node
        --gpu-metrics-devices="$devices" --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$freq"
        --output="$report" --export=none --stats=false)
fi
options=(--base-pause "$base_pause" --pause-rank "$pause_rank")
if $sync_only; then options+=(--sync-only); fi
if $all_rank_metrics; then options+=(--all-rank-metrics); fi
if [[ -n $ag ]]; then options+=(--ag-pause "$ag" --ag-cta "$ag_cta"); fi
if [[ -n $rs ]]; then options+=(--rs-pause "$rs" --rs-cta "$rs_cta"); fi
command+=(uv run --no-sync python -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$per_node"
    --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT"
    "$dir/benchmark.py" --platform "$platform" --variant "$variant" "${options[@]}" --size-mib "$size" --groups "$groups"
    --kernels "$kernels" --warmup "$warmup" --metric "$freq" --out "$out")
echo "$model_name DP=$gpu, $nodes nodes, $clock_policy, BF16 $shape, CUDA Graph, communication first"
echo "GEMM margin=${NVTE_EXT_MARGIN_SM:-unset} RMSNorm margin=$margin (forward only)"
echo "NCCL=$FSDP3_PERSISTENT_NCCL_LIB, rs_pause_position=$rs_pause_position"
echo "Selected global rank $pause_rank (node $((pause_rank / per_node)), local rank $((pause_rank % per_node)))"
if (( pause_rank == 0 )); then
    echo "Global ranks 1..$((gpu - 1)) cycles=$base_pause"
else
    echo "All ranks except global rank $pause_rank cycles=$base_pause"
fi
show_sweep() {
    local label=$1 requested=$2 value effective=
    local -a cycles
    IFS=, read -ra cycles <<< "$requested"
    for value in "${cycles[@]}"; do
        effective+=${effective:+,}$((value > base_pause ? value : base_pause))
    done
    echo "$label rank $pause_rank cycles=$effective (requested=$requested)"
}
if [[ -n $ag ]]; then show_sweep "STMC AG ($ag_cta CTA)" "$ag"; fi
if [[ -n $rs ]]; then show_sweep "LDMC RS ($rs_cta CTA)" "$rs"; fi
if $sync_only; then
    echo "Sync-only: global rank $pause_rank keeps both SM barriers, issues zero payload. No CE AG control."
    if [[ -n $rs ]]; then echo "RS peers still read all ranks' inputs through LDMC."; fi
else
    echo "Separate CE AG control: direct multicast, 0 CTA, 1 MiB chunks, no SM pause"
fi
echo "Results: $out"
if $dry; then printf '%q ' "${command[@]}"; echo; exit; fi

mkdir -p "$(dirname "$out")"
mkdir "$out"
log_file="$out/benchmark.log"
launch() {
    stage=setup locked=false monitor=
    release_clocks() {
        if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; monitor=; fi
        if [[ $platform == gb200 ]]; then nvidia-smi -i "$ids" --reset-gpu-clocks; fi
    }
    trap finish_launch EXIT
    # Use the same rendezvous path even if the nodes disagree on the pause settings.
    prepare_launch_sync "base_pause=$base_pause pause_rank=$pause_rank sync_only=$sync_only" \
        "$variant_dir/.sync/dp$gpu-$cta_tag-$RUN_TIME"
    stage=preflight
    if ! LC_ALL=C grep -aqF 'NCCL version 2.32.3-persistent-multimem-ag-rs-v5-after-stg+cuda' "$FSDP3_PERSISTENT_NCCL_LIB"; then
        fail "Missing or incorrect persistent NCCL 2.32.3 V5 after-stg at $FSDP3_PERSISTENT_NCCL_LIB"
    fi
    RANK0_NCCL_SHA256=$(sha256sum "$FSDP3_PERSISTENT_NCCL_LIB")
    export RANK0_NCCL_SHA256=${RANK0_NCCL_SHA256%% *}
    candidates=("$root/../megatron-lm" "$root/3rdparty/Megatron-LM" "$root/../Megatron-LM-Scale-Down")
    if [[ -n ${MEGATRON_LM_DIR:-} ]]; then candidates=("$MEGATRON_LM_DIR"); fi
    for candidate in "${candidates[@]}"; do
        fsdp="$candidate/megatron/core/distributed/fsdp/src/megatron_fsdp"
        if [[ -r $fsdp/sm_placeholder.cu && -r $fsdp/sm_placeholder.py && -r $fsdp/multimem.py ]] &&
            grep -q ncclMultimemPlanRecordFirst "$fsdp/multimem.py" &&
            grep -q MultimemGraphBatch "$fsdp/multimem.py" &&
            grep -q active_plan_storage "$candidate/megatron/core/full_cuda_graph.py"; then
            MEGATRON_LM_DIR=$(cd "$candidate" && pwd -P)
            export MEGATRON_LM_DIR
            break
        fi
        fsdp=
    done
    [[ -n $fsdp ]] || fail "Set MEGATRON_LM_DIR to a compatible core_v0.19.0_scale_down checkout"
    inventory=$(bash "$common/nvidia_gpu_info.sh")
    IFS=$'\t' read -r model visible <<< "$inventory"
    [[ $model == *"$model_name"* && $visible == "$per_node" ]] || fail "Expected $per_node visible $model_name GPUs, got $inventory"
    unset NCCL_ALGO NCCL_PROTO NCCL_CTA_POLICY NCCL_SYM_CTAS
    unset NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES
    export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_CUMEM_ENABLE=1 NCCL_ENQUEUE_REARCH_ENABLE=0 NCCL_CE_MC_SELF_IMPORT=1
    export NCCL_SYM_KERNEL='AllGather:AllGather_STMC;ReduceScatter:ReduceScatter_LDMC' NCCL_SYM_CE_THRESHOLD=9223372036854775807
    export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT NCCL_DEBUG_FILE="$out/nccl-%h-%p.log"
    export PYTHONPATH="$MEGATRON_LM_DIR${PYTHONPATH:+:$PYTHONPATH}" TORCH_EXTENSIONS_DIR="$out/extensions"
    if [[ $platform == h800 && -n ${RANK0_EXTENSIONS_DIR:-} ]]; then
        export TORCH_EXTENSIONS_DIR=$RANK0_EXTENSIONS_DIR
    fi
    export LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
    {
        printf '%q ' "${command[@]}"; echo
        echo "MEGATRON_LM_DIR=$MEGATRON_LM_DIR"
        echo "NVTE_EXT_MARGIN_SM=${NVTE_EXT_MARGIN_SM:-unset} NVTE_FWD_LAYERNORM_SM_MARGIN=$margin NVTE_BWD_LAYERNORM_SM_MARGIN=$margin NVTE_NORM_FWD_USE_CUDNN=0"
        echo "FSDP3_PERSISTENT_NCCL_LIB=$FSDP3_PERSISTENT_NCCL_LIB rs_pause_position=$rs_pause_position"
        echo "$persistent_launch_info"
        echo "NCCL_CE_MC_SELF_IMPORT=$NCCL_CE_MC_SELF_IMPORT NCCL_ENQUEUE_REARCH_ENABLE=$NCCL_ENQUEUE_REARCH_ENABLE"
        git -C "$root" rev-parse HEAD
        git -C "$MEGATRON_LM_DIR" rev-parse HEAD
        echo "$RANK0_NCCL_SHA256  $FSDP3_PERSISTENT_NCCL_LIB"
        sha256sum "$dir"/*.py "$dir"/*.sh "$dir/../benchmark_sync.sh" "$metrics" \
            "$dir/../02-comm-influence-on-kernels"/{ce_graph.py,ce_ready.cc,ce_trace.py} \
            "$root/examples/gb200/hbm-conflict/ce_multicast.py" \
            "$fsdp"/{multimem.py,sm_placeholder.py,sm_placeholder.cu} "$common"/{launch_barrier,run_timestamp_and_logs}.sh
        if (( NODE_RANK == 0 )); then "$nsys" --version; fi
    } > "$out/command.txt"
    ids=$(uv run --no-sync python -c '
import sys, torch
ids = [str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(torch.cuda.device_count())]
if len(set(ids)) != int(sys.argv[1]):
    raise RuntimeError("CUDA visibility mismatch")
sys.stdout.write(",".join("GPU-" + uid for uid in ids))
' "$per_node")
    if [[ $platform == h800 ]]; then
        [[ $(nvidia-smi -i "$rank0_device" --query-gpu=uuid --format=csv,noheader) == "${ids%%,*}" ]] ||
            fail "Nsight metrics device $rank0_device does not match CUDA rank 0"
    else
        stage=clock-lock
        nvidia-smi -i "$ids" --lock-gpu-clocks=1800,1800
    fi
    locked=true
    wait_for_launch
    stdbuf -oL nvidia-smi -i "$ids" --format=csv,nounits -lms 100 \
        --query-gpu=timestamp,uuid,clocks.current.sm,clocks.current.memory,power.draw > "$out/clocks.csv" &
    monitor=$!
    stage=benchmark
    "${command[@]}"
    kill -0 "$monitor" || fail "Clock monitor failed"
    release_clocks
    locked=false
    if (( NODE_RANK == 0 )); then
        if ! $sync_only; then
            stage=ce-self-import
            grep -hE 'CE multicast rank 0 self-imported (FABRIC|POSIX_FD) handle' "$out"/nccl-*.log ||
                fail "Missing rank 0 multicast self-import evidence"
        fi
        stage=nsys-report
        [[ -s $report.nsys-rep && -s $out/run.json ]] || fail "Missing Nsys report or run.json"
        echo "Captured $report.nsys-rep and $out/run.json for local analysis"
    fi
}

# Keep the cleanup trap inside the pipeline and wait for the log writer.
(launch; exit) 2>&1 | tee "$log_file"
