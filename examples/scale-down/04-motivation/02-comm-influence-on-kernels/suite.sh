#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
comm=real
fake_rank=all
platform=gb200
experiment=02-comm-influence-on-kernels
groups=2 report_only=true
if [[ $1 == --fake-comm ]]; then
    comm=fake
    experiment=05-fake-comm-influence-on-kernels
    groups=5 report_only=false
    shift
    if [[ ${1:-} == h800 ]]; then platform=h800; shift; fi
fi
variant=$1
shift
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../../../.." && pwd)
common="$root/scripts/scale-down/common"
fail() { echo "$*" >&2; exit 2; }

check_mcore() {
    local base=$1 file symbol
    local src="$base/megatron/core/distributed/fsdp/src/megatron_fsdp"
    for file in "$src"/{sm_placeholder.py,sm_placeholder.cu,multimem.py} "$base/megatron/core/full_cuda_graph.py"; do
        [[ -r $file ]] || { echo "Skipping MCore candidate: missing or unreadable $file" >&2; return 1; }
    done
    for symbol in SMPlaceholder MultimemGraphBatch ncclMultimemPlanRecordFirst bind_multimem_plan active_plan_storage; do
        case $symbol in
            SMPlaceholder) file="$src/sm_placeholder.py" ;;
            active_plan_storage) file="$base/megatron/core/full_cuda_graph.py" ;;
            *) file="$src/multimem.py" ;;
        esac
        grep -q "$symbol" "$file" || { echo "Skipping MCore candidate: missing $symbol in $file" >&2; return 1; }
    done
}

resolve_mcore() {
    local candidate
    local -a candidates=("$root/../megatron-lm" "$root/3rdparty/Megatron-LM" "$root/../Megatron-LM-Scale-Down")
    # Never silently replace an explicit deployment override with a different checkout.
    if [[ -n ${MEGATRON_LM_DIR:-} ]]; then candidates=("$MEGATRON_LM_DIR"); fi
    for candidate in "${candidates[@]}"; do
        if check_mcore "$candidate"; then
            MEGATRON_LM_DIR=$(cd "$candidate" && pwd -P)
            export MEGATRON_LM_DIR
            echo "MEGATRON_LM_DIR=$MEGATRON_LM_DIR"
            return
        fi
    done
    fail "Set MEGATRON_LM_DIR to a compatible core_v0.19.0_scale_down checkout (e.g. b5c7b6db8)"
}

source "$dir/../benchmark_sync.sh"

gpu= nodes=${NNODES:-1} pause= ag= rs= dry=false scope=node0 rs_position_set=false
model_name=GB200 sm_count=152 clock_policy="1800 MHz"
if [[ $platform == h800 ]]; then
    model_name=H800 sm_count=132 clock_policy="monitor clocks only"
    gpu=8 report_only=true
    export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID
    case $variant in
        gemm_with_margin|gemm_more_wave_with_margin|rmsnorm|rmsnorm_hidden) ;;
        *) fail "H800 requires one of the four margin-1 workloads" ;;
    esac
fi
cta=1 ag_cta= rs_cta= ce= stock_sync=
ce_default=0,16MiB,4MiB,1MiB,256KiB,64KiB
size=8192 kernels=10 warmup=2 freq=100000
results=${RESULTS_ROOT:-"$root/results/scale-down/04-motivation/$experiment"}
while (( $# )); do
    case $1 in
        --help|-h)
            echo "$model_name $variant --gpu N [--nnode N] [--pause 0,1024,... | --ag-pause LIST --rs-pause LIST]"
            if [[ $platform == h800 ]]; then
                echo "  H800 single node, 4 or 8 GPUs (default 8), margin 1. Capture only, analyse locally."
            fi
            echo "  [--cta N] [--ag-cta N] [--rs-cta N]    N=1|2|4|6|8, default 1 per direction"
            echo "  [--size-mib 8192] [--groups $groups] [--kernels 10] [--warmup 2] [--metric 100000]"
            echo "  [--nsys node0|all] [--report-only] [--results-root DIR] [--dry-run]"
            if [[ $comm == fake ]]; then
                echo "  [--fake-rank all|N]  Fake AG/RS on all ranks (default) or global rank N. Other ranks use real AG/RS."
                echo "  All ranks use the same pause. RS pauses after XOR on fake ranks and after STG on real ranks."
                echo "  NCCL_MULTIMEM_SPECIALIZE=1 (default) uses BF16 Plans. Set 0 for generic Plans."
            else
                echo "  Save .nsys-rep with GPU metrics. No automatic SQLite export or CSV analysis."
                echo "  [--stock-nccl]  Stock NCCL 2.32.3 STMC AG and LDMC RS, pause 0, no CE. Override NCCL_STOCK_LIB."
                echo "  [--stock-sync fork-join|launch-event]  Stock only. Default fork-join waits only at group end."
                echo "  [--rs-pause-position after-stg|before-stg]  default after-stg (V5), before-stg uses V4"
                echo "  [--ce-granularity $ce_default]  per-rank bytes, KiB, MiB or GiB. 0 = whole shard"
                echo "  Direct V4 CE multicast with rank 0 self-import. Pause options only affect SM sweeps."
            fi
            exit ;;
        --dry-run) dry=true; shift; continue ;;
        --stock-nccl)
            [[ $comm != fake ]] || fail "--stock-nccl is only available in experiment 02"
            comm=stock; shift; continue ;;
        --report-only|--nsys-report-only) report_only=true; shift; continue ;;
    esac
    [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpu=$2 ;;
        --stock-sync) stock_sync=$2 ;;
        --fake-rank)
            [[ $comm == fake ]] || fail "--fake-rank is only available in the 05 fake communication suite"
            fake_rank=$2 ;;
        --nnode|--nnodes) nodes=$2 ;;
        --cta|--ctas) cta=$2 ;;
        --ag-cta|--ag-ctas) ag_cta=$2 ;;
        --rs-cta|--rs-ctas) rs_cta=$2 ;;
        --pause) pause=$2 ;;
        --ag-pause) ag=$2 ;;
        --rs-pause) rs=$2 ;;
        --rs-pause-position) rs_pause_position=$2; rs_position_set=true ;;
        --ce-granularity|--ce-ag-granularity) ce=$2 ;;
        --size-mib) size=$2 ;;
        --groups) groups=$2 ;;
        --kernels) kernels=$2 ;;
        --warmup) warmup=$2 ;;
        --metric) freq=$2 ;;
        --nsys) scope=$2 ;;
        --results-root) results=$2 ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done
if [[ $comm == stock ]]; then
    stock_sync=${stock_sync:-fork-join}
    [[ $stock_sync == fork-join || $stock_sync == launch-event ]] || fail "Expected --stock-sync fork-join|launch-event"
elif [[ -n $stock_sync ]]; then
    fail "--stock-sync requires --stock-nccl"
fi
base_dir="$results/$platform/comm_influence_on_$variant"
if [[ $platform == h800 && ( $nodes != 1 || ! $gpu =~ ^(4|8)$ ) ]]; then
    fail "H800 requires 4 or 8 GPUs on a single node"
fi
if [[ $comm == fake ]]; then
    [[ -z $ce ]] || fail "CE granularity is not applicable to fake AG/RS"
    ce_default=
    export NCCL_MULTIMEM_FAKE_COMM=1 NCCL_MULTIMEM_FAKE_RANK=-1
    export NCCL_MULTIMEM_SPECIALIZE=${NCCL_MULTIMEM_SPECIALIZE:-1}
    [[ $NCCL_MULTIMEM_SPECIALIZE =~ ^[01]$ ]] || fail "Expected NCCL_MULTIMEM_SPECIALIZE=0 or 1"
else
    unset NCCL_MULTIMEM_FAKE_COMM NCCL_MULTIMEM_FAKE_RANK
    if [[ $comm == stock ]]; then
        [[ -z $ce ]] || fail "--stock-nccl does not support CE granularity"
        if $rs_position_set; then fail "--stock-nccl does not support --rs-pause-position"; fi
        ce_default=
        rs_pause_position=none
    fi
fi

launch() {
    stage=arguments locked=false
    if ! $dry; then
        trap finish_launch EXIT
        echo "Startup log: $log_file"
        echo "variant=$variant gpu=$gpu nodes=$nodes node_rank=$rank_hint"
    fi
    # Starting ranges based on 03-motivation, plus a 4-GPU exploratory sweep.
    case $gpu in
        4)  ag_default=0,512,1024,2048,4096; rs_default=0,256,512,1024,2048 ;;
        8)  ag_default=0,512,1024,1536,3072; rs_default=0,1024,2048,2560,3072 ;;
        16) ag_default=0,2048,2560,3072,3584; rs_default=0,1280,1536,3072,4096,5120 ;;
        32)
            ag_default=0,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,7680
            rs_default=0,256,512,768,1024,1280,1536,1792,2048,3072,3584,4096,4608
            ;;
        64) ag_default=0,4096,6144,8192,10240,12288,13312; rs_default=0,6144,7168,7680,8192,8704 ;;
        *) fail "Expected --gpu 4|8|16|32|64 (total GPUs in one NVLS domain)" ;;
    esac
    if [[ $fake_rank != all ]]; then
        [[ $fake_rank =~ ^(0|[1-9][0-9]?)$ ]] && (( fake_rank < gpu )) ||
            fail "Expected --fake-rank all or a global rank in [0, $((gpu - 1))]"
        export NCCL_MULTIMEM_FAKE_RANK=$fake_rank
    fi
    [[ $nodes =~ ^[1-9][0-9]?$ ]] && (( gpu % nodes == 0 )) || fail "--nnode must divide --gpu"
    per_node=$((gpu / nodes))
    ag_cta=${ag_cta:-$cta}
    rs_cta=${rs_cta:-$cta}
    for width in "$cta" "$ag_cta" "$rs_cta"; do
        [[ $width =~ ^(1|2|4|6|8)$ ]] || fail "Expected 1, 2, 4, 6 or 8 CTAs, got $width"
    done
    # AG and RS are separate sweeps. Keep one RMSNorm launch geometry across all cases.
    margin=$((ag_cta > rs_cta ? ag_cta : rs_cta))
    if [[ $comm == stock ]]; then
        ag_default=0 rs_default=0
        # Stock LSA clamps per-call widths to ceil(32 / ranks) on GB200.
        # Only the process-wide NCCL_SYM_CTAS override can exceed that cap.
        if (( ag_cta != rs_cta && margin > (32 + gpu - 1) / gpu )); then
            fail "Stock NCCL at DP$gpu requires equal CTA counts above $(((32 + gpu - 1) / gpu)). Use --cta N"
        fi
    fi
    if [[ $platform == h800 ]]; then
        # Preserve the original short sweep, including the existing DP4 AG 4096 point.
        margin=1
        if [[ $gpu == 8 ]]; then ag_default+=,4096; fi
        ag_default+=,8192,16384
        rs_default+=,4096,8192,16384
    fi
    cta_tag="ag${ag_cta}-rs${rs_cta}"
    [[ $scope == node0 || $scope == all ]] || fail "Expected --nsys node0|all"
    for val in "$groups" "$kernels" "$size" "$warmup" "$freq"; do
        [[ $val =~ ^[1-9][0-9]{0,8}$ ]] || fail "Expected a positive integer, got $val"
    done
    (( size < 65536 )) || fail "Multimem requires --size-mib < 65536"
    # Normalize before torchrun so dry-run and the rank manifests describe the same sweep.
    local shard=$((size * 1048576 / gpu)) part number unit scale bytes ce_bytes= ce_labels=
    local -a parts
    [[ $ce != *, ]] || fail "Invalid CE granularity list"
    IFS=, read -ra parts <<< "${ce:-$ce_default}"
    for part in ${parts[@]+"${parts[@]}"}; do
        [[ $part =~ ^(0|[1-9][0-9]{0,10})(KiB|MiB|GiB)?$ ]] || fail "Invalid CE granularity '$part'"
        number=${BASH_REMATCH[1]}
        unit=${BASH_REMATCH[2]:-}
        case $unit in
            KiB) scale=1024 ;;
            MiB) scale=1048576 ;;
            GiB) scale=1073741824 ;;
            '') scale=1 ;;
        esac
        if [[ -z $ce ]] && (( number * scale >= shard )); then continue; fi
        (( number <= shard / scale )) || fail "CE granularity $part exceeds the $shard byte local shard"
        bytes=$((number * scale))
        [[ ,$ce_bytes, != *",$bytes,"* ]] || fail "Duplicate CE granularity $part"
        ce_bytes+=${ce_bytes:+,}$bytes
        ce_labels+=${ce_labels:+,}$part
    done
    (( freq >= 10000 && freq <= 200000 )) || fail "Expected --metric 10000..200000 Hz"
    [[ -z $pause || -z $ag$rs ]] || fail "Choose --pause or per-direction lists"
    ag=${pause:-${ag:-$ag_default}}
    rs=${pause:-${rs:-$rs_default}}
    if [[ $comm == stock && ( $ag != 0 || $rs != 0 ) ]]; then fail "--stock-nccl only supports pause 0"; fi
    for values in "$ag" "$rs"; do
        [[ $values =~ ^(0|[1-9][0-9]{0,9})(,(0|[1-9][0-9]{0,9}))*$ ]] || fail "Invalid pause list"
        IFS=, read -ra cycles <<< "$values"
        seen=,
        for value in "${cycles[@]}"; do
            (( value <= 4294967295 )) && [[ $seen != *",$value,"* ]] || fail "Invalid or duplicate pause $value"
            seen+="$value,"
        done
    done
    unset NVTE_EXT_MARGIN_SM NCCL_ALGO NCCL_PROTO NCCL_CTA_POLICY
    unset NCCL_SYM_CTAS NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES
    export NVTE_FWD_LAYERNORM_SM_MARGIN=$margin NVTE_BWD_LAYERNORM_SM_MARGIN=$margin NVTE_NORM_FWD_USE_CUDNN=0
    case $variant in
        gemm|gemm_more_wave|rmsnorm|rmsnorm_hidden) ;;
        gemm_with_margin)
            [[ $platform == h800 ]] || fail "gemm_with_margin is H800 only"
            export NVTE_EXT_MARGIN_SM=1 ;;
        gemm_more_wave_with_margin) export NVTE_EXT_MARGIN_SM=1 ;;
        *) fail "Unknown variant $variant" ;;
    esac
    export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_CUMEM_ENABLE=1
    export NCCL_SYM_CE_THRESHOLD=9223372036854775807 CUDA_DEVICE_MAX_CONNECTIONS=32
    export NCCL_ENQUEUE_REARCH_ENABLE=0
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT
    if [[ $comm == stock ]]; then
        # Use strict per-call algSelection without forcing the barrier AllReduce.
        unset NCCL_SYM_KERNEL NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_CGA_CLUSTER_SIZE NCCL_CE_MC_SELF_IMPORT
        unset FSDP3_PERSISTENT_NCCL_LIB
        if (( ag_cta == rs_cta )); then export NCCL_SYM_CTAS=$ag_cta; fi
        export NCCL_LAUNCH_ORDER_IMPLICIT=0 NCCL_DEBUG_SUBSYS=INIT,TUNING
    else
        export NCCL_SYM_KERNEL='AllGather:AllGather_STMC;ReduceScatter:ReduceScatter_LDMC'
        # V4 requests ZERO per call, bypassing the automatic threshold. Keep the Plan controls on SMs.
        export NCCL_CE_MC_SELF_IMPORT=1
        if [[ $platform == h800 ]]; then export NCCL_CE_MC_SELF_IMPORT=-1; fi
    fi
    unset NCCL_DEBUG_FILE
    export NNODES=$nodes MASTER_PORT=${MASTER_PORT:-29501}
    stage=node-config
    if (( nodes > 1 )); then
        export NODE_RANK=${NODE_RANK:-${RANK:-}} MASTER_ADDR=${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}
        [[ $NODE_RANK =~ ^(0|[1-9][0-9]?)$ && $NODE_RANK -lt $nodes && -n $MASTER_ADDR ]] ||
            fail "Set NODE_RANK and MASTER_ADDR on each node"
    else
        export NODE_RANK=0 MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo
    fi
    if [[ $comm == stock ]]; then
        export NCCL_STOCK_LIB=${NCCL_STOCK_LIB:-"$root/nccl/nccl-2.32.3/build/lib/libnccl.so.2"}
        nccl_lib=$NCCL_STOCK_LIB
        comm_version=stock-2.32.3
        echo "NCCL=$comm_version lib=$nccl_lib NCCL_SYM_CTAS=${NCCL_SYM_CTAS:-per-call}"
    else
        resolve_benchmark_nccl "$comm" "$platform"
        nccl_lib=$FSDP3_PERSISTENT_NCCL_LIB
        comm_version=$persistent_version
    fi
    nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
    if [[ -z ${NSYS_BIN:-} && ! -x $nsys ]]; then nsys=nsys; fi
    metrics="$root/examples/gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config"
    if [[ $platform == h800 ]]; then metrics="$dir/../04-rank0-pause-influence/h800-user-data.config"; fi
    profile=false
    if [[ $scope == all || $NODE_RANK == 0 ]]; then profile=true; fi
    echo "$model_name $variant DP=$gpu nodes=$nodes GPU/node=$per_node $clock_policy CUDA Graph AG CTA=$ag_cta RS CTA=$rs_cta"
    echo "GEMM margin=${NVTE_EXT_MARGIN_SM:-unset} RMSNorm margin=$margin groups=$groups kernels=$kernels full=$size MiB"
    echo "Serial compute: $((kernels - 1)) external event boundaries per graph"
    case $variant in
        gemm_with_margin) echo "FC2 dX 4096x17408x5120, target=$((sm_count - 1)) SM" ;;
        gemm_more_wave_with_margin) echo "O dX 4096x6144x5120, target=$((sm_count - 1)) SM" ;;
        rmsnorm) echo "Q RMSNorm 98304x256, target=$((sm_count - margin)) SM" ;;
        rmsnorm_hidden) echo "Hidden RMSNorm 4096x5120, target=$((sm_count - margin)) SM" ;;
    esac
    if [[ $comm == fake ]]; then
        if [[ $fake_rank == all ]]; then
            echo "solo -> placeholder -> fake AG($ag) -> fake RS($rs) [after-stg: after register XOR]"
            rs_sites="rs_pause_site=after-xor"
        else
            echo "solo -> placeholder -> AG($ag) -> RS($rs) [fake on global rank $fake_rank, real on all others]"
            rs_sites="fake_rs_pause_site=after-xor real_rs_pause_site=after-stg"
        fi
        echo "NCCL_MULTIMEM_SPECIALIZE=$NCCL_MULTIMEM_SPECIALIZE"
        comm_args=(--fake-comm --fake-rank "$fake_rank")
    elif [[ $comm == stock ]]; then
        echo "solo -> placeholder -> AllGather_STMC -> ReduceScatter_LDMC (BF16 SUM, stock_sync=$stock_sync)"
        comm_args=(--stock-nccl --stock-sync "$stock_sync")
    else
        echo "solo -> placeholder -> AG($ag) -> RS($rs) -> CE AG($ce_labels)"
        echo "CE direct multicast, 0 CTA, NCCL_CE_MC_SELF_IMPORT=1, shard=$shard B, granularity bytes=$ce_bytes"
        comm_args=(--ce-granularity-bytes "$ce_bytes")
    fi
    if ! $dry; then
        stage=mcore
        resolve_mcore
        fsdp="$MEGATRON_LM_DIR/megatron/core/distributed/fsdp/src/megatron_fsdp"
        stage=gpu-inventory
        inventory=$(bash "$common/nvidia_gpu_info.sh")
        IFS=$'\t' read -r model visible <<< "$inventory"
        [[ $model == *"$model_name"* && $visible == "$per_node" ]] || fail "Expected $per_node visible $model_name GPUs, got $inventory"
        stage=nccl
        if [[ $comm == stock ]]; then
            if [[ ! -f $nccl_lib ]] || ! LC_ALL=C grep -aqF 'NCCL version 2.32.3+cuda' "$nccl_lib" ||
                LC_ALL=C grep -aqF 'ncclMultimemPlanRecordFirst' "$nccl_lib"; then
                fail "Expected stock NCCL 2.32.3 at $nccl_lib. Check NCCL_STOCK_LIB or run bash install/install-nccl-2.32.3.sh"
            fi
        else
            check_benchmark_nccl "$platform"
        fi
        if [[ $fake_rank != all ]] && ! LC_ALL=C grep -aqF 'NCCL_MULTIMEM_FAKE_RANK' "$FSDP3_PERSISTENT_NCCL_LIB"; then
            fail "This library lacks --fake-rank support. Rebuild with install/install-nccl-2.32.3-persistent-fake-comm.sh"
        fi
        if [[ $comm == fake && ${NCCL_MULTIMEM_SPECIALIZE:-} == 1 ]]; then
            # Earlier aligned builds already contain the SPECIALIZE parameter, but no BF16 kernels.
            for role in Fake Real; do
                LC_ALL=C grep -aqF "Persistent_Multimem_Plan_${role}_BF16" "$FSDP3_PERSISTENT_NCCL_LIB" ||
                    fail "Missing $role BF16 Plan. Rebuild with install/install-nccl-2.32.3-persistent-fake-comm.sh in a fresh --dest"
            done
        fi
        if (( nodes > 1 )); then
            stage=gloo
            source "$common/gloo_socket_ifname.sh"
            resolve_gloo_socket_ifname "$nodes"
        fi
    fi
    stage=run-time-sync
    source "$common/run_timestamp_and_logs.sh"
    if ! $dry; then echo "Resolving run time for node $NODE_RANK of $nodes"; fi
    resolve_run_time "$dry" >/dev/null
    out="$base_dir/dp$gpu-$cta_tag-$RUN_TIME/node$NODE_RANK"
    report="$out/$platform-$variant-dp$gpu-$cta_tag-$rs_pause_position-node$NODE_RANK"
    if [[ $comm == stock ]]; then
        report="$out/$platform-$variant-dp$gpu-$cta_tag-$comm_version-$stock_sync-node$NODE_RANK"
    fi
    if [[ $comm == fake ]]; then report+="-v6-fake"; fi
    if [[ $fake_rank != all ]]; then report+="-rank$fake_rank"; fi
    command=()
    if $profile; then
        metric_devices=all
        [[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || metric_devices=cuda-visible
        command=("$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-event-trace=false
            --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node
            --gpu-metrics-devices="$metric_devices" --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$freq"
            --output="$report")
        if $report_only; then command+=(--export=none --stats=false); fi
    fi
    command+=(uv run --no-sync python -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$per_node"
        --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT"
        "$dir/benchmark.py" --platform "$platform" --variant "$variant" --size-mib "$size" --groups "$groups" --kernels "$kernels"
        --ag-cta "$ag_cta" --rs-cta "$rs_cta" "${comm_args[@]}"
        --warmup "$warmup" --ag-pause "$ag" --rs-pause "$rs" --rs-pause-position "$rs_pause_position"
        --metric "$freq" --out "$out")
    if $dry; then printf '%q ' "${command[@]}"; echo; exit; fi
    stage=results
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    # Both paths are on the result filesystem. tee keeps writing to the same open file.
    mv "$log_file" "$out/benchmark.log"
    log_file="$out/benchmark.log"
    rmdir "$startup_dir" || echo "Startup directory retained: $startup_dir" >&2
    echo "Results: $out"
    echo "Log: $log_file"
    prepare_launch_sync "comm=$comm_version ce=$ce_bytes fake_rank=$fake_rank stock_sync=$stock_sync"
    stage=metadata
    export PYTHONPATH="$MEGATRON_LM_DIR${PYTHONPATH:+:$PYTHONPATH}"
    if [[ $comm == stock ]]; then
        # The activated training environment may already preload a patched NCCL.
        local preload
        local -a preloads
        IFS=" :" read -ra preloads <<< "${LD_PRELOAD:-}"
        unset LD_PRELOAD
        for preload in ${preloads[@]+"${preloads[@]}"}; do
            [[ -z $preload || ${preload##*/} == libnccl.so* ]] || LD_PRELOAD+="${LD_PRELOAD:+:}$preload"
        done
    fi
    export LD_PRELOAD="$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}"
    export TORCH_EXTENSIONS_DIR="$out/extensions"
    if [[ $platform == h800 && -n ${FAKE_COMM_EXTENSIONS_DIR:-} ]]; then
        export TORCH_EXTENSIONS_DIR=$FAKE_COMM_EXTENSIONS_DIR
    fi
    export NCCL_DEBUG_FILE="$out/nccl-%h-%p.log"
    {
        printf '%q ' "${command[@]}"; echo
        if [[ $comm == stock ]]; then
            echo "NCCL_STOCK_LIB=$nccl_lib comm_variant=$comm_version stock_sync=$stock_sync"
            echo "algSelection=SYMK_STMC,SYMK_LDMC NCCL_SYM_CTAS=${NCCL_SYM_CTAS:-per-call} NCCL_LAUNCH_ORDER_IMPLICIT=0"
        else
            echo "FSDP3_PERSISTENT_NCCL_LIB=$nccl_lib"
            echo "rs_pause_position=$rs_pause_position persistent_version=$persistent_version"
        fi
        echo "$persistent_launch_info"
        if [[ $comm == fake ]]; then
            echo "NCCL_MULTIMEM_FAKE_COMM=1 $rs_sites NCCL_MULTIMEM_FAKE_RANK=$NCCL_MULTIMEM_FAKE_RANK"
        fi
        echo "NCCL_CE_MC_SELF_IMPORT=${NCCL_CE_MC_SELF_IMPORT:-unset} NCCL_ENQUEUE_REARCH_ENABLE=$NCCL_ENQUEUE_REARCH_ENABLE"
        echo "MEGATRON_LM_DIR=$MEGATRON_LM_DIR"
        echo "NVTE_EXT_MARGIN_SM=${NVTE_EXT_MARGIN_SM:-unset} NVTE_FWD_LAYERNORM_SM_MARGIN=$margin"
        echo "NVTE_BWD_LAYERNORM_SM_MARGIN=$margin NVTE_NORM_FWD_USE_CUDNN=0 clock_policy=$clock_policy"
        git -C "$root" rev-parse HEAD
        git -C "$MEGATRON_LM_DIR" rev-parse HEAD
        sha256sum "$nccl_lib" "$fsdp"/{multimem.py,sm_placeholder.py,sm_placeholder.cu} \
            "$metrics" "$dir"/*.py "$dir"/*.sh "$dir"/*.cc \
            "$dir/../benchmark_sync.sh" "$common"/{launch_barrier,run_timestamp_and_logs}.sh \
            "$root/examples/gb200/hbm-conflict"/{analyse_ce_hbm,analyse_ce_hbm_overlap,ce_multicast}.py
        if [[ $comm == fake ]]; then sha256sum "$dir/../$experiment"/{fake_comm.py,*.sh}; fi
        if $profile; then stage=nsys-version; "$nsys" --version; fi
    } > "$out/command.txt"
    # CUDA ordinals may differ from nvidia-smi indices. Lock only this allocation.
    stage=gpu-uuids
    ids=$(uv run --no-sync python -c '
import sys, torch
uuids = [str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(torch.cuda.device_count())]
if len(set(uuids)) != int(sys.argv[1]):
    raise RuntimeError("CUDA visibility does not match the launch")
sys.stdout.write(",".join("GPU-" + u for u in uuids))
' "$per_node")
    monitor=
    release_clocks() {
        if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; monitor=; fi
        if [[ $platform == gb200 ]]; then nvidia-smi -i "$ids" --reset-gpu-clocks; fi
    }
    if [[ $platform == gb200 ]]; then
        stage=clock-lock
        nvidia-smi -i "$ids" --lock-gpu-clocks=1800,1800
    fi
    locked=true
    if [[ $platform == gb200 ]]; then
        stage=clock-check
        uv run --no-sync python "$dir/gb200_clocks.py" "$ids"
    fi
    wait_for_launch
    stdbuf -oL nvidia-smi -i "$ids" --format=csv,nounits -lms 100 \
        --query-gpu=timestamp,uuid,clocks.current.sm,clocks.current.memory,power.draw >"$out/clocks.csv" &
    monitor=$!
    stage=benchmark
    "${command[@]}"
    stage=clock-monitor
    kill -0 "$monitor" || fail "GPU clock monitor failed"
    stage=clock-reset
    release_clocks
    locked=false
    if [[ $comm == real ]] && (( NODE_RANK == 0 )); then
        stage=ce-self-import
        grep -hE 'CE multicast rank 0 self-imported (FABRIC|POSIX_FD) handle' "$out"/nccl-*.log ||
            fail "Missing rank 0 multicast self-import evidence. Check persistent NCCL $persistent_version and nccl-*.log"
    fi
    if $profile; then
        stage=nsys-report
        [[ -s $report.nsys-rep ]] || fail "Missing or empty Nsys report: $report.nsys-rep"
        if $report_only; then
            if [[ $platform == h800 ]]; then
                for ((i=0; i<gpu; ++i)); do [[ -s $out/rank$i.json ]] || fail "Missing rank$i.json"; done
            fi
            echo "Captured $report.nsys-rep for local analysis"
            return
        fi
        stage=nsys-export
        "$nsys" export --type=sqlite --output="$report.sqlite" "$report.nsys-rep"
        stage=analysis
        uv run --no-sync python "$dir/analyse.py" "$report.sqlite"
    fi
}

if $dry; then
    launch
else
    # A node may fail before it can agree on a run timestamp with its peers.
    rank_hint=${NODE_RANK:-${RANK:-unknown}}
    [[ $rank_hint =~ ^[0-9]+$ ]] || rank_hint=unknown
    mkdir -p "$base_dir/startup"
    startup_dir=$(mktemp -d "$base_dir/startup/node$rank_hint-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    log_file="$startup_dir/benchmark.log"
    # A bare pipeline function can return without running its EXIT trap.
    (launch; exit) 2>&1 | tee "$log_file"
fi
