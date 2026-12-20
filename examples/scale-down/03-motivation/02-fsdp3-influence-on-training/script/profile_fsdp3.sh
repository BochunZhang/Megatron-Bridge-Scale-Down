# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
profile_fsdp3() {
    local device=$1 dp=$2 ctas=$3 pair root inventory gpu visible mode cycles failed=0
    shift 3
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
    local nodes=${NNODES:-1} rank=0 rs=0 per_node
    [[ $nodes =~ ^[1-9][0-9]*$ && ${#nodes} -le ${#dp} ]] && (( dp % nodes == 0 )) || {
        echo "--nnode must be a positive divisor of --gpu ($dp), got $nodes" >&2
        return 2
    }
    per_node=$((dp / nodes))
    inventory=$(bash "$root/scripts/scale-down/common/nvidia_gpu_info.sh")
    IFS=$'\t' read -r gpu visible <<< "$inventory"
    if [[ $device == H20 && $gpu == *H20* && $per_node == 4 && $visible == 8 ]]; then
        # Narrow the allocation in its original order for both training and Nsys.
        local -a ids
        IFS=, read -ra ids <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
        export CUDA_VISIBLE_DEVICES="${ids[0]},${ids[1]},${ids[2]},${ids[3]}"
        inventory=$(bash "$root/scripts/scale-down/common/nvidia_gpu_info.sh")
        IFS=$'\t' read -r gpu visible <<< "$inventory"
    fi
    [[ $gpu == *"$device"* && $visible == "$per_node" ]] || {
        echo "Expected $per_node visible $device GPUs per node ($dp GPUs / $nodes nodes), found $visible $gpu" >&2
        return 2
    }
    if [[ $device == H20 ]]; then
        echo "H20: $visible GPUs per node, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
    fi
    if (( nodes > 1 )); then
        rank=${NODE_RANK:-${RANK:-}}
        [[ $rank =~ ^(0|[1-9][0-9]*)$ && $rank -lt $nodes && -n ${MASTER_ADDR:-${DLC_MASTER_ADDR:-}} ]] || {
            echo "Set NODE_RANK and MASTER_ADDR for multi-node runs" >&2; return 2
        }
        [[ ${GLOO_SOCKET_IFNAME:-} != lo ]] || { echo "Multi-node Gloo cannot use lo" >&2; return 2; }
    else
        export GLOO_SOCKET_IFNAME=lo
    fi
    local baseline="$root/examples/scale-down/01-analyse/04-fsdp3-comm"
    local dry=false arg stamp=""
    for arg in "$@"; do
        if [[ $arg == --dry-run ]]; then dry=true; fi
    done
    if [[ -z ${RESULTS_ROOT:-} ]]; then
        local NNODES=$nodes NODE_RANK=$rank MASTER_ADDR=${MASTER_ADDR:-${DLC_MASTER_ADDR:-}} MASTER_PORT=${MASTER_PORT:-29501}
        source "$root/scripts/scale-down/common/run_timestamp_and_logs.sh"
        if (( nodes > 1 )) && [[ $dry == false && -z ${RUN_TIME:-} ]]; then
            source "$root/scripts/scale-down/common/gloo_socket_ifname.sh"
            resolve_gloo_socket_ifname "$nodes" >&2
        fi
        resolve_run_time "$dry" >/dev/null
        stamp="-$RUN_TIME"
        RESULTS_ROOT="$root/$default_results_dir/$RUN_TIME"
    fi
    local out="$RESULTS_ROOT/dp$dp-cta$ctas"
    unset NCCL_SYM_KERNEL NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS
    export NCCL_SYM_CTAS=$ctas
    source "$baseline/07-fsdp3-multimem/persistent_margin.sh"
    export NCCL_COMM_SPLIT_SHARE_RESOURCES=0
    unset NCCL_ALGO NCCL_PROTO
    local -a flags
    local dual
    local -a command
    local result report label
    echo "Results: $out (node $rank of $nodes, $per_node GPUs per node, ${#schedule[@]} cases)"
    for pair in "${schedule[@]}"; do
        case $pair in
            serial) mode=01-serial; pair=0:0 ;;
            serial:*) mode=04-serial-ag-rs-pause; pair=${pair#serial:} ;;
            0:0) mode=02-overlap ;;
            0:*) mode=overlap-rs-pause ;;
            *:0) mode=03-overlap-ag-pause ;;
            *) mode=05-overlap-ag-rs-pause ;;
        esac
        cycles=${pair%:*}
        rs=${pair#*:}
        dual=false
        flags=(--persistent --cuda-graph on --nvlink-only --fsdp3-rs-pause-cycles "$rs")
        if [[ $mode == *overlap* ]]; then
            dual=true
            flags+=(--fsdp3-ag-rs-overlap)
        fi
        if [[ $device != GB200 ]]; then
            set_hopper_persistent_margin "$dp" "$dual"
        fi
        label="$mode-ag${cycles}-rs${rs}"
        report="qwen35-27b-8L-full-bf16-fsdp3-persistent-$device-gpu$dp-cta$ctas-$label-seq4096-mbs1-gbs$((4 * dp))-node$rank$stamp"
        # Existing Slurm consumers glob the original serial directory.
        if [[ $legacy == true && $mode == 01-serial ]]; then label=serial; fi
        echo "DP=$dp CTA=$ctas mode=$mode AG_pause=$cycles RS_pause=$rs"
        command=(bash "$baseline/run_pretrain_fsdp3.sh" "${flags[@]}" --fsdp3-ag-pause-cycles "$cycles" \
            --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$dp" --nproc-per-node "$per_node" --nnodes "$nodes" --node-rank "$rank" \
            --symmetric --multimem --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' \
            --override ddp.gradient_reduce_div_fusion=false --override dataset.create_attention_mask=false \
            --keep-gpu-clocks --profile nsys --train-iters 10 --profile-start 7 --profile-end 8 \
            --nsys-name "$report" --results-root "$out/$label" --stable-result-dir "$@")
        result=$("${command[@]}" --print-result-dir) || return 2
        echo "Training log: $result/train.log"
        if (( rank == 0 )); then echo "Nsys: $result/$report.nsys-rep"; fi
        "${command[@]}" || failed=1
    done
    return "$failed"
}
