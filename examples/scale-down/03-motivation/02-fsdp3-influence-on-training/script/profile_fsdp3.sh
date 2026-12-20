# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Publish only the current run's node0 reports and small analysis inputs.
collect_fsdp3_results() {
    local dest=$1 stage label source report target file
    shift
    if [[ -e $dest || -L $dest ]]; then
        echo "Refusing to overwrite $dest" >&2
        return 1
    fi
    stage=$(mktemp -d "$dest.tmp.XXXXXX") || return 1
    while (( $# )); do
        label=$1 source=$2 report=$3
        shift 3
        target="$stage/$label/node0"
        if [[ ! -s $source/$report.nsys-rep || ! -s $source/train.log ]]; then
            echo "Missing report or training log in $source" >&2
            return 1
        fi
        mkdir -p "$target" || return 1
        for file in "$report.nsys-rep" train.log run_info.txt command.txt launch.json config.yaml nvlink-intervals.csv nvlink.config; do
            if [[ -f $source/$file ]]; then
                cp "$source/$file" "$target/" || return 1
            fi
        done
    done
    mv "$stage" "$dest" || return 1
    echo "Download: $dest"
}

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
    # Positional Slurm jobs count reports under their own fixed output root.
    if [[ $legacy == false || -z ${RESULTS_ROOT:-} ]]; then
        local NNODES=$nodes NODE_RANK=$rank MASTER_ADDR=${MASTER_ADDR:-${DLC_MASTER_ADDR:-}} MASTER_PORT=${MASTER_PORT:-29501}
        source "$root/scripts/scale-down/common/run_timestamp_and_logs.sh"
        if (( nodes > 1 )) && [[ $dry == false && -z ${RUN_TIME:-} ]]; then
            source "$root/scripts/scale-down/common/gloo_socket_ifname.sh"
            resolve_gloo_socket_ifname "$nodes" >&2
        fi
        resolve_run_time "$dry" >/dev/null
        if [[ $RUN_TIME =~ ^[0-9]{8}-[0-9]{6}$ ]]; then
            stamp="-${RUN_TIME:2}"
        elif [[ $RUN_TIME =~ ^[0-9]{6}-[0-9]{6}$ ]]; then
            stamp="-$RUN_TIME"
        else
            echo "Expected RUN_TIME in YYYYMMDD-HHMMSS or YYMMDD-HHMMSS format" >&2
            return 2
        fi
    fi
    local out="${RESULTS_ROOT:-$root/$default_results_dir}/dp$dp-cta$ctas$stamp"
    local -a artifacts=()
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
            0:*) mode=06-overlap-rs-pause ;;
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
        if "${command[@]}"; then
            artifacts+=("$label" "$result" "$report")
        else
            failed=1
        fi
    done
    if [[ $rank == 0 && $legacy == false && $failed == 0 ]]; then
        if [[ $dry == true ]]; then
            echo "Planned download: $out-simplify"
        else
            collect_fsdp3_results "$out-simplify" "${artifacts[@]}" || return 1
        fi
    fi
    return "$failed"
}
