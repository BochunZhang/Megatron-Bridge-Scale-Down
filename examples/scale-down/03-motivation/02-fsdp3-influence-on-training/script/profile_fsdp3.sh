# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Publish node0 artifacts by rename. An empty report name selects train.log only.
collect_fsdp3_results() {
    local dest=$1 stage label source report target file
    local -a files
    shift
    if [[ -e $dest || -L $dest ]]; then
        echo "Refusing to overwrite $dest" >&2
        return 1
    fi
    mkdir -p "$(dirname "$dest")" || return 1
    stage=$(mktemp -d "$dest.tmp.XXXXXX") || return 1
    while (( $# )); do
        label=$1 source=$2 report=$3
        shift 3
        target="$stage/$label/${source##*/}"
        if [[ ! -s $source/train.log || ( -n $report && ! -s $source/$report.nsys-rep ) ]]; then
            echo "Missing report or training log in $source" >&2
            return 1
        fi
        mkdir -p "$target" || return 1
        files=(train.log)
        if [[ -n $report ]]; then
            files+=("$report.nsys-rep" run_info.txt command.txt launch.json config.yaml nvlink.config)
        fi
        for file in "${files[@]}"; do
            if [[ -f $source/$file ]]; then
                cp "$source/$file" "$target/" || return 1
            fi
        done
    done
    mv "$stage" "$dest" || return 1
    echo "Download: $dest"
}

# Publish complete records by rename. A hard link selects exactly one immutable
# decision, even when a peer times out just as node 0 releases the group.
fsdp3_barrier() {
    local dir=$1 rank=$2 nodes=$3 status=$4 timeout=$5 plan=$6
    local deadline=$((SECONDS + timeout)) peer record decision=ready
    local mine="$dir/node$rank"
    if (( rank == 0 )); then
        mkdir -p "${dir%/*}" || return 1
        mkdir "$dir" || { echo "Refusing to reuse $dir" >&2; return 1; }
    else
        while [[ ! -d $dir ]]; do
            if (( SECONDS >= deadline )); then
                echo "Timed out waiting for node0 to create $dir" >&2
                return 1
            fi
            sleep 1
        done
    fi
    mkdir "$mine" || { echo "Duplicate or stale node$rank in $dir" >&2; return 1; }
    printf '%s %s\n' "$status" "$plan" > "$mine/tmp" || return 1
    mv "$mine/tmp" "$mine/status" || return 1
    echo "FSDP3 sync: node$rank status=$status waiting in $dir"
    if (( rank == 0 )); then
        for ((peer=0; peer<nodes; peer++)); do
            while [[ ! -f $dir/node$peer/status ]]; do
                [[ ! -f $dir/decision ]] || break 2
                if (( SECONDS >= deadline )); then
                    decision="timeout waiting for node$peer"
                    break 2
                fi
                sleep 1
            done
            if ! IFS= read -r record < "$dir/node$peer/status" || [[ $record != "0 $plan" ]]; then
                echo "FSDP3 node$peer reported ${record:-unknown}, expected 0 $plan" >&2
                decision="failure or schedule mismatch on node$peer"
            fi
        done
    else
        while [[ ! -f $dir/decision ]] && (( SECONDS < deadline )); do
            sleep 1
        done
        decision="node$rank timed out waiting for node0"
    fi
    if [[ ! -f $dir/decision ]]; then
        printf '%s\n' "$decision" > "$mine/vote" || return 1
        ln "$mine/vote" "$dir/decision" 2>/dev/null || [[ -f $dir/decision ]] || {
            echo "Cannot publish decision in $dir; check shared filesystem hard links" >&2
            return 1
        }
    fi
    IFS= read -r decision < "$dir/decision" || return 1
    if [[ $decision != ready ]]; then
        echo "FSDP3 group stopped in $dir: $decision" >&2
        return 1
    fi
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
    local legacy_output=$legacy
    if [[ $device == H20 ]]; then legacy_output=false; fi
    # Positional Slurm jobs count reports under their own fixed output root.
    if [[ $legacy_output == false || -z ${RESULTS_ROOT:-} ]]; then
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
    local out="${RESULTS_ROOT:-$root/$default_results_dir}/dp$dp-cta$ctas${sweep_suffix:-}$stamp"
    if [[ ${sweep_suffix:-} == -matched ]]; then out="${RESULTS_ROOT:-$root/$default_results_dir}/dp$dp-matched$stamp"; fi
    if [[ ${sweep_suffix:-} == -ddp ]]; then out="${RESULTS_ROOT:-$root/$default_results_dir}/dp$dp-ddp$stamp"; fi
    local compact="$out-simplify" logs="$out-log"
    if [[ -n ${qwen_result_path:-} ]]; then
        local parent="${out%/*}/$qwen_result_path" run="${out##*/}"
        out="$parent/$run"
        compact="${parent}_simplify/$run"
        logs="${parent}_log/$run"
    fi
    local scope=${nsys_scope:-node0} capture_nodes=1
    if [[ $scope == all ]]; then
        capture_nodes=$nodes
        set -- --nsys all "$@"
    fi
    local cuda_graph=on
    local sync="" timeout=${FSDP3_SYNC_TIMEOUT_SECONDS:-1800} status index=0 plan
    if (( nodes > 1 )) && [[ $dry == false ]]; then
        [[ $timeout =~ ^[1-9][0-9]*$ ]] || { echo "Invalid FSDP3_SYNC_TIMEOUT_SECONDS" >&2; return 2; }
        plan="$nodes $device $scope $cuda_graph $launch_comm_first $strong_sync ${schedule[*]}"
        sync="$out/.sync"
    fi
    local -a artifacts=()
    unset NCCL_SYM_KERNEL NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS
    if [[ ${sweep_suffix:-} == -ddp ]]; then
        unset NCCL_SYM_CTAS NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES
    else
        export NCCL_SYM_CTAS=$ctas
    fi
    export NCCL_COMM_SPLIT_SHARE_RESOURCES=0
    unset NCCL_ALGO NCCL_PROTO
    local -a flags
    local margin
    local -a command
    local result report label level
    echo "Results: $out (node $rank of $nodes, $per_node GPUs per node, ${#schedule[@]} cases)"
    for pair in "${schedule[@]}"; do
        if declare -F configure_qwen_case >/dev/null; then
            configure_qwen_case "$pair"
        elif [[ $pair == ddp ]]; then
            label=ddp
            report="qwen35-27b-8L-full-bf16-ddp-$device-gpu$dp-seq4096-mbs1-gbs$((4 * dp))-node$rank$stamp"
            flags=(--fsdp ddp --ddp-sync-grad)
        else
            case $pair in
                no-overlap) mode=00-no-overlap; pair=0:0 ;;
                serial) mode=01-serial; pair=0:0 ;;
                serial:*) mode=04-serial-ag-rs-pause; pair=${pair#serial:} ;;
                0:0) mode=02-overlap ;;
                0:*) mode=06-overlap-rs-pause ;;
                *:0) mode=03-overlap-ag-pause ;;
                *) mode=05-overlap-ag-rs-pause ;;
            esac
            cycles=${pair%:*}
            rs=${pair#*:}
            flags=(--fsdp 3 --grad-comm-dtype bf16 --symmetric --multimem --persistent --fsdp3-rs-pause-cycles "$rs")
            flags+=(--fsdp3-ag-pause-cycles "$cycles")
            if [[ $strong_sync == true ]]; then flags+=(--fsdp3-strong-sync); fi
            unset NVTE_FWD_LAYERNORM_SM_MARGIN
            if [[ $mode == 00-no-overlap ]]; then
                flags+=(--override ddp.fsdp3_no_overlap=true)
                unset NVTE_BWD_LAYERNORM_SM_MARGIN
            else
                if [[ $launch_comm_first == true ]]; then flags+=(--launch-comm-first); fi
                # Serial AG/RS reuse the same CTAs. Concurrent AG/RS need both sets.
                margin=$ctas
                if [[ $mode == *overlap* ]]; then
                    flags+=(--fsdp3-ag-rs-overlap)
                    margin=$((2 * ctas))
                fi
                export NVTE_BWD_LAYERNORM_SM_MARGIN=$margin
            fi
            label="$mode-ag${cycles}-rs${rs}"
            report="qwen35-27b-8L-full-bf16-fsdp3-persistent-$device-gpu$dp-cta$ctas${sweep_suffix:-}-$label-seq4096-mbs1-gbs$((4 * dp))-node$rank$stamp"
            # Existing Slurm consumers glob the original serial directory.
            if [[ $legacy_output == true && $mode == 01-serial ]]; then label=serial; fi
            echo "DP=$dp CTA=$ctas mode=$mode AG_pause=$cycles RS_pause=$rs"
        fi
        command=(bash "$baseline/run_pretrain_fsdp3.sh" "${flags[@]}" --cuda-graph "$cuda_graph" --nvlink-only --no-postprocess \
            --tp 1 --cp 1 --ep 1 --gpu "$dp" --nproc-per-node "$per_node" --nnodes "$nodes" --node-rank "$rank" \
            --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' \
            --override ddp.gradient_reduce_div_fusion=false --override dataset.create_attention_mask=false \
            --keep-gpu-clocks --profile nsys --train-iters 10 --profile-start 7 --profile-end 8 \
            --nsys-name "$report" --results-root "$out/$label" --stable-result-dir "$@")
        status=0
        result=$("${command[@]}" --print-result-dir) || status=$?
        if [[ -n $sync ]]; then
            # Node 0 has returned from the timestamp TCPStore before it can
            # release the first launch. Also gate each case on local setup.
            index=$((index + 1))
            fsdp3_barrier "$sync/$index-before" "$rank" "$nodes" "$status" "$timeout" "$plan" || return 1
        elif (( status != 0 )); then
            return 2
        fi
        echo "Training log: $result/train.log"
        if (( rank < capture_nodes )); then echo "Nsys: $result/$report.nsys-rep"; fi
        "${command[@]}" || status=$?
        # Keep a failed training's log too, even if the group stops at the barrier.
        if [[ ${publish_each_case:-false} == true && $rank == 0 && $dry == false ]]; then
            if [[ -s $result/train.log ]]; then
                collect_fsdp3_results "$logs/$label" . "$result" "" || failed=1
            fi
        fi
        if [[ -n $sync ]]; then
            fsdp3_barrier "$sync/$index-after" "$rank" "$nodes" "$status" "$timeout" "$label" || return 1
        fi
        if (( status == 0 )); then
            if [[ ${publish_each_case:-false} == true && $rank == 0 ]]; then
                if [[ $dry == true ]]; then
                    echo "Planned download: $logs/$label"
                    echo "Planned download: $compact/$label"
                else
                    collect_fsdp3_results "$compact/$label" . "$result" "$report" || failed=1
                fi
            elif (( rank == 0 )); then
                artifacts+=("$label" "$result" "$report")
            fi
        else
            failed=1
        fi
        if [[ ${sweep_suffix:-} == -matched && $failed == 1 ]]; then return 1; fi
    done
    if [[ ${publish_each_case:-false} != true && $rank == 0 && $legacy_output == false && $failed == 0 ]]; then
        if [[ $dry == true ]]; then
            echo "Planned download: $compact"
        else
            collect_fsdp3_results "$compact" "${artifacts[@]}" || return 1
        fi
    fi
    return "$failed"
}
