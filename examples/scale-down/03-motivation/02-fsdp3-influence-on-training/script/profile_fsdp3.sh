# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
profile_fsdp3() {
    local device=$1 dp=$2 ctas=$3 pause=$4 root inventory gpu visible mode cycles failed=0
    shift 4
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
    inventory=$(bash "$root/scripts/scale-down/common/nvidia_gpu_info.sh")
    IFS=$'\t' read -r gpu visible <<< "$inventory"
    [[ "$gpu" == *"$device"* && "$visible" == "$dp" ]] || { echo "Expected $dp visible $device GPUs, found $visible $gpu" >&2; return 2; }
    local baseline="$root/examples/scale-down/01-analyse/04-fsdp3-comm"
    local out="${RESULTS_ROOT:-$root/results/qwen27b/$device/$(date +%Y%m%d-%H%M%S)}/dp$dp-cta$ctas"
    unset NCCL_SYM_KERNEL NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS
    export NCCL_SYM_CTAS=$ctas
    source "$baseline/07-fsdp3-multimem/persistent_margin.sh"
    export GLOO_SOCKET_IFNAME=lo NCCL_COMM_SPLIT_SHARE_RESOURCES=0
    unset NCCL_ALGO NCCL_PROTO
    local -a flags
    local dual
    local -a modes=(serial parallel parallel-pause)
    if [[ ${FSDP3_SERIAL_ONLY:-0} == 1 ]]; then modes=(serial); fi
    for mode in "${modes[@]}"; do
        cycles=0
        dual=false
        flags=(--persistent --cuda-graph on --nvlink-only --fsdp3-rs-pause-cycles 0)
        if [[ $mode != serial ]]; then
            dual=true
            flags+=(--fsdp3-ag-rs-overlap)
        fi
        if [[ $device != GB200 ]]; then
            set_hopper_persistent_margin "$dp" "$dual"
        fi
        if [[ $mode == parallel-pause ]]; then cycles=$pause; fi
        echo "DP=$dp CTA=$ctas mode=$mode AG_pause=$cycles RS_pause=0"
        bash "$baseline/run_pretrain_fsdp3.sh" "${flags[@]}" --fsdp3-ag-pause-cycles "$cycles" \
            --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "$dp" --nproc-per-node "$dp" --nnodes 1 --node-rank 0 \
            --symmetric --multimem --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]' \
            --override ddp.gradient_reduce_div_fusion=false --override dataset.create_attention_mask=false \
            --keep-gpu-clocks --profile nsys --train-iters 10 --profile-start 7 --profile-end 8 \
            --results-root "$out/$mode" --stable-result-dir "$@" || failed=1
    done
    return "$failed"
}
