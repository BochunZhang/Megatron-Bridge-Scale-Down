#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../../../.." && pwd)"
precision=fp8-linear-fp8-dpa
dry_run=false
persistent=false
launch_first=false
while (( $# )); do
    case "$1" in
        --bf16) precision=bf16;;
        --persistent) persistent=true;;
        --launch-comm-first|--fsdp3-launch-comm-first) launch_first=true;;
        --dry-run) dry_run=true;;
        -h|--help) printf 'Usage: %s [--bf16] [--persistent] [--launch-comm-first] [--dry-run]\n' "${0##*/}"; exit 0;;
        *) printf 'Usage: %s [--bf16] [--persistent] [--launch-comm-first] [--dry-run]\n' "${0##*/}" >&2; exit 2;;
    esac
    shift
done

inventory=$(bash "${repo_root}/scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r gpu_model visible_gpus <<< "${inventory}"
if (( visible_gpus < 8 )); then
    printf 'TP=2 × DP=4 needs 8 visible GPUs. Found %s.\n' "${visible_gpus}" >&2
    exit 2
fi
printf 'Using 8 of %s visible %s GPUs with TP=2, DP=4 and SP enabled.\n' "${visible_gpus}" "${gpu_model}" >&2

output_dir="${RESULTS_ROOT:-${repo_root}/results/01-analyse/04-fsdp3-comm}/${script_dir##*/}/02-tp-with-fsdp3/$(date +%y%m%d-%H%M%S)"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
common=(
    --model 27b --num-layers 8 --full --seq 4096 --precision "${precision}"
    --tp 2 --cp 1 --ep 1 --gpu 8 --nproc-per-node 8 --nnodes 1 --node-rank 0
    --mbs 1 --gbs 16 --cuda-graph off --keep-gpu-clocks
    --override model.kv_channels=128 --override dataset.create_attention_mask=false
    --override ddp.gradient_reduce_div_fusion=false
    --profile nsys --train-iters 10 --profile-start 7 --profile-end 8 --nsys-report-only
    --results-root "${output_dir}" --stable-result-dir
)
if [[ "${precision}" == bf16 ]]; then
    # Match the FP8 cases' cuDNN fused attention backend.
    common+=(--label-dtype-and-dp
        --override 'model.attention_backend={_target_:megatron.core.transformer.enums.AttnBackend,_args_:[2],_call_:true}')
fi
[[ "${dry_run}" == false ]] || common+=(--dry-run)
fsdp=(
    --fsdp 3 --symmetric --multimem --grad-comm-dtype bf16
    --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]'
)
comm_tag=""
if [[ "$persistent" == true ]]; then
    fsdp+=(--persistent)
    comm_tag="-persistent"
else
    fsdp+=(--override ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true)
fi
if [[ "$launch_first" == true ]]; then
    fsdp+=(--launch-comm-first)
    comm_tag+="-comm-first"
fi

failed=0
run_case() {
    local name="$1"
    shift
    if ! env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_SYM_KERNEL NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
        bash "${script_dir}/../run_pretrain_fsdp3.sh" "${common[@]}" --run-name "${name}" "$@"; then
        printf 'Failed case %s\n' "${name}" >&2
        failed=1
    fi
}

# The distributed optimizer gathers updated DDP parameters synchronously in step().
run_case 01-ddp-tp-overlap-optimizer-ag --fsdp ddp --tp-comm-overlap \
    --override mixed_precision.grad_reduce_in_fp32=false --override ddp.grad_reduce_in_fp32=false
run_case "02-fsdp3-tp${comm_tag}" "${fsdp[@]}" --override comm_overlap.tp_comm_overlap=false
run_case "03-fsdp3-tp-overlap${comm_tag}" "${fsdp[@]}" --tp-comm-overlap
exit "${failed}"
