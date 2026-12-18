#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../../../.." && pwd)"
precision=fp8-linear-fp8-dpa
dry_run=false
persistent=false
dual=false
warp=false
extra=()
launch_first=false
overlap_only=false
usage="Usage: ${0##*/} [--bf16] [--cuda-graph on|off] [--persistent] [--fsdp3-ag-rs-overlap] [--fsdp3-warp-specialization AG RS] [--nvlink-only] [--fsdp3-ag-pause-cycles N] [--fsdp3-rs-pause-cycles N] [--fsdp3-enable-qos-tensor-parallel-awareness] [--launch-comm-first] [--fsdp3-tp-overlap-only] [--dry-run]"
while (( $# )); do
    case "$1" in
        --bf16) precision=bf16;;
        --fsdp3-warp-specialization)
            (( $# >= 3 )) || { echo "Missing AG and RS warp counts" >&2; exit 2; }
            persistent=true; dual=true; warp=true; extra+=("$1" "$2" "$3"); shift 2;;
        --fsdp3-ag-rs-overlap) persistent=true; dual=true; extra+=("$1");;
        --nvlink-only) extra+=("$1");;
        --fsdp3-ag-pause-cycles|--fsdp3-rs-pause-cycles)
            [[ $# -ge 2 ]] || { echo "$1 requires a cycle count" >&2; exit 2; }
            persistent=true; extra+=("$1" "$2"); shift;;
        --fsdp3-enable-qos-tensor-parallel-awareness)
            persistent=true; overlap_only=true; extra+=("$1");;
        --cuda-graph)
            [[ ${2:-} == on || ${2:-} == off ]] || { echo "Expected --cuda-graph on|off" >&2; exit 2; }
            extra+=("$1" "$2"); shift;;
        --persistent) persistent=true;;
        --fsdp3-tp-overlap-only) overlap_only=true;;
        --launch-comm-first|--fsdp3-launch-comm-first) launch_first=true;;
        --dry-run) dry_run=true;;
        -h|--help) echo "$usage"; exit 0;;
        *) echo "$usage" >&2; exit 2;;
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
    --mbs 1 --gbs 16 --keep-gpu-clocks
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

if [[ "$dual" == true ]]; then
    overlap_only=true
    comm_tag="-p"
    [[ "$launch_first" == true ]] && comm_tag="-p-first"
fi
if [[ "$overlap_only" == false ]]; then
    # The distributed optimizer gathers updated DDP parameters synchronously in step().
    run_case 01-ddp-tp-overlap-optimizer-ag --fsdp ddp --tp-comm-overlap \
        --override mixed_precision.grad_reduce_in_fp32=false --override ddp.grad_reduce_in_fp32=false
fi
if [[ "$persistent" == true && ( "$gpu_model" == *H800* || "$gpu_model" == *H100* || "$gpu_model" == *H20* ) ]]; then
    source "$script_dir/persistent_margin.sh"
    # Warp groups share physical CTAs, so reserve the grid only once.
    separate_ctas=$dual
    if [[ "$warp" == true ]]; then separate_ctas=false; fi
    set_hopper_persistent_margin 4 "$separate_ctas"
fi
if [[ "$overlap_only" == false ]]; then
    run_case "02-fsdp3-tp${comm_tag}" "${fsdp[@]}" --override comm_overlap.tp_comm_overlap=false ${extra[@]+"${extra[@]}"}
fi
run_case "03-fsdp3-tp-overlap${comm_tag}" "${fsdp[@]}" --tp-comm-overlap ${extra[@]+"${extra[@]}"}
exit "${failed}"
