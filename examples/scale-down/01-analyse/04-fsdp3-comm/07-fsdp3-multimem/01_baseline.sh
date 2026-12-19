#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../../../../.." && pwd)"
model=27b
num_experts=""
gpu_override=""
case_filter=""
persistent=false
dual=false
ce_mc=false
warp=false
extra=()
comm_tag=""
output_dir="${RESULTS_ROOT:-${repo_root}/results/01-analyse/04-fsdp3-comm}/${script_dir##*/}/01-baseline/$(date +%y%m%d-%H%M%S)"
run_options=()

usage() {
    cat <<'USAGE'
Usage: 01_baseline.sh [--model 27b|2.4t] [--num-experts N] [--gpu N]
                      [--bf16-rs-only|--fp32-rs-only|--fp8-bf16-rs-only] [--output-dir DIR] [--dry-run]
                      [--cuda-graph on|off] [--persistent] [--fsdp3-ag-rs-overlap] [--fsdp3-warp-specialization AG RS] [--nvlink-only] [--fsdp3-ag-pause-cycles N] [--fsdp3-rs-pause-cycles N] [--launch-comm-first]

                      [--fsdp3-enable-copy-engine-multimem-allgather]
                      [--fsdp3-enable-copy-engine-multimem-allgather-granularity 32MiB]
CE mode with --bf16-rs-only runs only BF16 training on Hopper.

Profiles a single-node Megatron-FSDP3 run with high-priority
multimem AllGather and ReduceScatter. The default is 27B with eight full-attention
layers. The 2.4T model uses four full-attention layers and 64 experts by default.
GB200 uses four GPUs by default and accepts --gpu. H20 and H800 use every visible GPU.
Hopper cases share attention head dimension 128 for the FP8 DPA comparison.
On Hopper, persistent RMSNorm backward margin follows the total AG/RS CTA count.
Use --bf16-rs-only or --fp32-rs-only to select the gradient communication precision.
Use --fp8-bf16-rs-only for FP8 Linear and FP8 DPA with BF16 gradient reduce-scatter on Hopper.
USAGE
}

die() { printf '%s\n' "$*" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --model|--num-experts|--gpu|--output-dir)
            [[ -n "${2:-}" && "$2" != -* ]] || die "$1 requires a value"
            case "$1" in
                --model) model="$2";;
                --num-experts) num_experts="$2";;
                --gpu) gpu_override="$2";;
                --output-dir) output_dir="$2";;
            esac
            shift 2
            ;;
        --bf16-rs-only|--fp32-rs-only|--fp8-bf16-rs-only)
            [[ -z "${case_filter}" || "${case_filter}" == "$1" ]] ||
                die "${case_filter} and $1 are mutually exclusive"
            case_filter="$1"
            shift
            ;;
        --fsdp3-enable-copy-engine-multimem-allgather)
            persistent=true; ce_mc=true; extra+=("$1"); shift;;
        --fsdp3-enable-copy-engine-multimem-allgather-granularity)
            [[ $# -ge 2 ]] || die "Expected a copy size, e.g. 32MiB"
            extra+=("$1" "$2"); shift 2;;
        --fsdp3-warp-specialization)
            (( $# >= 3 )) || { echo "Missing AG and RS warp counts" >&2; exit 2; }
            persistent=true; dual=true; warp=true; extra+=("$1" "$2" "$3"); shift 3;;
        --fsdp3-ag-rs-overlap) persistent=true; dual=true; extra+=("$1"); shift;;
        --nvlink-only) extra+=("$1"); shift;;
        --fsdp3-ag-pause-cycles|--fsdp3-rs-pause-cycles)
            [[ $# -ge 2 ]] || { echo "$1 requires a cycle count" >&2; exit 2; }
            persistent=true; extra+=("$1" "$2"); shift 2;;
        --fsdp3-enable-qos-tensor-parallel-awareness)
            die "TP QoS needs 02_tp_with_fsdp3.sh with TP2 overlap";;
        --cuda-graph)
            [[ ${2:-} == on || ${2:-} == off ]] || { echo "Expected --cuda-graph on|off" >&2; exit 2; }
            extra+=("$1" "$2"); shift 2;;
        --persistent) persistent=true; shift;;
        --launch-comm-first|--fsdp3-launch-comm-first)
            run_options+=(--launch-comm-first); comm_tag="-comm-first"; shift;;
        --dry-run) run_options+=(--dry-run); shift;;
        -h|--help) usage; exit 0;;
        *) die "Unknown option: $1";;
    esac
done

case "${model}" in
    27b)
        [[ -z "${num_experts}" ]] || die "--num-experts requires --model 2.4t"
        model_args=(--num-layers 8)
        ;;
    2.4t)
        num_experts="${num_experts:-64}"
        [[ "${num_experts}" =~ ^[1-9][0-9]*$ ]] || die "--num-experts must be a positive integer"
        model_args=(--num-layers 4 --num-experts "${num_experts}" --dispatcher alltoall)
        ;;
    *) die "--model must be 27b or 2.4t";;
esac

inventory=$(bash "${repo_root}/scripts/scale-down/common/nvidia_gpu_info.sh")
IFS=$'\t' read -r gpu_model visible_gpus <<< "${inventory}"
hardware_args=()
head_dim_tag=""
hopper=false
case " ${gpu_model} " in
    *" GB200 "*) gpus="${gpu_override:-4}";;
    *" H20 "*|*" H800 "*)
        [[ -z "${gpu_override}" ]] || die "Hopper uses all visible GPUs. Select them with CUDA_VISIBLE_DEVICES."
        gpus="${visible_gpus}"
        hopper=true
        # Leave room for the AG/RS CTAs while RMSNorm backward is running.
        case "${gpus}" in
            4) export NVTE_BWD_LAYERNORM_SM_MARGIN=4;;
            8) export NVTE_BWD_LAYERNORM_SM_MARGIN=2;;
        esac
        # Keep the attention projections identical across the Hopper precision cases.
        hardware_args=(--override model.kv_channels=128)
        head_dim_tag="-head_dim_128"
        ;;
    *) die "Unsupported GPU model for this baseline: ${gpu_model}";;
esac
[[ "${gpus}" =~ ^[1-9][0-9]?$ ]] || die "--gpu must be a positive GPU count"
(( gpus >= 3 && gpus <= visible_gpus )) ||
    die "Multimem requires at least three GPUs. Requested ${gpus}, visible ${visible_gpus}."
[[ "${case_filter}" != --fp8-bf16-rs-only || "${hopper}" == true ]] ||
    die "--fp8-bf16-rs-only requires Hopper"
printf 'FSDP3 multimem on %s, DP=%s, results=%s\n' "${gpu_model}" "${gpus}" "${output_dir}" >&2

# This is a single-node torchrun job, so Gloo can use loopback on any host.
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
if [[ "$persistent" == true ]]; then
    run_options+=(--persistent)
    comm_tag="-persistent${comm_tag}"
else
    run_options+=(--override ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true)
fi
if [[ "$persistent" == true && "$hopper" == true ]]; then
    source "$script_dir/persistent_margin.sh"
    # Warp groups share physical CTAs, so reserve the grid only once.
    separate_ctas=$dual
    if [[ "$warp" == true ]]; then separate_ctas=false; fi
    set_hopper_persistent_margin "$gpus" "$separate_ctas"
fi
common=(
    ${extra[@]+"${extra[@]}"}
    --model "${model}" "${model_args[@]}" --full --seq 4096
    --fsdp 3 --tp 1 --cp 1 --ep 1 --gpu "${gpus}" --nproc-per-node "${gpus}" --nnodes 1 --node-rank 0
    --mbs 1 --gbs "$((${CE_PROFILE_MICROBATCHES:-4} * gpus))" --keep-gpu-clocks
    --symmetric --multimem --override 'dist.high_priority_stream_groups=[dp_cp,ep_dp]'
    # Dense LDMC uses AVG directly. Do not request a separate PREMUL_SUM op.
    --override ddp.gradient_reduce_div_fusion=false
    --override dataset.create_attention_mask=false
    --profile nsys --train-iters 10 --profile-start 7 --profile-end 8 --nsys-report-only
    --results-root "${output_dir}" --stable-result-dir
    ${hardware_args[@]+"${hardware_args[@]}"} ${run_options[@]+"${run_options[@]}"}
)

failed=0
run_case() {
    local precision="$1" ag_dtype="$2" rs_dtype="$3"
    local name="train_${precision}-ag_${ag_dtype}-rs_${rs_dtype}${head_dim_tag}${comm_tag}"
    if [[ "$dual" == true ]]; then name="train${comm_tag}"; fi
    if ! env -u NCCL_ALGO -u NCCL_PROTO NCCL_COMM_SPLIT_SHARE_RESOURCES=0 \
        bash "${script_dir}/../run_pretrain_fsdp3.sh" "${common[@]}" \
        --precision "${precision}" --grad-comm-dtype "${rs_dtype}" --run-name "${name}"; then
        printf 'Failed baseline case %s\n' "${name}" >&2
        failed=1
    fi
}

if [[ "${case_filter}" == --fp8-bf16-rs-only ]]; then
    run_case fp8-linear-fp8-dpa fp8 bf16
    exit "${failed}"
fi
if [[ "${case_filter}" != --fp32-rs-only ]]; then
    run_case bf16 bf16 bf16
    if [[ $ce_mc == true && $case_filter == --bf16-rs-only ]]; then exit "$failed"; fi
fi
if [[ "${case_filter}" != --bf16-rs-only ]]; then
    run_case bf16 bf16 fp32
fi
if [[ "${hopper}" == true ]]; then
    if [[ "${case_filter}" != --fp32-rs-only ]]; then
        run_case fp8-linear-fp8-dpa fp8 bf16
    fi
    if [[ "${case_filter}" != --bf16-rs-only ]]; then
        run_case fp8-linear-fp8-dpa fp8 fp32
    fi
fi
exit "${failed}"
