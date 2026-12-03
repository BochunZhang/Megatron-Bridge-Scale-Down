#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case_name="$1" copy_priority_backend="$2"
shift 2

# Use the same CUDA connection settings for both copy-priority backends.
export CUDA_DEVICE_MAX_CONNECTIONS=32 CUDA_DEVICE_MAX_COPY_CONNECTIONS=32
export LAYER_BY_LAYER_NSYS_CPU_CTXSW=none

case_options=(--override layer_by_layer.activation_policy=greedy --override layer_by_layer.prefetch_nvme_groups=true)
if [[ "${case_name}" == 30-nvme-grouped-training-throughput ]]; then
    case_options=(--override layer_by_layer.grouped_training=true --gradient-checkpoint-tier cpu)
fi

exec bash "${script_dir}/implementation_common.sh" "${case_name}" - benchmark \
    --full-size --layers 64 --microbatches 16 --recompute-group-size 8 --cuda-graph-level 2 --profile nsys \
    --nnodes 16 --gpu-ids 0 --nvme-dir /tmp --activation-nvme-backend native \
    --parameter-tier cpu --activation-tier nvme --optimizer-tier cpu \
    --cpu-optimizer grace_adam --overlap-cpu-optimizer \
    --override model.hf_model_id=Qwen/Qwen3.8-27B \
    --override dataset.create_attention_mask=false \
    --override layer_by_layer.weight_cast=online \
    "${case_options[@]}" \
    --override "layer_by_layer.copy_priority_backend=${copy_priority_backend}" \
    -- "$@"
