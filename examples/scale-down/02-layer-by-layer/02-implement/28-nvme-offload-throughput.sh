#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 28-nvme-offload-throughput - benchmark \
    --full-size --layers 64 --microbatches 16 --recompute-group-size 9 --cuda-graph-level 2 --profile nsys \
    --nnodes 16 --gpu-ids 0 --nvme-dir /tmp --activation-nvme-backend native \
    --parameter-tier cpu --activation-tier nvme --optimizer-tier cpu \
    --cpu-optimizer grace_adam --overlap-cpu-optimizer \
    --override model.hf_model_id=Qwen/Qwen3.8-27B \
    --override dataset.create_attention_mask=false \
    --override layer_by_layer.activation_policy=greedy --override layer_by_layer.weight_cast=online \
    --override layer_by_layer.prefetch_nvme_groups=true --verify-weight-cast online -- "$@"
