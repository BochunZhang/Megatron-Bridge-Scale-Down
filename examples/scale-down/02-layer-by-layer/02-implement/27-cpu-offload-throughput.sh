#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 27-cpu-offload-throughput - benchmark \
    --full-size --layers 8 --microbatches 16 --cuda-graph-level 2 --profile none \
    --gpu-ids 0,1,2,3 \
    --parameter-tier cpu --activation-tier cpu --optimizer-tier cpu \
    --cpu-optimizer grace_adam --overlap-cpu-optimizer \
    --override model.hf_model_id=Qwen/Qwen3.8-27B \
    --override dataset.create_attention_mask=false \
    --override layer_by_layer.activation_policy=greedy --override layer_by_layer.weight_cast=online \
    --verify-weight-cast online -- "$@"
