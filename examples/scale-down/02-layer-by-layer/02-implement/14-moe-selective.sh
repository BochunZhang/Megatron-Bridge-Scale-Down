#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 14-moe-selective 13-moe-reference base \
    --model-type expert --parameter-tier cpu --activation-tier cpu --optimizer-tier gpu \
    --override layer_by_layer.activation_policy=greedy --override layer_by_layer.recompute=selective \
    --override model.recompute_granularity=selective --override 'model.recompute_modules=[moe_act]' -- "$@"
