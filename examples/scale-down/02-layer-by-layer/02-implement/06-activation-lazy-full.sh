#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 06-activation-lazy-full 01-gpu-reference base \
    --parameter-tier cpu --activation-tier cpu --optimizer-tier gpu \
    --override layer_by_layer.activation_policy=lazy --override layer_by_layer.recompute=full -- "$@"
