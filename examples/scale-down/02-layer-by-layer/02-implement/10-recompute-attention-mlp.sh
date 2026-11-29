#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 10-recompute-attention-mlp 06-activation-lazy-full base \
    --parameter-tier cpu --activation-tier cpu --optimizer-tier gpu \
    --override layer_by_layer.recompute=attention-mlp -- "$@"
