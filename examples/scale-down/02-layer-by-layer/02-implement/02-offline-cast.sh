#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 02-offline-cast 01-gpu-reference base \
    --parameter-tier cpu --activation-tier gpu --optimizer-tier cpu \
    --cpu-optimizer torch --override layer_by_layer.weight_cast=offline \
    --verify-weight-cast offline -- "$@"
