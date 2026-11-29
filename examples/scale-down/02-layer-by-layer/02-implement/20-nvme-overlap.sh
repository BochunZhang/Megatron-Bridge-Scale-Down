#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 20-nvme-overlap 19-nvme-optimizer nvme \
    --parameter-tier cpu --activation-tier nvme --optimizer-tier nvme \
    --cpu-optimizer grace_adam --overlap-cpu-optimizer \
    --override layer_by_layer.activation_policy=greedy --override layer_by_layer.weight_cast=online -- "$@"
