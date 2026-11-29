#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 19-nvme-optimizer 15-grace-adam-reference nvme \
    --parameter-tier cpu --activation-tier nvme --optimizer-tier nvme \
    --cpu-optimizer grace_adam --override layer_by_layer.activation_policy=greedy \
    --override optimizer.clip_grad=0.0 --override optimizer.log_num_zeros_in_grad=false -- "$@"
