#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 18-nvme-weight 15-grace-adam-reference nvme \
    --parameter-tier nvme --activation-tier cpu --optimizer-tier cpu \
    --cpu-optimizer grace_adam --override optimizer.clip_grad=0.0 --override optimizer.log_num_zeros_in_grad=false -- "$@"
