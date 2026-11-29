#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/implementation_common.sh" 05-copy-priority 04-copy-direct base \
    --parameter-tier cpu --activation-tier cpu --optimizer-tier cpu \
    --cpu-optimizer torch --override layer_by_layer.activation_policy=lazy \
    --override layer_by_layer.copy_chunk_bytes=65536 \
    --verify-priority-copy -- "$@"
