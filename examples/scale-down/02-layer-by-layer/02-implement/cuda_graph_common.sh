#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case_name="$1" reference="$2" level="$3"
shift 3

exec bash "${script_dir}/implementation_common.sh" "${case_name}" "${reference}" nvme \
    --parameter-tier cpu --activation-tier nvme --optimizer-tier gpu \
    --activation-nvme-backend native --cuda-graph-level "${level}" \
    --override layer_by_layer.copy_chunk_bytes=0 \
    --override model.cuda_graph_warmup_steps=3 \
    --override dataset.create_attention_mask=false \
    --override rerun_state_machine.check_for_nan_in_loss=false \
    --override ddp.check_for_nan_in_grad=false -- "$@"
