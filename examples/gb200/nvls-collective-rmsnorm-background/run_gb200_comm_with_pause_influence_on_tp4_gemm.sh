#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
gemm_dir="$(cd -- "$script_dir/../nvls-collective-gemm-background" && pwd)"
exec "$gemm_dir/run_large_flow_suite.sh" "${BASH_SOURCE[0]##*/}" GB200 4 \
    "file:$gemm_dir/gb200-hbm-nvlink.config" comm-pause-gemm-tp4 "$@"
