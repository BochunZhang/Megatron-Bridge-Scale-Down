#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run_large_flow_suite.sh" "${BASH_SOURCE[0]##*/}" Hopper 8 \
    "file:$script_dir/hopper-hbm-nvlink.config" hopper-gemm-comm "$@"
