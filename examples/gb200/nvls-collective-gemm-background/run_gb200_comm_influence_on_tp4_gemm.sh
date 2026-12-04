#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

tp4_shape=4096,2048,7168
for arg in "$@"; do
    case "$arg" in
        --gemm-shape|--gemm-shape=*)
            printf 'ERROR: The TP4 GEMM shape is fixed at %s (M,N,K).\n' "$tp4_shape" >&2
            exit 1
            ;;
        -h|--help)
            printf 'This launcher fixes the GEMM shape at %s (M,N,K).\n' "$tp4_shape"
            ;;
    esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run_large_flow_suite.sh" "${BASH_SOURCE[0]##*/}" GB200 4 \
    "file:$script_dir/gb200-hbm-nvlink.config" comm-gemm --gemm-shape "$tp4_shape" "$@"
