#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Usage: run_h20.sh --gpu N [--nnode N] [--cta N] [--help] [--dry-run]
set -euo pipefail
# Nominal one-way bandwidth for the H20 TX/RX utilization columns.
export NVLINK_PEAK_GB_S="${NVLINK_PEAK_GB_S:-450}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../script/qwen27b.sh" H20 "$@"
