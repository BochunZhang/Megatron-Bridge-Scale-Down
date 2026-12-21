#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export QI21_DEVICE=H20 NVLINK_PEAK_GB_S="${NVLINK_PEAK_GB_S:-450}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/../script/qwen_image.sh" "$@"
