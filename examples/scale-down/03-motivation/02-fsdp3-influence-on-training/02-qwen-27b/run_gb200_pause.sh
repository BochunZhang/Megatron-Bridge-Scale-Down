#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/../script/qwen27b.sh" GB200 --pause-sweep "$@"
