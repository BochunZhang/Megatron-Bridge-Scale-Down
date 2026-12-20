#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Usage: run_gb200.sh --gpu N [--nnode N] [--cta N] [--help] [--dry-run]
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/../script/qwen27b.sh" GB200 "$@"
