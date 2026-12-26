#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec uv run --no-sync python "$(dirname "$0")/simplify.py" "$@"
