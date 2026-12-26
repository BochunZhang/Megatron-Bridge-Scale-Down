#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
export RESULTS_ROOT=${RESULTS_ROOT:-"$dir/../../../../results/scale-down/04-motivation/05-fake-comm-influence-on-kernels"}
exec bash "$dir/../02-comm-influence-on-kernels/simplify.sh" "$@"
