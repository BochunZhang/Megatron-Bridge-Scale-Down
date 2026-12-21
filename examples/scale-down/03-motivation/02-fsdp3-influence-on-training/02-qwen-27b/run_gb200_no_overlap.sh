#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_gb200.sh" --no-overlap "$@"
