#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec bash "$(dirname "$0")/run_gb200_rank0_ag_rs_gemm.sh" --op ag "$@"
