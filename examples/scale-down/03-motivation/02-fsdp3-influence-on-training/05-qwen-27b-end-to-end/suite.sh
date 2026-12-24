#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ ${1:-} =~ ^(gb200|h800)$ && ${2:-} =~ ^0[0-8]$ ]] || {
    echo "Expected gb200 or h800 and experiment 00-08" >&2
    exit 2
}
# Source the shared matrix so launcher discovery via $0 uses this directory.
publish_each_case=true
unset MCORE_FSDP_FWD_CTAS MCORE_FSDP_FWD_AG_PAUSE_CYCLES MCORE_FSDP_BWD_AG_PAUSE_CYCLES
source "$(dirname "$0")/../03-qwen-27b/suite.sh" end-to-end "$@"
