#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ ${1:-} == gb200 && ${2:-} =~ ^0[1-68]$ ]] || {
    echo "Expected gb200 and experiment 01-06 or 08" >&2
    exit 2
}
# Source the shared matrix so launcher discovery via $0 uses this directory.
publish_each_case=true
source "$(dirname "$0")/../03-qwen-27b/suite.sh" end-to-end "$@"
