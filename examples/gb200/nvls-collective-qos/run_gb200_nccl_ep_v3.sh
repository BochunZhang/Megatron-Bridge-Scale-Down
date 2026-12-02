#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# shellcheck source=run_nccl_ep_common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/run_nccl_ep_common.sh" 0.3.0 "$@"
