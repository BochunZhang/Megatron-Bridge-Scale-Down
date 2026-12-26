#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec bash "$(dirname "$0")/../02-comm-influence-on-kernels/suite.sh" --fake-comm "$@"
