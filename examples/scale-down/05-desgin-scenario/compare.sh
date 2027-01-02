#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
BITMAP_01=1 BROADCAST_MIB=128 bash "$here/run.sh" "$@"
BITMAP_01=1 BROADCAST_MIB=16 bash "$here/run.sh" 02-global-pause "$@"
