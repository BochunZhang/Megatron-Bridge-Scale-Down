#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 1 || $# == 2 ]] || { echo "Usage: gb200.sh BRIDGE_SHA [NEW_RUN]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd -P)
export EXPECTED_BRIDGE_SHA=$1
run=${2:-results/gb200-kernel-01}
for phase in build gpu post; do
    bash "$here/common.sh" gb200 "$phase" results/gb200-pause-01 "$run"
done
