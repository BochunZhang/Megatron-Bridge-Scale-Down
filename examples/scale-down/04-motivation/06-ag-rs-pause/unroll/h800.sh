#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run from the shared, fresh SuperPOD job root containing bridge/.
set -euo pipefail
if [[ $# != 7 ]]; then
    echo "Usage: bash h800.sh STACK ACCOUNT BRIDGE_BRANCH BRIDGE_SHA MCORE_BRANCH MCORE_SHA MCORE_ORIGIN" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
[[ "$here" == "$(pwd -P)/bridge/examples/scale-down/04-motivation/06-ag-rs-pause/unroll" ]] || {
    echo "Use the pinned bridge checkout inside the new job root." >&2
    exit 2
}
exec bash "$here/../../../05-design/nccl-persistent-search/h800-bitmap/submit.sh" "$@" --unroll
