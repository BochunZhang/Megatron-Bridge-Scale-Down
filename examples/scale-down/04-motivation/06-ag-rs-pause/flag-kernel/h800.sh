#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run on the login node from a fresh, shared SuperPOD job directory.
set -euo pipefail
if [[ $# != 7 ]]; then
    echo "Usage: bash h800.sh STACK ACCOUNT BRIDGE_BRANCH BRIDGE_SHA MCORE_BRANCH MCORE_SHA MCORE_ORIGIN" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
[[ "$here" == "$(pwd -P)/bridge/examples/scale-down/04-motivation/06-ag-rs-pause/flag-kernel" ]] || {
    echo "Use the pinned bridge checkout inside the new job root." >&2
    exit 2
}
if [[ -n ${NVBIT_ARCHIVE:-} ]]; then
    # Resolve before sbatch changes working directories. common.sh verifies the release SHA.
    NVBIT_ARCHIVE=$(realpath -e "$NVBIT_ARCHIVE")
    test -s "$NVBIT_ARCHIVE"
    export NVBIT_ARCHIVE
fi
exec bash "$here/../../../05-design/nccl-persistent-search/h800-bitmap/submit.sh" "$@" --flag-kernel
