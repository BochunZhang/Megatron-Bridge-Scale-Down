#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
[[ $# == 1 || $# == 2 ]] || { echo "Usage: gb200.sh BRIDGE_SHA [NEW_RUN]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd -P)
export EXPECTED_BRIDGE_SHA=$1
run=${2:-results/gb200-kernel-01}
# DSW may block release downloads. nvbit.sh verifies the full digest before extraction.
cache=results/nvbit-182-c8d2459f-aarch64.tar.bz2
if [[ -z ${NVBIT_ARCHIVE:-} && -f $cache ]]; then
    export NVBIT_ARCHIVE="$PWD/$cache"
fi
if [[ -n ${NVBIT_ARCHIVE:-} ]]; then
    test -s "$NVBIT_ARCHIVE"
    NVBIT_ARCHIVE=$(realpath "$NVBIT_ARCHIVE")
    export NVBIT_ARCHIVE
fi
for phase in build gpu post; do
    bash "$here/common.sh" gb200 "$phase" results/gb200-pause-01 "$run"
done
