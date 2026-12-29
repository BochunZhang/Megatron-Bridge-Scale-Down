#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# != 2 || ! ${UNROLL_PHASE:-all} =~ ^(all|build|gpu|post)$ ]]; then
    echo "Usage: [UNROLL_PHASE=all|build|gpu|post] bash gb200.sh BASE_RUN NEW_RUN" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
for phase in build gpu post; do
    if [[ ${UNROLL_PHASE:-all} == all || $UNROLL_PHASE == "$phase" ]]; then
        bash "$here/common.sh" gb200 "$phase" "$1" "$2"
    fi
done
