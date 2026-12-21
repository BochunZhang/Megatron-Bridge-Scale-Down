#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
source "$1"
set -u
while read -r repo branch sha; do
    echo "$repo $branch $sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    test -z "$(git -C "$repo" status --porcelain)"
done < sources.txt
bash bridge/install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_90 --jobs 8 --dest "$PWD/../nccl"
sdk_dir=build-sm_90
if [[ ${NCCL_PLAN_TAIL_DIAGNOSTIC:-0} == 1 ]]; then sdk_dir+=-tail; fi
prefix=$(realpath "../nccl/$sdk_dir")
sha256sum "$prefix/include/nccl.h" "$prefix/lib/libnccl.so.2" > sdk.sha256
