#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
source "$1"
set -u
read -r repo branch sha < sources.txt
echo "$repo $branch $sha"
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$repo" status --porcelain)"
base="$repo/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
case "$2" in
    build)
        for name in multicast_creator probe_imported_bind; do
            g++ -O2 -std=c++17 -Wall -Wextra -I"$CUDA_HOME/include" \
                "$base/$name.cpp" -L"$CUDA_HOME/lib64/stubs" -L"$CUDA_HOME/lib64" \
                -lcuda -lcudart -o "$name"
        done
        sha256sum multicast_creator probe_imported_bind > binaries.sha256 ;;
    run)
        sha256sum -c binaries.sha256
        nvidia-smi --query-gpu=index,name,driver_version --format=csv
        CREATOR_UUIDS=$(./multicast_creator --uuids 2)
        export CREATOR_UUIDS
        rc=0
        for source in local import; do
            for api in addr mem; do
                ./probe_imported_bind "$source" "$api" || rc=1
            done
        done
        exit "$rc" ;;
    *) exit 2 ;;
esac
