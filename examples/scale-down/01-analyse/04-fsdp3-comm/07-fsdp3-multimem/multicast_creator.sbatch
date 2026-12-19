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
case "$2" in
    build)
        g++ -O2 -std=c++17 -Wall -Wextra -I"$CUDA_HOME/include" \
            "$repo/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/multicast_creator.cpp" \
            -L"$CUDA_HOME/lib64/stubs" -L"$CUDA_HOME/lib64" -lcuda -lcudart -o creator
        sha256sum creator > creator.sha256 ;;
    run)
        sha256sum -c creator.sha256
        nvidia-smi --query-gpu=index,name,driver_version --format=csv
        "$NSYS_BIN" --version
        n=${3:-2}
        [[ $n == 2 || $n == 4 ]] || exit 2
        rc=0
        modes=(D A)
        if [[ ${4:-} == cross ]]; then modes=(H2 E A0 H1); fi
        if [[ ${4:-} == ordinal ]]; then
            modes=(A0 R G)
            CREATOR_UUIDS=$(./creator --uuids "$n")
            export CREATOR_UUIDS
            echo "Allocated devices: $CREATOR_UUIDS"
        fi
        for mode in "${modes[@]}"; do
            "$NSYS_BIN" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
                --output="$PWD/$mode" ./creator "$mode" "$n" 2>&1 | tee "$mode.log" || rc=1
            test "$(grep -c 'verified eager=5 graph=5' "$mode.log")" -eq "$n" || rc=1
        done
        exit "$rc" ;;
    *) exit 2 ;;
esac
