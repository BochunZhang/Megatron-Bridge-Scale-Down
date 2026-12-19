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
case "$2" in
    build)
        g++ -O2 -std=c++17 -Wall -Wextra -I"$CUDA_HOME/include" \
            bridge/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/probe_multicast_handles.cpp \
            -L"$CUDA_HOME/lib64/stubs" -lcuda -o probe
        sha256sum probe > probe.sha256 ;;
    run)
        sha256sum -c probe.sha256
        nvidia-smi --query-gpu=index,name,driver_version --format=csv
        grep -i imex /proc/devices || true
        ls -l /dev/nvidia-caps-imex-channels/ || true
        # A failed driver request on one device must not affect context creation on the other.
        rc=0
        for rank in 0 1; do
            status=0
            ./probe "$rank" || status=$?
            echo "device=$rank status=$status"
            if (( status != 0 && (rc == 0 || status != 2) )); then rc=$status; fi
        done
        exit "$rc" ;;
    *) exit 2 ;;
esac
