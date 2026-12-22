#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
umask 077
source "$1"
set -u
read -r repo branch sha < sources.txt
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$repo" status --porcelain)"
cat sources.txt
sha256sum -c sdk.sha256
here="$PWD/$repo/examples/scale-down/03-motivation/01-ag-rs-overlap/02-copy-engine"
export CE_BUILD_DIR="$PWD/build"
case "$2" in
    build) bash "$here/build.sh" "$CE_BUILD_DIR";;
    chunk)
        export RESULTS_ROOT="$PWD/results"
        bash "$here/02_run_h800_copy_engine_fine_grained_chunk.sh" --gpu "$3" --chunk-mib "${4:?Expected chunk MiB}"
        ;;
    profile)
        export RESULTS_ROOT="$PWD/results"
        bash "$here/01_run_h800_copy_engine.sh" --gpu "$3"
        bash "$here/02_run_h800_copy_engine_fine_grained_chunk.sh" --gpu "$3"
        ;;
    *) exit 2;;
esac
