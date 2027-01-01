#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One DLC entry per node. A failed launch must stop the rest of the sweep on every node.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
if [[ -n ${RUN_TIME:-} || " $* " == *" --stock-nccl "* ]]; then
    echo "The sweep selects both NCCL variants and needs a fresh RUN_TIME per launch" >&2
    exit 2
fi
variants=(gemm gemm_more_wave gemm_more_wave_with_margin rmsnorm rmsnorm_hidden)
for variant in "${variants[@]}"; do
    bash "$dir/suite.sh" "$variant" "$@"
done
for variant in "${variants[@]}"; do
    bash "$dir/suite.sh" "$variant" --stock-nccl "$@"
done
