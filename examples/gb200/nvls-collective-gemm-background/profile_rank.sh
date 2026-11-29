#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# torchrun --no-python worker. Keep unselected ranks in the same job.
selected_ranks="$1" nsys="$2" report_stem="$3"
shift 3
profile_args=()
while (( $# )) && [[ "$1" != -- ]]; do
    profile_args+=("$1")
    shift
done
if (( $# < 2 )); then
    echo "ERROR: expected -- followed by the benchmark script and its arguments" >&2
    exit 2
fi
shift

case_name="${report_stem##*/}"
if [[ ",$selected_ranks," == *",$RANK,"* ]]; then
    # The launcher orders CUDA_VISIBLE_DEVICES by nvidia-smi index 0..3.
    exec "$nsys" profile "${profile_args[@]}" --gpu-metrics-devices="$LOCAL_RANK" \
        --output="$report_stem-rank$RANK" "${PYTHON_EXEC:-python}" "$@" \
        --profile-scope rank --case-name "$case_name-rank$RANK"
fi
exec "${PYTHON_EXEC:-python}" "$@" --profile-scope off --case-name "$case_name"
