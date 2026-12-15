#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
nsys=$1
report=$2
directory=$3
script_dir="$(cd "$(dirname "$0")" && pwd)"
shopt -s nullglob
traces=("$directory"/rank-*.csv)
if (( ! ${#traces[@]} )); then
    echo "No per-rank multimem traces in $directory" >&2
    exit 1
fi
nsys_dir=$(cd "$(dirname "$nsys")" && pwd)
db=$(mktemp -d "${TMPDIR:-/tmp}/multimem-export.XXXXXXXX")
trap 'rm -f "$db/tasks.sqlite"; rmdir "$db" || true' EXIT
"$nsys" export --type sqlite --output "$db/tasks.sqlite" "$report"
launch_json="$(dirname "$report")/launch.json"
args=("$db/tasks.sqlite" "$directory/tasks.nvtxt" "${traces[@]}")
if [[ -f "$launch_json" ]]; then
    args+=(--launch-json "$launch_json")
fi
uv run --no-sync python "$script_dir/multimem_to_nvtxt.py" "${args[@]}"
for tool in "${IMPORT_NVTXT:-}" "$nsys_dir/ImportNvtxt" "$nsys_dir"/../host-*/ImportNvtxt "$(command -v ImportNvtxt || true)"; do
    if [[ -x "$tool" && -f "$tool" ]]; then
        "$tool" --cmd merge -i "$report" -n "$directory/tasks.nvtxt" -o "$directory/tasks.nsys-rep"
        test -s "$directory/tasks.nsys-rep"
        exit 0
    fi
done
echo "ImportNvtxt unavailable. Merge $directory/tasks.nvtxt with $report using the Nsight Systems host tools." >&2
