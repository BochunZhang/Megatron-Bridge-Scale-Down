#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CPU postprocessing after the GPU job. Preserve both original reports on any failure.
set -eo pipefail
source "$1"
set -u
out="$PWD/run-$2"
dp=$3
while read -r repo branch sha; do
    echo "$repo $branch $sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    test -z "$(git -C "$repo" status --porcelain)"
done < sources.txt
sha256sum -c "$out/reports.sha256"
dump="$(dirname "$NSYS_BIN")/../host-linux-x64/DumpTimeline"
cd bridge
failed=0
modes=(whole chunk32)
if [[ -d $out/direct-whole ]]; then modes+=(direct-whole direct-chunk32); fi
for mode in "${modes[@]}"; do
    dir="$out/$mode"
    size=0
    if [[ $mode == *chunk32 ]]; then size=$((32 * 1024 * 1024)); fi
    report=("$dir/"*/node0/*.nsys-rep)
    "$NSYS_BIN" export --type=sqlite --output="$dir/kernels.sqlite" \
        '--tables=^CUPTI_ACTIVITY_KIND_KERNEL$,^CUPTI_ACTIVITY_KIND_MEMCPY$,^StringIds$' "${report[0]}"
    "$dump" --input "${report[0]}" --full --format=n,d --show-all --correlation=0 > "$TMPDIR/$mode.json"
    uv run --no-sync python examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/verify_ce_multimem.py \
        "$dir/kernels.sqlite" "$TMPDIR/$mode.json" "$dp" "$size" "$dir/channels.csv" || failed=1
    grep -h 'CE multicast rank 0 self-imported' "$dir"/nccl-*.log || failed=1
done
exit "$failed"
