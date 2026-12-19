#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
source "$1"
set -u
here=$PWD
test "$(git -C channels rev-parse HEAD)" = "$2"
test -z "$(git -C channels status --porcelain)"
echo "channels codex/ce-rs-stream $2"
while read -r repo branch sha; do
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    test -z "$(git -C "$repo" status --porcelain)"
done < sources.txt
out="$here/run-$3"
sha256sum -c "$out/reports.sha256" extensions.sha256 proxy.sha256 sdk.sha256
cd channels
failed=0
for dir in "$out"/{serial,parallel}-*; do
    mode=${dir##*/}
    report=("$dir/"*/node0/*.nsys-rep)
    db="$dir/share-${5:-$SLURM_JOB_ID}.sqlite"
    if [[ -z ${5:-} ]]; then
        "$NSYS_BIN" export --type=sqlite --output="$db" '--tables=^CUPTI_ACTIVITY_KIND_KERNEL$,^CUPTI_ACTIVITY_KIND_MEMCPY$,^StringIds$' "${report[0]}"
        uv run --no-sync python examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/audit_ce_share.py "$db" "$4" || failed=1
    fi
    test -s "$db"
    dump="$(dirname "$NSYS_BIN")/../host-linux-x64/DumpTimeline"
    timeline="$TMPDIR/share-$SLURM_JOB_ID-$mode.json"
    "$dump" --input "${report[0]}" --full --format=n,d --show-all --correlation=0 > "$timeline"
    uv run --no-sync python examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/audit_ce_channels.py "$db" "$timeline" "$4" || failed=1
    unlink "$timeline"
done
exit "$failed"
