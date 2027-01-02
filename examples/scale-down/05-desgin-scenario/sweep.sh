#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../.." && pwd -P)
cd "$root"
name="paired-sweep-$(date +%Y%m%d-%H%M%S)-$$"
export ARCHIVE_DIR="$root/results/scale-down/05-desgin-scenario/$name"
mkdir -p "$ARCHIVE_DIR"
echo "$name"
finish() {
    echo "$?" > "$ARCHIVE_DIR/status"
    (cd "$ARCHIVE_DIR" && zip -q "$root/$name.zip" ./*)
    echo "Saved $name.zip"
}
trap finish EXIT
for c in 4 8 10 12 16 20 24 32; do
    echo "Measuring $c CTAs"
    log="$ARCHIVE_DIR/cta-$c.log"
    if ! MBARRIER_CTAS="$c" bash "$here/run.sh" bandwidth --mbarrier >"$log" 2>&1; then
        tail -20 "$log"
        exit 1
    fi
    grep 'ag_rs .* RX ' "$log"
done
# Rank each layout by its slower direction with the actual scenario probes.
best=$(python3 "$here/select_ctas.py" "$ARCHIVE_DIR")
echo "Selected $best CTAs"
export MBARRIER_CTAS="$best"
design="$here/../05-design"
failed=0
for script in "$design/01-bitmap/gb200.sh" "$design/02-sm-checkpoint/run.sh" "$design/03-local-pause/run.sh" "$here/run.sh"; do
    log="$ARCHIVE_DIR/$(basename "$(dirname "$script")").log"
    if bash "$script" --mbarrier >"$log" 2>&1; then
        grep -E 'ag_rs (isolated|solo)|Saved ' "$log"
    else
        tail -15 "$log"
        failed=1
    fi
done
exit "$failed"
