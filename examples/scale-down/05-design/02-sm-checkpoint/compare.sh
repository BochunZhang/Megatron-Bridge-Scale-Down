#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd "$here/../../../.."
dir="results/scale-down/05-design/02-sm-checkpoint/compare-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$dir"
echo "Results $dir"
export GPUS=${GPUS:-4}
if (( $# == 0 )); then set -- base8 fast8 fast4 parallel8 parallel4; fi
for variant in "$@"; do
    [[ $variant =~ ^(base8|fast[1248]|parallel[48])$ ]] || exit 2
    for mode in latency 01-local-pause 02-global-pause 03-sm-checkpoint; do
        out="$dir/$variant/$mode"
        echo "$variant $mode"
        if ! VARIANT="$variant" OUT="$out" bash "$here/run.sh" "$mode" > "$dir/$variant-$mode.log" 2>&1; then
            tail -25 "$dir/$variant-$mode.log"
            exit 1
        fi
        cat "$out/summary.txt"
        awk -F, 'NR>1 {print $1,$10}' "$out/samples.csv" | sort -k1,1 -k2,2n |
            awk '{a[$1,++n[$1]]=$2} END {for (k in n) print k, "span_p50_ns", a[k,int((n[k]+1)/2)]}'
    done
done
zip -qr "pause-${dir##*/}.zip" "$dir"
echo "Saved pause-${dir##*/}.zip"
