#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Linux, CUDA 12.1+, C++17, Nsight Systems with DumpTimeline, Python 3.10+.
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_multicast_creator.sh 4 [new-result-directory]
# To analyze existing A/D reports: bash run_multicast_creator.sh 4 RESULT_DIR --analyze
# CREATOR_SWEEP=cross selects A0, E, H1, H2 with device-side flag synchronization.
set -euo pipefail
modes=(A D)
if [[ ${CREATOR_SWEEP:-} == cross ]]; then modes=(H2 E A0 H1); fi
here=$(cd "$(dirname "$0")" && pwd)
n=${1:-4}
[[ $n == 2 || $n == 4 ]] || exit 2
out=${2:-creator-$n-$(date +%Y%m%d-%H%M%S)}
nsys=${NSYS_BIN:-nsys}
cmd=$(command -v "$nsys") || { echo "Set NSYS_BIN to nsys" >&2; exit 2; }
cmd=$(realpath "$cmd")
bin=$(dirname "$cmd")
if [[ ${3:-} != --analyze ]]; then
    [[ $# -le 2 ]] || exit 2
    if [[ -z ${CUDA_HOME:-} ]] && command -v nvcc >/dev/null; then
        CUDA_HOME=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
    fi
    mkdir "$out"
    cd "$out"
    cuda=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH="$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -I"$cuda/include" "$here/multicast_creator.cpp" \
        -L"$cuda/lib64/stubs" -L"$cuda/lib64" -lcuda -lcudart -o creator
    nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv > devices.csv
    "$cmd" --version > versions.txt
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}" >> versions.txt
    for mode in "${modes[@]}"; do
        "$cmd" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
            --output="$PWD/$mode" ./creator "$mode" "$n" 2>&1 | tee "$mode.log"
    done
else
    cd "$out"
fi
dump=${DUMP_TIMELINE:-}
for path in "$bin/DumpTimeline" "$bin/../host-linux-x64/DumpTimeline" "$bin/../host-linux-sbsa/DumpTimeline"; do
    if [[ -z "$dump" && -x "$path" ]]; then dump=$path; fi
done
[[ -x "$dump" ]] || { echo "Raw reports in $PWD. Set DUMP_TIMELINE and rerun with --analyze." >&2; exit 2; }
work=$(mktemp -d)
for mode in "${modes[@]}"; do
    [[ -s $mode.log && -s $mode.nsys-rep ]] || { echo "Missing $mode log or report" >&2; exit 2; }
    test "$(grep -c 'verified eager=5 graph=5' "$mode.log")" -eq "$n"
    "$cmd" export -t sqlite '--tables=^CUPTI_ACTIVITY_KIND_MEMCPY$' -o "$work/$mode.sqlite" "$mode.nsys-rep" > "$mode-export.log" 2>&1
    "$dump" --input "$mode.nsys-rep" --full --format=n,d --show-all --correlation=0 > "$work/$mode.json"
done
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$here" "${PYTHON:-python3}" - "$work" "$n" "${modes[@]}" <<'PY' | tee summary.txt
import csv
import logging
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from verify_ce_multimem import _channels

logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
root, n = Path(sys.argv[1]), int(sys.argv[2])
with open("channels.csv", "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["mode", "gpu", "phase", "start_ns", "duration_ns", "bytes", "copy_kind", "channel"])
    for mode in sys.argv[3:]:
        channels = _channels(root / f"{mode}.json")
        db = sqlite3.connect(root / f"{mode}.sqlite")
        counts = Counter()
        for gpu, start, end, size, kind, graph, node in db.execute(
            "SELECT deviceId,start,end,bytes,copyKind,graphId,graphNodeId FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE bytes=33554432 ORDER BY start"
        ):
            phase = "graph" if graph or node else "eager"
            channel = channels.get((gpu, start, end-start, size), "unknown")
            writer.writerow([mode, gpu, phase, start, end-start, size, kind, channel])
            counts[gpu, phase, channel] += 1
        db.close()
        for gpu in range(n):
            for phase in ("eager", "graph"):
                tally = {c: v for (g, p, c), v in counts.items() if (g, p) == (gpu, phase)}
                logging.info("%s GPU%d %-5s %s", mode, gpu, phase, tally)
                if sum(tally.values()) != 5 or not set(tally) <= {"Compute", "Async Memcpy"}:
                    raise SystemExit("Incomplete channel evidence. Check Nsight version and original reports.")
        logging.info("%s all CE = %s", mode, counts.total() == n * 10 and all(k[2] == "Async Memcpy" for k in counts))
PY
echo "Reports and channels.csv: $PWD"
