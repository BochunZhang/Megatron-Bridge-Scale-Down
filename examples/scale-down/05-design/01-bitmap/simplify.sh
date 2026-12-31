#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# == 0 )); then
    root=$(cd -P "$(dirname "$0")/../../../.." && pwd)
    for status in "$root"/results/scale-down/05-design/01-bitmap/*/status.txt; do
        [[ -f $status ]] && set -- "$@" "${status%/*}"
    done
fi
(( $# )) || { echo "No bitmap results found. Usage: bash simplify.sh RUN_DIR [...]" >&2; exit 2; }

python3 - "$@" <<'PY'
import sys
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

files = {}
for run in map(Path, sys.argv[1:]):
    run = run.resolve()
    name = run.parent.name if run.name == "flag-kernel" else run.name
    if name in files:
        sys.exit(f"Duplicate run name: {name}")
    files[name] = []
    for item in ("summary.csv", "paired.csv", "trials.csv", "status.txt", "device.txt"):
        path = run / item
        if not path.is_file() or not path.stat().st_size:
            sys.exit(f"Missing or empty file: {path}")
        files[name].append(path)
    for item in ("protocol.txt", "topology.txt", "expected-bridge.txt", "nccl.txt", "nvbit.txt"):
        if (run / item).is_file():
            files[name].append(run / item)

output = Path.cwd() / datetime.now().strftime("bitmap-simplify-%Y%m%d-%H%M%S.zip")
with ZipFile(output, "x", ZIP_DEFLATED) as archive:
    for name, paths in files.items():
        for path in paths:
            archive.write(path, f"{name}/{path.name}")
sys.stdout.write(f"{output}\n")
PY
