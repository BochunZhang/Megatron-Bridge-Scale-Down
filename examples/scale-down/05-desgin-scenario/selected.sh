#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../.." && pwd -P)
name="paired-c${MBARRIER_CTAS:-10}-$(date +%Y%m%d-%H%M%S)-$$"
export ARCHIVE_DIR="$root/results/scale-down/05-desgin-scenario/$name"
mkdir -p "$ARCHIVE_DIR"
bash "$here/suite.sh" --mbarrier 2>&1 | tee "$ARCHIVE_DIR/run.log"
(cd "$ARCHIVE_DIR" && zip -q "$root/$name.zip" ./*)
echo "Saved $name.zip"
