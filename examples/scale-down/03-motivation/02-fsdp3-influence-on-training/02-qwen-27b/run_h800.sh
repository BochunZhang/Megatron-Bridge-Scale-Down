#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Usage: run_h800.sh GPU_COUNT CTA_PER_DIRECTION [--dry-run]
set -euo pipefail
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1-}/${2-}" in
    4/1) pause=3328 ;;
    4/2) pause=7168 ;;
    4/4) pause=15616 ;;
    8/1) pause=6144 ;;
    8/2) pause=14336 ;;
    *) echo "Expected GPU/CTA pair 4/1, 4/2, 4/4, 8/1 or 8/2" >&2; exit 2 ;;
esac
[[ $# == 2 || ( $# == 3 && $3 == --dry-run ) ]] || exit 2
source "$dir/../script/profile_h800.sh"
profile_h800 "$1" "$2" "$pause" --model 27b --num-layers 8 --full --seq 4096 --mbs 1 --gbs "$((4 * $1))" \
    --precision bf16 --grad-comm-dtype bf16 --override model.kv_channels=128 "${@:3}"
