#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Use the H800 pause measurements as starting points on other GPUs.
set -euo pipefail
device=${1:?Expected H20, H800 or GB200}
shift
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
source "$dir/profile_fsdp3.sh"
hardware=()
if [[ $device != GB200 ]]; then
    hardware+=(--override model.kv_channels=128)
fi
profile_fsdp3 "$device" "$1" "$2" "${AG_PAUSE_CYCLES:-$pause}" --model 27b --num-layers 8 --full \
    --seq 4096 --mbs 1 --gbs "$((4 * $1))" --precision bf16 --grad-comm-dtype bf16 \
    ${hardware[@]+"${hardware[@]}"} "${@:3}"
