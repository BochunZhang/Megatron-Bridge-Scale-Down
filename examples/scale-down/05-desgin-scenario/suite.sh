#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
[[ $# == 1 && $1 == --mbarrier ]] || exit 2
design="$here/../05-design"
bash "$design/01-bitmap/gb200.sh" --gpu 4 --nnode 1 "$@"
bash "$design/02-sm-checkpoint/run.sh" "$@"
bash "$design/03-local-pause/run.sh" "$@"
bash "$here/run.sh" "$@"
bash "$here/run.sh" bandwidth "$@"
