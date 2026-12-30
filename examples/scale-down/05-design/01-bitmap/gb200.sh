#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
source "$root/scripts/scale-down/common/launch_barrier.sh"
usage() {
    echo "Usage: bash gb200.sh BRIDGE_SHA [NEW_RUN] [--gpu 2|4|8|16|32|64] [--nnode N] [--base SDK_RUN] [--dry-run]"
}
fail() { echo "$*" >&2; exit 2; }
gpus=4 nodes=${NNODES:-1} rank=${NODE_RANK:-${RANK:-0}} dry=false
base=results/gb200-pause-01
args=()
while (( $# )); do
    case "$1" in
        --gpu) gpus=${2:?}; shift ;;
        --nnode) nodes=${2:?}; shift ;;
        --base) base=${2:?}; shift ;;
        --dry-run) dry=true ;;
        -h|--help) usage; exit 0 ;;
        -*) fail "Unknown option $1" ;;
        *) args+=("$1") ;;
    esac
    shift
done
[[ $gpus =~ ^(2|4|8|16|32|64)$ && $nodes =~ ^[1-9][0-9]?$ && $rank =~ ^(0|[1-9][0-9]?)$ ]] &&
    (( gpus % nodes == 0 && rank < nodes )) || fail "Invalid --gpu, --nnode or NODE_RANK"
local_gpus=$((gpus/nodes))
(( local_gpus <= 8 )) || fail "Set --nnode for the number of allocated hosts"
if (( nodes > 1 )) && ! $dry; then
    [[ -n ${NODE_RANK:-${RANK:-}} && ${#args[@]} == 2 ]] || fail "Set NODE_RANK and pass the same fresh shared NEW_RUN"
fi
if $dry && (( ${#args[@]} == 0 )); then args=("$(git -C "$root" rev-parse HEAD)"); fi
(( ${#args[@]} == 1 || ${#args[@]} == 2 )) || { usage >&2; exit 2; }
export EXPECTED_BRIDGE_SHA=${args[0]} BITMAP_GPUS=$gpus BITMAP_NODES=$nodes BITMAP_NODE=$rank
[[ $EXPECTED_BRIDGE_SHA =~ ^[0-9a-f]{40}$ ]] || fail "Expected a full Bridge SHA"
run=${args[1]:-results/scale-down/05-design/01-bitmap/gb200-dp$gpus-$(date +%Y%m%d-%H%M%S)}
echo "GB200 GPUs=$gpus nodes=$nodes GPU/node=$local_gpus node=$rank ranks=$((rank*local_gpus))..$(((rank+1)*local_gpus-1))"
echo "Shared15 V5 AG, rank 0 publisher, C T N D + A K L, workers=$((gpus*60)), shard=128 MiB, run=$run base=$base"
$dry && exit 0
[[ $(git -C "$root" rev-parse HEAD) == "$EXPECTED_BRIDGE_SHA" ]] || fail "Bridge SHA mismatch"
timeout=${BITMAP_SYNC_TIMEOUT:-1800}
[[ $timeout =~ ^[1-9][0-9]*$ ]] || fail "Invalid BITMAP_SYNC_TIMEOUT"
plan="$EXPECTED_BRIDGE_SHA $nodes $gpus"
if (( rank == 0 )); then
    cache=results/nvbit-182-c8d2459f-aarch64.tar.bz2
    if [[ -z ${NVBIT_ARCHIVE:-} && -f $cache ]]; then export NVBIT_ARCHIVE="$PWD/$cache"; fi
    if [[ -n ${NVBIT_ARCHIVE:-} ]]; then
        test -s "$NVBIT_ARCHIVE"
        NVBIT_ARCHIVE=$(realpath "$NVBIT_ARCHIVE")
        export NVBIT_ARCHIVE
    fi
    mkdir -p "$(dirname "$run")"
    [[ ! -e $run ]] || fail "Choose a new run directory"
    rc=0
    bash "$here/common.sh" gb200 build "$base" "$run" || rc=$?
else
    rc=0
fi
if (( nodes > 1 )); then
    scale_down_barrier "$run/.sync/build" "$rank" "$nodes" "$rc" "$timeout" "$plan" bitmap
fi
(( rc == 0 )) || exit "$rc"
rc=0
bash "$here/common.sh" gb200 gpu "$base" "$run" || rc=$?
if (( nodes > 1 )); then
    scale_down_barrier "$run/.sync/gpu" "$rank" "$nodes" "$rc" "$timeout" "$plan" bitmap
fi
(( rc == 0 )) || exit "$rc"
if (( rank == 0 )); then bash "$here/common.sh" gb200 post "$base" "$run"; fi
