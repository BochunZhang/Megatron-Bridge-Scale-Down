#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
source "$root/scripts/scale-down/common/launch_barrier.sh"
usage() {
    echo "Usage: bash gb200.sh [BRIDGE_SHA [NEW_RUN]] [--gpu 2|4|8|16|32|64] [--nnode N] [--base SDK_RUN] [--dry-run] [--mbarrier]"
    echo "BRIDGE_SHA defaults to the current Git HEAD. All hosts must use the same commit."
    echo "Run once per host. For multiple hosts, set NODE_RANK (or RANK) to the zero-based host index."
    echo "Pass the same unused shared directory after BRIDGE_SHA or set NEW_RUN on every host."
    echo "Multi-host runs without a directory use a shared RUN_TIME or synchronize via MASTER_ADDR and MASTER_PORT."
    echo "If the default SDK uses another nvcc, node 0 rebuilds it in NEW_RUN/shared15. --base requires an exact match."
}
fail() { echo "$*" >&2; exit 2; }
gpus=4 nodes=${NNODES:-1} rank=${NODE_RANK:-${RANK:-0}} dry=false
base=results/gb200-pause-01 auto_sdk=1
mb=0
args=()
while (( $# )); do
    case "$1" in
        --mbarrier) mb=1 ;;
        --gpu) gpus=${2:?}; shift ;;
        --nnode) nodes=${2:?}; shift ;;
        --base) base=${2:?}; auto_sdk=0; shift ;;
        --dry-run) dry=true ;;
        -h|--help) usage; exit 0 ;;
        -*) fail "Unknown option $1" ;;
        *) args+=("$1") ;;
    esac
    shift
done
[[ $gpus =~ ^(2|4|8|16|32|64)$ && $nodes =~ ^[1-9][0-9]?$ && $rank =~ ^(0|[1-9][0-9]?)$ ]] &&
    (( gpus % nodes == 0 && rank < nodes )) || fail "Invalid --gpu, --nnode or NODE_RANK"
if (( mb )); then
    [[ $gpus == 4 && $nodes == 1 && $rank == 0 && ${#args[@]} == 0 ]] || fail "mbarrier requires a single 4-GPU node and default output"
    if "$dry"; then export DRY_RUN=1; fi
    if (( !auto_sdk )); then export NCCL_HOME="$base/sdk/build-bitmap-probe"; fi
    exec bash "$here/../../05-desgin-scenario/run.sh" 01-bitmap --mbarrier
fi
local_gpus=$((gpus/nodes))
(( local_gpus <= 8 )) || fail "Set --nnode for the number of allocated hosts"
if (( ${#args[@]} == 0 )); then args=("$(git -C "$root" rev-parse HEAD)"); fi
(( ${#args[@]} <= 2 )) || { usage >&2; exit 2; }
[[ ${args[0]:-} =~ ^[0-9a-f]{40}$ ]] ||
    fail 'Pass the full BRIDGE_SHA as the first argument, e.g. bash gb200.sh "$(git rev-parse HEAD)" ...'
export EXPECTED_BRIDGE_SHA=${args[0]} BITMAP_GPUS=$gpus BITMAP_NODES=$nodes BITMAP_NODE=$rank
if (( nodes > 1 )) && [[ -z ${NODE_RANK:-${RANK:-}} ]]; then
    $dry || fail "Set NODE_RANK (or RANK) to a different host index on each node (0..$((nodes-1)))"
    echo "Dry run assumes node 0. Set NODE_RANK (or RANK) on each host for a real launch." >&2
fi
run=${args[1]-${NEW_RUN:-}}
if (( ${#args[@]} == 2 )) && [[ -z $run ]]; then fail "NEW_RUN must not be empty"; fi
if ! $dry; then
    [[ $(git -C "$root" rev-parse HEAD) == "$EXPECTED_BRIDGE_SHA" ]] || fail "Bridge SHA mismatch"
fi
if [[ -z $run ]]; then
    # Never use independent host clocks for the directory containing the barriers.
    if (( nodes == 1 )); then
        stamp=$(date +%Y%m%d-%H%M%S)
    elif [[ -n ${RUN_TIME:-} ]]; then
        stamp=$RUN_TIME
    elif $dry; then
        stamp='<shared-timestamp>'
        echo "Dry run skips synchronization. Supply NEW_RUN or set MASTER_ADDR and MASTER_PORT for a real launch." >&2
    else
        [[ -n ${MASTER_ADDR:-} && -n ${MASTER_PORT:-} ]] ||
            fail "Set NEW_RUN to the same fresh shared path on every node or set MASTER_ADDR and MASTER_PORT"
        source "$root/scripts/scale-down/common/gloo_socket_ifname.sh"
        source "$root/scripts/scale-down/common/run_timestamp_and_logs.sh"
        export NNODES=$nodes NODE_RANK=$rank
        resolve_gloo_socket_ifname "$nodes"
        resolve_run_time false >/dev/null
        stamp=$RUN_TIME
    fi
    run=results/scale-down/05-design/01-bitmap/gb200-dp$gpus-$stamp
fi
echo "GB200 GPUs=$gpus nodes=$nodes GPU/node=$local_gpus node=$rank ranks=$((rank*local_gpus))..$(((rank+1)*local_gpus-1))"
echo "Bridge SHA=$EXPECTED_BRIDGE_SHA"
echo "rank 0 publisher, run=$run base=$base"
python3 -B "$here/matrix.py" "$gpus"
$dry && exit 0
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
    BITMAP_AUTO_SDK=$auto_sdk bash "$here/common.sh" gb200 build "$base" "$run" || rc=$?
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
