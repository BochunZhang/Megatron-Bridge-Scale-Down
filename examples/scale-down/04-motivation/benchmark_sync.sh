# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sourced by the GB200 suites. Keep the phase visible to the EXIT trap even
# when a build, metadata check or clock lock fails before torchrun starts.
sync_phase=

prepare_launch_sync() {
    (( nodes > 1 )) || return 0
    stage=launch-sync
    source "$common/launch_barrier.sh"
    sync_timeout=${FSDP3_SYNC_TIMEOUT_SECONDS:-1800}
    [[ $sync_timeout =~ ^[1-9][0-9]*$ ]] || fail "Invalid FSDP3_SYNC_TIMEOUT_SECONDS"
    sync_plan="$MASTER_ADDR $MASTER_PORT $nodes $gpu $variant $cta_tag $scope $report_only $freq"
    sync_plan+=" $size $groups $kernels $warmup $ag $rs $1"
    sync_phase=before
}

# A node may leave resolve_run_time while node0 is still serving timestamps
# on MASTER_PORT. Only node0 can release this barrier, after its store exits.
wait_for_launch() {
    [[ $sync_phase == before ]] || return 0
    stage=launch-sync
    sync_phase=  # Do not enter the same barrier twice if it rejects the launch.
    scale_down_barrier "${out%/*}/.sync/before" "$NODE_RANK" "$nodes" 0 "$sync_timeout" "$sync_plan" || exit 1
    sync_phase=after
    echo "Benchmark sync: all $nodes nodes ready for torchrun on $MASTER_ADDR:$MASTER_PORT"
}

finish_launch() {
    local status=$?
    if $locked; then release_clocks || echo "GPU clock reset failed" >&2; fi
    if (( status != 0 )); then
        echo "Launch failed: stage=$stage rc=$status log=$log_file" >&2
    fi
    # Report setup failures to peers waiting to launch. After launch, keep a
    # fast node from reusing the port until all peers have left this run.
    if [[ -n $sync_phase ]]; then
        if ! scale_down_barrier "${out%/*}/.sync/$sync_phase" "$NODE_RANK" "$nodes" "$status" \
            "$sync_timeout" "$sync_plan" && (( status == 0 )); then
            status=1
            echo "Launch failed: stage=exit-sync rc=$status log=$log_file" >&2
        fi
    fi
    exit "$status"
}
