# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sourced by the motivation suites. Keep the phase visible to the EXIT trap even
# when a build, metadata check or clock lock fails before torchrun starts.
sync_phase=
rs_pause_position=after-stg

# Keep V4 training installs intact. Never label the old kernel as after-stg
# just because an explicit preload or a -qwen03 checkout was available.
resolve_benchmark_nccl() {
    local sdk="$root/nccl/nccl-2.32.3-persistent-multimem-ag-rs"
    case ${1:-real}:$rs_pause_position in
        real:before-stg) persistent_version=v4-wait ;;
        real:after-stg) persistent_version=v5-after-stg; sdk+="-$persistent_version" ;;
        fake:after-stg)
            persistent_version=persistent-fake-comm
            sdk="$root/nccl/nccl-2.32.3-$persistent_version"
            ;;
        fake:*) fail "Fake RS requires --rs-pause-position after-stg (after the register XOR)" ;;
        *) fail "Expected --rs-pause-position before-stg|after-stg" ;;
    esac
    local build=build
    if [[ ${2:-gb200} == h800 ]]; then build=build-sm_90; fi
    local lib="$sdk/$build/lib/libnccl.so.2"
    if [[ ${1:-real} == real && -f ${sdk}-qwen03/$build/lib/libnccl.so.2 ]]; then
        lib="${sdk}-qwen03/$build/lib/libnccl.so.2"
    fi
    if [[ $build == build-sm_90 && -n ${NCCL_PREFIX:-} ]]; then lib="${NCCL_PREFIX%/}/lib/libnccl.so.2"; fi
    export FSDP3_PERSISTENT_NCCL_LIB=${FSDP3_PERSISTENT_NCCL_LIB:-$lib}
    echo "rs_pause_position=$rs_pause_position NCCL=$persistent_version lib=$FSDP3_PERSISTENT_NCCL_LIB"
}

check_benchmark_nccl() {
    local arch=sm_100
    if [[ ${1:-gb200} == h800 ]]; then
        arch=sm_90
        local prefix=${FSDP3_PERSISTENT_NCCL_LIB%/lib/libnccl.so.2}
        [[ $prefix == */build-sm_90 && $FSDP3_PERSISTENT_NCCL_LIB == "$prefix/lib/libnccl.so.2" ]] ||
            fail "Expected a build-sm_90/lib/libnccl.so.2 for H800"
        if [[ -n ${NCCL_PREFIX:-} ]]; then
            [[ "$prefix" -ef "$NCCL_PREFIX" ]] || fail "H800 NCCL_PREFIX and FSDP3_PERSISTENT_NCCL_LIB disagree"
        fi
    fi
    local version="2.32.3-persistent-multimem-ag-rs-$persistent_version"
    local installer="install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch $arch --rs-pause-position $rs_pause_position"
    if [[ $persistent_version == persistent-fake-comm ]]; then
        version="2.32.3-$persistent_version"
        installer="install/install-nccl-$version.sh --arch $arch --host-test"
    fi
    local marker="NCCL version $version+cuda"
    if [[ ! -f $FSDP3_PERSISTENT_NCCL_LIB ]] || ! LC_ALL=C grep -aqF "$marker" "$FSDP3_PERSISTENT_NCCL_LIB"; then
        fail "Expected $persistent_version for $rs_pause_position at $FSDP3_PERSISTENT_NCCL_LIB. Check FSDP3_PERSISTENT_NCCL_LIB or run bash $installer"
    fi
}

prepare_launch_sync() {
    # V4/V5 describe the pause site. Old binaries have the same version
    # string, so record launch support separately and compare across nodes.
    local launch=legacy key
    if [[ ${comm:-} == stock ]]; then
        launch=none
    elif [[ -f $FSDP3_PERSISTENT_NCCL_LIB ]] && LC_ALL=C grep -aqF NCCL_MULTIMEM_PDL "$FSDP3_PERSISTENT_NCCL_LIB"; then
        launch=aligned
    fi
    persistent_launch_info="persistent_launch=$launch"
    for key in NCCL_MEM_SYNC_DOMAIN NCCL_MULTIMEM_CLUSTER_SPREAD NCCL_MULTIMEM_PDL \
        NCCL_MULTIMEM_SPECIALIZE NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE; do
        persistent_launch_info+=" $key=${!key:-unset}"
    done
    echo "$persistent_launch_info"
    (( nodes > 1 )) || return 0
    stage=launch-sync
    source "$common/launch_barrier.sh"
    sync_dir=${2:-"${out%/*}/.sync"}
    sync_timeout=${FSDP3_SYNC_TIMEOUT_SECONDS:-1800}
    [[ $sync_timeout =~ ^[1-9][0-9]*$ ]] || fail "Invalid FSDP3_SYNC_TIMEOUT_SECONDS"
    sync_plan="$MASTER_ADDR $MASTER_PORT $nodes $gpu $variant $cta_tag $scope $report_only $freq"
    sync_plan+=" $size $groups $kernels $warmup $ag $rs $rs_pause_position $1"
    sync_plan+=" $persistent_launch_info"
    sync_phase=before
}

# A node may leave resolve_run_time while node0 is still serving timestamps
# on MASTER_PORT. Only node0 can release this barrier, after its store exits.
wait_for_launch() {
    [[ $sync_phase == before ]] || return 0
    stage=launch-sync
    sync_phase=  # Do not enter the same barrier twice if it rejects the launch.
    scale_down_barrier "$sync_dir/before" "$NODE_RANK" "$nodes" 0 "$sync_timeout" "$sync_plan" || exit 1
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
        if ! scale_down_barrier "$sync_dir/$sync_phase" "$NODE_RANK" "$nodes" "$status" \
            "$sync_timeout" "$sync_plan" && (( status == 0 )); then
            status=1
            echo "Launch failed: stage=exit-sync rc=$status log=$log_file" >&2
        fi
    fi
    exit "$status"
}
