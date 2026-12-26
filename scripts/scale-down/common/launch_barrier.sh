# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# scale_down_barrier DIR NODE_RANK NNODES STATUS TIMEOUT_SECONDS PLAN [LABEL]
# Each phase of a run needs a fresh directory on the shared results filesystem.
# Publish complete records by rename. A hard link selects exactly one immutable
# decision, even when a peer times out just as node 0 releases the group.
scale_down_barrier() {
    local dir=$1 rank=$2 nodes=$3 status=$4 timeout=$5 plan=$6 label=${7:-Benchmark}
    local deadline=$((SECONDS + timeout)) peer record decision=ready
    local mine="$dir/node$rank"
    if (( rank == 0 )); then
        mkdir -p "${dir%/*}" || return 1
        mkdir "$dir" || { echo "Refusing to reuse $dir" >&2; return 1; }
    else
        while [[ ! -d $dir ]]; do
            if (( SECONDS >= deadline )); then
                echo "Timed out waiting for node0 to create $dir" >&2
                return 1
            fi
            sleep 1
        done
    fi
    mkdir "$mine" || { echo "Duplicate or stale node$rank in $dir" >&2; return 1; }
    printf '%s %s\n' "$status" "$plan" > "$mine/tmp" || return 1
    mv "$mine/tmp" "$mine/status" || return 1
    echo "$label sync: node$rank status=$status waiting in $dir"
    if (( rank == 0 )); then
        for ((peer=0; peer<nodes; peer++)); do
            while [[ ! -f $dir/node$peer/status ]]; do
                [[ ! -f $dir/decision ]] || break 2
                if (( SECONDS >= deadline )); then
                    decision="timeout waiting for node$peer"
                    break 2
                fi
                sleep 1
            done
            if ! IFS= read -r record < "$dir/node$peer/status" || [[ $record != "0 $plan" ]]; then
                echo "$label node$peer reported ${record:-unknown}, expected 0 $plan" >&2
                decision="failure or schedule mismatch on node$peer"
            fi
        done
    else
        while [[ ! -f $dir/decision ]] && (( SECONDS < deadline )); do
            sleep 1
        done
        decision="node$rank timed out waiting for node0"
    fi
    if [[ ! -f $dir/decision ]]; then
        printf '%s\n' "$decision" > "$mine/vote" || return 1
        ln "$mine/vote" "$dir/decision" 2>/dev/null || [[ -f $dir/decision ]] || {
            echo "Cannot publish decision in $dir; check shared filesystem hard links" >&2
            return 1
        }
    fi
    IFS= read -r decision < "$dir/decision" || return 1
    if [[ $decision != ready ]]; then
        echo "$label group stopped in $dir: $decision" >&2
        return 1
    fi
}
