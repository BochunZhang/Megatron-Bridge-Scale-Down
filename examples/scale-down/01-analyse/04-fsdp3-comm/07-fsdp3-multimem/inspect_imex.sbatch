#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run from the job directory with a clean bridge checkout and repo/branch/SHA in sources.txt.
set -euo pipefail
read -r repo branch sha < sources.txt
echo "$repo $branch $sha"
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
test -z "$(git -C "$repo" status --porcelain)"

inspect() {
    printf '\n$'
    printf ' %q' "$@"
    printf '\n'
    "$@" 2>&1 || echo "exit=$?"
}

echo "node=$(hostname) job=$SLURM_JOB_ID step=${SLURM_STEP_ID:-batch}"
inspect nvidia-smi --query-gpu=index,name,driver_version --format=csv
inspect grep -i imex /proc/devices
inspect grep -i imex /proc/driver/nvidia/params
inspect id
inspect stat -c '%A %a %U:%G %n' /dev
inspect test -w /dev
inspect test -x /dev
inspect grep -E '^(Cap(Inh|Prm|Eff|Bnd|Amb)|NoNewPrivs):' /proc/self/status
# Linux CAP_MKNOD is capability 27. A bounding-set bit alone grants no access.
while read -r field mask rest; do
    case "$field" in
        CapEff:|CapPrm:|CapBnd:)
            echo "${field} CAP_MKNOD=$(( (16#$mask >> 27) & 1 ))" ;;
    esac
done < /proc/self/status
if command -v capsh >/dev/null; then inspect capsh --print; fi
if command -v getfacl >/dev/null; then inspect getfacl -p /dev; fi
inspect ls -ld /dev/nvidia-caps-imex-channels
inspect ls -la /dev/nvidia-caps-imex-channels/
inspect cat /proc/self/cgroup
inspect stat -fc %T /sys/fs/cgroup
inspect findmnt -no TARGET,SOURCE,FSTYPE,OPTIONS /dev
for id in self 1; do
    inspect readlink -v "/proc/$id/ns/mnt"
    inspect readlink -v "/proc/$id/ns/pid"
    inspect awk '$5=="/dev" || $5 ~ /imex/' "/proc/$id/mountinfo"
done
# A v1 devices controller exposes a readable allowlist. v2 does not.
group=$(awk -F: '$2 ~ /(^|,)devices(,|$)/ {print $3}' /proc/self/cgroup)
if [[ -n "$group" ]]; then
    inspect cat "/sys/fs/cgroup/devices$group/devices.list"
fi
if [[ ${1:-batch} == batch ]]; then
    scontrol show config | grep -Ei '^(TaskPlugin |ProctrackType|JobContainerType|CgroupPlugin|ConstrainDevices|NamespaceType)' || true
    srun -N1 -n1 bash "$repo/$(cat script.path)" step
fi
