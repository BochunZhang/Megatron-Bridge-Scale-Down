#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run on the login node from a new job directory containing the pinned Bridge checkout.
set -euo pipefail
umask 077
job=$(pwd -P)
stack=$(realpath "${1:?shared stack}")
account=${2:?account}
branch=${3:?Bridge branch}
sha=${4:?Bridge commit}
core_branch=${5:?MCore branch}
core_sha=${6:?MCore commit}
core_url=${7:?MCore origin}
gpus=8
profile=full
if [[ $# == 8 && $8 =~ ^--(cost|baseline|flag|fence|warp|t50|t50-wide|red|unroll|flag-kernel)$ ]]; then
    gpus=4
    profile=${8#--}
elif [[ $# == 9 && $8 == --flag-kernel && $9 =~ ^(2|4|8)$ ]]; then
    gpus=$9
    profile=flag-kernel
elif (( $# != 7 )); then
    [[ $# == 9 && $8 == --smoke && $9 =~ ^(4|8)$ ]] || { echo "Expected [--smoke 4|8 | --cost | --baseline | --flag | --fence | --warp | --t50 | --t50-wide | --red | --unroll | --flag-kernel]" >&2; exit 2; }
    gpus=$9
    profile=smoke
fi
suite=examples/scale-down/05-design/nccl-persistent-search/h800-bitmap
test ! -e sources.txt
test ! -e build.id
git init -q mcore
git -C mcore remote add origin "$core_url"
git -C mcore fetch -q --depth=1 origin "refs/heads/$core_branch:refs/remotes/origin/$core_branch"
git -C mcore -c advice.detachedHead=false checkout -q --detach "$core_sha"
git init -q nccl
git -C nccl remote add origin https://github.com/NVIDIA/nccl.git
git -C nccl fetch -q --depth=1 origin refs/tags/v2.32.3-1:refs/tags/v2.32.3-1
git -C nccl checkout -q --detach 12df1a11afad322be5a204a2db890161cbf8131d
printf '%s %s %s\n' "$job/bridge" "refs/remotes/origin/$branch" "$sha" \
    "$job/mcore" "refs/remotes/origin/$core_branch" "$core_sha" \
    "$job/nccl" refs/tags/v2.32.3-1 12df1a11afad322be5a204a2db890161cbf8131d >sources.txt
while read -r dir ref pin; do
    test "$(realpath "$dir")" = "$dir"
    test "$(git -C "$dir" rev-parse HEAD)" = "$pin"
    test "$(git -C "$dir" rev-parse "$ref^{commit}")" = "$pin"
    test -z "$(git -C "$dir" status --porcelain)"
    printf '%s %s %s %s\n' "$dir" "$(git -C "$dir" remote get-url origin | sed -E 's#//[^/]*@#//#')" "$ref" "$pin"
done <sources.txt | tee repositories.txt
test ! -e mcore/megatron/core/build/nccl_allocator.so
build=$(realpath -m "$job/mcore/megatron/core/build")
test "$build" = "$job/mcore/megatron/core/build"
# Stop at each checkout root. A recursive walk of every historical source
# file saturates shared metadata servers without finding additional jobs.
find "$stack/jobs" -maxdepth 5 \
    \( -name mcore -print -prune \) -o \
    \( -name bridge -o -name .git -o -name sdk -o -name 'nccl*' -o -name 'run-*' -o -name torch-extensions \) -prune |
    while read -r dir; do realpath -m "$dir/megatron/core/build"; done >allocator-paths.txt
test "$(grep -Fxc "$build" allocator-paths.txt)" = 1
test -r "$stack/env.sh"
export SCALE_DOWN_ENV_NAME="${SCALE_DOWN_ENV_NAME:?shared Python environment name}"
test -x "$stack/megatron-bridge/.venv/$SCALE_DOWN_ENV_NAME/bin/python"
echo "$profile $gpus" >experiment.txt
sha256sum sources.txt repositories.txt experiment.txt bridge/"$suite"/h800.sbatch "$stack/env.sh" >sources.sha256
args=(-A "$account" -N1 -n1 -c8 --chdir="$job" --output="$job/slurm-%j.out" --export=ALL)
cpu=$(sbatch --parsable "${args[@]}" -J "bitmap-build-$gpus" -p cpu -t 04:00:00 "bridge/$suite/h800.sbatch" "$stack/env.sh" build)
cpu=${cpu%%;*}
[[ $cpu =~ ^[0-9]+$ ]]
echo "$cpu" >build.id
gpu_time=00:45:00
if [[ $profile == unroll ]]; then gpu_time=02:00:00; fi
gpu=$(sbatch --parsable "${args[@]}" -J "bitmap-h800-$gpus" -p normal --gpus-per-node="$gpus" -t "$gpu_time" \
    --dependency="afterok:$cpu" --kill-on-invalid-dep=yes "bridge/$suite/h800.sbatch" "$stack/env.sh" gpu)
gpu=${gpu%%;*}
[[ $gpu =~ ^[0-9]+$ ]]
echo "$gpu" >gpu.id
if [[ $profile == t50 || $profile == t50-wide || $profile == red || $profile == unroll || $profile == flag-kernel ]]; then
    post=$(sbatch --parsable "${args[@]}" -J bitmap-analysis -p cpu -t 01:00:00 \
      --dependency="afterok:$gpu" --kill-on-invalid-dep=yes "bridge/$suite/h800.sbatch" "$stack/env.sh" post)
    echo "${post%%;*}" | tee post.id
fi
echo "JOB=$job CPU=$cpu GPU=$gpu"
squeue -j "$cpu,$gpu" -o "%.12i %.14P %.25j %.8T %.10M %.12l %R"
