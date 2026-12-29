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
gpus=${8:?expected 4 or 8}
[[ $gpus =~ ^(4|8)$ && ( $# == 8 || $# == 9 ) ]]
suite=examples/scale-down/04-motivation/07-ag-rs-sync
sdk="$stack/src/nccl-2.32.3"
pin_nccl=12df1a11afad322be5a204a2db890161cbf8131d
ref_nccl=refs/tags/v2.32.3-1
fetch_nccl="$ref_nccl:$ref_nccl"
mode=sync
cpu_limit=00:45:00
gpu_limit=00:12:00
if [[ ${9:-} == --sync4 ]]; then
    mode=sync4
elif [[ ${9:-} == --paired4 && $gpus == 4 ]]; then
    mode=paired4
    cpu_limit=01:30:00
    gpu_limit=00:25:00
elif [[ ${9:-} == --native4 && $gpus == 4 ]]; then
    mode=native4
    cpu_limit=01:30:00
    gpu_limit=00:25:00
    sdk="$stack/src/nccl-2.32.2"
    pin_nccl=198400a5411c41a91f36a3be48553057bac7a97f
    # Fetch the release commit directly to match the prebuilt SDK.
    ref_nccl=FETCH_HEAD
    fetch_nccl="$pin_nccl"
elif [[ $# == 9 ]]; then
    echo "Expected --sync4 (4 or 8 GPUs), --paired4 or --native4 (4 GPUs only)" >&2
    exit 2
fi
test ! -e mcore && test ! -e nccl || exit 2
test ! -e sources.txt
test ! -e build.id
git init -q mcore
git -C mcore remote add origin "$core_url"
git -C mcore fetch -q --depth=1 origin "refs/heads/$core_branch:refs/remotes/origin/$core_branch"
git -C mcore -c advice.detachedHead=false checkout -q --detach "$core_sha"
git init -q nccl
git -C nccl remote add origin https://github.com/NVIDIA/nccl.git
git -C nccl fetch -q --depth=1 origin "$fetch_nccl"
git -C nccl checkout -q --detach "$pin_nccl"
printf '%s %s %s\n' "$job/bridge" "refs/remotes/origin/$branch" "$sha" \
    "$job/mcore" "refs/remotes/origin/$core_branch" "$core_sha" \
    "$job/nccl" "$ref_nccl" "$pin_nccl" >sources.txt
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
echo "$gpus $SCALE_DOWN_ENV_NAME $mode" >experiment.txt
test "$(git -C "$sdk" rev-parse HEAD)" = "$(git -C nccl rev-parse HEAD)"
test -z "$(git -C "$sdk" status --porcelain)"
prefix="$sdk/build-sm_90"
test -s "$prefix/lib/libnccl.so.2"
find -L "$prefix/include" -type f -print0 | sort -z | xargs -0 sha256sum >sdk.sha256
sha256sum "$prefix/lib/libnccl.so.2" >>sdk.sha256
sha256sum sources.txt repositories.txt experiment.txt sdk.sha256 bridge/"$suite"/h800.sbatch "$stack/env.sh" >sources.sha256
args=(-A "$account" -N1 -n1 -c8 --chdir="$job" --output="$job/slurm-%j.out" --export=ALL)
submit() {
    local id
    id=$(sbatch --parsable "${args[@]}" "${@:2}" "bridge/$suite/h800.sbatch" "$stack/env.sh" "$1")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]]
    echo "$id" | tee "$1.id"
}
cpu=$(submit build -J "$mode-build" -p cpu -t "$cpu_limit")
gpu=$(submit gpu -J "$mode-h800" -p normal --gpus-per-node="$gpus" -t "$gpu_limit" \
      --dependency="afterok:$cpu" --kill-on-invalid-dep=yes)
post=$(submit post -J "$mode-export" -p cpu -t 00:25:00 --dependency="afterok:$gpu" --kill-on-invalid-dep=yes)
echo "JOB=$job CPU=$cpu GPU=$gpu POST=$post"
squeue -j "$cpu,$gpu,$post" -o "%.12i %.14P %.25j %.8T %.10M %.12l %R"
