#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Separate tree for the single-collective STMC/LDMC launch experiment.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pin=12df1a11afad322be5a204a2db890161cbf8131d
name=nccl-2.32.3-sym-cta-warp
patch="$here/patches/$name.patch"
dest="$here/../nccl/$name"
arch=sm_100
args=(--arch sm_100)
check=false
patch_only=false

die() { echo "ERROR: $*" >&2; exit 1; }
while (( $# )); do
    case "$1" in
        -h|--help)
            echo "Usage: $0 [--arch sm_100] [--dest DIR] [--cuda-home DIR] [--jobs N] [--check-only | --patch-only]"
            exit 0 ;;
        --dest) dest=$2; shift 2 ;;
        --arch) arch=$2; shift 2 ;;
        --cuda-home|--jobs) args+=("$1" "$2"); shift 2 ;;
        --check-only) check=true; args+=("$1"); shift ;;
        --patch-only) patch_only=true; shift ;;
        *) die "Unknown option $1" ;;
    esac
done
[[ $arch == sm_100 ]] || die "Expected GB200 (--arch sm_100)"
if $check && $patch_only; then die "Choose one verification mode"; fi
if [[ ! -e $dest ]] && ! $check; then
    mkdir -p "$(dirname "$dest")"
    git clone --depth 1 --branch v2.32.3-1 https://github.com/NVIDIA/nccl.git "$dest"
fi
dest=$(cd "$dest" && pwd -P)
[[ $(git -C "$dest" rev-parse HEAD) == "$pin" ]] || die "Expected v2.32.3-1 at $pin"
if ! git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    $check && die "Missing $name patch"
    git -C "$dest" diff --quiet HEAD || die "Use a clean dedicated v2.32.3-1 checkout"
    git -C "$dest" apply --check "$patch"
    git -C "$dest" apply "$patch"
fi
# Compare the entire tracked source against HEAD + exactly this patch.
index_dir=$(mktemp -d)
trap 'rm -f "$index_dir/index"; rmdir "$index_dir"' EXIT
(
    export GIT_INDEX_FILE="$index_dir/index"
    git -C "$dest" read-tree HEAD
    git -C "$dest" apply --cached "$patch"
    git -C "$dest" diff --quiet || die "NCCL source differs from $pin + $name.patch"
)
echo "Verified $name on $pin"
if $patch_only; then exit 0; fi
"$here/install-nccl-2.32.3.sh" --dest "$dest" "${args[@]}"
lib="$dest/build/lib/libnccl.so"
grep -Fqx '#define NCCL_SUFFIX "-sym-cta-warp"' "$dest/build/include/nccl.h" || die "Wrong header"
grep -aqF 'NCCL version 2.32.3-sym-cta-warp+cuda' "$lib" || die "Wrong library"
exports=$(nm -D --defined-only "$lib")
grep -qw ncclSymkSweepCapture <<<"$exports" || die "Missing sweep API"
if grep -q ncclMultimemPlan <<<"$exports"; then die "Unexpected persistent Plan API"; fi
echo "NCCL_SWEEP_LIB=$dest/build/lib/libnccl.so.2"
