#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
src=$(cd "${1:?NCCL source directory required}" && pwd -P)
dest=${2:?Output tar.gz required}
[[ ! -e $dest && $(git -C "$src" rev-parse 'v2.32.3-1^{commit}') == 12df1a11afad322be5a204a2db890161cbf8131d ]]
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
p="$tmp/gb200-bitmap"
mkdir -p "$p/install/patches"
cp -L "$here"/{README.md,gb200.config,gb200.sh,latency.cu,response.py,t50.py,analyze.py} "$root/LICENSE" "$p/"
name=nccl-2.32.3-persistent-multimem-ag-rs-search
cp "$root/install/check-persistent-search.cu" "$root/install/install-$name.sh" "$p/install/"
cp "$root/install/patches/$name.patch" "$p/install/patches/"
git -C "$src" bundle create "$p/nccl.bundle" refs/tags/v2.32.3-1
(
    cd "$p"
    if command -v sha256sum >/dev/null; then hash=(sha256sum); else hash=(shasum -a 256); fi
    "${hash[@]}" README.md gb200* latency.cu *.py install/*.sh install/*.cu install/patches/*.patch nccl.bundle LICENSE > SHA256SUMS
)
COPYFILE_DISABLE=1 tar czf "$dest" -C "$tmp" gb200-bitmap
