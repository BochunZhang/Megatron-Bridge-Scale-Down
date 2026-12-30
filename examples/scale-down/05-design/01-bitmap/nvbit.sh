#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build in a fresh output directory. No NVBit binaries are vendored.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
arch=$(uname -m)
case "$arch" in
    aarch64) digest=c8d2459f060540107425b54c8f9293c89110fa5f191ec5ecb2b604b2b9590e98; asset=764972103 ;;
    x86_64) digest=fa2728c8921fdcb8e761fd62b2173a2492b47da3605f9ab9510e006772e48eee; asset=764972218 ;;
    *) exit 2 ;;
esac
version=1.8.2
url="https://github.com/NVlabs/NVBit/releases/download/v$version/nvbit-Linux-$arch-$version.tar.bz2"
if [[ -n ${NVBIT_ARCHIVE:-} ]]; then
    cp "$NVBIT_ARCHIVE" nvbit.tar.bz2
else
    curl -fsSL --connect-timeout 15 --max-time 90 --retry 1 "$url" -o nvbit.tar.bz2 ||
        curl -fsSL --max-time 90 -H "Accept: application/octet-stream" \
            "https://api.github.com/repos/NVlabs/NVBit/releases/assets/$asset" -o nvbit.tar.bz2
fi
echo "$digest  nvbit.tar.bz2" | sha256sum -c -
echo "$digest  $url" > nvbit.txt
tar xjf nvbit.tar.bz2
core="$PWD/nvbit_release_$arch/core"
flags=(-std=c++17 "-arch=$1" -O3 -D_FORCE_INLINES -I"$core" -Xcompiler -fPIC)
nvcc "${flags[@]}" -c -Xptxas -astoolspatch --keep-device-functions "$here/inject.cu" -o inject.o
nvcc "${flags[@]}" -dc -Xptxas -cloning=no "$here/tool.cu" -o tool.o
nvcc "-arch=$1" -shared -Xcompiler -fPIC tool.o inject.o -L"$core" -lnvbit \
    -L"$CUDA_HOME/lib64/stubs" -lcuda -lcudart_static -lpthread -ldl -lrt -o pause.so
nm -D pause.so | grep -E ' (registerPauseEdges|nvbit_at_cuda_event)$' > tool-symbols.txt
test "$(wc -l <tool-symbols.txt)" -eq 2
cuobjdump --dump-sass inject.o > inject.sass
grep -F 'STG' inject.sass
