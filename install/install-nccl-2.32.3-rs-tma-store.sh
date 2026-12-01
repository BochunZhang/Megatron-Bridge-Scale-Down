#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

usage() {
    cat <<'USAGE'
Build NCCL 2.32.3-rs-tma-store from v2.32.3-1. ReduceScatter_LDMC stages
its aligned output in warp-private shared memory for TMA stores.

Usage: install-nccl-2.32.3-rs-tma-store.sh [options]
  --arch sm_100|sm_90  GPU target (default: sm_100)
  --dest DIR           NCCL checkout (default: nccl/nccl-2.32.3-rs-tma-store under the repo)
  --cuda-home DIR      CUDA toolkit with nvcc and cuobjdump (default: CUDA_HOME or /usr/local/cuda)
  --jobs N             Parallel make jobs (default: CPU affinity count)
  --check-only         Verify the patch and an existing build
  -h, --help           Show this help

The outputs are under build/ for sm_100 and build-sm_90/ for sm_90.
On an NVLS communicator with symmetric windows, select this path with
NCCL_SYM_KERNEL=reducescatter:ReduceScatter_LDMC.
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

tag=v2.32.3-1
commit=12df1a11afad322be5a204a2db890161cbf8131d
suffix=-rs-tma-store
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
patch="${script_dir}/patches/nccl-2.32.3${suffix}.patch"
dest="${repo_root}/nccl/nccl-2.32.3${suffix}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
jobs="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)"
arch=sm_100
check_only=false

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --check-only) check_only=true; shift ;;
        --arch|--dest|--cuda-home|--jobs)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --arch) arch="$2" ;;
                --dest) dest="$2" ;;
                --cuda-home) cuda_home="$2" ;;
                --jobs) jobs="$2" ;;
            esac
            shift 2 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

case "$arch" in
    sm_100) build_name=build ;;
    sm_90) build_name=build-sm_90 ;;
    *) die "--arch must be sm_100 or sm_90" ;;
esac
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer"
[[ -f "$patch" ]] || die "patch not found: ${patch}"
[[ -x "${cuda_home}/bin/nvcc" && -x "${cuda_home}/bin/cuobjdump" ]] \
    || die "set --cuda-home to a CUDA toolkit with nvcc and cuobjdump"
cuda_home="$(cd -- "$cuda_home" && pwd -P)"

if [[ ! -e "$dest" ]] && ! $check_only; then
    echo "=== Cloning NCCL ${tag} into ${dest}"
    mkdir -p -- "$(dirname -- "$dest")"
    git clone --depth 1 --branch "$tag" https://github.com/NVIDIA/nccl.git "$dest"
fi
[[ -e "${dest}/.git" ]] || die "${dest} is not an NCCL git checkout"
dest="$(cd -- "$dest" && pwd -P)"
[[ "$(git -C "$dest" rev-parse HEAD)" == "$commit" ]] || die "${dest} must be at ${tag} (${commit})"

if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    echo "=== ${patch##*/} is already applied"
elif $check_only; then
    die "${dest} does not carry ${patch##*/}; run without --check-only"
else
    git -C "$dest" apply "$patch" || die "patch does not apply; use --dest for a stock ${tag} checkout"
    echo "=== Applied ${patch##*/}"
fi

build_dir="${dest}/${build_name}"
build_log="${dest}/${build_name}.log"
lib="${build_dir}/lib/libnccl.so"
if ! $check_only; then
    echo "=== Building NCCL 2.32.3${suffix} for ${arch} (make -j${jobs})"
    if ! make -C "$dest" -j"$jobs" src.build CUDA_HOME="$cuda_home" BUILDDIR="$build_dir" \
        NVCC_GENCODE="-gencode=arch=compute_${arch#sm_},code=${arch}" >"$build_log" 2>&1; then
        tail -n 40 "$build_log" >&2
        die "build failed; full log in ${build_log}"
    fi
fi

[[ -f "$lib" ]] || die "library not found: ${lib}"
grep -Fqx "#define NCCL_SUFFIX \"${suffix}\"" "${build_dir}/include/nccl.h" \
    || die "nccl.h has the wrong NCCL_SUFFIX; rebuild without --check-only"
grep -aqF "NCCL version 2.32.3${suffix}+cuda" "$lib" \
    || die "libnccl.so lacks the ${suffix} version banner; rebuild without --check-only"

# cuobjdump's function filter takes the mangled name of the generated kernel.
arg_type=ncclSymkDevWorkArgs4K
for variant in sum_bf16 sum_bf16_profile sum_f32 sum_f32_profile; do
    kernel="ncclSymkDevKernel_ReduceScatter_LDMC_${variant}"
    symbol="_Z${#kernel}${kernel}${#arg_type}${arg_type}"
    if ! sass="$("${cuda_home}/bin/cuobjdump" --dump-sass --gpu-architecture "$arch" --function "$symbol" "$lib" 2>&1)"; then
        echo "$sass" >&2
        die "could not disassemble ${arch} ${kernel}"
    fi
    grep -qE '[[:space:]]UBLKCP\.G\.S[[:space:]]' <<<"$sass" \
        || die "${arch} ${kernel} has no shared-to-global bulk copy"
    echo "  [ok] ${arch} ${kernel} has UBLKCP.G.S"
done
echo "=== NCCL 2.32.3${suffix} ready: NCCL_HOME=${build_dir}"
