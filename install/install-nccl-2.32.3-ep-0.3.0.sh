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

ep_tag=nccl-extensions-v0.2.0
ep_commit=e5789801527d5d8b68ac8c068e769c13857db887
ep_repo=https://github.com/NVIDIA/nccl-extensions.git
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
dest="${repo_root}/nccl/${ep_tag}"
nccl_home="${NCCL_HOME:-}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
jobs="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)"
arch=sm_100

usage() {
    cat <<'USAGE'
Build NCCL EP v0.3.0 against an existing NCCL 2.32.3 build.

Usage: install-nccl-2.32.3-ep-0.3.0.sh [options]
  --nccl-home DIR     NCCL build with headers and lib/libnccl.so
                      (default: NCCL_HOME or nccl/nccl-2.32.3/build under the repo)
  --arch sm_100|sm_90  GPU target (default: sm_100, sm_90 uses build-sm_90)
  --dest DIR          Extensions checkout (default: nccl/nccl-extensions-v0.2.0 under the repo)
  --cuda-home DIR     CUDA toolkit (default: CUDA_HOME or /usr/local/cuda)
  --jobs N            Parallel make jobs (default: CPU affinity count)
  -h, --help          Show this help

Each successful build has its own directory with the library and JIT headers.
Use the printed NCCL_EP_HOME export to select this build at runtime.
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --arch|--nccl-home|--dest|--cuda-home|--jobs)
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --arch) arch="$2" ;;
                --nccl-home) nccl_home="$2" ;;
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

nccl_home="${nccl_home:-${repo_root}/nccl/nccl-2.32.3/${build_name}}"
[[ -f "${nccl_home}/include/nccl.h" && -f "${nccl_home}/include/nccl_device.h" &&
   -f "${nccl_home}/lib/libnccl.so" ]] || die "set --nccl-home to a built NCCL 2.32.3 prefix: ${nccl_home}"
grep -Eq '^#define[[:space:]]+NCCL_VERSION_CODE[[:space:]]+23203([[:space:]]|$)' "${nccl_home}/include/nccl.h" \
    || die "expected NCCL 2.32.3 headers under ${nccl_home}/include"
nccl_home="$(cd -- "$nccl_home" && pwd -P)"
[[ -x "${cuda_home}/bin/nvcc" ]] || die "nvcc not found under ${cuda_home}; pass --cuda-home"
cuda_home="$(cd -- "$cuda_home" && pwd -P)"

if [[ ! -e "$dest" && ! -L "$dest" ]]; then
    echo "=== Cloning ${ep_tag} into ${dest}"
    mkdir -p -- "$(dirname -- "$dest")"
    git clone --depth 1 --branch "$ep_tag" "$ep_repo" "$dest"
fi
[[ -f "${dest}/nccl_ep/Makefile" && -e "${dest}/.git" ]] || die "${dest} is not an NCCL Extensions checkout"
dest="$(cd -- "$dest" && pwd -P)"
[[ "$(git -C "$dest" rev-parse HEAD)" == "$ep_commit" ]] || die "${dest} must be at ${ep_tag} (${ep_commit})"
git -C "$dest" diff --quiet HEAD -- nccl_ep makefiles || die "build sources in ${dest} have local changes; use a fresh --dest"

# Keep the prefix at its build location. EP embeds its JIT header path at compile time.
build_root="${dest}/${build_name}"
mkdir -p -- "$build_root"
build_dir="$(mktemp -d "${build_root}/nccl-2.32.3.XXXXXX")"
trap 'rm -rf -- "$build_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Building NCCL EP v0.3.0 for ${arch} against ${nccl_home}"
make -C "${dest}/nccl_ep" -j"$jobs" lib \
    NCCL_HOME="$nccl_home" CUDA_HOME="$cuda_home" BUILDDIR="$build_dir" \
    NVCC_GENCODE="-gencode=arch=compute_${arch#sm_},code=${arch}"

ep_lib="${build_dir}/lib/libnccl_ep.so.0.3.0"
[[ -s "$ep_lib" && "${build_dir}/lib/libnccl_ep.so" -ef "$ep_lib" ]] \
    || die "build did not produce libnccl_ep.so.0.3.0 and its linker symlink"
[[ -f "${build_dir}/include/nccl_ep.h" && -f "${build_dir}/include/nccl_ep/device/ht_ep.cuh" ]] \
    || die "build did not stage the EP API and HT JIT headers"

trap - EXIT INT TERM
printf '=== NCCL EP v0.3.0 ready at %s\nexport NCCL_EP_HOME=%q\n' "$ep_lib" "$build_dir"
