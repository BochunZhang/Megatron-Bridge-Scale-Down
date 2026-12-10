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

tag=v2.32.3-1
tag_commit=12df1a11afad322be5a204a2db890161cbf8131d
suffix=-multimem-ag-rs
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
patch="${script_dir}/patches/nccl-2.32.3${suffix}.patch"
dest="${repo_root}/nccl/nccl-2.32.3${suffix}"
arch=sm_100
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
jobs="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 16)"
check_only=false

die() { echo "ERROR: $*" >&2; exit 1; }

usage() {
    cat <<'USAGE'
Build NCCL 2.32.3-multimem-ag-rs from v2.32.3-1.

Usage: install-nccl-2.32.3-multimem-ag-rs.sh [options]
  --arch ARCH       GPU target, sm_100 (default) or sm_90
  --dest DIR        NCCL checkout (default: nccl/nccl-2.32.3-multimem-ag-rs)
  --cuda-home DIR   CUDA toolkit (default: CUDA_HOME or /usr/local/cuda)
  --jobs N          Parallel make jobs (default: CPU affinity count)
  --check-only      Verify the patch and an existing build
  -h, --help        Show this help

The outputs are under build/ for sm_100 and build-sm_90/ for sm_90.
Select both kernels with
  NCCL_SYM_KERNEL='allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
on a communicator with NVLS and symmetric windows. Set the same values
on every rank. Each kernel has independent runtime controls.

  NCCL_SYM_AG_STMC_PAUSE_CYCLES   AG pause in SM cycles after a full warp tile
  NCCL_SYM_RS_LDMC_PAUSE_CYCLES   RS pause in SM cycles after a full warp tile
  NCCL_SYM_AG_STMC_CHANNELS      AG channel count (one CTA per channel)
  NCCL_SYM_RS_LDMC_CHANNELS      RS channel count (one CTA per channel)

The pause defaults to 0 (off) and applies after each full 4 KiB warp tile.
A channel count of 0 keeps the usual tuning, including any NCCL_SYM_CTAS.
Values 1 through 64 override those bounds and require at least one 1 KiB
work cell per channel. A launch with too few cells returns an error.
USAGE
}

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
[[ -x "${cuda_home}/bin/nvcc" ]] || die "nvcc not found under ${cuda_home}; pass --cuda-home"
cuda_home="$(cd -- "$cuda_home" && pwd -P)"

if [[ ! -e "$dest" ]] && ! $check_only; then
    echo "=== Cloning NCCL ${tag} into ${dest}"
    mkdir -p -- "$(dirname -- "$dest")"
    git clone --depth 1 --branch "$tag" https://github.com/NVIDIA/nccl.git "$dest"
fi
[[ -e "${dest}/.git" ]] || die "${dest} is not an NCCL git checkout"
dest="$(cd -- "$dest" && pwd -P)"
[[ "$(git -C "$dest" rev-parse HEAD)" == "$tag_commit" ]] || die "${dest} must be at ${tag} (${tag_commit})"

if git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    echo "=== ${patch##*/} is already applied"
elif $check_only; then
    die "${dest} does not carry ${patch##*/}; run without --check-only"
else
    git -C "$dest" apply "$patch" || die "patch does not apply; use --dest for a stock ${tag} checkout"
    echo "=== Applied ${patch##*/}"
fi

args=(--arch "$arch" --dest "$dest" --cuda-home "$cuda_home" --jobs "$jobs")
if $check_only; then
    args+=(--check-only)
fi
"${script_dir}/install-nccl-2.32.3.sh" "${args[@]}"

build_dir="${dest}/${build_name}"
lib="${build_dir}/lib/libnccl.so.2"
grep -Fqx "#define NCCL_SUFFIX \"${suffix}\"" "${build_dir}/include/nccl.h" \
    || die "nccl.h has the wrong NCCL_SUFFIX; rebuild without --check-only"
grep -aqF "NCCL version 2.32.3${suffix}+cuda" "$lib" \
    || die "libnccl.so.2 lacks the ${suffix} version banner; rebuild without --check-only"
for knob in NCCL_SYM_AG_STMC_PAUSE_CYCLES NCCL_SYM_RS_LDMC_PAUSE_CYCLES \
    NCCL_SYM_AG_STMC_CHANNELS NCCL_SYM_RS_LDMC_CHANNELS; do
    grep -aqF "$knob" "$lib" || die "${knob} is missing from ${lib}"
done
echo "=== NCCL 2.32.3${suffix} ready: ${lib}"
