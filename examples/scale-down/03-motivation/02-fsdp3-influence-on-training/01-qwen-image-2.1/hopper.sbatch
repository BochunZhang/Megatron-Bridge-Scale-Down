#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a fresh job directory with clean bridge/ and mcore/ checkouts,
# sources.txt (repo branch SHA) and sdk.sha256 (persistent NCCL header and library).
# Export NCCL_PREFIX and SCALE_DOWN_ENV_NAME. Pass the stack env.sh as $1.
# Run "build" on CPU before submitting "profile DP CTAS [precision|qwen27b]" on H800.
set -eo pipefail
umask 077
job=$PWD
unset LD_PRELOAD NCCL_ALGO NCCL_PROTO NCCL_SYM_KERNEL NCCL_SYM_CTAS CUDA_LAUNCH_BLOCKING
prefix=$(realpath "${NCCL_PREFIX:?}")
source "$1"
set -u
while read -r repo branch sha; do
    echo "$repo $branch $sha"
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    test -z "$(git -C "$repo" status --porcelain)"
done < sources.txt
if [[ $2 == build && ! -e sdk.sha256 ]]; then
    cp "${SDK_MANIFEST:?}" sdk.sha256
fi
sha256sum -c sdk.sha256
grep -aqF '2.32.3-persistent-multimem-ag-rs-v4-wait+cuda' "$prefix/lib/libnccl.so.2"
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
test -r "$prefix/include/nccl.h" && test -r "$prefix/lib/libnccl.so" || exit 1
# MCore load_inline compiles a C++ source including nccl.h and links -lnccl.
export CPATH="$prefix/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID MAX_JOBS=8
test "$(realpath "$job/mcore/megatron/core")" = "$job/mcore/megatron/core"
cd "$job/bridge"
core="$MEGATRON_LM_DIR/megatron/core"
allocator() {
    local phase=$1
    LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PY' 2>&1 | tee "$job/$phase-allocator.log"
import os
from pathlib import Path
from megatron.core import nccl_allocator

assert Path(nccl_allocator.__file__).resolve().is_relative_to(Path(os.environ["MEGATRON_LM_DIR"]))
nccl_allocator.init()
sdk = Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve()
libs = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libnccl.so" in line}
assert libs == {sdk}, libs
PY
}
if [[ $2 == build ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys, sysconfig; sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    allocator build
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    allocator reuse
    sha256sum -c "$job/extensions.sha256"

    grep -F 'ninja: no work to do.' "$job/reuse-allocator.log"
    sha256sum -c "$job/sdk.sha256"
    exit 0
fi
[[ $2 == profile ]] || exit 2
dp=$3
export NCCL_SYM_CTAS=$4
sha256sum -c "$job/extensions.sha256"
trap 'sha256sum -c "$job/extensions.sha256" "$job/sdk.sha256" || exit 1' EXIT
allocator preflight
grep -F 'ninja: no work to do.' "$job/preflight-allocator.log"
sha256sum -c "$job/extensions.sha256" "$job/sdk.sha256"
out="$job/run-$SLURM_JOB_ID"
mkdir "$out"
cp "$job"/{sources.txt,sdk.sha256,extensions.sha256} "$out/"
echo "dp=$dp cta_each=$4 nvlink_hz=20000" | tee "$out/settings.txt"
"$NSYS_BIN" --version
uv run --no-sync python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

for name, root in [("megatron.bridge", "bridge/src"), ("megatron.core", "mcore")]:
    path = Path(find_spec(name).origin).resolve()
    if not path.is_relative_to((Path.cwd().parent / root).resolve()):
        raise RuntimeError(path)
PY
nvidia-smi -q > "$out/inventory.txt"
export RESULTS_ROOT="$out"
base=examples/scale-down/03-motivation/02-fsdp3-influence-on-training
image=true
case ${5:-legacy} in
    tune)
        # Extra AG-only candidates, independent of the historical launch presets.
        # Text accepts cycles. Image accepts resolution:cycles per candidate.
        family=${6:?Expected precision or qwen27b}
        cta=$4
        shift 6
        expected=$#
        (( expected > 0 )) || exit 2
        printf '%s\n' "$family" "$@" > "$out/candidates.txt"
        if [[ $family == qwen27b ]]; then
            image=false
            for point in "$@"; do [[ $point =~ ^[1-9][0-9]*$ ]] || exit 2; done
            periods=$(IFS=,; echo "$*")
            bash "$base/02-qwen-27b/run_h800_pause.sh" --gpu "$dp" --cta "$cta" --ag-pause-cycles "$periods"
        else
            for point in "$@"; do
                [[ $point =~ ^(512|768|1024):[1-9][0-9]*$ ]] || exit 2
                bash "$base/01-qwen-image-2.1/run_h800.sh" --gpu "$dp" --cta "$cta" --precision "$family" \
                    --resolution "${point%:*}" --ag-pause-cycles "${point#*:}"
            done
        fi
        ;;
    qwen27b)
        image=false
        expected=5
        bash "$base/02-qwen-27b/run_h800.sh" --gpu "$dp" --cta "$4"
        ;;
    legacy)
        expected=9
        bash "$base/01-qwen-image-2.1/run_h800.sh" --gpu "$dp" --cta "$4"
        ;;
    bf16|fp8-linear|fp8-linear-fp8-dpa)
        expected=12
        bash "$base/01-qwen-image-2.1/run_h800.sh" --gpu "$dp" --cta "$4" --precision "$5" --include-no-overlap
        ;;
    *) exit 2 ;;
esac
find "$out" -name '*-simplify' -prune -o -name '*.nsys-rep' -size +0c -print > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq "$expected"
while read -r report; do
    dir=$(dirname "$report")
    grep -q 'v4-wait+cuda' "$dir/train.log"
    grep -q 'Capture CUDA graph for training' "$dir/train.log"
    grep -Eq 'cuda_graph_impl: .?full_iteration' "$dir/config.yaml"
    grep -Eq 'fsdp3_strong_sync: true' "$dir/config.yaml"
    if [[ $dir == */no-overlap-* ]]; then
        grep -q 'fsdp3_no_overlap: true' "$dir/config.yaml"
        grep -q 'fsdp3_launch_comm_first: false' "$dir/config.yaml"
    else
        if [[ $image == true ]]; then
            grep -q 'fsdp3_add_after_compute: true' "$dir/config.yaml"
        fi
        grep -q 'fsdp3_launch_comm_first: true' "$dir/config.yaml"
    fi
done < "$out/reports.txt"
