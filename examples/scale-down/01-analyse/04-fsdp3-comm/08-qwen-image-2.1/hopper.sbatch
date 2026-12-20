#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Submit from a fresh job directory with clean bridge/ and mcore/ checkouts,
# sources.txt (repo branch SHA) and sdk.sha256 (persistent NCCL header and library).
# Export NCCL_PREFIX and SCALE_DOWN_ENV_NAME. Pass the stack env.sh as $1.
# Run "build" on CPU before submitting "profile DP CTAS" on H800.
# Append AG pause cycles to profile only those values, e.g. profile 4 1 3328 3584 3840.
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
sha256sum -c sdk.sha256
export MEGATRON_LM_DIR="$job/mcore" PYTHONPATH="$job/mcore:$job/bridge/src" PYTHONDONTWRITEBYTECODE=1
export FSDP3_PERSISTENT_NCCL_LIB="$prefix/lib/libnccl.so.2"
test -r "$prefix/include/nccl.h" && test -r "$prefix/lib/libnccl.so" || exit 1
# MCore load_inline compiles a C++ source including nccl.h and links -lnccl.
export CPATH="$prefix/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=9.0 CUDA_DEVICE_ORDER=PCI_BUS_ID MAX_JOBS=8
cd "$job/bridge"
core="$MEGATRON_LM_DIR/megatron/core"
check_allocator() {
    LD_PRELOAD="$FSDP3_PERSISTENT_NCCL_LIB" uv run --no-sync python - <<'PYTHON' 2>&1 | tee "$job/$1-allocator.log"
import os
from pathlib import Path
from megatron.core import nccl_allocator

root = Path(os.environ["MEGATRON_LM_DIR"])
assert Path(nccl_allocator.__file__).resolve() == root / "megatron/core/nccl_allocator.py"
nccl_allocator.init()
libs = {Path(row.split()[-1]).resolve() for row in Path("/proc/self/maps").read_text().splitlines() if "/libnccl.so" in row}
assert libs == {Path(os.environ["FSDP3_PERSISTENT_NCCL_LIB"]).resolve()}, libs
PYTHON
}
if [[ $2 == build ]]; then
    make -C "$core/datasets" LIBEXT="$(uv run --no-sync python -c 'import sys, sysconfig; sys.stdout.write(sysconfig.get_config_var("EXT_SUFFIX"))')"
    check_allocator build
    sha256sum "$core/build/nccl_allocator.so" "$core"/datasets/helpers_cpp*.so > "$job/extensions.sha256"
    check_allocator reuse
    grep -F 'ninja: no work to do.' "$job/reuse-allocator.log"
    sha256sum -c "$job/extensions.sha256"
    exit 0
fi
[[ $2 == profile ]] || exit 2
dp=$3
export NCCL_SYM_CTAS=$4
sha256sum -c "$job/extensions.sha256"
check_allocator gpu
grep -F 'ninja: no work to do.' "$job/gpu-allocator.log"
verify() {
    sha256sum -c "$job/sdk.sha256" && sha256sum -c "$job/extensions.sha256"
}
verify
trap 'verify || exit 1' EXIT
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
nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader > "$out/inventory.csv"
unset QI21_AG_PAUSES
modes=(01_baseline 02_overlap_ag_rs 03_overlap_ag_rs_pause)
expected=33
if (( $# > 4 )); then
    shift 4
    modes=(03_overlap_ag_rs_pause)
    export QI21_AG_PAUSES="$*"
    echo "ag_pause_cycles=$QI21_AG_PAUSES" | tee -a "$out/settings.txt"
    expected=$((3 * $#))
fi
sizes=("")
if [[ ${QI21_PRECISION:-bf16} == fp8-linear* ]]; then
    sizes=(512 768)
    export QI21_AG_PAUSES="${QI21_AG_PAUSES:-512 1024 2048 3072 4096 6144 8192 12288 16384}"
    read -ra points <<< "$QI21_AG_PAUSES"
    expected=$((2 * (${#modes[@]} - 1 + ${#points[@]})))
fi
for size in "${sizes[@]}"; do
for mode in "${modes[@]}"; do
    verify
    echo "BEGIN $mode $(date -Is)"
    bash examples/scale-down/01-analyse/04-fsdp3-comm/08-qwen-image-2.1/"$mode".sh \
        --gpu "$dp" ${size:+--resolution "$size"} --output-dir "$out/$mode" 2>&1 | tee "$out/$mode-$size.log"
    verify
done
done
find "$out" -name "*.nsys-rep" -size +0c > "$out/reports.txt"
test "$(wc -l < "$out/reports.txt")" -eq "$expected"
