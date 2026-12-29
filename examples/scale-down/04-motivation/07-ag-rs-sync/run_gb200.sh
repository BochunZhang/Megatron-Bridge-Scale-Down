#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077

here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
src="$here/native4"
usage() {
    cat <<'HELP'
Usage: bash run_gb200.sh [options]   # once per host in the same GB200 NVLink domain
  --sync4                  Fused sync suite, 4 CTAs total (see below)
  --gpus N, --gpu N        Total GPUs (default 4, or 4 per specified node)
  --nnodes N, --nnode N    Equal-sized hosts (default NNODES or ceil(gpus / 4))
  --node-rank N            Host index (NODE_RANK or RANK)
  --master-addr HOST       Node 0 (MASTER_ADDR or DLC_MASTER_ADDR)
  --master-port PORT       Gloo control port (MASTER_PORT or 29501)
  --size-mib N             Full AG output and RS input per GPU (default 512 MiB)
  --rounds N, --iters N    Unprofiled rounds (30), six cases per round
  --warmup N               Warmup rounds per process (3)
  --nccl-prefix PATH       Stock NCCL 2.32.2 or 2.32.3 SDK with include/ and lib/
  --output-dir PATH        Fresh node<rank> directories under PATH
  --profile                Also capture and verify Nsys timelines and NVLink metrics
  --profile-rounds N       Profiled rounds (10)
  --nsys PATH              Nsight Systems executable, implies --profile
  --dry-run                Validate settings without building, launching or creating files
Default: one native worker per GPU, 4 CTAs x 512 threads per op. Serial uses 4, parallel 4+4.
--sync4: NCCL 2.32.3, one process on one host with 4 or 8 GPUs, 128 MiB shards.
         All 53 cases, fixed 2 warmup, 30 timing, 4 progress and optional 4 profile rounds.
Keep CUDA_VISIBLE_DEVICES in the desired order.
HELP
}
fail() { echo "ERROR: $*" >&2; exit 2; }
gpus= nodes=${NNODES:-} node=${NODE_RANK:-${RANK:-}} master=${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}
port=${MASTER_PORT:-29501} size= rounds= warmup= captures= profile=0 dry=0 out= sync4=0
prefix=${NCCL_PREFIX:-${NCCL_HOME:-"$root/nccl/nccl-2.32.3/build"}}
nsys=${NSYS_BIN:-"$root/NsightSystems-2026.6.1/bin/nsys"}
python=${PYTHON:-python3}
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1; shift; continue ;;
        --profile) profile=1; shift; continue ;;
        --sync4) sync4=1; shift; continue ;;
    esac
    [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "Missing value for $1"
    case $1 in
        --gpu|--gpus) gpus=$2 ;;
        --nnode|--nnodes) nodes=$2 ;;
        --node-rank) node=$2 ;;
        --master-addr) master=$2 ;;
        --master-port) port=$2 ;;
        --size-mib) size=$2 ;;
        --rounds|--iters) rounds=$2 ;;
        --warmup) warmup=$2 ;;
        --profile-rounds) captures=$2 ;;
        --nccl-prefix) prefix=$2 ;;
        --output-dir) out=$2 ;;
        --nsys) nsys=$2; profile=1 ;;
        *) fail "Unknown option $1" ;;
    esac
    shift 2
done
if (( sync4 )); then
    gpus=${gpus:-4}
    nodes=${nodes:-1}
    [[ $gpus =~ ^(4|8)$ && $nodes == 1 ]] || fail "--sync4 requires 4 or 8 GPUs on one host"
    size=${size:-$((128 * gpus))}
    rounds=${rounds:-30} warmup=${warmup:-2} captures=${captures:-4}
    [[ $size == "$((128 * gpus))" && $rounds == 30 && $warmup == 2 && $captures == 4 ]] ||
        fail "--sync4 requires 128 MiB per shard, 30 rounds, 2 warmups and 4 profile rounds"
else
    size=${size:-512} rounds=${rounds:-30} warmup=${warmup:-3} captures=${captures:-10}
fi
for value in "${gpus:-4}" "${nodes:-1}" "$size" "$rounds" "$warmup" "$captures" "$port"; do
    [[ $value =~ ^[1-9][0-9]{0,5}$ ]] || fail "Expected a positive integer, got $value"
done
gpus=${gpus:-$((4 * ${nodes:-1}))}
nodes=${nodes:-$(((gpus + 3) / 4))}
(( gpus >= 3 && gpus <= 72 && gpus % nodes == 0 )) || fail "Use 3-72 GPUs divided evenly among the nodes"
local_gpus=$((gpus / nodes))
(( size < 65536 && size * 256 % gpus == 0 )) || fail "--size-mib must be <65536 with 4 KiB aligned per-rank shards"
(( port <= 65535 )) || fail "Invalid master port"
if (( nodes == 1 )); then
    node=${node:-0}
    master=${master:-127.0.0.1}
else
    [[ -n $node && -n $master && $master != localhost && $master != 127.* && $master != ::1 ]] ||
        fail "Set NODE_RANK and a reachable MASTER_ADDR on all nodes"
fi
[[ $node =~ ^(0|[1-9][0-9]?)$ && $node -lt $nodes ]] || fail "Invalid node rank"
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    IFS=, read -ra mask <<< "$CUDA_VISIBLE_DEVICES"
    (( ${#mask[@]} >= local_gpus )) || fail "Insufficient CUDA_VISIBLE_DEVICES"
fi

export NODE_RANK="$node" MASTER_ADDR="$master" MASTER_PORT="$port" PYTHONDONTWRITEBYTECODE=1
export AGRS_GPUS="$gpus" AGRS_NNODES="$nodes" AGRS_SIZE_MIB="$size" AGRS_ROUNDS="$rounds"
export AGRS_WARMUP="$warmup" AGRS_PROFILE_ROUNDS="$captures" AGRS_PROFILE="$profile"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_DEVICE_MAX_CONNECTIONS=32
unset LD_PRELOAD CUDA_LAUNCH_BLOCKING NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS NCCL_CTA_POLICY
unset NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_NCHANNELS
export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_CUMEM_ENABLE=1 NCCL_SYM_TMA_ENABLE=0
if ((nodes > 1)); then export NCCL_MNNVL_ENABLE=1; fi
if (( sync4 )); then
    export CUDA_MODULE_LOADING=EAGER NCCL_MULTIMEM_SPECIALIZE=1 NCCL_DEBUG=WARN
    target=sync
    sources=("$here"/{sync.cu,kernel.cuh,sync_layout.h,analyze.py,traffic.py})
    flags=(-DAGRS_SYNC_CTAS=4)
    metrics="$here/../06-ag-rs-pause/gb200.config"
    frequency=200000
    name=gb200-sync4
else
    export NCCL_SYM_KERNEL='allgather:AllGather_STMC;reducescatter:ReduceScatter_LDMC'
    export NCCL_SYM_CTAS=4 NCCL_SYM_CE_THRESHOLD=9223372036854775807
    export NCCL_LAUNCH_ORDER_IMPLICIT=1 NCCL_GRAPH_MIXING_SUPPORT=1 NCCL_GRAPH_STREAM_ORDERING=1
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING
    target=native
    sources=("$src"/{native.cu,gb200.py,ranks.py,report.py})
    flags=(-DAGRS_GPUS="$gpus" -DAGRS_LOCAL_GPUS="$local_gpus" -DAGRS_SIZE_MIB="$size"
           -DAGRS_ROUNDS="$rounds" -DAGRS_WARMUP="$warmup" -DAGRS_PROFILE_ROUNDS="$captures")
    metrics="$root/examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/nvlink.config"
    frequency=100000
    name=gb200
fi
out=${out:-"$root/results/scale-down/04-motivation/07-ag-rs-sync/$name-${gpus}gpu-${size}MiB-${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"}
settings() {
    echo "GB200 sm_100 gpus=$gpus nodes=$nodes node_rank=$node local_gpus=$local_gpus master=$master:$port"
    echo "BF16 AG_output_MiB=$size RS_input_MiB=$size shard_bytes=$((size * 1048576 / gpus))"
    if (( sync4 )); then
        echo "graph=on mode=sync4 ctas=4 threads=512 pairs_per_cta=8 steps=1024 cases=53"
    else
        echo "graph=on NCCL_SYM_CTAS=$NCCL_SYM_CTAS serial=4 parallel=4+4 NCCL_SYM_KERNEL=$NCCL_SYM_KERNEL"
    fi
    echo "warmup=$warmup rounds=$rounds profile=$profile profile_rounds=$captures nsys=$nsys"
    echo "NCCL_PREFIX=$prefix CUDA_HOME=$CUDA_HOME CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
    echo "output=$out/node$node"
}
if (( dry )); then settings; exit 0; fi
[[ -x $CUDA_HOME/bin/nvcc ]] || fail "Set CUDA_HOME to a CUDA toolkit with nvcc"
[[ -r $prefix/include/nccl.h && -r $prefix/lib/libnccl.so.2 && -r $prefix/lib/libnccl.so ]] ||
    fail "Set --nccl-prefix to an NCCL SDK or build it with install/install-nccl-2.32.3.sh --arch sm_100"
prefix=$(realpath "$prefix")
CUDA_HOME=$(realpath "$CUDA_HOME")
AGRS_VERSION=$(awk '$1=="#define" && $2=="NCCL_VERSION_CODE" {print $3}' "$prefix/include/nccl.h")
export AGRS_VERSION
[[ $AGRS_VERSION == 23202 || $AGRS_VERSION == 23203 ]] || fail "Expected NCCL 2.32.2 or 2.32.3"
if (( sync4 )); then [[ $AGRS_VERSION == 23203 ]] || fail "--sync4 requires NCCL 2.32.3"; fi
if (( profile )); then
    if [[ -z ${NSYS_BIN:-} && $nsys == "$root/NsightSystems-2026.6.1/bin/nsys" && ! -x $nsys ]]; then nsys=nsys; fi
    nsys=$(command -v "$nsys") || fail "Missing Nsight Systems, set NSYS_BIN"
    nsys=$(realpath "$nsys")
    [[ -r $metrics ]] || fail "Missing $metrics"
fi
python=$(command -v "$python") || fail "Set PYTHON to Python 3.10+"
[[ $python == /* ]] || python="$PWD/$python"
"$python" -c 'import sys; assert sys.version_info >= (3,10)'
if ((nodes > 1)); then
    "$python" -c 'import torch.distributed as d; assert d.is_gloo_available()'
    if command -v ip >/dev/null; then
        source "$root/scripts/scale-down/common/gloo_socket_ifname.sh"
        resolve_gloo_socket_ifname "$nodes"
    fi
fi
mkdir -p "$out"
out=$(realpath "$out")
mkdir "$out/node$node" || fail "Choose a fresh output directory"
cd "$out/node$node"
settings | tee settings.txt
"$CUDA_HOME/bin/nvcc" --version >toolkit.txt
sha256sum "${sources[@]}" "$here/run_gb200.sh" \
    "$prefix/include/nccl.h" "$prefix/lib/libnccl.so.2" toolkit.txt >sources.sha256
if (( profile )); then sha256sum "$metrics" >>sources.sha256; fi
if (( sync4 )); then
    echo "$gpus gb200 sync4" >experiment.txt
    sha256sum experiment.txt >>sources.sha256
fi
AGRS_BUILD_KEY=$(awk '{print $1}' sources.sha256 | sha256sum | cut -d' ' -f1)
export AGRS_BUILD_KEY
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_100 -lineinfo --cudart=shared \
    -DAGRS_GB200 "${flags[@]}" -I"$prefix/include" "${sources[0]}" \
    -L"$prefix/lib" -Xlinker -rpath -Xlinker "$prefix/lib" \
    -lnccl -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$target" 2>&1 | tee build.log
export AGRS_LIBRARY_PATH="$prefix/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LD_LIBRARY_PATH="$AGRS_LIBRARY_PATH" ldd "./$target" | tee linked.txt
lib=$(awk '/libnccl.so.2 =>/ {print $3}' linked.txt)
[[ -n $lib && $(realpath "$lib") == "$(realpath "$prefix/lib/libnccl.so.2")" ]] || fail "NCCL library mismatch"
nvidia-smi topo -m >topology.txt
sha256sum "$target" >binary.sha256

for phase in time profile; do
    if [[ $phase == profile && $profile == 0 ]]; then break; fi
    export NCCL_DEBUG_FILE="$PWD/$phase-nccl-%p.log"
    cmd=()
    if [[ $phase == profile ]]; then
        "$nsys" --version >nsys.txt
        cmd=("$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false
             --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node
             --gpu-metrics-devices=cuda-visible --gpu-metrics-set="file:$metrics" --gpu-metrics-frequency="$frequency"
             --output="$PWD/metrics" --export=none --stats=false)
    fi
    echo "Running $phase on node $node"
    if (( sync4 )); then
        LD_LIBRARY_PATH="$AGRS_LIBRARY_PATH" "${cmd[@]}" ./sync "$gpus" "$phase" 2>&1 | tee "$phase.log"
        grep -Fxq SYNC_OUTPUTS_VERIFIED "$phase.log"
        grep -Fxq 'SYNC_LAYOUT ctas=4 threads=512 steps=1024' "$phase.log"
        continue
    fi
    "${cmd[@]}" "$python" "$src/gb200.py" "$phase" 2>&1 | tee "$phase-driver.log"
    if [[ $node == 0 ]]; then
        for kernel in AllGather_STMC ReduceScatter_LDMC; do
            grep -hF "Kernel $kernel nchannels 4 nthreads 512 nWorks 1" "$phase"-nccl-*.log >>launch.log ||
                fail "Missing $kernel 4x512 NCCL launch evidence"
        done
    fi
done
if (( profile )); then
    "$nsys" export --type sqlite --output metrics.sqlite \
        --tables='^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$,^GPU_METRICS$,^TARGET_INFO_GPU_METRICS$,^TARGET_INFO_GPU$' metrics.nsys-rep
    if (( sync4 )); then
        "$python" "$here/traffic.py" "$PWD" 2>&1 | tee traffic.log
    else
        "$python" "$src/gb200.py" post 2>&1 | tee post.log
    fi
fi
if (( sync4 )); then "$python" "$here/analyze.py" "$PWD" 2>&1 | tee post.log; fi
sha256sum --quiet -c sources.sha256 binary.sha256
sha256sum *.csv *.log settings.txt >results.sha256
if (( profile )); then sha256sum metrics.nsys-rep >>results.sha256; fi
echo "Complete: $PWD"
