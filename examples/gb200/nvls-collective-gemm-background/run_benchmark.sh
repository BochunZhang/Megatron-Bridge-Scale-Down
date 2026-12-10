#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<USAGE
Profile symmetric AllGather, ReduceScatter, and BF16 $compute_label.
Run this launcher on every host. Collective runs need one NVLink multicast domain.
The launcher checks GPU availability on all hosts before resetting clocks or profiling.

  --gpu, --gpus N     Total GPU count across all hosts (default: 4)
  --nnodes N         Host count (default: NNODES or ceil(total GPUs / 4))
  --node-rank N       Host index (default: NODE_RANK or RANK)
  --master-addr ADDR  Rendezvous host (default: MASTER_ADDR or DLC_MASTER_ADDR)
  --master-port PORT  Base rendezvous port (default: MASTER_PORT or 29500)
  --no-ag            Skip AllGather
  --no-rs            Skip ReduceScatter (combine with --no-ag for $compute_label only)
  --green-ag [SMS]   Reserve SMs for AllGather (bare flag: size from NCCL's CTA model)
  --green-rs [SMS]   Reserve SMs for ReduceScatter (bare flag: size from NCCL's CTA model)
                     $compute_label runs keep these reservations even with --no-ag or --no-rs
  --green-ag-ctas N  Fix AllGather at N CTAs and reserve at least N SMs
  --green-rs-ctas N  Fix ReduceScatter at N CTAs and reserve at least N SMs
  --comm-ctas N     Fix each enabled collective at N CTAs without reserving SMs
  --ag-pause-cycles N  AllGather multicast pause per 4 KiB warp tile
  --rs-pause-cycles N  ReduceScatter multicast pause per 4 KiB warp tile (2.32.3-multimem-ag-rs)
  --rs-dtype bf16|fp32  ReduceScatter SUM input and output dtype (default: bf16)
  --delay-ag US      Delay AllGather on the GPU after the round starts (default: 0)
  --delay-rs, --delay US
                     Delay ReduceScatter on the GPU after the round starts (default: 0)
  --delay-$compute_name US    Delay the first $compute_label in each round (default: 0)
  --$compute_name             Run only with background $compute_label
  --no-$compute_name          Run only without background $compute_label
  --rounds N          Measured rounds per mode, positive integer (default: 10)
  --profile-ranks LIST|all
                      Comma-separated global ranks to trace (default: all)
  --$compute_name-count N     $compute_label calls per measured round (default: 20)
  --cuda-graph        Capture one round per rank and replay it for each measured round
  --copy-engine       Use multicast copy-engine AllGather (default: AllGather_STMC)
  --tma-ag            Use NCCL's AllGather_TmaSTMC on Blackwell or newer
  --tma-rs            Use ReduceScatter_LDMC with TMA stores from NCCL 2.32.3-rs-tma-store
  $shape_help
  --size-mib N        Full AG output and full RS input per rank (default: 1024)
  --sample-khz N      GPU metric sampling rate in kHz, 1-200 (default: 20)
  --metrics-set SET   Nsight metric set alias or file:PATH
  --nsys PATH         Override NSYS_BIN or NsightSystems-2026.6.1/bin/nsys
  --nccl-lib PATH     Preload libnccl.so.2 for collective runs (or set NCCL_LIB)
  --log-dir DIR       Parent directory for logs, timing JSON and Nsight reports
                     (default: results/gb200/nvls-collective-$compute_name-background in the repo)
  --node-dir          Use a nodeN subdirectory on single-host runs too
  --case-id NN        Two-digit prefix for the case directory and report name
  --skip-clock-reset  Profile with the GPUs' current clock settings (automatic on Hopper)
  --dry-run           Show commands without touching GPUs or creating files
  -h, --help
USAGE
}

die() { echo "ERROR: $*" >&2; exit 1; }

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
compute_name=gemm
compute_label=GEMM
benchmark_path="$script_dir/benchmark.py"
shape_help="--gemm-shape M,N,K  BF16 GEMM shape (default: 4096,8192,7168)
  --gemm-layout nn|nt  GEMM operand layout, with nt using a transposed weight (default: nn)"
if [[ "${1:-}" == --rmsnorm-workload ]]; then
    shift
    compute_name=rmsnorm
    compute_label=RMSNorm
    benchmark_path="$repo_root/examples/gb200/nvls-collective-rmsnorm-background/benchmark.py"
    shape_help="RMSNorm shape: 4096 tokens x 7168 hidden elements"
fi
results_root="$repo_root/results/gb200/nvls-collective-$compute_name-background"
total_gpus=4
nnodes="${NNODES:-}"
node_rank="${NODE_RANK:-${RANK:-}}"
master_addr="${MASTER_ADDR:-${DLC_MASTER_ADDR:-}}"
master_port="${MASTER_PORT:-29500}"
nsys="${NSYS_BIN:-$repo_root/NsightSystems-2026.6.1/bin/nsys}"
nccl_lib="${NCCL_LIB:-}"
metrics_set="file:$script_dir/gb200-hbm-nvlink.config"
shape=4096,8192,7168
gemm_layout=nn
compute_count=20
rounds=10
profile_ranks=all
size_mib=1024
sample_khz=20
case_id=
mode=
run_ag=true
run_rs=true
green_ag=0
green_rs=0
comm_ctas=
ag_pause_cycles=
rs_pause_cycles=
rs_dtype=bf16
delay_ag=0
delay_rs=0
delay_compute=0
cuda_graph=false
copy_engine=false
tma_ag=false
tma_rs=false
node_dir=false
skip_clock_reset=false
dry_run=false

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=true; shift ;;
        --skip-clock-reset) skip_clock_reset=true; shift ;;
        --no-ag) run_ag=false; shift ;;
        --no-rs) run_rs=false; shift ;;
        --cuda-graph) cuda_graph=true; shift ;;
        --node-dir) node_dir=true; shift ;;
        --copy-engine) copy_engine=true; shift ;;
        --tma-ag) tma_ag=true; shift ;;
        --tma-rs) tma_rs=true; shift ;;
        --green-ag|--green-rs|--green-ag-ctas|--green-rs-ctas)
            green_option="$1"
            green_count=auto
            if [[ "$green_option" == *-ctas ]]; then
                [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "$green_option needs a positive CTA count"
                green_count="${2}cta"
                shift
            elif [[ -n "${2:-}" && "$2" != --* && "$2" != -h ]]; then
                green_count="$2"
                [[ "$green_count" =~ ^(0|[1-9][0-9]*)$ ]] || die "$green_option needs a nonnegative SM count"
                shift
            fi
            if [[ "$green_option" == --green-ag* ]]; then
                green_ag="$green_count"
            else
                green_rs="$green_count"
            fi
            shift
            ;;
        "--$compute_name"|"--no-$compute_name")
            [[ -z "$mode" || "$mode" == "${1#--}" ]] \
                || die "--$compute_name and --no-$compute_name are mutually exclusive"
            mode="${1#--}"
            shift
            ;;
        --ag-pause-cycles|--rs-pause-cycles)
            [[ "${2:-}" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( $2 <= 4294967295 )) \
                || die "$1 needs a nonnegative uint32 cycle count"
            if [[ "$1" == --ag-pause-cycles ]]; then ag_pause_cycles="$2"; else rs_pause_cycles="$2"; fi
            shift 2
            ;;
        --rs-dtype)
            [[ "${2:-}" == bf16 || "${2:-}" == fp32 ]] || die "--rs-dtype must be bf16 or fp32"
            rs_dtype="$2"
            shift 2
            ;;
        --gemm-layout)
            [[ "$compute_name" == gemm ]] || die "--gemm-layout requires the GEMM workload"
            [[ "${2:-}" == nn || "${2:-}" == nt ]] || die "--gemm-layout must be nn or nt"
            gemm_layout="$2"
            shift 2
            ;;
        --comm-ctas)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || die "--comm-ctas needs a positive CTA count"
            comm_ctas="$2"
            shift 2
            ;;
        --gpu|--gpus|--nnodes|--node-rank|--master-addr|--master-port|--rounds|--profile-ranks|--gemm-shape|"--$compute_name-count"|--size-mib|--sample-khz|--metrics-set|--nsys|--nccl-lib|--log-dir|--case-id|--delay-ag|--delay-rs|--delay|"--delay-$compute_name")
            [[ -n "${2:-}" && "$2" != --* ]] || die "$1 needs a value"
            case "$1" in
                --gpu|--gpus) total_gpus="$2" ;;
                --nnodes) nnodes="$2" ;;
                --node-rank) node_rank="$2" ;;
                --master-addr) master_addr="$2" ;;
                --master-port) master_port="$2" ;;
                --delay-ag) delay_ag="$2" ;;
                --delay-rs|--delay) delay_rs="$2" ;;
                "--delay-$compute_name") delay_compute="$2" ;;
                --rounds) rounds="$2" ;;
                --profile-ranks) profile_ranks="$2" ;;
                --gemm-shape)
                    [[ "$compute_name" == gemm ]] || die "--gemm-shape requires the GEMM workload"
                    shape="$2"
                    ;;
                "--$compute_name-count") compute_count="$2" ;;
                --size-mib) size_mib="$2" ;;
                --sample-khz) sample_khz="$2" ;;
                --metrics-set) metrics_set="$2" ;;
                --nsys) nsys="$2" ;;
                --nccl-lib) nccl_lib="$2" ;;
                --log-dir) results_root="$2" ;;
                --case-id)
                    [[ "$2" =~ ^[0-9]{2}$ ]] || die "--case-id needs two digits"
                    case_id="$2"
                    ;;
            esac
            shift 2
            ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

collectives=
collective_args=()
pause_tag=
delay_tag=
compute_delay_tag=
[[ "$delay_ag" =~ ^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || die "--delay-ag needs a number in microseconds"
[[ "$delay_rs" =~ ^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || die "--delay-rs needs a number in microseconds"
[[ "$delay_compute" =~ ^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] \
    || die "--delay-$compute_name needs a number in microseconds"
if [[ "$delay_compute" != -* && "$delay_compute" =~ [1-9] ]]; then
    compute_delay_tag="-$compute_name-delay${delay_compute#+}us"
fi
if $run_ag; then
    collectives=ag
    if [[ "$delay_ag" != -* && "$delay_ag" =~ [1-9] ]]; then
        collective_args+=(--delay-ag "${delay_ag#+}")
        delay_tag+="-ag-delay${delay_ag#+}us"
    fi
else
    collective_args+=(--no-ag)
fi
if $run_rs; then
    collectives="${collectives:+$collectives-}rs"
    if [[ "$delay_rs" != -* && "$delay_rs" =~ [1-9] ]]; then
        collective_args+=(--delay-rs "${delay_rs#+}")
        delay_tag+="-rs-delay${delay_rs#+}us"
    fi
else
    collective_args+=(--no-rs)
fi
$run_ag || ! $copy_engine || die "--copy-engine requires AllGather"
if [[ -n "$comm_ctas" ]]; then
    [[ -n "$collectives" ]] && ! $copy_engine || die "--comm-ctas requires CUDA kernel collectives"
    collective_args+=(--comm-ctas "$comm_ctas")
fi
! $copy_engine || [[ "$green_ag" == 0 ]] || die "--green-ag needs the AllGather CUDA kernel path"
$run_ag || ! $tma_ag || die "--tma-ag requires AllGather"
$run_rs || ! $tma_rs || die "--tma-rs requires ReduceScatter"
! $tma_ag || ! $copy_engine || die "--tma-ag and --copy-engine are mutually exclusive"
if [[ -n "$ag_pause_cycles" ]]; then
    $run_ag && ! $copy_engine || die "--ag-pause-cycles requires the AllGather CUDA kernel path"
    [[ -n "$nccl_lib" ]] || die "--ag-pause-cycles needs --nccl-lib with a pause-enabled NCCL build"
    collective_args+=(--ag-pause-cycles "$ag_pause_cycles")
    pause_tag="-ag-pause${ag_pause_cycles}cyc"
fi
if [[ -n "$rs_pause_cycles" ]]; then
    $run_rs && ! $tma_rs || die "--rs-pause-cycles requires the ReduceScatter_LDMC path"
    [[ -n "$nccl_lib" ]] || die "--rs-pause-cycles needs --nccl-lib with NCCL 2.32.3-multimem-ag-rs"
    collective_args+=(--rs-pause-cycles "$rs_pause_cycles")
    pause_tag+="-rs-pause${rs_pause_cycles}cyc"
fi
if [[ "$rs_dtype" == fp32 ]]; then
    $run_rs || die "--rs-dtype fp32 requires ReduceScatter"
    collective_args+=(--rs-dtype fp32)
fi
if $tma_rs; then
    nccl_lib="${nccl_lib:-$repo_root/nccl/nccl-2.32.3-rs-tma-store/build/lib/libnccl.so.2}"
fi
if [[ -z "$collectives" ]]; then
    [[ "$mode" != "no-$compute_name" ]] || die "enable AllGather, ReduceScatter, or $compute_label"
    mode="$compute_name"
fi

[[ "$total_gpus" =~ ^[1-9][0-9]{0,5}$ ]] || die "--gpus needs a positive total GPU count"
nnodes="${nnodes:-$(((total_gpus + 3) / 4))}"
[[ "$nnodes" =~ ^[1-9][0-9]{0,5}$ ]] && (( total_gpus % nnodes == 0 )) \
    || die "--gpus ($total_gpus) must divide evenly across the requested hosts ($nnodes)"
gpus_per_host=$((total_gpus / nnodes))
[[ -z "$collectives" ]] || (( total_gpus >= 3 )) || die "NCCL multicast collectives require at least three GPUs"
if (( nnodes == 1 )); then
    node_rank="${node_rank:-0}"
else
    [[ -n "$node_rank" ]] || die "multi-host runs need --node-rank, NODE_RANK or RANK"
fi
[[ "$node_rank" =~ ^(0|[1-9][0-9]{0,5})$ ]] && (( node_rank < nnodes )) \
    || die "node rank must be in 0..$((nnodes - 1))"
if (( nnodes > 1 )); then
    [[ -n "$master_addr" && "$master_addr" != localhost && "$master_addr" != 127.* && "$master_addr" != ::1 ]] \
        || die "multi-host runs need a reachable --master-addr, MASTER_ADDR or DLC_MASTER_ADDR"
    [[ "$master_port" =~ ^[1-9][0-9]{0,4}$ ]] && (( master_port >= 2 && master_port <= 65534 )) \
        || die "multi-host runs need a base master port in 2..65534"
    preflight_port=$((master_port - 1))
fi
shape_args=()
shape_tag=shape4096x7168
if [[ "$compute_name" == gemm ]]; then
    [[ "$shape" =~ ^[1-9][0-9]*,[1-9][0-9]*,[1-9][0-9]*$ ]] || die "--gemm-shape must be M,N,K"
    shape_args=(--gemm-shape "$shape")
    shape_tag="mnk${shape//,/x}"
    if [[ "$gemm_layout" == nt ]]; then
        shape_args+=(--gemm-layout nt)
        shape_tag+="-nt"
    fi
fi
[[ "$compute_count" =~ ^[1-9][0-9]*$ ]] || die "--$compute_name-count must be a positive integer"
[[ "$rounds" =~ ^[1-9][0-9]*$ ]] || die "--rounds must be a positive integer"
[[ "$size_mib" =~ ^[1-9][0-9]{0,8}$ ]] || die "--size-mib must be a positive integer"
[[ -z "$collectives" ]] || (( (size_mib * 1048576) % (2 * total_gpus) == 0 )) \
    || die "--size-mib must split evenly into $total_gpus BF16 shards"
[[ "$sample_khz" =~ ^[1-9][0-9]{0,2}$ ]] && (( sample_khz <= 200 )) || die "--sample-khz must be in 1..200"
frequency_hz=$((sample_khz * 1000))
[[ -z "$nccl_lib" || "$nccl_lib" == /* ]] || nccl_lib="$PWD/$nccl_lib"
[[ "$nsys" != */* || "$nsys" == /* ]] || nsys="$PWD/$nsys"
[[ "$metrics_set" != file:* || "${metrics_set#file:}" == /* ]] || metrics_set="file:$PWD/${metrics_set#file:}"
[[ "$results_root" == /* ]] || results_root="$PWD/$results_root"

local_profile_ranks=()
captures_host=true
if [[ "$profile_ranks" != all ]]; then
    [[ "$profile_ranks" =~ ^(0|[1-9][0-9]{0,5})(,(0|[1-9][0-9]{0,5}))*$ ]] \
        || die "--profile-ranks must be all or a comma-separated list of global ranks"
    IFS=, read -r -a requested_ranks <<<"$profile_ranks"
    seen=,
    captures_host=false
    for rank in "${requested_ranks[@]}"; do
        (( rank < total_gpus )) || die "profile rank $rank is outside 0..$((total_gpus - 1))"
        [[ "$seen" != *",$rank,"* ]] || die "duplicate profile rank $rank"
        seen+="$rank,"
        if (( rank / gpus_per_host == node_rank )); then
            local_profile_ranks+=("$rank")
            captures_host=true
        fi
    done
fi

show_command() {
    printf '%q ' "$@"
    printf '\n'
}

gloo_ifname="${GLOO_SOCKET_IFNAME:-}"
if (( nnodes > 1 )); then
    if [[ -z "$gloo_ifname" ]]; then
        if $dry_run; then
            gloo_ifname=bond1
        else
            # shellcheck source=../../../scripts/scale-down/common/gloo_socket_ifname.sh
            source "$repo_root/scripts/scale-down/common/gloo_socket_ifname.sh"
            resolve_gloo_socket_ifname "$nnodes"
            gloo_ifname="$GLOO_SOCKET_IFNAME"
        fi
    fi
    [[ "$gloo_ifname" != lo ]] || die "multi-host Gloo needs a non-loopback interface"
else
    gloo_ifname="${gloo_ifname:-lo}"
fi
if $dry_run; then
    gpu_list=()
    for (( gpu = 0; gpu < gpus_per_host; ++gpu )); do
        gpu_list+=("$gpu")
    done
    local_gpus="$(IFS=,; echo "${gpu_list[*]}")"
    cuda_visible="$local_gpus"
    run_time="${RUN_TIME:-$(date +%Y%m%d-%H%M%S)}"
    if [[ "$metrics_set" == gh100* ]]; then
        skip_clock_reset=true
    fi
else
    command -v uv >/dev/null || die "uv is required"
    # One process per host checks the allocation and agrees on the result timestamp.
    preflight="$(
        MASTER_ADDR="$master_addr" MASTER_PORT="${preflight_port:-}" GLOO_SOCKET_IFNAME="$gloo_ifname" \
            uv run --active --no-sync python "$script_dir/check_devices.py" \
            --gpus "$total_gpus" --nnodes "$nnodes" --node-rank "$node_rank"
    )" || die "GPU preflight failed"
    # Gloo can also write connection diagnostics to stdout.
    read -r run_time local_gpus cuda_visible has_hopper <<<"$(sed -n 's/^GPU_PREFLIGHT //p' <<<"$preflight")"
    [[ -n "$local_gpus" && -n "$cuda_visible" ]] || die "GPU preflight returned no device selection"
    case "$has_hopper" in
        true) skip_clock_reset=true ;;
        false) ;;
        *) die "GPU preflight returned no Hopper status" ;;
    esac
    if [[ -n "$collectives" && -n "$nccl_lib" && ! -r "$nccl_lib" ]]; then
        if $tma_rs; then
            die "cannot read NCCL library: $nccl_lib (run install/install-nccl-2.32.3-rs-tma-store.sh or pass --nccl-lib)"
        fi
        die "cannot read NCCL library: $nccl_lib"
    fi
    if $captures_host; then
        command -v "$nsys" >/dev/null || die "Nsight Systems not found at $nsys (use --nsys PATH)"
        [[ "$metrics_set" != file:* || -r "${metrics_set#file:}" ]] || die "cannot read metric set: $metrics_set"
        nsys_version="$("$nsys" --version)"
    fi
fi
[[ "$run_time" =~ ^[0-9]{8}-[0-9]{6}$ ]] || die "RUN_TIME must be yyyymmdd-hhmmss"
timestamp="${run_time:2}"
modes=("no-$compute_name" "$compute_name")
[[ -z "$mode" ]] || modes=("$mode")

add_green_partition() {
    local op="$1" sms="$2"
    [[ "$sms" != 0 ]] || return 0
    if [[ "$sms" == auto ]]; then
        green_args+=("--green-$op")
        green_tag+="-green-$op-auto"
    elif [[ "$sms" == *cta ]]; then
        green_args+=("--green-$op-ctas" "${sms%cta}")
        green_tag+="-green-$op$sms"
    else
        green_args+=("--green-$op" "$sms")
        green_tag+="-green-$op${sms}sm"
    fi
}

case_name() {
    local count=0 graph_tag= transport_tag= capture_tag= workload="$compute_name-only" operation_delay_tag="$delay_tag"
    if [[ "$1" == "$compute_name" ]]; then
        count="$compute_count"
        operation_delay_tag+="$compute_delay_tag"
    fi
    [[ -z "$collectives" ]] || workload="$collectives-${size_mib}MiB-$1"
    if $cuda_graph; then
        graph_tag=-cuda-graph
    fi
    if $copy_engine; then
        transport_tag=-copy-engine
    fi
    if $tma_ag; then
        transport_tag+=-tma-ag
    fi
    if $tma_rs; then
        transport_tag+=-tma-rs
    fi
    [[ "$rs_dtype" == bf16 ]] || transport_tag+=-rsfp32
    [[ "$rounds" == 10 ]] || capture_tag="-rounds$rounds"
    [[ "$profile_ranks" == all ]] || capture_tag+="-rank-profile"
    printf '%s\n' "${case_id:+$case_id-}$workload-${compute_name}s${count}${graph_tag}${transport_tag}${operation_delay_tag}${pause_tag}${comm_ctas:+-comm${comm_ctas}cta}${green_tag}${capture_tag}-$shape_tag-${sample_khz}kHz-gpu${total_gpus}-${timestamp}"
}

case_directory() {
    local path="$results_root/$1"
    if (( nnodes > 1 )) || $node_dir; then
        path="$path/node$node_rank"
    fi
    printf '%s\n' "$path"
}

ag_kernel=AllGather_STMC
# The linked NCCL library provides the RS TMA store inside ReduceScatter_LDMC.
sym_tma_enable=0
if $tma_ag; then
    ag_kernel=AllGather_TmaSTMC
    sym_tma_enable=1
    collective_args+=(--tma-ag)
fi
if $tma_rs; then
    collective_args+=(--tma-rs)
fi
sym_kernel="allgather:$ag_kernel;reducescatter:ReduceScatter_LDMC"
ce_threshold=9223372036854775807
if $copy_engine; then
    sym_kernel='reducescatter:ReduceScatter_LDMC'
    ce_threshold=0
fi

capture_failed=false
for mode in "${modes[@]}"; do
    green_args=()
    green_tag=
    if $run_ag || [[ "$mode" == "$compute_name" ]]; then
        add_green_partition ag "$green_ag"
    fi
    if $run_rs || [[ "$mode" == "$compute_name" ]]; then
        add_green_partition rs "$green_rs"
    fi
    case_tag="$(case_name "$mode")"
    case_dir="$(case_directory "$case_tag")"
    report_name="$case_tag-node$node_rank"
    reset_clocks=(nvidia-smi -i "$local_gpus" --reset-gpu-clocks)
    worker=(
        env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_SYM_CTAS -u NCCL_MIN_CTAS -u NCCL_MAX_CTAS -u NCCL_CTA_POLICY
        -u NCCL_MIN_NCHANNELS -u NCCL_MAX_NCHANNELS -u NCCL_NCHANNELS
        "CUDA_DEVICE_ORDER=PCI_BUS_ID" "CUDA_VISIBLE_DEVICES=$cuda_visible" CUDA_DEVICE_MAX_CONNECTIONS=8 CUDA_LAUNCH_BLOCKING=0
        "GLOO_SOCKET_IFNAME=$gloo_ifname"
    )
    nccl_args=()
    if [[ -n "$collectives" ]]; then
        worker+=(
            TORCH_NCCL_USE_COMM_NONBLOCKING=0
            NCCL_NVLS_ENABLE=1 NCCL_WIN_ENABLE=1 NCCL_SYM_NOWIN_ENABLE=0 "NCCL_SYM_TMA_ENABLE=$sym_tma_enable"
            "NCCL_SYM_CE_THRESHOLD=$ce_threshold" NCCL_LAUNCH_ORDER_IMPLICIT=1
            "NCCL_SYM_AG_STMC_PAUSE_CYCLES=${ag_pause_cycles:-0}" NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES=0
            "NCCL_SYM_KERNEL=$sym_kernel"
            NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING
            "NCCL_DEBUG_FILE=$case_dir/nccl-%h-%p.log"
        )
        if [[ -n "$rs_pause_cycles" ]]; then
            worker+=("NCCL_SYM_RS_LDMC_PAUSE_CYCLES=$rs_pause_cycles")
        fi
        if [[ -n "$nccl_lib" ]]; then
            worker+=("LD_PRELOAD=$nccl_lib${LD_PRELOAD:+:$LD_PRELOAD}")
            nccl_args=(--nccl-lib "$nccl_lib")
        fi
    fi
    rendezvous=(--standalone)
    if (( nnodes > 1 )); then
        port="$master_port"
        [[ "$mode" != "$compute_name" ]] || port=$((master_port + 1))
        rendezvous=(--nnodes="$nnodes" --node_rank="$node_rank" --master_addr="$master_addr" --master_port="$port")
        if [[ -n "$collectives" ]]; then
            worker+=(NCCL_MNNVL_ENABLE=1 NCCL_CUMEM_ENABLE=1 "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-$gloo_ifname}")
        fi
    fi
    if $cuda_graph && [[ -n "$collectives" ]]; then
        worker+=(NCCL_GRAPH_MIXING_SUPPORT=1 NCCL_GRAPH_STREAM_ORDERING=1)
    fi
    if $copy_engine; then
        worker+=(NCCL_CE_COLL_AG_MULTICAST_THRESHOLD=4611686018427387904 NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1)
    fi
    profile_args=(
        --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=none --stats=false
        --gpu-metrics-set="$metrics_set" --gpu-metrics-frequency="$frequency_hz"
        --capture-range=cudaProfilerApi --capture-range-end=stop
    )
    if $cuda_graph; then
        profile_args+=(--cuda-graph-trace=node)
    fi
    torchrun=(
        "${worker[@]}" uv run --active --no-sync python -m torch.distributed.run "${rendezvous[@]}" --nproc_per_node="$gpus_per_host"
    )
    benchmark=(
        "$benchmark_path" --size-mib "$size_mib" "${shape_args[@]+"${shape_args[@]}"}" "--$mode" --output-dir "$case_dir"
        --gpus "$total_gpus" "--$compute_name-count" "$compute_count" --rounds "$rounds"
        --frequency-hz "$frequency_hz" "${nccl_args[@]+"${nccl_args[@]}"}"
        "${collective_args[@]+"${collective_args[@]}"}" "${green_args[@]+"${green_args[@]}"}"
    )
    if [[ -n "$green_tag" ]]; then
        cuda_home="${CUDA_HOME:-/usr/local/cuda}"
        green_lib="$case_dir/green_context.so"
        green_build=(
            "${CXX:-c++}" -std=c++17 -O2 -shared -fPIC "-I$cuda_home/include" "$script_dir/green_context.cc"
            "-L$cuda_home/lib64/stubs" -lcuda -o "$green_lib"
        )
        benchmark+=(--green-lib "$green_lib")
    fi
    if [[ "$mode" == "$compute_name" && -n "$compute_delay_tag" ]]; then
        benchmark+=("--delay-$compute_name" "${delay_compute#+}")
    fi
    if $cuda_graph; then
        benchmark+=(--cuda-graph)
    fi
    if $copy_engine; then
        benchmark+=(--copy-engine)
    fi
    report_stem="$case_dir/$report_name"
    expected_reports=()
    if [[ "$profile_ranks" == all ]]; then
        command=(
            "$nsys" profile "${profile_args[@]}" --gpu-metrics-devices="$local_gpus" --output="$report_stem"
            "${torchrun[@]}" "${benchmark[@]}" --case-name "$report_name"
        )
        expected_reports+=("$report_stem.nsys-rep")
    elif $captures_host; then
        command=(
            "${torchrun[@]}" --no-python bash "$script_dir/profile_rank.sh" "$profile_ranks" "$nsys" "$report_stem" "$local_gpus"
            "${profile_args[@]}" -- "${benchmark[@]}"
        )
        for rank in "${local_profile_ranks[@]}"; do
            expected_reports+=("$report_stem-rank$rank.nsys-rep")
        done
    else
        command=("${torchrun[@]}" "${benchmark[@]}" --case-name "$report_name" --profile-scope off)
    fi
    if $dry_run; then
        if [[ -n "$green_tag" ]]; then
            show_command "${green_build[@]}"
        fi
        if ! $skip_clock_reset; then
            show_command "${reset_clocks[@]}"
        fi
        show_command "${command[@]}"
        continue
    fi
    mkdir -p -- "$(dirname -- "$case_dir")"
    mkdir -- "$case_dir" || die "cannot create $case_dir"
    if [[ -n "$green_tag" ]]; then
        "${green_build[@]}"
    fi
    if $captures_host; then
        printf '%s\n' "$nsys_version" >"$case_dir/nsys-version.txt"
    fi
    printf '%q ' "${command[@]}" >"$case_dir/command.txt"
    printf '\n' >>"$case_dir/command.txt"
    if ! $skip_clock_reset; then
        "${reset_clocks[@]}" 2>&1 | tee "$case_dir/clock-reset.log" || die "clock reset failed on GPUs $local_gpus"
    fi
    echo "=== $case_dir"
    "${command[@]}" 2>&1 | tee "$case_dir/run.log"
    for report in "${expected_reports[@]+"${expected_reports[@]}"}"; do
        if [[ ! -s "$report" ]]; then
            echo "ERROR: Nsight wrote no report at $report" >&2
            capture_failed=true
        fi
    done
done
! $capture_failed
