# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run layer-by-layer training on GB200."""

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from importlib.machinery import PathFinder
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path

from launch_network import resolve_network


_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[3]
_DEFAULT_GPUS_PER_NODE = 4
_NSYS_VERSION = "2026.6.1"
_PLACEMENTS = ("gpu", "cpu", "nvme")
_EXAMPLE_DIR = "examples/scale-down/02-layer-by-layer"
_BASH_LAUNCHER = _REPO / _EXAMPLE_DIR / "run_pretrain_layer_by_layer.sh"
_DENSE_RECIPE = "qwen35_text_27b_pretrain_4gpu_gb200_bf16_layer_by_layer_config"
_EXPERT_RECIPE = "qwen35_text_35b_a3b_pretrain_4gpu_gb200_bf16_layer_by_layer_config"
_DEFAULT_NUM_EXPERTS = 16
_EXPERT_PARALLEL_SIZE = 4
_EXPERT_ROUTER_TOPK = 8
_RECIPE_RUNNER = "scripts/training/run_recipe.py"
_BRIDGE_SOURCE_FILES = (
    f"{_EXAMPLE_DIR}/run_sweep.sh",
    f"{_EXAMPLE_DIR}/run_pretrain_layer_by_layer.sh",
    f"{_EXAMPLE_DIR}/sweep.py",
    f"{_EXAMPLE_DIR}/launch_network.py",
    _RECIPE_RUNNER,
    "scripts/training/recipe_runner.py",
    "src/megatron/bridge/recipes/qwen/__init__.py",
    "src/megatron/bridge/recipes/qwen/gb200/__init__.py",
    "src/megatron/bridge/recipes/qwen/gb200/qwen35.py",
    "src/megatron/bridge/recipes/qwen/qwen35.py",
    "src/megatron/bridge/training/config.py",
    "src/megatron/bridge/training/initialize.py",
    "src/megatron/bridge/training/layer_by_layer.py",
    "src/megatron/bridge/training/pretrain.py",
    "src/megatron/bridge/training/profiling.py",
    "src/megatron/bridge/training/setup.py",
    "src/megatron/bridge/training/train.py",
    "src/megatron/bridge/training/utils/flop_utils.py",
    "src/megatron/bridge/training/utils/train_utils.py",
)
_LM_SOURCE_FILES = (
    "megatron/core/distributed/distributed_data_parallel_config.py",
    "megatron/core/distributed/fsdp/mcore_fsdp_adapter.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/distributed_data_parallel_config.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/megatron_fsdp.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/offload.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/param_and_grad_buffer.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/utils.py",
    "megatron/core/models/gpt/gpt_model.py",
    "megatron/core/optimizer/__init__.py",
    "megatron/core/optimizer/clip_grads.py",
    "megatron/core/optimizer/cpu_offloading/fsdp_adam.py",
    "megatron/core/optimizer/distrib_optimizer.py",
    "megatron/core/optimizer/optimizer.py",
    "megatron/core/optimizer/optimizer_config.py",
    "megatron/core/pipeline_parallel/fine_grained_activation_offload.py",
    "megatron/core/pipeline_parallel/layer_by_layer_cuda_graphs.py",
    "megatron/core/pipeline_parallel/schedules.py",
    "megatron/core/tensor_parallel/random.py",
    "megatron/core/transformer/transformer_config.py",
    "megatron/training/layer_by_layer_workload.py",
)
_LM_IMPLEMENT_SOURCE_FILES = (
    "megatron/core/distributed/fsdp/src/megatron_fsdp/priority_copy.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/gpu_priority_copy.py",
    "megatron/core/distributed/fsdp/src/megatron_fsdp/storage_queue.py",
    "megatron/core/pipeline_parallel/rdma_ssd.py",
    "megatron/core/transformer/moe/moe_layer.py",
    "megatron/core/transformer/transformer_layer.py",
    "megatron/training/arguments.py",
)
_LM_EXPERT_SOURCE_FILES = (
    "megatron/core/transformer/moe/fused_a2a.py",
    "megatron/core/transformer/moe/router.py",
    "megatron/core/transformer/moe/token_dispatcher.py",
)
_CASE_SCRIPTS = tuple(
    f"{_EXAMPLE_DIR}/01-baseline/{name}"
    for name in (
        "01_param_gpu_act_gpu_opt_gpu.sh",
        "02_param_cpu_act_gpu_opt_gpu.sh",
        "03_param_cpu_act_cpu_opt_gpu.sh",
        "04_param_cpu_act_cpu_opt_cpu.sh",
        "05_param_cpu_act_cpu_opt_cpu_overlap.sh",
        "06_param_nvme_act_cpu_opt_cpu_overlap.sh",
        "07_param_nvme_act_nvme_opt_cpu_overlap.sh",
        "08_param_cpu_act_nvme_opt_cpu_overlap.sh",
        "offload_common.sh",
    )
)
_RESULT_PREFIX = "LAYER_BY_LAYER_RESULT "
_RESOURCE_ERRORS = {
    "gpu_oom": re.compile(
        r"cuda out of memory|cuda error: out of memory|cublas_status_alloc_failed", re.I
    ),
    "cpu_oom": re.compile(
        r"defaultcpuallocator: (?:can't|not enough memory)|std::bad_alloc|\bMemoryError\b", re.I
    ),
    "nvme_full": re.compile(r"no space left on device|disk quota exceeded", re.I),
}
_RESULT_COLUMNS = (
    "layers",
    "parameter_tier",
    "activation_tier",
    "activation_nvme_backend",
    "optimizer_tier",
    "optimizer_backend",
    "overlap_cpu_optimizer",
    "cuda_graph_level",
    "grouped_training",
    "gradient_checkpoint_tier",
    "cuda_graph_replay_steps",
    "cuda_graph_replays",
    "status",
    "returncode",
    "steps",
    "loss",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "schedule",
    "parameter_backend",
    "copy_priority_backend",
    "fsdp_strategy",
    "fsdp_cpu_offload",
    "world_size",
    "log",
    "num_moe_experts",
    "expert_model_parallel_size",
    "moe_token_dispatcher_type",
    "moe_flex_dispatcher_backend",
)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _module_source(module: str) -> Path | None:
    # Resolve the installed files without importing the GPU-dependent modules.
    parts = module.split(".")
    spec = find_spec(parts[0])
    for end in range(2, len(parts) + 1):
        if spec is None or spec.submodule_search_locations is None:
            return None
        fullname = ".".join(parts[:end])
        # An editable install can resolve a child via a meta path finder.
        search_paths = list(spec.submodule_search_locations)
        spec = None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            if find is not None:
                # PathFinder already has the parent paths. A qualified lookup
                # would make namespace packages consult an unimported parent.
                name = parts[end - 1] if finder is PathFinder else fullname
                spec = find(name, search_paths, None)
                if spec is not None:
                    break
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve()


def _megatron_source_hashes(paths: tuple[str, ...]) -> dict[str, str]:
    # Source evidence is optional, for example for a wheel with only bytecode.
    hashes = {}
    for path in paths:
        module = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        try:
            source = _module_source(module)
            if source is not None and source.suffix == ".py":
                hashes[f"megatron-lm/{path}"] = hashlib.sha256(source.read_bytes()).hexdigest()
        except (ImportError, KeyError, OSError, ValueError):
            continue
    return hashes


def _megatron_distribution() -> tuple[str | None, str | None]:
    """Read package provenance when the installer supplied it."""
    try:
        package = distribution("megatron-core")
        version = package.version
    except (PackageNotFoundError, OSError):
        return None, None
    try:
        direct_url = json.loads(package.read_text("direct_url.json") or "{}")
        revision = direct_url.get("vcs_info", {}).get("commit_id")
    except (AttributeError, OSError, ValueError):
        revision = None
    return version, revision


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvme-dir", "--nvme", type=Path, help="existing local directory for NVMe storage")
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="new output directory (default: unique directory under ./results)",
    )
    parser.add_argument(
        "--layers", type=_positive, nargs="+", default=[8], help="depths to attempt"
    )
    parser.add_argument("--model-type", choices=("dense", "expert"), default="dense")
    parser.add_argument("--num-experts", type=_positive, help="routed experts per layer (expert default: 16)")
    parser.add_argument("--seq-length", type=_positive, default=4096)
    parser.add_argument("--micro-batch-size", type=_positive, default=1)
    parser.add_argument(
        "--microbatches", type=_positive, default=4, help="micro-batches per rank per step"
    )
    parser.add_argument("--steps", type=_positive)
    parser.add_argument(
        "--parameter-tier", type=lambda tier: tier.removesuffix("_param"), choices=_PLACEMENTS, default="gpu"
    )
    parser.add_argument(
        "--activation-tier", type=lambda tier: tier.removesuffix("_act"), choices=_PLACEMENTS, default="gpu"
    )
    parser.add_argument("--activation-nvme-backend", choices=("native", "deepspeed", "rdma"), default="native")
    parser.add_argument("--optimizer-tier", choices=_PLACEMENTS, default="gpu")
    parser.add_argument("--cuda-graph-level", type=int, choices=range(4), default=0)
    parser.add_argument("--cpu-optimizer", choices=("torch", "grace_adam"), default="torch")
    parser.add_argument(
        "--overlap-cpu-optimizer", action="store_true", help="start GraceAdam when its CPU main gradients are ready"
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--cpu-threads", type=_positive, default=32)
    parser.add_argument("--profile", choices=("none", "nsys"), default="none")
    parser.add_argument("--nsys-version", default=_NSYS_VERSION)
    parser.add_argument("--nsys-cuda-graph-trace", choices=("graph", "node"), help="Nsight CUDA Graph granularity")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--implementation-case", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--profile-start", type=int, help="first profiled step, zero-based")
    parser.add_argument("--profile-end", type=int, help="exclusive end of the capture")
    parser.add_argument("--tiny", action="store_true", help="use the small smoke model")
    parser.add_argument(
        "--single-case-layout", action="store_true", help="use node-level files for one depth"
    )
    parser.add_argument("--nnodes", type=_positive, default=1, help="number of compute trays")
    parser.add_argument("--gpu-per-node", type=_positive, help="available GPUs per compute tray")
    parser.add_argument("--use-gpu-per-node", type=_positive, help="GPUs to use on each compute tray")
    parser.add_argument("--gpu-ids", help="comma-separated ordinals within the current CUDA device visibility")
    parser.add_argument("--node-rank", type=int, help="zero-based tray rank")
    parser.add_argument("--master-addr", help="rendezvous host in a multi-node case")
    parser.add_argument("--master-port", type=_positive, default=29500)
    parser.add_argument("--prepare-case", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--dry-run", action="store_true", help="show commands without writing or launching"
    )
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 5 if args.cuda_graph_level else 3
    if any(value.startswith("layer_by_layer.cuda_graph_level=") for value in args.override):
        parser.error("use --cuda-graph-level to select layer-by-layer graph capture")
    if args.parameter_tier == "nvme" and args.optimizer_tier == "gpu":
        parser.error("--parameter-tier nvme requires --optimizer-tier cpu or nvme")
    if args.activation_nvme_backend != "native" and args.activation_tier != "nvme":
        parser.error("an alternate activation SSD backend requires --activation-tier nvme")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.nsys_version):
        parser.error("--nsys-version must have format YEAR.MINOR.PATCH")
    if args.nsys_cuda_graph_trace is not None and args.profile != "nsys":
        parser.error("--nsys-cuda-graph-trace requires --profile nsys")
    if any("=" not in override or not override.split("=", 1)[0] for override in args.override):
        parser.error("--override expects KEY=VALUE")
    overrides = dict(value.split("=", 1) for value in args.override)
    try:
        args.recompute_group_size = _positive(overrides.get("layer_by_layer.recompute_group_size", "1"))
    except (ValueError, argparse.ArgumentTypeError):
        parser.error("layer_by_layer.recompute_group_size must be a positive integer")
    grouped_training = overrides.get("layer_by_layer.grouped_training", "false").lower()
    if grouped_training not in ("true", "false"):
        parser.error("layer_by_layer.grouped_training must be true or false")
    args.grouped_training = grouped_training == "true"
    if args.grouped_training and (args.cuda_graph_level != 2 or args.recompute_group_size <= 1):
        parser.error("Grouped training requires CUDA Graph level 2 and group size greater than one")
    if args.grouped_training and args.activation_nvme_backend != "native":
        parser.error("Grouped training requires native I/O for NVMe activations")
    args.gradient_checkpoint_tier = overrides.get("layer_by_layer.gradient_checkpoint_tier", "cpu")
    if args.gradient_checkpoint_tier not in ("gpu", "cpu", "nvme"):
        parser.error("layer_by_layer.gradient_checkpoint_tier must be gpu, cpu, or nvme")
    if args.gradient_checkpoint_tier != "cpu" and not args.grouped_training:
        parser.error("Changing the gradient checkpoint tier requires grouped training")
    if args.gradient_checkpoint_tier == "nvme" and args.activation_tier != "nvme":
        parser.error("NVMe gradient checkpoints require NVMe activations")
    if _uses_nvme(args) and args.nvme_dir is None:
        parser.error("NVMe requires --nvme-dir")
    args.copy_priority_backend = overrides.get("layer_by_layer.copy_priority_backend")
    if args.copy_priority_backend not in (None, "cpu", "gpu"):
        parser.error("layer_by_layer.copy_priority_backend must be cpu or gpu")
    if args.recompute_group_size > 1 and args.cuda_graph_level in (1, 3):
        parser.error("Grouped checkpoints support eager or CUDA Graph level 2")
    args.optimizer_backend = None if args.optimizer_tier == "gpu" else args.cpu_optimizer
    if args.overlap_cpu_optimizer and (args.parameter_tier == "gpu" or args.optimizer_backend != "grace_adam"):
        parser.error(
            "--overlap-cpu-optimizer requires --parameter-tier cpu or nvme, "
            "--optimizer-tier cpu or nvme, and --cpu-optimizer grace_adam"
        )
    if len(set(args.layers)) != len(args.layers):
        parser.error("--layers must contain distinct values")
    if args.single_case_layout and (len(args.layers) != 1 or args.results_dir is None):
        parser.error("--single-case-layout requires exactly one depth and --results-dir")
    if args.prepare_case and not args.single_case_layout:
        parser.error("--prepare-case requires --single-case-layout")
    if args.gpu_ids is not None:
        if not args.single_case_layout or args.gpu_per_node is not None or args.use_gpu_per_node is not None:
            parser.error("--gpu-ids requires --single-case-layout and selects the GPUs directly")
        if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpu_ids):
            parser.error("--gpu-ids must be a comma-separated list of GPU ordinals")
        ordinals = [int(value) for value in args.gpu_ids.split(",")]
        if len(set(ordinals)) != len(ordinals):
            parser.error("--gpu-ids must contain distinct ordinals")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            devices = [str(ordinal) for ordinal in ordinals]
        else:
            available = [device.strip() for device in visible.split(",")]
            if max(ordinals) >= len(available):
                parser.error("A requested GPU ordinal is outside CUDA_VISIBLE_DEVICES")
            devices = [available[ordinal] for ordinal in ordinals]
            if any(device in {"", "-1"} for device in devices) or len(set(devices)) != len(devices):
                parser.error("The selected CUDA_VISIBLE_DEVICES entries must be distinct visible GPUs")
        args.nproc_per_node = len(devices)
        args.cuda_visible_devices = ",".join(devices)
    elif args.gpu_per_node is None:
        if args.nnodes > 1 or args.use_gpu_per_node is not None:
            parser.error("a custom GPU topology requires --gpu-per-node or --gpu-ids")
        args.nproc_per_node = _DEFAULT_GPUS_PER_NODE
        args.cuda_visible_devices = None
    else:
        if not args.single_case_layout:
            parser.error("--gpu-per-node requires --single-case-layout")
        args.nproc_per_node = args.use_gpu_per_node or args.gpu_per_node
        if args.nproc_per_node > args.gpu_per_node:
            parser.error("--use-gpu-per-node cannot exceed --gpu-per-node")
        args.cuda_visible_devices = ",".join(str(gpu) for gpu in range(args.nproc_per_node))
    args.world_size = args.nnodes * args.nproc_per_node
    args.expert_config = {}
    if args.model_type == "expert":
        num_experts = args.num_experts or _DEFAULT_NUM_EXPERTS
        if num_experts < _EXPERT_ROUTER_TOPK or num_experts % _EXPERT_PARALLEL_SIZE:
            parser.error("--num-experts must be at least 8 and a multiple of 4 for the expert baseline")
        if args.world_size % _EXPERT_PARALLEL_SIZE:
            parser.error("the EP=4 expert baseline requires a total GPU count divisible by 4")
        args.expert_config = {
            "num_moe_experts": num_experts,
            "expert_model_parallel_size": _EXPERT_PARALLEL_SIZE,
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "hybridep",
        }
    elif args.num_experts is not None:
        parser.error("--num-experts requires --model-type expert")
    if args.nnodes > 1:
        if args.node_rank is None or not 0 <= args.node_rank < args.nnodes:
            parser.error("multi-node cases require 0 <= --node-rank < --nnodes")
        if not args.master_addr or args.master_port > 65535:
            parser.error("multi-node cases require --master-addr and --master-port in [1, 65535]")
    elif args.node_rank is not None or args.master_addr is not None:
        parser.error("rendezvous options require multiple nodes")
    if args.profile == "nsys":
        if args.profile_start is None:
            args.profile_start = min(7, args.steps - 1)
        if args.profile_end is None:
            args.profile_end = args.profile_start + 1
        if not 0 <= args.profile_start < args.profile_end <= args.steps:
            parser.error("profiling requires 0 <= profile-start < profile-end <= steps")
    elif args.profile_start is not None or args.profile_end is not None:
        parser.error("--profile-start and --profile-end require --profile nsys")
    return args


def _nsys_launcher(*args: str) -> bytes:
    try:
        return subprocess.check_output(["bash", str(_BASH_LAUNCHER), *args], cwd=_REPO, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode(errors="replace").strip() or "Nsight Systems launch failed.") from exc


def _profile_report(args: argparse.Namespace, layers: int, results: Path) -> Path:
    model = "qwen35_tiny" if args.tiny else "qwen35_27b"
    if not args.tiny and "model.hf_model_id=Qwen/Qwen3.8-27B" in getattr(args, "override", ()):
        model = "qwen38_27b"
    if args.expert_config:
        model = (
            f"qwen35_35b_a3b{'_tiny' if args.tiny else ''}"
            f"-experts_{args.expert_config['num_moe_experts']}-ep_{_EXPERT_PARALLEL_SIZE}-hybridep"
        )
    seq = f"{args.seq_length // 1024}k" if args.seq_length % 1024 == 0 else str(args.seq_length)
    gbs = args.micro_batch_size * args.microbatches * args.world_size
    topology = f"-gpus_{args.world_size}-nodes_{args.nnodes}" if (
        args.gpu_per_node is not None or getattr(args, "cuda_visible_devices", None) is not None
    ) else ""
    overlap = "-opt_overlap" if args.overlap_cpu_optimizer else ""
    activation_aio = "-act_aio_deepspeed" if args.activation_nvme_backend == "deepspeed" else ""
    gradient_checkpoint = f"-grad_ckpt_{args.gradient_checkpoint_tier}" if args.grouped_training else ""
    graph_tag = f"level{args.cuda_graph_level}" if args.cuda_graph_level else "off"
    return results / (
        f"{model}-lbl-layers_{layers}-attn_full-bf16-cg_{graph_tag}-tp_1-cp_1-pp_1-dp_{args.world_size}{topology}"
        f"-mbs_{args.micro_batch_size}-gbs_{gbs}-seq_{seq}-iters_{args.steps}"
        f"-param_{args.parameter_tier}-act_{args.activation_tier}-opt_{args.optimizer_tier}"
        f"{overlap}{activation_aio}{gradient_checkpoint}.nsys-rep"
    )


def _numa_worker(args: argparse.Namespace) -> tuple[str, list[str]]:
    # Keep the existing numarun mapping for one full four-GPU tray.
    if args.nnodes > 1 or args.nproc_per_node != _DEFAULT_GPUS_PER_NODE:
        return "inherited", []
    if shutil.which("numarun"):
        return "numarun", ["numarun"]
    if shutil.which("numactl"):
        local_wrapper = _REPO / ".cache/numarun"
        if local_wrapper.is_file() and os.access(local_wrapper, os.R_OK):
            return "repo-numarun", ["bash", str(local_wrapper)]
        return "numactl", ["numactl", "--localalloc"]
    return "unbound", []


def _command(
    args: argparse.Namespace,
    layers: int,
    scratch: Path | None,
    report: Path,
    worker_overrides: dict[str, str] | None = None,
) -> list[str]:
    python = sys.executable
    config_path = report.parent / ("config.yaml" if args.single_case_layout else f"layers-{layers}.config.yaml")
    tensorboard_dir = report.parent / ("tensorboard" if args.single_case_layout else f"layers-{layers}.tensorboard")
    _, numa_wrapper = _numa_worker(args)
    torchrun_topology = [f"--nnodes={args.nnodes}", f"--nproc-per-node={args.nproc_per_node}"]
    if args.nnodes > 1:
        torchrun_topology += [
            f"--node-rank={args.node_rank}",
            f"--master-addr={args.master_addr}",
            f"--master-port={args.master_port}",
        ]
    else:
        torchrun_topology.append("--standalone")
    gpu_env = []
    if args.cuda_visible_devices is not None:
        # With an inherited mask, keep the addressing order used by its owner.
        if args.gpu_ids is None or "CUDA_VISIBLE_DEVICES" not in os.environ:
            gpu_env.append("CUDA_DEVICE_ORDER=PCI_BUS_ID")
        gpu_env.append(f"CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}")
    worker_env = []
    if args.optimizer_backend is not None:
        worker_env = ["env", f"OMP_NUM_THREADS={args.cpu_threads}", "OMP_DYNAMIC=FALSE", "OMP_PROC_BIND=FALSE"]
    if args.overlap_cpu_optimizer:
        worker_env.append(f"MEGATRON_GRACEADAM_OMP_THREADS={args.cpu_threads}")
    command = [
        python,
        "-m",
        "torch.distributed.run",
        *torchrun_topology,
        "--no-python",
        *numa_wrapper,
        *worker_env,
        python,
        str(_REPO / _RECIPE_RUNNER),
        "--recipe",
        _EXPERT_RECIPE if args.expert_config else _DENSE_RECIPE,
        "--mode",
        "pretrain",
        "--dataset",
        "mock",
        f"model.num_layers={layers}",
        "model.linear_attention_freq=1",
        f"dataset.seq_length={args.seq_length}",
        f"train.micro_batch_size={args.micro_batch_size}",
        f"train.global_batch_size={args.micro_batch_size * args.microbatches * args.world_size}",
        f"train.train_iters={args.steps}",
        f"layer_by_layer.parameter_tier={args.parameter_tier}",
        f"layer_by_layer.activation_tier={args.activation_tier}",
        f"layer_by_layer.optimizer_tier={args.optimizer_tier}",
        "logger.log_interval=1",
        "logger.log_throughput=true",
        "logger.log_throughput_to_tensorboard=true",
        "logger.throughput_window_size=2",
        f"logger.tensorboard_dir={json.dumps(str(tensorboard_dir))}",
        f"logger.save_config_filepath={json.dumps(str(config_path))}",
    ]
    if getattr(args, "deterministic", False):
        command.append("--deterministic")
    if args.cuda_graph_level:
        command.append(f"layer_by_layer.cuda_graph_level={args.cuda_graph_level}")
    command.extend(f"model.{name}={value}" for name, value in args.expert_config.items())
    if args.tiny:
        command.append("layer_by_layer.tiny=true")
    if args.learning_rate is not None:
        command.append(f"optimizer.lr={args.learning_rate}")
    if args.optimizer_backend is not None:
        command.extend(
            (f"layer_by_layer.cpu_optimizer={args.cpu_optimizer}", f"layer_by_layer.cpu_threads={args.cpu_threads}")
        )
    if args.overlap_cpu_optimizer:
        command.append("layer_by_layer.overlap_cpu_optimizer=true")
    if args.activation_nvme_backend != "native":
        command.append(f"layer_by_layer.activation_nvme_backend={args.activation_nvme_backend}")
    if scratch is not None:
        command.append(f"layer_by_layer.nvme_dir={json.dumps(str(scratch))}")
    command.extend(getattr(args, "override", ()))
    if args.profile == "nsys":
        command.extend(
            (
                "profiling.use_nsys_profiler=true",
                f"profiling.profile_step_start={args.profile_start}",
                f"profiling.profile_step_end={args.profile_end}",
            )
        )
        if args.cuda_visible_devices is not None:
            # The recipe defaults to ranks 0-3. Every tray needs a capture at larger world sizes.
            command.append("profiling.profile_ranks=[]")
        if args.optimizer_backend == "grace_adam" or getattr(args, "implementation_case", False):
            command.append("profiling.nvtx_ranges=true")
        prof = _nsys_launcher(
            "--nsys-command", getattr(args, "nsys_version", _NSYS_VERSION), str(report.with_suffix(""))
        )
        profile_command = list(map(os.fsdecode, prof.split(b"\0")[:-1]))
        if args.nsys_cuda_graph_trace is not None:
            profile_command.append(f"--cuda-graph-trace={args.nsys_cuda_graph_trace}")
        command = [*profile_command, *command]
    return [
        "env",
        "-u",
        "NCCL_DEBUG_SUBSYS",
        "-u",
        "NCCL_DEBUG_FILE",
        "NCCL_DEBUG=WARN",
        "PYTHONUNBUFFERED=1",
        *gpu_env,
        *(f"{key}={value}" for key, value in (worker_overrides or {}).items()),
        *command,
    ]


def _read_result(
    log_path: Path,
    returncode: int,
    layers: int,
    *,
    steps: int,
    parameter_tier: str,
    activation_tier: str,
    activation_nvme_backend: str,
    optimizer_tier: str,
    optimizer_backend: str | None,
    overlap_cpu_optimizer: bool,
    expect_result: bool,
    world_size: int,
    expert_config: dict[str, int | str],
    cuda_graph_level: int = 0,
    microbatches: int = 1,
    recompute_group_size: int = 1,
    grouped_training: bool = False,
    gradient_checkpoint_tier: str = "cpu",
    copy_priority_backend: str | None = None,
) -> dict:
    result = {
        "layers": layers,
        **expert_config,
        "parameter_tier": parameter_tier,
        "activation_tier": activation_tier,
        "activation_nvme_backend": activation_nvme_backend,
        "optimizer_tier": optimizer_tier,
        "optimizer_backend": optimizer_backend,
        "overlap_cpu_optimizer": overlap_cpu_optimizer,
        "cuda_graph_level": cuda_graph_level,
        "status": "failed",
        "returncode": returncode,
        "log": log_path.name,
    }
    resource_errors = set()
    records = []
    with log_path.open(encoding="utf-8") as log:
        for line in log:
            _, marker, payload = line.partition(_RESULT_PREFIX)
            if marker:
                try:
                    records.append(json.loads(payload))
                except ValueError:
                    records.append(None)
            resource_errors.update(
                name for name, pattern in _RESOURCE_ERRORS.items() if pattern.search(line)
            )
    if returncode:
        if len(resource_errors) == 1:
            result["status"] = resource_errors.pop()
        return result
    if not expect_result:
        result["status"] = "worker_completed"
        return result
    result["status"] = "invalid_result"
    if len(records) != 1 or not isinstance(records[0], dict):
        return result
    metrics = records[0]
    actual_copy_backend = metrics.get("copy_priority_backend")
    actual_grouped_training = metrics.get("grouped_training", False)
    actual_gradient_checkpoint_tier = metrics.get("gradient_checkpoint_tier", None if grouped_training else "cpu")
    replay_steps = metrics.get("cuda_graph_replay_steps", 0)
    replays = metrics.get("cuda_graph_replays", 0)
    warmup_steps = metrics.get("cuda_graph_warmup_steps", 0)
    groups = (layers + recompute_group_size - 1) // recompute_group_size
    # Grouped training replays each group's forward and backward per microbatch.
    level_two_replays = 2 * groups * microbatches if grouped_training else 3 * layers - groups
    expected_replays = {0: 0, 1: 1, 2: level_two_replays, 3: 2 * layers * microbatches}[cuda_graph_level]
    valid_replays = (
        type(replay_steps) is int
        and type(replays) is int
        and type(warmup_steps) is int
        and replays == replay_steps * expected_replays
        and (0 < warmup_steps < steps and replay_steps == steps - warmup_steps
             if cuda_graph_level else (warmup_steps, replay_steps, replays) == (0, 0, 0))
    )
    loss = metrics.get("loss")
    allocated = metrics.get("peak_allocated_bytes")
    reserved = metrics.get("peak_reserved_bytes")
    actual_optimizer = metrics.get("optimizer_backend")
    offload = metrics.get("fsdp_cpu_offload")
    layerwise_grace_adam = optimizer_tier != "gpu" and optimizer_backend == "grace_adam"
    expected_cpu_accumulation = optimizer_tier != "gpu" and not layerwise_grace_adam
    expected_offload = []
    if optimizer_tier != "gpu":
        expected_offload.extend(("gradient", "optimizer"))
    if parameter_tier != "gpu":
        expected_offload.append("weight")
    expected_model = expert_config or {"num_moe_experts": None}
    if (
        metrics.get("schedule") == "layer_by_layer"
        and metrics.get("parameter_backend") == "megatron_fsdp"
        and metrics.get("fsdp_strategy") == "optim_grads_params"
        and metrics.get("world_size") == world_size
        and all(metrics.get(key) == value for key, value in expected_model.items())
        and isinstance(offload, list)
        and all(isinstance(component, str) for component in offload)
        and sorted(offload) == expected_offload
        and (optimizer_tier == "gpu" or metrics.get("fsdp_cpu_grad_accumulation") is expected_cpu_accumulation)
        and metrics.get("layers") == layers
        and metrics.get("steps") == steps
        and metrics.get("cuda_graph_level", 0) == cuda_graph_level
        and metrics.get("recompute_group_size", 1) == recompute_group_size
        and actual_grouped_training is grouped_training
        and actual_gradient_checkpoint_tier == gradient_checkpoint_tier
        and (copy_priority_backend is None or actual_copy_backend == copy_priority_backend)
        and valid_replays
        and metrics.get("parameter_tier") == parameter_tier
        and metrics.get("activation_tier") == activation_tier
        and metrics.get("activation_nvme_backend", "native") == activation_nvme_backend
        and metrics.get("optimizer_tier") == optimizer_tier
        and metrics.get("fsdp_nvme_weights_only", False) is (parameter_tier == "nvme" and optimizer_tier == "cpu")
        and isinstance(actual_optimizer, str)
        and bool(actual_optimizer.strip())
        and (optimizer_backend is None or actual_optimizer == optimizer_backend)
        and (not layerwise_grace_adam or metrics.get("fsdp_layer_by_layer_cpu_optimizer") is True)
        and metrics.get("fsdp_layer_by_layer_overlap_cpu_optimizer", False) is overlap_cpu_optimizer
        and (not overlap_cpu_optimizer or metrics.get("clip_grad") == 0.0)
        and type(loss) in (float, int)
        and math.isfinite(loss)
        and type(allocated) is int
        and type(reserved) is int
        and 0 < allocated <= reserved
    ):
        result.update(
            status="passed",
            steps=steps,
            grouped_training=actual_grouped_training,
            gradient_checkpoint_tier=actual_gradient_checkpoint_tier,
            cuda_graph_replay_steps=replay_steps,
            cuda_graph_replays=replays,
            loss=loss,
            peak_allocated_bytes=allocated,
            peak_reserved_bytes=reserved,
            optimizer_backend=actual_optimizer,
            schedule=metrics["schedule"],
            parameter_backend=metrics["parameter_backend"],
            copy_priority_backend=actual_copy_backend,
            fsdp_strategy=metrics["fsdp_strategy"],
            fsdp_cpu_offload=",".join(expected_offload),
            world_size=world_size,
        )
    return result


def _host_info(nvme_dir: Path | None) -> str:
    commands = [["df", "-h"]]
    if nvme_dir is not None:
        commands.append(["df", "-h", "--", str(nvme_dir)])
    commands.extend((["ip", "addr"], ["free", "-h"]))
    lines = [f"Host: {socket.gethostname()}"]
    for command in commands:
        lines.append(f"\n$ {shlex.join(command)}")
        try:
            result = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=False
            )
        except OSError as exc:
            lines.append(str(exc))
            continue
        lines.append(result.stdout.rstrip())
        if result.returncode:
            lines.append(f"Exit status: {result.returncode}")
    return "\n".join(lines) + "\n"


def _write_launch(
    args: argparse.Namespace,
    results: Path,
    nvme_dir: Path | None,
    worker_overrides: dict[str, str],
    nsys_version: str | None,
    source_metadata: dict[str, str | None],
) -> None:
    model = "Qwen/Qwen3.5-35B-A3B-Base" if args.expert_config else "Qwen/Qwen3.5-27B"
    overrides = dict(value.split("=", 1) for value in args.override)
    launch = {
        "model": overrides.get("model.hf_model_id", model),
        "recipe": _EXPERT_RECIPE if args.expert_config else _DENSE_RECIPE,
        "model_type": args.model_type,
        **args.expert_config,
        "dtype": "bf16",
        "num_layers": args.layers[0],
        "attention": "full",
        "linear_attention_freq": 1,
        "tiny": args.tiny,
        "schedule": "layer_by_layer",
        "fully_sharded": True,
        "data_parallel_size": args.world_size,
        "pipeline_model_parallel_size": 1,
        "tensor_model_parallel_size": 1,
        "context_parallel_size": 1,
        "seq_length": args.seq_length,
        "micro_batch_size": args.micro_batch_size,
        "global_batch_size": args.micro_batch_size * args.microbatches * args.world_size,
        "num_microbatches": args.microbatches,
        "train_iters": args.steps,
        "gpu_count": args.world_size,
        "gpu_per_node": args.gpu_per_node,
        "gpu_ids": args.gpu_ids,
        "nnodes": args.nnodes,
        "node_rank": args.node_rank or 0,
        "nproc_per_node": args.nproc_per_node,
        "host": socket.gethostname(),
        "cuda_visible_devices": args.cuda_visible_devices or os.environ.get("CUDA_VISIBLE_DEVICES"),
        "numa_mode": _numa_worker(args)[0],
        "parameter_tier": args.parameter_tier,
        "activation_tier": args.activation_tier,
        "activation_nvme_backend": args.activation_nvme_backend,
        "optimizer_tier": args.optimizer_tier,
        "optimizer_backend": args.optimizer_backend,
        "overlap_cpu_optimizer": args.overlap_cpu_optimizer,
        "recipe_overrides": args.override,
        "recompute_group_size": args.recompute_group_size,
        "grouped_training": args.grouped_training,
        "gradient_checkpoint_tier": args.gradient_checkpoint_tier,
        "copy_priority_backend": getattr(args, "copy_priority_backend", None),
        "cpu_threads": args.cpu_threads if args.optimizer_backend is not None else None,
        "nvme_path": str(nvme_dir) if nvme_dir is not None else None,
        "profile": args.profile,
        "profile_start": args.profile_start,
        "profile_end": args.profile_end,
        "nsys_version": nsys_version,
        "nsys_cuda_graph_trace": args.nsys_cuda_graph_trace,
        "nsys_report": _profile_report(args, args.layers[0], results).name if nsys_version else None,
        "gpu_metrics_hz": None,
        "cuda_device_max_connections": worker_overrides.get("CUDA_DEVICE_MAX_CONNECTIONS"),
        "cuda_device_max_copy_connections": worker_overrides.get("CUDA_DEVICE_MAX_COPY_CONNECTIONS"),
        "gloo_socket_ifname": worker_overrides["GLOO_SOCKET_IFNAME"],
        "nccl_socket_ifname": worker_overrides["NCCL_SOCKET_IFNAME"],
        "cuda_graph": f"level{args.cuda_graph_level}" if args.cuda_graph_level else "off",
        "cuda_graph_level": args.cuda_graph_level,
        **source_metadata,
    }
    (results / "launch.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")


def _case_command(
    args: argparse.Namespace,
    layers: int,
    results: Path,
    scratch: Path | None,
    worker_overrides: dict[str, str],
) -> tuple[Path, list[str]]:
    log_name, command_name = (
        ("train.log", "command.txt")
        if args.single_case_layout
        else (f"layers-{layers}.log", f"layers-{layers}.command.txt")
    )
    log_path = results / log_name
    command = _command(args, layers, scratch, _profile_report(args, layers, results), worker_overrides)
    (results / command_name).write_text(shlex.join(command) + "\n", encoding="utf-8")
    _LOG.info("Running %d layers. Log at %s", layers, log_path)
    return log_path, command


def _run_case(
    args: argparse.Namespace,
    layers: int,
    results: Path,
    nvme_dir: Path | None,
    worker_overrides: dict[str, str],
) -> dict:
    scratch_dir = (
        tempfile.TemporaryDirectory(prefix=f"layer-by-layer-{layers}-", dir=nvme_dir)
        if nvme_dir is not None
        else nullcontext()
    )
    with scratch_dir as scratch:
        log_path, command = _case_command(args, layers, results, Path(scratch) if scratch else None, worker_overrides)
        with log_path.open("w", encoding="utf-8") as log:
            returncode = subprocess.run(
                command,
                cwd=_REPO,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
    return _collect_case(args, layers, results, log_path, returncode)


def _collect_case(args: argparse.Namespace, layers: int, results: Path, log_path: Path, returncode: int) -> dict:
    case = _read_result(
        log_path,
        returncode,
        layers,
        steps=args.steps,
        parameter_tier=args.parameter_tier,
        activation_tier=args.activation_tier,
        activation_nvme_backend=args.activation_nvme_backend,
        optimizer_tier=args.optimizer_tier,
        optimizer_backend=args.optimizer_backend,
        overlap_cpu_optimizer=args.overlap_cpu_optimizer,
        expect_result=args.node_rank in (None, 0),
        world_size=args.world_size,
        expert_config=args.expert_config,
        cuda_graph_level=args.cuda_graph_level,
        microbatches=args.microbatches,
        recompute_group_size=args.recompute_group_size,
        grouped_training=args.grouped_training,
        gradient_checkpoint_tier=args.gradient_checkpoint_tier,
        copy_priority_backend=getattr(args, "copy_priority_backend", None),
    )
    if args.profile == "nsys" and case["status"] in ("passed", "worker_completed"):
        report = _profile_report(args, layers, results)
        if not report.is_file() or report.stat().st_size == 0:
            _LOG.error("Missing or empty Nsight Systems report: %s", report)
            case["status"] = "invalid_profile"
    return case


def _write_run_info(results: Path, case: dict, worker_overrides: dict[str, str], nsys_version: str | None) -> int:
    status = 0 if case["status"] in ("passed", "worker_completed") else case["returncode"] or 1
    info = [
        f"case_status={case['status']}",
        f"returncode={case['returncode']}",
        f"gloo_socket_ifname={worker_overrides['GLOO_SOCKET_IFNAME']}",
        f"nccl_socket_ifname={worker_overrides['NCCL_SOCKET_IFNAME']}",
    ]
    if nsys_version:
        info.append(f"nsys_version={nsys_version}")
    info.append(f"status={status}")
    (results / "run_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    return status


def _prepare_case(
    args: argparse.Namespace,
    results: Path,
    nvme_dir: Path | None,
    worker_overrides: dict[str, str],
    nsys_version: str | None,
) -> None:
    """Hand one validated launch command to the test's Bash launcher."""
    layers = args.layers[0]
    state_dir = args.prepare_case
    scratch = None
    if nvme_dir is not None:
        scratch = Path(tempfile.mkdtemp(prefix=f"layer-by-layer-{layers}-", dir=nvme_dir))
        try:
            (state_dir / "scratch").write_text(f"{scratch}\n", encoding="utf-8")
        except OSError:
            scratch.rmdir()
            raise
    log_path, command = _case_command(args, layers, results, scratch, worker_overrides)
    state = {
        "results": str(results),
        "layers": layers,
        "nnodes": args.nnodes,
        "gpu_per_node": args.gpu_per_node,
        "cuda_visible_devices": args.cuda_visible_devices,
        "override": args.override,
        "world_size": args.world_size,
        "node_rank": args.node_rank,
        "steps": args.steps,
        "microbatches": args.microbatches,
        "micro_batch_size": args.micro_batch_size,
        "seq_length": args.seq_length,
        "tiny": args.tiny,
        "expert_config": args.expert_config,
        "parameter_tier": args.parameter_tier,
        "activation_tier": args.activation_tier,
        "activation_nvme_backend": args.activation_nvme_backend,
        "optimizer_tier": args.optimizer_tier,
        "optimizer_backend": args.optimizer_backend,
        "overlap_cpu_optimizer": args.overlap_cpu_optimizer,
        "cuda_graph_level": args.cuda_graph_level,
        "recompute_group_size": args.recompute_group_size,
        "grouped_training": args.grouped_training,
        "gradient_checkpoint_tier": args.gradient_checkpoint_tier,
        "copy_priority_backend": getattr(args, "copy_priority_backend", None),
        "profile": args.profile,
        "worker_overrides": worker_overrides,
        "nsys_version": nsys_version,
    }
    (state_dir / "case.json").write_text(json.dumps(state), encoding="utf-8")
    (state_dir / "command").write_bytes(b"".join(os.fsencode(word) + b"\0" for word in (str(log_path), *command)))


def _finish_case(state_dir: Path, returncode: int) -> int:
    """Validate the worker's output and write the numbered case's summary."""
    state = json.loads((state_dir / "case.json").read_text(encoding="utf-8"))
    state.setdefault("node_rank", None)
    state.setdefault("overlap_cpu_optimizer", False)
    state.setdefault("activation_nvme_backend", "native")
    state.setdefault("gpu_per_node", None)
    state.setdefault("nnodes", 1)
    state.setdefault("world_size", _DEFAULT_GPUS_PER_NODE)
    state.setdefault("expert_config", {})
    state.setdefault("cuda_graph_level", 0)
    state.setdefault("microbatches", 1)
    state.setdefault("recompute_group_size", 1)
    state.setdefault("grouped_training", False)
    state.setdefault("gradient_checkpoint_tier", "cpu")
    args = argparse.Namespace(single_case_layout=True, **state)
    results = Path(args.results)
    case = _collect_case(args, args.layers, results, results / "train.log", returncode)
    with (results / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=_RESULT_COLUMNS)
        writer.writeheader()
        writer.writerow(case)
    status = _write_run_info(results, case, args.worker_overrides, args.nsys_version)
    _LOG.info("%d layers: %s. Results at %s", args.layers, case["status"], results)
    return int(status != 0)


def _uses_nvme(args: argparse.Namespace) -> bool:
    return "nvme" in (args.parameter_tier, args.activation_tier, args.optimizer_tier)


def main() -> int:
    """Run selected depths and report the largest completed case."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if sys.argv[1:2] == ["--finish-case"]:
        return _finish_case(Path(sys.argv[2]), int(sys.argv[3]))
    args = _arguments()
    nvme_dir = args.nvme_dir.absolute() if _uses_nvme(args) else None
    if args.dry_run:
        results = args.results_dir or Path("results/02-layer-by-layer-<unique>")
        try:
            for layers in args.layers:
                scratch = nvme_dir / f"layer-by-layer-{layers}-<unique>" if nvme_dir is not None else None
                report = _profile_report(args, layers, results.absolute())
                _LOG.info("%s", shlex.join(_command(args, layers, scratch, report)))
        except RuntimeError as exc:
            _LOG.error("%s", exc)
            return 2
        return 0
    if nvme_dir is not None and not nvme_dir.is_dir():
        _LOG.error("NVMe directory does not exist: %s", nvme_dir)
        return 2
    host_info = None
    if args.cuda_visible_devices is not None:
        host_info = _host_info(nvme_dir)
        _LOG.info("%s", host_info.rstrip())
    try:
        nsys_version = (
            os.fsdecode(_nsys_launcher("--nsys-version-check", args.nsys_version)).strip()
            if args.profile == "nsys"
            else None
        )
        worker_overrides = (
            resolve_network(os.environ, multi_node=args.nnodes > 1) if args.single_case_layout or nsys_version else {}
        )
    except RuntimeError as exc:
        _LOG.error("%s", exc)
        return 2
    _LOG.info("Training Python | %s", sys.executable)
    if worker_overrides:
        _LOG.info(
            "Socket interfaces | Gloo %s | NCCL %s",
            worker_overrides["GLOO_SOCKET_IFNAME"],
            worker_overrides["NCCL_SOCKET_IFNAME"],
        )
    if nsys_version:
        _LOG.info("%s", nsys_version)
        worker_overrides["NCCL_NVTX_DISABLE"] = "0"
    if args.copy_priority_backend is not None:
        for key in ("CUDA_DEVICE_MAX_CONNECTIONS", "CUDA_DEVICE_MAX_COPY_CONNECTIONS"):
            if key in os.environ:
                worker_overrides[key] = os.environ[key]
    if args.results_dir is None:
        root = Path("results").resolve()
        root.mkdir(parents=True, exist_ok=True)
        results = Path(tempfile.mkdtemp(prefix="02-layer-by-layer-", dir=root))
    else:
        results = args.results_dir.resolve()
        results.mkdir(parents=True, exist_ok=False)
    if host_info is not None:
        (results / "host_info.txt").write_text(host_info, encoding="utf-8")

    bridge_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=_REPO, text=True
    ).strip()
    lm_version, lm_revision = _megatron_distribution()
    (results / "revision.txt").write_text(bridge_revision + "\n", encoding="utf-8")
    (results / "megatron_lm_revision.txt").write_text(
        (lm_revision or "unavailable") + "\n", encoding="utf-8"
    )
    bridge_source_files = _BRIDGE_SOURCE_FILES
    if args.single_case_layout:
        _write_launch(
            args,
            results,
            nvme_dir,
            worker_overrides,
            nsys_version,
            {
                "bridge_dir": str(_REPO),
                "bridge_revision": bridge_revision,
                "python_executable": sys.executable,
                "megatron_core_version": lm_version,
                "megatron_lm_revision": lm_revision,
            },
        )
        bridge_source_files += _CASE_SCRIPTS
    lm_source_files = _LM_SOURCE_FILES + (_LM_EXPERT_SOURCE_FILES if args.expert_config else ())
    if args.grouped_training:
        lm_source_files += ("megatron/core/pipeline_parallel/layer_by_layer_grad_checkpoints.py",)
    if args.implementation_case:
        lm_source_files += _LM_IMPLEMENT_SOURCE_FILES
        bridge_source_files += tuple(
            str(path.relative_to(_REPO))
            for path in sorted((_REPO / _EXAMPLE_DIR / "02-implement").iterdir())
            if path.is_file() and path.suffix in (".py", ".sh")
        )
    source_hashes = {
        f"bridge/{path}": hashlib.sha256((_REPO / path).read_bytes()).hexdigest() for path in bridge_source_files
    }
    source_hashes.update(_megatron_source_hashes(lm_source_files))
    (results / "source_sha256.json").write_text(
        json.dumps(source_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.prepare_case:
        _prepare_case(args, results, nvme_dir, worker_overrides, nsys_version)
        return 0
    largest = None
    had_error = False
    with (results / "summary.csv").open("w", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=_RESULT_COLUMNS)
        writer.writeheader()
        for layers in args.layers:
            case = _run_case(args, layers, results, nvme_dir, worker_overrides)
            writer.writerow(case)
            summary.flush()
            if args.single_case_layout:
                _write_run_info(results, case, worker_overrides, nsys_version)
            _LOG.info("%d layers: %s", layers, case["status"])
            if case["status"] == "passed":
                largest = layers if largest is None else max(largest, layers)
            elif case["status"] not in _RESOURCE_ERRORS:
                had_error = True
    _LOG.info("Largest successful attempted depth: %s. Results at %s", largest, results)
    return int(had_error or largest is None)


if __name__ == "__main__":
    sys.exit(main())
