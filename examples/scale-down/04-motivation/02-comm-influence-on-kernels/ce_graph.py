# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct multicast CE AllGather and graph dependencies for experiments 02 and 04."""

from __future__ import annotations

import ctypes
import os
from functools import partial
from pathlib import Path
from types import ModuleType


def _bind_ce(lib):
    if os.environ.get("NCCL_CE_MC_SELF_IMPORT") != "1" or not hasattr(lib, "ncclMultimemCeAllGather"):
        raise RuntimeError("CE AG requires v4-wait or v5-after-stg with NCCL_CE_MC_SELF_IMPORT=1 before NCCL init")
    ptr = ctypes.c_void_p
    lib.ncclMultimemCeAllGather.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_size_t, ptr, ptr]
    lib.ncclMultimemCeAllGather.restype = ctypes.c_int


def _ce_ag(lib, comm, task, background, *, granularity):
    from ce_multicast import _check_nccl

    # One direct V4 call per AG. Only NCCL splits the shard, inside one ready/complete pair.
    _check_nccl(
        lib,
        lib.ncclMultimemCeAllGather(
            task.send.data_ptr(), task.recv.data_ptr(), task.send.nbytes, granularity, comm, background.cuda_stream
        ),
        "ncclMultimemCeAllGather",
    )


def load_ce_ready() -> ModuleType:
    """Build or reuse the host-only CUDA graph dependency helper."""
    from torch.utils.cpp_extension import CUDA_HOME, load

    # The host helper edits capture dependencies only. It launches no kernel on the GPU.
    return load(
        name="gb200_ce_ready",
        sources=[str(Path(__file__).with_name("ce_ready.cc"))],
        extra_include_paths=[f"{CUDA_HOME}/include"],
        extra_ldflags=[f"-L{CUDA_HOME}/lib64/stubs", "-lcuda"],
    )


def _init_ce(lib, comm, task, background, *, granularity=0):
    edges = load_ce_ready()
    # Initialize the CE window outside capture. In NCCL 2.32.3 the first eager ready
    # value is 1, identical to GRAPH_SYNC_VALUE. Advance both slots to 3/4 so the
    # first graph replay cannot mistake a stale eager flag for a peer arrival.
    _ce_ag(lib, comm, task, background, granularity=granularity)
    _ce_ag(lib, comm, task, background, granularity=granularity)
    background.synchronize()
    return edges


def _serial_calls(calls, compute):
    import torch

    # Materialize record/wait nodes in the graph. An ordinary captured event can
    # collapse into a stream dependency and leave two GEMMs directly adjacent.
    steps = []
    for call in calls:
        if steps:
            done = torch.cuda.Event(external=True)
            steps.extend((partial(done.record, compute), partial(compute.wait_event, done)))
        steps.append(call)
    return steps


def _capture_ce(*, calls, lib, comm, task, compute, background, edges, granularity):
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        background.wait_stream(compute)
        _ce_ag(lib, comm, task, background, granularity=granularity)
        edges.wait_ready(compute.cuda_stream, task.send.data_ptr(), task.send.nbytes, granularity)
        for call in calls:
            call()
        compute.wait_stream(background)
    return graph, None
