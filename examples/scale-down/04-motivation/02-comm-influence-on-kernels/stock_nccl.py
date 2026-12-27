# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stock NCCL 2.32.3 symmetric collectives on the benchmark's registered buffers."""

import ctypes as ct


STOCK_SYNC_EVENTS = {"fork-join": None, "launch-event": "launchCompletionEvent"}


class _CollConfig(ct.Structure):
    # ncclCollConfig_v23200 from v2.32.3-1/src/nccl.h.in, in public ABI order.
    _fields_ = [
        ("size", ct.c_size_t),
        ("magic", ct.c_uint),
        ("version", ct.c_uint),
        ("ext", ct.c_void_p),
        ("minCTAs", ct.c_int),
        ("maxCTAs", ct.c_int),
        ("nvlsCTAs", ct.c_int),
        ("cgaClusterSize", ct.c_int),
        ("algSelection", ct.c_char_p),
        ("forceAlgSelection", ct.c_int),
        ("CTAPolicy", ct.c_int),
        ("userProfilerTag", ct.c_uint64),
        ("launchCompletionEvent", ct.c_void_p),
    ]


def _bind_stock(lib: ct.CDLL, *, stock_sync: str) -> None:
    from ce_multicast import _check_nccl

    version = ct.c_int()
    _check_nccl(lib, lib.ncclGetVersion(ct.byref(version)), "ncclGetVersion")
    if version.value != 23203 or hasattr(lib, "ncclMultimemPlanRecordFirst"):
        raise RuntimeError("Expected stock NCCL 2.32.3")
    if STOCK_SYNC_EVENTS[stock_sync] is not None:
        driver = ct.c_int()
        if ct.CDLL("libcuda.so.1").cuDriverGetVersion(ct.byref(driver)) or driver.value < 12090:
            raise RuntimeError("Stock NCCL launch events in CUDA Graphs require CUDA driver API >= 12.9")
    ptr = ct.c_void_p
    buffers = [ptr, ptr, ct.c_size_t, ct.c_int]
    launch = [ptr, ptr, ct.POINTER(_CollConfig)]
    lib.ncclAllGatherConfig.argtypes = [*buffers, *launch]
    lib.ncclReduceScatterConfig.argtypes = [*buffers, ct.c_int, *launch]


def _capture_stock(*, calls, lib, comm, group, task, ctas, compute, background, stock_sync):
    import torch
    from ce_multicast import _check_nccl

    # Reuse layout checks and record_stream, without submitting a persistent Plan.
    desc = task.descriptor(group, background)
    rs = task.op is not None
    started = background.record_event() if STOCK_SYNC_EVENTS[stock_sync] is not None else None
    if started is not None and not started.cuda_event:
        raise RuntimeError("Missing NCCL launch-completion event handle")
    unset = -(2**31)
    config = _CollConfig(
        size=ct.sizeof(_CollConfig),
        magic=0xCAFEBEEF,
        version=23203,
        minCTAs=ctas,
        maxCTAs=ctas,
        nvlsCTAs=unset,
        cgaClusterSize=unset,
        algSelection=b"SYMK_LDMC" if rs else b"SYMK_STMC",
        forceAlgSelection=1,
        CTAPolicy=unset,
        launchCompletionEvent=started.cuda_event if started is not None else None,
    )
    name = "ncclReduceScatterConfig" if rs else "ncclAllGatherConfig"
    submit = getattr(lib, name)
    args = (desc.send, desc.recv, desc.count, desc.dtype)
    if rs:
        args += (desc.op,)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        background.wait_stream(compute)
        _check_nccl(lib, submit(*args, comm, background.cuda_stream, ct.byref(config)), name)
        # These workloads have disjoint buffers. In fork-join the two branches
        # are independent until the join. CUDA may defer a launch-event waiter
        # until the collective finishes, so keep that edge only for the control.
        if started is not None:
            compute.wait_event(started)
        for call in calls:
            call()
        compute.wait_stream(background)
    # ncclCollConfig_t requires the event to survive every replay.
    return graph, started
