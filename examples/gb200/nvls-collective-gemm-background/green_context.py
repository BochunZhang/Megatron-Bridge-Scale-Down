# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create streams in disjoint CUDA Green Context SM partitions."""

import ctypes
from contextlib import ExitStack
from pathlib import Path

import torch


def create_green_streams(
    device: torch.device,
    *,
    library: Path,
    reserved_sms: dict[str, int | None],
    auto_ctas: dict[str, int],
    priorities: dict[str, int],
    cleanup: ExitStack,
) -> tuple[dict[str, torch.cuda.ExternalStream], dict[str, int], bool]:
    """Return operation streams, actual partition sizes and whether co-scheduling was relaxed.

    Each entry in reserved_sms gets its own partition, including idle reserves
    without a stream. An explicit count must fit exactly. An automatic entry
    starts at its modeled NCCL CTA count. A negative count carries a fixed CTA
    budget. Both CTA forms use the smallest supported partition that fits.
    Other operations share the remaining SMs on separate streams.
    """
    # Negative counts request CTA-sized partitions in the CUDA helper.
    partitions = {name: sms if sms is not None else -auto_ctas[name] for name, sms in reserved_sms.items()}
    if priorities.keys() - reserved_sms.keys():
        partitions["remaining"] = 0
    total_sms = torch.cuda.get_device_properties(device).multi_processor_count
    remaining_sms = total_sms - sum(abs(sms) for sms in partitions.values())
    if remaining_sms < 0 or (remaining_sms == 0 and "remaining" in partitions):
        raise ValueError(f"Partition requests {reserved_sms} (auto CTAs {auto_ctas}) do not fit on {total_sms} SMs")

    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]

    def check(result: int, operation: str) -> None:
        if result != 0:
            message = ctypes.c_char_p()
            driver.cuGetErrorString(result, ctypes.byref(message))
            detail = message.value.decode() if message.value else str(result)
            raise RuntimeError(f"{operation} failed: {detail}")

    version = ctypes.c_int()
    check(driver.cuDriverGetVersion(ctypes.byref(version)), "cuDriverGetVersion")
    if version.value < 13000:
        raise RuntimeError(f"--green-ag/--green-rs require a CUDA 13.0 or newer driver, got {version.value}")

    helper = ctypes.CDLL(str(library))
    create, destroy = helper.gb200_create_green_streams, helper.gb200_destroy_green_streams
    count_type = ctypes.c_uint
    counts = ctypes.POINTER(count_type)
    requests = ctypes.c_int
    handles = ctypes.POINTER(ctypes.c_void_p)
    create.argtypes = [
        ctypes.c_int,
        count_type,
        ctypes.POINTER(requests),
        count_type,
        counts,
        ctypes.POINTER(ctypes.c_int),
        handles,
        handles,
        counts,
        ctypes.POINTER(ctypes.c_bool),
    ]
    destroy.argtypes = [count_type, handles, count_type, handles]

    partition_count, stream_count = len(partitions), len(priorities)
    contexts = (ctypes.c_void_p * partition_count)()
    streams = (ctypes.c_void_p * stream_count)()
    actual_sms = (count_type * partition_count)()
    relaxed_coscheduling = ctypes.c_bool()
    partition_indices = {name: idx for idx, name in enumerate(partitions)}
    stream_indices = [partition_indices[name if name in reserved_sms else "remaining"] for name in priorities]
    # Register cleanup before creation so a failed allocation also frees its partial result.
    cleanup.callback(
        lambda: check(destroy(partition_count, contexts, stream_count, streams), "Destroy green contexts")
    )
    check(
        create(
            device.index,
            partition_count,
            (requests * partition_count)(*partitions.values()),
            stream_count,
            (count_type * stream_count)(*stream_indices),
            (ctypes.c_int * stream_count)(*priorities.values()),
            contexts,
            streams,
            actual_sms,
            ctypes.byref(relaxed_coscheduling),
        ),
        f"Create green context partitions {reserved_sms} on {total_sms} SMs (auto CTAs {auto_ctas})",
    )
    return (
        {
            name: torch.cuda.ExternalStream(stream, device=device)
            for name, stream in zip(priorities, streams, strict=True)
        },
        dict(zip(partitions, actual_sms, strict=True)),
        relaxed_coscheduling.value,
    )
