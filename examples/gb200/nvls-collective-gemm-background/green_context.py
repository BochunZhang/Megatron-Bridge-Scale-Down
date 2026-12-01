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
    default_sms: int,
    priorities: dict[str, int],
    cleanup: ExitStack,
) -> tuple[dict[str, torch.cuda.ExternalStream], dict[str, int]]:
    """Create one stream per operation and return the actual SM count of each partition.

    Each entry in reserved_sms gets its own partition, including idle reserves
    without a stream. An explicit count must fit exactly. None requests at least
    default_sms, rounded for the device and driver. Other operations share the
    remaining SMs on separate streams.
    """
    partitions = dict(reserved_sms)
    if priorities.keys() - reserved_sms.keys():
        partitions["remaining"] = 0
    total_sms = torch.cuda.get_device_properties(device).multi_processor_count
    remaining_sms = total_sms - sum(default_sms if sms is None else sms for sms in reserved_sms.values())
    if remaining_sms < 0 or (remaining_sms == 0 and "remaining" in partitions):
        raise ValueError(f"SM partitions {partitions} do not fit on a GPU with {total_sms} SMs")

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
    ]
    destroy.argtypes = [count_type, handles, count_type, handles]

    partition_count, stream_count = len(partitions), len(priorities)
    contexts = (ctypes.c_void_p * partition_count)()
    streams = (ctypes.c_void_p * stream_count)()
    actual_sms = (count_type * partition_count)()
    partition_indices = {name: idx for idx, name in enumerate(partitions)}
    stream_indices = [partition_indices[name if name in reserved_sms else "remaining"] for name in priorities]
    # The helper interprets a negative count as a minimum for automatic sizing.
    requested_sms = [sms if sms is not None else -default_sms for sms in partitions.values()]

    # Register cleanup before creation so a failed allocation also frees its partial result.
    cleanup.callback(
        lambda: check(destroy(partition_count, contexts, stream_count, streams), "Destroy green contexts")
    )
    check(
        create(
            device.index,
            partition_count,
            (requests * partition_count)(*requested_sms),
            stream_count,
            (count_type * stream_count)(*stream_indices),
            (ctypes.c_int * stream_count)(*priorities.values()),
            contexts,
            streams,
            actual_sms,
        ),
        f"Create green context SM partitions {partitions} on {total_sms} SMs (automatic minimum {default_sms})",
    )
    return (
        {
            name: torch.cuda.ExternalStream(stream, device=device)
            for name, stream in zip(priorities, streams, strict=True)
        },
        dict(zip(partitions, actual_sms, strict=True)),
    )
