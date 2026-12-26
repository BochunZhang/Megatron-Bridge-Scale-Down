# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate persistent V6 outside graph replay and profiling."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from multimem import MultimemTask
    from torch.distributed import ProcessGroup


def check_plan(entry: bytes, *, mode: str, cycles: int) -> None:
    """Check the actual V6 Plan descriptor copied to the GPU before first replay."""
    # Same layout as V5. The aligned task starts at 16, its kind follows 64
    # bytes of ncclSymkDevWork, and pauseCycles and qos follow the task.
    if len(entry) != 112:
        raise RuntimeError(f"Unexpected V6 Plan entry size {len(entry)}")
    kind, pause, qos = struct.unpack_from("<I12xII", entry, 80)
    if (kind, pause, qos) != ({"ag": 0, "rs": 1}[mode], cycles, 0):
        raise RuntimeError(f"Expected fake {mode} pause={cycles} QoS off, got {kind=} {pause=} {qos=}")


def check_collective(task: MultimemTask, group: ProcessGroup) -> None:
    """Check every synthetic AG word or the untouched RS output sentinel."""
    import torch

    if task.op is not None:
        if not task.recv.eq(-1).all().item():
            raise RuntimeError("Fake RS overwrote its output buffer")
        return

    # Compare raw bits. Synthetic words need not be finite BF16 values.
    # Bound temporary storage even for a many-GiB window. Only synchronize once.
    shards = task.recv.view(torch.int32).view(group.size(), -1)
    block = 1 << 22
    valid = []
    for start in range(0, shards.size(1), block):
        stop = min(start + block, shards.size(1))
        indices = torch.arange(start, stop, device=shards.device, dtype=torch.int64).int()
        for peer, shard in enumerate(shards):
            expected = indices.bitwise_xor((peer + 1) << 24)
            valid.append(shard[start:stop].eq(expected).all())
    if not torch.stack(valid).all().item():
        raise RuntimeError("Invalid fake AG rank or word pattern")
