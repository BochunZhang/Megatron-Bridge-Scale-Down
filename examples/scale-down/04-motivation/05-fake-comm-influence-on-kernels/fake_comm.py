# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate persistent V6 outside graph replay and profiling."""

from __future__ import annotations

import os
import struct
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from multimem import MultimemTask
    from torch.distributed import ProcessGroup


def resolve_fake_rank(value: str, world: int) -> int | None:
    """Validate the global selector against the Plan library's launch environment."""
    if value == "all":
        rank = None
    elif value in map(str, range(world)):
        rank = int(value)
    else:
        raise ValueError(f"Expected --fake-rank all or a global rank in [0, {world - 1}]")
    if os.getenv("NCCL_MULTIMEM_FAKE_RANK", "-1") != ("-1" if rank is None else value):
        raise ValueError("NCCL_MULTIMEM_FAKE_RANK disagrees with --fake-rank")
    return rank


def check_plan(entry: bytes, *, mode: str, cycles: int, is_fake: bool = True) -> None:
    """Check the actual V6 Plan descriptor copied to the GPU before first replay."""
    # Same layout as V5. The aligned task starts at 16, its kind follows 64
    # bytes of ncclSymkDevWork, and pauseCycles and qos follow the task.
    if len(entry) != 112:
        raise RuntimeError(f"Unexpected V6 Plan entry size {len(entry)}")
    # MCore uses ncclBfloat16 (9) with ncclSum (0) for RS and the same op field for AG.
    kind, dtype, op, pause, qos = struct.unpack_from("<III4xII", entry, 80)
    if (kind, dtype, op, pause, qos) != ({"ag": 0, "rs": 1}[mode], 9, 0, cycles, 0):
        role = "fake" if is_fake else "real"
        raise RuntimeError(
            f"Expected {role} {mode} BF16 pause={cycles} QoS off, got {kind=} {dtype=} {op=} {pause=} {qos=}"
        )


def check_collective(task: MultimemTask, group: ProcessGroup, *, fake_rank: int | None = None) -> None:
    """Check AG by sender and RS by destination. None selects every rank."""
    import torch

    if task.op is not None:
        if fake_rank is None or group.rank() == fake_rank:
            if not task.recv.eq(-1).all().item():
                raise RuntimeError("Fake RS overwrote its output buffer")
        else:
            # All ranks, including the fake destination, contribute their input to every reduction.
            expected = group.size() * (1 + group.rank() % 2) + group.size() // 2
            if not task.recv.eq(expected).all().item():
                raise RuntimeError("Invalid BF16 RS sum")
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
            words = shard[start:stop]
            if fake_rank is None or peer == fake_rank:
                valid.append(words.eq(indices.bitwise_xor((peer + 1) << 24)).all())
            else:
                valid.append(words.view(torch.bfloat16).eq(peer + 1).all())
    if not torch.stack(valid).all().item():
        raise RuntimeError("Invalid fake AG word pattern or real BF16 shard")
