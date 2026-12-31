# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitmap v2 plan, layout validation and raw trace identities."""

import logging
import random
import re
import sys
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import NamedTuple


# Expected values for a 128 MiB per-rank BF16 shard. The live communicator
# must independently reproduce these with ncclSymkLsaModel before capture.
MODEL = {
    "gb200": {2: (8, 12), 4: (4, 6), 8: (2, 4), 16: (1, 2), 32: (1, 1), 64: (1, 1)},
    "h800": {2: (8, 8), 4: (4, 4), 8: (2, 2)},
}
WARPS = (16, 12, 8, 4)
STAGES = {"native": (0, 1, 2), "injected": (3,), "tail": (4,)}
ARMS = "ABCDE"
REPEATS = 32


class Point(NamedTuple):
    """One quiet replay and one matching set/unset replay."""

    op: str
    ctas: int
    warps: int
    path: int
    repeat: int
    jitter: int
    seed: int

    @property
    def workers(self) -> int:
        return self.ctas * (self.warps - 1)


def _layouts(device: str, gpus: int) -> Iterator[tuple[str, int, int]]:
    for op, ctas in zip(("ag", "rs"), MODEL[device][gpus], strict=True):
        for warps in WARPS:
            yield op, ctas, warps


def plan(stage: str, device: str, gpus: int) -> Iterator[Point]:
    """Use identical data and trigger times across arms, directions and block sizes."""
    for op, ctas, warps in _layouts(device, gpus):
        for repeat in range(REPEATS):
            rng = random.Random(20261230 + repeat)
            jitter = rng.randint(50000, 60000) if gpus == 2 else rng.randint(250000, 300000)
            seed = rng.getrandbits(32)
            paths = list(STAGES[stage])
            rng.shuffle(paths)
            for path in paths:
                yield Point(op, ctas, warps, path, repeat, jitter, seed)


def text(stage: str, device: str, gpus: int) -> str:
    """Encode the input read by kernelSweep. The delay is fixed at zero."""
    return "".join(
        f"{int(p.op == 'rs')} {p.ctas} {p.warps} {p.path} {p.repeat} {p.jitter} {p.seed}\n"
        for p in plan(stage, device, gpus)
    )


def check_launches(records: list[str], stage: str, device: str, gpus: int, ranks: range) -> None:
    """Check graph readback for every rank, including the stages run with NVBit."""
    layouts = [
        f"LAYOUT rank={rank} op={op} ctas={ctas} warps={warps}"
        for op, ctas, warps in _layouts(device, gpus)
        for rank in ranks
    ]
    if [s for s in records if s.startswith("LAYOUT ")] != layouts:
        raise ValueError("Unexpected rank, CTA or warp count in captured graph")
    phase = list(STAGES).index(stage)
    expected = [
        f"VERIFIED phase={phase} op={p.op} ctas={p.ctas} warps={p.warps} path={p.path} cycles=0 repeat={p.repeat}"
        for p in plan(stage, device, gpus)
    ]
    if [s for s in records if s.startswith("VERIFIED phase=")] != expected:
        raise ValueError("Unexpected launch sequence")


def check_wait_exit(sass: str, site: str) -> None:
    """Match the conditional exit between the request timestamp and the B store."""
    sections = [s for s in sass.split("Function : ") if "11waitWorkersE" in s.split("\n", 1)[0]]
    if len(sections) != 1:
        raise ValueError("Missing or ambiguous waitWorkers SASS")
    code = re.findall(r"/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);", sections[0])
    flow = [(int(pc, 16), ins.strip()) for pc, ins in code if re.search(r"\b(STG|EXIT)\b", ins)]
    exits = [
        pc
        for i, (pc, ins) in enumerate(flow)
        if 0 < i < len(flow) - 1
        and re.fullmatch(r"@!?P\d+\s+EXIT", ins)
        and flow[i - 1][1].startswith("STG.E.64 ")
        and flow[i + 1][1].startswith("STG.E.STRONG.SYS ")
    ]
    match = re.search(r"offset=([0-9a-fA-F]+)\s+sass=.*\bEXIT\b", site)
    if not match or exits != [int(match[1], 16)]:
        raise ValueError("Incorrect adjacent-kernel exit")


def take(reader: Iterable[dict[str, str]], n: int, point: Point) -> list[dict[str, int | float]]:
    """Require a complete, ordered set of rows from precisely this layout."""
    rows: list[dict[str, int | float]] = []
    for record in islice(reader, n):
        if record.pop("mode") != "bitmap-v2" or record.pop("op") != point.op:
            raise ValueError("Wrong bitmap protocol or collective")
        row: dict[str, int | float] = {k: float(v) if k == "event_ms" else int(v) for k, v in record.items()}
        if (row["ctas"], row["warps"], row["path"], row["repeat"], row["jitter"], row["cycles"]) != (
            point.ctas,
            point.warps,
            point.path,
            point.repeat,
            point.jitter,
            0,
        ):
            raise ValueError("Wrong bitmap layout or sample")
        rows.append(row)
    if len(rows) != n:
        raise ValueError("Missing samples")
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    ag, rs = MODEL["gb200"][int(sys.argv[1])]
    logging.info("Bitmap v2 A-E, 128 MiB/rank, 0 cycles, 32 pairs per point")
    logging.info("NCCL 2.32.3 model CTA/GPU: AG=%d RS=%d, warps/CTA=%s (includes one controller)", ag, rs, WARPS)
