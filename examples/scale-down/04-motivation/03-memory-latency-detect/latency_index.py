# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared on-disk probe format for collection and offline analysis."""

import json
from pathlib import Path


WARPS = 4
BATCH = 32


def read_index(out: Path, cfg: dict) -> dict[tuple[int, str, int, int], dict]:
    """Check all replay keys and raw file lengths without reading the binary payload."""
    rank = cfg["rank"]
    records = {}
    offsets = [0] * WARPS
    for line in (out / f"rank{rank}-index.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = rank, item["mode"], item["pause"], item["repeat"]
        if key in records:
            raise ValueError(f"Duplicate index entry: {key}")
        records[key] = item
        if cfg["probe_enabled"]:
            if item["offsets"] != offsets or len(item["counts"]) != WARPS:
                raise ValueError("Discontinuous probe index")
            for w, n in enumerate(item["counts"]):
                if not BATCH < n <= cfg["probe_capacity"] or n % BATCH:
                    raise ValueError("Invalid sample count")
                offsets[w] += n
    expected = {(rank, m, p, i) for m, p in cfg["cases"] for i in range(cfg["groups"])}
    if not expected or set(records) != expected:
        raise ValueError("Missing or unexpected replay index")
    if cfg["probe_enabled"]:
        for w, n in enumerate(offsets):
            if (out / f"rank{rank}-warp{w}.bin").stat().st_size != n * 32:
                raise ValueError(f"Unexpected raw file length for rank {rank}, warp {w}")
    return records
