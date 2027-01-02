# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract every kernel and graph node from an Nsight Systems SQLite capture."""

import csv
import sqlite3
import sys
from pathlib import Path


def main() -> None:
    """Keep all device timestamps, stream IDs, graph identities and launch dimensions."""
    source, output = map(Path, sys.argv[1:])
    with sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            """SELECT k.deviceId, k.streamId, k.start, k.end, k.end-k.start AS duration_ns,
                      k.graphNodeId, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                      s.value AS name
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
               ORDER BY k.deviceId,k.start"""
        )
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([field[0] for field in rows.description])
            writer.writerows(rows)
        if not db.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId>0 LIMIT 1").fetchone():
            raise RuntimeError("Missing CUDA graph node trace")


if __name__ == "__main__":
    main()
