# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the allocation before torchrun, without importing PyTorch or initializing CUDA."""

import logging
import subprocess
import sys
import time


_LOG = logging.getLogger(__name__)


def log_clock_diagnostics(ids: str) -> None:
    """Record clock event reasons, power limits and temperatures before releasing the lock."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", ids, "-q", "-d", "PERFORMANCE,POWER,TEMPERATURE,CLOCK"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
        _LOG.error("Clock diagnostics for %s (rc=%d)\n%s", ids, result.returncode, result.stdout)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        _LOG.error("Clock diagnostics failed for %s: %s", ids, exc)


def _verify_clocks(ids: str) -> None:
    expected = ids.split(",")
    # Allow a short settling interval after the lock request. Check by UUID, not display order.
    for attempt in range(5):
        if attempt:
            time.sleep(0.2)
        output = subprocess.check_output(
            ["nvidia-smi", "-i", ids, "--query-gpu=uuid,clocks.current.sm", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        readings = {}
        for line in output.splitlines():
            uuid, mhz = (field.strip() for field in line.split(","))
            if uuid in readings or uuid not in expected or not mhz.isdecimal():
                raise ValueError(f"Invalid clock reading {line!r} for {ids}")
            readings[uuid] = int(mhz)
        if len(readings) != len(expected):
            raise ValueError(f"Incomplete clock readings for {ids}: {readings}")
        _LOG.info("GB200 clock check %d (MHz): %s", attempt + 1, readings)
        if all(mhz == 1800 for mhz in readings.values()):
            return
    raise RuntimeError(f"Expected 1800 MHz on every GB200, observed {readings}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        _verify_clocks(sys.argv[1])
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        _LOG.error("Clock verification failed: %s", exc)
        log_clock_diagnostics(sys.argv[1])
        sys.exit(1)
