# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect immutable batches of GPU timestamps while the measured streams run."""

from __future__ import annotations

import csv
import ctypes as ct
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from latency_index import BATCH, WARPS


STAMPS = 3
MHZ = 1800


def verify_warps(info: list[list[int]], counts: list[int]) -> list[int]:
    """Require two distinct resident SMs and a complete, published prefix for every warp."""
    if len(info) != WARPS or [row[0] for row in info] != counts:
        raise ValueError("GPU sample count differs from published data")
    sms = []
    for count, first, last, truncated in info:
        if truncated:
            raise ValueError("Probe capacity exhausted. Increase --probe-capacity and repeat")
        if count <= BATCH or count % BATCH or first != last:
            raise ValueError(f"Short, incomplete or migrated probe: {info}")
        sms.append(first)
    if sms[0] != sms[1] or sms[2] != sms[3] or sms[0] == sms[2]:
        raise ValueError(f"Expected two SMs with two warps each, got {sms}")
    return sms


class Recorder:
    """Append each newly published prefix exactly once, without reusing live slots."""

    def __init__(self, out: Path, rank: int, cleanup: ExitStack) -> None:
        self.raw = [cleanup.enter_context((out / f"rank{rank}-warp{w}.bin").open("xb")) for w in range(WARPS)]
        self.live = cleanup.enter_context((out / f"rank{rank}-live.csv").open("x", newline="", buffering=1))
        self.writer = csv.writer(self.live)
        self.writer.writerow(
            ("mode", "pause", "repeat", "warp", "offset", "count", "start_ns", "end_ns", "mean_cycles", "mean_ns")
        )

    def begin(self, key: tuple[str, int, int]) -> None:
        """Start indexing a replay after the previous stream and all writes have finished."""
        self.key = key
        self.offsets = [f.tell() // 32 for f in self.raw]
        self.written = [0] * WARPS

    def drain(self, data: np.ndarray, counts: list[int]) -> None:
        """Write only records covered by the system-scope acquire load."""
        for warp, count in enumerate(counts):
            old = self.written[warp]
            if not old <= count <= data.shape[1] or count % BATCH:
                raise ValueError(f"Invalid published count {old} -> {count}")
            if count == old:
                continue
            chunk = data[warp, old:count]
            self.raw[warp].write(memoryview(chunk).cast("B"))
            self.raw[warp].flush()
            cycles = float((chunk[:, 3] - chunk[:, 2]).mean())
            self.writer.writerow(
                (
                    *self.key,
                    warp,
                    self.offsets[warp] + old,
                    count - old,
                    chunk[0, 0],
                    chunk[-1, 1],
                    cycles,
                    cycles * 1000 / MHZ,
                )
            )
            self.written[warp] = count


def _check(rc: int) -> None:
    if rc:
        raise RuntimeError(f"Edro CUDA runtime error {rc}")


class Sensor:
    """Run two resident CTAs outside the workload graph and capture device-clock anchors."""

    def __init__(self, out: Path, rank: int, capacity: int, stream, cleanup: ExitStack) -> None:
        import torch

        self.stream = stream
        self.capacity = capacity
        self.lib = lib = ct.CDLL(str((out / "probe.so").resolve()))
        ptr, u32 = ct.c_void_p, ct.c_uint32
        lib.edro_l2_size.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
        lib.edro_init.argtypes = [ptr, ptr, u32, ptr, ptr]
        lib.edro_probe.argtypes = [ptr, ptr, ptr, u32, ptr, ptr, ptr]
        lib.edro_counts.argtypes = [ptr, ptr]
        lib.edro_counts.restype = None
        lib.edro_stamp.argtypes = [ptr, ptr]
        lib.edro_stop.argtypes = [ptr, ptr]
        self.recorder = Recorder(out, rank, cleanup)
        self.snapshot = (u32 * WARPS)()
        self.counts = torch.zeros((WARPS, 32), dtype=torch.int32, pin_memory=True)
        self.samples = torch.empty((WARPS, capacity, 4), dtype=torch.int64, pin_memory=True)
        self.data = self.samples.numpy().view("<u8")
        device = stream.device
        size = ct.c_int()
        _check(lib.edro_l2_size(device.index, ct.byref(size)))
        if size.value <= 0:
            raise RuntimeError("Unknown L2 capacity")
        self.slots = (size.value + 31) // 32
        self.storage = torch.empty((WARPS, self.slots, 128), device=device, dtype=torch.uint8)
        self.heads = torch.empty(WARPS, device=device, dtype=torch.int64)
        self.info = torch.empty((WARPS, 4), device=device, dtype=torch.int32)
        self.stop = torch.empty(1, device=device, dtype=torch.int32)
        self.anchors = torch.empty(2 * STAMPS, device=device, dtype=torch.int64)
        rng = torch.Generator(device=device).manual_seed(2026 + rank)
        order = torch.stack(
            [torch.randperm(self.slots, dtype=torch.int32, device=device, generator=rng) for _ in range(WARPS)]
        )
        _check(
            lib.edro_init(
                self.storage.data_ptr(),
                order.data_ptr(),
                self.slots,
                self.heads.data_ptr(),
                torch.cuda.current_stream(device).cuda_stream,
            )
        )
        torch.cuda.synchronize(device)
        # Hold mapped and device buffers alive until the finite probe exits even on errors.
        cleanup.callback(self._join)
        # Preload the control kernels before an open-ended reader is resident.
        # With stop already set, each warp must advance exactly one batch.
        _check(lib.edro_stamp(self.anchors.data_ptr(), stream.cuda_stream))
        _check(lib.edro_stop(self.stop.data_ptr(), stream.cuda_stream))
        self._launch()
        stream.synchronize()
        if self._published() != [BATCH] * WARPS:
            raise RuntimeError("Preflight failed to publish one complete batch per warp")
        heads = self.heads.tolist()
        for w, slot in enumerate(order[:, BATCH].tolist()):
            if heads[w] != self.storage.data_ptr() + 128 * (w * self.slots + slot):
                raise RuntimeError(f"Incorrect pointer chase at warp {w}")

    def _launch(self) -> None:
        _check(
            self.lib.edro_probe(
                self.heads.data_ptr(),
                self.samples.data_ptr(),
                self.info.data_ptr(),
                self.capacity,
                self.counts.data_ptr(),
                self.stop.data_ptr(),
                self.stream.cuda_stream,
            )
        )

    def _join(self) -> None:
        self.stream.synchronize()

    def _published(self) -> list[int]:
        self.lib.edro_counts(self.counts.data_ptr(), self.snapshot)
        return list(self.snapshot)

    def measure(self, graph, compute, key: tuple[str, int, int]) -> dict:
        """Queue all work before performing file I/O. Idle uses the same pair of timestamp brackets."""
        import torch

        record = self.recorder
        record.begin(key)
        self.counts.zero_()
        with torch.cuda.stream(self.stream):
            self.stop.zero_()
            self._launch()
        while min(self._published()) < BATCH:
            if self.stream.query():
                raise RuntimeError("Probe ended before all warps reported readiness")
            time.sleep(0.00002)

        def stamp(first: int) -> None:
            for index in range(first, first + STAMPS):
                _check(self.lib.edro_stamp(self.anchors.data_ptr() + index * 8, compute.cuda_stream))

        try:
            stamp(0)
            if graph is None:
                until = time.monotonic() + 0.002
                while time.monotonic() < until:
                    record.drain(self.data, self._published())
                    time.sleep(0.0005)
            else:
                with torch.cuda.stream(compute):
                    graph.replay()
            stamp(STAMPS)
        finally:
            _check(self.lib.edro_stop(self.stop.data_ptr(), compute.cuda_stream))
            while not self.stream.query():
                record.drain(self.data, self._published())
                time.sleep(0.0005)
            self.stream.synchronize()
            compute.synchronize()
            record.drain(self.data, self._published())
        sms = verify_warps(self.info.tolist(), record.written)
        return dict(offsets=record.offsets, counts=record.written, sms=sms, anchors=self.anchors.tolist())
