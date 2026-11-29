# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run the RDMA SSD extent and scheduling checks without a NIC or CUDA device."""

import argparse
import ctypes
import importlib.util
import sys
import threading
import unittest
from pathlib import Path

import torch


def load_runtime(checkout: Path):
    path = checkout / "megatron/core/pipeline_parallel/rdma_ssd.py"
    spec = importlib.util.spec_from_file_location("layer_by_layer_rdma_ssd_test_runtime", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class MemoryLink:
    """Retain payload bytes and expose a controlled completion for the first chunk."""

    chunk_bytes = 4
    capacity = 32

    def __init__(self, *, pause=False, fail=False):
        self.storage = ctypes.create_string_buffer(self.capacity)
        self.calls = []
        self.started = threading.Event()
        self.resume = threading.Event()
        self.pause = pause
        self.fail = fail
        self.graceful = None

    def copy(self, write, storage_offset, buffer_address, size):
        self.calls.append((write, storage_offset, size))
        if self.pause and len(self.calls) == 1:
            self.started.set()
            if not self.resume.wait(5):
                raise TimeoutError("First test chunk was never released")
        if self.fail:
            raise OSError("RDMA fault")
        storage_address = ctypes.addressof(self.storage) + storage_offset
        destination, source = (storage_address, buffer_address) if write else (buffer_address, storage_address)
        ctypes.memmove(destination, source, size)

    def close(self, *, graceful):
        self.graceful = graceful


class RdmaSsdQueueTest(unittest.TestCase):
    def test_growth_preserves_data_and_close_returns_extents(self):
        link = MemoryLink()
        client = runtime.RdmaSsdClient(link)
        self.addCleanup(client.close)
        region = client.allocate(5)
        blocker = client.allocate(8)
        region.reserve(10)
        expected = torch.arange(5, dtype=torch.int16) + 17
        actual = torch.zeros_like(expected)
        region.pwrite(expected).result(timeout=5)
        region.pread(actual, priority=0).result(timeout=5)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(link.calls[0:3], [(True, 0, 4), (True, 4, 1), (True, 13, 4)])
        with self.assertRaisesRegex(RuntimeError, "capacity exceeded"):
            region.reserve(link.capacity + 1)

        region.close()
        blocker.close()
        with self.assertRaisesRegex(ValueError, "outside an open region"):
            region.pread(actual)
        reused = client.allocate(link.capacity)
        reused.pwrite(expected, link.capacity - 10).result(timeout=5)
        reused.pread(actual, link.capacity - 10).result(timeout=5)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        reused.close()

    def test_urgent_nonoverlapping_request_preempts_at_chunk_boundary(self):
        link = MemoryLink(pause=True)
        client = runtime.RdmaSsdClient(link)
        self.addCleanup(client.close)
        self.addCleanup(link.resume.set)
        region = client.allocate(link.capacity)
        expected = torch.arange(12, dtype=torch.uint8)
        actual = torch.empty_like(expected)
        bulk = region.pwrite(expected, priority=40)
        self.assertTrue(link.started.wait(5))
        overlap = region.pread(actual, priority=0)
        independent = region.pread(torch.empty(1, dtype=torch.uint8), 24, priority=0)
        link.resume.set()
        for future in (independent, bulk, overlap):
            future.result(timeout=5)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(
            link.calls,
            [
                (True, 0, 4),
                (False, 24, 1),
                (True, 4, 4),
                (True, 8, 4),
                (False, 0, 4),
                (False, 4, 4),
                (False, 8, 4),
            ],
        )
        region.close()

    def test_failure_reaches_all_non_cancelled_requests(self):
        link = MemoryLink(pause=True, fail=True)
        client = runtime.RdmaSsdClient(link)
        expected = torch.zeros(4, dtype=torch.uint8)
        region = client.allocate(link.capacity)
        first = region.pwrite(expected)
        self.assertTrue(link.started.wait(5))
        queued = region.pread(torch.empty_like(expected))
        cancelled = region.pread(torch.empty_like(expected))
        self.assertTrue(cancelled.cancel())
        link.resume.set()
        for future in (first, queued):
            with self.assertRaisesRegex(OSError, "RDMA fault"):
                future.result(timeout=5)
        self.assertTrue(cancelled.cancelled())
        region.close()
        with self.assertRaisesRegex(RuntimeError, "RDMA SSD I/O failed"):
            client.close()
        self.assertFalse(link.graceful)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron-lm", type=Path, required=True)
    args, test_args = parser.parse_known_args()
    runtime = load_runtime(args.megatron_lm)
    unittest.main(argv=[sys.argv[0], *test_args])
