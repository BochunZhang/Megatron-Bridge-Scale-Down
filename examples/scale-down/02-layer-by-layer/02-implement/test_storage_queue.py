# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise native queue dispatch and errors without a GPU or NVMe device."""

import importlib.util
import sys
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch


class TestStorageQueue(unittest.TestCase):
    def test_urgent_read_can_pass_after_one_chunk(self):
        first_chunk = Event()
        release = Event()
        calls = []

        def submit(worker, buffer, path, write, offset):
            self.assertEqual(worker, "worker")
            calls.append((path, write, offset, len(buffer)))
            if len(calls) == 1:
                first_chunk.set()
                if not release.wait(timeout=3):
                    raise TimeoutError("test did not release the head chunk")

        with self._module(submit) as native_storage:
            queue = native_storage.NativeStorageQueue.for_device(3)
            self.assertIs(queue, native_storage.NativeStorageQueue.for_device(3))
            self.assertIsNot(queue, native_storage.NativeStorageQueue.for_device(4))
            queue._chunk_bytes = 4096
            low = queue.transfer(
                memoryview(bytearray(3 * 4096)),
                "moments",
                write=True,
                offset=8192,
                priority=native_storage.StoragePriority.OPTIMIZER_WRITE,
            )
            try:
                self.assertTrue(first_chunk.wait(timeout=3))
                high = queue.transfer(
                    memoryview(bytearray(4096)),
                    "activation",
                    write=False,
                    offset=0,
                    priority=native_storage.StoragePriority.ACTIVATION_READ,
                )
                self.assertFalse(high.cancel())
            finally:
                release.set()
            high.result(timeout=3)
            low.result(timeout=3)
            self.assertEqual(
                calls,
                [
                    ("moments", True, 8192, 4096),
                    ("activation", False, 0, 4096),
                    ("moments", True, 12288, 4096),
                    ("moments", True, 16384, 4096),
                ],
            )

    def test_failed_request_does_not_block_next_request(self):
        def submit(worker, buffer, path, write, offset):
            if path == "broken":
                raise OSError("test I/O error")

        with self._module(submit) as native_storage:
            queue = native_storage.NativeStorageQueue.for_device(0)
            future = queue.transfer(memoryview(bytearray(4096)), "broken", write=False, offset=0, priority=0)
            with self.assertRaises(OSError):
                future.result(timeout=3)
            queue.transfer(memoryview(bytearray(4096)), "next", write=True, offset=0, priority=40).result(timeout=3)

    @staticmethod
    def _module(submit):
        from contextlib import contextmanager

        @contextmanager
        def load():
            extension = SimpleNamespace(create_worker=lambda: "worker", submit=submit, wait=lambda request: None)
            with patch.dict(sys.modules, megatron_nvme_aio=extension):
                spec = importlib.util.spec_from_file_location("storage_queue", MODULE)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                yield module

        return load()


if __name__ == "__main__":
    root = Path(sys.argv.pop(1)).resolve()
    MODULE = root / "megatron/core/distributed/fsdp/src/megatron_fsdp/storage_queue.py"
    unittest.main()
