#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real priority worker on CPU with mocked CUDA stream operations."""

import argparse
import importlib.util
import logging
import sys
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


logger = logging.getLogger(__name__)


def load_worker(checkout: Path) -> ModuleType:
    """Load the scheduler in isolation from the CUDA-only Megatron imports."""
    source = checkout / "megatron/core/distributed/fsdp/src/megatron_fsdp/priority_copy.py"
    spec = importlib.util.spec_from_file_location("layer_by_layer_priority_copy", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the copy scheduler from {source}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_copy_queue(module: ModuleType) -> None:
    """Check chunk arbitration, readiness, completion, layout and error propagation."""
    first_chunk = Event()
    advance = Event()
    trace = []

    class FakeCudaEvent:
        def __init__(self, *, blocking=False):
            self.recorded = False

        def record(self, stream):
            self.recorded = True

        def query(self):
            return self.recorded

        def synchronize(self):
            assert self.recorded
            if trace == ["bulk"]:
                first_chunk.set()
                assert advance.wait(timeout=5)

        def wait(self, stream):
            assert self.recorded

    @contextmanager
    def nvtx_trace(label):
        trace.append(label)
        yield

    fake_cuda = {
        "Event": FakeCudaEvent,
        "Stream": lambda **_: object(),
        "device": lambda *_: nullcontext(),
        "stream": lambda *_: nullcontext(),
        "nvtx": SimpleNamespace(range=nvtx_trace),
    }
    blocked_dependency = Future()
    with patch.multiple(torch.cuda, **fake_cuda):
        direction = module._CopyDirection(torch.device("cpu"), chunk_bytes=4)
        try:

            def submit(label, priority, elements, dependencies=()):
                src = torch.arange(elements, dtype=torch.float32)
                dst = torch.full_like(src, -1)
                task = module.CopyTask()
                direction.submit(module._Copy(dst, src, dependencies, priority, label, task))
                return task, dst, src

            bulk = submit("bulk", module.CopyPriority.BULK, 3)
            assert first_chunk.wait(timeout=5)
            blocked = submit("blocked", module.CopyPriority.ACTIVATION, 1, (blocked_dependency,))
            urgent = submit("urgent", module.CopyPriority.WEIGHT_DEMAND, 1)
            advance.set()

            for task, dst, src in (urgent, bulk):
                task.synchronize()
                torch.testing.assert_close(dst, src, rtol=0, atol=0)
            assert trace == ["bulk", "urgent", "bulk", "bulk"], trace
            assert not blocked[0].query()
            blocked_dependency.set_result(None)
            blocked[0].synchronize()
            torch.testing.assert_close(blocked[1], blocked[2], rtol=0, atol=0)

            bad_dependency = Future()
            bad_dependency.set_exception(OSError("simulated storage failure"))
            task, dst, _ = submit("bad", module.CopyPriority.WEIGHT, 1, (bad_dependency,))
            try:
                task.synchronize()
            except RuntimeError as error:
                assert isinstance(error.__cause__, OSError)
                assert dst.item() == -1
            else:
                raise AssertionError("Expected dependency failure to reach the consumer.")
        finally:
            advance.set()
            blocked_dependency.cancel()
            direction.close()

    assert module._is_dense(torch.empty(2, 3).transpose(0, 1))
    assert not module._is_dense(torch.empty(2, 6)[:, ::2])


def main() -> None:
    """Run the CPU-side checks against the selected Megatron-LM checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--megatron-lm",
        type=Path,
        default=Path(__file__).resolve().parents[4].parent / "megatron-lm",
        help="Path to the Megatron-LM checkout.",
    )
    args = parser.parse_args()
    check_copy_queue(load_worker(args.megatron_lm.expanduser().resolve()))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("Copy queue priority, dependency, failure and payload checks passed.")


if __name__ == "__main__":
    main()
