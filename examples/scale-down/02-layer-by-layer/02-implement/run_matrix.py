# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Compatibility entry point for the numbered Bash runner."""

import os
import sys
from pathlib import Path


_RENAMED_CASES = {
    "cpu-direct": "copy-direct",
    "cpu-lazy": "activation-lazy-full",
    "cpu-greedy": "activation-greedy",
    "cpu-attention": "recompute-attention",
    "cpu-mlp": "recompute-mlp",
    "cpu-attention-mlp": "recompute-attention-mlp",
    "cpu-grouped": "recompute-grouped",
    "cpu-selective": "recompute-selective",
    "cpu-online": "online-cast",
    "cpu-optimizer-torch": "copy-priority",
    "overlap-reference": "grace-adam-reference",
    "cpu-overlap": "grace-adam-overlap",
}


def main() -> None:
    """Forward to the shared numbered experiment suite."""
    args = sys.argv[1:]
    for index, arg in enumerate(args[:-1]):
        if arg == "--case":
            case = args[index + 1]
            args[index + 1] = _RENAMED_CASES.get(case, case)
    os.environ.setdefault("PYTHON", sys.executable)
    os.execvp("bash", ["bash", str(Path(__file__).with_name("run_tests.sh")), *args])


if __name__ == "__main__":
    main()
