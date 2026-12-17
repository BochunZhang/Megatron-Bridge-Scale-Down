# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert a local Qwen/Qwen-Image-2.1 snapshot to Megatron checkpoints."""

import argparse
import os
from pathlib import Path

import torch

from megatron.bridge.diffusion.conversion.qwen_image_21 import import_text_encoder, import_transformer


def main() -> None:
    """Import one or both model components, leaving the original snapshot intact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local pipeline root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component", choices=["transformer", "text_encoder", "both"], default="both")
    parser.add_argument("--dit-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Launch with a single process")
    components = ["transformer", "text_encoder"] if args.component == "both" else [args.component]
    for name in components:
        if not (args.source / name / "config.json").is_file():
            parser.error(f"Missing {name}/config.json")
        if (args.output / name).exists():
            parser.error(f"Destination already exists: {args.output / name}")
    if "text_encoder" in components and not (args.source / "processor").is_dir():
        parser.error("Missing processor/ for Qwen3-VL")
    if "transformer" in components:
        import_transformer(
            args.source / "transformer", args.output / "transformer", dtype=getattr(torch, args.dit_dtype)
        )
    if "text_encoder" in components:
        import_text_encoder(args.source, args.output / "text_encoder")


if __name__ == "__main__":
    main()
