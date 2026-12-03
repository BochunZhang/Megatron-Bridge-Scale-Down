# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy a benchmark tree's node0 directories into a sibling -simplify tree."""

import argparse
import logging
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory


LOGGER = logging.getLogger(__name__)


def simplify(path: Path) -> Path:
    """Copy the node0 results while preserving their relative case paths.

    Args:
        path: Common parent of the benchmark cases.

    Returns:
        The sibling result directory, suffixed with -simplify.
    """
    source = path.resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(source)
    destination = source.with_name(f"{source.name}-simplify")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")

    nodes = []
    for directory, subdirectories, _ in source.walk():
        if "node0" in subdirectories:
            nodes.append(directory / "node0")
        subdirectories[:] = [name for name in subdirectories if not (name.startswith("node") and name[4:].isdigit())]
    if not nodes:
        raise ValueError(f"No node0 directories found under {source}")

    with TemporaryDirectory(prefix=".simplify-", dir=destination.parent) as temp:
        staging = Path(temp) / "results"
        for node in nodes:
            shutil.copytree(node, staging / node.relative_to(source), symlinks=True)
        destination.mkdir()
        try:
            staging.rename(destination)
        except OSError:
            with suppress(OSError):
                destination.rmdir()
            raise
    return destination


def main() -> None:
    """Run the command-line node0 copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Common directory containing the benchmark cases")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        destination = simplify(args.path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    LOGGER.info("Node 0 results copied to %s", destination)


if __name__ == "__main__":
    main()
