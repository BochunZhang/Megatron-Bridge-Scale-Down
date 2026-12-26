# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect only node0 evidence from the selected rank 0 GEMM runs."""

import argparse
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[4] / "results/scale-down/04-motivation/04-rank0-ag-gemm"
_OPTIONAL = ("command.txt", "clocks.csv", "benchmark.log", "rank0-summary.csv")


def _node(source: Path) -> Path:
    if source.is_symlink():
        raise ValueError(f"Refusing symlink {source}")
    node = source if source.name == "node0" else source / "node0"
    if not node.is_dir() or node.is_symlink():
        raise ValueError(f"Expected a run directory or node0, got {source}")
    return node.resolve()


def _pack(nodes: list[Path], output: Path) -> None:
    if output.suffix != ".zip" or output.exists() or output.is_symlink():
        raise ValueError(f"Expected a new .zip file, got {output}")
    if len({node.parent.name for node in nodes}) != len(nodes):
        raise ValueError("Duplicate run names in archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    with TemporaryDirectory(dir=output.parent, prefix=".simplify-") as temp:
        staging = Path(temp) / output.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for node in nodes:
                meta = node / "run.json"
                if meta.is_symlink() or not meta.is_file():
                    raise ValueError(f"Missing regular file {meta}")
                experiment = json.loads(meta.read_text()).get("experiment")
                if experiment not in ("rank0-ag-gemm", "rank0-rs-gemm", "rank0-ag-rs-gemm"):
                    raise ValueError(f"Unexpected experiment in {meta}")
                report = node / f"gb200-{experiment}.nsys-rep"
                if report.is_symlink() or not report.is_file() or not report.stat().st_size:
                    raise ValueError(f"Missing nonempty report {report}")
                prefix = Path(node.parent.name) / "node0"
                reports.append((prefix / report.name).as_posix())
                for path in (report, meta, *(node / name for name in _OPTIONAL)):
                    if path.is_symlink() or not path.is_file():
                        continue
                    before = path.stat()
                    archive.write(path, (prefix / path.name).as_posix())
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError(f"File changed during collection: {path}")
            archive.writestr("manifest.json", json.dumps({"node": 0, "reports": reports}, indent=2))
        os.link(staging, output)
    _LOG.info("Download %s (%d reports, %.2f MiB)", output.resolve(), len(reports), output.stat().st_size / 2**20)


def main() -> None:
    """Pack explicit runs, or just the latest run in the results root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories or their node0 directories")
    parser.add_argument("--results-root", type=Path, help="Use the latest run under this directory")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.runs and args.results_root:
        parser.error("Use explicit runs or --results-root")
    try:
        if args.runs:
            nodes = [_node(path) for path in args.runs]
        else:
            root = args.results_root or Path(os.environ.get("RESULTS_ROOT") or _ROOT)
            runs = [
                p
                for p in root.glob("dp*")
                if p.is_dir() and not p.is_symlink() and re.fullmatch(r"dp\d+-(?:ag\d+(?:-rs\d+)?|rs\d+)-.+", p.name)
            ]
            if not runs:
                raise ValueError(f"No rank 0 GEMM runs under {root}")
            nodes = [_node(max(runs, key=lambda p: (p.stat().st_mtime_ns, p.name)))]
        for node in nodes:
            _LOG.info("Collecting %s", node)
        name = f"gb200-rank0-node0-{datetime.now():%Y%m%d-%H%M%S}.zip"
        _pack(nodes, args.output or nodes[0].parent.parent / name)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
