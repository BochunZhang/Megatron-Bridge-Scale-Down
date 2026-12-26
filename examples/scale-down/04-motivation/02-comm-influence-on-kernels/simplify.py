# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compress GB200 or H800 Nsys reports and run metadata for download."""

from __future__ import annotations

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
_ROOT = Path(__file__).resolve().parents[4] / "results/scale-down/04-motivation/02-comm-influence-on-kernels"
_RUN = re.compile(r"dp(\d+)-ag(\d+)-rs(\d+)-.+")
_SIDECARS = {"command.txt", "benchmark.log", "clocks.csv"}


def _runs(source: Path, args: argparse.Namespace) -> list[Path]:
    # Keep different timestamps separate, including retries of the same DP and CTA counts.
    if _RUN.fullmatch(source.name):
        candidates = [source]
    elif source.name.startswith("comm_influence_on_"):
        candidates = source.glob("dp*")
    else:
        platforms = [source / p for p in ("gb200", "h800") if (source / p).is_dir()]
        candidates = (run for base in platforms or [source] for run in base.glob("comm_influence_on_*/dp*"))
    filters = args.gpu, args.ag_cta, args.rs_cta
    runs = []
    for path in candidates:
        match = _RUN.fullmatch(path.name)
        if (
            not match
            or not path.is_dir()
            or path.is_symlink()
            or not path.parent.name.startswith("comm_influence_on_")
        ):
            continue
        if all(want is None or int(found) == want for want, found in zip(filters, match.groups(), strict=True)):
            runs.append(path)
    if not runs:
        raise ValueError(f"No matching dpN-agA-rsR-* runs in {source}")
    return sorted(runs)


def _pack(args: argparse.Namespace) -> None:
    source = (
        (args.path or args.results_root or Path(os.environ.get("RESULTS_ROOT") or _ROOT))
        .expanduser()
        .resolve(strict=True)
    )
    single_node = source if re.fullmatch(r"node\d+", source.name) else None
    runs = _runs(source.parent if single_node else source, args)
    platforms = {run.parent.parent.name for run in runs}
    if len(platforms) > 1:
        raise ValueError("Select a single platform directory (gb200 or h800)")
    platform = "h800" if platforms == {"h800"} else "gb200"
    name = f"{platform}-comm-simplify-{datetime.now():%Y%m%d-%H%M%S}.zip"
    output = args.output or source / name
    if output.suffix != ".zip" or output.exists() or output.is_symlink():
        raise ValueError(f"Expected a new .zip file: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    missing = []
    with TemporaryDirectory(dir=output.parent, prefix=".simplify-") as temp:
        staging = Path(temp) / output.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for run in runs:
                prefix = Path(platform) / run.parent.name / run.name
                nodes = sorted(
                    p for p in run.iterdir() if p.is_dir() and not p.is_symlink() and re.fullmatch(r"node\d+", p.name)
                )
                if single_node:
                    nodes = [single_node]
                elif run / "node0" not in nodes:
                    missing.append(str(prefix / "node0"))
                for node in nodes:
                    relative = prefix / node.name
                    files = [p for p in node.iterdir() if p.is_file() and not p.is_symlink()]
                    # Clocks and rank manifests are useful even on nodes without a profiler.
                    ranks = [p for p in files if re.fullmatch(r"rank\d+\.json", p.name)]
                    selected = ranks + [p for p in files if p.name in _SIDECARS]
                    if single_node or args.nsys == "all" or node.name == "node0":
                        raw = [p for p in files if p.suffix == ".nsys-rep" and p.stat().st_size]
                        if len(raw) != 1 or not ranks or any(not p.stat().st_size for p in ranks):
                            missing.append(str(relative))
                        # A failed run may still have a usable timeline even without rank JSONs.
                        selected.extend(raw)
                        reports.extend((relative / p.name).as_posix() for p in sorted(raw))
                    for file in sorted(selected):
                        before = file.stat()
                        archive.write(file, (relative / file.name).as_posix())
                        after = file.stat()
                        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                            raise ValueError(f"File changed during collection. Wait for the run to finish: {file}")
            if not reports:
                raise ValueError(f"No non-empty Nsys report. Check {missing or source}")
            archive.writestr("manifest.json", json.dumps({"reports": reports, "incomplete": missing}, indent=2))
        # An exclusive link publishes the finished ZIP without replacing a concurrent collection.
        os.link(staging, output)
    for node in missing:
        _LOG.warning("Incomplete trace or rank metadata, see node logs: %s", node)
    _LOG.info("Download: %s (%d reports, %.2f MiB)", output.resolve(), len(reports), output.stat().st_size / 2**20)


def main() -> None:
    """Create a download archive without exporting or analysing reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="Results root, variant, DP run or node directory")
    parser.add_argument("--results-root", type=Path, help="Same root as the benchmark launchers")
    parser.add_argument("--gpu", type=int, help="Only collect this total GPU count")
    parser.add_argument("--ag-cta", type=int)
    parser.add_argument("--rs-cta", type=int)
    parser.add_argument("--nsys", choices=("node0", "all"), default="node0", help="Reports to include (default node0)")
    parser.add_argument("--output", "-o", type=Path, help="New ZIP file, by default under the source directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.path and args.results_root:
        parser.error("Choose a positional source or --results-root")
    try:
        _pack(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
