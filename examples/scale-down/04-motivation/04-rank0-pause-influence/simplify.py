# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect only node0 evidence from the selected single-rank pause experiments."""

import argparse
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from rank0_workloads import SHAPES, SM_COUNTS, experiment_identity


_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[4] / "results/scale-down/04-motivation/04-rank0-pause-influence"
_PREFIX = "rank0_pause_influence_on_"
_RUN = re.compile(
    r"dp(\d+)(?:-ag(\d+))?(?:-rs(\d+))?(?:-base-pause-(?P<base>\d+))?"
    r"(?:-pause-rank-(?P<rank>\d+))?(?P<sync>-sync-only)?-.+"
)
_OPTIONAL = ("command.txt", "clocks.csv", "benchmark.log", "rank0-summary.csv")


def _node(source: Path) -> Path:
    if source.is_symlink():
        raise ValueError(f"Refusing symlink {source}")
    node = source if source.name == "node0" else source / "node0"
    if not node.is_dir() or node.is_symlink():
        raise ValueError(f"Expected a run directory or node0, got {source}")
    return node.resolve()


def _latest(root: Path, args: argparse.Namespace) -> list[Path]:
    """Select one matching run per variant. Keep legacy flat-layout results readable."""
    base = root / args.platform if (root / args.platform).is_dir() else root
    folders = [base / f"{_PREFIX}{variant}" for variant in SHAPES]
    if not any(p.is_dir() for p in folders):
        folders = [base]
    selected = []
    for folder in folders:
        if folder.is_symlink():
            continue
        runs = []
        for path in folder.glob("dp*"):
            match = _RUN.fullmatch(path.name)
            if match and bool(match["sync"]) == args.sync_only and path.is_dir() and not path.is_symlink():
                filters = (args.gpu, args.ag_cta, args.rs_cta, args.base_pause, args.pause_rank)
                values = (*match.groups()[:4], match["rank"] or "0")
                if all(want is None or str(want) == value for want, value in zip(filters, values, strict=True)):
                    runs.append(path)
        if runs:
            selected.append(_node(max(runs, key=lambda p: (p.stat().st_mtime_ns, p.name))))
    if not selected:
        raise ValueError(f"No matching pause experiments under {root}")
    return selected


def _pack(nodes: list[Path], output: Path, platform: str) -> None:
    if output.suffix != ".zip" or output.exists() or output.is_symlink():
        raise ValueError(f"Expected a new .zip file, got {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    with TemporaryDirectory(dir=output.parent, prefix=".simplify-") as temp:
        staging = Path(temp) / output.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for node in nodes:
                meta = node / "run.json"
                if meta.is_symlink() or not meta.is_file():
                    raise ValueError(f"Missing regular file {meta}")
                cfg = json.loads(meta.read_text())
                variant, _ = experiment_identity(cfg)
                match = _RUN.fullmatch(node.parent.name)
                if match and cfg.get("pause_rank", 0) != int(match["rank"] or 0):
                    raise ValueError(f"Pause rank and directory disagree in {meta}")
                if match and cfg.get("sync_only", False) is not bool(match["sync"]):
                    raise ValueError(f"Sync-only mode and directory disagree in {meta}")
                if cfg.get("platform", "gb200") != platform:
                    raise ValueError(f"Expected {platform} results in {meta}")
                # Reports produced before pause settings were included in the filename.
                report = node / cfg.get("nsys_report", f"{platform}-{cfg['experiment']}.nsys-rep")
                if report.is_symlink() or not report.is_file() or not report.stat().st_size:
                    raise ValueError(f"Missing nonempty report {report}")
                prefix = Path(node.parent.name) / "node0"
                if "variant" in cfg:
                    folder = f"{_PREFIX}{variant}"
                    if node.parents[1].name.startswith(_PREFIX) and node.parents[1].name != folder:
                        raise ValueError(f"Variant and directory disagree in {meta}")
                    prefix = Path(platform) / folder / prefix
                if (prefix / "run.json").as_posix() in archive.namelist():
                    raise ValueError("Duplicate operator and run name in archive")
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
    """Pack explicit runs or the latest matching run for each operator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories or their node0 directories")
    parser.add_argument("--platform", choices=SM_COUNTS, default="gb200")
    parser.add_argument("--results-root", type=Path, help="Use the latest matching run per operator")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--ag-cta", type=int)
    parser.add_argument("--rs-cta", type=int)
    parser.add_argument("--base-pause", type=int, help="Select runs labelled with this base pause in SM cycles")
    parser.add_argument("--pause-rank", type=int, help="Select runs for this global pause rank")
    parser.add_argument("--sync-only", action="store_true", help="Select sync-only runs instead of pause sweeps")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.runs and (
        args.sync_only
        or any(
            arg is not None
            for arg in (args.results_root, args.gpu, args.ag_cta, args.rs_cta, args.base_pause, args.pause_rank)
        )
    ):
        parser.error("Use explicit runs or discovery filters")
    try:
        if args.runs:
            nodes = [_node(path) for path in args.runs]
            root = nodes[0].parent.parent
        else:
            root = args.results_root or Path(os.environ.get("RESULTS_ROOT") or _ROOT)
            nodes = _latest(root, args)
        bases = set()
        ranks = set()
        sync_modes = set()
        for node in nodes:
            _LOG.info("Collecting %s", node)
            match = _RUN.fullmatch(node.parent.name)
            bases.add(match["base"] if match else None)
            ranks.add(int(match["rank"] or 0) if match else 0)
            sync_modes.add(bool(match and match["sync"]))
        if not args.runs and len(ranks) > 1:
            raise ValueError("Latest runs have different pause ranks. Select one with --pause-rank")
        tag = f"-base-pause-{next(iter(bases))}" if len(bases) == 1 and None not in bases else ""
        if len(ranks) == 1 and ranks != {0}:
            tag += f"-pause-rank-{next(iter(ranks))}"
        if sync_modes == {True}:
            tag += "-sync-only"
        name = f"{args.platform}-rank0-pause-simplify{tag}-{datetime.now():%Y%m%d-%H%M%S}.zip"
        _pack(nodes, args.output or root / name, args.platform)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
