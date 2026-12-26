# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack only node0 Nsys reports and rank0-live.csv by default for each matching GB200 latency run."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from latency_index import WARPS, read_index


_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[4] / "results/scale-down/04-motivation/03-memory-latency-detect"
_RUN = re.compile(r"dp(\d+)-ag(\d+)-rs(\d+)-.+")
_VARIANT = re.compile(r"latency_(\w+)_probe_(on|off)")
_RANK = re.compile(r"rank(\d+)\.json")
_NODE = re.compile(r"node\d+")
_DATA = re.compile(r"rank\d+-(?:index\.jsonl|live\.csv|warp\d+\.bin)")
_RESULTS = {"latency-summary.csv", "latency-groups.csv", "latency-kernels.csv", "metrics.csv"}
_LOGS = {"benchmark.log", "command.txt", "clocks.csv"}


def _runs(source: Path, args: argparse.Namespace) -> list[tuple[Path, int]]:
    candidates: Iterable[Path]
    if _RUN.fullmatch(source.name):
        candidates = [source]
    elif _VARIANT.fullmatch(source.name):
        candidates = source.glob("dp*")
    else:
        base = source / "gb200" if (source / "gb200").is_dir() else source
        candidates = base.glob("latency_*_probe_*/dp*")
    filters = args.gpu, args.ag_cta, args.rs_cta
    runs = []
    for path in candidates:
        match = _RUN.fullmatch(path.name)
        if not match or not _VARIANT.fullmatch(path.parent.name):
            continue
        if path.is_symlink() or path.parent.is_symlink() or not path.is_dir():
            continue
        if all(want is None or int(got) == want for want, got in zip(filters, match.groups(), strict=True)):
            runs.append((path, int(match[1])))
    if not runs:
        raise ValueError(f"No matching latency runs under {source}")
    return sorted(runs)


def _check_rank(node: Path, files: set[str], rank: int, *, probe: bool) -> None:
    cfg = json.loads((node / f"rank{rank}.json").read_text())
    if cfg["rank"] != rank or cfg["probe_enabled"] != probe or "sm_mhz_after" not in cfg:
        raise ValueError("unfinished or inconsistent rank metadata")
    required = {f"rank{rank}-index.jsonl"}
    if probe:
        required.update(f"rank{rank}-warp{w}.bin" for w in range(WARPS))
    if missing := required - files:
        raise ValueError(f"missing {sorted(missing)}")
    read_index(node, cfg)


def _snapshot(path: Path) -> tuple[int, int, int]:
    stat = path.lstat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _pack(args: argparse.Namespace) -> None:
    source = (
        (args.path or args.results_root or Path(os.environ.get("RESULTS_ROOT") or _ROOT))
        .expanduser()
        .resolve(strict=True)
    )
    single = source if _NODE.fullmatch(source.name) else None
    runs = _runs(source.parent if single else source, args)
    name = f"gb200-latency-simplify-{datetime.now():%Y%m%d-%H%M%S}.zip"
    output = (args.output or source / name).expanduser()
    if output.suffix != ".zip" or output.exists() or output.is_symlink():
        raise ValueError(f"Expected a new .zip file: {output}")
    compact = not (args.full or args.summary_only)
    nsys = args.nsys or ("node0" if compact else "all")
    reports, issues = [], []
    selected = {}
    for run, world in runs:
        prefix = Path("gb200") / run.parent.name / run.name
        probe = run.parent.name.endswith("_on")
        nodes = (
            [single]
            if single
            else sorted(p for p in run.iterdir() if _NODE.fullmatch(p.name) and not p.is_symlink() and p.is_dir())
        )
        if compact and not single and run / "node0" not in nodes:
            issues.append(f"{prefix}: missing node0")
        seen = set()
        for node in nodes:
            relative = prefix / node.name
            include_trace = single is not None or nsys == "all" or node.name == "node0"
            if compact and not include_trace:
                continue
            want_live = probe and node.name == "node0"
            files = set()
            traces = []
            for path in sorted(node.iterdir()):
                if path.is_symlink() or not path.is_file():
                    continue
                if not args.summary_only and include_trace and path.suffix == ".nsys-rep" and path.stat().st_size:
                    traces.append(str(relative / path.name))
                elif compact:
                    if not (want_live and path.name == "rank0-live.csv" and path.stat().st_size):
                        continue
                elif not (
                    path.name in _RESULTS
                    or path.name in _LOGS
                    or _RANK.fullmatch(path.name)
                    or (args.full and _DATA.fullmatch(path.name))
                ):
                    continue
                files.add(path.name)
                selected[path] = (str(relative / path.name), _snapshot(path))
            reports.extend(traces)
            if args.summary_only:
                if "latency-summary.csv" not in files:
                    issues.append(f"{relative}: missing latency-summary.csv")
            elif include_trace and len(traces) != 1:
                issues.append(f"{relative}: expected one Nsys report, found {len(traces)}")
            if compact:
                if want_live and "rank0-live.csv" not in files:
                    issues.append(f"{relative}: missing rank0-live.csv")
                continue
            ranks = [int(m[1]) for f in files if (m := _RANK.fullmatch(f))]
            if not ranks:
                issues.append(f"{relative}: missing rank metadata")
            for rank in sorted(ranks):
                if rank >= world or rank in seen:
                    issues.append(f"{relative}: unexpected or duplicate rank {rank}")
                seen.add(rank)
                if args.full:
                    try:
                        _check_rank(node, files, rank, probe=probe)
                    except (ValueError, KeyError, TypeError, OSError) as exc:
                        issues.append(f"{relative}/rank{rank}: {exc}")
        if not compact and not single and (absent := set(range(world)) - seen):
            issues.append(f"{prefix}: missing ranks {sorted(absent)}")

    for issue in issues:
        _LOG.warning("Incomplete: %s", issue)
    if not selected or (args.summary_only and not any(p.name == "latency-summary.csv" for p in selected)):
        raise ValueError("No matching results to package. Check the source and collection mode")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".simplify-") as temp:
        staging = Path(temp) / output.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            for path, (member, before) in selected.items():
                if _snapshot(path) != before:
                    raise ValueError(f"File changed during collection: {path}")
                archive.write(path, member)
            if not compact:
                manifest = dict(summary_only=args.summary_only, nsys=nsys, reports=reports, incomplete=issues)
                archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for path, (_, before) in selected.items():
            if _snapshot(path) != before:
                raise ValueError(f"File changed during collection: {path}")
        # Same filesystem, no replacement even if another collector finished first.
        os.link(staging, output)
    _LOG.info("Download: %s (%d reports, %.2f MiB)", output.resolve(), len(reports), output.stat().st_size / 2**20)


def main() -> None:
    """Collect all matching attempts, retaining their original variant, timestamp and node paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="Results root, variant, DP run or node directory")
    parser.add_argument("--results-root", type=Path, help="Same root as suite.sh")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cta", type=int, help="Both directions unless overridden")
    parser.add_argument("--ag-cta", type=int)
    parser.add_argument("--rs-cta", type=int)
    parser.add_argument("--nsys", choices=("node0", "all"), help="Reports to include (default node0, all with --full)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--full", action="store_true", help="Include raw samples and all replay data for offline analysis"
    )
    mode.add_argument("--summary-only", action="store_true", help="Only derived CSVs, rank JSONs and run logs")
    parser.add_argument("-o", "--output", type=Path, help="New ZIP file, by default under the input directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.path and args.results_root:
        parser.error("Choose a positional source or --results-root")
    if args.ag_cta is None:
        args.ag_cta = args.cta
    if args.rs_cta is None:
        args.rs_cta = args.cta
    try:
        _pack(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
