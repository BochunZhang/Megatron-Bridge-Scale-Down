# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check node 0 AG/RS measurements and package raw traces or server-side analysis."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from plot import MissingTimingSamples, _metadata, analyse_reports, check_sweep
from sm_tail import TailRule, add_tail_options
from sweep import LEGACY_SUITES, MODEL, ROOT, SHAPES


_LOG = logging.getLogger(__name__)
_DEFAULT = ROOT / "results/scale-down/06-motivation/01-ag-rs-influence-on-comp"
_BATCH = re.compile(r"dp(4|8|16|32|64)-[a-zA-Z0-9_.-]+")
_ORIGINAL = ("gemm", "gemm_sensitive", "rmsnorm", "gemm_sensitive_margin", "gemm_recv_only")
_SIX_VARIANTS = (*_ORIGINAL, "gemm_sensitive_recv_only")


def _select(root: Path, args: argparse.Namespace) -> dict[int, Path]:
    candidates = defaultdict(list)
    for path in root.iterdir():
        match = _BATCH.fullmatch(path.name)
        if match and not path.is_symlink() and path.is_dir():
            candidates[int(match[1])].append(path)
    if args.run:
        selected = {}
        for name in args.run:
            match = _BATCH.fullmatch(name)
            if not match or root / name not in candidates[int(match[1])]:
                raise ValueError(f"Unknown batch {name!r} under {root}")
            world = int(match[1])
            if world in selected:
                raise ValueError(f"Select only one batch for DP{world}")
            selected[world] = root / name
        return selected
    missing = set(args.gpu or []) - candidates.keys()
    if missing:
        raise ValueError(f"No batches for GPU counts {sorted(missing)} under {root}")
    if not candidates:
        raise ValueError(f"No dp<GPU>-<RUN_TIME> batches under {root}")
    selected = {}
    for world in sorted(args.gpu or candidates):
        runs = sorted(candidates[world])
        if len(runs) > 1:
            if any(not re.fullmatch(r"dp\d+-\d{8}-\d{6}", p.name) for p in runs):
                raise ValueError(f"Custom timestamps, choose --run explicitly from {[p.name for p in runs]}")
            _LOG.info("DP%d selected %s of %d batches", world, runs[-1].name, len(runs))
        selected[world] = runs[-1]
    return selected


def _stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    if path.is_symlink() or not path.is_file() or not stat.st_size:
        raise ValueError(f"Expected a nonempty regular file at {path}")
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _default_variants(batch: Path) -> list[str]:
    # An interrupted current run must never be mistaken for a completed older sweep.
    meta = batch / "gemm/node0/rank0.json"
    if not meta.is_file():
        return list(SHAPES)
    cfg = json.loads(meta.read_text())
    present = {name for name in SHAPES if (batch / name).exists()}
    for suite in LEGACY_SUITES:
        if cfg.get("suite_variants") == suite and present.issubset(suite):
            return suite
    if "suite_variants" in cfg or not present.issubset(_SIX_VARIANTS):
        return list(SHAPES)
    if "compute_sync" not in cfg and not (batch / "gemm_sensitive_recv_only").exists():
        return list(_ORIGINAL)
    return list(_SIX_VARIANTS)


def _check(batches: dict[int, Path], variants: list[str] | None) -> dict[Path, tuple[int, int, int]]:
    files = {}
    errors = []
    for world, batch in batches.items():
        controls: dict[str, object] = {}
        for variant in variants or _default_variants(batch):
            node = batch / variant / "node0"
            report = node / f"{variant}-dp{world}.nsys-rep"
            try:
                if node.is_symlink() or node.parent.is_symlink():
                    raise ValueError("Unexpected symlink in the node path")
                sync = batch / ".sync" / variant
                if sync.exists() and (sync / "after/decision").read_text().strip() != "ready":
                    raise ValueError("Multi-node completion check failed")
                files[report] = _stamp(report)
                if set(node.glob("*.nsys-rep")) != {report}:
                    raise ValueError("Multiple Nsys reports for this operator")
                ranks = sorted(node.glob("rank*.json"))
                for path in ranks:
                    files[path] = _stamp(path)
                cfg = _metadata(node)[0]
                if (cfg["world"], cfg["variant"]) != (world, variant):
                    raise ValueError("GPU count or variant disagrees with the directory")
                check_sweep(cfg, controls)
                for name in ("command.txt", "benchmark.log"):
                    path = node / name
                    if path.is_file() and not path.is_symlink() and path.stat().st_size:
                        files[path] = _stamp(path)
                _LOG.info(
                    "OK  %s/%s  %d rank JSONs  %.1f MiB", batch.name, variant, len(ranks), files[report][1] / 2**20
                )
            except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
                errors.append(f"{node}: {exc}")
    if errors:
        raise ValueError("Incomplete or inconsistent measurements:\n" + "\n".join(errors))
    return files


def _collect(args: argparse.Namespace) -> None:
    rule = TailRule(args.sm_tail_ratio, args.sm_tail_min_samples)
    root = args.results_root.expanduser().resolve(strict=True)
    batches = _select(root, args)
    files = _check(batches, args.variant)
    reports = [p for p in files if p.suffix == ".nsys-rep"]
    _LOG.info("Checked %d reports, %.1f MiB of source files", len(reports), sum(v[1] for v in files.values()) / 2**20)
    if args.check_only:
        return

    label = "-".join(f"dp{gpu}" for gpu in batches)
    mode = "summary" if args.summary_only else "raw"
    output = args.output or root / f"ag-rs-{label}-{mode}-{datetime.now():%Y%m%d-%H%M%S}.zip"
    if output.suffix != ".zip" or output.exists() or output.is_symlink():
        raise ValueError(f"Expected a new .zip file at {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        mode=mode,
        batches=[b.name for b in batches.values()],
        variants=sorted({p.parent.parent.name for p in reports}),
        min_gbps=args.min_gbps if args.summary_only else None,
        sm_tail=asdict(rule) if args.summary_only else None,
        timing_status="complete" if args.summary_only else "not_analysed",
        source_reports=[p.relative_to(root).as_posix() for p in reports],
    )
    with TemporaryDirectory(dir=output.parent, prefix=".ag-rs-") as temp:
        staging = Path(temp) / output.name
        analysis = Path(temp) / "analysis"
        if args.summary_only:
            render = find_spec("matplotlib") is not None
            if not render:
                _LOG.info("Matplotlib unavailable. Including CSVs without figures.")
            try:
                analyse_reports(
                    reports, out=analysis, nsys_bin=args.nsys_bin, render=render, min_gbps=args.min_gbps, rule=rule
                )
            except MissingTimingSamples as exc:
                # Keep the SM evidence even if NVLink/timing gates excluded an entire point.
                manifest.update(timing_status="incomplete", timing_error=str(exc))
                _LOG.warning("%s Retaining the diagnostic ZIP.", exc)
            except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError, ImportError) as exc:
                raise ValueError(f"Analysis failed, omit --summary-only to collect raw traces. {exc}") from exc
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for path in files:
                if args.summary_only and path.suffix == ".nsys-rep":
                    continue
                archive.write(path, path.relative_to(root))
            if args.summary_only:
                for item in sorted(analysis.iterdir()):
                    archive.write(item, f"analysis/{item.name}")
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        for path, before in files.items():
            if _stamp(path) != before:
                raise ValueError(f"File changed during collection, retry after the run finishes: {path}")
        # Publish only a closed archive, without replacing a concurrent collection.
        os.link(staging, output)
    _LOG.info("Download %s (%.2f MiB)", output.resolve(), output.stat().st_size / 2**20)
    if manifest["timing_status"] == "incomplete":
        raise SystemExit(1)


def main() -> None:
    """Select at most one batch per GPU count, defaulting to the latest timestamp."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results-root", type=Path, default=_DEFAULT, help=f"Default: {_DEFAULT}")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--gpu", type=int, nargs="+", choices=MODEL, help="Require the listed GPU counts")
    source.add_argument("--run", nargs="+", help="Explicit dpN-<RUN_TIME> directory names under the root")
    parser.add_argument(
        "--variant",
        nargs="+",
        choices=SHAPES,
        help=f"Default: all {len(SHAPES)} variants, or the recorded legacy suite",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", "--dry-run", action="store_true", help="Inspect inputs without writing a ZIP")
    mode.add_argument(
        "--summary-only", action="store_true", help="Run nsys export and package analysis without traces"
    )
    parser.add_argument("--nsys-bin", default=os.getenv("NSYS_BIN"))
    parser.add_argument("--min-gbps", type=float, default=0, help="Minimum directional rate for --summary-only")
    add_tail_options(parser)
    parser.add_argument("-o", "--output", type=Path, help="New ZIP file, defaults to the results root")
    args = parser.parse_args()
    if args.min_gbps and not args.summary_only:
        parser.error("--min-gbps requires --summary-only")
    if not args.summary_only and (args.sm_tail_ratio, args.sm_tail_min_samples) != (
        TailRule.ratio,
        TailRule.min_samples,
    ):
        parser.error("SM tail options require --summary-only")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        _collect(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
