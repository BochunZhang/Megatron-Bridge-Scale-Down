# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Match traces across native, NVBit-loaded and dynamically instrumented processes."""

import csv
import hashlib
import importlib.util
import logging
import math
import os
import random
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("flag_fence", HERE.parent / "flag-fence/measure.py")
fence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fence)
LOG = logging.getLogger(__name__)
CYCLES = (0, 768, 512, 576)
STAGES = {"native": {0: "A", 2: "C", 3: "D", 4: "K"}, "loaded": {4: "L"}, "injected": {5: "N"}, "tail": {6: "T"}}
REPEATS = 32
METRICS = (
    "local",
    "group",
    "foreground",
    "observe",
    "before_or",
    "after_or",
    "recovery",
    "clear_to_and",
    "dispatch",
    "on_span",
    "on_to_observe",
    "off_delay",
    "off_span",
    "local_minus_fg",
    "group_minus_fg",
    "group_lo",
    "group_hi",
    "last_issue",
    "handoff",
    "work",
)
FALLBACK = "h800-unsupported-use-C"
TAIL_METRICS = ("on_to_local", "on_to_foreground")


def _plan(stage):
    for batch in (CYCLES[:2], CYCLES[2:]):
        for i in range(REPEATS):
            rng = random.Random(20261230 + i)
            jitter, seed = rng.randint(250000, 300000), rng.getrandbits(32)
            order = [(path, c) for path in STAGES[stage] for c in batch]
            rng.shuffle(order)
            for path, c in order:
                yield path, c, i, jitter, seed


def _text(stage):
    return "".join(" ".join(map(str, p)) + "\n" for p in _plan(stage))


def _check_wait_exit(sass, site):
    """Cross-check the dynamically chosen offset against the uninstrumented executable."""
    sections = [s for s in sass.split("Function : ") if "11waitWorkersE" in s.split("\n", 1)[0]]
    if len(sections) != 1:
        raise ValueError("Missing or ambiguous waitWorkers SASS")
    code = re.findall(r"/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);", sections[0])
    exits = [
        int(offset, 16)
        for i, (offset, instruction) in enumerate(code)
        if 0 < i < len(code) - 2
        and re.fullmatch(r"@!?P\d+\s+EXIT", instruction.strip())
        and code[i - 1][1].startswith("STG.E.64 ")
        and code[i + 1][1].startswith("STG.E.64 ")
        and code[i + 2][1].strip() == "EXIT"
    ]
    match = re.search(r"offset=([0-9a-fA-F]+)\s+sass=.*\bEXIT\b", site)
    if not match or exits != [int(match[1], 16)]:
        raise ValueError("Incorrect waitWorkers Stream exit")


def _check_log(log, stage, *, sass=None):
    lines = log.splitlines()
    phase = list(STAGES).index(stage)
    expected = int(stage in ("injected", "tail"))
    if f"PLACEHOLDER_VERIFIED phase={phase} set={expected} clear={expected}" not in lines:
        raise ValueError("Missing placeholder check")
    if lines.count("BITMAP_OUTPUTS_VERIFIED") != 1 or lines.count("NVBIT_PAUSE_TOOL_LOADED") != int(phase > 0):
        raise ValueError("Wrong tool or missing full output check")
    targets = [x for x in lines if x.startswith("NVBIT_TARGET ")]
    if targets != ["NVBIT_TARGET waitWorkers"] * int(stage == "tail") + ["NVBIT_TARGET pausePlaceholder"] * expected:
        raise ValueError("Unexpected instrumentation target")
    sites = [line.split()[1] for line in lines if line.startswith("NVBIT_SITE ")]
    if sites != (["value=1", "value=0"] if expected else []):
        raise ValueError("Wrong NVBit sites")
    if stage == "tail":
        warmup = [x for x in lines if x.startswith("WAIT_EXIT_VERIFIED ")]
        if warmup != ["WAIT_EXIT_VERIFIED stamp=0 flag=0 set=0", "WAIT_EXIT_VERIFIED stamp=1 flag=1 set=1"]:
            raise ValueError("Missing waitWorkers positive or negative control")
        on, off = [x for x in lines if x.startswith("NVBIT_SITE ")]
        if (
            not lines.index(targets[0])
            < lines.index(on)
            < lines.index(warmup[0])
            < lines.index(warmup[1])
            < lines.index(targets[1])
            < lines.index(off)
            or "EXIT" not in off
        ):
            raise ValueError("Incorrect T target order")
        _check_wait_exit(sass or "", on)
    if [x for x in lines if x.startswith("VERIFIED phase=")] != [
        f"VERIFIED phase={phase} path={p} cycles={c} repeat={i}" for p, c, i, _, _ in _plan(stage)
    ]:
        raise ValueError("Launch sequence mismatch")
    devices = [x for x in lines if x.startswith("DEVICE_UUID ")]
    if len(devices) != 4 or len({s.split()[-1] for s in devices}) != 4:
        raise ValueError("Incomplete GPU inventory")
    return devices


def _edges(rows):
    h = rows[0]
    on = h["path"] in (3, 4, 5, 6)
    off = h["path"] in (4, 5, 6)
    fields = ("set_begin", "clear_begin", "clear_end", "set_hits", "clear_hits")
    if any(any(r[k] != h[k] for k in fields) for r in rows):
        raise ValueError("Inconsistent edges")
    if (h["set_hits"], h["clear_hits"]) != (int(on), int(off)):
        raise ValueError("Missing or duplicate store")
    if on:
        if (
            not h["pre_write"] <= h["set_begin"] <= h["post_write"] <= h["work_begin"]
            or h["observed"] < h["set_begin"]
        ):
            raise ValueError("Invalid entry")
    elif h["set_begin"]:
        raise ValueError("Unexpected entry")
    if off:
        if not h["work_end"] <= h["clear_begin"] <= h["clear_end"] or h["clear_begin"] > h["and_begin"]:
            raise ValueError("Invalid exit")
    elif h["clear_begin"] or h["clear_end"]:
        raise ValueError("Unexpected exit")
    return dict(
        dispatch=(h["set_begin"] - h["pre_write"]) / 1000 if on else None,
        on_span=(h["post_write"] - h["set_begin"]) / 1000 if on else None,
        on_to_observe=(h["observed"] - h["set_begin"]) / 1000 if on else None,
        off_delay=(h["clear_begin"] - h["work_end"]) / 1000 if off else None,
        off_span=(h["clear_end"] - h["clear_begin"]) / 1000 if off else None,
        work=(h["work_end"] - h["work_begin"]) / 1000,
    )


def _read(root, stage):
    folder = root / stage
    if (folder / "plan.txt").read_text() != _text(stage):
        raise ValueError("Plan changed")
    previous = 0
    with (folder / "flag.csv").open() as f, (folder / "events.csv").open() as e:
        flags, events = csv.DictReader(f), csv.DictReader(e)
        for point in _plan(stage):
            p, c, i, jitter, seed = point
            raw = fence._take(flags, 240, point)
            ranks = fence._take(events, 4, point)
            if [r["rank"] for r in ranks] != list(range(4)) or any(
                r["checks"] < 32768 - 60 or r["polls"] < 4 or not 0 < r["event_ms"] < math.inf for r in ranks
            ):
                raise ValueError("Bad quiet replay")
            row = dict(
                arm=STAGES[stage][p],
                cycles=c,
                repeat=i,
                jitter=jitter,
                seed=seed,
                ms=max(r["event_ms"] for r in ranks),
            )
            row.update(fence._timing(raw))
            row.update(_edges(raw))
            row["local_minus_fg"] = row["local"] - row["foreground"]
            row["group_minus_fg"] = row["group"] - row["foreground"]
            if row["pre_write"] <= previous:
                raise ValueError("Non-monotone request clock")
            previous = row["pre_write"]
            yield row
        if next(flags, None) or next(events, None):
            raise ValueError("Extra samples")


def _stats(records, fields):
    result = {}
    for k in fields:
        v = [r[k] for r in records if r[k] is not None]
        result[k + "_p50"] = median(v) if v else None
        result[k + "_p95"] = fence.sweep._p95(v) if v else None
    return result


def _tables(root, rows):
    stages = {r["arm"] for r in rows}
    metrics = METRICS + TAIL_METRICS if "T" in stages else METRICS
    if "T" in stages:
        for row in rows:
            start = row["dispatch"]
            row["on_to_local"] = row["local"] - start if start is not None else None
            row["on_to_foreground"] = row["foreground"] - start if start is not None else None
    groups = {(r["cycles"], r["arm"], r["repeat"]): r for r in rows}
    if len(groups) != len(rows):
        raise ValueError("Duplicate trials")
    summary = []
    paired = []
    for c in CYCLES:
        by_arm = {arm: [groups[c, arm, i] for i in range(REPEATS)] for arm in sorted(stages)}
        base = median(r["ms"] for r in by_arm["A"])
        for arm, replays in by_arm.items():
            ms = median(r["ms"] for r in replays)
            summary.append(
                dict(
                    cycles=c,
                    arm=arm,
                    n=len(replays),
                    bus_GBps=fence.sweep.BUS_MB / ms,
                    retention_pct=100 * base / ms,
                    within_10=sum(r["local"] < 10 for r in replays),
                    local_after_fg=sum(r["local_minus_fg"] > 0 for r in replays),
                    group_definitely_after_fg=sum(r["group_lo"] > r["foreground"] for r in replays),
                    min_resume_margin=min(r["resume_margin_lo"] for r in replays),
                    **_stats(replays, metrics),
                )
            )
        for a, b in ("AD", "CD", "DK", "KL", "LN", "AN", "CN", "KN", "NT", "CT", "DT", "AT"):
            if a not in by_arm or b not in by_arm:
                continue
            deltas = []
            for x, y in zip(by_arm[a], by_arm[b], strict=True):
                if (x["seed"], x["jitter"]) != (y["seed"], y["jitter"]):
                    raise ValueError("Unmatched pair")
                deltas.append({k: x[k] - y[k] if x[k] is not None and y[k] is not None else None for k in metrics})
            paired.append(
                dict(
                    cycles=c,
                    gain=f"{a}-{b}",
                    pairs=len(deltas),
                    local_wins=sum(d["local"] > 0 for d in deltas),
                    **_stats(deltas, metrics),
                )
            )
    for name, data in (("trials", rows), ("summary", summary), ("paired", paired)):
        fence.sweep._write(root / f"{name}.csv", data)


def _unsupported(device, stage, log):
    # Never relabel a missed pause, timeout, wrong data or a missing injection as unsupported.
    return (
        device == "h800"
        and stage != "native"
        and "PLACEHOLDER_VERIFIED" not in log
        and any(
            marker in log
            for marker in (
                "NVBIT_UNSUPPORTED_EXIT_LAYOUT",
                "unsupported GPU architecture",
                "unsupported SM version",
                "not supported by NVBit",
                "NVBit does not support",
                "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
            )
        )
    )


def _collect(root, run):
    device = (root / "device.txt").read_text().strip()
    devices = None
    rows = []
    status = "complete"
    for phase, stage in enumerate(STAGES):
        folder = root / stage
        if (
            stage == "tail"
            and not run
            and not folder.exists()
            and (
                "315d7c43f23db905ea2048ecd53fb7471bf2a9fd1346212b827cfcba3e16d2f9  measure.py"
                in (root / "sources.sha256").read_text().splitlines()
            )
        ):
            # Only the original six-arm archive can legitimately lack T.
            break
        if run:
            folder.mkdir()
            (folder / "plan.txt").write_text(_text(stage))
            env = os.environ.copy()
            if phase:
                env["LD_PRELOAD"] = str(root / "pause.so")
            LOG.info("START %s device=%s", stage, device)
            with (folder / "run.log").open("x") as out:
                proc = subprocess.run(
                    [str(root / "u8/latency"), "--red", str(folder), "4", str(phase)],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            (folder / "return.txt").write_text(f"{proc.returncode}\n")
        log = (folder / "run.log").read_text(errors="replace")
        if int((folder / "return.txt").read_text()):
            if not _unsupported(device, stage, log):
                raise RuntimeError(f"{stage} failed in {folder}\n{log[-1800:]}")
            status = FALLBACK
            LOG.warning("%s: %s", stage, status)
            break
        ids = _check_log(log, stage, sass=(root / "latency.sass").read_text() if stage == "tail" else None)
        if devices and ids != devices:
            raise ValueError("Device order changed")
        devices = ids
        rows.extend(_read(root, stage))
        _tables(root, rows)
        LOG.info("VERIFIED %s cumulative_pairs=%d", stage, len(rows))
    if run:
        (root / "status.txt").write_text(status + "\n")
    elif (root / "status.txt").read_text().strip() != status:
        raise ValueError("Inconsistent result status")
    LOG.info("STATUS %s", status)


def _package(root):
    keep = {".sha256", ".log", ".txt", ".csv", ".sass", ".ptx", ".rc"}
    files = [p for p in root.iterdir() if p.is_file() and p.suffix in keep and p.name != "contents.sha256"]
    for stage in STAGES:
        files.extend(p for p in (root / stage).glob("*") if p.is_file() and p.suffix in keep)
    manifest = root / "contents.sha256"
    with manifest.open("w") as f:
        for p in sorted(files):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n")
    with zipfile.ZipFile(root / f"{root.name}.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for p in [*files, manifest]:
            z.write(p, p.relative_to(root))


def main(phase: str, root: Path) -> None:
    """Collect on four GPUs, package on CPU, or recompute in a copy of the extracted ZIP."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if phase not in ("gpu", "post", "analyze"):
        raise ValueError(phase)
    _collect(root, phase == "gpu")
    if phase == "post":
        _package(root)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())
