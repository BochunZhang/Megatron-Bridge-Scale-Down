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
import time
import zipfile
from itertools import combinations
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
MATRIX_SPEC = importlib.util.spec_from_file_location("bitmap_matrix", HERE / "matrix.py")
matrix = importlib.util.module_from_spec(MATRIX_SPEC)
MATRIX_SPEC.loader.exec_module(matrix)
PAUSE = HERE.parents[1] / "04-motivation/06-ag-rs-pause"
SPEC = importlib.util.spec_from_file_location("flag_fence", PAUSE / "flag-fence/measure.py")
fence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fence)
LOG = logging.getLogger(__name__)
# Retain the original plans and arm IDs for offline analysis of v1 archives only.
CYCLES = (0, 768, 512, 576)
STAGES = {"native": {0: "A", 2: "C", 3: "D", 4: "K"}, "loaded": {4: "L"}, "injected": {5: "N"}, "tail": {6: "T"}}
REPEATS = 32
SHARD_BYTES = 128 << 20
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


def _plan(stage, *, gpus=4):
    for batch in (CYCLES[:2], CYCLES[2:]):
        for i in range(REPEATS):
            rng = random.Random(20261230 + i)
            # With only one peer AG can finish before the four-GPU trigger.
            jitter = rng.randint(50000, 60000) if gpus == 2 else rng.randint(250000, 300000)
            seed = rng.getrandbits(32)
            order = [(path, c) for path in STAGES[stage] for c in batch]
            rng.shuffle(order)
            for path, c in order:
                yield path, c, i, jitter, seed


def _text(stage, *, gpus=4):
    return "".join(" ".join(map(str, p)) + "\n" for p in _plan(stage, gpus=gpus))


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


def _check_log(log, stage, *, gpus=4, sass=None, peers=(), device=None):
    lines = log.splitlines()
    phase = list(matrix.STAGES if device else STAGES).index(stage)
    expected = int(stage in ("injected", "tail"))
    if f"PLACEHOLDER_VERIFIED phase={phase} set={expected} clear={expected}" not in lines:
        raise ValueError("Missing placeholder check")
    if lines.count("BITMAP_OUTPUTS_VERIFIED") != 1 or lines.count("NVBIT_PAUSE_TOOL_LOADED") != int(phase > 0):
        raise ValueError("Wrong tool or missing full output check")
    targets = [x for x in lines if x.startswith("NVBIT_TARGET ")]
    target = "afterForeground" if device and stage == "tail" else "pausePlaceholder"
    if targets != ["NVBIT_TARGET waitWorkers"] * int(stage == "tail") + [f"NVBIT_TARGET {target}"] * expected:
        raise ValueError("Unexpected instrumentation target")
    sites = [line.split()[1] for line in lines if line.startswith("NVBIT_SITE ")]
    if sites != (["value=1", "value=0"] if expected else []):
        raise ValueError("Wrong NVBit sites")
    if device and expected:
        on, off = [x for x in lines if x.startswith("NVBIT_SITE ")]
        entry = off if stage == "tail" else on
        if not re.search(r"offset=0+\s", entry) or (stage == "injected" and "EXIT" not in off):
            raise ValueError("Incorrect NVBit entry or exit")
    if stage == "tail":
        warmup = [x for x in lines if x.startswith("WAIT_EXIT_VERIFIED ")]
        if warmup != ["WAIT_EXIT_VERIFIED stamp=0 flag=0 set=0", "WAIT_EXIT_VERIFIED stamp=1 flag=1 set=1"]:
            raise ValueError("Missing waitWorkers positive or negative control")
        on, off = [x for x in lines if x.startswith("NVBIT_SITE ")]
        order = [lines.index(s) for s in (targets[0], on, *warmup, targets[1], off)]
        if order != sorted(order) or (not device and "EXIT" not in off):
            raise ValueError("Incorrect predecessor and clear target order")
        check = matrix.check_wait_exit if device else _check_wait_exit
        check(sass or "", on)
    if not device:
        launches = [
            f"VERIFIED phase={phase} path={p} cycles={c} repeat={i}" for p, c, i, _, _ in _plan(stage, gpus=gpus)
        ]
    devices = []
    local = gpus // (1 + len(peers))
    for node, report in enumerate((log, *peers)):
        records = report.splitlines()
        if device:
            matrix.check_launches(records, stage, device, gpus, range(node * local, (node + 1) * local))
        elif [x for x in records if x.startswith("VERIFIED phase=")] != launches:
            raise ValueError(f"Launch sequence mismatch on node {node}")
        if node and (
            records.count("BITMAP_OUTPUTS_VERIFIED") != 1
            or any(x.startswith(("NVBIT_", "PLACEHOLDER_VERIFIED", "WAIT_EXIT_VERIFIED")) for x in records)
        ):
            raise ValueError(f"Unexpected instrumentation or incomplete run on node {node}")
        if peers:
            geometry = [s for s in records if s.startswith("BITMAP_MEASURE_START ")]
            if len(geometry) != 1 or not geometry[0].endswith(f" gpus={gpus} local={local} first={node * local}"):
                raise ValueError(f"Topology mismatch on node {node}")
        ids = [x for x in records if x.startswith("DEVICE_UUID ")]
        if [x.split()[1] for x in ids] != [str(node * local + i) for i in range(local)]:
            raise ValueError(f"Incorrect global rank inventory on node {node}")
        devices.extend(ids)
    if len(devices) != gpus or len({s.split()[-1] for s in devices}) != gpus:
        raise ValueError("Incomplete GPU inventory")
    return devices


def _edges(rows, *, paired=False):
    h = rows[0]
    on = h["path"] != 0 if paired else h["path"] in (3, 4, 5, 6)
    off = on if paired else h["path"] in (4, 5, 6)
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


def _read(root, stage, *, gpus, device=None):
    folder = root / stage
    expected = matrix.text(stage, device, gpus) if device else _text(stage, gpus=gpus)
    if (folder / "plan.txt").read_text() != expected:
        raise ValueError("Plan changed")
    previous = 0
    with (folder / "flag.csv").open() as f, (folder / "events.csv").open() as e:
        flags, events = csv.DictReader(f), csv.DictReader(e)
        points = matrix.plan(stage, device, gpus) if device else _plan(stage, gpus=gpus)
        for point in points:
            if device:
                p, c, i, jitter, seed = point.path, 0, point.repeat, point.jitter, point.seed
                ctas, warps = point.ctas, point.warps
                take = matrix.take
            else:
                p, c, i, jitter, seed = point
                ctas, warps = 4, 16
                take = fence._take
            workers = ctas * (warps - 1)
            raw = take(flags, gpus * workers, point)
            ranks = take(events, gpus, point)
            if [r["rank"] for r in ranks] != list(range(gpus)) or any(
                r["checks"] < SHARD_BYTES // 4096 - workers or r["polls"] < ctas or not 0 < r["event_ms"] < math.inf
                for r in ranks
            ):
                raise ValueError("Bad quiet replay")
            row = dict(
                arm=matrix.ARMS[p] if device else STAGES[stage][p],
                cycles=c,
                repeat=i,
                jitter=jitter,
                seed=seed,
                ms=max(r["event_ms"] for r in ranks),
            )
            if device:
                row.update(op=point.op, ctas=ctas, warps=warps, workers_per_cta=warps - 1)
            row.update(fence._timing(raw, gpus=gpus, ctas=ctas, worker_warps=warps - 1))
            row.update(_edges(raw, paired=bool(device)))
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


def _tables(root, rows, *, gpus):
    stages = {r["arm"] for r in rows}
    v2 = "warps" in rows[0]
    metrics = METRICS + TAIL_METRICS if v2 or "T" in stages else METRICS
    if v2:
        max_ctas = max(r["ctas"] for r in rows)
        for row in rows:
            for b in range(max_ctas):
                row.setdefault(f"cta{b}", None)
    if v2 or "T" in stages:
        for row in rows:
            start = row["dispatch"]
            row["on_to_local"] = row["local"] - start if start is not None else None
            row["on_to_foreground"] = row["foreground"] - start if start is not None else None

    def key(r):
        return (r["op"], r["ctas"], r["warps"], r["cycles"]) if v2 else (r["cycles"],)

    groups = {(key(r), r["arm"], r["repeat"]): r for r in rows}
    if len(groups) != len(rows):
        raise ValueError("Duplicate trials")
    summary = []
    paired = []
    for layout in dict.fromkeys(map(key, rows)) if v2 else [(c,) for c in CYCLES]:
        c = layout[-1]
        labels = dict(op=layout[0], ctas=layout[1], warps=layout[2], workers_per_cta=layout[2] - 1) if v2 else {}
        by_arm = {arm: [groups[layout, arm, i] for i in range(REPEATS)] for arm in sorted(stages)}
        base = median(r["ms"] for r in by_arm["A"])
        for arm, replays in by_arm.items():
            ms = median(r["ms"] for r in replays)
            summary.append(
                dict(
                    **labels,
                    cycles=c,
                    arm=arm,
                    n=len(replays),
                    bus_GBps=(gpus - 1) * SHARD_BYTES / 1e6 / ms,
                    retention_pct=100 * base / ms,
                    within_10=sum(r["local"] < 10 for r in replays),
                    local_after_fg=sum(r["local_minus_fg"] > 0 for r in replays),
                    group_definitely_after_fg=sum(r["group_lo"] > r["foreground"] for r in replays),
                    min_resume_margin=min(r["resume_margin_lo"] for r in replays),
                    **_stats(replays, metrics),
                )
            )
        for a, b in (
            combinations(sorted(stages), 2)
            if v2
            else ("AD", "CD", "DK", "KL", "LN", "AN", "CN", "KN", "NT", "CT", "DT", "AT", "DN")
        ):
            if a not in by_arm or b not in by_arm:
                continue
            deltas = []
            for x, y in zip(by_arm[a], by_arm[b], strict=True):
                if (x["seed"], x["jitter"]) != (y["seed"], y["jitter"]):
                    raise ValueError("Unmatched pair")
                deltas.append({k: x[k] - y[k] if x[k] is not None and y[k] is not None else None for k in metrics})
            paired.append(
                dict(
                    **labels,
                    cycles=c,
                    gain=f"{a}-{b}",
                    pairs=len(deltas),
                    local_wins=sum(d["local"] > 0 for d in deltas),
                    **_stats(deltas, metrics),
                )
            )
    for name, data in (("trials", rows), ("summary", summary), ("paired", paired)):
        for row in data:
            row["gpus"] = gpus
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


def _suffix(node: int) -> str:
    return f"-node{node}" if node else ""


def _publish(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def _launch(root: Path, stage: str, *, node: int, nodes: int, gpus: int, device: str) -> None:
    """Run one process per host. Only the rank-0 process loads the NVBit tool."""
    folder = root / stage
    plan = folder / "plan.txt"
    expected = matrix.text(stage, device, gpus)
    deadline = time.monotonic() + int(os.getenv("BITMAP_SYNC_TIMEOUT", "1800"))
    if not node:
        folder.mkdir()
        _publish(plan, expected)
    while not plan.exists():
        if (root / "gpu.rc").exists() or time.monotonic() >= deadline:
            raise RuntimeError(f"Missing publisher plan for {stage}")
        time.sleep(0.2)
    if plan.read_text() != expected:
        raise ValueError("Node schedules differ")
    phase = list(matrix.STAGES).index(stage)
    env = dict(os.environ, BITMAP_STAGE=str(folder), BITMAP_NODE=str(node))
    env.pop("LD_PRELOAD", None)
    if phase and not node:
        env["LD_PRELOAD"] = str(root / "pause.so")
    returns = [folder / f"return{_suffix(i)}.txt" for i in range(nodes)]
    exits = [root / f"gpu{_suffix(i)}.rc" for i in range(nodes)]

    def failed() -> bool:
        return any(
            int(code.read_text()) != 0 if code.exists() else exited.exists()
            for code, exited in zip(returns, exits, strict=True)
        )

    command = [str(root / "u8/latency"), "--matrix", str(folder), str(phase)]
    LOG.info("START %s node=%d", stage, node)
    with (
        (folder / f"run{_suffix(node)}.log").open("x") as out,
        subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env) as proc,
    ):
        while proc.poll() is None:
            if failed():
                proc.kill()
                break
            time.sleep(0.2)
        _publish(returns[node], f"{proc.wait()}\n")
    if nodes > 1:
        deadline = time.monotonic() + int(os.getenv("BITMAP_SYNC_TIMEOUT", "1800"))
        while not all(p.exists() for p in returns):
            if time.monotonic() >= deadline or failed():
                raise RuntimeError(f"Node failure or missing process in {folder}")
            time.sleep(0.2)
        if any(int(p.read_text()) for p in returns):
            raise RuntimeError(f"Distributed {stage} failed in {folder}")


def _collect(root, run):
    device = (root / "device.txt").read_text().strip()
    # The original six- and seven-arm archives predate the topology manifest.
    topology = root / "topology.txt"
    gpus, nodes = map(int, topology.read_text().split()) if run or topology.exists() else (4, 1)
    node = int(os.getenv("BITMAP_NODE", "0")) if run else 0
    if (
        gpus not in (2, 4, 8, 16, 32, 64)
        or not 0 <= node < nodes
        or gpus % nodes
        or gpus // nodes > 8
        or device not in ("h800", "gb200")
        or (device == "h800" and nodes != 1)
    ):
        raise ValueError("Invalid GPU topology")
    devices = None
    rows = []
    status = "complete"
    protocol = root / "protocol.txt"
    v2 = protocol.exists()
    if (run and not v2) or (v2 and protocol.read_text().strip() != "bitmap-v2"):
        raise ValueError("Expected bitmap-v2 protocol")
    for stage in matrix.STAGES if v2 else STAGES:
        folder = root / stage
        if (
            not v2
            and stage == "tail"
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
            _launch(root, stage, node=node, nodes=nodes, gpus=gpus, device=device)
            if node:
                continue
        log = (folder / "run.log").read_text(errors="replace")
        if int((folder / "return.txt").read_text()):
            if not _unsupported(device, stage, log):
                raise RuntimeError(f"{stage} failed in {folder}\n{log[-1800:]}")
            status = "h800-unsupported-use-B" if v2 else FALLBACK
            LOG.warning("%s: %s", stage, status)
            break
        peers = []
        for peer in range(1, nodes):
            if int((folder / f"return-node{peer}.txt").read_text()):
                raise RuntimeError(f"Failed worker on node {peer}")
            peers.append((folder / f"run-node{peer}.log").read_text(errors="replace"))
        ids = _check_log(
            log,
            stage,
            gpus=gpus,
            peers=peers,
            device=device if v2 else None,
            sass=(root / "latency.sass").read_text() if stage == "tail" else None,
        )
        if devices and ids != devices:
            raise ValueError("Device order changed")
        devices = ids
        rows.extend(_read(root, stage, gpus=gpus, device=device if v2 else None))
        LOG.info("VERIFIED %s cumulative_pairs=%d", stage, len(rows))
    if node:
        return
    _tables(root, rows, gpus=gpus)
    if run:
        (root / "status.txt").write_text(status + "\n")
    elif (root / "status.txt").read_text().strip() != status:
        raise ValueError("Inconsistent result status")
    LOG.info("STATUS %s", status)


def _package(root):
    keep = {".sha256", ".log", ".txt", ".csv", ".sass", ".ptx", ".rc"}
    files = [p for p in root.iterdir() if p.is_file() and p.suffix in keep and p.name != "contents.sha256"]
    for stage in matrix.STAGES if (root / "protocol.txt").exists() else STAGES:
        files.extend(p for p in (root / stage).glob("*") if p.is_file() and p.suffix in keep)
    manifest = root / "contents.sha256"
    with manifest.open("w") as f:
        for p in sorted(files):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n")
    with zipfile.ZipFile(root / f"{root.name}.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for p in [*files, manifest]:
            z.write(p, p.relative_to(root))


def main(phase: str, root: Path) -> None:
    """Collect on the configured GPUs, package on CPU, or recompute from an extracted ZIP."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if phase not in ("gpu", "post", "analyze"):
        raise ValueError(phase)
    _collect(root, phase == "gpu")
    if phase == "post":
        _package(root)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())
