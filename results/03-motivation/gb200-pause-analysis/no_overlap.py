# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check the DP4 CTA2 GB200 no-overlap capture against the five fixed cases."""

import csv
import re
import runpy
import sqlite3
import statistics as st
import subprocess
import tempfile
from pathlib import Path


out = Path(__file__).resolve().parent
export = runpy.run_path(
    str(out.parents[2] / "examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/nvlink_intervals.py")
)["export"]
reports = sorted(out.with_name("gb200-no-overlap-simplify").glob("dp4-cta2-*/00-*/node0/*.nsys-rep")) + sorted(
    out.with_name("gb200-simplify").glob("dp4-cta2-*/*/node0/*.nsys-rep")
)
assert len(reports) == 6
grids = [
    2176,
    2720,
    139264,
    448,
    5440,
    456,
    160,
    20480,
    1056,
    960,
    24576,
    32,
    32,
    64,
    4096,
    4096,
    608,
    8,
    608,
    8,
    4864,
    448,
    2240,
    456,
    160,
    20480,
]


def _busy(intervals):
    end = total = 0
    for x, y in sorted(intervals):
        total += max(0, y - max(x, end))
        end = max(end, y)
    return total


def _bandwidth(samples, windows):
    dt = rx = tx = 0
    for r in samples:
        start, end = int(r[1]), int(r[2])
        if any(a <= start and end <= b for a, b in windows):
            dt += end - start
            rx += float(r[6])
            tx += float(r[9])
    return rx / dt, tx / dt


rows = []
names = set()
for mode, rep in enumerate(reports):
    p = rep.parent
    assert p.parent.name.startswith(f"{mode:02}-") and "status=0" in (p / "run_info.txt").read_text()
    cfg = (p / "config.yaml").read_text()
    assert "cuda_graph_impl: full_iteration" in cfg and "fsdp3_persistent_kernel_rs_ag: true" in cfg
    assert ("fsdp3_no_overlap: true" in cfg) == (mode == 0)
    log = (p / "train.log").read_text()
    losses = re.findall(r"iteration +(\d+)/ +10 .*?lm loss: (\S+).*?grad norm: (\S+)", log)
    if mode == 0:
        reference = losses
    assert len(losses) == 10 and reference == losses
    step = st.median(
        float(x) for x in re.findall(r"iteration +[567]/ +10 .*?elapsed time per iteration \(ms\): ([\d.]+)", log)
    )
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "nsys.sqlite"
        subprocess.run(["nsys", "export", "-t", "sqlite", "-o", file, rep], check=True, stdout=subprocess.DEVNULL)
        db = sqlite3.connect(file)
        uuids = list(db.execute("select id,uuid from TARGET_INFO_GPU order by id"))
        if mode == 0:
            ids = uuids
        assert uuids == ids and len({u for _, u in ids if u}) == 4
        links = Path(tmp) / "links.csv"
        export(db, links, gpus=4, peak_gb_s=900)
        with links.open() as f:
            samples = [r for r in csv.reader(f) if r[4] == "ok"]
        for gpu in range(4):
            k = db.execute(
                """select start,end,streamId,gridX,value,graphId from CUPTI_ACTIVITY_KIND_KERNEL
                join StringIds on demangledName=id where deviceId=? order by start""",
                (gpu,),
            ).fetchall()
            starts = [x for x in k if x[3] == 2176 and x[4].startswith("nvjet")]
            adds = [x for x in k if x[3] == 91290 and "CUDAFunctor_add<c10::BFloat16>" in x[4]]
            plans = [x for x in k if x[4].startswith("ncclSym")]
            assert len(starts) == len(adds) == 32 and len(plans) == 70
            assert len({x[5] for x in starts + adds + plans}) == 1 and starts[0][5]
            comm = [x for x in k if "nccl" in x[4].lower()]
            windows = []
            data = []
            for j, (t, _, s, *_) in enumerate(starts):
                if j % 8 in (0, 7):
                    continue
                stop = starts[j + 1][0]
                layer = [x for x in k if t <= x[0] < stop and x[2] == s][:26]
                assert [x[3] for x in layer] == grids and all(x[5] == starts[0][5] for x in layer)
                names.add(tuple(x[4] for x in layer))
                end = layer[-1][1]
                assert end <= stop and adds[j][0] >= end
                if mode == 0:
                    assert not any(x < end and y > t for x, y, *_ in comm + adds)
                    (plan,) = [x for x in plans if starts[j - 1][0] < x[0] and x[1] <= t]
                else:
                    plan = min(plans, key=lambda x: abs(x[0] - t))
                    assert plan[0] < end and plan[1] > t
                windows.append(plan[:2])
                active = _busy([x[:2] for x in layer])
                data.append([plan[1] - plan[0], active, adds[j][1] - adds[j][0], stop - t])
            assert len(set(windows)) == 24
            rx, tx = _bandwidth([r for r in samples if int(r[0]) == gpu], windows)
            rows.append([mode, gpu, *[st.mean(v) / 1e6 for v in zip(*data)], rx, tx, step])
        db.close()
assert len(names) == 1, len(names)
with (out / "no-overlap.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("case gpu comm_ms compute_ms add_ms interval_ms rx_GBs tx_GBs log_step_5_7_median_ms".split())
    w.writerows(rows)
