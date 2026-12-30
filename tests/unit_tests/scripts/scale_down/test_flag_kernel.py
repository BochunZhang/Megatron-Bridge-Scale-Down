# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host validation for standalone and dynamic GPU pause markers."""

import importlib.util
import sys
from pathlib import Path

import pytest


SUITE = Path(__file__).resolve().parents[4] / "examples/scale-down/04-motivation/06-ag-rs-pause/flag-kernel"
pytestmark = pytest.mark.unit


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("sweep", "response", "t50", "analyze"):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("kernel_probe", SUITE / "measure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_and_coverage(bench):
    identities = {}
    for stage, cases in bench.STAGES.items():
        plan = list(bench._plan(stage))
        assert len(plan) == len(cases) * 4 * 32
        assert len(set(p[:3] for p in plan)) == len(plan)
        assert all(c in (0, 768) for _, c, *_ in plan[: len(plan) // 2])
        for p, c, i, jitter, seed in plan:
            assert p in cases and c in bench.CYCLES and 250000 <= jitter <= 300000
            assert identities.setdefault(i, (jitter, seed)) == (jitter, seed)


@pytest.mark.parametrize("path", [3, 4, 5, 6])
def test_store_edges(bench, path):
    off = path != 3
    sample = dict(
        path=path,
        pre_write=1000,
        set_begin=2400,
        post_write=2440,
        work_begin=2500,
        work_end=502500,
        clear_begin=502600 if off else 0,
        clear_end=502640 if off else 0,
        observed=2600,
        and_begin=503000,
        set_hits=1,
        clear_hits=int(off),
    )
    assert bench._edges([sample])["dispatch"] == 1.4
    assert bench._edges([sample])["off_delay"] == (0.1 if off else None)
    with pytest.raises(ValueError, match="duplicate"):
        bench._edges([dict(sample, set_hits=2)])
    with pytest.raises(ValueError, match="exit"):
        bench._edges([dict(sample, clear_begin=502400)])
    with pytest.raises(ValueError, match="entry"):
        bench._edges([dict(sample, set_begin=2480)])
    with pytest.raises(ValueError, match="entry"):
        bench._edges([dict(sample, observed=2300)])
    assert bench._edges([dict(sample, observed=2420)])["on_to_observe"] == 0.02


def test_tail_exit_and_warmup(bench):
    sass = """Function : _Z11waitWorkersE
    /*0010*/ @P0 EXIT ;
    /*0020*/ STG.E.64 [R2.64+0x4], R6 ;
    /*0030*/ @!P0 EXIT ;
    /*0040*/ STG.E.64 [R2.64+0x2c], R4 ;
    /*0050*/ EXIT ;
    """
    log = "\n".join(
        [
            "NVBIT_PAUSE_TOOL_LOADED",
            "NVBIT_TARGET waitWorkers",
            "NVBIT_SITE value=1 offset=30 sass=@!P0 EXIT ;",
            "WAIT_EXIT_VERIFIED stamp=0 flag=0 set=0",
            "WAIT_EXIT_VERIFIED stamp=1 flag=1 set=1",
            "NVBIT_TARGET pausePlaceholder",
            "NVBIT_SITE value=0 offset=f0 sass=EXIT ;",
            "PLACEHOLDER_VERIFIED phase=3 set=1 clear=1",
            *(f"DEVICE_UUID {i} uuid{i}" for i in range(4)),
            *(f"VERIFIED phase=3 path={p} cycles={c} repeat={i}" for p, c, i, _, _ in bench._plan("tail")),
            "BITMAP_OUTPUTS_VERIFIED",
        ]
    )
    assert len(bench._check_log(log, "tail", sass=sass)) == 4
    for wrong in ("10", "50"):
        with pytest.raises(ValueError, match="Stream exit"):
            bench._check_log(log.replace("offset=30", f"offset={wrong}"), "tail", sass=sass)
    with pytest.raises(ValueError, match="negative control"):
        bench._check_log(log.replace("flag=0 set=0", "flag=1 set=1"), "tail", sass=sass)
    with pytest.raises(ValueError, match="target"):
        bench._check_log(log.replace("TARGET waitWorkers", "TARGET pausePlaceholder"), "tail", sass=sass)


def test_injection_proof(bench):
    log = "\n".join(
        [
            "NVBIT_PAUSE_TOOL_LOADED",
            "NVBIT_TARGET pausePlaceholder",
            "NVBIT_SITE value=1 offset=0",
            "NVBIT_SITE value=0 offset=f0",
            "PLACEHOLDER_VERIFIED phase=2 set=1 clear=1",
            *(f"DEVICE_UUID {i} uuid{i}" for i in range(4)),
            *(f"VERIFIED phase=2 path={p} cycles={c} repeat={i}" for p, c, i, _, _ in bench._plan("injected")),
            "BITMAP_OUTPUTS_VERIFIED",
        ]
    )
    assert len(bench._check_log(log, "injected")) == 4
    with pytest.raises(ValueError, match="sites"):
        bench._check_log(log.replace("value=0", "value=1"), "injected")
    with pytest.raises(ValueError, match="placeholder"):
        bench._check_log(log.replace("clear=1", "clear=0"), "injected")


def test_fallback_scoped_to_unsupported_hopper(bench):
    marker = "NVBIT_UNSUPPORTED_EXIT_LAYOUT"
    assert bench._unsupported("h800", "injected", marker)
    assert not bench._unsupported("gb200", "injected", marker)
    assert not bench._unsupported("h800", "native", marker)
    assert not bench._unsupported("h800", "injected", "Worker handshake timeout")
    assert not bench._unsupported("h800", "injected", f"PLACEHOLDER_VERIFIED\n{marker}")
