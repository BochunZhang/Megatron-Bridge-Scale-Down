# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for pause decisions, striped restart and GPU launch entry points."""

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4] / "examples/scale-down"
DESIGN = ROOT / "05-design"
SCENARIOS = ROOT / "05-desgin-scenario"
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("case", ["latency", "local", "01-local-pause", "02-global-pause", "03-sm-checkpoint"])
def test_launch(case, tmp_path):
    path = {"latency": DESIGN / "02-sm-checkpoint", "local": DESIGN / "03-local-pause"}.get(case, SCENARIOS / case)
    env = dict(os.environ, DRY_RUN="1", GPUS="4", REPEATS="3", DELAY_NS="5000", ARCH="sm_100")
    command = ["bash", str(path / "run.sh")]
    result = subprocess.run(command, env=env, cwd=tmp_path, text=True, capture_output=True, check=True)
    assert f"case={case} gpus=4 repeats=3 delay_ns=5000" in result.stdout
    assert subprocess.run(command, env={**env, "GPUS": "1"}, cwd=tmp_path, check=False).returncode == 2
    assert not list(tmp_path.iterdir())


def test_counter_and_resume(tmp_path):
    code = r"""
#include "state.h"
#include <cassert>
#include <vector>
using namespace persistent_pause;
int main() {
  unsigned local = 0, global = 0;
  assert(decide(local, global, 0) == Run);
  local += 2;
  --local;
  assert(decide(local, global, 0) == Pause);
  ++global;
  local |= Yield;
  assert(decide(local, global, 3) == Exit);
  local &= LocalMask;
  assert(local == 1 && decide(local, global, 0) == Pause);
  --local;
  assert(decide(local, global, 0) == Pause);
  --global;
  assert(decide(local, global, 1ull << 63) == Pause);
  assert(decide(local, global, 0) == Run);

  using L = Stripe<224, 8>;
  for (unsigned blocks : {1, 2, 4, 6}) {
    for (unsigned packs : {1, 1791, 1792, 1793, 3584, 50001}) {
      std::vector<int> visits(packs);
      for (unsigned b = 0; b < blocks; ++b) {
        auto total = L::rounds(packs, b, blocks);
        auto checkpoint = total / 2;
        uint64_t next = 0;
        for (auto stop : {checkpoint, total}) {
          for (; next < stop; ++next) {
            auto base = L::offset(next, b, blocks);
            assert(base < packs);
            for (unsigned lane = 0; lane < 224; ++lane)
              for (unsigned k = 0; k < 8; ++k) {
                auto index = base + lane + k * 224;
                if (index < packs) ++visits[index];
              }
          }
        }
      }
      for (auto v : visits) assert(v == 1);
    }
  }
}
"""
    binary = tmp_path / "state"
    command = ["c++", "-std=c++17", "-I", str(DESIGN / "persistent-kernel-with-pause"), "-x", "c++", "-"]
    subprocess.run([*command, "-o", str(binary)], input=code, text=True, check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize(
    ("script", "isolated"),
    [
        (DESIGN / "01-bitmap/gb200.sh", 2),
        (DESIGN / "02-sm-checkpoint/run.sh", 3),
        (DESIGN / "03-local-pause/run.sh", 1),
        (SCENARIOS / "01-local-pause/run.sh", 0),
        (SCENARIOS / "02-global-pause/run.sh", 0),
        (SCENARIOS / "03-sm-checkpoint/run.sh", 0),
        (SCENARIOS / "run.sh", 0),
    ],
)
def test_paired_route(script, isolated, tmp_path):
    env = dict(os.environ, GPUS="4", NNODES="1", NODE_RANK="0", DRY_RUN="1")
    result = subprocess.run(
        ["bash", str(script), "--mbarrier"], env=env, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert f"mbarrier=1 isolated={isolated}" in result.stdout
    assert not list(tmp_path.iterdir())


def test_paired_matrix(tmp_path):
    env = dict(os.environ, GPUS="4", NODE_RANK="0", DRY_RUN="1")
    command = ["bash", str(SCENARIOS / "suite.sh"), "--mbarrier"]
    result = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.count("mbarrier=1") == 5
    assert "case=bandwidth" in result.stdout
    assert subprocess.run([*command, "--mbarrier"], env=env, cwd=tmp_path, check=False).returncode == 2


def test_mbarrier_tile_coverage(tmp_path):
    source = r"""
#include "sync_layout.h"
#include <cassert>
int main() {
  for (unsigned rank=0; rank<4; ++rank) {
    unsigned visits[Bytes/Tile]{};
    for (unsigned block=0; block<Ctas; ++block)
      for (unsigned pair=0; pair<Pairs; ++pair)
        for (unsigned step=0; step<stepsForCta(block); ++step)
          ++visits[tileIndex(rank,block,pair,step)];
    for (unsigned n: visits) assert(n==1);
  }
}
"""
    binary = tmp_path / "coverage"
    layout = ROOT / "04-motivation/07-ag-rs-sync"
    for count in (4, 8, 10, 12):
        command = ["c++", "-std=c++17", "-DUSE_MBARRIER=1", f"-DAGRS_SYNC_CTAS={count}", "-I", str(layout)]
        subprocess.run([*command, "-x", "c++", "-", "-o", str(binary)], input=source, text=True, check=True)
        subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("count", [10, 12])
def test_mbarrier_cta_propagation(count, tmp_path):
    env = dict(os.environ, GPUS="4", NODE_RANK="0", DRY_RUN="1", MBARRIER_CTAS=str(count))
    command = ["bash", str(SCENARIOS / "suite.sh"), "--mbarrier"]
    result = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.count(f"ctas={count}\n") == 5
    assert subprocess.run(command, env={**env, "MBARRIER_CTAS": "13"}, cwd=tmp_path, check=False).returncode == 2
