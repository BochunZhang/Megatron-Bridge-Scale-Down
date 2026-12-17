# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the image step and the real Bridge loss on CPU without the CUDA model stack."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def image_step(monkeypatch):
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    machine = Mock()
    for name, attrs in {
        "core.rerun_state_machine": dict(get_rerun_state_machine=lambda: machine),
        "core.tensor_parallel.random": dict(get_cuda_rng_tracker=None, get_all_rng_states=None),
        "core.transformer.module": dict(GraphableMegatronModule=object),
        "core.transformer.transformer_layer": dict(TransformerLayer=object),
        "bridge.data.base": dict(DatasetBuildContext=object, DatasetProvider=object),
        "bridge.diffusion.conversion.qwen_image_21": dict(provider_from_config=None),
        "bridge.diffusion.data.qwen_image_21_mock": dict(QwenImage21MockDataset=None, mock_flow_loss=Mock()),
        "bridge.recipes.common": dict(_pretrain_common=None),
        "bridge.training.comm_overlap": dict(CommOverlapConfig=None),
        "bridge.training.config": dict(TokenizerConfig=None),
    }.items():
        monkeypatch.setitem(sys.modules, "megatron." + name, SimpleNamespace(**attrs))
    load("megatron.bridge.training.losses", "src/megatron/bridge/training/losses.py")
    return load("image_step", "scripts/training/run_qwen_image_21.py"), machine


@pytest.mark.parametrize(
    "graph,nan,spiky,calls", [(True, False, False, 0), (False, True, False, 2), (False, False, True, 1)]
)
def test_loss_validation(image_step, graph, nan, spiky, calls):
    module, machine = image_step
    config = SimpleNamespace(check_for_nan_in_loss=nan, check_for_spiky_loss=spiky)
    step = module._Step(512, full_iteration=graph, rerun_config=config)
    step.generator = torch.Generator()
    raw = torch.tensor(2.5, requires_grad=True)
    module.mock_flow_loss.return_value = raw
    output, loss_func = step(iter([{}]), object())
    loss, tokens, metrics = loss_func(output)
    assert machine.validate_result.call_count == calls
    assert tokens.item() == 1
    torch.testing.assert_close(metrics["lm loss"], torch.tensor([2.5, 1.0]))
    loss.backward()
    assert raw.grad.item() == 1


@pytest.mark.parametrize("nan,spiky", [(True, False), (False, True)])
def test_unsafe_graph_checks_fail_before_capture(image_step, nan, spiky):
    module, _ = image_step
    config = SimpleNamespace(check_for_nan_in_loss=nan, check_for_spiky_loss=spiky)
    with pytest.raises(ValueError, match="full_iteration"):
        module._Step(512, full_iteration=True, rerun_config=config)
