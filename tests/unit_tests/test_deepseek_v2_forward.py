# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HPU DeepseekV2Model.forward on models that skip DeepseekV2Model.__init__.

UnlimitedOCR2Model and EagleMistralLarge3Model build themselves with nn.Module.__init__ and reuse the inherited
forward, so they never get what the HPU __init__ wrapper sets. Layers here are minimal stand-ins: a real decoder layer
needs a distributed vLLM config.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from vllm.model_executor.models import deepseek_v2

import vllm_gaudi.models.deepseek_v2 as hpu_deepseek_v2


class _Layer(nn.Module):

    def __init__(self, use_sequence_parallel_moe: bool):
        super().__init__()
        self.use_sequence_parallel_moe = use_sequence_parallel_moe

    def forward(self, positions, hidden_states, residual, llama_4_scaling):
        return hidden_states + 1, hidden_states if residual is None else residual


class _NnModuleInitModel(deepseek_v2.DeepseekV2Model):
    """Built the way UnlimitedOCR2Model is: nn.Module.__init__ only."""

    def __init__(self, use_sequence_parallel_moe: bool = False):
        nn.Module.__init__(self)
        self.config = SimpleNamespace()
        self.layers = nn.ModuleList([_Layer(use_sequence_parallel_moe) for _ in range(2)])
        self.start_layer, self.end_layer = 0, 2
        self.aux_hidden_state_layers = ()

    def embed_input_ids(self, input_ids):
        return input_ids.unsqueeze(-1).float().expand(*input_ids.shape, 4)

    def norm(self, hidden_states, residual):
        return hidden_states + residual, None


def test_forward_works_without_the_hpu_init():
    model = _NnModuleInitModel()
    input_ids = torch.zeros(1, 3, dtype=torch.long)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    with mock.patch.object(hpu_deepseek_v2, "get_pp_group", return_value=pp_group):
        out = model.forward(input_ids, positions=torch.zeros(1, 3, dtype=torch.long), intermediate_tensors=None)
    # Two layers each add 1; the norm adds back the first layer's input as residual.
    torch.testing.assert_close(out, torch.full((1, 3, 4), 2.0))


@pytest.mark.parametrize("use_sequence_parallel_moe", [False, True])
def test_sequence_parallel_decision_without_the_hpu_init(use_sequence_parallel_moe):
    model = _NnModuleInitModel(use_sequence_parallel_moe)
    assert not hasattr(model, "hpu_sequence_parallel_moe")
    assert hpu_deepseek_v2._stage_uses_sequence_parallel_moe(model) is use_sequence_parallel_moe
