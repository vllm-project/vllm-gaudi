# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which target layers an EAGLE3 drafter reads, and the HPU decoder loops that collect them."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import habana_frameworks.torch  # noqa: F401
from torch import nn
from vllm.model_executor.models.interfaces import SupportsEagle3

import vllm_gaudi.models.deepseek_v2 as hpu_deepseek_v2
import vllm_gaudi.models.llama4 as hpu_llama4
import vllm_gaudi.models.qwen3_moe as hpu_qwen3_moe
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

DEFAULT_LAYERS = (2, 16, 29)


class _Target(SupportsEagle3):

    def set_aux_hidden_state_layers(self, layers):
        self.layers_set = tuple(layers)

    def get_eagle3_default_aux_hidden_state_layers(self):
        return DEFAULT_LAYERS


@pytest.mark.parametrize("draft_config, expected", [
    ({
        "eagle_aux_hidden_state_layer_ids": [1, 3, 5]
    }, (1, 3, 5)),
    ({}, DEFAULT_LAYERS),
])
def test_eagle3_aux_layers_come_from_the_draft_config_with_model_defaults_as_fallback(draft_config, expected):
    target = _Target()
    draft = SimpleNamespace(hf_config=SimpleNamespace(**draft_config))
    runner = SimpleNamespace(model=SimpleNamespace(model=target),
                             speculative_config=SimpleNamespace(draft_model_config=draft))
    HPUModelRunner._set_aux_hidden_state_layers(runner)
    assert target.layers_set == expected


class _Layer(nn.Module):
    use_sequence_parallel_moe = False

    def forward(self, positions, hidden_states, residual, llama_4_scaling=None):
        return hidden_states + 1, hidden_states if residual is None else hidden_states + residual


@pytest.mark.parametrize("module, forward", [
    (hpu_deepseek_v2, hpu_deepseek_v2._hpu_deepseek_v2_model_forward),
    (hpu_llama4, hpu_llama4.HpuLlama4Model.forward),
    (hpu_qwen3_moe, hpu_qwen3_moe.HpuQwen3MoeModel.forward),
])
def test_aux_layer_ids_reach_from_the_embeddings_to_the_last_layer_output(module, forward):
    # Id L is the state after L layers: 0 the embeddings, the number of layers the last layer's output.
    model = SimpleNamespace(config=SimpleNamespace(),
                            layers=nn.ModuleList([_Layer(), _Layer()]),
                            start_layer=0,
                            end_layer=2,
                            aux_hidden_state_layers=(0, 1, 2),
                            embed_input_ids=lambda input_ids: torch.ones(*input_ids.shape, 4),
                            norm=lambda hidden_states, residual: (hidden_states, None))
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    with mock.patch.object(module, "get_pp_group", return_value=pp_group):
        _, aux = forward(model,
                         torch.zeros(3, dtype=torch.long),
                         positions=torch.zeros(3, dtype=torch.long),
                         intermediate_tensors=None)
    # Each layer adds 1 to hidden_states and accumulates its input into the residual.
    assert [state[0, 0].item() for state in aux] == [1.0, 3.0, 6.0]
