# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.layer import MoERunner

from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


class _BareMoERunner(MoERunner):
    """MoERunner with the heavyweight vLLM-config-dependent __init__ skipped."""

    def __init__(self, gate):
        torch.nn.Module.__init__(self)
        self.moe_config = SimpleNamespace()
        self.gate = gate


class _StubModelRunner:
    _remove_duplicate_submodules = HPUModelRunner._remove_duplicate_submodules
    _sync_shared_moe_gates = HPUModelRunner._sync_shared_moe_gates

    def __init__(self, layers):
        self._layers = layers
        self._detached_moe_gates: set[int] = set()

    def _get_model_layers(self):
        return self._layers


def _detach_convert_sync(runner_has_gate, router_name="gate"):
    """Run both gate steps around a stand-in for INC, which replaces the block's router module."""
    gate = torch.nn.Linear(8, 4, bias=False)
    experts = _BareMoERunner(gate if runner_has_gate else None)
    mlp = SimpleNamespace(experts=experts, **{router_name: gate})
    runner = _StubModelRunner([SimpleNamespace(self_attn=SimpleNamespace(), mlp=mlp)])

    runner._remove_duplicate_submodules()
    assert "gate" not in experts._modules
    converted = torch.nn.Linear(8, 4, bias=False)
    setattr(mlp, router_name, converted)
    runner._sync_shared_moe_gates()
    return experts, converted


def test_sync_shared_moe_gates_restores_runner_gate():
    """A runner that owns the gate must use the converted one.

    Models such as DeepSeek pass ``router_logits=hidden_states`` as a placeholder; a runner
    without a gate forwards that placeholder into expert selection.
    """
    experts, converted = _detach_convert_sync(runner_has_gate=True)

    assert experts.gate is converted
    assert "gate" not in experts._modules


@pytest.mark.parametrize("router_name", ["gate", "router"])
def test_sync_shared_moe_gates_keeps_runner_without_gate(router_name):
    """A block that applies its router itself (gpt-oss, Llama 4) must not get it applied again by the runner."""
    experts, _ = _detach_convert_sync(runner_has_gate=False, router_name=router_name)

    assert experts.gate is None
