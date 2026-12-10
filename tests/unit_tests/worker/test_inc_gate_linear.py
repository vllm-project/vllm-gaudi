# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INC quantizes GateLinear MoE routers natively.

Run with:
    pytest tests/unit_tests/worker/test_inc_gate_linear.py -v
"""

import pytest
from vllm.model_executor.layers.fused_moe import GateLinear


def test_inc_patches_gate_linear():
    pytest.importorskip("neural_compressor")
    import neural_compressor.torch.algorithms.fp8_quant._core.patching_common  # noqa: F401
    from neural_compressor.torch.algorithms.fp8_quant.model_configs import get_patched_module_table

    info = get_patched_module_table()[GateLinear.__name__]
    assert info.patched_module.__name__ == "PatchedGateLinear"
    assert info.should_measure_and_quant
