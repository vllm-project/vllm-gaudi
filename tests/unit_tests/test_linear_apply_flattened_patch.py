# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import (ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear,
                                               ReplicatedLinear, RowParallelLinear)
from vllm_gaudi.patches import _hpu_apply_unflattened, _patch_linear_apply_flattened

INPUT_SIZE = 256
OUTPUT_SIZE = 128

needs_apply_flattened = pytest.mark.skipif(not hasattr(linear, "apply_flattened"),
                                           reason="vLLM without apply_flattened (vllm-project/vllm#66547)")


@pytest.fixture(autouse=True)
def patched():
    _patch_linear_apply_flattened()


def _replicated():
    return ReplicatedLinear(INPUT_SIZE, OUTPUT_SIZE, bias=False, params_dtype=torch.bfloat16, return_bias=False)


def _column_parallel():
    return ColumnParallelLinear(INPUT_SIZE,
                                OUTPUT_SIZE,
                                bias=False,
                                gather_output=False,
                                params_dtype=torch.bfloat16,
                                return_bias=False)


def _merged_column_parallel():
    return MergedColumnParallelLinear(INPUT_SIZE, [OUTPUT_SIZE, OUTPUT_SIZE],
                                      bias=False,
                                      params_dtype=torch.bfloat16,
                                      return_bias=False)


def _qkv_parallel():
    return QKVParallelLinear(INPUT_SIZE, 32, 8, 2, bias=False, params_dtype=torch.bfloat16, return_bias=False)


def _row_parallel():
    return RowParallelLinear(INPUT_SIZE,
                             OUTPUT_SIZE,
                             bias=False,
                             input_is_parallel=True,
                             params_dtype=torch.bfloat16,
                             reduce_results=True,
                             return_bias=False)


def _record_apply_input_dims(layer):
    seen = []
    apply = layer.quant_method.apply

    def recording_apply(layer, x, bias=None):
        seen.append(x.dim())
        return apply(layer, x, bias)

    layer.quant_method.apply = recording_apply
    return seen


@needs_apply_flattened
def test_patch_is_installed():
    assert linear.apply_flattened is _hpu_apply_unflattened


@needs_apply_flattened
def test_patch_is_installed_in_lora():
    base_linear = pytest.importorskip("vllm.lora.layers.base_linear")
    assert base_linear.apply_flattened is _hpu_apply_unflattened


@needs_apply_flattened
def test_patch_is_idempotent():
    _patch_linear_apply_flattened()
    assert linear.apply_flattened is _hpu_apply_unflattened


@pytest.mark.parametrize(
    "make_layer", [_replicated, _column_parallel, _merged_column_parallel, _qkv_parallel, _row_parallel],
    ids=["replicated", "column_parallel", "merged_column_parallel", "qkv_parallel", "row_parallel"])
@pytest.mark.parametrize("shape", [(4, 1, INPUT_SIZE), (2, 64, INPUT_SIZE)], ids=["decode", "prompt"])
def test_quant_method_sees_3d_activations(default_vllm_config, dist_init, make_layer, shape):
    """Fails if upstream flattens the activations under another name or in another place."""
    layer = make_layer().to("hpu")
    with torch.no_grad():
        layer.weight.normal_(std=0.02)
    seen = _record_apply_input_dims(layer)
    x = torch.randn(*shape, dtype=torch.bfloat16, device="hpu")
    with torch.no_grad():
        out = layer(x)
    assert seen == [3]
    assert out.shape[:-1] == shape[:-1]
