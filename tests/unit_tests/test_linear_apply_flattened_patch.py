# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

linear = pytest.importorskip("vllm.model_executor.layers.linear")
if not hasattr(linear, "apply_flattened"):
    pytest.skip("vLLM without apply_flattened (vllm-project/vllm#66547)", allow_module_level=True)

from vllm_gaudi.patches import _hpu_apply_unflattened, _patch_linear_apply_flattened  # noqa: E402


@pytest.fixture(autouse=True)
def patched():
    _patch_linear_apply_flattened()


def _recording_apply(seen):

    def apply(x):
        seen.append(tuple(x.shape))
        return x * 2

    return apply


def test_patch_is_installed():
    assert linear.apply_flattened is _hpu_apply_unflattened


def test_patch_is_installed_in_lora():
    base_linear = pytest.importorskip("vllm.lora.layers.base_linear")
    assert base_linear.apply_flattened is _hpu_apply_unflattened


def test_patch_is_idempotent():
    _patch_linear_apply_flattened()
    assert linear.apply_flattened is _hpu_apply_unflattened


@pytest.mark.parametrize("shape", [(4, 16), (2, 3, 16)])
def test_apply_sees_activation_as_passed(shape):
    seen = []
    x = torch.randn(*shape)
    out = linear.apply_flattened(_recording_apply(seen), x)
    assert seen == [shape]
    torch.testing.assert_close(out, x * 2)
