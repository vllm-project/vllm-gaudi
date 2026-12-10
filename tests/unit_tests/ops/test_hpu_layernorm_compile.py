# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deviceless (CPU) compile-path tests for the HPU RMSNorm out-of-tree ops.

Under torch.compile with dynamic shapes, x and residual enter forward_oot
with independent symbolic sizes (issue #1928: a bucket-driven recompile
gives each tensor its own SymInt for the token count). Fake-tensor
propagation of x.reshape(residual.shape) then has to prove the two numel
expressions equal; when the shape solver cannot, it raises

    RuntimeError: shape '[1, s1, H]' is invalid for input of size H*s0

The fix adds torch._check(x.numel() == residual.numel()) before the
reshape, handing the shape solver the equality it needs. These tests
compile forward_oot directly (dynamo inlines the python body exactly as
the engine's regional compilation does) and stay on CPU: the fused HPU
kernel is replaced by a pure-torch stand-in through a function-scoped
sys.modules stub, so no habana_frameworks import and no HPU device are
involved. Two annotation regimes are covered, mirroring what the regional
compiler produces: fully dynamic inputs (dynamic=True), and a
bucket-ladder automatic-dynamic recompile (static first call, a different
token count on the second call). The reported failure does not reproduce
in any deviceless compile frame (fresh dynamic frames and the recompile
ladder above, under both tested torch 2.11 builds): these rows pin
compile compatibility and unchanged eager semantics, and the engine
trace in issue #1928 carries the reproduction itself. Kernel numerics
remain covered on hardware by tests/unit_tests/ops/test_hpu_layernorm.py.
"""

import sys
import types

import pytest
import torch

from vllm_gaudi.ops.hpu_layernorm import HPUGemmaRMSNorm, HPURMSNorm

HIDDEN_SIZE = 16
NUM_TOKENS = 12
NUM_TOKENS_SECOND_CALL = 17
LAYOUTS = ["same-3d", "flatten-2d-x"]


def _rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, variance_epsilon: float) -> torch.Tensor:
    """Pure-torch stand-in for the Habana fused RMSNorm kernel."""
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + variance_epsilon) * weight


class _FusedRMSNormStub:
    """Kernel stand-in with the HPUFusedRMSNorm calling surface."""

    @staticmethod
    def apply(x: torch.Tensor, weight: torch.Tensor, variance_epsilon: float) -> torch.Tensor:
        return _rms_norm_reference(x, weight, variance_epsilon)


@pytest.fixture
def stub_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route the lazy kernel import inside forward_oot to the stand-in."""
    stub_module = types.ModuleType("vllm_gaudi.extension.kernels")
    stub_module.rms_norm = lambda: _FusedRMSNormStub
    monkeypatch.setitem(sys.modules, "vllm_gaudi.extension.kernels", stub_module)


def _inputs(layout: str, num_tokens: int = NUM_TOKENS) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1234)
    if layout == "same-3d":
        # The GPT-OSS case: matching 3D activations, the reshape is a no-op.
        x = torch.randn(1, num_tokens, HIDDEN_SIZE)
        residual = torch.randn(1, num_tokens, HIDDEN_SIZE)
    else:
        # The layout-harmonizing case the reshape exists for: a flattened
        # 2D x against a 3D residual, equal number of elements.
        x = torch.randn(num_tokens, HIDDEN_SIZE)
        residual = torch.randn(1, num_tokens, HIDDEN_SIZE)
    return x, residual


def _assert_matches_reference(
    norm: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
    new_residual: torch.Tensor,
) -> None:
    gemma = isinstance(norm, HPUGemmaRMSNorm)
    weight = norm.weight.data + 1.0 if gemma else norm.weight.data
    added = residual + x.reshape(residual.shape)
    expected_out = _rms_norm_reference(added, weight, norm.variance_epsilon).reshape(x.shape)
    assert out.shape == x.shape
    assert new_residual.shape == residual.shape
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(new_residual, added)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rms_norm_forward_oot_eager_matches_reference(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Eager semantics are unchanged by the guard."""
    torch.manual_seed(76)
    norm = HPURMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    x, residual = _inputs(layout)
    out, new_residual = norm.forward_oot(x, residual)
    _assert_matches_reference(norm, x, residual, out, new_residual)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_gemma_rms_norm_forward_oot_eager_matches_reference(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Eager semantics are unchanged by the guard (Gemma weight offset)."""
    torch.manual_seed(77)
    norm = HPUGemmaRMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    x, residual = _inputs(layout)
    out, new_residual = norm.forward_oot(x, residual)
    _assert_matches_reference(norm, x, residual, out, new_residual)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rms_norm_forward_oot_dynamic_reshape(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Fully dynamic regime: dynamic=True gives x and residual independent
    symbolic token sizes — the issue #1928 condition. With the guard the
    extra numel constraint is explicit before the reshape, and the compiled
    call succeeds and matches the reference on both layouts.
    """
    torch.manual_seed(78)
    norm = HPURMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    x, residual = _inputs(layout)
    compiled = torch.compile(norm.forward_oot, dynamic=True)
    out, new_residual = compiled(x, residual)
    _assert_matches_reference(norm, x, residual, out, new_residual)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_gemma_rms_norm_forward_oot_dynamic_reshape(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Fully dynamic regime for the structurally identical Gemma path."""
    torch.manual_seed(79)
    norm = HPUGemmaRMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    x, residual = _inputs(layout)
    compiled = torch.compile(norm.forward_oot, dynamic=True)
    out, new_residual = compiled(x, residual)
    _assert_matches_reference(norm, x, residual, out, new_residual)


def test_rms_norm_forward_oot_static_compile(default_vllm_config: None, stub_kernel: None) -> None:
    """Control: static-shape compilation never hits the symbolic failure."""
    torch.manual_seed(80)
    norm = HPURMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    x, residual = _inputs("same-3d")
    compiled = torch.compile(norm.forward_oot, dynamic=False)
    out, new_residual = compiled(x, residual)
    _assert_matches_reference(norm, x, residual, out, new_residual)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rms_norm_forward_oot_automatic_dynamic_recompile(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Bucket-ladder regime: the first call specializes statically, the
    second (a different token count) recompiles the frame with automatic
    dynamic shapes — the recompile history of the production failure.
    Both calls use valid equal-shape data.
    """
    torch.manual_seed(82)
    norm = HPURMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    compiled = torch.compile(norm.forward_oot)
    x1, residual1 = _inputs(layout)
    out1, new_residual1 = compiled(x1, residual1)
    _assert_matches_reference(norm, x1, residual1, out1, new_residual1)
    x2, residual2 = _inputs(layout, num_tokens=NUM_TOKENS_SECOND_CALL)
    out2, new_residual2 = compiled(x2, residual2)
    _assert_matches_reference(norm, x2, residual2, out2, new_residual2)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_gemma_rms_norm_forward_oot_automatic_dynamic_recompile(
    default_vllm_config: None,
    stub_kernel: None,
    layout: str,
) -> None:
    """Bucket-ladder automatic-dynamic regime for the structurally identical Gemma path."""
    torch.manual_seed(84)
    norm = HPUGemmaRMSNorm(hidden_size=HIDDEN_SIZE, eps=1e-05)
    norm.weight.data.uniform_(-0.5, 0.5)
    compiled = torch.compile(norm.forward_oot)
    x1, residual1 = _inputs(layout)
    out1, new_residual1 = compiled(x1, residual1)
    _assert_matches_reference(norm, x1, residual1, out1, new_residual1)
    x2, residual2 = _inputs(layout, num_tokens=NUM_TOKENS_SECOND_CALL)
    out2, new_residual2 = compiled(x2, residual2)
    _assert_matches_reference(norm, x2, residual2, out2, new_residual2)
