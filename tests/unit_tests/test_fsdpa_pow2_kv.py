###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""FusedSDPA power-of-two KV workaround (_fsdpa_pad_pow2_kv).

FusedSDPA returns NaN or wrong rows at KV lengths of exactly 65536 / 131072 for GQA with 8 query heads
per KV head and >= 2 KV heads (Llama-3.1-70B at TP=4). The wrapper appends one fully masked KV block at
those lengths. The CPU tests pin when padding happens; the HPU test checks the result against fp32.
"""
import pytest
import torch

from vllm_gaudi.extension.ops import _FSDPA_POW2_KV_MIN, _FSDPA_POW2_KV_PAD, _fsdpa_pad_pow2_kv


def _hpu_available():
    try:
        import habana_frameworks.torch  # noqa: F401
        return hasattr(torch, 'hpu') and torch.hpu.is_available()
    except ImportError:
        return False


def _inputs(kv_len, q_len=4, kv_heads=2, head_dim=8, v_head_dim=None):
    key = torch.randn(1, kv_heads, kv_len, head_dim)
    value = torch.randn(1, kv_heads, kv_len, v_head_dim or head_dim)
    bias = torch.zeros(1, 1, q_len, kv_len)
    return key, value, bias


@pytest.mark.parametrize("kv_len", [65536, 131072, 262144])
def test_pads_power_of_two_kv(kv_len):
    key, value, bias = _inputs(kv_len)
    k2, v2, b2 = _fsdpa_pad_pow2_kv(key, value, bias)
    assert k2.size(-2) == v2.size(-2) == b2.size(-1) == kv_len + _FSDPA_POW2_KV_PAD
    assert torch.equal(k2[..., :kv_len, :], key) and torch.equal(v2[..., :kv_len, :], value)
    assert torch.equal(b2[..., :kv_len], bias)
    assert torch.isneginf(b2[..., kv_len:]).all()
    assert not k2[..., kv_len:, :].any() and not v2[..., kv_len:, :].any()


@pytest.mark.parametrize("kv_len", [130944, 131200, 65664, 98304, _FSDPA_POW2_KV_MIN // 2])
def test_leaves_other_kv_lengths_untouched(kv_len):
    key, value, bias = _inputs(kv_len)
    k2, v2, b2 = _fsdpa_pad_pow2_kv(key, value, bias)
    assert k2 is key and v2 is value and b2 is bias


def test_no_bias_is_untouched():
    key, value, _ = _inputs(131072)
    k2, v2, b2 = _fsdpa_pad_pow2_kv(key, value, None)
    assert k2 is key and v2 is value and b2 is None


def test_value_head_dim_may_differ_from_key():
    key, value, bias = _inputs(65536, head_dim=8, v_head_dim=4)
    k2, v2, _ = _fsdpa_pad_pow2_kv(key, value, bias)
    assert k2.shape[-1] == 8 and v2.shape[-1] == 4


@pytest.mark.skipif(not _hpu_available(), reason="HPU device not available")
@pytest.mark.parametrize("kv_len", [65536, 131072])
def test_padded_fsdpa_matches_fp32_reference(kv_len):
    """Llama-3.1-70B TP4 head layout (16 q / 2 kv heads) on the chunked-prefill shape that used to fail."""
    from habana_frameworks.torch.hpex.kernels import FusedSDPA
    heads, kv_heads, q_len, head_dim = 16, 2, 8192, 128
    torch.manual_seed(0)
    q = torch.randn(1, heads, q_len, head_dim, dtype=torch.bfloat16)
    k = torch.randn(1, kv_heads, kv_len, head_dim, dtype=torch.bfloat16)
    v = torch.randn(1, kv_heads, kv_len, head_dim, dtype=torch.bfloat16)
    ctx = kv_len - q_len
    allowed = torch.arange(kv_len)[None, :] <= ctx + torch.arange(q_len)[:, None]
    bias = torch.zeros(1, 1, q_len, kv_len, dtype=torch.bfloat16).masked_fill_(~allowed[None, None], float("-inf"))
    kh, vh, bh = _fsdpa_pad_pow2_kv(k.to("hpu"), v.to("hpu"), bias.to("hpu"))
    out = FusedSDPA.apply(q.to("hpu"), kh, vh, bh, 0.0, False, head_dim**-0.5, "fast", True, None,
                          "right").float().cpu()
    assert not torch.isnan(out).any()
    group = heads // kv_heads
    for row in (0, q_len // 2, q_len - 1):
        for h in range(heads):
            kk = k[0, h // group, :ctx + row + 1].float()
            vv = v[0, h // group, :ctx + row + 1].float()
            ref = torch.softmax((q[0, h, row].float() @ kk.T) * head_dim**-0.5, -1) @ vv
            assert (out[0, h, row] - ref).abs().max().item() < 2e-2
