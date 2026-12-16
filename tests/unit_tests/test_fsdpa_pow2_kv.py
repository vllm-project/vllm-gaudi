###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""FusedSDPA power-of-two KV workaround (_fsdpa_pad_pow2_kv).

FusedSDPA returns NaN or wrong rows at KV lengths of exactly 65536 / 131072 for GQA with 8 query heads
per KV head and >= 2 KV heads (Llama-3.1-70B at TP=4). The wrapper appends one fully masked KV block at
those lengths, only on the unsliced kernel call (SlicedFusedSDPA derives the causal prefix from kv_len - q_len,
so it must see the original KV). The CPU tests pin when and where padding happens; the HPU tests check the
result against fp32 with slicing off and on.
"""
from unittest.mock import patch

import pytest
import torch

from vllm_gaudi.extension.config import Config
from vllm_gaudi.extension.ops import _fsdpa_prompt_attention
from vllm_gaudi.extension.utils import (_FSDPA_POW2_KV_MIN, _FSDPA_POW2_KV_PAD, _fsdpa_pad_pow2_kv, ModuleFusedSDPA,
                                        SlicedFusedSDPA)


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


def _causal_bias(q_len, kv_len, dtype=torch.float32):
    allowed = torch.arange(kv_len)[None, :] <= (kv_len - q_len) + torch.arange(q_len)[:, None]
    return torch.zeros(1, 1, q_len, kv_len, dtype=dtype).masked_fill_(~allowed[None, None], float("-inf"))


class _RecordingKernel(torch.nn.Module):
    """Stands in for the FusedSDPA kernel and the sliced module, recording the KV length each one sees."""

    def __init__(self):
        super().__init__()
        self.kv_lens = []

    def apply(self, query, key, value, attn_mask, *args):
        self.kv_lens.append((key.size(-2), attn_mask.size(-1)))
        return torch.zeros_like(query)

    def forward(self, query, key, value, attn_mask, *args):
        return self.apply(query, key, value, attn_mask)


def _module(kernel, slicing, sliced=None):
    with patch('vllm_gaudi.extension.utils.SlicedFusedSDPABase._setup_slicing', return_value=slicing):
        module = ModuleFusedSDPA(kernel)
    if sliced is not None:
        module._sliced_module = sliced
    return module


def _prompt_attention(module,
                      q_len,
                      kv_len,
                      heads=4,
                      kv_heads=2,
                      head_dim=8,
                      dtype=torch.float32,
                      device="cpu",
                      k=None,
                      v=None):
    """Calls _fsdpa_prompt_attention the way the HPU attention backend does ([bs, seq, heads, head_dim])."""
    q = torch.randn(1, q_len, heads, head_dim, dtype=dtype)
    k = torch.randn(1, kv_len, kv_heads, head_dim, dtype=dtype) if k is None else k
    v = torch.randn(1, kv_len, kv_heads, head_dim, dtype=dtype) if v is None else v
    bias = _causal_bias(q_len, kv_len, dtype)
    cfg = Config(dict(fp32_softmax=False, enable_fsdpa_q_tiling=False))
    with patch('vllm_gaudi.extension.ops.get_config', return_value=cfg):
        out = _fsdpa_prompt_attention(q.to(device),
                                      k.to(device),
                                      v.to(device),
                                      scale=head_dim**-0.5,
                                      fsdpa_op=module,
                                      is_causal=True,
                                      attn_bias=bias.to(device))
    return q, k, v, out


def test_unsliced_kernel_call_is_padded():
    kernel = _RecordingKernel()
    _prompt_attention(_module(kernel, slicing=False), q_len=64, kv_len=65536)
    assert kernel.kv_lens == [(65536 + _FSDPA_POW2_KV_PAD, 65536 + _FSDPA_POW2_KV_PAD)]


def test_sliced_path_sees_original_kv():
    """SlicedFusedSDPA computes prefix_len = kv_len - q_len, so padding before it would shift the causal diagonal."""
    kernel, sliced = _RecordingKernel(), _RecordingKernel()
    sliced.enable_slicing, sliced.slice_thld = True, 8192
    _prompt_attention(_module(kernel, slicing=True, sliced=sliced), q_len=64, kv_len=65536)
    assert sliced.kv_lens == [(65536, 65536)] and kernel.kv_lens == []


def _check_against_fp32(q, k, v, out, rows, tol=1e-2):
    """Padded calls stay within ~3e-3 of fp32 on these inputs; unpadded ones are off by ~0.5 (median) or NaN."""
    heads, kv_heads, head_dim = q.size(2), k.size(2), q.size(3)
    q_len, kv_len, group = q.size(1), k.size(1), heads // kv_heads
    out = out.float().cpu()
    assert not torch.isnan(out).any()
    for row in rows:
        allowed = kv_len - q_len + row + 1
        kk = k[0, :allowed].float().repeat_interleave(group, dim=1)
        vv = v[0, :allowed].float().repeat_interleave(group, dim=1)
        ref = torch.einsum("nh,nhd->hd",
                           torch.softmax(torch.einsum("hd,nhd->nh", q[0, row].float(), kk) * head_dim**-0.5, 0), vv)
        err = (out[0, row] - ref).abs().max().item()
        assert err < tol, (row, err)


@pytest.mark.skipif(not _hpu_available(), reason="HPU device not available")
@pytest.mark.parametrize("kv_len", [65536, 131072])
def test_unsliced_fsdpa_matches_fp32_reference(kv_len):
    """Llama-3.1-70B TP4 head layout (16 q / 2 kv heads) on the chunked-prefill shape that used to fail."""
    from habana_frameworks.torch.hpex.kernels import FusedSDPA
    torch.manual_seed(0)
    q, k, v, out = _prompt_attention(_module(FusedSDPA, slicing=False),
                                     q_len=8192,
                                     kv_len=kv_len,
                                     heads=16,
                                     kv_heads=2,
                                     head_dim=128,
                                     dtype=torch.bfloat16,
                                     device="hpu")
    _check_against_fp32(q, k, v, out, rows=[*range(0, 8192, 64), 8191])


@pytest.mark.skipif(not _hpu_available(), reason="HPU device not available")
def test_sliced_fsdpa_stays_causal():
    """Default pad-bucketing slicing (4096-token chunks) at KV 65536 must not attend to future keys.

    K = 0 makes attention uniform over the allowed keys, and V[..., 0] = 1 only on keys that query rows after
    4096 may see, so row r must output exactly max(0, r - 4096) / (ctx + r + 1) in channel 0. Padding the KV
    before slicing shifted the causal diagonal and let row 4096 see 127 of those keys (~0.002 instead of 0).
    """
    from habana_frameworks.torch.hpex.kernels import FusedSDPA
    with patch('vllm_gaudi.extension.utils.SlicedFusedSDPABase._setup_slicing', return_value=True):
        sliced = SlicedFusedSDPA()
    sliced.enable_slicing, sliced.chunk_size, sliced.slice_thld = True, 4096, 8192
    sliced.num_padded_query_chunks = sliced.num_padded_ctx_chunks = 0
    sliced._with_graph_breaks = False
    q_len, kv_len, kv_heads, head_dim = 8192, 65536, 2, 128
    ctx = kv_len - q_len
    k = torch.zeros(1, kv_len, kv_heads, head_dim, dtype=torch.bfloat16)
    v = torch.zeros(1, kv_len, kv_heads, head_dim, dtype=torch.bfloat16)
    v[0, ctx + 4096 + 1:, :, 0] = 1
    _, _, _, out = _prompt_attention(_module(FusedSDPA, slicing=True, sliced=sliced),
                                     q_len=q_len,
                                     kv_len=kv_len,
                                     heads=16,
                                     kv_heads=kv_heads,
                                     head_dim=head_dim,
                                     dtype=torch.bfloat16,
                                     device="hpu",
                                     k=k,
                                     v=v)
    out = out.float().cpu()[0, :, :, 0]
    for row in (0, 4095, 4096, 4097, 6000, 8191):
        expected = max(0, row - 4096) / (ctx + row + 1)
        assert (out[row] - expected).abs().max().item() < 5e-4, row
